// Frame generation's presenter: shows MetalFX's frame and then the real one, from a thread of its own.
//
// With frame generation a frame takes two of the layer's three drawables, and the one after it can't have its first
// until the display has let go of an earlier one, which waits for this frame's GPU work and for the time the generated
// frame stays up. Taking them on the engine's thread stopped it for some 6 ms a frame: the game itself ran at 40 fps
// instead of 50. The engine's thread now only copies the two frames into a pair of textures (rn_swap.m) and goes on.
// This thread waits for that work, takes the drawables, and keeps each frame up for half the game's frame time.
#include <stdatomic.h>
#include <pthread.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_mtl.h"
#include "rn_framegen.h"

#define PAIRS 3
#define IN_FLIGHT 2         // pairs handed over and not shown yet, before the engine waits: one on screen, one on the GPU
#define WAIT_MS 1000        // the longest wait for the GPU: a lost event must not stop the game
#define HOLD_PART 0.45      // of the game's frame time: a little under half, so a short frame doesn't add delay

typedef struct Pair {
    void *tex[2];           // id<MTLTexture>, retained: generated, real
    void *layer;            // CAMetalLayer, retained while the pair waits
    double hold;            // seconds each stays up at least
    uint64_t ready;         // written_event's value once both are written
} Pair;
static Pair pairs[PAIRS];
static uint32_t next_in, next_out, waiting;   // (under mu) waiting: handed over, not shown yet
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static id<MTLSharedEvent> written_event, copied_event;
static uint64_t written, copied;

static id<MTLDevice> device(void) { return RN_OBJ(id<MTLDevice>, rn_gpu.mtl); }

// ---- what reaches the screen, logged every 5 seconds ----
static _Atomic uint32_t counted;      // frames that reached it (rn_fg_fps)
static _Atomic uint64_t counted_at;   // when the last frame was shown with frame generation on (rn_now)
static pthread_mutex_t shown_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { uint32_t n[2]; double up[2]; uint32_t nup[2]; double last; int last_kind; } shown;
static void on_screen(double at, int kind) {
    if (at <= 0) return;   // never shown
    atomic_fetch_add(&counted, 1);
    pthread_mutex_lock(&shown_mu);
    shown.n[kind]++;
    double up = at - shown.last;
    if (shown.last && up > 0 && up < 0.25) {   // how long the frame before this one was up
        shown.up[shown.last_kind] += up;
        shown.nup[shown.last_kind]++;
    }
    shown.last = at;
    shown.last_kind = kind;
    pthread_mutex_unlock(&shown_mu);
}
// The game's FPS counter (com_showFPS) counts its own frames. With frame generation: those that reached the screen, as
// a rate over the last half second or more; without it, the game's own number.
uint32_t rn_fg_fps(uint32_t game_fps) {
    static uint32_t fps, from; static uint64_t since;
    uint64_t now = rn_now();
    if (now - atomic_load(&counted_at) > 500000000ull) { since = 0; return game_fps; }
    uint32_t n = atomic_load(&counted);
    if (!since) { since = now; from = n; fps = 0; }
    else if (now - since >= 500000000ull) { fps = (uint32_t)((n - from) * 1e9 / (now - since) + 0.5); since = now; from = n; }
    return fps ? fps : game_fps;
}
void rn_fg_count(void *drawable, bool generated, double frame_seconds) {
    int kind = generated ? 0 : 1;
    atomic_store(&counted_at, rn_now());
    [(__bridge id<MTLDrawable>)drawable addPresentedHandler:^(id<MTLDrawable> d) { on_screen(d.presentedTime, kind); }];
    static double since;
    double now = CFAbsoluteTimeGetCurrent();
    if (!since) since = now;
    if (now - since < 5) return;
    pthread_mutex_lock(&shown_mu);
    uint32_t made = shown.n[0], real = shown.n[1];
    double up_made = shown.nup[0] ? shown.up[0] / shown.nup[0] : 0, up_real = shown.nup[1] ? shown.up[1] / shown.nup[1] : 0;
    memset(shown.n, 0, sizeof shown.n);
    memset(shown.up, 0, sizeof shown.up);
    memset(shown.nup, 0, sizeof shown.nup);
    pthread_mutex_unlock(&shown_mu);
    RN_LOG("frame generation: on screen in %.1f s: %u real, %u generated (%.1f fps shown), up %.1f ms and %.1f ms; game frame %.1f ms\n",
           now - since, real, made, (real + made) / (now - since), up_real * 1000, up_made * 1000, frame_seconds * 1000);
    since = now;
}

// ---- the presenter's thread ----
// tex into the layer's next drawable, shown once the frame before it has been up for hold seconds
static void show(CAMetalLayer *layer, id<MTLTexture> tex, bool generated, double hold) {
    static id<MTL4CommandAllocator> allocator;
    static id<MTL4CommandBuffer> cb;
    if (!cb) {
        allocator = [device() newCommandAllocator];
        cb = [device() newCommandBuffer];
    }
    id<CAMetalDrawable> d = [layer nextDrawable];
    if (!d) return;
    id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)rn_mtl_queue4_present();
    [allocator reset];
    [cb beginCommandBufferWithAllocator:allocator];
    id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
    MTLSize size = MTLSizeMake(MIN(tex.width, d.texture.width), MIN(tex.height, d.texture.height), 1);
    [e copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:size
             toTexture:d.texture destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [e endEncoding];
    [cb endCommandBuffer];
    [q waitForDrawable:d];
    [q commit:&cb count:1];
    [q signalDrawable:d];
    [q signalEvent:copied_event value:++copied];
    rn_fg_count((__bridge void *)d, generated, hold / HOLD_PART);
    [d presentAfterMinimumDuration:hold];
    // the allocator, and the pair's texture, are free again after this
    if (![copied_event waitUntilSignaledValue:copied timeoutMS:WAIT_MS])
        RN_LOG("frame generation: the copy to the screen took over a second\n");
}
static void *presenter(void *arg) {
    (void)arg;
    pthread_setname_np("frame generation");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    while (true) {
        pthread_mutex_lock(&mu);
        while (!waiting) pthread_cond_wait(&changed, &mu);
        Pair p = pairs[next_out];
        pthread_mutex_unlock(&mu);
        @autoreleasepool {
            CAMetalLayer *layer = (__bridge CAMetalLayer *)p.layer;
            [written_event waitUntilSignaledValue:p.ready timeoutMS:WAIT_MS];
            show(layer, (__bridge id<MTLTexture>)p.tex[0], true, p.hold);
            show(layer, (__bridge id<MTLTexture>)p.tex[1], false, p.hold);
        }
        pthread_mutex_lock(&mu);
        CFRelease(pairs[next_out].layer);
        pairs[next_out].layer = NULL;
        next_out = (next_out + 1) % PAIRS;
        waiting--;
        pthread_cond_broadcast(&changed);
        pthread_mutex_unlock(&mu);
    }
    return NULL;
}

// ---- the engine's side ----
// RT_RN_FG_THREAD=0, or the file fgthread holding 0 (read as the game runs): on the engine's thread, as before
bool rn_fg_threaded(void) {
    static int on = -1;
    static uint32_t polls;
    if (on < 0) {
        const char *e = getenv("RT_RN_FG_THREAD");
        on = rn_mtl_queue4_present() && !(e && !strcmp(e, "0"));
    }
    if (rn_mtl_queue4_present() && ++polls % 120 == 0) {
        static char path[512];
        if (!path[0]) snprintf(path, sizeof path, "%s/Library/Caches/DOOMTheDarkAges-recomp/fgthread", getenv("HOME") ? getenv("HOME") : "/tmp");
        FILE *f = fopen(path, "r");
        int v;
        if (f) {
            if (fscanf(f, "%d", &v) == 1 && (v != 0) != on) {
                on = v != 0;
                RN_LOG("frame generation: shown from %s (live)\n", on ? "its own thread" : "the engine's thread");
            }
            fclose(f);
        }
    }
    return on;
}

static void *pair_texture(void *old, id<MTLTexture> like) {
    id<MTLTexture> t = (__bridge id<MTLTexture>)old;
    if (t && t.width == like.width && t.height == like.height && t.pixelFormat == like.pixelFormat) return old;
    if (old) rn_defer_retire(old);
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:like.pixelFormat width:like.width height:like.height mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    void *made = RN_RETAIN([device() newTextureWithDescriptor:d]);
    rn_resident(made, true);
    return made;
}

double rn_fg_pair(void *like, void **generated, void **real) {
    static bool started;
    if (!started) {
        started = true;
        written_event = [device() newSharedEvent];
        copied_event = [device() newSharedEvent];
        pthread_t t;
        pthread_create(&t, NULL, presenter, NULL);
        pthread_detach(t);
    }
    uint64_t t0 = rn_now();
    pthread_mutex_lock(&mu);
    while (waiting >= IN_FLIGHT) pthread_cond_wait(&changed, &mu);
    Pair *p = &pairs[next_in];
    pthread_mutex_unlock(&mu);
    uint64_t waited = rn_now() - t0;
    rn_wait_add(RN_WAIT_DRAWABLE, waited);
    for (int i = 0; i < 2; i++) p->tex[i] = pair_texture(p->tex[i], (__bridge id<MTLTexture>)like);
    *generated = p->tex[0];
    *real = p->tex[1];
    return waited / 1e9;
}

void rn_fg_show(void *layer, double frame_seconds) {
    id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)rn_mtl_queue4();
    [q signalEvent:written_event value:++written];
    pthread_mutex_lock(&mu);
    Pair *p = &pairs[next_in];
    p->layer = (void *)CFRetain(layer);
    p->hold = frame_seconds * HOLD_PART;
    p->ready = written;
    next_in = (next_in + 1) % PAIRS;
    waiting++;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&mu);
}

void rn_fg_drain(void) {
    pthread_mutex_lock(&mu);
    while (waiting) pthread_cond_wait(&changed, &mu);
    pthread_mutex_unlock(&mu);
}
