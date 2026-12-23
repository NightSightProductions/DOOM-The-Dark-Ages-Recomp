// Frame generation's presenter (rn_framegen.m). All but rn_fg_count are the engine's present thread's to call.
#pragma once
#include <stdint.h>
#include <stdbool.h>

bool rn_fg_threaded(void);   // whether the generated and the real frame are shown from the presenter's thread
// The next pair of textures (id<MTLTexture>, like's size and format) to write the generated and the real frame into.
// Waits while the presenter is two frames behind; returns how long, in seconds.
double rn_fg_pair(void *like, void **generated, void **real);
// Shows that pair in the CAMetalLayer once the work committed so far has run. frame_seconds: the game's frame time.
void rn_fg_show(void *layer, double frame_seconds);
void rn_fg_drain(void);      // waits until every pair handed over has been shown
void rn_fg_count(void *drawable, bool generated, double frame_seconds);   // for the log: before the drawable is presented
uint32_t rn_fg_fps(uint32_t game_fps);   // what the game's FPS counter shows (patches.txt)
