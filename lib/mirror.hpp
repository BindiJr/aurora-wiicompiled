#pragma once

// Second-window mirror (doc 86, L4): an optional extra desktop window showing the same native game image as
// the player window, for an audience display. Off unless MKW_MIRROR_WINDOW=1.
//
// Threads: the SDL window is created, shown and destroyed on the main (event) thread; its surface is used
// only by the render worker after the native frame's present. A closed mirror stays closed (no reopen yet).
// Nothing here touches the primary surface, its pacing, its statistics or its recovery.

#include "webgpu/gpu.hpp"

#include <functional>

union SDL_Event;

namespace aurora::mirror {

// Main thread, after webgpu::initialize: opens the window (hidden) and configures its surface. A failure
// only disables the mirror.
void initialize(bool startHidden) noexcept;
// Main thread, with the primary window's show.
void show() noexcept;
// Main thread: true if the event belongs to the mirror window (handled here; never reaches the game).
bool handle_event(const SDL_Event& event) noexcept;
// Main thread, each event poll: destroys the window once the render worker has let go of its surface.
void pump() noexcept;
// Main thread, after the render worker is synchronized and before webgpu::shutdown.
void shutdown() noexcept;

// Render worker: whether present() has anything to do this frame.
bool active() noexcept;

struct Frame {
  webgpu::TextureWithSampler source; // the image the primary showed (display copy or EFB)
  bool black = false;
  float brightness = 1.f;
  float aspect = 0.f; // 0: the source's own aspect
  bool rightHalf = false; // dual display (doc 91): show only the right half of a double-wide source
  // An RmlUi page drawn over the image, in its viewport (premultiplied alpha; rmlui::record_second_frame): the
  // second context's documents, e.g. the runtime's own front end page for the second TV. Empty: nothing.
  wgpu::BindGroup overlay;
};
// Render worker, after the native present. `capture` (may be empty) is given an offscreen copy of the mirror
// image in the mirror's encoder before it is submitted, for test captures.
void present(const Frame& frame,
             const std::function<void(const wgpu::CommandEncoder&, const webgpu::TextureWithSampler&)>& capture) noexcept;

// Dual display (doc 91, L5): MKW_DUAL_DISPLAY=1 opens the mirror window too, and the runtime then renders races
// double-wide (window::set_dual_canvas): the player window shows the left half, the mirror the right half.
bool dual_display_requested() noexcept;
// Any thread: the game's choice of two displays (doc 92 7.12, "How many screens?"), as MKW_DUAL_DISPLAY=1 but from
// the menus. On opens the mirror window at the next event poll if it never opened; off leaves it open (it then shows
// the whole picture, as an audience mirror) and races single-wide.
void request_dual_display(bool on) noexcept;
// Render worker: whether a present source is a double-wide image to split (dual canvas on and the source at
// least 1.5x as wide as a window-shaped one; `windowAspect` 0 means 16:9).
bool is_split_source(const webgpu::TextureWithSampler& source, float windowAspect) noexcept;
// Render worker: the left (half 0) or right (half 1) half of `source`, copied in `encoder` into a texture kept
// for the next frames (one per half). Same format and sampler as the source.
webgpu::TextureWithSampler half_of(const wgpu::CommandEncoder& encoder, const webgpu::TextureWithSampler& source,
                                   int half) noexcept;

} // namespace aurora::mirror
