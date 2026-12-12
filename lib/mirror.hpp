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
};
// Render worker, after the native present. `capture` (may be empty) is given an offscreen copy of the mirror
// image in the mirror's encoder before it is submitted, for test captures.
void present(const Frame& frame,
             const std::function<void(const wgpu::CommandEncoder&, const webgpu::TextureWithSampler&)>& capture) noexcept;

} // namespace aurora::mirror
