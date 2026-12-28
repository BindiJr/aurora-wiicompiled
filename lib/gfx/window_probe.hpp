#pragma once

// The final picture of each window, small (glitch recorder, B36): after scaling, menus and overlay, the surface's
// own texture is drawn into a 256x144 image in the present's encoder and read back when the GPU is done (a frame
// or two later, never waited for). Display 0 is the player window, 1 the mirror / second display window. The last
// pictures stay in memory for the runtime's recorder (aurora_get_window_picture). It only reads the surface.
// AURORA_WINDOW_PROBE=0 turns it off (the surfaces are then configured exactly as before).

#include "../webgpu/gpu.hpp"

#include <cstdint>

namespace aurora::gfx::window_probe {

bool enabled() noexcept;
// The usage a surface needs for the probe, added to `usage` when the surface offers it.
wgpu::TextureUsage surface_usage(wgpu::TextureUsage usage, const wgpu::SurfaceCapabilities& caps) noexcept;

// Render worker. Where the game's picture sits in the window (0-1), and whether it is one half of a two-display race.
struct Shown {
  float left = 0.f, top = 0.f, right = 1.f, bottom = 1.f;
  bool half = false;
  bool generated = false;
};
// Testing: AURORA_TEST_BLACK (below), for the whole window. After everything was drawn, before record().
void test_black_window(const wgpu::CommandEncoder& encoder, uint32_t display, const wgpu::TextureView& view) noexcept;
// Testing: AURORA_TEST_BLACK=<what>@<ms>[;<what>@<ms>...]: one present, that many ms after the first, is black in
// `picture` (the game's whole picture), `x0,y0,x1,y1` (that part of it, 0-1), `window` or `second` (that window only,
// after everything was drawn).
void test_black_picture(const wgpu::CommandEncoder& encoder, const webgpu::TextureWithSampler& source) noexcept;

// Records the copy; -1 when off, the surface can't be read, or every buffer is in flight.
int record(const wgpu::CommandEncoder& encoder, uint32_t display, const wgpu::Texture& surface,
           const wgpu::TextureView& view, const Shown& shown) noexcept;
// After the encoder was submitted.
void after_submit(int slot) noexcept;
// Before the device goes.
void shutdown() noexcept;

} // namespace aurora::gfx::window_probe
