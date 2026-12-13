#pragma once

// Two TV pages drawn into one double-wide canvas (runtime doc 92, stage 2: the per-TV pick pages).
//
// AuroraSetCanvasHalves(true) turns the dual canvas on (window::set_dual_canvas: a double-wide render whose halves go
// to the two windows) while the game keeps seeing a single-wide surface (AuroraGetSurfaceSize), so it lays its pages
// out as before. The runtime then draws the frame twice, sending GXSetDrawHalf(0) before the first pass and
// GXSetDrawHalf(1) before the second (GX_AURORA_DRAW_HALF, in the GX stream, so it stays in order with the draws).
// While a half is set, the game's viewport, scissor and copy sources map into that half of the render target instead
// of across all of it; GXSetDrawHalf(-1) ends that. With no half set (the default) nothing here changes any mapping.

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace aurora::gx::draw_half {

// The half being drawn (0 left, 1 right), or -1. Read and written on the thread that runs the GX stream.
inline int32_t gHalf = -1;
// The game sees a single-wide surface while the canvas is double-wide (AuroraSetCanvasHalves).
inline std::atomic_bool gCanvasHalves{false};

// The x mapping of a logical framebuffer column into the render target: x * scale + offset, inside [lo, hi).
struct XMap {
  float scale = 1.f;
  float offset = 0.f;
  int32_t lo = 0, hi = 0;
};
// A remap of what is drawn next (GXSetDrawRemap, GX_AURORA_DRAW_REMAP), in the frame of the viewport set when it
// starts (the 2D layer's, 608 x 456 in a 640 x 528 framebuffer on the menus): a point at fraction u, v of that
// viewport goes to u * scale + ox, v * scale + oy of it, before the half's mapping. Viewports and scissors set while
// it is on (a 3D kart's) move with it. The runtime draws the other TV's players' controls shrunk into a strip with it
// (doc 92 7.10). Off (the default) changes nothing.
struct Remap {
  bool on = false;
  float scale = 1.f, ox = 0.f, oy = 0.f;
  float left = 0.f, top = 0.f, width = 1.f, height = 1.f; // the frame (logical framebuffer units)
  float x(float v) const noexcept { return left + (v - left) * scale + ox * width; }
  float y(float v) const noexcept { return top + (v - top) * scale + oy * height; }
};
inline Remap gRemap{};

inline XMap x_map(float scaleX, uint32_t targetWidth) noexcept {
  if (gHalf < 0) {
    return {scaleX, 0.f, 0, static_cast<int32_t>(targetWidth)};
  }
  const int32_t half = static_cast<int32_t>(targetWidth / 2);
  const int32_t lo = std::clamp(gHalf, 0, 1) * half;
  return {scaleX * 0.5f, static_cast<float>(lo), lo, lo + half};
}

} // namespace aurora::gx::draw_half
