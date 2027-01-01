#include "../../gx/draw_half.hpp"
#include "dolphin/gx/GXAurora.h"

#include <limits>

#include "__gx.h"
#include "gx.hpp"
#include "../../window.hpp"
#ifdef AURORA_ENABLE_GX
#include "../../mirror.hpp"
#endif

#include "../../gfx/readback/readback.hpp"
#include "../../gx/fifo.hpp"
#include "../../gx/readback.hpp"

static void GXWriteString(const char* label) {
  auto length = strlen(label);

  if (length > std::numeric_limits<u16>::max()) {
    Log.warn("Debug marker size over u16 max, truncating");
    length = std::numeric_limits<u16>::max();
  }

  GX_WRITE_U16(length);
  GX_WRITE_DATA(label, length);
}

void GXPushDebugGroup(const char* label) {
  GX_WRITE_AURORA(GX_AURORA_DEBUG_GROUP_PUSH);
  GXWriteString(label);
}

void GXPopDebugGroup() { GX_WRITE_AURORA(GX_AURORA_DEBUG_GROUP_POP); }

void GXApplyBPReg(u8 reg, u32 value) {
  switch (reg) {
  case 0x45: // draw done
  case 0x47: // token
  case 0x48: // token interrupt
  case 0x52: // EFB copy trigger: copies go through GXCopyTex/GXCopyDisp
    return;
  default:
    GX_WRITE_RAS_REG((static_cast<u32>(reg) << 24) | (value & 0xFFFFFF));
  }
}

void GXInsertDebugMarker(const char* label) {
  GX_WRITE_AURORA(GX_AURORA_DEBUG_MARKER_INSERT);
  GXWriteString(label);
}

void AuroraSetViewportPolicy(AuroraViewportPolicy policy) { aurora::gx::set_viewport_policy(policy); }

void AuroraGetSurfaceSize(u32* width, u32* height) {
  const auto windowSize = aurora::window::get_window_size();
  if (width != nullptr) {
    // Dual display: the game's canvas is the double-wide image (two windows' worth side by side).
    // (Not while the canvas is in halves: each half is the game's whole page, draw_half.hpp.)
    const bool doubled = aurora::window::dual_canvas() && !aurora::gx::draw_half::gCanvasHalves.load(std::memory_order_acquire);
    *width = windowSize.native_fb_width * (doubled ? 2u : 1u);
  }
  if (height != nullptr) {
    *height = windowSize.native_fb_height;
  }
}

void AuroraGetRenderSize(u32* width, u32* height) {
  const auto windowSize = aurora::window::get_window_size();
  if (width != nullptr) {
    *width = windowSize.fb_width;
  }
  if (height != nullptr) {
    *height = windowSize.fb_height;
  }
}

void AuroraSetDualCanvas(bool on) { aurora::window::set_dual_canvas(on); }

void AuroraSetShownCanvasHalf(s32 half) { aurora::window::set_shown_canvas_half(half); }

void AuroraSetCanvasHalves(bool on) {
  aurora::gx::draw_half::gCanvasHalves.store(on, std::memory_order_release);
  aurora::window::set_dual_canvas(on);
}

void GXSetDrawHalf(s32 half) {
  GX_WRITE_AURORA(GX_AURORA_DRAW_HALF);
  GX_WRITE_U32(static_cast<u32>(half));
}

void GXSetDrawRemap(f32 scale, f32 ox, f32 oy) {
  GX_WRITE_AURORA(GX_AURORA_DRAW_REMAP);
  GX_WRITE_F32(scale);
  GX_WRITE_F32(ox);
  GX_WRITE_F32(oy);
}

u32 AuroraDisplayCount() { return aurora::window::display_count(); }

void AuroraSetDualDisplayRequested(bool on) {
#ifdef AURORA_ENABLE_GX
  aurora::mirror::request_dual_display(on);
#else
  (void)on;
#endif
}

void AuroraGXSync() {
  GXFlush();
  aurora::gx::fifo::drain();
}

void AuroraSetDrawsBlocking(bool blocking) {
  GX_WRITE_AURORA(GX_AURORA_SET_DRAWS_BLOCKING);
  GX_WRITE_U8(blocking);
}

void AuroraMarkShadowVolumes() { GX_WRITE_AURORA(GX_AURORA_SHADOW_VOLUMES); }

void AuroraSetShadowViewUp(f32 x, f32 y, f32 z) {
  GX_WRITE_AURORA(GX_AURORA_SHADOW_VIEW_UP);
  GX_WRITE_F32(x);
  GX_WRITE_F32(y);
  GX_WRITE_F32(z);
}

void AuroraSetBloomPhase(u32 phase) {
  GX_WRITE_AURORA(GX_AURORA_BLOOM_PHASE);
  GX_WRITE_U32(phase);
}

void AuroraSetShadowStrength(f32 strength) {
  GX_WRITE_AURORA(GX_AURORA_SHADOW_STRENGTH);
  GX_WRITE_F32(strength);
}

void GXSetViewportRender(f32 left, f32 top, f32 wd, f32 ht, f32 nearz, f32 farz) {
  GX_WRITE_AURORA(GX_AURORA_LOAD_VIEWPORT_RENDER);
  GX_WRITE_F32(left);
  GX_WRITE_F32(top);
  GX_WRITE_F32(wd);
  GX_WRITE_F32(ht);
  GX_WRITE_F32(nearz);
  GX_WRITE_F32(farz);
}

void GXSetScissorRender(u32 left, u32 top, u32 wd, u32 ht) {
  GX_WRITE_AURORA(GX_AURORA_LOAD_SCISSOR_RENDER);
  GX_WRITE_U32(left);
  GX_WRITE_U32(top);
  GX_WRITE_U32(wd);
  GX_WRITE_U32(ht);
}

void GXSetProjectionFull(const void* mtx) {
  const f32* values = reinterpret_cast<const f32*>(mtx);
  GX_WRITE_AURORA(GX_AURORA_LOAD_PROJECTION_FULL);
  for (int i = 0; i < 16; ++i) {
    GX_WRITE_F32(values[i]);
  }
}

void GX2SetPolygonOffset(f32 mFrontOffset, f32 mFrontScale, f32 mBackOffset, f32 mBackScale, f32 mClamp) {
  GX_WRITE_AURORA(GX2_SET_POLYGON_OFFSET);
  GX_WRITE_F32(mFrontOffset);
  GX_WRITE_F32(mFrontScale);
  GX_WRITE_F32(mBackOffset);
  GX_WRITE_F32(mBackScale);
  GX_WRITE_F32(mClamp);
}

void GXCreateFrameBuffer(u32 width, u32 height) {
  GX_WRITE_AURORA(GX_AURORA_BEGIN_OFFSCREEN);
  GX_WRITE_U32(width);
  GX_WRITE_U32(height);
  aurora::gx::fifo::publish();
}

void GXRestoreFrameBuffer() {
  GX_WRITE_AURORA(GX_AURORA_END_OFFSCREEN);
  aurora::gx::fifo::publish();
}

AuroraReadbackStream AuroraReadbackCreateStream() { return aurora::gfx::readback::create_stream(); }

void AuroraReadbackDestroyStream(AuroraReadbackStream stream) { aurora::gfx::readback::destroy_stream(stream); }

GXBool AuroraReadbackCapturePeeks(AuroraReadbackStream stream, const AuroraReadbackPeekRequest* requests, u32 count) {
  return aurora::gx::readback::capture_peeks(stream, requests, count, __gx->alphaRead);
}

GXBool AuroraReadbackCaptureCopies(AuroraReadbackStream stream, const AuroraReadbackCopySrc* srcs, u32 count) {
  return aurora::gx::readback::capture_copies(stream, srcs, count);
}

GXBool AuroraReadbackGet(AuroraReadbackStream stream, AuroraReadbackDest* dests, u32 count) {
  return aurora::gx::readback::get(stream, dests, count);
}
