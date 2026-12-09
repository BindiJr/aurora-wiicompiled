#pragma once

#include "types.hpp"

#include <dolphin/gx/GXEnum.h>

#include <array>

namespace aurora::gfx::tex_copy_conv {

enum class SampleFilter : uint8_t {
  Nearest,
  Linear,
};

struct alignas(16) Uniforms {
  Vec2<float> offset;
  Vec2<float> scale{1.f, 1.f};
  // GX vertical copy filter taps (prev, current, next) and whether the filter is active.
  Vec4<float> copyFilter{0.f, 64.f, 0.f, 0.f};
  // Opaque alpha, filter row stride in texels, clamp UV top and bottom.
  Vec4<float> flags{0.f, 1.f, 0.f, 1.f};
  // x: blur radius in source texels (A8/R8 copies; the shadow mask, doc 55), 0 = none.
  Vec4<float> blur{0.f, 0.f, 0.f, 0.f};
};
static_assert(sizeof(Uniforms) == 64);

struct ConvRequest {
  GXTexFmt fmt;
  GXPixelFmt srcFmt;
  wgpu::TextureView srcView; // View of resolved EFB / offscreen color/depth
  Range uniformRange;        // Uniforms
  TextureHandle dst;         // Destination texture
  SampleFilter sampleFilter = SampleFilter::Nearest;
};

bool needs_conversion(GXTexFmt fmt);

void initialize();
void shutdown();
void run(const wgpu::CommandEncoder& cmd, const ConvRequest& req);
void blit(const wgpu::CommandEncoder& cmd, const ConvRequest& req);

bool snapshot_depth_supported() noexcept;
// Multisampled depth -> a single-sampled Depth32Float view (sample 0), valid until the next call;
// empty when MSAA is off or depth copies are unsupported. With `region`, only that part (plus a two-pixel
// margin for filtered reads) is resolved; the rest of the view is left as it was and must not be read.
wgpu::TextureView resolve_depth(const wgpu::CommandEncoder& cmd, const wgpu::TextureView& msDepth,
                                wgpu::Extent3D size, const ClipRect* region = nullptr);
void snapshot_depth(const wgpu::CommandEncoder& cmd, const wgpu::TextureView& srcDepth, uint32_t msaaSamples,
                    const wgpu::TextureView& dst);

} // namespace aurora::gfx::tex_copy_conv
