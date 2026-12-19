#pragma once

#include <aurora/aurora.h>
#include <aurora/math.hpp>
#include <aurora/render_size_limits.hpp>

#include "wgpu.hpp"

#include <array>
#include <cstdint>
#include <string_view>

struct SDL_Window;

namespace aurora::webgpu {
inline constexpr wgpu::TextureFormat NormalBufferFormat = wgpu::TextureFormat::RGB10A2Unorm;
inline constexpr wgpu::TextureFormat RacerMaskFormat = wgpu::TextureFormat::R8Unorm;

struct GraphicsConfig {
  wgpu::SurfaceConfiguration surfaceConfiguration;
  wgpu::TextureFormat depthFormat;
  uint32_t msaaSamples;
  uint16_t textureAnisotropy;
  bool normalBuffer = false;
};
struct TextureWithSampler {
  wgpu::Texture texture;
  wgpu::TextureView view;
  wgpu::Extent3D size;
  wgpu::TextureFormat format;
  wgpu::Sampler sampler;
};
struct Viewport {
  float left;
  float top;
  float width;
  float height;
  float znear;
  float zfar;

  bool operator==(const Viewport& rhs) const {
    return left == rhs.left && top == rhs.top && width == rhs.width && height == rhs.height && znear == rhs.znear &&
           zfar == rhs.zfar;
  }
  bool operator!=(const Viewport& rhs) const { return !(*this == rhs); }
};

extern wgpu::Device g_device;
extern wgpu::Queue g_queue;
extern wgpu::Surface g_surface;
extern wgpu::BackendType g_backendType;
extern GraphicsConfig g_graphicsConfig;
extern TextureWithSampler g_frameBuffer;
extern TextureWithSampler g_frameBufferResolved;
extern TextureWithSampler g_depthBuffer;
extern TextureWithSampler g_normalBuffer;
// Racer mask (night readability, doc 57): an extra scene attachment, R8, at the frame buffer's size and sample
// count, while the option is on (aurora_set_bloom_racer_mask / AURORA_BLOOM_RACER_MASK=1). The bloom reads
// racer_mask_sample_view() (the resolved mask with MSAA).
bool racer_mask_enabled() noexcept;
void set_racer_mask(bool enabled) noexcept;
// Makes the mask textures match the frame buffer; false while the option is off. Recording thread.
bool ensure_racer_mask() noexcept;
const TextureWithSampler& racer_mask() noexcept;
wgpu::TextureView racer_mask_resolve_view() noexcept; // null without MSAA
wgpu::TextureView racer_mask_sample_view() noexcept;
extern wgpu::RenderPipeline g_CopyPipeline;
extern wgpu::RenderPipeline g_CopyDimmedPipeline;
extern wgpu::RenderPipeline g_CopyPremultipliedAlphaPipeline;
extern wgpu::BindGroup g_CopyBindGroup;
extern wgpu::Instance g_instance;
extern wgpu::AdapterInfo g_adapterInfo;
extern bool g_hasCoreFeatures;
extern bool g_bcTexturesSupported;
extern bool g_astcTexturesSupported;
extern bool g_textureComponentSwizzleSupported;
extern bool g_dualSourceBlendingSupported;

bool initialize(AuroraBackend backend, bool allowCpu);
void shutdown();
void release_surface() noexcept;
// Forgets a surface that reported an error, without unconfiguring it, under the surface lock.
void drop_surface() noexcept;
// Name of a software adapter that initialize() skipped, or empty when a hardware adapter was found.
std::string_view ignored_cpu_adapter() noexcept;
bool refresh_surface(bool recreate = true);
void resize_swapchain(uint32_t width, uint32_t height, uint32_t nativeWidth, uint32_t nativeHeight, bool force = false);
TextureWithSampler create_render_texture(uint32_t width, uint32_t height, bool multisampled);
bool enable_normal_buffer();
const TextureWithSampler& present_source() noexcept;
wgpu::BindGroup create_copy_bind_group(const TextureWithSampler& source);
// The XFB copy (opaque, and dimmed by the blend constant) for another output format; null before initialize.
struct CopyPipelines {
  wgpu::RenderPipeline opaque;
  wgpu::RenderPipeline dimmed;
  wgpu::RenderPipeline premultiplied; // an RmlUi layer (premultiplied alpha) blended over the copy
};
CopyPipelines create_copy_pipelines(wgpu::TextureFormat format);
// Capabilities of a surface other than the primary one, on the selected adapter.
wgpu::Status get_surface_capabilities(const wgpu::Surface& surface, wgpu::SurfaceCapabilities* capabilities);
void set_resampler(AuroraSampler sampler) noexcept;
AuroraSampler get_resampler() noexcept;
// On by default: a present source larger than the window is shrunk with the area resampler.
void set_auto_area_downscale(bool enabled) noexcept;
Viewport calculate_present_viewport(uint32_t surface_width, uint32_t surface_height, uint32_t content_width,
                                    uint32_t content_height) noexcept;
Viewport calculate_present_viewport_for_aspect(uint32_t surface_width, uint32_t surface_height,
                                               float content_aspect) noexcept;
// Live MSAA change: request from any thread; applied by apply_pending_msaa at a frame begin.
void request_msaa_samples(uint32_t samples) noexcept;
uint32_t current_msaa_samples() noexcept;
void apply_pending_msaa() noexcept;
// The render size resize_swapchain would use for width x height (the GPU size limit applied).
render_size_limits::Size fit_render_size_to_budget(uint32_t width, uint32_t height) noexcept;
const TextureWithSampler& resample_present_source(const wgpu::CommandEncoder& encoder, const Viewport& viewport,
                                                  const TextureWithSampler& source);
void draw_clear(const wgpu::RenderPassEncoder& pass, bool clearColor, bool clearAlpha, bool clearDepth,
                const Vec4<float>& clearColorValue, float clearDepthValue);

size_t load_from_cache(void const* key, size_t keySize, void* value, size_t valueSize, void* userdata);
void store_to_cache(void const* key, size_t keySize, void const* value, size_t valueSize, void* userdata);
void cache_prune();
void cache_shutdown();

} // namespace aurora::webgpu
