// Bloom (doc 57). The runtime marks the game's bloom passes (EGG::DrawPathBloom::DrawImpl) with
// GX_AURORA_BLOOM_PHASE. With the trace bit set (testing only, MKW_BLOOM_TRACE in the runtime) the draws
// and copies of the pass are logged, which is how doc 57 measured the game's bloom.
//
// Pass 0 of the game's bloom, per screen, copies in this order: the screen (RGBA8, half size), [1 screen:
// a save of the scratch corner], the luminance (I8/IA8), the threshold result (RGBA8, quarter size), the
// ring blurs, and last the glow texture (RGBA8, quarter size) that pass 2 adds to the screen.
//
// Soft threshold ([video] bloom_soft_threshold): right after the threshold copy, that texture is drawn again
// from the game's screen copy with a soft knee on luminance in linear light, instead of the game's
// clamp(2 * (luma - 0.19)) per pixel. The knee sits at the game's half-glow point, so mid-tones no longer
// glow and highlights keep their colour.
//
// Modern blur ([video] bloom_modern_blur): at the end of pass 0 the glow texture is redrawn from the
// threshold texture with a dual-filter blur (4 levels down, 4 up) in linear light (16-bit float levels).
// Every level is a fraction of that screen's size, so the glow is the same share of the screen at 1 and at
// 8 screens. The game's pass 2 still adds it with the course's tint and strength.

#include "gx.hpp"

#include "../gfx/frame.hpp"
#include "../gfx/recording.hpp"
#include "../gfx/texture.hpp"
#include "../webgpu/gpu.hpp"

#include <aurora/gfx.h>
#include <aurora/gfx.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace aurora::gx::bloom {
// Glitch recorder (B36): one bloom pass 0 of this frame (defined at the end, after the light-map code).
void record_bloom_cell(const gfx::ClipRect& rect, float threshold) noexcept;
namespace {
constexpr Module Log{"aurora::gx::bloom"};

std::atomic<bool> sSoftThreshold = false;
std::atomic<bool> sModernBlur = false;

bool env_on(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] == '1';
}
bool soft_threshold() noexcept {
  static const bool sEnv = env_on("AURORA_BLOOM_SOFT");
  return sEnv || sSoftThreshold.load(std::memory_order_relaxed);
}
bool modern_blur() noexcept {
  static const bool sEnv = env_on("AURORA_BLOOM_MODERN");
  return sEnv || sModernBlur.load(std::memory_order_relaxed);
}

constexpr u32 Levels = 4;

// FIFO thread: the copies of the current pass-0 call.
struct PassCopies {
  gfx::TextureHandle capture;   // the game's copy of the screen
  bool luminanceSeen = false;
  gfx::TextureHandle threshold; // the threshold result
  gfx::TextureHandle glow;      // the last RGBA8 copy: the glow texture
};
PassCopies g_pass;
// Keeps the textures a queued task uses alive until it has run (a few frames of 8 screens).
std::deque<gfx::TextureHandle> g_keepAlive;
void keep_alive(const gfx::TextureHandle& tex) {
  g_keepAlive.push_back(tex);
  while (g_keepAlive.size() > 512) {
    g_keepAlive.pop_front();
  }
}

gfx::EncoderTaskId g_softTask = gfx::InvalidEncoderTask;
gfx::EncoderTaskId g_blurTask = gfx::InvalidEncoderTask;

struct SoftParams {
  float knee[4]; // threshold (linear luminance), knee half-width, gain, 0
  // Racer mask (night readability): the screen copy's rectangle in the mask, normalized (x, y, w, h);
  // w <= 0 = no mask.
  float maskRect[4] = {0.f, 0.f, 0.f, 0.f};
};
struct SoftPayload {
  gfx::TextureRef* src;
  gfx::TextureRef* dst;
  gfx::Range params;
  WGPUTextureView mask; // kept alive by g_maskViews; null = none
};
// Masked threshold without the soft threshold: the game's threshold texture times (1 - racer mask).
struct MaskPayload {
  gfx::TextureRef* threshold;
  gfx::Range params;
  WGPUTextureView mask;
};
// FIFO thread: the racer mask's sampled view at the last pass-0 screen copy, and its rectangle there.
std::deque<wgpu::TextureView> g_maskViews;
std::array<float, 4> g_captureMaskRect{};
gfx::ClipRect g_captureRect{}; // the same in render-target pixels (glitch recorder)
WGPUTextureView current_mask_view() {
  if (!webgpu::racer_mask_enabled()) {
    return nullptr;
  }
  auto view = webgpu::racer_mask_sample_view();
  if (!view) {
    return nullptr;
  }
  if (g_maskViews.empty() || g_maskViews.back().Get() != view.Get()) {
    g_maskViews.push_back(view);
    while (g_maskViews.size() > 8) {
      g_maskViews.pop_front();
    }
  }
  return view.Get();
}
struct BlurPayload {
  gfx::TextureRef* src; // threshold texture (gamma)
  gfx::TextureRef* dst; // glow texture (gamma)
};

constexpr const char* kShader = R"(
struct VertexOutput {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

var<private> corners: array<vec2f, 3> = array<vec2f, 3>(vec2f(-1.0, 1.0), vec2f(-1.0, -3.0), vec2f(3.0, 1.0));

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VertexOutput {
    var out: VertexOutput;
    out.pos = vec4f(corners[i], 0.0, 1.0);
    out.uv = corners[i] * vec2f(0.5, -0.5) + vec2f(0.5);
    return out;
}

struct SoftParams {
    knee: vec4f,
    mask_rect: vec4f,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> P: SoftParams;
@group(0) @binding(3) var mask: texture_2d<f32>;

fn to_linear(c: vec3f) -> vec3f { return pow(max(c, vec3f(0.0)), vec3f(2.2)); }
fn to_gamma(c: vec3f) -> vec3f { return pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.2)); }
fn tap(uv: vec2f) -> vec3f { return textureSample(src, samp, uv).rgb; }

// Racer mask over this output texel's footprint (the centre and four taps half a texel out): 1 where a
// light-mapped racer is the visible surface, so the bloom leaves racers out of its source.
fn racer_mask(uv: vec2f) -> f32 {
    if (P.mask_rect.z <= 0.0) {
        return 0.0;
    }
    let h = 0.5 / vec2f(textureDimensions(src));
    let m = P.mask_rect.xy + uv * P.mask_rect.zw;
    let o = h * P.mask_rect.zw;
    var r = textureSampleLevel(mask, samp, m, 0.0).r;
    r = max(r, textureSampleLevel(mask, samp, m + vec2f(-o.x, -o.y), 0.0).r);
    r = max(r, textureSampleLevel(mask, samp, m + vec2f(o.x, -o.y), 0.0).r);
    r = max(r, textureSampleLevel(mask, samp, m + vec2f(-o.x, o.y), 0.0).r);
    r = max(r, textureSampleLevel(mask, samp, m + vec2f(o.x, o.y), 0.0).r);
    return clamp(r, 0.0, 1.0);
}

// Soft threshold: the game's own ramp, (c - threshold) * slope per channel and clamped (P.knee.x threshold, .y slope,
// as the game's TEV stage has them), with its lower corner rounded off by a quadratic knee half a ramp unit wide.
// So it never lets more of the picture glow than the game's threshold does (the earlier luminance knee in linear
// light, scaled by 1 / (1 - threshold), flooded bright courses such as DK Summit: everything above mid grey glowed
// at up to 9x).
fn knee_ramp(x: vec3f) -> vec3f {
    let h = 0.5;
    let q = clamp(x + vec3f(h), vec3f(0.0), vec3f(2.0 * h));
    return clamp(max(q * q / (4.0 * h), x), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_soft(in: VertexOutput) -> @location(0) vec4f {
    let c = tap(in.uv);
    let keep = 1.0 - racer_mask(in.uv);
    return vec4f(knee_ramp((c - vec3f(P.knee.x)) * P.knee.y) * keep, 1.0);
}

// The game's own threshold result with racers left out (racer mask without the soft threshold).
@fragment
fn fs_mask(in: VertexOutput) -> @location(0) vec4f {
    let s = textureSample(src, samp, in.uv);
    return vec4f(s.rgb * (1.0 - racer_mask(in.uv)), s.a);
}

// Dual-filter downsample: the centre and four diagonal bilinear taps (one source texel out).
fn down(uv: vec2f) -> vec3f {
    let o = 1.0 / vec2f(textureDimensions(src));
    return (tap(uv) * 4.0 + tap(uv + vec2f(-o.x, -o.y)) + tap(uv + vec2f(o.x, -o.y)) +
            tap(uv + vec2f(-o.x, o.y)) + tap(uv + vec2f(o.x, o.y))) / 8.0;
}

@fragment
fn fs_down_first(in: VertexOutput) -> @location(0) vec4f {
    let o = 1.0 / vec2f(textureDimensions(src));
    let s = to_linear(tap(in.uv)) * 4.0 + to_linear(tap(in.uv + vec2f(-o.x, -o.y))) +
            to_linear(tap(in.uv + vec2f(o.x, -o.y))) + to_linear(tap(in.uv + vec2f(-o.x, o.y))) +
            to_linear(tap(in.uv + vec2f(o.x, o.y)));
    return vec4f(s / 8.0, 1.0);
}

@fragment
fn fs_down(in: VertexOutput) -> @location(0) vec4f {
    return vec4f(down(in.uv), 1.0);
}

// Dual-filter upsample: a tent of eight bilinear taps around the pixel.
fn up(uv: vec2f) -> vec3f {
    let o = 1.0 / vec2f(textureDimensions(src));
    return (tap(uv + vec2f(-2.0 * o.x, 0.0)) + tap(uv + vec2f(2.0 * o.x, 0.0)) +
            tap(uv + vec2f(0.0, -2.0 * o.y)) + tap(uv + vec2f(0.0, 2.0 * o.y)) +
            2.0 * (tap(uv + vec2f(-o.x, o.y)) + tap(uv + vec2f(o.x, o.y)) +
                   tap(uv + vec2f(-o.x, -o.y)) + tap(uv + vec2f(o.x, -o.y)))) / 12.0;
}

@fragment
fn fs_up(in: VertexOutput) -> @location(0) vec4f {
    return vec4f(up(in.uv), 1.0);
}

// The glow's strength follows the course (bright-fix, Dec 10, 2026): the game's own glow texture and the threshold
// texture are each brought down the same 4 levels; fs_ratio averages the smallest levels and writes how much light
// the game's glow holds per unit of thresholded light (its ring weights, from the course's bloom file). A fixed gain
// here (0.6) ignored the course: DK Summit asks for a faint cyan glow and got a full-screen cyan wash.
fn mean_of(t: texture_2d<f32>) -> vec3f {
    let d = textureDimensions(t);
    var s = vec3f(0.0);
    for (var y = 0u; y < d.y; y = y + 1u) {
        for (var x = 0u; x < d.x; x = x + 1u) {
            s = s + textureLoad(t, vec2u(x, y), 0).rgb;
        }
    }
    return s / f32(max(d.x * d.y, 1u));
}

@fragment
fn fs_ratio(in: VertexOutput) -> @location(0) vec4f {
    let w = vec3f(0.2126, 0.7152, 0.0722);
    let game = dot(mean_of(src), w);
    let thr = dot(mean_of(mask), w);
    return vec4f(vec3f(select(0.0, clamp(game / thr, 0.0, 4.0), thr > 1e-5)), 1.0);
}

// Last step: the sum of the levels, averaged, times the course's ratio (binding 3), back to the game's gamma for its
// pass 2. Same light as the game's glow, a tighter shape.
@fragment
fn fs_final(in: VertexOutput) -> @location(0) vec4f {
    let ratio = textureLoad(mask, vec2u(0u, 0u), 0).r;
    let c = up(in.uv) / 4.0 * ratio;
    return vec4f(to_gamma(min(c, vec3f(1.0))), 1.0);
}

// Light maps (lightmap section below): a plain copy into scratch, then the light map redrawn from it.
@fragment
fn fs_lm_copy(in: VertexOutput) -> @location(0) vec4f {
    return textureSample(src, samp, in.uv);
}

// P.knee: x = mode, y = gain, z = rim width (power), w = rim strength. The light map is indexed by the
// view-space normal (u, v) = n.xy * 0.5 + 0.5, so the facing term n.z is a function of the radius.
@fragment
fn fs_lm(in: VertexOutput) -> @location(0) vec4f {
    let s = textureSample(src, samp, in.uv);
    let mode = P.knee.x;
    var c = s.rgb;
    let p = in.uv * 2.0 - vec2f(1.0);
    let nz = sqrt(max(1.0 - dot(p, p), 0.0));
    if (mode < 1.5) {
        c = vec3f(0.5);
    } else if (mode < 2.5) {
        c = c * P.knee.y;
    } else if (mode < 3.5) {
        // the facing value (centre of the map) everywhere: no rim at all
        c = textureSample(src, samp, vec2f(0.5)).rgb;
    } else if (mode > 4.5) {
        // soft: the light map's highlights rolled off in linear light (shoulder from knee k to limit L),
        // so the lift that keeps racers readable stays and the hot, saturated top end goes
        let k = P.knee.y;
        let L = max(P.knee.z, k + 0.01);
        let x = to_linear(c);
        let y = select(x, vec3f(k) + (L - k) * (vec3f(1.0) - exp(-(x - vec3f(k)) / (L - k))), x > vec3f(k));
        c = to_gamma(y);
    } else {
        // the facing value, scaled, plus a narrow fresnel rim in the map's own edge colour
        let centre = to_linear(textureSample(src, samp, vec2f(0.5)).rgb);
        let rim = pow(1.0 - nz, P.knee.z) * P.knee.w;
        c = to_gamma(centre * P.knee.y + vec3f(rim));
    }
    return vec4f(min(c, vec3f(1.0)), s.a);
}
)";

// Render worker only.
enum class Kind : u8 { Soft, DownFirst, Down, Up, Final, LmCopy, Lm, Mask, Ratio };
struct PipelineEntry {
  Kind kind;
  wgpu::TextureFormat format;
  wgpu::RenderPipeline pipeline;
};
std::vector<PipelineEntry> g_pipelines;
wgpu::ShaderModule g_module;
wgpu::BindGroupLayout g_layout;
wgpu::PipelineLayout g_pipelineLayout;
wgpu::Sampler g_sampler;
wgpu::Buffer g_dummyUniform;
wgpu::TextureView g_dummyMask; // 1x1 black, for passes without the racer mask
struct LevelSet {
  uint32_t width;
  uint32_t height;
  uint32_t slot; // 0 the threshold's levels, 1 the game glow's (its average)
  std::array<wgpu::Texture, Levels> textures;
  std::array<wgpu::TextureView, Levels> views;
};
std::deque<LevelSet> g_levels; // a deque: encode_blur holds two sets at once, and adding one must not move the other
wgpu::TextureView g_ratioView; // 1x1: the game glow's light per unit of thresholded light

void init_shared(const wgpu::Device& device) {
  if (g_module) {
    return;
  }
  wgpu::ShaderSourceWGSL source{};
  source.code = kShader;
  const wgpu::ShaderModuleDescriptor moduleDesc{.nextInChain = &source, .label = "Bloom"};
  g_module = device.CreateShaderModule(&moduleDesc);
  const std::array<wgpu::BindGroupLayoutEntry, 4> entries{{
      {.binding = 0,
       .visibility = wgpu::ShaderStage::Fragment,
       .texture = {.sampleType = wgpu::TextureSampleType::Float, .viewDimension = wgpu::TextureViewDimension::e2D}},
      {.binding = 1, .visibility = wgpu::ShaderStage::Fragment, .sampler = {.type = wgpu::SamplerBindingType::Filtering}},
      {.binding = 2,
       .visibility = wgpu::ShaderStage::Fragment,
       .buffer = {.type = wgpu::BufferBindingType::Uniform, .minBindingSize = sizeof(SoftParams)}},
      {.binding = 3,
       .visibility = wgpu::ShaderStage::Fragment,
       .texture = {.sampleType = wgpu::TextureSampleType::Float, .viewDimension = wgpu::TextureViewDimension::e2D}},
  }};
  const wgpu::BindGroupLayoutDescriptor layoutDesc{.label = "Bloom", .entryCount = entries.size(), .entries = entries.data()};
  g_layout = device.CreateBindGroupLayout(&layoutDesc);
  const wgpu::PipelineLayoutDescriptor plDesc{.bindGroupLayoutCount = 1, .bindGroupLayouts = &g_layout};
  g_pipelineLayout = device.CreatePipelineLayout(&plDesc);
  const wgpu::SamplerDescriptor samplerDesc{
      .label = "Bloom",
      .addressModeU = wgpu::AddressMode::ClampToEdge,
      .addressModeV = wgpu::AddressMode::ClampToEdge,
      .magFilter = wgpu::FilterMode::Linear,
      .minFilter = wgpu::FilterMode::Linear,
  };
  g_sampler = device.CreateSampler(&samplerDesc);
  const wgpu::BufferDescriptor bufDesc{.label = "Bloom dummy uniform",
                                       .usage = wgpu::BufferUsage::Uniform,
                                       .size = 256};
  g_dummyUniform = device.CreateBuffer(&bufDesc);
  const wgpu::TextureDescriptor maskDesc{
      .label = "Bloom no racer mask",
      .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment,
      .size = {1, 1, 1},
      .format = wgpu::TextureFormat::R8Unorm,
  };
  g_dummyMask = device.CreateTexture(&maskDesc).CreateView();
}

wgpu::RenderPipeline pipeline_for(const wgpu::Device& device, Kind kind, wgpu::TextureFormat format) {
  for (const auto& e : g_pipelines) {
    if (e.kind == kind && e.format == format) {
      return e.pipeline;
    }
  }
  const char* entry = "fs_down";
  switch (kind) {
  case Kind::Soft: entry = "fs_soft"; break;
  case Kind::DownFirst: entry = "fs_down_first"; break;
  case Kind::Down: entry = "fs_down"; break;
  case Kind::Up: entry = "fs_up"; break;
  case Kind::Final: entry = "fs_final"; break;
  case Kind::LmCopy: entry = "fs_lm_copy"; break;
  case Kind::Lm: entry = "fs_lm"; break;
  case Kind::Mask: entry = "fs_mask"; break;
  case Kind::Ratio: entry = "fs_ratio"; break;
  }
  // The up steps add onto the level below (which holds that level's downsample).
  const wgpu::BlendState add{
      .color = {.operation = wgpu::BlendOperation::Add, .srcFactor = wgpu::BlendFactor::One, .dstFactor = wgpu::BlendFactor::One},
      .alpha = {.operation = wgpu::BlendOperation::Add, .srcFactor = wgpu::BlendFactor::Zero, .dstFactor = wgpu::BlendFactor::One},
  };
  const wgpu::ColorTargetState target{.format = format, .blend = kind == Kind::Up ? &add : nullptr};
  const wgpu::FragmentState fragment{.module = g_module, .entryPoint = entry, .targetCount = 1, .targets = &target};
  const wgpu::RenderPipelineDescriptor desc{
      .label = "Bloom",
      .layout = g_pipelineLayout,
      .vertex = {.module = g_module, .entryPoint = "vs_main"},
      .primitive = {.topology = wgpu::PrimitiveTopology::TriangleList},
      .fragment = &fragment,
  };
  auto pipeline = device.CreateRenderPipeline(&desc);
  g_pipelines.push_back({kind, format, pipeline});
  return pipeline;
}

void run_pass(const wgpu::Device& device, const wgpu::CommandEncoder& cmd, Kind kind, const wgpu::TextureView& src,
              const wgpu::TextureView& dst, wgpu::TextureFormat dstFormat, bool load, const wgpu::Buffer& uniform,
              gfx::Range params, WGPUTextureView mask = nullptr) {
  const std::array<wgpu::BindGroupEntry, 4> entries{{
      {.binding = 0, .textureView = src},
      {.binding = 1, .sampler = g_sampler},
      {.binding = 2, .buffer = uniform, .offset = params.offset, .size = sizeof(SoftParams)},
      {.binding = 3, .textureView = mask != nullptr ? wgpu::TextureView{mask} : g_dummyMask},
  }};
  const wgpu::BindGroupDescriptor bgDesc{.label = "Bloom", .layout = g_layout, .entryCount = entries.size(), .entries = entries.data()};
  const auto bindGroup = device.CreateBindGroup(&bgDesc);
  const wgpu::RenderPassColorAttachment att{
      .view = dst,
      .loadOp = load ? wgpu::LoadOp::Load : wgpu::LoadOp::Clear,
      .storeOp = wgpu::StoreOp::Store,
      .clearValue = {0.0, 0.0, 0.0, 1.0},
  };
  const wgpu::RenderPassDescriptor rpDesc{.label = "Bloom", .colorAttachmentCount = 1, .colorAttachments = &att};
  const auto pass = cmd.BeginRenderPass(&rpDesc);
  pass.SetPipeline(pipeline_for(device, kind, dstFormat));
  pass.SetBindGroup(0, bindGroup);
  pass.Draw(3);
  pass.End();
}

void encode_soft(const gfx::EncoderTaskContext& ctx, const wgpu::CommandEncoder& cmd, const void* payload, size_t,
                 void*) {
  const auto& p = *static_cast<const SoftPayload*>(payload);
  if (p.src == nullptr || p.dst == nullptr) {
    return;
  }
  init_shared(ctx.device);
  run_pass(ctx.device, cmd, Kind::Soft, p.src->sampleTextureView, p.dst->attachmentTextureView, p.dst->format, false,
           ctx.uniformBuffer, p.params, p.mask);
}

// Render worker only: scratch copies of threshold textures for the masked threshold.
struct MaskScratch {
  uint32_t width;
  uint32_t height;
  wgpu::TextureView view;
};
std::vector<MaskScratch> g_maskScratch;

void encode_mask(const gfx::EncoderTaskContext& ctx, const wgpu::CommandEncoder& cmd, const void* payload, size_t,
                 void*) {
  const auto& p = *static_cast<const MaskPayload*>(payload);
  if (p.threshold == nullptr || p.mask == nullptr) {
    return;
  }
  init_shared(ctx.device);
  const uint32_t w = p.threshold->size.width;
  const uint32_t h = p.threshold->size.height;
  wgpu::TextureView scratch;
  for (const auto& s : g_maskScratch) {
    if (s.width == w && s.height == h) {
      scratch = s.view;
    }
  }
  if (!scratch) {
    const wgpu::TextureDescriptor desc{
        .label = "Bloom mask scratch",
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment,
        .size = {w, h, 1},
        .format = wgpu::TextureFormat::RGBA16Float,
    };
    scratch = ctx.device.CreateTexture(&desc).CreateView();
    if (g_maskScratch.size() >= 16) {
      g_maskScratch.erase(g_maskScratch.begin());
    }
    g_maskScratch.push_back({w, h, scratch});
  }
  run_pass(ctx.device, cmd, Kind::LmCopy, p.threshold->sampleTextureView, scratch, wgpu::TextureFormat::RGBA16Float,
           false, g_dummyUniform, gfx::Range{});
  run_pass(ctx.device, cmd, Kind::Mask, scratch, p.threshold->attachmentTextureView, p.threshold->format, false,
           ctx.uniformBuffer, p.params, p.mask);
}
gfx::EncoderTaskId g_maskTask = gfx::InvalidEncoderTask;

LevelSet& levels_for(const wgpu::Device& device, uint32_t width, uint32_t height, uint32_t slot = 0) {
  for (auto& set : g_levels) {
    if (set.width == width && set.height == height && set.slot == slot) {
      return set;
    }
  }
  LevelSet set{.width = width, .height = height, .slot = slot};
  uint32_t w = width;
  uint32_t h = height;
  for (u32 i = 0; i < Levels; ++i) {
    w = std::max(w / 2, 1u);
    h = std::max(h / 2, 1u);
    const wgpu::TextureDescriptor desc{
        .label = "Bloom level",
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment,
        .size = {w, h, 1},
        .format = wgpu::TextureFormat::RGBA16Float,
    };
    set.textures[i] = device.CreateTexture(&desc);
    set.views[i] = set.textures[i].CreateView();
  }
  if (g_levels.size() >= 16) {
    g_levels.erase(g_levels.begin());
  }
  g_levels.push_back(std::move(set));
  return g_levels.back();
}

void encode_blur(const gfx::EncoderTaskContext& ctx, const wgpu::CommandEncoder& cmd, const void* payload, size_t,
                 void*) {
  const auto& p = *static_cast<const BlurPayload*>(payload);
  if (p.src == nullptr || p.dst == nullptr) {
    return;
  }
  init_shared(ctx.device);
  // Copies of the views (counted handles): fetching the second set below may drop an old set from the list.
  const auto set = levels_for(ctx.device, p.src->size.width, p.src->size.height);
  const auto f16 = wgpu::TextureFormat::RGBA16Float;
  const gfx::Range none{};
  run_pass(ctx.device, cmd, Kind::DownFirst, p.src->sampleTextureView, set.views[0], f16, false, g_dummyUniform, none);
  for (u32 i = 1; i < Levels; ++i) {
    run_pass(ctx.device, cmd, Kind::Down, set.views[i - 1], set.views[i], f16, false, g_dummyUniform, none);
  }
  // The game's glow, brought down the same way before it is replaced: its average sets the strength.
  const auto gameSet = levels_for(ctx.device, p.dst->size.width, p.dst->size.height, 1);
  run_pass(ctx.device, cmd, Kind::DownFirst, p.dst->sampleTextureView, gameSet.views[0], f16, false, g_dummyUniform, none);
  for (u32 i = 1; i < Levels; ++i) {
    run_pass(ctx.device, cmd, Kind::Down, gameSet.views[i - 1], gameSet.views[i], f16, false, g_dummyUniform, none);
  }
  if (!g_ratioView) {
    const wgpu::TextureDescriptor desc{
        .label = "Bloom glow ratio",
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment,
        .size = {1, 1, 1},
        .format = f16,
    };
    g_ratioView = ctx.device.CreateTexture(&desc).CreateView();
  }
  run_pass(ctx.device, cmd, Kind::Ratio, gameSet.views[Levels - 1], g_ratioView, f16, false, g_dummyUniform, none,
           set.views[Levels - 1].Get());
  for (u32 i = Levels - 1; i > 0; --i) {
    run_pass(ctx.device, cmd, Kind::Up, set.views[i], set.views[i - 1], f16, true, g_dummyUniform, none);
  }
  run_pass(ctx.device, cmd, Kind::Final, set.views[0], p.dst->attachmentTextureView, p.dst->format, false,
           g_dummyUniform, none, g_ratioView.Get());
}

float tev_scale(GXTevScale scale) {
  switch (scale) {
  case GX_CS_SCALE_2: return 2.f;
  case GX_CS_SCALE_4: return 4.f;
  case GX_CS_DIVIDE_2: return 0.5f;
  default: return 1.f;
  }
}

bool usable(const gfx::TextureHandle& tex) {
  return tex && tex->attachmentTextureView && tex->sampleTextureView && tex->size.width > 0 && tex->size.height > 0;
}

void on_threshold_copy() {
  const bool soft = soft_threshold();
  const WGPUTextureView mask = current_mask_view();
  if ((!soft && mask == nullptr) || !usable(g_pass.capture) || !usable(g_pass.threshold) || gfx::is_offscreen()) {
    return;
  }
  if (!soft) {
    // Racer mask alone: the game's threshold result times (1 - mask), through a scratch copy.
    if (g_maskTask == gfx::InvalidEncoderTask) {
      g_maskTask = gfx::register_encoder_task_type({.label = "Bloom racer mask", .callback = &encode_mask, .replayInInterpolatedFrames = true});
      if (g_maskTask == gfx::InvalidEncoderTask) {
        return;
      }
    }
    SoftParams params{};
    std::copy(g_captureMaskRect.begin(), g_captureMaskRect.end(), params.maskRect);
    const MaskPayload payload{g_pass.threshold.get(),
                              gfx::push_uniform(reinterpret_cast<const uint8_t*>(&params), sizeof(params)), mask};
    keep_alive(g_pass.threshold);
    gfx::push_encoder_task_from_fifo(g_maskTask, &payload, sizeof(payload));
    return;
  }
  if (g_softTask == gfx::InvalidEncoderTask) {
    g_softTask = gfx::register_encoder_task_type({.label = "Bloom soft threshold", .callback = &encode_soft, .replayInInterpolatedFrames = true});
    if (g_softTask == gfx::InvalidEncoderTask) {
      return;
    }
  }
  // The game's threshold draw is still the current state: K0 = threshold, stage 0 scale = slope.
  const float t = std::clamp(g_gxState.kcolors[0].x(), 0.f, 1.f);
  const float slope = tev_scale(g_gxState.tevStages[0].colorOp.scale);
  SoftParams params{{t, slope, 0.f, 0.f}};
  if (mask != nullptr) {
    std::copy(g_captureMaskRect.begin(), g_captureMaskRect.end(), params.maskRect);
  }
  const SoftPayload payload{g_pass.capture.get(), g_pass.threshold.get(),
                            gfx::push_uniform(reinterpret_cast<const uint8_t*>(&params), sizeof(params)), mask};
  keep_alive(g_pass.capture);
  keep_alive(g_pass.threshold);
  gfx::push_encoder_task_from_fifo(g_softTask, &payload, sizeof(payload));
}

void on_pass_end() {
  if (!modern_blur() || !usable(g_pass.threshold) || !usable(g_pass.glow) || g_pass.glow == g_pass.threshold ||
      gfx::is_offscreen()) {
    return;
  }
  if (g_blurTask == gfx::InvalidEncoderTask) {
    g_blurTask = gfx::register_encoder_task_type({.label = "Bloom blur", .callback = &encode_blur, .replayInInterpolatedFrames = true});
    if (g_blurTask == gfx::InvalidEncoderTask) {
      return;
    }
  }
  const BlurPayload payload{g_pass.threshold.get(), g_pass.glow.get()};
  keep_alive(g_pass.threshold);
  keep_alive(g_pass.glow);
  gfx::push_encoder_task_from_fifo(g_blurTask, &payload, sizeof(payload));
}
} // namespace

void set_phase(u32 phase) noexcept {
  const u32 previous = gPhase & 0xFFu;
  gPhase = phase;
  if (tracing()) {
    Log.info("bloom phase {}", phase & 0xFFu);
  }
  if (previous == 0 && (phase & 0xFFu) == PhaseNone) {
    on_pass_end();
  }
  if ((phase & 0xFFu) == 0) {
    g_pass = {};
  }
  // Racer key light (G7): the TEV registers' uniform changes on entering and leaving a light-map draw.
  if (previous == lightmap::PhaseDraw || (phase & 0xFFu) == lightmap::PhaseDraw) {
    g_gxState.dirty |= DirtyUniform;
  }
}

void after_copy(const gfx::TextureHandle& tex, GXTexFmt format) noexcept {
  if ((gPhase & 0xFFu) != 0 || !tex) {
    return;
  }
  if (format == GX_TF_I8 || format == GX_TF_IA8 || format == GX_CTF_R8) {
    g_pass.luminanceSeen = true;
    return;
  }
  if (format != GX_TF_RGBA8) {
    return;
  }
  if (!g_pass.capture) {
    g_pass.capture = tex;
    // Where this screen copy sits in the racer mask (same size as the frame buffer).
    const auto rect = map_logical_scissor(g_gxState.texCopySrc);
    g_captureRect = rect;
    const auto& fb = webgpu::g_frameBuffer.size;
    if (fb.width > 0 && fb.height > 0) {
      g_captureMaskRect = {static_cast<float>(rect.x) / fb.width, static_cast<float>(rect.y) / fb.height,
                           static_cast<float>(rect.width) / fb.width, static_cast<float>(rect.height) / fb.height};
    }
  } else if (g_pass.luminanceSeen && !g_pass.threshold) {
    g_pass.threshold = tex;
    // The game's threshold draw is still the current state: K0 = threshold (glitch recorder, B36).
    record_bloom_cell(g_captureRect, g_gxState.kcolors[0].x());
    on_threshold_copy();
  }
  g_pass.glow = tex;
}

void trace_draw(u32 prim, u32 vtxCount) noexcept {
  const auto& s = g_gxState;
  const auto& vp = s.logicalViewport;
  std::string line = fmt::format("draw prim {:#x} n {} vp {},{} {}x{} blend {} src {} dst {} op {} cu {} au {} tev {}",
                                 prim, vtxCount, vp.left, vp.top, vp.width, vp.height, static_cast<int>(s.blendMode),
                                 static_cast<int>(s.blendFacSrc), static_cast<int>(s.blendFacDst),
                                 static_cast<int>(s.blendOp), s.colorUpdate, s.alphaUpdate, s.numTevStages);
  for (u32 i = 0; i < s.numTevStages; ++i) {
    const auto& t = s.tevStages[i];
    line += fmt::format(" | s{} map {} tc {} c({},{},{},{}) op {} sc {} b {} out {} a({},{},{},{}) aop {} kc {} ka {}", i,
                        static_cast<int>(t.texMapId), static_cast<int>(t.texCoordId), static_cast<int>(t.colorPass.a),
                        static_cast<int>(t.colorPass.b), static_cast<int>(t.colorPass.c),
                        static_cast<int>(t.colorPass.d), static_cast<int>(t.colorOp.op),
                        static_cast<int>(t.colorOp.scale), static_cast<int>(t.colorOp.bias),
                        static_cast<int>(t.colorOp.outReg), static_cast<int>(t.alphaPass.a),
                        static_cast<int>(t.alphaPass.b), static_cast<int>(t.alphaPass.c),
                        static_cast<int>(t.alphaPass.d), static_cast<int>(t.alphaOp.op), static_cast<int>(t.kcSel),
                        static_cast<int>(t.kaSel));
  }
  for (u32 i = 0; i < 4; ++i) {
    const auto& k = s.kcolors[i];
    line += fmt::format(" | k{} {:.3f},{:.3f},{:.3f},{:.3f}", i, k.x(), k.y(), k.z(), k.w());
  }
  for (u32 i = 0; i < 4; ++i) {
    const auto& c = s.colorRegs[i];
    line += fmt::format(" | c{} {:.3f},{:.3f},{:.3f},{:.3f}", i, c.x(), c.y(), c.z(), c.w());
  }
  for (u32 i = 0; i < 8; ++i) {
    const auto& tex = s.loadedTextures[i];
    if (tex.width() == 0 || tex.image0 == UINT32_MAX) {
      continue;
    }
    line += fmt::format(" | t{} {}x{} f{} @{}", i, tex.width(), tex.height(), tex.mFormat, tex.data);
  }
  for (u32 i = 0; i < s.numTexGens; ++i) {
    const auto& tcg = s.tcgs[i];
    if (tcg.mtx == GX_IDENTITY) {
      continue;
    }
    const auto idx = (static_cast<u32>(tcg.mtx) - GX_TEXMTX0) / 3;
    line += fmt::format(" | g{} mtx {}", i, static_cast<int>(tcg.mtx));
    if (idx >= s.texMtxs.size()) {
      continue;
    }
    const auto& m = s.texMtxs[idx];
    line += fmt::format(" | m{} s {:.4f},{:.4f} t {:.5f},{:.5f}", i, m.m0.x(), m.m1.y(), m.m0.z(), m.m1.z());
  }
  Log.info("{}", line);
}

void trace_copy(const void* dest, bool clear) noexcept {
  const auto& s = g_gxState;
  Log.info("copy src {},{} {}x{} dst {}x{} fmt {} clear {} @{}", s.texCopySrc.x, s.texCopySrc.y, s.texCopySrc.width,
           s.texCopySrc.height, s.texCopyDstWidth, s.texCopyDstHeight, static_cast<int>(s.texCopyFmt), clear, dest);
}
} // namespace aurora::gx::bloom

// Light maps (doc 57, night readability). Karts and drivers are lit through EGG's light textures: per screen,
// EGG::LightTexture::Draw renders the course's light set onto a disc of normals and CopyFromEFB copies it;
// materials then sample it with a normal-based texgen. The runtime marks those copies (bloom phase
// lightmap::PhaseCopy) and, when a mode is on, the copy is redrawn right after it is made:
//   1 flat grey (diagnostic), 2 scaled by gain (diagnostic), 3 the facing value everywhere (no rim),
//   4 the facing value x gain plus a narrow fresnel rim, 5 soft (highlights rolled off in linear light).
// Moonview (Dec 10, 2026): two 32x32 RGBA8 light maps per screen; drivers sample them with a normalized
// GX_TG_NRM texgen (texmtx 30/33/36, post 64/67/70), on top of a lit channel with a warm ambient.
// The per-pixel lookup of those texgens is ShaderConfig::pixelNrmTexgen (shader.cpp).
// AURORA_LIGHTMAP_TRACE=N logs the first N light-map copies and the first N draws that sample one.
namespace aurora::gx::lightmap {
namespace {
constexpr Module Log{"aurora::gx::lightmap"};

std::atomic<int> sMode = 0;

struct EnvConfig {
  int mode = -1; // -1: the setting
  float gain = 1.f;
  float rimPower = 4.f;
  float rimStrength = 0.2f;
  int trace = 0;
  float softKnee = 0.2f;
  float softLimit = 0.4f;
};
const EnvConfig& env() {
  static const EnvConfig config = [] {
    EnvConfig c;
    if (const char* v = std::getenv("AURORA_LIGHTMAP_MODE")) {
      c.mode = std::atoi(v);
    }
    if (const char* v = std::getenv("AURORA_LIGHTMAP_GAIN")) {
      c.gain = std::strtof(v, nullptr);
    }
    if (const char* v = std::getenv("AURORA_LIGHTMAP_RIM")) {
      float p = c.rimPower, s = c.rimStrength;
      if (std::sscanf(v, "%f,%f", &p, &s) >= 1) {
        c.rimPower = p;
        c.rimStrength = s;
      }
    }
    if (const char* v = std::getenv("AURORA_LIGHTMAP_SOFT")) {
      float k = c.softKnee, l = c.softLimit;
      if (std::sscanf(v, "%f,%f", &k, &l) == 2) {
        c.softKnee = k;
        c.softLimit = l;
      }
    }
    if (const char* v = std::getenv("AURORA_LIGHTMAP_TRACE")) {
      c.trace = std::atoi(v);
    }
    return c;
  }();
  return config;
}
int mode() noexcept {
  const int e = env().mode;
  return e >= 0 ? e : sMode.load(std::memory_order_relaxed);
}

std::vector<const void*> g_dests; // FIFO thread: destinations of light-map copies seen so far
int g_traceCopies = -1;           // -1: not read from env yet

gfx::EncoderTaskId g_task = gfx::InvalidEncoderTask;
struct Payload {
  gfx::TextureRef* tex;
  gfx::Range params;
};
struct Scratch {
  uint32_t width;
  uint32_t height;
  wgpu::Texture texture;
  wgpu::TextureView view;
};
std::vector<Scratch> g_scratch; // render worker only

const wgpu::TextureView& scratch_for(const wgpu::Device& device, uint32_t width, uint32_t height) {
  for (const auto& s : g_scratch) {
    if (s.width == width && s.height == height) {
      return s.view;
    }
  }
  const wgpu::TextureDescriptor desc{
      .label = "Light map scratch",
      .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment,
      .size = {width, height, 1},
      .format = wgpu::TextureFormat::RGBA16Float,
  };
  Scratch s{.width = width, .height = height, .texture = device.CreateTexture(&desc)};
  s.view = s.texture.CreateView();
  if (g_scratch.size() >= 8) {
    g_scratch.erase(g_scratch.begin());
  }
  g_scratch.push_back(std::move(s));
  return g_scratch.back().view;
}

void encode(const gfx::EncoderTaskContext& ctx, const wgpu::CommandEncoder& cmd, const void* payload, size_t, void*) {
  const auto& p = *static_cast<const Payload*>(payload);
  if (p.tex == nullptr) {
    return;
  }
  bloom::init_shared(ctx.device);
  const auto& scratch = scratch_for(ctx.device, p.tex->size.width, p.tex->size.height);
  bloom::run_pass(ctx.device, cmd, bloom::Kind::LmCopy, p.tex->sampleTextureView, scratch,
                  wgpu::TextureFormat::RGBA16Float, false, bloom::g_dummyUniform, gfx::Range{});
  bloom::run_pass(ctx.device, cmd, bloom::Kind::Lm, scratch, p.tex->attachmentTextureView, p.tex->format, false,
                  ctx.uniformBuffer, p.params);
}
} // namespace

void after_copy(const gfx::TextureHandle& tex, GXTexFmt format, const void* dest) noexcept {
  if (g_traceCopies < 0) {
    g_traceCopies = env().trace;
    gTraceDraws = env().trace;
  }
  if (std::find(g_dests.begin(), g_dests.end(), dest) == g_dests.end() && g_dests.size() < 64) {
    g_dests.push_back(dest);
  }
  if (g_traceCopies > 0) {
    --g_traceCopies;
    const auto& s = g_gxState;
    Log.info("light-map copy src {},{} {}x{} dst {}x{} fmt {} @{} tex {}x{}", s.texCopySrc.x, s.texCopySrc.y,
             s.texCopySrc.width, s.texCopySrc.height, s.texCopyDstWidth, s.texCopyDstHeight,
             static_cast<int>(format), dest, tex ? tex->size.width : 0u, tex ? tex->size.height : 0u);
  }
  const int m = mode();
  if (m <= 0 || !bloom::usable(tex) || gfx::is_offscreen()) {
    return;
  }
  if (g_task == gfx::InvalidEncoderTask) {
    g_task = gfx::register_encoder_task_type({.label = "Light map", .callback = &encode, .replayInInterpolatedFrames = true});
    if (g_task == gfx::InvalidEncoderTask) {
      return;
    }
  }
  const auto& e = env();
  // mode 5 (soft): y = knee, z = limit, in linear light (AURORA_LIGHTMAP_SOFT=knee,limit)
  const bloom::SoftParams params = m == 5 ? bloom::SoftParams{{5.f, e.softKnee, e.softLimit, 0.f}}
                                          : bloom::SoftParams{{static_cast<float>(m), e.gain, e.rimPower, e.rimStrength}};
  const Payload payload{tex.get(), gfx::push_uniform(reinterpret_cast<const uint8_t*>(&params), sizeof(params))};
  bloom::keep_alive(tex);
  gfx::push_encoder_task_from_fifo(g_task, &payload, sizeof(payload));
}

void trace_draw(u32 prim, u32 vtxCount) noexcept {
  const auto& s = g_gxState;
  bool lit = false;
  for (u32 i = 0; i < 8 && !lit; ++i) {
    const void* data = s.loadedTextures[i].data;
    lit = data != nullptr && std::find(g_dests.begin(), g_dests.end(), data) != g_dests.end();
  }
  if (!lit) {
    return;
  }
  --gTraceDraws;
  std::string line = fmt::format("light-map draw tcgs {}", s.numTexGens);
  for (u32 i = 0; i < s.numTexGens; ++i) {
    const auto& t = s.tcgs[i];
    line += fmt::format(" | g{} type {} src {} mtx {} post {} norm {}", i, static_cast<int>(t.type),
                        static_cast<int>(t.src), static_cast<int>(t.mtx), static_cast<int>(t.postMtx), t.normalize);
  }
  for (u32 i = 0; i < 2; ++i) {
    const auto& c = s.colorChannelConfig[i];
    const auto& st = s.colorChannelState[i];
    line += fmt::format(" | ch{} lit {} mat {} amb {} diff {} attn {} matc {:.3f},{:.3f},{:.3f} ambc {:.3f},{:.3f},{:.3f}", i,
                        c.lightingEnabled, static_cast<int>(c.matSrc), static_cast<int>(c.ambSrc),
                        static_cast<int>(c.diffFn), static_cast<int>(c.attnFn), st.matColor.x(), st.matColor.y(),
                        st.matColor.z(), st.ambColor.x(), st.ambColor.y(), st.ambColor.z());
  }
  Log.info("{}", line);
  bloom::trace_draw(prim, vtxCount);
}

// Racer key light (G7). Moonview's light set lights the drivers' light maps with three lights (TEV registers
// C0-C2 of each LightTexture::Draw pass): 0.43/0.40/0.49, 1.0/1.0/0.59 (the warm key light behind the orange
// cap highlight and the glow) and 0.50/0.50/0.25. A register brighter than 0.7 luminance is that key light.
// Its treatment: saturation (0 = grey), gain, then a cap on its luminance (0 = none; it can't go past what
// a daylight course's key light gives), then a cool tint (0-1; a moonlit white instead of the warm lamp).
namespace {
struct KeyLight {
  float gain = 1.f;
  float saturation = 1.f;
  float cap = 0.f;
  float cool = 0.f;
  bool active() const { return gain < 1.f || saturation < 1.f || cap > 0.f || cool > 0.f; }
};
std::mutex g_keyMutex;
KeyLight g_key{};
const KeyLight* key_env() {
  // AURORA_KEY_LIGHT=<gain>:<saturation>[:<cap>[:<cool>]] (testing, captures)
  static const std::optional<KeyLight> e = []() -> std::optional<KeyLight> {
    const char* v = std::getenv("AURORA_KEY_LIGHT");
    KeyLight k;
    if (v == nullptr || std::sscanf(v, "%f:%f:%f:%f", &k.gain, &k.saturation, &k.cap, &k.cool) < 2) {
      return std::nullopt;
    }
    return k;
  }();
  return e ? &*e : nullptr;
}
KeyLight current_key() {
  if (const KeyLight* e = key_env()) {
    return *e;
  }
  std::lock_guard lock{g_keyMutex};
  return g_key;
}
} // namespace

void set_key_light(float gain, float saturation, float cap, float cool) noexcept {
  {
    std::lock_guard lock{g_keyMutex};
    g_key = {std::clamp(gain, 0.f, 1.f), std::clamp(saturation, 0.f, 1.f), std::clamp(cap, 0.f, 1.f),
             std::clamp(cool, 0.f, 1.f)};
  }
  g_gxState.dirty |= DirtyUniform;
}

bool key_light_active() noexcept {
  return (bloom::gPhase & 0xFFu) == PhaseDraw && current_key().active();
}

Vec4<float> adjust_key_light(const Vec4<float>& color) noexcept {
  const float lum = 0.2126f * color[0] + 0.7152f * color[1] + 0.0722f * color[2];
  if (lum <= 0.7f) {
    return color;
  }
  const KeyLight k = current_key();
  Vec4<float> out = color;
  for (int c = 0; c < 3; ++c) {
    out[c] = (lum + (color[c] - lum) * k.saturation) * k.gain;
  }
  const float outLum = lum * k.gain;
  if (k.cap > 0.f && outLum > k.cap) {
    const float s = k.cap / outLum;
    for (int c = 0; c < 3; ++c) {
      out[c] *= s;
    }
  }
  const float tint[3] = {1.f - 0.08f * k.cool, 1.f - 0.02f * k.cool, 1.f + 0.06f * k.cool};
  for (int c = 0; c < 3; ++c) {
    out[c] = std::min(out[c] * tint[c], 1.f);
  }
  return out;
}} // namespace aurora::gx::lightmap

// Glitch recorder (B36): the bloom passes of the frame being drawn and of the last finished one, one cell a
// screen. FIFO thread writes, aurora_get_bloom_cells reads from any thread.
namespace aurora::gx::bloom {
namespace {
constexpr size_t MaxBloomCells = 16;
std::mutex g_cellMutex;
std::array<AuroraBloomCell, MaxBloomCells> g_cellsNow{};
std::array<AuroraBloomCell, MaxBloomCells> g_cellsLast{};
uint32_t g_cellsNowCount = 0;
uint32_t g_cellsLastCount = 0;
uint32_t g_cellsFrame = UINT32_MAX;
} // namespace

void record_bloom_cell(const gfx::ClipRect& rect, float threshold) noexcept {
  std::lock_guard lock{g_cellMutex};
  const uint32_t frame = gfx::current_frame();
  if (frame != g_cellsFrame) {
    g_cellsLast = g_cellsNow;
    g_cellsLastCount = g_cellsNowCount;
    g_cellsNowCount = 0;
    g_cellsFrame = frame;
  }
  if (g_cellsNowCount >= MaxBloomCells) {
    return;
  }
  AuroraBloomCell& c = g_cellsNow[g_cellsNowCount++];
  c = {};
  c.x = rect.x;
  c.y = rect.y;
  c.width = rect.width;
  c.height = rect.height;
  c.threshold = threshold;
  c.softThreshold = soft_threshold() ? 1 : 0;
  c.modernBlur = modern_blur() ? 1 : 0;
  c.racerMask = webgpu::racer_mask_enabled() ? 1 : 0;
  c.lightmapMode = static_cast<uint8_t>(std::max(lightmap::mode(), 0));
  c.crispLightmaps = pixel_light_maps() ? 1 : 0;
}
} // namespace aurora::gx::bloom

extern "C" {
// Racer key light (G7): gain and saturation of the light set's key light in the drivers' light maps (1, 1 = the game's).
void aurora_set_racer_key_light(float gain, float saturation, float cap, float cool) {
  aurora::gx::lightmap::set_key_light(gain, saturation, cap, cool);
}
uint32_t aurora_get_bloom_cells(AuroraBloomCell* cells, uint32_t capacity) {
  using namespace aurora::gx::bloom;
  if (cells == nullptr) {
    return 0;
  }
  std::lock_guard lock{g_cellMutex};
  const uint32_t n = std::min(g_cellsLastCount, capacity);
  for (uint32_t i = 0; i < n; ++i) {
    cells[i] = g_cellsLast[i];
  }
  return n;
}
void aurora_set_lightmap_mode(int mode) {
  aurora::gx::lightmap::sMode.store(mode, std::memory_order_relaxed);
}
void aurora_set_lightmap_pixel(bool enabled) { aurora::gx::set_pixel_light_maps(enabled); }
// Bloom leaves light-mapped racers out of its source (racer mask attachment); takes effect from the next frame.
void aurora_set_bloom_racer_mask(bool enabled) { aurora::webgpu::set_racer_mask(enabled); }
void aurora_set_bloom_soft_threshold(bool enabled) {
  aurora::gx::bloom::sSoftThreshold.store(enabled, std::memory_order_relaxed);
}
void aurora_set_bloom_modern_blur(bool enabled) {
  aurora::gx::bloom::sModernBlur.store(enabled, std::memory_order_relaxed);
}
}
