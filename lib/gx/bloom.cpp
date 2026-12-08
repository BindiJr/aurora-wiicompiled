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

#include "../gfx/recording.hpp"
#include "../gfx/texture.hpp"

#include <aurora/gfx.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <vector>

namespace aurora::gx::bloom {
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
};
struct SoftPayload {
  gfx::TextureRef* src;
  gfx::TextureRef* dst;
  gfx::Range params;
};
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
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> P: SoftParams;

fn to_linear(c: vec3f) -> vec3f { return pow(max(c, vec3f(0.0)), vec3f(2.2)); }
fn to_gamma(c: vec3f) -> vec3f { return pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.2)); }
fn tap(uv: vec2f) -> vec3f { return textureSample(src, samp, uv).rgb; }

// Soft-knee threshold on luminance, in linear light (Karis / Unity style), keeps hue.
@fragment
fn fs_soft(in: VertexOutput) -> @location(0) vec4f {
    let c = to_linear(tap(in.uv));
    let l = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    let t = P.knee.x;
    let k = P.knee.y;
    let soft = clamp(l - t + k, 0.0, 2.0 * k);
    let w = max(soft * soft / (4.0 * k + 1e-5), l - t) / max(l, 1e-5);
    return vec4f(to_gamma(min(c * w * P.knee.z, vec3f(1.0))), 1.0);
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

// Last step: the sum of the levels, averaged, scaled, back to the game's gamma for its pass 2.
const GAIN: f32 = 0.6;

@fragment
fn fs_final(in: VertexOutput) -> @location(0) vec4f {
    let c = up(in.uv) / 4.0 * GAIN;
    return vec4f(to_gamma(min(c, vec3f(1.0))), 1.0);
}
)";

// Render worker only.
enum class Kind : u8 { Soft, DownFirst, Down, Up, Final };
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
struct LevelSet {
  uint32_t width;
  uint32_t height;
  std::array<wgpu::Texture, Levels> textures;
  std::array<wgpu::TextureView, Levels> views;
};
std::vector<LevelSet> g_levels;

void init_shared(const wgpu::Device& device) {
  if (g_module) {
    return;
  }
  wgpu::ShaderSourceWGSL source{};
  source.code = kShader;
  const wgpu::ShaderModuleDescriptor moduleDesc{.nextInChain = &source, .label = "Bloom"};
  g_module = device.CreateShaderModule(&moduleDesc);
  const std::array<wgpu::BindGroupLayoutEntry, 3> entries{{
      {.binding = 0,
       .visibility = wgpu::ShaderStage::Fragment,
       .texture = {.sampleType = wgpu::TextureSampleType::Float, .viewDimension = wgpu::TextureViewDimension::e2D}},
      {.binding = 1, .visibility = wgpu::ShaderStage::Fragment, .sampler = {.type = wgpu::SamplerBindingType::Filtering}},
      {.binding = 2,
       .visibility = wgpu::ShaderStage::Fragment,
       .buffer = {.type = wgpu::BufferBindingType::Uniform, .minBindingSize = sizeof(SoftParams)}},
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
              gfx::Range params) {
  const std::array<wgpu::BindGroupEntry, 3> entries{{
      {.binding = 0, .textureView = src},
      {.binding = 1, .sampler = g_sampler},
      {.binding = 2, .buffer = uniform, .offset = params.offset, .size = sizeof(SoftParams)},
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
           ctx.uniformBuffer, p.params);
}

LevelSet& levels_for(const wgpu::Device& device, uint32_t width, uint32_t height) {
  for (auto& set : g_levels) {
    if (set.width == width && set.height == height) {
      return set;
    }
  }
  LevelSet set{.width = width, .height = height};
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
  auto& set = levels_for(ctx.device, p.src->size.width, p.src->size.height);
  const auto f16 = wgpu::TextureFormat::RGBA16Float;
  const gfx::Range none{};
  run_pass(ctx.device, cmd, Kind::DownFirst, p.src->sampleTextureView, set.views[0], f16, false, g_dummyUniform, none);
  for (u32 i = 1; i < Levels; ++i) {
    run_pass(ctx.device, cmd, Kind::Down, set.views[i - 1], set.views[i], f16, false, g_dummyUniform, none);
  }
  for (u32 i = Levels - 1; i > 0; --i) {
    run_pass(ctx.device, cmd, Kind::Up, set.views[i], set.views[i - 1], f16, true, g_dummyUniform, none);
  }
  run_pass(ctx.device, cmd, Kind::Final, set.views[0], p.dst->attachmentTextureView, p.dst->format, false,
           g_dummyUniform, none);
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
  if (!soft_threshold() || !usable(g_pass.capture) || !usable(g_pass.threshold) || gfx::is_offscreen()) {
    return;
  }
  if (g_softTask == gfx::InvalidEncoderTask) {
    g_softTask = gfx::register_encoder_task_type({.label = "Bloom soft threshold", .callback = &encode_soft});
    if (g_softTask == gfx::InvalidEncoderTask) {
      return;
    }
  }
  // The game's threshold draw is still the current state: K0 = threshold, stage 0 scale = slope.
  const float t = std::clamp(g_gxState.kcolors[0].x(), 0.f, 0.95f);
  const float slope = tev_scale(g_gxState.tevStages[0].colorOp.scale);
  const float half = std::min(t + 0.5f / slope, 0.95f); // where the game's glow is half on
  const float tLin = std::pow(half, 2.2f);
  const SoftParams params{{tLin, 0.5f * tLin, 1.f / std::max(1.f - tLin, 0.05f), 0.f}};
  const SoftPayload payload{g_pass.capture.get(), g_pass.threshold.get(),
                            gfx::push_uniform(reinterpret_cast<const uint8_t*>(&params), sizeof(params))};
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
    g_blurTask = gfx::register_encoder_task_type({.label = "Bloom blur", .callback = &encode_blur});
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
  } else if (g_pass.luminanceSeen && !g_pass.threshold) {
    g_pass.threshold = tex;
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

extern "C" {
void aurora_set_bloom_soft_threshold(bool enabled) {
  aurora::gx::bloom::sSoftThreshold.store(enabled, std::memory_order_relaxed);
}
void aurora_set_bloom_modern_blur(bool enabled) {
  aurora::gx::bloom::sModernBlur.store(enabled, std::memory_order_relaxed);
}
}
