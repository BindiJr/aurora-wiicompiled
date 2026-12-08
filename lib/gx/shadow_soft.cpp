// Softer shadow edges and wall fade (doc 55, [video] shadow_soft_edges / shadow_wall_fade, off by default).
//
// In races the game's shadow volumes count into the EFB alpha, and right after them one quad per screen
// darkens the picture by that alpha (blend DSTALPHA / INVDSTALPHA). There is no mask texture. So just
// before that quad, the screen's alpha is copied with a small disc blur (the copy conversion shader's
// sample_mask) and written back into the EFB alpha by a custom draw; the game's quad then darkens through
// the blurred alpha. Only while the setting is on: the runtime then marks the end of the shadow volumes
// (GX_AURORA_SHADOW_VOLUMES), and the first DSTALPHA draw after the marker triggers this.
//
// Wall fade: the screen's depth is copied too (Z24X8); the write-back rebuilds each pixel's view-space
// position from it with the scene's projection (kept at the marker), takes the surface normal from its
// screen derivatives, and fades the shadow where the surface is steep (|n . up| small), up being the world's
// up direction in view space from the runtime (GX_AURORA_SHADOW_VIEW_UP).

#include "gx.hpp"

#include "../gfx/recording.hpp"
#include "../gfx/texture.hpp"

#include <aurora/gfx.hpp>

#include <unordered_map>
#include <vector>

namespace aurora::gx::shadow_soft {
namespace {
struct Payload {
  gfx::TextureRef* mask;
  gfx::TextureRef* depth; // null without the wall fade
  int32_t x, y, width, height;
  gfx::Range params;
};

struct Params {
  float viewport[4]; // x, y, width, height (target pixels)
  float proj[4];     // GX p0-p3
  float proj2[4];    // GX p4, p5, wall fade on, 0
  float up[4];       // world up in view space
};

struct PipelineEntry {
  uint64_t layoutKey;
  uint32_t sampleCount;
  wgpu::RenderPipeline pipeline;
};

// Render worker only.
std::vector<PipelineEntry> g_pipelines;
wgpu::BindGroupLayout g_bindGroupLayout;

// FIFO thread only.
gfx::DrawTypeId g_drawType = gfx::InvalidDrawType;
std::unordered_map<uint64_t, gfx::TextureHandle> g_masks;  // by rect
std::unordered_map<uint64_t, gfx::TextureHandle> g_depths; // by rect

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

struct Params {
    viewport: vec4f,
    proj: vec4f,
    proj2: vec4f,
    up: vec4f,
};

@group(0) @binding(0) var mask: texture_2d<f32>;
@group(0) @binding(1) var depthTex: texture_2d<f32>;
@group(0) @binding(2) var<uniform> P: Params;

fn view_pos(frag: vec2f, coord: vec2i) -> vec3f {
    let zc = textureLoad(depthTex, coord, 0).rgb * 255.0;
    let d = (zc.r * 65536.0 + zc.g * 256.0 + zc.b) / 16777215.0;
    // GX: depth = 1 + (p4 z + p5) / -z
    let z = P.proj2.y / (1.0 - d - P.proj2.x);
    let ndc = vec2f((frag.x - P.viewport.x) / P.viewport.z * 2.0 - 1.0,
                    1.0 - (frag.y - P.viewport.y) / P.viewport.w * 2.0);
    return vec3f(-z * (ndc.x + P.proj.y) / P.proj.x, -z * (ndc.y + P.proj.w) / P.proj.z, z);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let dims = vec2f(textureDimensions(mask));
    let coord = vec2i(clamp(in.uv * dims, vec2f(0.0), dims - vec2f(1.0)));
    var a = textureLoad(mask, coord, 0).r;
    let pos = view_pos(in.pos.xy, coord);
    let gx = dpdx(pos);
    let gy = dpdy(pos);
    let c = cross(gx, gy);
    let l = length(c);
    // A depth jump (an object's silhouette) gives no surface direction: leave those pixels alone.
    let edge = max(length(gx), length(gy)) > 0.03 * abs(pos.z);
    if (P.proj2.z > 0.5 && l > 1e-12 && !edge) {
        let facing = abs(dot(c / l, P.up.xyz));
        a = a * smoothstep(0.35, 0.65, facing);
    }
    return vec4f(0.0, 0.0, 0.0, a);
}
)";

wgpu::RenderPipeline pipeline_for(const gfx::RenderTargetLayout& layout) {
  for (const auto& entry : g_pipelines) {
    if (entry.layoutKey == layout.key && entry.sampleCount == layout.sampleCount) {
      return entry.pipeline;
    }
  }
  const auto device = gfx::device();
  if (!g_bindGroupLayout) {
    const std::array<wgpu::BindGroupLayoutEntry, 3> entries{{
        {.binding = 0,
         .visibility = wgpu::ShaderStage::Fragment,
         .texture = {.sampleType = wgpu::TextureSampleType::UnfilterableFloat,
                     .viewDimension = wgpu::TextureViewDimension::e2D}},
        {.binding = 1,
         .visibility = wgpu::ShaderStage::Fragment,
         .texture = {.sampleType = wgpu::TextureSampleType::UnfilterableFloat,
                     .viewDimension = wgpu::TextureViewDimension::e2D}},
        {.binding = 2,
         .visibility = wgpu::ShaderStage::Fragment,
         .buffer = {.type = wgpu::BufferBindingType::Uniform, .minBindingSize = sizeof(Params)}},
    }};
    const wgpu::BindGroupLayoutDescriptor desc{
        .label = "Shadow soft edges", .entryCount = entries.size(), .entries = entries.data()};
    g_bindGroupLayout = device.CreateBindGroupLayout(&desc);
  }
  wgpu::ShaderSourceWGSL source{};
  source.code = kShader;
  const wgpu::ShaderModuleDescriptor moduleDesc{.nextInChain = &source, .label = "Shadow soft edges"};
  const auto module = device.CreateShaderModule(&moduleDesc);
  const wgpu::PipelineLayoutDescriptor layoutDesc{.bindGroupLayoutCount = 1, .bindGroupLayouts = &g_bindGroupLayout};
  const auto pipelineLayout = device.CreatePipelineLayout(&layoutDesc);
  std::array<wgpu::ColorTargetState, gfx::MaxColorAttachments> targets{};
  for (uint32_t i = 0; i < layout.colorAttachmentCount; ++i) {
    targets[i] = {.format = layout.colorAttachments[i].format, .writeMask = wgpu::ColorWriteMask::None};
  }
  targets[gfx::SceneColorAttachmentIndex].writeMask = wgpu::ColorWriteMask::Alpha;
  const wgpu::FragmentState fragment{
      .module = module, .entryPoint = "fs_main", .targetCount = layout.colorAttachmentCount, .targets = targets.data()};
  const wgpu::DepthStencilState depth{
      .format = layout.depthStencilFormat,
      .depthWriteEnabled = false,
      .depthCompare = wgpu::CompareFunction::Always,
  };
  const wgpu::RenderPipelineDescriptor desc{
      .label = "Shadow soft edges",
      .layout = pipelineLayout,
      .vertex = {.module = module, .entryPoint = "vs_main"},
      .primitive = {.topology = wgpu::PrimitiveTopology::TriangleList},
      .depthStencil = layout.depthStencilFormat != wgpu::TextureFormat::Undefined ? &depth : nullptr,
      .multisample = {.count = layout.sampleCount},
      .fragment = &fragment,
  };
  auto pipeline = device.CreateRenderPipeline(&desc);
  g_pipelines.push_back({layout.key, layout.sampleCount, pipeline});
  return pipeline;
}

void draw(const gfx::DrawContext& ctx, const wgpu::RenderPassEncoder& pass, const void* payload, size_t, void*) {
  const auto& p = *static_cast<const Payload*>(payload);
  if (p.mask == nullptr || p.width <= 0 || p.height <= 0) {
    return;
  }
  const auto pipeline = pipeline_for(ctx.layout);
  // Without the wall fade the shader still reads a depth texture: give it the mask (unused values).
  const auto& depthView = p.depth != nullptr ? p.depth->sampleTextureView : p.mask->sampleTextureView;
  const std::array<wgpu::BindGroupEntry, 3> entries{{
      {.binding = 0, .textureView = p.mask->sampleTextureView},
      {.binding = 1, .textureView = depthView},
      {.binding = 2, .buffer = ctx.uniformBuffer, .offset = p.params.offset, .size = sizeof(Params)},
  }};
  const wgpu::BindGroupDescriptor desc{
      .label = "Shadow soft edges", .layout = g_bindGroupLayout, .entryCount = entries.size(), .entries = entries.data()};
  const auto bindGroup = ctx.device.CreateBindGroup(&desc);
  pass.SetPipeline(pipeline);
  pass.SetBindGroup(0, bindGroup);
  pass.SetViewport(static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.width),
                   static_cast<float>(p.height), 0.f, 1.f);
  pass.SetScissorRect(static_cast<uint32_t>(p.x), static_cast<uint32_t>(p.y), static_cast<uint32_t>(p.width),
                      static_cast<uint32_t>(p.height));
  pass.Draw(3);
}
} // namespace

void before_tint() noexcept {
  const float wiiRadius = radius();
  const bool wall = wall_fade() && gProjPerspective && gViewport.width > 0.f && gViewport.height > 0.f;
  // Not with MSAA for now (doc 55): the write-back is untested on multisampled targets.
  if ((wiiRadius <= 0.f && !wall) || gfx::is_offscreen() || !efb_has_alpha(g_gxState.pixelFmt) ||
      gfx::sample_count() > 1) {
    return;
  }
  const auto rect = mapped_render_scissor();
  if (rect.width <= 0 || rect.height <= 0 || g_gxState.logicalScissor.width <= 0) {
    return;
  }
  if (g_drawType == gfx::InvalidDrawType) {
    g_drawType = gfx::register_draw_type({.label = "Shadow soft edges", .draw = &draw});
    if (g_drawType == gfx::InvalidDrawType) {
      return;
    }
  }
  const uint64_t key = (static_cast<uint64_t>(static_cast<uint16_t>(rect.x)) << 48) |
                       (static_cast<uint64_t>(static_cast<uint16_t>(rect.y)) << 32) |
                       (static_cast<uint64_t>(static_cast<uint16_t>(rect.width)) << 16) |
                       static_cast<uint64_t>(static_cast<uint16_t>(rect.height));
  auto& mask = g_masks[key];
  if (!mask) {
    mask = gfx::new_conv_texture(static_cast<uint32_t>(rect.width), static_cast<uint32_t>(rect.height), GX_CTF_A8,
                                 "Shadow mask");
  }
  const float blurTexels =
      std::max(wiiRadius, 0.f) * static_cast<float>(rect.width) / static_cast<float>(g_gxState.logicalScissor.width);
  gfx::resolve_pass_into(mask, rect, false, false, false, g_gxState.clearColor, clear_depth_value(), GX_CTF_A8,
                         g_gxState.pixelFmt, {.maskBlurTexels = blurTexels});
  gfx::TextureRef* depthRef = nullptr;
  if (wall) {
    auto& depth = g_depths[key];
    if (!depth) {
      depth = gfx::new_conv_texture(static_cast<uint32_t>(rect.width), static_cast<uint32_t>(rect.height),
                                    GX_TF_Z24X8, "Shadow depth");
    }
    gfx::resolve_pass_into(depth, rect, false, false, false, g_gxState.clearColor, clear_depth_value(), GX_TF_Z24X8,
                           g_gxState.pixelFmt);
    depthRef = depth.get();
  }
  const Params params{
      .viewport = {gViewport.left, gViewport.top, gViewport.width, gViewport.height},
      .proj = {gProj[0], gProj[1], gProj[2], gProj[3]},
      .proj2 = {gProj[4], gProj[5], wall ? 1.f : 0.f, 0.f},
      .up = {gUp[0], gUp[1], gUp[2], 0.f},
  };
  const Payload payload{mask.get(), depthRef, rect.x, rect.y, rect.width, rect.height,
                        gfx::push_uniform(reinterpret_cast<const uint8_t*>(&params), sizeof(params))};
  gfx::push_custom_draw_from_fifo(g_drawType, &payload, sizeof(payload));
}
} // namespace aurora::gx::shadow_soft
