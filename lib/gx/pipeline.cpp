#include "pipeline.hpp"
#include "frame_interpolation.hpp"

#include "../gfx/encoding.hpp"
#include "../gfx/recording.hpp"
#include "../gfx/resources.hpp"
#include "../gfx/pipeline_cache.hpp"
#include "../gfx/resource_cache.hpp"

#include "gx_fmt.hpp"
#include "shader_info.hpp"

#include <cstddef>
#include <cstdlib>
#include <cstring>

#include <tracy/Tracy.hpp>

namespace aurora::gx {

gfx::CompiledPipeline create_pipeline(const PipelineConfig& config, const gfx::RenderTargetLayout& layout) {
  ZoneScoped;
  const auto hash = xxh3_hash(layout.key, xxh3_hash(config, static_cast<HashType>(gfx::ShaderType::GX)));
  const auto create = [&](const PipelineOptions& options, const char* passName) {
    const auto shader = build_shader(config.shaderConfig, layout, options.dstAlphaMode);
    const auto label = fmt::format("GX Pipeline {:x} {}", hash, passName);
    return build_pipeline(config, layout, options, {}, shader, label.c_str());
  };

  PipelineOptions options{
      .colorUpdate = config.colorUpdate,
      .alphaUpdate = config.alphaUpdate,
      .depthUpdate = config.depthUpdate,
  };
  gfx::CompiledPipeline pipeline;
  if (config.alphaUpdate && config.dstAlpha != UINT32_MAX && config.dstAlpha != 0) {
    const auto usesSourceAlpha = [](GXBlendFactor factor) {
      return factor == GX_BL_SRCALPHA || factor == GX_BL_INVSRCALPHA;
    };
    const bool needsSourceAlpha = config.colorUpdate && config.blendMode == GX_BM_BLEND &&
                                  (usesSourceAlpha(config.blendFacSrc) || usesSourceAlpha(config.blendFacDst));
    if (!needsSourceAlpha) {
      options.dstAlphaMode = DstAlphaMode::Replace;
    } else if (webgpu::g_dualSourceBlendingSupported && layout.colorAttachmentCount == 1) {
      options.dstAlphaMode = DstAlphaMode::DualSource;
    } else {
      // Write alpha before RGB, no depth write
      auto alpha = options;
      alpha.dstAlphaMode = DstAlphaMode::Replace;
      alpha.colorUpdate = false;
      alpha.depthUpdate = false;
      pipeline.prepass = create(alpha, "alpha");
      if (!pipeline.prepass) {
        return {};
      }
      options.alphaUpdate = false;
    }
  }
  pipeline.main = create(options, "main");
  if (!pipeline.main) {
    return {};
  }
  return pipeline;
}

namespace {
// Pass state set by the previous GX draw, so consecutive draws skip redundant encoder calls and the
// pipeline cache lookup. Only touched by the thread encoding render passes.
struct EncodeState {
  gfx::PipelineRef pipelineRef = 0;
  gfx::CompiledPipeline pipeline;
  bool hasImmediates = false;
  DrawImmediateData immediates;
  uint32_t uniformOffset = UINT32_MAX;
  WGPUBindGroup textureBindGroup = nullptr;
  bool indexBufferBound = false;
  uint32_t dstAlpha = UINT32_MAX;
};
EncodeState sEncodeState;
} // namespace

void reset_encode_state() noexcept { sEncodeState = {}; }

// A draw that only moves its vertex range rewrites that word alone (upstream ded04df). AURORA_SHORT_IMMEDIATES=0: all.
static bool short_immediates() noexcept {
  static const bool sOn = [] {
    const char* v = std::getenv("AURORA_SHORT_IMMEDIATES");
    return v == nullptr || v[0] != '0';
  }();
  return sOn;
}

void render(const DrawData& data, const wgpu::RenderPassEncoder& pass) {
  auto& state = sEncodeState;
  if (!state.pipeline.main || state.pipelineRef != data.pipeline) {
    state.pipeline = {};
    if (!gfx::get_pipeline(data.pipeline, state.pipeline)) {
      return;
    }
    state.pipelineRef = data.pipeline;
  }
  const auto& pipeline = state.pipeline;
  const auto& resources = gfx::detail::resources();
  if (!state.hasImmediates || std::memcmp(&state.immediates, &data.immediateData, sizeof(data.immediateData)) != 0) {
    // Immediates persist through the pass.
    static_assert(offsetof(DrawImmediateData, vtxStart) == 0 && sizeof(DrawImmediateData::vtxStart) == 4);
    constexpr size_t Word = sizeof(DrawImmediateData::vtxStart);
    if (short_immediates() && state.hasImmediates &&
        std::memcmp(reinterpret_cast<const uint8_t*>(&state.immediates) + Word,
                    reinterpret_cast<const uint8_t*>(&data.immediateData) + Word,
                    sizeof(data.immediateData) - Word) == 0) {
      pass.SetImmediates(0, &data.immediateData.vtxStart, Word);
    } else {
      pass.SetImmediates(0, &data.immediateData, sizeof(data.immediateData));
    }
    state.immediates = data.immediateData;
    state.hasImmediates = true;
  }
  uint32_t uniformOffset = data.uniformRange.offset;
  if (const int slot = g_interpolationEncodeSlot; slot >= 0 && data.interpUniformBase != UINT32_MAX) {
    uniformOffset = data.interpUniformBase + static_cast<uint32_t>(slot) * gfx::align_uniform(data.uniformRange.size);
  }
  if (uniformOffset != state.uniformOffset) {
    pass.SetBindGroup(1, resources.uniformBindGroup, 1, &uniformOffset);
    state.uniformOffset = uniformOffset;
  }
  if (data.textureBindGroup != nullptr && data.textureBindGroup != state.textureBindGroup) {
    wgpuRenderPassEncoderSetBindGroup(pass.Get(), 2, data.textureBindGroup, 0, nullptr);
    state.textureBindGroup = data.textureBindGroup;
  }
  if (data.indexCount != 0 && !state.indexBufferBound) {
    // Bound whole once per pass; each draw selects its range with firstIndex.
    pass.SetIndexBuffer(resources.indexBuffer, wgpu::IndexFormat::Uint16);
    state.indexBufferBound = true;
  }
  if (data.dstAlpha != UINT32_MAX && data.dstAlpha != state.dstAlpha) {
    const wgpu::Color color{0.f, 0.f, 0.f, data.dstAlpha / 255.f};
    pass.SetBlendConstant(&color);
    state.dstAlpha = data.dstAlpha;
  }
  const auto draw = [&] {
    if (data.indexCount == 0) {
      pass.Draw(data.vtxCount, data.instanceCount);
    } else {
      pass.DrawIndexed(data.indexCount, data.instanceCount, data.idxRange.offset / 2); // Uint16 indices
    }
  };
  if (pipeline.prepass) {
    gfx::bind_pipeline(pipeline.prepass, pass);
    draw();
  }
  gfx::bind_pipeline(pipeline.main, pass);
  draw();
}

} // namespace aurora::gx
