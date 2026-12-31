#pragma once

#include "gx.hpp"

namespace aurora::gx {
ShaderInfo build_shader_info(const ShaderConfig& config) noexcept;
gfx::Range build_uniform(const ShaderInfo& info) noexcept;
// Builds the block in `scratch` and stages a copy, for callers that read it back: the frame's
// staging memory is write-combined and very slow to read.
gfx::Range build_uniform(const ShaderInfo& info, ByteBuffer& scratch) noexcept;
// Whether build_uniform writes the same block for both, as long as the GX state stays the same. Every field
// fill_uniform branches on is here. Line and point blocks are left out: their coordinate mask also reads the
// texgens, whose registers only mark the pipeline as changed.
inline bool same_uniform_block(const ShaderInfo& a, const ShaderInfo& b) noexcept {
  return a.lineMode == 0 && b.lineMode == 0 && a.uniformSize == b.uniformSize && a.loadsTevReg == b.loadsTevReg &&
         a.lightingEnabled == b.lightingEnabled && a.sampledColorChannels == b.sampledColorChannels &&
         a.sampledKColors == b.sampledKColors && a.usesPTTexMtx.any() == b.usesPTTexMtx.any() &&
         a.usesFog == b.usesFog && a.usesZTexture == b.usesZTexture &&
         a.usedIndTexMtxs.any() == b.usedIndTexMtxs.any() && a.sampledTextures == b.sampledTextures;
}
u8 color_channel(GXChannelID id) noexcept;
}; // namespace aurora::gx
