#pragma once

#include "gx.hpp"

namespace aurora::gx {
ShaderInfo build_shader_info(const ShaderConfig& config) noexcept;
gfx::Range build_uniform(const ShaderInfo& info) noexcept;
// Builds the block in `scratch` and stages a copy, for callers that read it back: the frame's
// staging memory is write-combined and very slow to read.
gfx::Range build_uniform(const ShaderInfo& info, ByteBuffer& scratch) noexcept;
u8 color_channel(GXChannelID id) noexcept;
}; // namespace aurora::gx
