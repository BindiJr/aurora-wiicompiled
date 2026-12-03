#pragma once

#include "gx.hpp"

namespace aurora::gx {
ShaderInfo build_shader_info(const ShaderConfig& config) noexcept;
gfx::Range build_uniform(const ShaderInfo& info) noexcept;
// CPU copy of the block the last build_uniform pushed; valid until the next call.
const uint8_t* last_built_uniform() noexcept;
u8 color_channel(GXChannelID id) noexcept;
}; // namespace aurora::gx
