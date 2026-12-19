#pragma once

#include <aurora/rmlui.hpp>

#include <optional>
#include <string_view>

namespace aurora::rmlui {

std::optional<RuntimeTexture> load_runtime_texture(std::string_view source);

struct CopyTextureSource {
  const void* dest = nullptr;
  uint32_t width = 0;
  uint32_t height = 0;
};
// A source registered by register_copy_texture (matched whole, or as the end of a path RmlUi joined it to).
std::optional<CopyTextureSource> find_copy_texture(std::string_view source);

} // namespace aurora::rmlui
