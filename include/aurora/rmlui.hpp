#pragma once

#ifdef AURORA_ENABLE_RMLUI

#include <aurora/input.hpp>

#include <RmlUi/Core/Context.h>
#include <RmlUi/Core/FontEngineInterface.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace aurora::rmlui {

enum class InputType {
  Text,
  Number,
};

inline constexpr const char* TouchStartEvent = "touchstart";
inline constexpr const char* TouchMoveEvent = "touchmove";
inline constexpr const char* TouchEndEvent = "touchend";
inline constexpr const char* TouchCancelEvent = "touchcancel";

Rml::Context* get_context() noexcept;
// A second context, for the second display's window (the mirror window, doc 86 / dual display, doc 91): its
// documents are drawn over that window's picture while the mirror is shown, laid out at the main context's size and
// scale. It gets no input. Null before RmlUi starts.
Rml::Context* get_second_context() noexcept;
// Whether the second display's window is shown now (its context's documents are drawn), so a page can give each
// window its own content; false with no second window (one display shows the main context only).
bool second_context_shown() noexcept;
// A font engine of the application's, in place of RmlUi's FreeType one. Call before aurora starts RmlUi (it is set
// just before Rml::Initialise); the engine must outlive RmlUi. Null keeps RmlUi's own.
void set_font_engine(Rml::FontEngineInterface* engine) noexcept;
bool is_initialized() noexcept;
void set_input_type(InputType type) noexcept;
void set_ui_scale(float scale) noexcept;
float get_ui_scale() noexcept;
void set_glass_light_dir(float x, float y) noexcept;

struct InputResult {
  bool handled = false;           // An element stopped propagation
  Rml::Element* target = nullptr; // The element hit, if any
};
InputResult process_input(const input::InputEvent& event) noexcept;

struct RuntimeTexture {
  uint32_t width = 0;
  uint32_t height = 0;
  std::span<const std::byte> rgba8;
  bool premultipliedAlpha = false;
  bool generateMipmaps = false;
};

using TextureProvider = std::function<std::optional<RuntimeTexture>(std::string_view)>;

void register_texture_provider(std::string scheme, TextureProvider provider);
// New texels for a texture a provider made (the same source and size; RGBA8, premultiplied), e.g. a movie's next
// frame: uploaded when it is next drawn. False if it isn't loaded (yet) or the size differs. On the RmlUi thread.
bool update_runtime_texture(std::string_view source, const RuntimeTexture& texture) noexcept;
// An image source that shows an EFB copy (the destination GXCopyTex was given): each draw binds whatever copy was
// last made there, as the game's own draws of that texture do (transparent until one is). The size is the image's
// for layout. Register before a document asks for the source.
void register_copy_texture(std::string source, const void* dest, uint32_t width, uint32_t height) noexcept;
void unregister_texture_provider(std::string_view scheme) noexcept;

} // namespace aurora::rmlui

#endif
