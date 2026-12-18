#pragma once

#include "aurora/aurora.h"
#include "webgpu/gpu.hpp"

#include <SDL3/SDL_events.h>
#include <aurora/rmlui.hpp>
#include <dawn/webgpu_cpp.h>

namespace aurora::rmlui {

struct RecordedFrame {
  wgpu::BindGroup bindGroup;
  bool overlay = false;
};

void initialize(const AuroraWindowSize& size) noexcept;
void handle_window_event(const SDL_Event& event) noexcept;
RecordedFrame record_frame(const webgpu::Viewport& presentViewport) noexcept;
// The layer the last record_frame drew (premultiplied alpha), for frame captures: written beside the frame as
// "<name>-rml.bmp" when that frame drew RmlUi, so tests can see the UI (the frame capture is the game's picture).
const webgpu::TextureWithSampler& render_target() noexcept;
void shutdown() noexcept;

} // namespace aurora::rmlui
