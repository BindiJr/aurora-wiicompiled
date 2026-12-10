#pragma once

#include "resources.hpp"
#include "frame_packet.hpp"

#include <optional>
#include <string>

namespace aurora::gfx::detail {

// 3 frame slots (was 2): with frame interpolation the render worker holds a frame until its real
// frame is presented, a retrace after the inserted one, so a third slot lets the next frame start
// recording meanwhile. Slots are command lists; the large staging buffers stay at 5, what FrameSlotCount + 3
// gave with 2 slots (newer upstream has 3 + 3 = 6). 5 against 6 at 8 screens is not measured yet (audit C4).
inline constexpr size_t FrameSlotCount = 3;
inline constexpr size_t StagingBufferCount = 5;
// Each staging buffer: verts, indices, storage, texture upload, then uniforms last, so only the uniform range's
// size changes when it grows (B15).
inline constexpr uint64_t UniformStagingOffset =
    VertexBufferSize + IndexBufferSize + StorageBufferSize + (UseTextureBuffer ? TextureUploadSize : 0);
static_assert(UniformStagingOffset + MaxUniformBufferSize <= 268435456, "staging buffer over WebGPU's default limit");

// The uniform range's current size; it only changes between frames, with the render worker idle.
uint64_t uniform_buffer_size() noexcept;
// Asks for a uniform range of at least `bytes` from the next frame on (one step more, up to the cap): the safety
// net for a frame that ran short.
void request_uniform_growth(uint64_t bytes) noexcept;
// The number of screens the next frames draw (a race's split screen, set while it loads); the uniform range is
// sized for it and the interpolation rate before the next frame begins.
void set_expected_views(uint32_t views) noexcept;
// The highest interpolation target the coming race may reach (its frame-rate setting), so the uniform range is
// sized for it while the race loads instead of at the first switch; 0 = only what is configured now.
void set_interpolation_size_hint(uint32_t fps) noexcept;
// Sizes the uniform range for the expected screens and the configured interpolation rate (also called when
// that rate changes).
void presize_uniform_range(bool allowShrink = false) noexcept;
// A frame staged interpolation copies (starts the race frame-time watch, if armed).
void note_frame_interpolated() noexcept;

const wgpu::Buffer& staging_buffer(size_t slot);

struct RegisteredDrawType {
  DrawCallback draw = nullptr;
  void* userdata = nullptr;
};

struct RegisteredEncoderTaskType {
  EncoderTaskCallback callback = nullptr;
  void* userdata = nullptr;
  EncoderTaskCompletionCallback afterSubmit = nullptr;
  std::string label; // for GPU timing zones
  bool replayInInterpolatedFrames = false;
};

std::optional<RegisteredDrawType> find_runtime_draw_type(DrawTypeId id);
std::optional<RegisteredEncoderTaskType> find_runtime_encoder_task_type(EncoderTaskId id);

} // namespace aurora::gfx::detail

namespace aurora::gfx {
void initialize();
void shutdown();
bool begin_frame();
void end_frame(EndFrameCallback callback);
uint32_t current_frame() noexcept;
void gpu_synchronize();
void after_present() noexcept;
float calculate_fps() noexcept;
} // namespace aurora::gfx
