#pragma once

#include "types.hpp"

namespace aurora::gfx {
inline constexpr bool UseTextureBuffer = true;
// The uniform range starts at 24 MiB and grows at run time in steps (frame.cpp, grow_uniform_buffers) when a
// frame needs more: frame interpolation stages one uniform copy per slot for most draws, and 8 screens at 240 Hz
// peak at 40 MiB (B15, doc 59). The cap keeps the whole staging buffer under WebGPU's default 256 MiB.
inline constexpr uint64_t UniformBufferSize = 25165824;         // 24 MiB at start
inline constexpr uint64_t UniformBufferGrowStep = 25165824;     // 24 MiB a step
inline constexpr uint64_t MaxUniformBufferSize = 167772160;     // 160 MiB
inline constexpr uint64_t VertexBufferSize = 16777216;  // 16 MiB (8-view mode; upstream 5 MiB)
inline constexpr uint64_t IndexBufferSize = 8388608;    // 8 MiB (8-view mode; upstream 2 MiB)
inline constexpr uint64_t StorageBufferSize = 16777216; // 16 MiB (8-view mode; upstream 8 MiB)
inline constexpr uint64_t DeviceStorageSize = 3 * StorageBufferSize;
inline constexpr uint64_t TextureUploadSize = 25165824; // 24 MiB

namespace detail {
constexpr uint32_t next_storage_base(uint32_t base, uint32_t staged, uint32_t alignment) noexcept {
  const uint32_t next = AURORA_ALIGN(base + staged, alignment);
  return next + StorageBufferSize <= DeviceStorageSize ? next : 0;
}

struct Resources {
  wgpu::Buffer vertexBuffer;
  wgpu::Buffer uniformBuffer;
  wgpu::Buffer indexBuffer;
  wgpu::Buffer storageBuffer;
  wgpu::BindGroupLayout staticBindGroupLayout;
  wgpu::BindGroup staticBindGroup;
  wgpu::BindGroupLayout uniformBindGroupLayout;
  wgpu::BindGroup uniformBindGroup;
  wgpu::Limits limits;
  AuroraStats stats{};
};

Resources& resources() noexcept;
} // namespace detail
} // namespace aurora::gfx
