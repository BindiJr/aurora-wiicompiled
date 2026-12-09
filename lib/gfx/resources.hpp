#pragma once

#include "types.hpp"

namespace aurora::gfx {
inline constexpr bool UseTextureBuffer = true;
// 80 MiB (was 24): frame interpolation stages one uniform copy per slot for most draws. 8 screens at 240 Hz
// (3 slots) peak at 38 MiB (7 own, 31 copies) and overflowed 24 (B15); 12 screens at 240 should be ~57 MiB,
// 8 screens at 5 slots ~59. The staging buffer stays under WebGPU's default 256 MiB maxBufferSize. Doc 59, B15.
inline constexpr uint64_t UniformBufferSize = 83886080;
inline constexpr uint64_t VertexBufferSize = 16777216;  // 16 MiB (8-view mode; upstream 5 MiB)
inline constexpr uint64_t IndexBufferSize = 8388608;    // 8 MiB (8-view mode; upstream 2 MiB)
inline constexpr uint64_t StorageBufferSize = 16777216; // 16 MiB (8-view mode; upstream 8 MiB)
inline constexpr uint64_t TextureUploadSize = 25165824; // 24 MiB

namespace detail {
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
