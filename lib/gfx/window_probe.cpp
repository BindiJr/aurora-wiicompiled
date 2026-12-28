#include "window_probe.hpp"

#include "../logging.hpp"
#include "../webgpu/gpu_prof.hpp"
#include "presentation.hpp"

#include <aurora/gfx.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace aurora::gfx::window_probe {
namespace {
Module Log("aurora::window_probe");

using webgpu::g_device;
using webgpu::g_queue;

constexpr uint32_t Width = AURORA_WINDOW_PICTURE_WIDTH;
constexpr uint32_t Height = AURORA_WINDOW_PICTURE_HEIGHT;
constexpr uint32_t RowBytes = Width * 4;
static_assert(RowBytes % 256 == 0);
constexpr uint32_t PictureBytes = RowBytes * Height;
constexpr uint32_t Cells = AURORA_WINDOW_CELLS;
constexpr uint32_t Displays = 2;
constexpr uint32_t History = 1024;
// A second and a half at 60 presents a second. Each picture stays in its own readback buffer, left mapped until the
// buffer's next turn, so nothing is copied unless the recorder saves (14 MB a display, made as they are first used).
constexpr uint32_t Pictures = 96;

struct Slot {
  wgpu::Buffer buffer;
  uint64_t serial = 0;
  Shown shown;
  bool bgra = true;
  std::atomic_bool busy{false};     // on its way from the GPU
  const uint8_t* mapped = nullptr;  // under the display's mutex
};

struct Display {
  std::mutex mutex;
  std::vector<AuroraWindowSample> samples; // History
  std::array<Slot, Pictures> slots;        // by serial
  uint64_t next = 1; // serials start at 1
  // Render worker only:
  wgpu::Texture target;
  wgpu::TextureView targetView;
  wgpu::TextureFormat targetFormat = wgpu::TextureFormat::Undefined;
  bool refused = false;
};
std::array<Display, Displays> g_displays;
wgpu::RenderPipeline g_pipeline; // for a surface that isn't 8-bit
wgpu::Sampler g_sampler;

std::atomic_uint64_t g_recordNanos = 0;
std::atomic_uint64_t g_readNanos = 0;
std::atomic_uint64_t g_probes = 0;
std::atomic_uint64_t g_noSlot = 0;

bool is_8bit(wgpu::TextureFormat f) {
  using F = wgpu::TextureFormat;
  return f == F::BGRA8Unorm || f == F::BGRA8UnormSrgb || f == F::RGBA8Unorm || f == F::RGBA8UnormSrgb;
}

const wgpu::Sampler& sampler() {
  if (!g_sampler) {
    const wgpu::SamplerDescriptor descriptor{
        .label = "Window probe sampler",
        .magFilter = wgpu::FilterMode::Linear,
        .minFilter = wgpu::FilterMode::Linear,
    };
    g_sampler = g_device.CreateSampler(&descriptor);
  }
  return g_sampler;
}

// Brightness of 12 x 12 patches of the game's picture in the window: every 8th pixel of every 2nd row.
void measure(const uint8_t* data, const Slot& slot, AuroraWindowSample& out) {
  const auto edge = [](float a, uint32_t size) {
    return static_cast<uint32_t>(std::clamp(a, 0.f, 1.f) * static_cast<float>(size) + 0.5f);
  };
  const uint32_t x0 = std::min(edge(slot.shown.left, Width), Width - 1), x1 = std::max(edge(slot.shown.right, Width), x0 + 1);
  const uint32_t y0 = std::min(edge(slot.shown.top, Height), Height - 1), y1 = std::max(edge(slot.shown.bottom, Height), y0 + 1);
  std::array<uint32_t, Cells * Cells> sums{};
  std::array<uint32_t, Cells * Cells> counts{};
  uint64_t total = 0;
  uint32_t count = 0;
  const uint32_t redAt = slot.bgra ? 2 : 0, blueAt = slot.bgra ? 0 : 2;
  for (uint32_t y = y0; y < y1; y += 2) {
    const uint32_t row = (y - y0) * Cells / (y1 - y0);
    const uint8_t* line = data + static_cast<size_t>(y) * RowBytes;
    for (uint32_t x = x0; x < x1; x += 8) {
      const uint8_t* px = line + static_cast<size_t>(x) * 4;
      const uint32_t luma = (px[redAt] * 54u + px[1] * 183u + px[blueAt] * 19u) >> 8;
      const uint32_t cell = row * Cells + (x - x0) * Cells / (x1 - x0);
      sums[cell] += luma;
      ++counts[cell];
      total += luma;
      ++count;
    }
  }
  for (uint32_t i = 0; i < Cells * Cells; ++i) {
    out.cells[i] = static_cast<uint8_t>(counts[i] != 0 ? sums[i] / counts[i] : 0);
  }
  out.brightness = count != 0 ? static_cast<float>(total) / static_cast<float>(count) : -1.f;
}

// ---- AURORA_TEST_BLACK ----
struct TestBlack {
  enum class What { Picture, Part, Window, Second } what;
  std::array<float, 4> rect{};
  uint64_t atMs = 0;
  bool done = false;
};
std::vector<TestBlack>& tests() {
  static std::vector<TestBlack> s_tests = [] {
    std::vector<TestBlack> out;
    const char* v = std::getenv("AURORA_TEST_BLACK");
    std::string all = v != nullptr ? v : "";
    while (!all.empty()) {
      const auto end = all.find(';');
      const std::string item = all.substr(0, end);
      all = end == std::string::npos ? "" : all.substr(end + 1);
      const auto at = item.find('@');
      if (at == std::string::npos) {
        continue;
      }
      TestBlack test{};
      test.atMs = std::strtoull(item.c_str() + at + 1, nullptr, 10);
      const std::string what = item.substr(0, at);
      if (what == "picture") {
        test.what = TestBlack::What::Picture;
      } else if (what == "window") {
        test.what = TestBlack::What::Window;
      } else if (what == "second") {
        test.what = TestBlack::What::Second;
      } else if (std::sscanf(what.c_str(), "%f,%f,%f,%f", &test.rect[0], &test.rect[1], &test.rect[2], &test.rect[3]) == 4) {
        test.what = TestBlack::What::Part;
      } else {
        continue;
      }
      out.push_back(test);
    }
    return out;
  }();
  return s_tests;
}
uint64_t test_now_ms() {
  static const uint64_t s_start = presentation::now_nanos();
  return (presentation::now_nanos() - s_start) / 1'000'000ull;
}

void clear(const wgpu::CommandEncoder& encoder, const wgpu::TextureView& view) {
  const std::array attachments{
      wgpu::RenderPassColorAttachment{
          .view = view,
          .loadOp = wgpu::LoadOp::Clear,
          .storeOp = wgpu::StoreOp::Store,
          .clearValue = {0.0, 0.0, 0.0, 1.0},
      },
  };
  const wgpu::RenderPassDescriptor descriptor{
      .label = "Test black",
      .colorAttachmentCount = attachments.size(),
      .colorAttachments = attachments.data(),
  };
  encoder.BeginRenderPass(&descriptor).End();
}
} // namespace

bool enabled() noexcept {
  static const bool sOn = [] {
    const char* v = std::getenv("AURORA_WINDOW_PROBE");
    return v == nullptr || v[0] != '0';
  }();
  return sOn;
}

wgpu::TextureUsage surface_usage(wgpu::TextureUsage usage, const wgpu::SurfaceCapabilities& caps) noexcept {
  if (!enabled()) {
    return usage;
  }
  if (!(caps.usages & wgpu::TextureUsage::TextureBinding)) {
    Log.info("The window's picture can't be read on this system: window probe off");
    return usage;
  }
  return usage | wgpu::TextureUsage::TextureBinding;
}

void test_black_picture(const wgpu::CommandEncoder& encoder, const webgpu::TextureWithSampler& source) noexcept {
  if (tests().empty() || !source.view) {
    return;
  }
  const uint64_t now = test_now_ms();
  for (auto& test : tests()) {
    if (test.done || now < test.atMs) {
      continue;
    }
    if (test.what == TestBlack::What::Picture) {
      test.done = true;
      clear(encoder, source.view);
      Log.info("AURORA_TEST_BLACK: the whole picture black for one present");
    } else if (test.what == TestBlack::What::Part && webgpu::g_CopyDimmedPipeline &&
               source.format == webgpu::g_graphicsConfig.surfaceConfiguration.format) {
      test.done = true;
      const wgpu::TextureDescriptor descriptor{
          .label = "Test black source",
          .usage = wgpu::TextureUsage::TextureBinding,
          .size = {1, 1, 1},
          .format = wgpu::TextureFormat::RGBA8Unorm,
      };
      webgpu::TextureWithSampler black;
      black.texture = g_device.CreateTexture(&descriptor);
      black.view = black.texture.CreateView();
      black.sampler = sampler();
      const std::array attachments{
          wgpu::RenderPassColorAttachment{
              .view = source.view,
              .loadOp = wgpu::LoadOp::Load,
              .storeOp = wgpu::StoreOp::Store,
          },
      };
      const wgpu::RenderPassDescriptor passDescriptor{
          .label = "Test black part",
          .colorAttachmentCount = attachments.size(),
          .colorAttachments = attachments.data(),
      };
      const auto pass = encoder.BeginRenderPass(&passDescriptor);
      const wgpu::Color blend{0.0, 0.0, 0.0, 1.0};
      pass.SetPipeline(webgpu::g_CopyDimmedPipeline);
      pass.SetBlendConstant(&blend);
      pass.SetBindGroup(0, webgpu::create_copy_bind_group(black), 0, nullptr);
      const auto w = static_cast<float>(source.size.width), h = static_cast<float>(source.size.height);
      pass.SetViewport(test.rect[0] * w, test.rect[1] * h, (test.rect[2] - test.rect[0]) * w,
                       (test.rect[3] - test.rect[1]) * h, 0.f, 1.f);
      pass.Draw(3);
      pass.End();
      Log.info("AURORA_TEST_BLACK: part of the picture black for one present");
    }
  }
}

void test_black_window(const wgpu::CommandEncoder& encoder, uint32_t display, const wgpu::TextureView& view) noexcept {
  if (tests().empty() || !view) {
    return;
  }
  const uint64_t now = test_now_ms();
  for (auto& test : tests()) {
    if (!test.done && now >= test.atMs &&
        test.what == (display == 0 ? TestBlack::What::Window : TestBlack::What::Second)) {
      test.done = true;
      clear(encoder, view);
      Log.info("AURORA_TEST_BLACK: window {} black for one present", display + 1);
    }
  }
}

int record(const wgpu::CommandEncoder& encoder, uint32_t display, const wgpu::Texture& surface,
           const wgpu::TextureView& view, const Shown& shown) noexcept {
  if (!enabled() || display >= Displays || !surface || !view) {
    return -1;
  }
  Display& d = g_displays[display];
  if (d.refused || !(surface.GetUsage() & wgpu::TextureUsage::TextureBinding)) {
    return -1;
  }
  const uint64_t start = presentation::now_nanos();
  const auto primaryFormat = webgpu::g_graphicsConfig.surfaceConfiguration.format;
  if (!d.target) {
    // The shared copy pipeline draws in the primary's format; anything else gets one of its own.
    d.targetFormat = is_8bit(primaryFormat) ? primaryFormat : wgpu::TextureFormat::BGRA8Unorm;
    if (d.targetFormat != primaryFormat && !g_pipeline) {
      g_pipeline = webgpu::create_copy_pipelines(d.targetFormat).opaque;
    }
    const wgpu::TextureDescriptor descriptor{
        .label = "Window probe",
        .usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc,
        .size = {Width, Height, 1},
        .format = d.targetFormat,
    };
    d.target = g_device.CreateTexture(&descriptor);
    d.targetView = d.target ? d.target.CreateView() : wgpu::TextureView{};
  }
  const auto& pipeline = d.targetFormat == primaryFormat ? webgpu::g_CopyPipeline : g_pipeline;
  if (!d.targetView || !pipeline) {
    d.refused = true;
    Log.warn("Window probe: could not be set up for window {}", display + 1);
    return -1;
  }
  const auto index = static_cast<uint32_t>(d.next % Pictures); // (only this thread moves `next`)
  Slot& slot = d.slots[index];
  if (slot.busy.load(std::memory_order_acquire)) {
    g_noSlot.fetch_add(1, std::memory_order_relaxed);
    return -1;
  }
  {
    std::lock_guard lock{d.mutex};
    if (slot.mapped != nullptr) {
      slot.mapped = nullptr;
      slot.buffer.Unmap();
    }
  }
  slot.busy.store(true, std::memory_order_release);
  if (!slot.buffer) {
    const wgpu::BufferDescriptor descriptor{
        .label = "Window probe readback",
        .usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
        .size = PictureBytes,
    };
    slot.buffer = g_device.CreateBuffer(&descriptor);
  }
  slot.shown = shown;
  slot.bgra = d.targetFormat == wgpu::TextureFormat::BGRA8Unorm || d.targetFormat == wgpu::TextureFormat::BGRA8UnormSrgb;

  webgpu::TextureWithSampler source;
  source.view = view;
  source.sampler = sampler();
  const std::array attachments{
      wgpu::RenderPassColorAttachment{
          .view = d.targetView,
          .loadOp = wgpu::LoadOp::Clear,
          .storeOp = wgpu::StoreOp::Store,
      },
  };
  const wgpu::RenderPassDescriptor passDescriptor{
      .label = "Window probe",
      .colorAttachmentCount = attachments.size(),
      .colorAttachments = attachments.data(),
      .timestampWrites = display == 0 ? webgpu::gpu_prof::pass_writes("Window probe") : nullptr,
  };
  const auto pass = encoder.BeginRenderPass(&passDescriptor);
  pass.SetPipeline(pipeline);
  pass.SetBindGroup(0, webgpu::create_copy_bind_group(source), 0, nullptr);
  pass.Draw(3);
  pass.End();
  const wgpu::TexelCopyTextureInfo src{.texture = d.target};
  const wgpu::TexelCopyBufferInfo dst{
      .layout = {.bytesPerRow = RowBytes, .rowsPerImage = Height},
      .buffer = slot.buffer,
  };
  const wgpu::Extent3D extent{Width, Height, 1};
  encoder.CopyTextureToBuffer(&src, &dst, &extent);
  g_recordNanos.fetch_add(presentation::now_nanos() - start, std::memory_order_relaxed);
  return static_cast<int>(display * Pictures + index);
}

void after_submit(int index) noexcept {
  if (index < 0) {
    return;
  }
  Display& d = g_displays[static_cast<uint32_t>(index) / Pictures];
  Slot& slot = d.slots[static_cast<uint32_t>(index) % Pictures];
  const uint64_t start = presentation::now_nanos();
  {
    std::lock_guard lock{d.mutex};
    if (d.samples.empty()) {
      d.samples.resize(History);
    }
    slot.serial = d.next++;
    AuroraWindowSample& sample = d.samples[slot.serial % History];
    sample = {};
    sample.atNanos = start;
    sample.serial = slot.serial;
    sample.brightness = -1.f;
    sample.generated = slot.shown.generated ? 1 : 0;
    sample.half = slot.shown.half ? 1 : 0;
  }
  slot.buffer.MapAsync(
      wgpu::MapMode::Read, 0, PictureBytes, wgpu::CallbackMode::AllowSpontaneous,
      [&slot, &d](wgpu::MapAsyncStatus status, wgpu::StringView) {
        if (status == wgpu::MapAsyncStatus::Success) {
          const uint64_t readStart = presentation::now_nanos();
          if (const auto* data = static_cast<const uint8_t*>(slot.buffer.GetConstMappedRange(0, PictureBytes))) {
            AuroraWindowSample measured{};
            measure(data, slot, measured);
            std::lock_guard lock{d.mutex};
            AuroraWindowSample& sample = d.samples[slot.serial % History];
            if (sample.serial == slot.serial) {
              sample.brightness = measured.brightness;
              std::memcpy(sample.cells, measured.cells, sizeof(sample.cells));
            }
            slot.mapped = data;
          }
          g_readNanos.fetch_add(presentation::now_nanos() - readStart, std::memory_order_relaxed);
        }
        slot.busy.store(false, std::memory_order_release);
      });
  g_recordNanos.fetch_add(presentation::now_nanos() - start, std::memory_order_relaxed);
  const uint64_t probes = g_probes.fetch_add(1, std::memory_order_relaxed) + 1;
  if (probes == 1800 || probes % 216000 == 0) {
    Log.info("window probe: {} pictures, {:.1f} us each to record, {:.1f} us each to read back, {} without a free buffer",
             probes, static_cast<double>(g_recordNanos.load()) / 1e3 / static_cast<double>(probes),
             static_cast<double>(g_readNanos.load()) / 1e3 / static_cast<double>(probes), g_noSlot.load());
  }
}

void shutdown() noexcept {
  for (auto& d : g_displays) {
    for (auto& slot : d.slots) {
      {
        std::lock_guard lock{d.mutex};
        slot.mapped = nullptr;
      }
      slot.buffer = {}; // (not under the lock: a read still on its way is called back here)
    }
    d.target = {};
    d.targetView = {};
  }
  g_pipeline = {};
  g_sampler = {};
}

namespace {
uint32_t copy_history(uint32_t display, AuroraWindowSample* out, uint32_t capacity) {
  if (display >= Displays || out == nullptr) {
    return 0;
  }
  Display& d = g_displays[display];
  std::lock_guard lock{d.mutex};
  const uint64_t have = std::min<uint64_t>(d.next - 1, History);
  const uint32_t count = static_cast<uint32_t>(std::min<uint64_t>(have, capacity));
  for (uint32_t i = 0; i < count; ++i) {
    out[i] = d.samples[(d.next - count + i) % History];
  }
  return count;
}

bool copy_picture(uint32_t display, uint64_t serial, uint8_t* rgb) {
  if (display >= Displays || rgb == nullptr || serial == 0) {
    return false;
  }
  Display& d = g_displays[display];
  std::lock_guard lock{d.mutex};
  const Slot& slot = d.slots[serial % Pictures];
  if (slot.mapped == nullptr || slot.serial != serial) {
    return false;
  }
  const bool bgra = slot.bgra;
  const uint8_t* in = slot.mapped;
  for (uint32_t i = 0; i < Width * Height; ++i, in += 4, rgb += 3) {
    rgb[0] = in[bgra ? 2 : 0];
    rgb[1] = in[1];
    rgb[2] = in[bgra ? 0 : 2];
  }
  return true;
}
} // namespace
} // namespace aurora::gfx::window_probe

uint32_t aurora_get_window_history(uint32_t display, AuroraWindowSample* samples, uint32_t capacity) {
  return aurora::gfx::window_probe::copy_history(display, samples, capacity);
}

bool aurora_get_window_picture(uint32_t display, uint64_t serial, uint8_t* rgb) {
  return aurora::gfx::window_probe::copy_picture(display, serial, rgb);
}
