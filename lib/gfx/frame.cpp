#include "../render_profile.hpp"
#include <condition_variable>
#include "../gx/command_processor.hpp"
#include "../gx/frame_interpolation.hpp"
#include "encoding.hpp"
#include "frame.hpp"
#include "presentation.hpp"

#include "pipeline_cache.hpp"
#include "readback/readback.hpp"
#include "depth_peek.hpp"
#include "color_peek.hpp"
#include "recording.hpp"
#include "render_worker.hpp"
#include "resource_cache.hpp"
#include "tex_copy_conv.hpp"
#include "tex_palette_conv.hpp"
#include "texture_replacement.hpp"
#include "../gx/gx.hpp"
#ifdef AURORA_ENABLE_RMLUI
#include "../rmlui/pipeline.hpp"
#endif
#include "../webgpu/gpu.hpp"
#include "../webgpu/gpu_prof.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <tracy/Tracy.hpp>
#include <magic_enum.hpp>

namespace aurora::gfx {
using namespace detail;
using webgpu::g_device;
using webgpu::g_instance;
using webgpu::g_queue;

bool wait_for_staging_buffer(size_t slot);

namespace {
constexpr Module Log{"aurora::gfx"};

Resources g_resources;
std::mutex g_progressMutex;
std::condition_variable g_progressChanged;
uint64_t g_progressGeneration = 0;

void notify_gpu_progress() {
  {
    std::lock_guard lock{g_progressMutex};
    ++g_progressGeneration;
  }

  g_progressChanged.notify_all();
}

enum class BufferMapState {
  Unmapped,
  Mapping,
  Mapped,
};

std::array<wgpu::Buffer, StagingBufferCount> g_stagingBuffers;
std::array<std::atomic<BufferMapState>, StagingBufferCount> g_mappingStates;
// Uniform range size now, and the size a frame asked for (B15). Written by the game thread between frames;
// the render worker reads the size only for MapAsync, never while the size changes (it is idle then).
std::atomic<uint64_t> g_uniformBufferSize{UniformBufferSize};
std::atomic<uint64_t> g_uniformGrowTarget{0};
// Whether the pending resize comes from presize_uniform_range (screens x slots, set while a race loads) or from a
// frame that ran short (the safety net); only for the log line.
std::atomic<bool> g_uniformResizeIsPresize{false};
std::atomic<uint32_t> g_expectedViews{1};
// The highest interpolation target the current race may reach (aurora_set_interpolation_size_hint), 0 = none.
std::atomic<uint32_t> g_interpolationSizeHint{0};

// Race frame-time watch (B15 check): armed when a race's screen count arrives, started by the first frame that
// stages interpolation copies, it logs the game-thread frame intervals of the next 600 frames (10 s at 60).
std::atomic<bool> g_frameWatchArmed{false};
int g_frameWatchFrames = -1;
uint32_t g_frameWatchStartFrame = 0;
double g_frameWatchMaxMs = 0.0;
uint32_t g_frameWatchMaxFrame = 0;
uint32_t g_frameWatchOver20 = 0;
uint32_t g_frameWatchResizes = 0;
std::string g_frameWatchList;
std::vector<float> g_frameWatchMs;
std::chrono::steady_clock::time_point g_lastBeginFrame{};

uint64_t staging_buffer_size() noexcept {
  return UniformStagingOffset + g_uniformBufferSize.load(std::memory_order_acquire);
}
uint32_t g_frameIndex = UINT32_MAX;
uint32_t g_nextStorageBase = 0;

std::array<FramePacket, FrameSlotCount> g_framePackets;
uint64_t g_nextFrameId = 1;
render_worker::FrameSlotPool g_frameSlots{FrameSlotCount};
render_worker::FrameSlotPool g_stagingSlots{StagingBufferCount};

struct RuntimeDrawType {
  std::string label;
  DrawCallback draw = nullptr;
  void* userdata = nullptr;
  uint32_t generation = 1;
};

struct RuntimeEncoderTaskType {
  std::string label;
  EncoderTaskCallback callback = nullptr;
  void* userdata = nullptr;
  EncoderTaskCompletionCallback afterSubmit = nullptr;
  bool replayInInterpolatedFrames = false;
  uint32_t generation = 1;
};

constexpr uint32_t draw_type_index(DrawTypeId id) { return static_cast<uint32_t>(id & 0xFFFFFFFFu); }

constexpr uint32_t draw_type_generation(DrawTypeId id) { return static_cast<uint32_t>(id >> 32); }

constexpr DrawTypeId make_draw_type_id(uint32_t index, uint32_t generation) {
  return static_cast<DrawTypeId>(generation) << 32 | index;
}

std::vector<RuntimeDrawType> g_runtimeDrawTypes;
std::vector<uint32_t> g_freeDrawTypeSlots;
std::vector<RuntimeEncoderTaskType> g_runtimeEncoderTaskTypes;
std::vector<uint32_t> g_freeEncoderTaskTypeSlots;
std::mutex g_runtimeTypeMutex;

// Requires g_runtimeTypeMutex held.
const RuntimeDrawType* find_runtime_draw_type_locked(DrawTypeId id) {
  const auto idx = draw_type_index(id);

  if (id == InvalidDrawType || idx >= g_runtimeDrawTypes.size()) {
    return nullptr;
  }

  const auto& slot = g_runtimeDrawTypes[idx];

  if (slot.generation != draw_type_generation(id) || slot.draw == nullptr) {
    return nullptr;
  }

  return &slot;
}

// Requires g_runtimeTypeMutex held.
const RuntimeEncoderTaskType* find_runtime_encoder_task_type_locked(EncoderTaskId id) {
  const auto idx = draw_type_index(id);

  if (id == InvalidEncoderTask || idx >= g_runtimeEncoderTaskTypes.size()) {
    return nullptr;
  }

  const auto& slot = g_runtimeEncoderTaskTypes[idx];

  if (slot.generation != draw_type_generation(id) || slot.callback == nullptr) {
    return nullptr;
  }

  return &slot;
}

using PresentClock = std::chrono::steady_clock;
constexpr auto PresentFpsWindow = std::chrono::seconds{1};
std::mutex g_presentStatsMutex;
std::deque<PresentClock::time_point> g_presentTimes;
std::atomic_bool g_processEventsQueued = false;
std::atomic_int64_t g_lastPresentNs = 0;
std::atomic_int64_t g_presentPeriodNs = 0;
std::atomic_int64_t g_cpuFrameTimeNs = 0;
PresentClock::time_point g_cpuFrameStart;
constexpr auto FrameStartSafetyMargin = std::chrono::milliseconds{2};
constexpr auto MaxPacingSample = std::chrono::milliseconds{250};
constexpr uint32_t PacingEmaWeight = 8;

int64_t timestamp_ns(PresentClock::time_point time) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
}

int64_t duration_ns(PresentClock::duration duration) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count();
}

void update_ema(std::atomic_int64_t& value, int64_t sample) {
  if (sample <= 0 || sample > duration_ns(MaxPacingSample)) {
    return;
  }

  int64_t current = value.load(std::memory_order_acquire);

  while (true) {
    const int64_t next = current == 0 ? sample : current + (sample - current) / static_cast<int64_t>(PacingEmaWeight);

    if (value.compare_exchange_weak(current, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
      return;
    }
  }
}

void prune_present_times(PresentClock::time_point now) {
  while (!g_presentTimes.empty() && g_presentTimes.front() + PresentFpsWindow < now) {
    g_presentTimes.pop_front();
  }
}

void process_events() {
  ZoneScopedN("ProcessEvents");

  if (g_instance) {
    g_instance.ProcessEvents();
  }
}

void enqueue_process_events() {
  if (render_worker::is_worker_thread()) {
    process_events();
    return;
  }

  bool expected = false;

  if (!g_processEventsQueued.compare_exchange_strong(expected, true, std::memory_order_acq_rel,
                                                     std::memory_order_acquire)) {
    return;
  }

  render_worker::enqueue_work([] {
    process_events();
    g_processEventsQueued.store(false, std::memory_order_release);
  });
}

void wait_for_gpu_progress(std::chrono::nanoseconds sleepDuration) {
  uint64_t generation;
  {
    std::lock_guard lock{g_progressMutex};
    generation = g_progressGeneration;
  }

  if (render_worker::is_idle()) {
    enqueue_process_events();
  }

  {
    std::unique_lock lock{g_progressMutex};
    thread::wait_for(g_progressChanged, lock, sleepDuration, [&] { return generation != g_progressGeneration; });
  }
  render_worker::service_producer_wait();
}

void pace_frame_start() {
  ZoneScopedN("Frame start pacing");

  if (g_frameSlots.free_count() == FrameSlotCount) {
    return;
  }

  const int64_t lastPresentNs = g_lastPresentNs.load(std::memory_order_acquire);
  const int64_t presentPeriodNs = g_presentPeriodNs.load(std::memory_order_acquire);
  const int64_t cpuFrameTimeNs = g_cpuFrameTimeNs.load(std::memory_order_acquire);

  if (lastPresentNs == 0 || presentPeriodNs == 0 || cpuFrameTimeNs == 0) {
    return;
  }

  const int64_t safetyMarginNs = duration_ns(FrameStartSafetyMargin);
  const int64_t targetStartNs = lastPresentNs + presentPeriodNs - cpuFrameTimeNs - safetyMarginNs;
  int64_t nowNs = timestamp_ns(PresentClock::now());

  if (targetStartNs <= nowNs) {
    return;
  }

  const double initialWaitMs = static_cast<double>(targetStartNs - nowNs) / 1'000'000.0;
  TracyPlot("aurora: frameStartPaceWaitMs", initialWaitMs);

  while (nowNs < targetStartNs) {
    const int64_t remainingNs = targetStartNs - nowNs;
    const auto sleepDuration =
        remainingNs > 1'000'000 ? std::chrono::milliseconds{1} : std::chrono::nanoseconds{remainingNs};
    wait_for_gpu_progress(sleepDuration);
    nowNs = timestamp_ns(PresentClock::now());
  }
}

// Glitch recorder (B36 freeze): when each staging buffer's map was asked for, and the longest map (request to
// callback) and the longest wait of the frame-producing thread for a frame slot / mapped staging buffer since the
// last frame began. A wait over WaitEventMs is also a graphics event.
std::array<std::atomic<uint64_t>, StagingBufferCount> g_mapRequestNs{};
std::atomic<uint32_t> g_longestMapUs{0};
std::atomic<uint32_t> g_longestProducerWaitUs{0};
constexpr double WaitEventMs = 50.0;

void note_max(std::atomic<uint32_t>& target, uint32_t value) {
  uint32_t current = target.load(std::memory_order_relaxed);
  while (current < value && !target.compare_exchange_weak(current, value, std::memory_order_relaxed)) {
  }
}

void note_producer_wait(const char* what, size_t slot, PresentClock::time_point start) {
  const double ms = std::chrono::duration<double, std::milli>{PresentClock::now() - start}.count();
  note_max(g_longestProducerWaitUs, static_cast<uint32_t>(ms * 1000.0));
  if (ms >= WaitEventMs) {
    presentation::note_gfx_event(fmt::format("frame producer waited {:.1f} ms for {} (staging slot {}, frame {})", ms,
                                             what, slot, g_frameIndex));
  }
}

void map_staging_buffer(size_t slot, bool releaseSlotOnCompletion = false) {
  auto expected = BufferMapState::Unmapped;

  if (!g_mappingStates[slot].compare_exchange_strong(expected, BufferMapState::Mapping, std::memory_order_acq_rel,
                                                     std::memory_order_acquire)) {
    return;
  }

  g_mapRequestNs[slot].store(presentation::now_nanos(), std::memory_order_relaxed);
  g_stagingBuffers[slot].MapAsync(
      wgpu::MapMode::Write, 0, staging_buffer_size(), wgpu::CallbackMode::AllowSpontaneous,
      [slot, releaseSlotOnCompletion](wgpu::MapAsyncStatus status, wgpu::StringView message) {
        {
          const uint64_t asked = g_mapRequestNs[slot].load(std::memory_order_relaxed);
          const double ms = asked != 0 ? static_cast<double>(presentation::now_nanos() - asked) / 1e6 : 0.0;
          note_max(g_longestMapUs, static_cast<uint32_t>(ms * 1000.0));
          if (ms >= WaitEventMs) {
            presentation::note_gfx_event(fmt::format("staging buffer {} ({} MiB) mapped {:.1f} ms after it was asked "
                                                     "for ({})",
                                                     slot, staging_buffer_size() >> 20, ms,
                                                     magic_enum::enum_name(status)));
          }
        }
        if (status == wgpu::MapAsyncStatus::CallbackCancelled || status == wgpu::MapAsyncStatus::Aborted) {
          Log.warn("Buffer mapping {}: {}", magic_enum::enum_name(status), message);
          g_mappingStates[slot].store(BufferMapState::Unmapped, std::memory_order_release);

          if (releaseSlotOnCompletion) {
            g_stagingSlots.release(slot);
          }
          notify_gpu_progress();
          return;
        }

        AURORA_ASSERT(status == wgpu::MapAsyncStatus::Success, "Buffer mapping failed: {} {}",
                      magic_enum::enum_name(status), message);
        g_mappingStates[slot].store(BufferMapState::Mapped, std::memory_order_release);

        if (releaseSlotOnCompletion) {
          g_stagingSlots.release(slot);
        }
        notify_gpu_progress();
      });
}
void create_uniform_bind_group() {
  const std::array entries{
      wgpu::BindGroupEntry{
          .binding = 0,
          .buffer = g_resources.uniformBuffer,
          .size = gx::MaxUniformSize,
      },
  };

  const wgpu::BindGroupDescriptor bindGroupDescriptor{
      .label = "Uniform bind group",
      .layout = g_resources.uniformBindGroupLayout,
      .entryCount = entries.size(),
      .entries = entries.data(),
  };

  g_resources.uniformBindGroup = g_device.CreateBindGroup(&bindGroupDescriptor);
}

// Grows the uniform range between frames (B15): every staging buffer and the GPU uniform buffer are made anew at
// the larger size. Safe only with nothing in flight, so it first drains the render worker (every frame slot is
// released at the end of its frame's work) and waits until each staging buffer is mapped again (all staging slots
// free). Bind groups made from the old buffer elsewhere are cached by descriptor, so the new buffer gets new ones
// and the old ones expire. One stall of a few milliseconds per step.
void grow_uniform_buffers() {
  const uint64_t from = g_uniformBufferSize.load(std::memory_order_acquire);
  const uint64_t to = g_uniformGrowTarget.exchange(0, std::memory_order_acq_rel);
  const bool presize = g_uniformResizeIsPresize.exchange(false, std::memory_order_acq_rel);
  if (to == 0 || to == from) {
    return;
  }
  if (g_frameWatchFrames >= 0) {
    ++g_frameWatchResizes;
  }
  const auto start = PresentClock::now();
  render_worker::synchronize();
  for (size_t slot = 0; slot < g_stagingBuffers.size(); ++slot) {
    while (g_mappingStates[slot].load(std::memory_order_acquire) == BufferMapState::Mapping) {
      wait_for_gpu_progress(std::chrono::milliseconds{1});
    }
  }
  render_worker::synchronize();
  const auto drained = PresentClock::now();

  g_uniformBufferSize.store(to, std::memory_order_release);
  for (size_t slot = 0; slot < g_stagingBuffers.size(); ++slot) {
    g_stagingBuffers[slot].Destroy();
    const auto label = fmt::format("Staging Buffer {}", slot);
    const wgpu::BufferDescriptor descriptor{
        .label = label.c_str(),
        .usage = wgpu::BufferUsage::MapWrite | wgpu::BufferUsage::CopySrc,
        .size = staging_buffer_size(),
    };
    g_stagingBuffers[slot] = g_device.CreateBuffer(&descriptor);
    g_mappingStates[slot].store(BufferMapState::Unmapped, std::memory_order_release);
  }
  g_resources.uniformBuffer.Destroy();
  const wgpu::BufferDescriptor uniformDescriptor{
      .label = "Shared Uniform Buffer",
      .usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst,
      .size = to,
  };
  g_resources.uniformBuffer = g_device.CreateBuffer(&uniformDescriptor);
  create_uniform_bind_group();
  for (size_t slot = 0; slot < g_stagingBuffers.size(); ++slot) {
    map_staging_buffer(slot);
  }
  const auto made = PresentClock::now();
  for (size_t slot = 0; slot < g_stagingBuffers.size(); ++slot) {
    wait_for_staging_buffer(slot);
  }
  const auto end = PresentClock::now();
  constexpr auto ms = [](auto d) { return std::chrono::duration<double, std::milli>{d}.count(); };
  Log.info("uniform staging {} {} -> {} MiB before frame {}: stall {:.1f} ms (drain {:.1f}, make {:.1f}, map {:.1f}); "
           "whole staging buffer {} MiB x {}",
           presize ? "sized for the race" : "grown on demand", from >> 20, to >> 20, g_frameIndex, ms(end - start),
           ms(drained - start), ms(made - drained), ms(end - made), staging_buffer_size() >> 20,
           g_stagingBuffers.size());
  presentation::note_gfx_event(fmt::format("uniform staging {} {} -> {} MiB: stall {:.1f} ms",
                                           presize ? "sized for the race" : "grown on demand", from >> 20, to >> 20,
                                           ms(end - start)));
}
} // namespace

namespace detail {

Resources& resources() noexcept { return g_resources; }

uint64_t uniform_buffer_size() noexcept { return g_uniformBufferSize.load(std::memory_order_acquire); }

void request_uniform_growth(uint64_t bytes) noexcept {
  const uint64_t current = g_uniformBufferSize.load(std::memory_order_acquire);
  if (current >= MaxUniformBufferSize) {
    return;
  }
  uint64_t target = current + UniformBufferGrowStep;
  while (target < bytes && target < MaxUniformBufferSize) {
    target += UniformBufferGrowStep;
  }
  target = std::min(target, MaxUniformBufferSize);
  uint64_t pending = g_uniformGrowTarget.load(std::memory_order_acquire);
  while (pending < target && !g_uniformGrowTarget.compare_exchange_weak(pending, target, std::memory_order_acq_rel)) {
  }
}

// Uniform bytes a frame needs, sized for the heaviest course measured (B34, Dec 10, 2026; new bloom, MSAA 4):
//   own draws: GBA Bowser Castle 3 (0x19) 20.5 MiB at 8 screens, 31.3 at 12 (Luigi Circuit 7.3 / 11.3), so
//   4 MiB that doesn't follow the screens plus 2.6 MiB a screen, with 25% margin. Own draws must fit: one that
//   doesn't is drawn from the frame's first block (recording.cpp, uniform_fits) and the range grows.
//   interpolation copies, per slot: 30.5 MiB at 12 screens on 0x19 with one slot, ~1.4x own on Luigi at 8
//   screens and 240 (B15), so 2.6 MiB a screen a slot. Copies that don't fit are only dropped (that draw
//   presents uninterpolated), so the cap may cut them.
// Races of 3+ screens run at 30 (GameScene::SetFramerate), so 60 there is one slot (B15's formula counted
// none, which left 12 screens at "30 interpolated to 60" at 24 MiB). Whole 8 MiB, at least the 24 MiB start
// (1 player without interpolation keeps 24 MiB), at most the 160 MiB cap.
uint64_t expected_uniform_bytes(uint32_t views, uint32_t interpolationFps) noexcept {
  const uint32_t sourceFps = views > 2 ? 30u : 60u;
  const uint32_t slots = interpolationFps > sourceFps
                             ? std::min<uint32_t>(interpolationFps / sourceFps - 1, gx::MaxInterpolatedFrames)
                             : 0;
  const double own = 4.0 + 2.6 * views;
  const double mib = own * 1.25 + 2.6 * views * slots;
  constexpr uint64_t Granule = 8ull << 20;
  const auto bytes = static_cast<uint64_t>(mib * 1024.0 * 1024.0);
  uint64_t rounded = (bytes + Granule - 1) / Granule * Granule;
  // AURORA_UNIFORM_MIN_MIB=<n> (testing, B34): never size below n MiB, to measure peaks without running short.
  static const uint64_t sMinBytes = [] {
    const char* v = std::getenv("AURORA_UNIFORM_MIN_MIB");
    return v != nullptr ? static_cast<uint64_t>(std::strtoull(v, nullptr, 10)) << 20 : 0ull;
  }();
  rounded = std::max(rounded, sMinBytes);
  // AURORA_UNIFORM_FIXED_MIB=<n> (testing, B34): size the race at exactly n MiB, to exercise the short-frame
  // guard and the growth after it.
  static const uint64_t sFixedBytes = [] {
    const char* v = std::getenv("AURORA_UNIFORM_FIXED_MIB");
    return v != nullptr ? static_cast<uint64_t>(std::strtoull(v, nullptr, 10)) << 20 : 0ull;
  }();
  if (sFixedBytes != 0) {
    rounded = sFixedBytes;
  }
  return std::clamp(rounded, UniformBufferSize, MaxUniformBufferSize);
}

void presize_uniform_range(bool allowShrink) noexcept {
  const uint32_t views = g_expectedViews.load(std::memory_order_acquire);
  // The race may reach a higher rate than it starts at (Auto starts native 60 and can drop to 30 interpolated
  // to 60): size for that at race load, so the first switch doesn't resize mid-race (564 ms at 8 screens, B34
  // follow-up). Set by the runtime with aurora_set_interpolation_size_hint.
  const uint32_t fps =
      std::max(gx::configured_frame_interpolation_fps(), g_interpolationSizeHint.load(std::memory_order_acquire));
  uint64_t target = expected_uniform_bytes(views, fps);
  // Down only when a race loads (set_expected_views): a race with fewer screens, or interpolation turned down,
  // gives the memory back inside the loading. A rate change during a race (Auto switching between 60 and
  // 30 interpolated, or the F10 setting) only ever grows the range: each resize drains the GPU and remakes
  // the buffers, a 60-390 ms stall, and Auto switched back and forth (B34 / B36).
  //
  // Shrinking at race load is also held back now (B36 freeze): every race had re-made the staging buffers up to
  // three times (back down in the menus, up for the screens, up again for the 30i copies), seven re-makes by
  // race 3 of the user's 12-screen session, and an 11 s freeze followed one of them. So the range keeps the
  // session's largest size and only gives memory back when the GPU's memory runs short (over 90% of the video
  // or GPU-visible system budget, AuroraStats from DXGI) or AURORA_UNIFORM_SHRINK=1 (testing, the old rule).
  static const bool sShrinkAlways = [] {
    const char* v = std::getenv("AURORA_UNIFORM_SHRINK");
    return v != nullptr && v[0] == '1';
  }();
  const auto& stats = g_resources.stats;
  const auto overNinety = [](uint32_t used, uint32_t budget) { return budget != 0 && used * 10ull >= budget * 9ull; };
  const bool memoryShort = overNinety(stats.videoMemoryUsageMiB, stats.videoMemoryBudgetMiB) ||
                           overNinety(stats.systemMemoryUsageMiB, stats.systemMemoryBudgetMiB);
  if (!allowShrink || !(sShrinkAlways || memoryShort)) {
    target = std::max(target, g_uniformBufferSize.load(std::memory_order_acquire));
  }
  g_uniformResizeIsPresize.store(target != g_uniformBufferSize.load(std::memory_order_acquire),
                                 std::memory_order_release);
  g_uniformGrowTarget.store(target, std::memory_order_release);
  if (fps != 0 && views > 1) {
    g_frameWatchArmed.store(true, std::memory_order_release);
  }
  Log.info("uniform staging: {} screens, interpolation {} -> {} MiB ({} MiB now)", views, fps, target >> 20,
           g_uniformBufferSize.load(std::memory_order_acquire) >> 20);
}

void set_expected_views(uint32_t views) noexcept {
  g_expectedViews.store(std::max<uint32_t>(views, 1), std::memory_order_release);
  presize_uniform_range(true);
}

void set_interpolation_size_hint(uint32_t fps) noexcept {
  if (g_interpolationSizeHint.exchange(fps, std::memory_order_acq_rel) != fps && fps != 0) {
    presize_uniform_range(false);
  }
}

void note_frame_interpolated() noexcept {
  if (g_frameWatchArmed.exchange(false, std::memory_order_acq_rel)) {
    g_frameWatchFrames = 0;
    g_frameWatchStartFrame = g_frameIndex;
    g_frameWatchMaxMs = 0.0;
    g_frameWatchMaxFrame = 0;
    g_frameWatchOver20 = 0;
    g_frameWatchResizes = 0;
    g_frameWatchList.clear();
    g_frameWatchMs.clear();
  }
}

const wgpu::Buffer& staging_buffer(size_t slot) { return g_stagingBuffers[slot]; }

std::optional<RegisteredDrawType> find_runtime_draw_type(DrawTypeId id) {
  std::lock_guard lock{g_runtimeTypeMutex};
  const auto* slot = find_runtime_draw_type_locked(id);

  if (slot == nullptr) {
    return std::nullopt;
  }

  return RegisteredDrawType{.draw = slot->draw, .userdata = slot->userdata};
}

std::optional<RegisteredEncoderTaskType> find_runtime_encoder_task_type(EncoderTaskId id) {
  std::lock_guard lock{g_runtimeTypeMutex};
  const auto* slot = find_runtime_encoder_task_type_locked(id);

  if (slot == nullptr) {
    return std::nullopt;
  }

  return RegisteredEncoderTaskType{
      .callback = slot->callback,
      .userdata = slot->userdata,
      .afterSubmit = slot->afterSubmit,
      .label = slot->label,
      .replayInInterpolatedFrames = slot->replayInInterpolatedFrames,
  };
}

} // namespace detail

wgpu::Device device() noexcept { return g_device; }

wgpu::Queue queue() noexcept { return g_queue; }

wgpu::TextureFormat color_format() noexcept { return webgpu::g_graphicsConfig.surfaceConfiguration.format; }

wgpu::TextureFormat depth_format() noexcept { return webgpu::g_graphicsConfig.depthFormat; }

uint32_t sample_count() noexcept { return webgpu::g_graphicsConfig.msaaSamples; }

RenderTargetLayout scene_render_target_layout() noexcept {
  RenderTargetLayout layout{
      .colorAttachmentCount = 1,
      .colorAttachments = {{{
          .semantic = ColorAttachmentSemantic::SceneColor,
          .format = webgpu::g_frameBuffer.format,
          .width = webgpu::g_frameBuffer.size.width,
          .height = webgpu::g_frameBuffer.size.height,
      }}},
      .depthStencilFormat = webgpu::g_graphicsConfig.depthFormat,
      .sampleCount = webgpu::g_graphicsConfig.msaaSamples,
  };
  if (webgpu::g_graphicsConfig.normalBuffer) {
    layout.colorAttachments[layout.colorAttachmentCount++] = {
        .semantic = ColorAttachmentSemantic::Normal,
        .format = webgpu::g_normalBuffer.format,
        .width = webgpu::g_normalBuffer.size.width,
        .height = webgpu::g_normalBuffer.size.height,
    };
  }
  if (webgpu::ensure_racer_mask()) {
    layout.colorAttachments[layout.colorAttachmentCount++] = {
        .semantic = ColorAttachmentSemantic::RacerMask,
        .format = webgpu::RacerMaskFormat,
        .width = webgpu::racer_mask().size.width,
        .height = webgpu::racer_mask().size.height,
    };
  }
  finalize_render_target_layout(layout);
  return layout;
}

bool uses_reversed_z() noexcept { return gx::UseReversedZ; }

DrawTypeId register_draw_type(const DrawTypeDescriptor& desc) {
  if (desc.draw == nullptr) {
    Log.warn("register_draw_type: draw callback is null");
    return InvalidDrawType;
  }

  std::lock_guard lock{g_runtimeTypeMutex};
  uint32_t idx;

  if (!g_freeDrawTypeSlots.empty()) {
    idx = g_freeDrawTypeSlots.back();
    g_freeDrawTypeSlots.pop_back();
  } else {
    idx = static_cast<uint32_t>(g_runtimeDrawTypes.size());
    g_runtimeDrawTypes.emplace_back();
  }

  auto& slot = g_runtimeDrawTypes[idx];
  slot.label = desc.label != nullptr ? desc.label : "";
  slot.draw = desc.draw;
  slot.userdata = desc.userdata;
  return make_draw_type_id(idx, slot.generation);
}

void unregister_draw_type(DrawTypeId type) noexcept {
  std::lock_guard lock{g_runtimeTypeMutex};

  if (find_runtime_draw_type_locked(type) == nullptr) {
    return;
  }

  const auto idx = draw_type_index(type);
  auto& slot = g_runtimeDrawTypes[idx];
  slot.label.clear();
  slot.draw = nullptr;
  slot.userdata = nullptr;
  ++slot.generation;
  g_freeDrawTypeSlots.push_back(idx);
}

EncoderTaskId register_encoder_task_type(const EncoderTaskDescriptor& desc) {
  if (desc.callback == nullptr) {
    Log.warn("register_encoder_task_type: callback is null");
    return InvalidEncoderTask;
  }

  std::lock_guard lock{g_runtimeTypeMutex};
  uint32_t idx;

  if (!g_freeEncoderTaskTypeSlots.empty()) {
    idx = g_freeEncoderTaskTypeSlots.back();
    g_freeEncoderTaskTypeSlots.pop_back();
  } else {
    idx = static_cast<uint32_t>(g_runtimeEncoderTaskTypes.size());
    g_runtimeEncoderTaskTypes.emplace_back();
  }

  auto& slot = g_runtimeEncoderTaskTypes[idx];
  slot.label = desc.label != nullptr ? desc.label : "";
  slot.callback = desc.callback;
  slot.userdata = desc.userdata;
  slot.afterSubmit = desc.afterSubmit;
  slot.replayInInterpolatedFrames = desc.replayInInterpolatedFrames;
  return make_draw_type_id(idx, slot.generation);
}

void unregister_encoder_task_type(EncoderTaskId type) noexcept {
  std::lock_guard lock{g_runtimeTypeMutex};

  if (find_runtime_encoder_task_type_locked(type) == nullptr) {
    return;
  }

  const auto idx = draw_type_index(type);
  auto& slot = g_runtimeEncoderTaskTypes[idx];
  slot.label.clear();
  slot.callback = nullptr;
  slot.userdata = nullptr;
  slot.afterSubmit = nullptr;
  ++slot.generation;
  g_freeEncoderTaskTypeSlots.push_back(idx);
}

void initialize() {
  g_frameIndex = 0;
  g_nextStorageBase = 0;
  gx::fifo::clear_staged_arrays();
  g_processEventsQueued.store(false, std::memory_order_release);
  g_lastPresentNs.store(0, std::memory_order_release);
  g_presentPeriodNs.store(0, std::memory_order_release);
  g_cpuFrameTimeNs.store(0, std::memory_order_release);
  g_cpuFrameStart = {};
  {
    std::lock_guard lock{g_presentStatsMutex};
    g_presentTimes.clear();
  }

  render_worker::initialize();
  // This appears to take a while and blocks the render thread for periods of time
  // render_worker::set_event_pump([] {
  //   if (g_instance) {
  //     g_instance.ProcessEvents();
  //   }
  // });
  readback::initialize();
  depth_peek::initialize();
  color_peek::initialize();
  tex_copy_conv::initialize();
  tex_palette_conv::initialize();

  // For uniform & storage buffer offset alignments
  g_device.GetLimits(&g_resources.limits);

  const auto createBuffer = [](wgpu::Buffer& out, wgpu::BufferUsage usage, uint64_t size, const char* label) {
    if (size <= 0) {
      return;
    }

    const wgpu::BufferDescriptor descriptor{
        .label = label,
        .usage = usage,
        .size = size,
    };

    out = g_device.CreateBuffer(&descriptor);
  };

  g_uniformBufferSize.store(UniformBufferSize, std::memory_order_release);
  g_uniformGrowTarget.store(0, std::memory_order_release);
  createBuffer(g_resources.uniformBuffer, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, UniformBufferSize,
               "Shared Uniform Buffer");
  createBuffer(g_resources.vertexBuffer,
               wgpu::BufferUsage::Storage | wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst, VertexBufferSize,
               "Shared Vertex Buffer");
  const auto patterns = gx::fifo::static_indices();
  createBuffer(g_resources.indexBuffer, wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst,
               IndexBufferSize + patterns.size_bytes(), "Shared Index Buffer");
  g_queue.WriteBuffer(g_resources.indexBuffer, IndexBufferSize, patterns.data(), patterns.size_bytes());
  createBuffer(g_resources.storageBuffer, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst, DeviceStorageSize,
               "Shared Storage Buffer");

  for (size_t i = 0; i < g_stagingBuffers.size(); ++i) {
    const auto label = fmt::format("Staging Buffer {}", i);
    createBuffer(g_stagingBuffers[i], wgpu::BufferUsage::MapWrite | wgpu::BufferUsage::CopySrc, staging_buffer_size(),
                 label.c_str());
  }

  for (auto& state : g_mappingStates) {
    state.store(BufferMapState::Unmapped, std::memory_order_release);
  }

  for (size_t slot = 0; slot < g_stagingBuffers.size(); ++slot) {
    map_staging_buffer(slot);
  }

  {
    constexpr std::array layoutEntries{
        // Vertex data buffer
        wgpu::BindGroupLayoutEntry{
            .binding = 0,
            .visibility = wgpu::ShaderStage::Vertex,
            .buffer =
                wgpu::BufferBindingLayout{
                    .type = wgpu::BufferBindingType::ReadOnlyStorage,
                },
        },
        // Storage data buffer
        wgpu::BindGroupLayoutEntry{
            .binding = 1,
            .visibility = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment,
            .buffer =
                wgpu::BufferBindingLayout{
                    .type = wgpu::BufferBindingType::ReadOnlyStorage,
                },
        },
    };

    const wgpu::BindGroupLayoutDescriptor layoutDesc{
        .label = "Static bind group layout",
        .entryCount = layoutEntries.size(),
        .entries = layoutEntries.data(),
    };

    g_resources.staticBindGroupLayout = g_device.CreateBindGroupLayout(&layoutDesc);
    const std::array entries{
        wgpu::BindGroupEntry{
            .binding = 0,
            .buffer = g_resources.vertexBuffer,
        },
        wgpu::BindGroupEntry{
            .binding = 1,
            .buffer = g_resources.storageBuffer,
        },
    };

    const wgpu::BindGroupDescriptor bindGroupDescriptor{
        .label = "Static bind group",
        .layout = g_resources.staticBindGroupLayout,
        .entryCount = entries.size(),
        .entries = entries.data(),
    };

    g_resources.staticBindGroup = g_device.CreateBindGroup(&bindGroupDescriptor);
  }

  {
    constexpr std::array layoutEntries{
        // Uniform buffer (dynamic offset)
        wgpu::BindGroupLayoutEntry{
            .binding = 0,
            .visibility = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment,
            .buffer =
                wgpu::BufferBindingLayout{
                    .type = wgpu::BufferBindingType::Uniform,
                    .hasDynamicOffset = true,
                },
        },
    };

    const wgpu::BindGroupLayoutDescriptor layoutDesc{
        .label = "Uniform bind group layout",
        .entryCount = layoutEntries.size(),
        .entries = layoutEntries.data(),
    };

    g_resources.uniformBindGroupLayout = g_device.CreateBindGroupLayout(&layoutDesc);
    create_uniform_bind_group();
  }

  gx::initialize();
#ifdef AURORA_ENABLE_RMLUI
  rmlui::initialize_pipeline();
#endif
  const auto cacheStart = std::chrono::steady_clock::now();
  initialize_pipeline_cache();
  Log.info("pipeline cache ready in {} ms",
           std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - cacheStart).count());
}

void shutdown() {
  render_worker::synchronize();
  render_worker::shutdown();
  g_processEventsQueued.store(false, std::memory_order_release);
  g_lastPresentNs.store(0, std::memory_order_release);
  g_presentPeriodNs.store(0, std::memory_order_release);
  g_cpuFrameTimeNs.store(0, std::memory_order_release);
  g_cpuFrameStart = {};
  {
    std::lock_guard lock{g_presentStatsMutex};
    g_presentTimes.clear();
  }

  shutdown_pipeline_cache();
  color_peek::shutdown();
  depth_peek::shutdown();
  readback::shutdown();
  tex_copy_conv::shutdown();
  tex_palette_conv::shutdown();
  texture_replacement::shutdown();
  gx::shutdown();
#ifdef AURORA_ENABLE_RMLUI
  rmlui::shutdown_pipeline();
#endif

  shutdown_resource_cache();
  {
    std::lock_guard lock{g_runtimeTypeMutex};
    g_runtimeDrawTypes.clear();
    g_freeDrawTypeSlots.clear();
    g_runtimeEncoderTaskTypes.clear();
    g_freeEncoderTaskTypeSlots.clear();
  }

  g_resources.vertexBuffer = {};
  g_resources.uniformBuffer = {};
  g_resources.indexBuffer = {};
  gx::fifo::clear_staged_arrays();
  g_resources.storageBuffer = {};
  g_stagingBuffers.fill({});

  for (auto& packet : g_framePackets) {
    packet = {};
  }

  shutdown_recording();
  g_resources.staticBindGroup = {};
  g_resources.staticBindGroupLayout = {};
  g_resources.uniformBindGroup = {};
  g_resources.uniformBindGroupLayout = {};
  g_frameIndex = UINT32_MAX;
  g_frameSlots.reset();
  g_stagingSlots.reset();

  for (auto& state : g_mappingStates) {
    state.store(BufferMapState::Unmapped, std::memory_order_release);
  }
}

bool wait_for_staging_buffer(size_t slot) {
  ZoneScopedN("Wait for buffer map");
  map_staging_buffer(slot);

  while (true) {
    const auto mappingState = g_mappingStates[slot].load(std::memory_order_acquire);

    if (mappingState == BufferMapState::Mapped) {
      return true;
    }

    if (mappingState == BufferMapState::Unmapped) {
      return false;
    }

    wait_for_gpu_progress(std::chrono::milliseconds{1});
  }
}

size_t acquire_frame_slot() {
  ZoneScopedN("Acquire frame slot");
  const auto waitStart = PresentClock::now();

  while (true) {
    if (const auto slot = g_frameSlots.try_acquire()) {
      const auto waitDuration = PresentClock::now() - waitStart;
      const double waitMs = std::chrono::duration<double, std::milli>{waitDuration}.count();
      TracyPlot("aurora: frameSlotWaitMs", waitMs);
      note_producer_wait("a free frame slot (the render worker still had 3 frames)", *slot, waitStart);
      return *slot;
    }

    wait_for_gpu_progress(std::chrono::microseconds{100});
  }
}

std::optional<size_t> acquire_mapped_staging_buffer() {
  ZoneScopedN("Acquire mapped staging buffer");
  const auto waitStart = PresentClock::now();

  while (true) {
    if (auto slot = g_stagingSlots.try_acquire()) {
      const auto mapStart = PresentClock::now();
      if (wait_for_staging_buffer(*slot)) {
        note_producer_wait("a free staging slot", *slot, waitStart);
        note_producer_wait("that staging buffer to map", *slot, mapStart);
        return *slot;
      }

      g_stagingSlots.release(*slot);
      return std::nullopt;
    }

    wait_for_gpu_progress(std::chrono::microseconds{100});
  }
}

bool begin_frame() {
  ZoneScoped;
  // pace_frame_start();
  g_resources.stats.longestMapUs = g_longestMapUs.exchange(0, std::memory_order_relaxed);
  g_resources.stats.longestProducerWaitUs = g_longestProducerWaitUs.exchange(0, std::memory_order_relaxed);
  {
    const auto now = PresentClock::now();
    if (g_frameWatchFrames >= 0 && g_lastBeginFrame.time_since_epoch().count() != 0) {
      const double intervalMs = std::chrono::duration<double, std::milli>{now - g_lastBeginFrame}.count();
      if (intervalMs > g_frameWatchMaxMs) {
        g_frameWatchMaxMs = intervalMs;
        g_frameWatchMaxFrame = g_frameIndex;
      }
      if (intervalMs > 20.0) {
        ++g_frameWatchOver20;
      }
      g_frameWatchMs.push_back(static_cast<float>(intervalMs));
      if (++g_frameWatchFrames >= 600) {
        // A stall is a frame 20 ms longer than the usual one: a slow machine (or 8 screens rendered
        // headless) can sit above 20 ms on every frame without any hitch.
        std::vector<float> sorted = g_frameWatchMs;
        std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
        const double median = sorted[sorted.size() / 2];
        uint32_t stalls = 0;
        for (size_t i = 0; i < g_frameWatchMs.size(); ++i) {
          if (g_frameWatchMs[i] > median + 20.0 && ++stalls <= 8) {
            g_frameWatchList += fmt::format(" {}:{:.1f}", g_frameWatchStartFrame + 1 + i, g_frameWatchMs[i]);
          }
        }
        Log.info("race frame times, 600 frames from frame {}: median {:.1f} ms, longest {:.1f} ms (frame {}), "
                 "{} over 20 ms, {} stalls (20 ms over the median){}{}; uniform resizes in the window: {}",
                 g_frameWatchStartFrame, median, g_frameWatchMaxMs, g_frameWatchMaxFrame, g_frameWatchOver20, stalls,
                 stalls != 0 ? ":" : "", g_frameWatchList, g_frameWatchResizes);
        // GPU memory at that point (B36 freeze): staging buffers live in GPU-visible system memory.
        const auto& st = g_resources.stats;
        Log.info("race memory: video {} of {} MiB, GPU-visible system {} of {} MiB; staging {} MiB x {} = {} MiB, "
                 "GPU uniform buffer {} MiB",
                 st.videoMemoryUsageMiB, st.videoMemoryBudgetMiB, st.systemMemoryUsageMiB, st.systemMemoryBudgetMiB,
                 staging_buffer_size() >> 20, g_stagingBuffers.size(),
                 (staging_buffer_size() * g_stagingBuffers.size()) >> 20, g_uniformBufferSize.load() >> 20);
        g_frameWatchFrames = -1;
      }
    }
    g_lastBeginFrame = now;
  }
  if (g_uniformGrowTarget.load(std::memory_order_acquire) != 0) {
    grow_uniform_buffers();
  }
  const size_t frameSlot = acquire_frame_slot();
  const auto stagingSlot = acquire_mapped_staging_buffer();
  if (!stagingSlot) {
    g_frameSlots.release(frameSlot);
    return false;
  }

  auto& frame = g_framePackets[frameSlot];
  frame.storageBase = g_nextStorageBase;
  frame.frameId = g_nextFrameId++;
  frame.frameIndex = g_frameIndex;
  frame.stagingBuffer = *stagingSlot;
  size_t bufferOffset = 0;
  const auto& stagingBuf = g_stagingBuffers[*stagingSlot];
  const auto mapBuffer = [&](ByteBuffer& buf, uint64_t size) {
    if (size <= 0) {
      return;
    }

    buf = ByteBuffer{static_cast<u8*>(stagingBuf.GetMappedRange(bufferOffset, size)), static_cast<size_t>(size)};
    bufferOffset += size;
  };

  // Same order as the staging offsets in encoding.cpp; uniforms last (UniformStagingOffset).
  mapBuffer(frame.verts, VertexBufferSize);
  mapBuffer(frame.indices, IndexBufferSize);
  mapBuffer(frame.storage, StorageBufferSize);
  if constexpr (UseTextureBuffer) {
    mapBuffer(frame.textureUpload, TextureUploadSize);
  }
  mapBuffer(frame.uniforms, uniform_buffer_size());

  begin_recording(frame, frameSlot);
  begin_pipeline_frame();
  gx::begin_frame_interpolation();
  render_worker::enqueue_begin_frame(frame.frameId, [frameSlot] {
    constexpr wgpu::CommandEncoderDescriptor EncoderDescriptor{.label = "Redraw encoder"};
    g_framePackets[frameSlot].encoder = g_device.CreateCommandEncoder(&EncoderDescriptor);
    webgpu::gpu_prof::frame_begin(g_framePackets[frameSlot].encoder);
  });
  g_cpuFrameStart = PresentClock::now();
  return true;
}

void end_frame(EndFrameCallback callback) {
  ZoneScoped;

  if (g_cpuFrameStart.time_since_epoch().count() != 0) {
    const auto cpuFrameTime = PresentClock::now() - g_cpuFrameStart;
    update_ema(g_cpuFrameTimeNs, duration_ns(cpuFrameTime));
    const double cpuFrameTimeMs = std::chrono::duration<double, std::milli>{cpuFrameTime}.count();
    TracyPlot("aurora: cpuFrameTimeMs", cpuFrameTimeMs);
  }

  const auto recorded = end_recording();
  auto& frame = *recorded.packet;
  const size_t frameSlot = recorded.frameSlot;
  const uint64_t frameId = frame.frameId;
  // Frames submit in order, including their replays. Only wrap between frames, leaving
  // room for the entire next staging region before accepting any cached array offsets.
  g_nextStorageBase = callback ? next_storage_base(frame.storageBase, static_cast<uint32_t>(frame.storage.size()),
                                                   g_resources.limits.minStorageBufferOffsetAlignment)
                               : 0;
  if (g_nextStorageBase == 0) {
    gx::fifo::clear_staged_arrays();
  }
  end_pipeline_frame();
  ++g_frameIndex;
  // Interpolated copies are written into the mapped staging buffer, so this precedes the unmap.
  gx::finalize_frame_interpolation();
  const uint32_t interpolationSlots =
      gx::has_interpolated_frame() && gx::frame_interpolation_replay_safe() ? gx::interpolated_frame_count() : 0;

  const size_t stagingSlot = frame.stagingBuffer;
  render_worker::enqueue_end_frame(frameId, [frameSlot, stagingSlot, interpolationSlots,
                                             callback = std::move(callback)]() mutable {
    rprof::Scope profile{rprof::RwEnd}; // items can also run inline on the worker, so the scopes sit in the work itself
    auto& packet = g_framePackets[frameSlot];
    g_stagingBuffers[stagingSlot].Unmap();
    g_mappingStates[stagingSlot].store(BufferMapState::Unmapped, std::memory_order_release);
    auto encoder = std::move(packet.encoder);
    const auto stats = packet.stats;
    auto afterSubmitCallbacks = std::move(packet.afterSubmitCallbacks);
    // Slots may be skipped, so the first one actually encoded uploads the staging data.
    bool stagingCopied = false;
    const InterpolationReplay replay{
        .slots = interpolationSlots,
        .encode =
            [&packet, &stagingCopied](wgpu::CommandEncoder& cmd, uint32_t slot) {
              if (!stagingCopied) {
                detail::encode_full_staging_copy(cmd, packet);
                stagingCopied = true;
              }
              gx::g_interpolationEncodeSlot = static_cast<int>(slot);
              for (const auto& op : packet.ops) {
                detail::encode_replay_op(cmd, packet, op);
              }
              gx::g_interpolationEncodeSlot = -1;
            },
    };
    g_resources.stats.drawCallCount = stats.drawCallCount;
    g_resources.stats.mergedDrawCallCount = stats.mergedDrawCallCount;
    g_resources.stats.lastVertSize = stats.lastVertSize;
    g_resources.stats.lastUniformSize = stats.lastUniformSize;
    g_resources.stats.lastIndexSize = stats.lastIndexSize;
    g_resources.stats.lastStorageSize = stats.lastStorageSize;
    g_resources.stats.lastTextureUploadSize = stats.lastTextureUploadSize;

    if (callback) {
      callback(encoder, std::move(afterSubmitCallbacks), replay);
    }
    recycle_command_lists(packet.renderPasses); // their capacity is reused by the next frames' passes
    packet = {};

    g_frameSlots.release(frameSlot);
    notify_gpu_progress();
    expire_cached_bind_groups();
    map_staging_buffer(stagingSlot, true);
    process_events();
    rprof::frame_done();
  });
}

uint32_t current_frame() noexcept { return g_frameIndex; }

void gpu_synchronize() { render_worker::synchronize(); }

void synchronize() { render_worker::synchronize(); }

void wait_draw_sync() {
  render_worker::synchronize();

  while (!color_peek::is_idle()) {
    wait_for_gpu_progress(std::chrono::milliseconds{1});
  }
}

void after_present() noexcept {
  const auto now = PresentClock::now();
  const int64_t nowNs = timestamp_ns(now);
  const int64_t previousPresentNs = g_lastPresentNs.exchange(nowNs, std::memory_order_acq_rel);

  if (previousPresentNs != 0) {
    update_ema(g_presentPeriodNs, nowNs - previousPresentNs);
    const double presentPeriodMs = static_cast<double>(g_presentPeriodNs.load(std::memory_order_acquire)) / 1'000'000.0;
    TracyPlot("aurora: presentPeriodMs", presentPeriodMs);
  }

  std::lock_guard lock{g_presentStatsMutex};
  g_presentTimes.push_back(now);
  prune_present_times(now);
}

float calculate_fps() noexcept {
  const auto now = PresentClock::now();
  std::lock_guard lock{g_presentStatsMutex};
  prune_present_times(now);

  if (g_presentTimes.size() < 2) {
    return 0.f;
  }

  const auto elapsed = std::chrono::duration<float>(g_presentTimes.back() - g_presentTimes.front()).count();

  if (elapsed <= 0.f) {
    return 0.f;
  }

  return static_cast<float>(g_presentTimes.size() - 1) / elapsed;
}
} // namespace aurora::gfx

const AuroraStats* aurora_get_stats() { return &aurora::gfx::detail::resources().stats; }

float aurora_get_fps() { return aurora::gfx::calculate_fps(); }
