#include "presentation.hpp"
#include "frame.hpp"
#include "pipeline_cache.hpp"

#include "render_worker.hpp"
#include "resources.hpp"
#include "../gx/frame_interpolation.hpp"
#include "../internal.hpp"
#include "../window.hpp"
#include "../webgpu/gpu.hpp"

#include <aurora/aurora.h>
#include <dolphin/gx/GXAurora.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dwmapi.h>
#include <dxgi1_4.h>
#endif

namespace aurora::gfx::presentation {
namespace {
constexpr Module Log{"aurora::gfx::presentation"};
using PresentClock = std::chrono::steady_clock;

struct PresentTimingSample {
  PresentClock::time_point presentedAt{};
  std::chrono::nanoseconds interval{};
  std::chrono::nanoseconds wait{};
  int64_t lateNanos = 0;
  int64_t slackNanos = 0;
  int64_t wakeLateNanos = 0;
  bool duplicated = false;
  bool interpolated = false;
  bool viBlack = false;
  bool efbFallback = false;
  float brightness = -1.f;
  uint64_t number = 0;
  std::array<uint8_t, 96> cells{};
  uint64_t acquireNanos = 0;
  uint64_t presentCallNanos = 0;
  uint64_t acquireStartNanos = 0;
  uint64_t contentNanos = 0;
};

std::mutex g_timingMutex;
std::array<PresentTimingSample, 1024> g_timingSamples{};
size_t g_timingWriteIndex = 0;
size_t g_timingSampleCount = 0;
std::optional<PresentClock::time_point> g_lastPresent;
uint64_t g_totalPresentCount = 0;
std::atomic_uint64_t g_skippedSlotCount = 0;
std::atomic_uint64_t g_skippedAdmitCount = 0;
std::atomic_uint64_t g_skippedLateCount = 0;
std::atomic_bool g_vblankPacedPresents = false;
// Render worker only.
uint64_t g_lastShownVblank = 0;
VBlankGrid g_trackedGrid{};
uint32_t g_trackedGridOutliers = 0;
uint32_t g_trackedEpoch = 0;
// Bumped when pacing is switched and when the surface is (re)configured or released.
std::atomic_uint32_t g_vblankPacingEpoch = 0;

std::atomic_uint64_t g_scheduleBaseNanos = 0;
std::atomic_uint64_t g_scheduleIntervalNanos = 0;
std::atomic_uint64_t g_nativeIntervalNanos = 0;
std::atomic_bool g_producerPaced = true;

// Display present budget in refresh periods. The cap and the admit threshold absorb frame jitter.
constexpr double MaxDisplayCredit = 2.0;
constexpr double AdmitDisplayCredit = 0.75;
double g_displayCredit = MaxDisplayCredit;
uint64_t g_displayCreditAt = 0;

// Native present offset (see native_present_deadline). Render worker only.
// Three seconds at 60 Hz: the game does a few ms of extra scene work about once a second, so the
// window always holds a few of those frames.
constexpr size_t ReadyWindow = 180;
constexpr uint64_t ReadyMarginNanos = 500'000;
constexpr uint64_t OffsetDecayNanos = 100'000;
std::array<uint64_t, ReadyWindow> g_readyOffsets{};
size_t g_readyCount = 0;
size_t g_readyIndex = 0;
uint64_t g_nativeOffsetNanos = 0;

std::atomic<AuroraGuestWriteGenerationCallback> g_guestWriteGeneration = nullptr;
std::atomic<AuroraGuestWriteNotifyCallback> g_guestWriteNotify = nullptr;
} // namespace

void record_present(bool duplicated, bool interpolated, uint64_t waitNanos, uint64_t deadlineNanos,
                    uint64_t readyNanos, uint64_t wakeNanos, uint64_t presentCallNanos, bool viBlack,
                    bool efbFallback, uint64_t acquireNanos, uint64_t acquireStartNanos,
                    uint64_t contentNanos) noexcept {
  const auto now = PresentClock::now();
  // Lateness is measured at the Present call: in FIFO modes Present itself blocks for vblank, and
  // counting that would flag nearly every present as late.
  const int64_t lateNanos = deadlineNanos != 0 && presentCallNanos != 0
                                ? static_cast<int64_t>(presentCallNanos) - static_cast<int64_t>(deadlineNanos)
                                : 0;
  const int64_t slackNanos =
      deadlineNanos != 0 && readyNanos != 0 ? static_cast<int64_t>(deadlineNanos) - static_cast<int64_t>(readyNanos) : 0;
  std::lock_guard lock(g_timingMutex);
  std::chrono::nanoseconds interval{};
  if (g_lastPresent) {
    interval = std::chrono::duration_cast<std::chrono::nanoseconds>(now - *g_lastPresent);
  }
  g_lastPresent = now;
  g_timingSamples[g_timingWriteIndex] = {
      .presentedAt = now,
      .interval = interval,
      .wait = std::chrono::nanoseconds{waitNanos},
      .lateNanos = lateNanos,
      .slackNanos = slackNanos,
      .wakeLateNanos = deadlineNanos != 0 && wakeNanos != 0 ? static_cast<int64_t>(wakeNanos) - static_cast<int64_t>(deadlineNanos) : 0,
      .duplicated = duplicated,
      .interpolated = interpolated,
      .viBlack = viBlack,
      .efbFallback = efbFallback,
      .brightness = -1.f,
      .number = g_totalPresentCount,
      .acquireNanos = acquireNanos,
      .presentCallNanos = presentCallNanos,
      .acquireStartNanos = acquireStartNanos,
      .contentNanos = contentNanos,
  };
  g_timingWriteIndex = (g_timingWriteIndex + 1) % g_timingSamples.size();
  g_timingSampleCount = std::min(g_timingSampleCount + 1, g_timingSamples.size());
  ++g_totalPresentCount;
}

uint64_t next_present_number() noexcept {
  std::lock_guard lock(g_timingMutex);
  return g_totalPresentCount;
}

void set_present_brightness(uint64_t presentNumber, float brightness, const uint8_t* cells96) noexcept {
  std::lock_guard lock(g_timingMutex);
  // The newest samples: a read-back arrives a frame or two after its present.
  const size_t size = g_timingSamples.size();
  const size_t look = std::min<size_t>(g_timingSampleCount, 64);
  for (size_t i = 1; i <= look; ++i) {
    auto& sample = g_timingSamples[(g_timingWriteIndex + size - i) % size];
    if (sample.number == presentNumber) {
      sample.brightness = brightness;
      if (cells96 != nullptr) {
        std::memcpy(sample.cells.data(), cells96, sample.cells.size());
      }
      return;
    }
  }
}

void record_skipped_slot(bool admitRefused) noexcept {
  g_skippedSlotCount.fetch_add(1, std::memory_order_relaxed);
  (admitRefused ? g_skippedAdmitCount : g_skippedLateCount).fetch_add(1, std::memory_order_relaxed);
}

uint32_t copy_present_history(AuroraPresentSample* samples, uint32_t capacity) noexcept {
  if (samples == nullptr || capacity == 0) {
    return 0;
  }
  std::lock_guard lock(g_timingMutex);
  const size_t count = std::min<size_t>(capacity, g_timingSampleCount);
  // Oldest first: the newest sample sits just before the write index.
  const size_t size = g_timingSamples.size();
  const size_t first = (g_timingWriteIndex + size - count) % size;
  for (size_t i = 0; i < count; ++i) {
    const auto& sample = g_timingSamples[(first + i) % size];
    samples[i] = {
        .presentedAtNanos = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(sample.presentedAt.time_since_epoch()).count()),
        .intervalMs = std::chrono::duration<float, std::milli>(sample.interval).count(),
        .waitMs = std::chrono::duration<float, std::milli>(sample.wait).count(),
        .lateMs = static_cast<float>(sample.lateNanos) / 1e6f,
        .slackMs = static_cast<float>(sample.slackNanos) / 1e6f,
        .wakeLateMs = static_cast<float>(sample.wakeLateNanos) / 1e6f,
        .interpolated = static_cast<uint8_t>(sample.interpolated ? 1 : 0),
        .duplicated = static_cast<uint8_t>(sample.duplicated ? 1 : 0),
        .viBlack = static_cast<uint8_t>(sample.viBlack ? 1 : 0),
        .efbFallback = static_cast<uint8_t>(sample.efbFallback ? 1 : 0),
        .brightness = sample.brightness,
        .acquireMs = static_cast<float>(sample.acquireNanos) / 1e6f,
        .presentCallNanos = sample.presentCallNanos,
        .acquireStartNanos = sample.acquireStartNanos,
        .contentNanos = sample.contentNanos,
    };
    std::memcpy(samples[i].cells, sample.cells.data(), sizeof(samples[i].cells));
  }
  return static_cast<uint32_t>(count);
}

AuroraPresentTiming snapshot_timing() noexcept {
  constexpr auto Window = std::chrono::seconds(1);
  const auto cutoff = PresentClock::now() - Window;
  std::vector<double> milliseconds;
  uint64_t totalPresentCount = 0;
  size_t newMotionSamples = 0;
  {
    std::lock_guard lock(g_timingMutex);
    totalPresentCount = g_totalPresentCount;
    milliseconds.reserve(g_timingSampleCount);
    for (size_t i = 0; i < g_timingSampleCount; ++i) {
      const auto& sample = g_timingSamples[i];
      if (sample.presentedAt >= cutoff && sample.interval.count() > 0) {
        milliseconds.push_back(std::chrono::duration<double, std::milli>(sample.interval).count());
        if (!sample.duplicated) {
          ++newMotionSamples;
        }
      }
    }
  }

  AuroraPresentTiming result{
      .totalPresentCount = totalPresentCount,
      .sampleCount = static_cast<uint32_t>(milliseconds.size()),
  };
  if (milliseconds.empty()) {
    return result;
  }

  double totalMilliseconds = 0.0;
  for (const double value : milliseconds) {
    totalMilliseconds += value;
  }
  const auto count = static_cast<double>(milliseconds.size());
  result.averageFrameTimeMs = totalMilliseconds / count;
  result.framesPerSecond = result.averageFrameTimeMs > 0.0 ? 1000.0 / result.averageFrameTimeMs : 0.0;
  result.effectiveFramesPerSecond = result.framesPerSecond * (static_cast<double>(newMotionSamples) / count);
  for (const double value : milliseconds) {
    const double difference = value - result.averageFrameTimeMs;
    result.jitterMs += difference * difference;
  }
  result.jitterMs = std::sqrt(result.jitterMs / count);
  std::sort(milliseconds.begin(), milliseconds.end());
  result.p95FrameTimeMs = milliseconds[static_cast<size_t>(std::floor((count - 1.0) * 0.95))];
  return result;
}

Schedule present_schedule() noexcept {
  return {
      .baseNanos = g_scheduleBaseNanos.load(std::memory_order_acquire),
      .intervalNanos = g_scheduleIntervalNanos.load(std::memory_order_acquire),
  };
}

static uint64_t native_offset_ceiling(uint64_t intervalNanos) noexcept {
  return intervalNanos - std::min(intervalNanos, ReadyMarginNanos);
}

uint64_t native_present_deadline(const Schedule& schedule) noexcept {
  // The producer anchors the schedule one retrace past the one that started the frame.
  if (schedule.baseNanos <= schedule.intervalNanos || schedule.intervalNanos == 0 || g_nativeOffsetNanos == 0) {
    return 0;
  }
  const uint64_t frameStart = schedule.baseNanos - schedule.intervalNanos;
  // A frame ready before its own frame start means the producer stepped the anchor past a collision
  // (two frames sealed inside one retrace); holding it to the stepped grid would add a whole interval.
  if (now_nanos() < frameStart) {
    return 0;
  }
  // The offset may have been learned at a longer interval (a 50 Hz to 60 Hz switch).
  return frameStart + std::min(g_nativeOffsetNanos, native_offset_ceiling(schedule.intervalNanos));
}

void report_native_ready(const Schedule& schedule, uint64_t readyNanos) noexcept {
  if (schedule.baseNanos <= schedule.intervalNanos || schedule.intervalNanos == 0) {
    return;
  }
  const uint64_t frameStart = schedule.baseNanos - schedule.intervalNanos;
  // A frame later than a whole period is a hitch (loading, shader stall), not production variance;
  // letting it raise the offset would only add latency to the frames after it.
  if (readyNanos <= frameStart || readyNanos - frameStart >= schedule.intervalNanos) {
    return;
  }
  g_readyOffsets[g_readyIndex] = readyNanos - frameStart;
  g_readyIndex = (g_readyIndex + 1) % g_readyOffsets.size();
  g_readyCount = std::min(g_readyCount + 1, g_readyOffsets.size());
  // The slowest recent frame, not a percentile: the periodic heavy frames are exactly the ones a
  // percentile leaves out, and each of them would present late. Even this offset stays below the
  // full retrace of latency real hardware adds by scanning the frame out at the next retrace.
  const uint64_t slowest =
      *std::max_element(g_readyOffsets.begin(), g_readyOffsets.begin() + static_cast<ptrdiff_t>(g_readyCount));
  const uint64_t ceiling = native_offset_ceiling(schedule.intervalNanos);
  const uint64_t target = std::min(slowest + ReadyMarginNanos, ceiling);
  // Rise at once so the next heavy frame is covered; fall slowly so a lighter stretch does not turn
  // the offset change itself into a visible step. Never above the current ceiling.
  g_nativeOffsetNanos = std::min(
      ceiling, target >= g_nativeOffsetNanos
                   ? target
                   : std::max(target, g_nativeOffsetNanos - std::min(g_nativeOffsetNanos, OffsetDecayNanos)));
}

bool admit_display_present(uint64_t atNanos) noexcept {
  const uint64_t period = window::refresh_period_nanos();
  if (period == 0) {
    return true;
  }
  if (g_displayCreditAt != 0 && atNanos > g_displayCreditAt) {
    g_displayCredit += static_cast<double>(atNanos - g_displayCreditAt) / static_cast<double>(period);
  }
  g_displayCreditAt = std::max(g_displayCreditAt, atNanos);
  g_displayCredit = std::min(g_displayCredit, MaxDisplayCredit);
  if (g_displayCredit < AdmitDisplayCredit) {
    return false;
  }
  g_displayCredit -= 1.0;
  return true;
}

void report_display_present_wait(uint64_t waitNanos) noexcept {
  // A present that waited for a vblank means the display queue is full.
  const uint64_t period = window::refresh_period_nanos();
  if (period != 0 && waitNanos > period / 2) {
    // Hold off for a full period before the next admit.
    g_displayCredit = std::min(g_displayCredit, AdmitDisplayCredit - 1.0);
  }
}

bool display_shows_interpolation(uint64_t intervalNanos) noexcept {
  // Test switch: headless checks that run while the monitor sleeps see a 60 Hz display, and
  // interpolation would stop recording. AURORA_ASSUME_FAST_DISPLAY=1 keeps it recording.
  static const bool assumeFast = [] {
    const char* v = std::getenv("AURORA_ASSUME_FAST_DISPLAY");
    return v != nullptr && v[0] == '1';
  }();
  if (assumeFast) {
    return true;
  }
  const uint64_t period = window::refresh_period_nanos();
  return period == 0 || intervalNanos == 0 || period * 20 < intervalNanos * 19;
}

uint64_t VBlankGrid::first_after(uint64_t atNanos) const noexcept {
  if (periodNanos == 0) {
    return atNanos;
  }
  if (atNanos >= vblankNanos) {
    return vblankNanos + ((atNanos - vblankNanos) / periodNanos + 1) * periodNanos;
  }
  return vblankNanos - (vblankNanos - atNanos - 1) / periodNanos * periodNanos;
}

std::optional<VBlankGrid> display_vblank_grid() noexcept {
#if defined(_WIN32)
  // DWM reports the primary display's timing; elsewhere the phase is unknown even at the same rate.
  const uint64_t windowPeriod = window::refresh_period_nanos();
  if (windowPeriod == 0 || !window::on_primary_display()) {
    return std::nullopt;
  }
  using QueryFn = HRESULT(WINAPI*)(HWND, DWM_TIMING_INFO*);
  static const QueryFn query = [] {
    const HMODULE dwm = ::LoadLibraryW(L"dwmapi.dll");
    return dwm != nullptr ? reinterpret_cast<QueryFn>(::GetProcAddress(dwm, "DwmGetCompositionTimingInfo")) : nullptr;
  }();
  static const int64_t frequency = [] {
    LARGE_INTEGER value{};
    ::QueryPerformanceFrequency(&value);
    return static_cast<int64_t>(value.QuadPart);
  }();
  DWM_TIMING_INFO info{};
  info.cbSize = sizeof(info);
  if (query == nullptr || frequency <= 0 || FAILED(query(nullptr, &info)) || info.qpcVBlank == 0) {
    return std::nullopt;
  }
  // The same conversion as steady_clock on Windows (QueryPerformanceCounter based).
  const auto toNanos = [](uint64_t qpc) {
    const auto f = static_cast<uint64_t>(frequency);
    return qpc / f * 1'000'000'000ull + qpc % f * 1'000'000'000ull / f;
  };
  const uint64_t period = toNanos(info.qpcRefreshPeriod);
  const uint64_t difference = period > windowPeriod ? period - windowPeriod : windowPeriod - period;
  if (period == 0 || difference * 100 > windowPeriod) {
    return std::nullopt;
  }
  return VBlankGrid{.vblankNanos = toNanos(info.qpcVBlank), .periodNanos = period};
#else
  return std::nullopt;
#endif
}

void reset_vblank_tracking() noexcept {
  g_trackedGrid = {};
  g_trackedGridOutliers = 0;
  g_lastShownVblank = 0;
}

std::optional<VBlankGrid> tracked_vblank_grid() noexcept {
  // Start over after a mode switch, a swapchain change or a missing report.
  if (const uint32_t epoch = g_vblankPacingEpoch.load(std::memory_order_acquire); epoch != g_trackedEpoch) {
    g_trackedEpoch = epoch;
    reset_vblank_tracking();
  }
  const auto report = display_vblank_grid();
  if (!report) {
    reset_vblank_tracking();
    return std::nullopt;
  }
  const auto period = static_cast<int64_t>(report->periodNanos);
  const auto tracked = static_cast<int64_t>(g_trackedGrid.periodNanos);
  if (tracked == 0 || std::abs(period - tracked) * 100 > tracked) {
    g_trackedGrid = *report;
    g_trackedGridOutliers = 0;
    return g_trackedGrid;
  }
  // Phase error of the report against the tracked grid, in (-period/2, period/2].
  int64_t error = (static_cast<int64_t>(report->vblankNanos) - static_cast<int64_t>(g_trackedGrid.vblankNanos)) % period;
  if (error > period / 2) {
    error -= period;
  } else if (error <= -period / 2) {
    error += period;
  }
  if (std::abs(error) <= period / 16) {
    // Agrees: re-anchor on the report's vblank, keeping 7/8 of the tracked phase.
    g_trackedGrid = {.vblankNanos = static_cast<uint64_t>(static_cast<int64_t>(report->vblankNanos) - error + error / 8),
                     .periodNanos = report->periodNanos};
    g_trackedGridOutliers = 0;
  } else if (++g_trackedGridOutliers >= 60) {
    // A second of disagreement: the phase really moved (or the first report was the odd one).
    g_trackedGrid = *report;
    g_trackedGridOutliers = 0;
  }
  return g_trackedGrid;
}

void reset_vblank_pacing() noexcept { g_vblankPacingEpoch.fetch_add(1, std::memory_order_acq_rel); }

bool vblank_paced_presents() noexcept { return g_vblankPacedPresents.load(std::memory_order_relaxed); }

uint64_t vblank_latch_lead(uint64_t periodNanos) noexcept {
  // DWM takes the next image about 0.15 of a period before the vblank it reports (Windows 11, 180 Hz).
  return periodNanos * 3 / 20;
}

uint64_t last_shown_vblank() noexcept { return g_lastShownVblank; }

void note_vblank_present(const VBlankGrid& grid, uint64_t presentCallNanos) noexcept {
  const uint64_t period = grid.periodNanos;
  if (period == 0 || presentCallNanos == 0) {
    return;
  }
  // Shown at the first vblank whose latch follows the call, never with the previous image.
  // Limitation: the call is a CPU time, so a GPU blit that finishes after the latch is not seen here.
  uint64_t shown = grid.first_after(presentCallNanos + vblank_latch_lead(period));
  if (g_lastShownVblank != 0 && shown < g_lastShownVblank + period / 2) {
    shown = g_lastShownVblank + period;
  }
  g_lastShownVblank = shown;
}

bool producer_paced() noexcept { return g_producerPaced.load(std::memory_order_acquire); }

double display_refresh_hz() noexcept {
#if defined(_WIN32)
  using GetTimingInfo = HRESULT(WINAPI*)(HWND, DWM_TIMING_INFO*);
  static const GetTimingInfo s_get = [] {
    HMODULE dwm = ::LoadLibraryW(L"dwmapi.dll");
    return dwm != nullptr ? reinterpret_cast<GetTimingInfo>(::GetProcAddress(dwm, "DwmGetCompositionTimingInfo"))
                          : nullptr;
  }();
  if (s_get != nullptr) {
    DWM_TIMING_INFO info{};
    info.cbSize = sizeof(info);
    if (SUCCEEDED(s_get(nullptr, &info)) && info.rateRefresh.uiDenominator != 0 && info.rateRefresh.uiNumerator != 0) {
      return static_cast<double>(info.rateRefresh.uiNumerator) / static_cast<double>(info.rateRefresh.uiDenominator);
    }
  }
#endif
  return 0.0;
}

uint64_t now_nanos() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(PresentClock::now().time_since_epoch()).count());
}

namespace {
constexpr size_t GfxEventCount = 64;
std::mutex g_gfxEventMutex;
std::array<AuroraGfxEvent, GfxEventCount> g_gfxEvents{};
uint64_t g_gfxEventTotal = 0;
} // namespace

void note_gfx_event(const std::string& text) noexcept {
  std::lock_guard lock{g_gfxEventMutex};
  AuroraGfxEvent& e = g_gfxEvents[g_gfxEventTotal++ % GfxEventCount];
  e.atNanos = now_nanos();
  const size_t n = std::min(text.size(), sizeof(e.text) - 1);
  std::memcpy(e.text, text.data(), n);
  e.text[n] = '\0';
}

void note_present_for_stats(bool interpolated) noexcept {
  // Render worker only: counts in one-second windows, published at the end of each.
  static uint64_t s_windowStart = 0;
  static uint32_t s_presented = 0;
  static uint32_t s_interpolated = 0;
  const uint64_t now = now_nanos();
  if (s_windowStart == 0) {
    s_windowStart = now;
  }
  ++s_presented;
  s_interpolated += interpolated ? 1 : 0;
  if (now - s_windowStart >= 1'000'000'000ull) {
    auto& stats = detail::resources().stats;
    stats.presentedFrameCount = s_presented;
    stats.interpolatedFrameCount = s_interpolated;
    s_presented = 0;
    s_interpolated = 0;
    s_windowStart = now;
    poll_video_memory();
  }
}

#if defined(_WIN32)
namespace {
// The DXGI adapter aurora's WebGPU adapter runs on (matched by vendor and device id), for its memory budget.
// dxgi.dll is loaded at run time, so nothing new is linked; on any failure the readings stay 0.
IDXGIAdapter3* video_memory_adapter() {
  static IDXGIAdapter3* s_adapter = [] () -> IDXGIAdapter3* {
    HMODULE dxgi = ::LoadLibraryW(L"dxgi.dll");
    if (dxgi == nullptr) {
      return nullptr;
    }
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = reinterpret_cast<CreateFactory>(::GetProcAddress(dxgi, "CreateDXGIFactory1"));
    IDXGIFactory1* factory = nullptr;
    if (create == nullptr || FAILED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) {
      return nullptr;
    }
    IDXGIAdapter3* found = nullptr;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; found == nullptr && factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
      DXGI_ADAPTER_DESC1 desc{};
      if (SUCCEEDED(adapter->GetDesc1(&desc)) && desc.VendorId == webgpu::g_adapterInfo.vendorID &&
          desc.DeviceId == webgpu::g_adapterInfo.deviceID) {
        adapter->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&found));
      }
      adapter->Release();
    }
    factory->Release();
    return found;
  }();
  return s_adapter;
}
} // namespace
#endif

void poll_video_memory() noexcept {
#if defined(_WIN32)
  IDXGIAdapter3* adapter = video_memory_adapter();
  if (adapter == nullptr) {
    return;
  }
  DXGI_QUERY_VIDEO_MEMORY_INFO local{};
  DXGI_QUERY_VIDEO_MEMORY_INFO system{};
  if (FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) ||
      FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &system))) {
    return;
  }
  auto& stats = detail::resources().stats;
  stats.videoMemoryBudgetMiB = static_cast<uint32_t>(local.Budget >> 20);
  stats.videoMemoryUsageMiB = static_cast<uint32_t>(local.CurrentUsage >> 20);
  stats.systemMemoryBudgetMiB = static_cast<uint32_t>(system.Budget >> 20);
  stats.systemMemoryUsageMiB = static_cast<uint32_t>(system.CurrentUsage >> 20);
  // Over ~90% of a budget the OS starts moving allocations out (video) or refusing them: a hitch or worse.
  static bool s_overLocal = false;
  static bool s_overSystem = false;
  const auto check = [](const char* what, const DXGI_QUERY_VIDEO_MEMORY_INFO& info, bool& over) {
    const bool now = info.Budget != 0 && info.CurrentUsage * 10 >= info.Budget * 9;
    if (now != over) {
      over = now;
      const auto text = fmt::format("{} memory {} 90% of budget: {} of {} MiB", what, now ? "over" : "back under",
                                    info.CurrentUsage >> 20, info.Budget >> 20);
      Log.warn("{}", text);
      note_gfx_event(text);
    }
  };
  check("video", local, s_overLocal);
  check("system (GPU-visible)", system, s_overSystem);
#endif
}

uint32_t copy_gfx_events(AuroraGfxEvent* events, uint32_t capacity) noexcept {
  if (events == nullptr || capacity == 0) {
    return 0;
  }
  std::lock_guard lock{g_gfxEventMutex};
  const uint64_t kept = std::min<uint64_t>(g_gfxEventTotal, GfxEventCount);
  const uint64_t n = std::min<uint64_t>(kept, capacity);
  for (uint64_t i = 0; i < n; ++i) {
    events[i] = g_gfxEvents[(g_gfxEventTotal - n + i) % GfxEventCount];
  }
  return static_cast<uint32_t>(n);
}

void wait_until(uint64_t deadlineNanos) noexcept {
  if (deadlineNanos == 0) {
    return;
  }
  const PresentClock::time_point deadline{std::chrono::nanoseconds{deadlineNanos}};
  // Spin tail covering the waitable timer's wakeup jitter.
  constexpr auto SpinWindow = std::chrono::microseconds(400);
  auto now = PresentClock::now();
  if (now >= deadline) {
    return;
  }
  const auto timerDeadline = deadline - now > SpinWindow ? deadline - SpinWindow : deadline;
#if defined(_WIN32)
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
  struct HighResolutionTimer {
    HANDLE handle = ::CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                             TIMER_MODIFY_STATE | SYNCHRONIZE);
    ~HighResolutionTimer() {
      if (handle != nullptr) {
        ::CloseHandle(handle);
      }
    }
  };
  static thread_local HighResolutionTimer timer;
  if (timer.handle != nullptr && timerDeadline > now) {
    const auto remaining = std::chrono::duration_cast<std::chrono::duration<int64_t, std::ratio<1, 10000000>>>(
        timerDeadline - now);
    LARGE_INTEGER due{};
    due.QuadPart = -std::max<int64_t>(remaining.count(), 1);
    if (::SetWaitableTimerEx(timer.handle, &due, 0, nullptr, nullptr, nullptr, 0) != FALSE) {
      ::WaitForSingleObject(timer.handle, INFINITE);
    }
  } else
#endif
  {
    std::this_thread::sleep_until(timerDeadline);
  }
  while (PresentClock::now() < deadline) {
#if defined(_WIN32)
    YieldProcessor();
#else
    std::this_thread::yield();
#endif
  }
}

uint64_t guest_write_generation(const void* hostPtr, size_t size) noexcept {
  const auto callback = g_guestWriteGeneration.load(std::memory_order_acquire);
  return callback != nullptr ? callback(hostPtr, size) : AURORA_GUEST_WRITE_UNTRACKED;
}

void notify_guest_write(const void* hostPtr, size_t size) noexcept {
  if (const auto callback = g_guestWriteNotify.load(std::memory_order_acquire)) {
    callback(hostPtr, size);
  }
}
} // namespace aurora::gfx::presentation

namespace {
std::atomic_bool g_skipUnreadyPipelines = true;
} // namespace

void aurora_set_frame_worker_wait_callback(AuroraFrameWorkerWaitCallback callback) {
  aurora::gfx::render_worker::set_producer_wait_callback(callback);
}

void aurora_wait_for_frame_worker() { aurora::gfx::render_worker::synchronize(); }

bool aurora_wait_for_frame_worker_for(uint32_t timeoutMicros) {
  return aurora::gfx::render_worker::synchronize_for(std::chrono::microseconds{timeoutMicros});
}

void aurora_set_present_schedule(uint64_t baseNanos, uint64_t intervalNanos) {
  using namespace aurora::gfx::presentation;
  g_scheduleBaseNanos.store(baseNanos, std::memory_order_release);
  g_scheduleIntervalNanos.store(intervalNanos, std::memory_order_release);
  if (intervalNanos != 0) {
    g_nativeIntervalNanos.store(intervalNanos, std::memory_order_relaxed);
  }
}

bool aurora_display_shows_interpolation() {
  using namespace aurora::gfx::presentation;
  return display_shows_interpolation(g_nativeIntervalNanos.load(std::memory_order_relaxed));
}

void aurora_report_producer_paced(bool paced) {
  aurora::gfx::presentation::g_producerPaced.store(paced, std::memory_order_release);
  aurora::gx::report_producer_paced(paced);
}

void aurora_get_present_timing(AuroraPresentTiming* timing) {
  if (timing != nullptr) {
    *timing = aurora::gfx::presentation::snapshot_timing();
  }
}

uint32_t aurora_get_present_history(AuroraPresentSample* samples, uint32_t capacity) {
  return aurora::gfx::presentation::copy_present_history(samples, capacity);
}

uint64_t aurora_get_skipped_interpolation_slots() {
  return aurora::gfx::presentation::g_skippedSlotCount.load(std::memory_order_relaxed);
}

uint64_t aurora_get_admit_refused_interpolation_slots() {
  return aurora::gfx::presentation::g_skippedAdmitCount.load(std::memory_order_relaxed);
}

uint64_t aurora_get_late_interpolation_slots() {
  return aurora::gfx::presentation::g_skippedLateCount.load(std::memory_order_relaxed);
}

void aurora_set_vblank_paced_presents(bool enabled) {
  aurora::gfx::presentation::g_vblankPacedPresents.store(enabled, std::memory_order_relaxed);
  aurora::gfx::presentation::reset_vblank_pacing();
}

bool aurora_get_display_vblank(uint64_t* vblankNanos, uint64_t* periodNanos) {
  const auto grid = aurora::gfx::presentation::display_vblank_grid();
  if (!grid || vblankNanos == nullptr || periodNanos == nullptr) {
    return false;
  }
  *vblankNanos = grid->vblankNanos;
  *periodNanos = grid->periodNanos;
  return true;
}

void aurora_set_skip_unready_pipelines(bool enabled) {
  g_skipUnreadyPipelines.store(enabled, std::memory_order_release);
  AuroraSetDrawsBlocking(!enabled);
}

bool aurora_get_skip_unready_pipelines() { return g_skipUnreadyPipelines.load(std::memory_order_acquire); }

uint32_t aurora_get_queued_pipeline_count() { return aurora_get_stats()->queuedPipelines; }

void aurora_set_msaa(uint32_t samples) { aurora::webgpu::request_msaa_samples(samples); }

uint32_t aurora_get_gfx_events(AuroraGfxEvent* events, uint32_t capacity) {
  return aurora::gfx::presentation::copy_gfx_events(events, capacity);
}

uint32_t aurora_get_msaa() { return aurora::webgpu::current_msaa_samples(); }

uint32_t aurora_get_skipped_draw_count() { return aurora::gfx::skipped_draw_count(); }

void aurora_set_disable_copy_filter(bool disabled) { aurora::g_config.disableCopyFilter = disabled; }

bool aurora_get_disable_copy_filter() { return aurora::g_config.disableCopyFilter; }

void aurora_set_guest_write_hooks(AuroraGuestWriteGenerationCallback generation,
                                  AuroraGuestWriteNotifyCallback notify) {
  aurora::gfx::presentation::g_guestWriteGeneration.store(generation, std::memory_order_release);
  aurora::gfx::presentation::g_guestWriteNotify.store(notify, std::memory_order_release);
}

void aurora_set_frame_interpolation_fps(uint32_t targetFps) {
  aurora::gx::set_frame_interpolation_fps(targetFps);
  aurora::gfx::detail::presize_uniform_range();
}

void aurora_set_view_count(uint32_t views) { aurora::gfx::detail::set_expected_views(views); }

void aurora_set_interpolation_size_hint(uint32_t fps) { aurora::gfx::detail::set_interpolation_size_hint(fps); }

uint32_t aurora_get_frame_interpolation_fps() { return aurora::gx::configured_frame_interpolation_fps(); }

void aurora_set_frame_interpolation_source_fps(uint32_t sourceFps) {
  aurora::gx::set_frame_interpolation_source_fps(sourceFps);
}

void aurora_get_frame_interpolation_diagnostics(AuroraFrameInterpolationDiagnostics* diagnostics) {
  if (diagnostics != nullptr) {
    aurora::gx::get_frame_interpolation_diagnostics(*diagnostics);
  }
}
