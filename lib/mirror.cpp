#include "mirror.hpp"

#include "internal.hpp"
#include "gfx/window_probe.hpp"
#include "window.hpp"

#include <aurora/webgpu.hpp>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_timer.h>
#include <SDL3/SDL_video.h>
#include <magic_enum.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string>

namespace aurora::mirror {
namespace {
constexpr Module Log{"aurora::mirror"};

using webgpu::g_device;
using webgpu::g_queue;

// --- Main thread ---
SDL_Window* sWindow = nullptr;
bool sStartHidden = false;
bool sTried = false; // initialize ran (a failed or closed mirror is not opened again)

// --- Any thread -> main thread ---
std::atomic<bool> sRuntimeDual{false}; // the runtime asked for two displays (request_dual_display)

// --- Main thread -> render worker ---
std::atomic<bool> sEnabled{false};        // the worker may use the surface
std::atomic<bool> sCloseRequested{false}; // the window's close button: release the surface for good
std::atomic<bool> sMinimized{false};
std::atomic<uint64_t> sPixelSize{0}; // width << 32 | height, from the window's pixel size events

// --- Render worker -> main thread ---
std::atomic<bool> sReleased{false}; // the surface is gone: the window can be destroyed

// --- Render worker (and the main thread before the worker runs, or after it is synchronized) ---
wgpu::Surface sSurface;
wgpu::SurfaceConfiguration sConfig;
webgpu::CopyPipelines sPipelines;
bool sNeedsConfigure = false;
bool sNeedsRecreate = false;
uint32_t sRecreateWait = 0;
webgpu::TextureWithSampler sCaptureTarget;

// Mirror-only timing, logged every kStatsEvery presents and at the end. Kept apart from the primary's
// presentation statistics on purpose (doc 86: mirror presents must not count as primary presents).
struct Stats {
  uint64_t presented = 0;
  uint64_t skippedMinimized = 0;
  uint64_t skippedSurface = 0;
  uint64_t acquireSum = 0, acquireMax = 0;
  uint64_t encodeSum = 0, encodeMax = 0;
  uint64_t presentSum = 0, presentMax = 0;
  uint64_t totalSum = 0, totalMax = 0;
  uint64_t over1ms = 0, over4ms = 0;
};
Stats sStats;
Stats sWindowStats;
constexpr uint64_t kStatsEvery = 600;

uint64_t pack_size(int w, int h) noexcept {
  return (static_cast<uint64_t>(std::max(w, 0)) << 32) | static_cast<uint32_t>(std::max(h, 0));
}

double ms(uint64_t ns) noexcept { return static_cast<double>(ns) / 1e6; }

void add(Stats& s, uint64_t acquire, uint64_t encode, uint64_t present) noexcept {
  const uint64_t total = acquire + encode + present;
  ++s.presented;
  s.acquireSum += acquire;
  s.acquireMax = std::max(s.acquireMax, acquire);
  s.encodeSum += encode;
  s.encodeMax = std::max(s.encodeMax, encode);
  s.presentSum += present;
  s.presentMax = std::max(s.presentMax, present);
  s.totalSum += total;
  s.totalMax = std::max(s.totalMax, total);
  s.over1ms += total > 1000000 ? 1 : 0;
  s.over4ms += total > 4000000 ? 1 : 0;
}

void log_stats(const char* what, const Stats& s) noexcept {
  if (s.presented == 0) {
    Log.info("Mirror {}: nothing presented (skipped: {} minimized, {} surface)", what, s.skippedMinimized,
             s.skippedSurface);
    return;
  }
  const double n = static_cast<double>(s.presented);
  Log.info("Mirror {}: {} presented, skipped {} minimized / {} surface; worker ms per present: total avg {:.3f} max "
           "{:.3f} (>1 ms {}, >4 ms {}), acquire avg {:.3f} max {:.3f}, encode+submit avg {:.3f} max {:.3f}, "
           "present avg {:.3f} max {:.3f}",
           what, s.presented, s.skippedMinimized, s.skippedSurface, ms(s.totalSum) / n, ms(s.totalMax), s.over1ms,
           s.over4ms, ms(s.acquireSum) / n, ms(s.acquireMax), ms(s.encodeSum) / n, ms(s.encodeMax),
           ms(s.presentSum) / n, ms(s.presentMax));
}

// MKW_MIRROR_WINDOW: unset/0 off; 1 (Mailbox, else Immediate), or a present mode by name: mailbox, immediate,
// fifo. The switch is listed in the runtime's env_switches.cpp; aurora reads it itself, as the mirror is
// a display mechanism (doc 86).
const char* switch_value() noexcept {
  const char* v = std::getenv("MKW_MIRROR_WINDOW");
  if (v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0) {
    return v;
  }
  // Dual display (doc 91) needs the second window: the default mode unless MKW_MIRROR_WINDOW names one.
  return dual_display_requested() ? "1" : nullptr;
}

// The two halves' textures (render worker).
std::array<webgpu::TextureWithSampler, 2> sHalves;

bool supports(const wgpu::SurfaceCapabilities& caps, wgpu::PresentMode mode) noexcept {
  for (size_t i = 0; i < caps.presentModeCount; ++i) {
    if (caps.presentModes[i] == mode) {
      return true;
    }
  }
  return false;
}

// The present mode the switch asks for, or Undefined (with the reason logged) when the surface lacks it.
// A blocking FIFO mirror is used only when asked for by name: it could hold the render worker for a whole
// refresh of the mirror's display (doc 86, "no silently blocking fallback").
wgpu::PresentMode choose_present_mode(const wgpu::SurfaceCapabilities& caps, const char* value) noexcept {
  const auto want = [&](wgpu::PresentMode mode) {
    if (supports(caps, mode)) {
      return mode;
    }
    Log.warn("Mirror: present mode {} not supported by the mirror surface; mirror off", magic_enum::enum_name(mode));
    return wgpu::PresentMode::Undefined;
  };
  if (std::strcmp(value, "mailbox") == 0) {
    return want(wgpu::PresentMode::Mailbox);
  }
  if (std::strcmp(value, "immediate") == 0) {
    return want(wgpu::PresentMode::Immediate);
  }
  if (std::strcmp(value, "fifo") == 0) {
    return want(wgpu::PresentMode::Fifo);
  }
#if defined(__APPLE__)
  // Dawn keeps the display's sync on for every mode but Immediate on Metal (see webgpu::select_present_mode), so
  // Mailbox could hold the render worker there.
  if (supports(caps, wgpu::PresentMode::Immediate)) {
    return wgpu::PresentMode::Immediate;
  }
#endif
  if (supports(caps, wgpu::PresentMode::Mailbox)) {
    return wgpu::PresentMode::Mailbox;
  }
  if (supports(caps, wgpu::PresentMode::Immediate)) {
    return wgpu::PresentMode::Immediate;
  }
  Log.warn("Mirror: the mirror surface has neither Mailbox nor Immediate; mirror off (MKW_MIRROR_WINDOW=fifo "
           "forces FIFO)");
  return wgpu::PresentMode::Undefined;
}

wgpu::TextureFormat choose_format(const wgpu::SurfaceCapabilities& caps) noexcept {
  const auto primary = webgpu::g_graphicsConfig.surfaceConfiguration.format;
  for (size_t i = 0; i < caps.formatCount; ++i) {
    if (caps.formats[i] == primary) {
      return primary;
    }
  }
  for (size_t i = 0; i < caps.formatCount; ++i) {
    if (caps.formats[i] == wgpu::TextureFormat::BGRA8Unorm || caps.formats[i] == wgpu::TextureFormat::RGBA8Unorm) {
      return caps.formats[i];
    }
  }
  return wgpu::TextureFormat::Undefined;
}

bool configure(uint32_t width, uint32_t height) noexcept {
  if (!sSurface || width == 0 || height == 0) {
    return false;
  }
  sConfig.width = width;
  sConfig.height = height;
  sSurface.Configure(&sConfig);
  sNeedsConfigure = false;
  return true;
}

// Same as the primary's surface retirement: a released swapchain is freed once later work completes and the
// device ticks. Waits (once, at close) so the native window outlives its swapchain.
void release_surface() noexcept {
  if (!sSurface) {
    return;
  }
  sSurface.Unconfigure();
  sSurface = {};
  sCaptureTarget = {};
  if (!webgpu::g_instance || !g_device || !g_queue) {
    return;
  }
  const auto commands = g_device.CreateCommandEncoder().Finish();
  g_queue.Submit(1, &commands);
  const auto future =
      g_queue.OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly, [](wgpu::QueueWorkDoneStatus, wgpu::StringView) {});
  if (const auto status = webgpu::g_instance.WaitAny(future, 1000000000); status != wgpu::WaitStatus::Success) {
    Log.warn("Mirror: timed out waiting for the queue on surface release: {}", magic_enum::enum_name(status));
  }
  g_device.Tick();
}

bool create_surface() noexcept {
  sSurface = webgpu::create_window_surface(webgpu::g_instance, sWindow, "Mirror surface");
  if (!sSurface) {
    Log.warn("Mirror: failed to create the surface");
    return false;
  }
  return true;
}

void disable(const char* why) noexcept {
  Log.warn("Mirror: {}; mirror off", why);
  release_surface();
  sEnabled.store(false, std::memory_order_release);
  sReleased.store(true, std::memory_order_release);
}

const webgpu::TextureWithSampler& capture_target(uint32_t width, uint32_t height) noexcept {
  if (!sCaptureTarget.texture || sCaptureTarget.size.width != width || sCaptureTarget.size.height != height ||
      sCaptureTarget.format != sConfig.format) {
    const wgpu::TextureDescriptor descriptor{
        .label = "Mirror capture",
        .usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc,
        .size = {width, height, 1},
        .format = sConfig.format,
    };
    sCaptureTarget = {
        .texture = g_device.CreateTexture(&descriptor),
        .size = descriptor.size,
        .format = descriptor.format,
    };
    sCaptureTarget.view = sCaptureTarget.texture.CreateView();
  }
  return sCaptureTarget;
}

void encode_pass(const wgpu::CommandEncoder& encoder, const wgpu::TextureView& target, uint32_t width,
                 uint32_t height, const Frame& frame, const wgpu::BindGroup& bindGroup) noexcept {
  const std::array attachments{
      wgpu::RenderPassColorAttachment{
          .view = target,
          .loadOp = wgpu::LoadOp::Clear,
          .storeOp = wgpu::StoreOp::Store,
      },
  };
  const wgpu::RenderPassDescriptor descriptor{
      .label = "Mirror copy pass",
      .colorAttachmentCount = attachments.size(),
      .colorAttachments = attachments.data(),
  };
  const auto pass = encoder.BeginRenderPass(&descriptor);
  if (!frame.black) {
    // Same choices as the primary blit: the dimmed copy below full brightness, nothing while black.
    if (frame.brightness < 1.0f) {
      pass.SetPipeline(sPipelines.dimmed);
      const wgpu::Color blend{frame.brightness, frame.brightness, frame.brightness, 1.0};
      pass.SetBlendConstant(&blend);
    } else {
      pass.SetPipeline(sPipelines.opaque);
    }
    pass.SetBindGroup(0, bindGroup, 0, nullptr);
    const auto viewport = frame.aspect > 0.f
                              ? webgpu::calculate_present_viewport_for_aspect(width, height, frame.aspect)
                              : webgpu::calculate_present_viewport(
                                    width, height, frame.source.size.width / (frame.rightHalf ? 2u : 1u),
                                    frame.source.size.height);
    pass.SetViewport(viewport.left, viewport.top, viewport.width, viewport.height, 0.f, 1.f);
    pass.Draw(3);
    if (frame.overlay && sPipelines.premultiplied) {
      pass.SetPipeline(sPipelines.premultiplied);
      pass.SetBindGroup(0, frame.overlay, 0, nullptr);
      pass.Draw(3);
    }
  }
  pass.End();
}
} // namespace

void initialize(bool startHidden) noexcept {
  sStartHidden = startHidden;
  const char* value = switch_value();
  if (value == nullptr) {
    return;
  }
  sTried = true;
  if (!g_device || !webgpu::g_instance) {
    Log.warn("Mirror: no GPU device; mirror off");
    return;
  }
  SDL_Window* primary = window::get_sdl_window();
  // An audience display: open on another display than the player window's when there is one.
  SDL_DisplayID target = 0;
  const SDL_DisplayID primaryDisplay = primary != nullptr ? SDL_GetDisplayForWindow(primary) : 0;
  int displayCount = 0;
  if (SDL_DisplayID* displays = SDL_GetDisplays(&displayCount)) {
    for (int i = 0; i < displayCount; ++i) {
      if (displays[i] != primaryDisplay) {
        target = displays[i];
        break;
      }
    }
    SDL_free(displays);
  }
  std::string title = primary != nullptr ? SDL_GetWindowTitle(primary) : "";
  title += title.empty() ? "Mirror" : " - mirror";
  const auto props = SDL_CreateProperties();
  SDL_SetStringProperty(props, SDL_PROP_WINDOW_CREATE_TITLE_STRING, title.c_str());
  const int pos = target != 0 ? static_cast<int>(SDL_WINDOWPOS_CENTERED_DISPLAY(target)) : SDL_WINDOWPOS_CENTERED;
  SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_X_NUMBER, pos);
  SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_Y_NUMBER, pos);
  SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER, 960);
  SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER, 540);
  // Not focusable: clicking the mirror must not take focus (and with it the players' input) from the player
  // window.
  SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_FLAGS_NUMBER,
                        SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_HIDDEN | SDL_WINDOW_RESIZABLE |
                            SDL_WINDOW_NOT_FOCUSABLE);
  SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_EXTERNAL_GRAPHICS_CONTEXT_BOOLEAN, true);
  sWindow = SDL_CreateWindowWithProperties(props);
  SDL_DestroyProperties(props);
  if (sWindow == nullptr) {
    Log.warn("Mirror: failed to create the window: {}; mirror off", SDL_GetError());
    return;
  }
  int width = 0;
  int height = 0;
  SDL_GetWindowSizeInPixels(sWindow, &width, &height);
  sPixelSize.store(pack_size(width, height), std::memory_order_release);

  if (!create_surface()) {
    SDL_DestroyWindow(sWindow);
    sWindow = nullptr;
    return;
  }
  wgpu::SurfaceCapabilities caps;
  if (webgpu::get_surface_capabilities(sSurface, &caps) != wgpu::Status::Success) {
    Log.warn("Mirror: no surface capabilities; mirror off");
  } else {
    const auto format = choose_format(caps);
    const auto presentMode = choose_present_mode(caps, value);
    if (format == wgpu::TextureFormat::Undefined) {
      Log.warn("Mirror: the mirror surface has no 8-bit SDR format; mirror off");
    } else if (presentMode != wgpu::PresentMode::Undefined) {
      if (format == webgpu::g_graphicsConfig.surfaceConfiguration.format) {
        sPipelines = {.opaque = webgpu::g_CopyPipeline,
                      .dimmed = webgpu::g_CopyDimmedPipeline,
                      .premultiplied = webgpu::g_CopyPremultipliedAlphaPipeline};
      } else {
        sPipelines = webgpu::create_copy_pipelines(format);
      }
      sConfig = wgpu::SurfaceConfiguration{
          .device = g_device,
          .format = format,
          .usage = gfx::window_probe::surface_usage(wgpu::TextureUsage::RenderAttachment, caps),
          .presentMode = presentMode,
      };
      if (sPipelines.opaque && sPipelines.dimmed && configure(static_cast<uint32_t>(width), static_cast<uint32_t>(height))) {
        Log.info("Mirror window: {}x{} pixels on display {}, format {}, present mode {}", width, height,
                 target != 0 ? target : primaryDisplay, magic_enum::enum_name(format),
                 magic_enum::enum_name(presentMode));
        sEnabled.store(true, std::memory_order_release);
        return;
      }
      Log.warn("Mirror: could not configure the surface; mirror off");
    }
  }
  release_surface();
  SDL_DestroyWindow(sWindow);
  sWindow = nullptr;
}

void show() noexcept {
  if (sWindow != nullptr && !sStartHidden && sEnabled.load(std::memory_order_acquire)) {
    if (!SDL_ShowWindow(sWindow)) {
      Log.warn("Mirror: failed to show the window: {}", SDL_GetError());
    }
  }
}

bool handle_event(const SDL_Event& event) noexcept {
  if (sWindow == nullptr || SDL_GetWindowFromEvent(&event) != sWindow) {
    return false;
  }
  switch (event.type) {
  case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
    // The mirror alone closes; the game keeps running. Hidden now, destroyed once the worker let go.
    if (!sCloseRequested.exchange(true, std::memory_order_acq_rel)) {
      Log.info("Mirror window closed");
      SDL_HideWindow(sWindow);
    }
    break;
  case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
    sPixelSize.store(pack_size(event.window.data1, event.window.data2), std::memory_order_release);
    break;
  case SDL_EVENT_WINDOW_MINIMIZED:
    sMinimized.store(true, std::memory_order_release);
    break;
  case SDL_EVENT_WINDOW_RESTORED:
  case SDL_EVENT_WINDOW_MAXIMIZED:
    sMinimized.store(false, std::memory_order_release);
    break;
  default:
    break;
  }
  return true; // keys, mouse and window events of the mirror never reach the game or the player window
}

void pump() noexcept {
  // Two displays asked for during the game (doc 92 7.12, "How many screens?"): the window opens now, once.
  if (!sTried && sWindow == nullptr && sRuntimeDual.load(std::memory_order_acquire)) {
    initialize(sStartHidden);
    show();
  }
  if (sWindow != nullptr && sReleased.load(std::memory_order_acquire)) {
    SDL_DestroyWindow(sWindow);
    sWindow = nullptr;
  }
}

void shutdown() noexcept {
  if (sEnabled.exchange(false, std::memory_order_acq_rel) || sSurface) {
    log_stats("total", sStats);
    release_surface();
  }
  sPipelines = {};
  if (sWindow != nullptr) {
    SDL_DestroyWindow(sWindow);
    sWindow = nullptr;
  }
}

bool active() noexcept { return sEnabled.load(std::memory_order_acquire); }

void present(const Frame& frame,
             const std::function<void(const wgpu::CommandEncoder&, const webgpu::TextureWithSampler&)>& capture) noexcept {
  if (!sEnabled.load(std::memory_order_acquire)) {
    return;
  }
  if (sCloseRequested.load(std::memory_order_acquire)) {
    log_stats("total", sStats);
    release_surface();
    sEnabled.store(false, std::memory_order_release);
    sReleased.store(true, std::memory_order_release);
    return;
  }
  if (sMinimized.load(std::memory_order_acquire) || !frame.source.view) {
    ++sStats.skippedMinimized;
    return;
  }
  const uint64_t size = sPixelSize.load(std::memory_order_acquire);
  const auto width = static_cast<uint32_t>(size >> 32);
  const auto height = static_cast<uint32_t>(size & 0xFFFFFFFFu);
  if (width == 0 || height == 0) {
    ++sStats.skippedMinimized;
    return;
  }
  if (sNeedsRecreate) {
    // Retried every 60 frames, never in a loop.
    if (sRecreateWait > 0) {
      --sRecreateWait;
      ++sStats.skippedSurface;
      return;
    }
    release_surface();
    if (!create_surface()) {
      sRecreateWait = 60;
      ++sStats.skippedSurface;
      return;
    }
    sNeedsRecreate = false;
    sNeedsConfigure = true;
    Log.info("Mirror: surface recreated");
  }
  if (sNeedsConfigure || width != sConfig.width || height != sConfig.height) {
    if (width != sConfig.width || height != sConfig.height) {
      Log.info("Mirror: resized to {}x{} pixels", width, height);
    }
    configure(width, height);
  }

  const uint64_t start = SDL_GetTicksNS();
  wgpu::SurfaceTexture surfaceTexture;
  sSurface.GetCurrentTexture(&surfaceTexture);
  const uint64_t acquired = SDL_GetTicksNS();
  switch (surfaceTexture.status) {
  case wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal:
    break;
  case wgpu::SurfaceGetCurrentTextureStatus::Timeout:
    ++sStats.skippedSurface;
    return;
  case wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal:
  case wgpu::SurfaceGetCurrentTextureStatus::Outdated:
    sNeedsConfigure = true;
    ++sStats.skippedSurface;
    return;
  case wgpu::SurfaceGetCurrentTextureStatus::Lost:
    Log.warn("Mirror: surface lost; recreating");
    sNeedsRecreate = true;
    ++sStats.skippedSurface;
    return;
  default:
    disable(fmt::format("surface texture {}", magic_enum::enum_name(surfaceTexture.status)).c_str());
    return;
  }

  const wgpu::CommandEncoderDescriptor encoderDescriptor{.label = "Mirror encoder"};
  const auto encoder = g_device.CreateCommandEncoder(&encoderDescriptor);
  const auto bindGroup =
      webgpu::create_copy_bind_group(frame.rightHalf ? half_of(encoder, frame.source, 1) : frame.source);
  const auto surfaceView = surfaceTexture.texture.CreateView();
  encode_pass(encoder, surfaceView, width, height, frame, bindGroup);
  gfx::window_probe::test_black_window(encoder, 1, surfaceView);
  const auto shown = frame.aspect > 0.f
                         ? webgpu::calculate_present_viewport_for_aspect(width, height, frame.aspect)
                         : webgpu::calculate_present_viewport(
                               width, height, frame.source.size.width / (frame.rightHalf ? 2u : 1u),
                               frame.source.size.height);
  const auto w = static_cast<float>(width), h = static_cast<float>(height);
  const int probe = gfx::window_probe::record(encoder, 1, surfaceTexture.texture, surfaceView,
                                              {.left = shown.left / w,
                                               .top = shown.top / h,
                                               .right = (shown.left + shown.width) / w,
                                               .bottom = (shown.top + shown.height) / h,
                                               .half = frame.rightHalf});
  if (capture) {
    const auto& target = capture_target(width, height);
    encode_pass(encoder, target.view, width, height, frame, bindGroup);
    capture(encoder, target);
  }
  const wgpu::CommandBufferDescriptor bufferDescriptor{.label = "Mirror command buffer"};
  const auto buffer = encoder.Finish(&bufferDescriptor);
  g_queue.Submit(1, &buffer);
  gfx::window_probe::after_submit(probe);
  const uint64_t submitted = SDL_GetTicksNS();
  const wgpu::ConvertibleStatus status = sSurface.Present();
  const uint64_t presented = SDL_GetTicksNS();
  if (!status) {
    Log.warn("Mirror: present failed; recreating the surface");
    sNeedsRecreate = true;
    ++sStats.skippedSurface;
    return;
  }
  add(sStats, acquired - start, submitted - acquired, presented - submitted);
  add(sWindowStats, acquired - start, submitted - acquired, presented - submitted);
  sWindowStats.skippedMinimized = sStats.skippedMinimized;
  sWindowStats.skippedSurface = sStats.skippedSurface;
  if (sWindowStats.presented >= kStatsEvery) {
    log_stats("last 600", sWindowStats);
    sWindowStats = {};
  }
}

bool dual_display_requested() noexcept {
  static const bool on = [] {
    const char* v = std::getenv("MKW_DUAL_DISPLAY");
    return v != nullptr && std::strcmp(v, "1") == 0;
  }();
  return on || sRuntimeDual.load(std::memory_order_acquire);
}

void request_dual_display(bool on) noexcept {
  if (sRuntimeDual.exchange(on, std::memory_order_acq_rel) != on) {
    Log.info("Dual display: {} by the game", on ? "asked for" : "no longer asked for");
  }
}

bool is_split_source(const webgpu::TextureWithSampler& source, float windowAspect) noexcept {
  // Without MKW_DUAL_DISPLAY there is no mirror for the right half: the runtime's one-display preview of the
  // two-display flow (doc 92) shows the double-wide frame whole (window.cpp, get_present_aspect_ratio).
  if ((!dual_display_requested() && window::shown_canvas_half() < 0) || !window::dual_canvas() || source.size.width == 0 || source.size.height == 0) {
    return false;
  }
  const float aspect = windowAspect > 0.f ? windowAspect : 16.f / 9.f;
  return static_cast<float>(source.size.width) / static_cast<float>(source.size.height) > 1.5f * aspect;
}

webgpu::TextureWithSampler half_of(const wgpu::CommandEncoder& encoder, const webgpu::TextureWithSampler& source,
                                   int half) noexcept {
  const uint32_t width = source.size.width / 2;
  const uint32_t height = source.size.height;
  if (!source.texture || width == 0 || height == 0) {
    return source;
  }
  auto& out = sHalves[half != 0 ? 1 : 0];
  if (!out.texture || out.size.width != width || out.size.height != height || out.format != source.format) {
    const wgpu::TextureDescriptor descriptor{
        .label = half != 0 ? "Dual display right half" : "Dual display left half",
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::CopySrc |
                 wgpu::TextureUsage::RenderAttachment,
        .dimension = wgpu::TextureDimension::e2D,
        .size = {.width = width, .height = height, .depthOrArrayLayers = 1},
        .format = source.format,
        .mipLevelCount = 1,
        .sampleCount = 1,
    };
    out.texture = g_device.CreateTexture(&descriptor);
    out.view = out.texture.CreateView();
    out.size = {.width = width, .height = height, .depthOrArrayLayers = 1};
    out.format = source.format;
    Log.info("Dual display: {} half {}x{}", half != 0 ? "right" : "left", width, height);
  }
  out.sampler = source.sampler;
  const wgpu::TexelCopyTextureInfo src{
      .texture = source.texture,
      .origin = {.x = half != 0 ? width : 0u, .y = 0, .z = 0},
  };
  const wgpu::TexelCopyTextureInfo dst{.texture = out.texture};
  const wgpu::Extent3D extent{.width = width, .height = height, .depthOrArrayLayers = 1};
  encoder.CopyTextureToTexture(&src, &dst, &extent);
  return out;
}

} // namespace aurora::mirror
