#include "video.hpp"
#include "window.hpp"

#ifdef AURORA_ENABLE_GX
#include "imgui.hpp"
#include "mirror.hpp"
#include "webgpu/gpu.hpp"
#endif
#include "gamepad.hpp"
#include "input/router.hpp"
#include "input/sdl_input.hpp"
#include "internal.hpp"

#include <aurora/aurora.h>
#include <aurora/event.h>

#include <mutex>
#include <optional>
#include <aurora/gfx.h>
#include <aurora/render_size_limits.hpp>
#include <SDL3/SDL_error.h>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_keyboard.h>
#include <SDL3/SDL_properties.h>
#include <SDL3/SDL_render.h>
#include <SDL3/SDL_surface.h>
#include <SDL3/SDL_video.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_stdinc.h>
#include <SDL3/SDL_pixels.h>
#include <SDL3/SDL_joystick.h>
#include <SDL3/SDL_sensor.h>
#include <SDL3/SDL_system.h>
#include <aurora/pad_cache.h>
#include <SDL3/SDL_timer.h>
#include <tracy/Tracy.hpp>
#if defined(_WIN32)
#include <windows.h>
#endif

#if defined(SDL_PLATFORM_ANDROID)
#include <jni.h>
extern "C" void Android_LockActivityMutex(void);
extern "C" void Android_UnlockActivityMutex(void);
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <deque>
#include <string>
#include <vector>

#ifdef AURORA_ENABLE_RMLUI
#include "rmlui.hpp"
#endif
#include "time_internal.hpp"
#include "dolphin/vi/vi_internal.hpp"

namespace aurora::window {
namespace {
constexpr Module Log{"aurora::window"};

SDL_Window* g_window;
SDL_Renderer* g_renderer;
std::atomic<float> g_frameBufferScale{0.f};
std::atomic_bool g_forceAspect169{false};
std::atomic_bool g_presentSurfaceFill = false;
std::atomic_int g_presentAspectWidth{0};
std::atomic_int g_presentAspectHeight{0};
// Display copy source size in logical pixels, packed width << 32 | height (0 until the first copy).
std::atomic_uint64_t g_displayCopySource{0};
// Dual display (doc 91, L5): while on, the game renders a double-wide image (two window-shaped halves side
// by side); the player window shows the left half and the mirror window the right half.
std::atomic_bool g_dualCanvas{false};
AuroraWindowSize g_windowSize;
std::vector<AuroraEvent> g_events;
std::deque<std::string> g_eventStrings;
std::atomic_bool g_backgrounded = false;
std::atomic_bool g_windowShown = false;
std::atomic_bool g_nativeResizePending = false;
// Render-target changes requested by window events, applied by the GX producer at frame begin.
std::mutex g_pendingSurfaceMutex;
std::optional<AuroraWindowSize> g_pendingSwapchainSize;
std::atomic_bool g_pendingSurfaceRefresh = false;
std::atomic<AuroraDisplayMode> g_displayMode{AURORA_DISPLAY_MODE_WINDOWED};
std::atomic_uint64_t g_refreshPeriodNanos = 0;
#if defined(SDL_PLATFORM_ANDROID)
std::atomic_bool g_surfaceReady = false;
#else
std::atomic_bool g_surfaceReady = true;
#endif
bool g_lastPaused = false;
bool g_gotFocus = false;
#if defined(_WIN32)
WNDPROC g_prevWindowProc = nullptr;
// Native window handle captured once when the hook is installed. The presenter checks the native
// size several times per slot, which used to be an SDL lookup for a handle that never changes.
HWND g_nativeWindowHandle = nullptr;
// Packed native client size ((width << 32) | height) kept by the window procedure; zero means
// unknown. Atomic because that procedure runs on the SDL thread while the presenter reads it.
std::atomic<uint64_t> g_nativeClientSize{0};

constexpr uint64_t pack_native_size(uint32_t width, uint32_t height) noexcept {
  return (static_cast<uint64_t>(width) << 32) | static_cast<uint64_t>(height);
}

LRESULT CALLBACK aurora_window_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
  bool sizeChanged = msg == WM_SIZE;
  if (msg == WM_WINDOWPOSCHANGED) {
    const auto* pos = reinterpret_cast<const WINDOWPOS*>(lparam);
    sizeChanged = pos != nullptr && (pos->flags & SWP_NOSIZE) == 0;
  }
  if (sizeChanged) {
    g_nativeResizePending.store(true, std::memory_order_release);
    if (msg == WM_SIZE) {
      // WM_SIZE carries the new client size directly.
      g_nativeClientSize.store(pack_native_size(static_cast<uint32_t>(LOWORD(lparam)),
                                                static_cast<uint32_t>(HIWORD(lparam))),
                               std::memory_order_release);
    } else {
      // WM_WINDOWPOSCHANGED carries no client size. Invalidate before forwarding: DefWindowProc turns
      // it into a nested WM_SIZE through this procedure, which refills the cache authoritatively.
      g_nativeClientSize.store(0, std::memory_order_release);
    }
  }
  if (g_prevWindowProc == nullptr) {
    return DefWindowProc(hwnd, msg, wparam, lparam);
  }
  return CallWindowProc(g_prevWindowProc, hwnd, msg, wparam, lparam);
}

void install_window_proc_hook() noexcept {
  const auto props = SDL_GetWindowProperties(g_window);
  auto* hwnd = static_cast<HWND>(SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
  if (hwnd == nullptr) {
    return;
  }
  g_nativeWindowHandle = hwnd;
  g_nativeClientSize.store(0, std::memory_order_release);
  g_prevWindowProc = reinterpret_cast<WNDPROC>(SetWindowLongPtr(hwnd, GWLP_WNDPROC,
                                                                reinterpret_cast<LONG_PTR>(aurora_window_proc)));
}

void uninstall_window_proc_hook() noexcept {
  if (g_window == nullptr || g_prevWindowProc == nullptr) {
    g_nativeWindowHandle = nullptr;
    g_nativeClientSize.store(0, std::memory_order_release);
    return;
  }
  const auto props = SDL_GetWindowProperties(g_window);
  auto* hwnd = static_cast<HWND>(SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
  if (hwnd != nullptr) {
    SetWindowLongPtr(hwnd, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(g_prevWindowProc));
  }
  g_prevWindowProc = nullptr;
  g_nativeWindowHandle = nullptr;
  g_nativeClientSize.store(0, std::memory_order_release);
}
#endif

// Native client size of the window without going through SDL. Returns false when the platform has
// no cheap native query, in which case callers fall back to get_window_size().
bool query_native_client_size(uint32_t& width, uint32_t& height) noexcept {
#if defined(_WIN32)
  const uint64_t cached = g_nativeClientSize.load(std::memory_order_acquire);
  if (cached != 0) {
    width = static_cast<uint32_t>(cached >> 32);
    height = static_cast<uint32_t>(cached & 0xffffffffull);
    return true;
  }
  if (g_nativeWindowHandle != nullptr) {
    RECT client{};
    if (GetClientRect(g_nativeWindowHandle, &client) != 0) {
      width = static_cast<uint32_t>(std::max<LONG>(client.right - client.left, 0));
      height = static_cast<uint32_t>(std::max<LONG>(client.bottom - client.top, 0));
      if (width != 0 && height != 0) {
        g_nativeClientSize.store(pack_native_size(width, height), std::memory_order_release);
      }
      return true;
    }
  }
#else
  (void)width;
  (void)height;
#endif
  return false;
}

void update_mouse_pointer() {
	gamepad::set_mouse_pointer(0, 0, false);
	if (g_window == nullptr || SDL_GetMouseFocus() != g_window) {
		return;
	}

	const auto size = get_window_size();
	if (size.width == 0 || size.height == 0 || size.native_fb_width == 0 || size.native_fb_height == 0) {
		return;
	}

	float x = 0;
	float y = 0;
	SDL_GetMouseState(&x, &y);
	x *= static_cast<float>(size.native_fb_width) / size.width;
	y *= static_cast<float>(size.native_fb_height) / size.height;

	float left = 0;
	float top = 0;
	float width = static_cast<float>(size.native_fb_width);
	float height = static_cast<float>(size.native_fb_height);
#ifdef AURORA_ENABLE_GX
	const auto& source = webgpu::present_source();
	const auto viewport = webgpu::calculate_present_viewport(size.native_fb_width, size.native_fb_height,
		source.size.width, source.size.height);
	left = viewport.left;
	top = viewport.top;
	width = viewport.width;
	height = viewport.height;
#endif
	if (width <= 0 || height <= 0) {
		return;
	}

	const bool inside = x >= left && y >= top && x < left + width && y < top + height;
	gamepad::set_mouse_pointer(2 * (x - left) / width - 1, 2 * (y - top) / height - 1, inside);
}


void retain_event_strings(SDL_Event& event) {
  switch (event.type) {
  case SDL_EVENT_DROP_BEGIN:
  case SDL_EVENT_DROP_FILE:
  case SDL_EVENT_DROP_TEXT:
  case SDL_EVENT_DROP_COMPLETE:
  case SDL_EVENT_DROP_POSITION:
    break;
  default:
    return;
  }
  if (event.drop.source != nullptr) {
    g_eventStrings.emplace_back(event.drop.source);
    event.drop.source = g_eventStrings.back().c_str();
  }
  if (event.drop.data != nullptr) {
    g_eventStrings.emplace_back(event.drop.data);
    event.drop.data = g_eventStrings.back().c_str();
  }
}

bool operator==(const AuroraWindowSize& lhs, const AuroraWindowSize& rhs) {
  return lhs.width == rhs.width && lhs.height == rhs.height && lhs.fb_width == rhs.fb_width &&
         lhs.fb_height == rhs.fb_height && lhs.native_fb_height == rhs.native_fb_height &&
         lhs.native_fb_width == rhs.native_fb_width && lhs.scale == rhs.scale;
}

Vec2<int> scale_frame_buffer_to_aspect(int w, int h, float scale, float aspect) {
  if (w <= 0 || h <= 0) {
    return {std::max(w, 1), std::max(h, 1)};
  }
  const auto size = render_size_limits::scale_framebuffer_to_aspect(
      static_cast<uint32_t>(w), static_cast<uint32_t>(h), scale, aspect);
  return {static_cast<int>(size.width), static_cast<int>(size.height)};
}

Vec2<uint32_t> display_copy_source() noexcept {
  const uint64_t packed = g_displayCopySource.load(std::memory_order_acquire);
  return {static_cast<uint32_t>(packed >> 32), static_cast<uint32_t>(packed & 0xffffffffull)};
}

// Shape (width / height) of the area the picture is shown in, from the display policy: 16:9 bars,
// the whole window (stretch), or a locked aspect such as 4:3. 0 when none of them is set, in which
// case the picture keeps the frame buffer's own shape.
float shown_aspect(int nativeW, int nativeH) noexcept {
  if (nativeW <= 0 || nativeH <= 0) {
    return 0.f;
  }
  if (g_forceAspect169.load(std::memory_order_acquire)) {
    return 16.f / 9.f;
  }
  if (g_presentSurfaceFill.load(std::memory_order_acquire)) {
    return static_cast<float>(nativeW) / static_cast<float>(nativeH);
  }
  const int lockW = g_presentAspectWidth.load(std::memory_order_acquire);
  const int lockH = g_presentAspectHeight.load(std::memory_order_acquire);
  if (lockW > 0 && lockH > 0) {
    return static_cast<float>(lockW) / static_cast<float>(lockH) * vi::present_aspect_correction();
  }
  return 0.f;
}

// Render size for a resolution multiplier (0 = Auto) in a window of nativeW x nativeH pixels.
// Auto renders so the picture (the display copy) has one pixel per window pixel where it is shown.
// A multiplier scales the Wii's 640x528 height and widens it to the shown shape, so its pixels stay
// square too; only its size differs from the window's (upscaled or downscaled when shown).
Vec2<int> frame_buffer_size(int nativeW, int nativeH, float scale, Vec2<int>& shown) noexcept {
  shown = {nativeW, nativeH};
  if (nativeW <= 0 || nativeH <= 0) {
    return {nativeW, nativeH};
  }
  const auto [baseW, baseH] = vi::configured_fb_size();
  float aspect = shown_aspect(nativeW, nativeH);
  if (aspect <= 0.f && baseW > 0 && baseH > 0) {
    aspect = static_cast<float>(baseW) / static_cast<float>(baseH);
  }
  if (g_dualCanvas.load(std::memory_order_acquire)) {
    // Two halves of the window's shown shape side by side: the render (and so the display copy) is twice as
    // wide; each half lands on its window one pixel to one pixel as before.
    nativeW *= 2;
    shown.x = nativeW;
    if (aspect > 0.f) {
      aspect *= 2.f;
    }
  }
  if (aspect > 0.f) {
    // Same fit as webgpu::calculate_present_viewport_for_aspect.
    int w = nativeW;
    int h = std::min(nativeH, std::max(1, static_cast<int>(std::lround(static_cast<double>(w) / aspect))));
    if (h == nativeH) {
      w = std::min(nativeW, std::max(1, static_cast<int>(std::lround(static_cast<double>(h) * aspect))));
    }
    shown = {w, h};
  }
  if (baseW == 0 || baseH == 0 || aspect <= 0.f) {
    return shown;
  }
  if (scale <= 0.f) {
    // The picture on screen is the game's display copy, which covers only part of the render
    // (MKW races: 608x456 of 640x528). Render that much larger, so the copy lands on the window one
    // pixel to one pixel instead of being enlarged unevenly (blurry, shimmering floors).
    const auto [visW, visH] = display_copy_source();
    if (visW == 0 || visH == 0 || visW > baseW || visH > baseH) {
      return shown;
    }
    return {static_cast<int>(std::lround(static_cast<double>(shown.x) * baseW / visW)),
            static_cast<int>(std::lround(static_cast<double>(shown.y) * baseH / visH))};
  }
  return scale_frame_buffer_to_aspect(static_cast<int>(baseW), static_cast<int>(baseH), scale, aspect);
}

void update_refresh_period() noexcept {
  const SDL_DisplayID display = g_window != nullptr ? SDL_GetDisplayForWindow(g_window) : 0;
  const SDL_DisplayMode* mode = display != 0 ? SDL_GetCurrentDisplayMode(display) : nullptr;
  uint64_t period = 0;
  if (mode != nullptr && mode->refresh_rate_numerator > 0 && mode->refresh_rate_denominator > 0) {
    period = static_cast<uint64_t>(mode->refresh_rate_denominator) * 1'000'000'000ull /
             static_cast<uint64_t>(mode->refresh_rate_numerator);
  } else if (mode != nullptr && mode->refresh_rate > 0.f) {
    period = static_cast<uint64_t>(1e9 / mode->refresh_rate);
  }
  g_refreshPeriodNanos.store(period, std::memory_order_relaxed);
}

void resize_swapchain() noexcept {
  update_refresh_period();
  const auto size = get_window_size();
  if (size == g_windowSize) {
    return;
  }
  if (size.scale != g_windowSize.scale) {
    if (g_windowSize.scale > 0.f) {
      Log.info("Display scale changed to {}", size.scale);
    }
  }
  g_windowSize = size;
  if (g_renderer != nullptr) {
    SDL_SetRenderLogicalPresentation(g_renderer, static_cast<int>(size.native_fb_width),
                                     static_cast<int>(size.native_fb_height), SDL_LOGICAL_PRESENTATION_DISABLED);
    SDL_SetRenderScale(g_renderer, size.scale, size.scale);
  }
#ifdef AURORA_ENABLE_GX
  std::lock_guard lock{g_pendingSurfaceMutex};
  g_pendingSwapchainSize = size;
#endif
}

} // namespace

bool on_primary_display() noexcept {
#if defined(_WIN32)
  if (g_nativeWindowHandle == nullptr) {
    return false;
  }
  const HMONITOR monitor = MonitorFromWindow(g_nativeWindowHandle, MONITOR_DEFAULTTONULL);
  return monitor != nullptr && monitor == MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
#else
  return false;
#endif
}

void apply_pending_surface_changes() noexcept {
#ifdef AURORA_ENABLE_GX
  webgpu::apply_pending_msaa();
  std::optional<AuroraWindowSize> size;
  {
    std::lock_guard lock{g_pendingSurfaceMutex};
    size.swap(g_pendingSwapchainSize);
  }
  if (size) {
    webgpu::resize_swapchain(size->fb_width, size->fb_height, size->native_fb_width, size->native_fb_height);
  }
  if (g_pendingSurfaceRefresh.exchange(false, std::memory_order_acq_rel)) {
    webgpu::refresh_surface(false);
  }
#endif
}

namespace {

void set_window_icon() noexcept {
  if (g_config.iconRGBA8 == nullptr) {
    return;
  }
  auto* iconSurface =
      SDL_CreateSurfaceFrom(static_cast<int>(g_config.iconWidth), static_cast<int>(g_config.iconHeight),
                            SDL_GetPixelFormatForMasks(32, 0x000000ff, 0x0000ff00, 0x00ff0000, 0xff000000),
                            g_config.iconRGBA8, static_cast<int>(4 * g_config.iconWidth));
  AURORA_ASSERT(iconSurface != nullptr, "Failed to create icon surface: {}", SDL_GetError());
  TRY_WARN(SDL_SetWindowIcon(g_window, iconSurface), "Failed to set window icon: {}", SDL_GetError());
  SDL_DestroySurface(iconSurface);
}

bool targets_primary_window(const SDL_Event* event) noexcept {
  const SDL_Window* eventWindow = SDL_GetWindowFromEvent(event);
  return eventWindow == nullptr || eventWindow == g_window;
}

bool SDLCALL lifecycle_event_watch(void*, SDL_Event* event) {
  if (targets_primary_window(event)) {
    switch (event->type) {
#if defined(SDL_PLATFORM_ANDROID) || defined(SDL_PLATFORM_APPLE)
    case SDL_EVENT_WINDOW_MINIMIZED:
      time::internal::set_pause_reason(time::internal::PauseReason::Background, true);
      g_backgrounded.store(true, std::memory_order_relaxed);
      break;
    case SDL_EVENT_WINDOW_RESTORED:
      g_backgrounded.store(false, std::memory_order_relaxed);
      time::internal::set_pause_reason(time::internal::PauseReason::Background, false);
      break;
#endif
    default:
      break;
    }
  }
  return true;
}

void sync_paused() {
  const bool paused = is_paused();
  if (g_lastPaused == paused) {
    return;
  }
  g_lastPaused = paused;
  time::internal::set_pause_reason(time::internal::PauseReason::Window, paused);
  g_events.push_back(AuroraEvent{
      .type = paused ? AURORA_PAUSED : AURORA_UNPAUSED,
  });
}

bool is_alt_enter_event(const SDL_Event& event) noexcept {
  if (event.type != SDL_EVENT_KEY_DOWN || event.key.repeat) {
    return false;
  }

  const SDL_Keymod altMask = static_cast<SDL_Keymod>(SDL_KMOD_LALT | SDL_KMOD_RALT | SDL_KMOD_ALT);
  return event.key.key == SDLK_RETURN && (event.key.mod & altMask) != 0;
}

// Gamepads whose "added" event waits for the input thread to finish opening them.
std::vector<SDL_JoystickID> g_heldGamepads;
// Connected gamepads aurora won't keep (it couldn't open them, or ignores them: Apple TV remote), and
// ones reconcile_gamepads added: not taken up again while they stay connected.
std::vector<SDL_JoystickID> g_gamepadsTried;

void gamepad_added(SDL_JoystickID which) {
  auto instance = gamepad::add_controller(which);
  if (instance != 0 && instance != static_cast<SDL_JoystickID>(-1)) {
    input::sdl::gamepad_added(instance);
  } else if (std::find(g_gamepadsTried.begin(), g_gamepadsTried.end(), which) == g_gamepadsTried.end()) {
    g_gamepadsTried.push_back(which);
  }
  g_events.push_back(AuroraEvent{
      .type = AURORA_CONTROLLER_ADDED,
      .controller = instance,
  });
}

void gamepad_removed(SDL_JoystickID which) {
  input::sdl::gamepad_removed(which);
  gamepad::remove_controller(which);
  g_events.push_back(AuroraEvent{
      .type = AURORA_CONTROLLER_REMOVED,
      .controller = which,
  });
}

// The event pump's controllers checked against the input thread's snapshot every frame (audit B3): when
// the game thread stalls, SDL's event queue can fill and drop a "gamepad added" (the pad, already opened
// by the input thread, stayed invisible until re-plugged) or a "gamepad removed". A difference that lasts
// a second is settled as the lost event would have; a shorter one is an event still on its way.
struct GamepadMismatch {
  SDL_JoystickID id;
  Uint64 since;
};
std::vector<GamepadMismatch> g_gamepadMismatches;

void reconcile_gamepads() {
  std::array<SDL_JoystickID, 64> ids{};
  const int count = aurora_pad_cache_gamepad_ids(ids.data(), static_cast<int>(ids.size()));
  if (count < 0 || count > static_cast<int>(ids.size())) {
    g_gamepadMismatches.clear();
    return;
  }
  const auto connected = [&](SDL_JoystickID id) { return std::find(ids.begin(), ids.begin() + count, id) != ids.begin() + count; };
  std::erase_if(g_gamepadsTried, [&](SDL_JoystickID id) { return !connected(id); });
  std::vector<SDL_JoystickID> now;
  for (int i = 0; i < count; ++i) {
    const SDL_JoystickID id = ids[static_cast<size_t>(i)];
    if (!gamepad::g_GameControllers.contains(id) &&
        std::find(g_heldGamepads.begin(), g_heldGamepads.end(), id) == g_heldGamepads.end() &&
        std::find(g_gamepadsTried.begin(), g_gamepadsTried.end(), id) == g_gamepadsTried.end() &&
        !aurora_pad_cache_opening(id)) {
      now.push_back(id);
    }
  }
  for (const auto& [id, controller] : gamepad::g_GameControllers) {
    if (!connected(id)) {
      now.push_back(id);
    }
  }
  std::erase_if(g_gamepadMismatches, [&](const GamepadMismatch& m) { return std::find(now.begin(), now.end(), m.id) == now.end(); });
  const Uint64 ticks = SDL_GetTicks();
  for (const SDL_JoystickID id : now) {
    auto it = std::find_if(g_gamepadMismatches.begin(), g_gamepadMismatches.end(),
                           [&](const GamepadMismatch& m) { return m.id == id; });
    if (it == g_gamepadMismatches.end()) {
      g_gamepadMismatches.push_back({id, ticks});
      continue;
    }
    if (ticks - it->since < 1000) {
      continue;
    }
    g_gamepadMismatches.erase(it);
    if (connected(id)) {
      Log.warn("Gamepad {} is connected but its 'added' event never came (SDL's event queue was full?): adding it", id);
      g_gamepadsTried.push_back(id);
      gamepad_added(id);
    } else {
      Log.warn("Gamepad {} is gone but its 'removed' event never came (SDL's event queue was full?): removing it", id);
      gamepad_removed(id);
    }
  }
}

void process_event(SDL_Event& event) {
#ifdef AURORA_ENABLE_GX
  // The mirror window's own events (close, resize, keys, mouse) stay with it (doc 86).
  if (mirror::handle_event(event)) {
    return;
  }
#endif
  const bool primaryWindow = targets_primary_window(&event);
  switch (event.type) {
  case SDL_EVENT_KEY_DOWN:
  case SDL_EVENT_KEY_UP:
  case SDL_EVENT_MOUSE_MOTION:
  case SDL_EVENT_MOUSE_BUTTON_DOWN:
  case SDL_EVENT_MOUSE_BUTTON_UP:
  case SDL_EVENT_MOUSE_WHEEL:
	if (primaryWindow) {
		video::notify_input();
	}
	break;
  case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
  case SDL_EVENT_GAMEPAD_BUTTON_UP:
  case SDL_EVENT_GAMEPAD_AXIS_MOTION:
	video::notify_input();
	break;
  default:
	break;
  }

  const bool routed = primaryWindow && input::sdl::is_routed_event(event);
  if (primaryWindow && !routed) {
#ifdef AURORA_ENABLE_GX
    imgui::process_event(event);
#endif
#ifdef AURORA_ENABLE_RMLUI
    rmlui::handle_window_event(event);
#endif
  }

  switch (event.type) {
  case SDL_EVENT_KEY_DOWN:
    // Only the player window's own Alt+Enter: another window's keys must never fullscreen it (doc 86).
    if (primaryWindow && is_alt_enter_event(event)) {
      set_display_mode(get_fullscreen() ? AURORA_DISPLAY_MODE_WINDOWED : AURORA_DISPLAY_MODE_BORDERLESS);
      g_nativeResizePending.store(true, std::memory_order_release);
    }
    break;
  case SDL_EVENT_DISPLAY_CURRENT_MODE_CHANGED:
    update_refresh_period();
    break;
  case SDL_EVENT_WINDOW_DISPLAY_CHANGED:
    if (primaryWindow) {
      update_refresh_period();
    }
    break;
  case SDL_EVENT_WINDOW_MOVED: {
    if (!primaryWindow) {
      break;
    }
    g_events.push_back(AuroraEvent{
        .type = AURORA_WINDOW_MOVED,
        .windowPos = {.x = event.window.data1, .y = event.window.data2},
    });
    break;
  }
  case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED: {
    if (!primaryWindow) {
      break;
    }
    resize_swapchain();
    g_events.push_back(AuroraEvent{
        .type = AURORA_DISPLAY_SCALE_CHANGED,
        .windowSize = get_window_size(),
    });
    break;
  }
  case SDL_EVENT_WINDOW_RESIZED:
  case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED: {
    if (!primaryWindow) {
      break;
    }
    resize_swapchain();
    g_events.push_back(AuroraEvent{
        .type = AURORA_WINDOW_RESIZED,
        .windowSize = get_window_size(),
    });
    break;
  }
  case SDL_EVENT_GAMEPAD_ADDED: {
    // Held back while the input thread opens it (aurora/pad_cache.h); poll_events takes it up later.
    if (aurora_pad_cache_opening(event.gdevice.which)) {
      if (std::find(g_heldGamepads.begin(), g_heldGamepads.end(), event.gdevice.which) == g_heldGamepads.end()) {
        g_heldGamepads.push_back(event.gdevice.which);
      }
      break;
    }
    gamepad_added(event.gdevice.which);
    break;
  }
  case SDL_EVENT_GAMEPAD_REMOVED: {
    if (const auto held = std::find(g_heldGamepads.begin(), g_heldGamepads.end(), event.gdevice.which);
        held != g_heldGamepads.end()) {
      g_heldGamepads.erase(held); // gone before it was ever added
      break;
    }
    gamepad_removed(event.gdevice.which);
    break;
  }
  case SDL_EVENT_GAMEPAD_REMAPPED:
    input::sdl::gamepad_remapped(event.gdevice.which);
    // The default PAD table depends on the gamepad type, which a new mapping can change.
    if (gamepad::refresh_controller(event.gdevice.which)) {
      g_events.push_back(AuroraEvent{
          .type = AURORA_CONTROLLER_ADDED,
          .controller = event.gdevice.which,
      });
    }
    break;
  case SDL_EVENT_MOUSE_WHEEL:
    if (primaryWindow) {
      gamepad::set_mouse_scroll(event.wheel.x, event.wheel.y);
    }
    break;
  case SDL_EVENT_WINDOW_FOCUS_LOST:
    if (primaryWindow) {
      input::detail::focus_lost();
    }
    break;
  case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
    if (primaryWindow) {
      g_events.push_back(AuroraEvent{
          .type = AURORA_EXIT,
      });
    }
    break;
  case SDL_EVENT_QUIT:
    g_events.push_back(AuroraEvent{
        .type = AURORA_EXIT,
    });
    break;
  default:
    if (event.type == g_sdlCustomEventsStart + CustomEvent::FutureResize) {
      // Queue the new size here; the GX producer applies it at the next frame boundary.
      resize_swapchain();
      g_events.push_back(AuroraEvent{
          .type = AURORA_WINDOW_RESIZED,
          .windowSize = get_window_size(),
      });
    } else if (event.type == g_sdlCustomEventsStart + CustomEvent::RefreshSurface) {
      // Refresh surface (vsync changed)
      g_pendingSurfaceRefresh.store(true, std::memory_order_release);
    }
    break;
  }

  if (routed) {
    input::sdl::dispatch(event);
  }
  if (primaryWindow) {
    sync_paused();
  }
  retain_event_strings(event);
  g_events.push_back(AuroraEvent{
      .type = AURORA_SDL_EVENT,
      .sdl = event,
  });
}
} // namespace

// AURORA_PUMP_PROFILE=1: splits a slow event pump (over 12 ms) into SDL's controller update, the
// window message pump and event handling, printed to stderr. Controller updates then run as their own
// call before the message pump (SDL_HINT_AUTO_UPDATE_JOYSTICKS off), on the same thread and in the
// same order. Off without the variable.
#if defined(_WIN32)
// Each window message's arrival time, so a slow pump can name the message that took the time
// (from one message to the next, the last one to the end of the pump).
struct PumpMessage {
  UINT message;
  uint64_t at;
};
std::vector<PumpMessage> g_pumpMessages;
bool SDLCALL pump_message_hook(void*, MSG* msg) {
  g_pumpMessages.push_back({msg->message, SDL_GetTicksNS()});
  return true;
}

// The game window's procedure, wrapped: messages sent to it (from other threads or processes, run
// inside PeekMessage) never pass the message hook above, so their time is only visible here.
WNDPROC g_sdlWndProc = nullptr;
double g_wndProcMs = 0.0;
unsigned g_wndProcCount = 0;
unsigned g_wndProcSlowest = 0;
double g_wndProcSlowestMs = 0.0;
LRESULT CALLBACK profiled_wnd_proc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
  const uint64_t start = SDL_GetTicksNS();
  const LRESULT result = ::CallWindowProcW(g_sdlWndProc, hwnd, msg, wParam, lParam);
  const double ms = static_cast<double>(SDL_GetTicksNS() - start) / 1e6;
  g_wndProcMs += ms;
  ++g_wndProcCount;
  if (ms > g_wndProcSlowestMs) {
    g_wndProcSlowestMs = ms;
    g_wndProcSlowest = msg;
  }
  return result;
}
void wrap_window_proc() {
  if (g_sdlWndProc != nullptr || g_window == nullptr) {
    return;
  }
  auto* hwnd = static_cast<HWND>(
      SDL_GetPointerProperty(SDL_GetWindowProperties(g_window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
  if (hwnd != nullptr) {
    g_sdlWndProc = reinterpret_cast<WNDPROC>(
        ::SetWindowLongPtrW(hwnd, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(&profiled_wnd_proc)));
  }
}
#endif

bool pump_profile() {
  static const bool s_on = [] {
    const char* v = SDL_getenv("AURORA_PUMP_PROFILE");
    const bool on = v != nullptr && *v != '\0' && SDL_strcmp(v, "0") != 0;
    if (on) {
      SDL_SetHint(SDL_HINT_AUTO_UPDATE_JOYSTICKS, "0");
      SDL_SetHint(SDL_HINT_AUTO_UPDATE_SENSORS, "0");
#if defined(_WIN32)
      SDL_SetWindowsMessageHook(pump_message_hook, nullptr);
#endif
    }
    return on;
  }();
  return s_on;
}
double g_pumpJoysticksMs = 0.0;
double g_pumpMessagesMs = 0.0;
double g_pumpEventsMs = 0.0;
unsigned g_pumpSlowestMessage = 0;
double g_pumpSlowestMessageMs = 0.0;
unsigned g_pumpMessageCount = 0;
unsigned g_pumpMouseEvents = 0;
double g_pumpCursorMs = 0.0;
double g_pumpWndProcMs = 0.0;
unsigned g_pumpWndProcCount = 0;
unsigned g_pumpWndProcSlowest = 0;
double g_pumpWndProcSlowestMs = 0.0;

const AuroraEvent* poll_events() {
  ZoneScoped;
  g_events.clear();
  g_eventStrings.clear();

  if (pump_profile()) {
    const uint64_t t0 = SDL_GetTicksNS();
    if (!aurora_pad_cache_active()) {
      SDL_UpdateJoysticks();
    }
    SDL_UpdateSensors();
    const uint64_t t1 = SDL_GetTicksNS();
#if defined(_WIN32)
    g_pumpMessages.clear();
    wrap_window_proc();
    g_wndProcMs = 0.0;
    g_wndProcCount = 0;
    g_wndProcSlowest = 0;
    g_wndProcSlowestMs = 0.0;
#endif
    SDL_PumpEvents();
    const uint64_t t2 = SDL_GetTicksNS();
    g_pumpJoysticksMs = static_cast<double>(t1 - t0) / 1e6;
    g_pumpMessagesMs = static_cast<double>(t2 - t1) / 1e6;
#if defined(_WIN32)
    g_pumpWndProcMs = g_wndProcMs;
    g_pumpWndProcCount = g_wndProcCount;
    g_pumpWndProcSlowest = g_wndProcSlowest;
    g_pumpWndProcSlowestMs = g_wndProcSlowestMs;
#endif
    g_pumpSlowestMessage = 0;
    g_pumpSlowestMessageMs = 0.0;
#if defined(_WIN32)
    g_pumpMessageCount = static_cast<unsigned>(g_pumpMessages.size());
    for (size_t i = 0; i < g_pumpMessages.size(); ++i) {
      const uint64_t end = i + 1 < g_pumpMessages.size() ? g_pumpMessages[i + 1].at : t2;
      const double ms = static_cast<double>(end - g_pumpMessages[i].at) / 1e6;
      if (ms > g_pumpSlowestMessageMs) {
        g_pumpSlowestMessageMs = ms;
        g_pumpSlowestMessage = g_pumpMessages[i].message;
      }
    }
#endif
  }
  const uint64_t eventsStart = SDL_GetTicksNS();

  SDL_Event event;
  // Clear out the previous scroll values to prevent ghost input
  gamepad::set_mouse_scroll(0, 0);
  if (is_paused()) {
    ZoneScopedN("SDL_WaitEvent (paused)");
    if (SDL_WaitEvent(&event)) {
      process_event(event);
    } else {
      Log.warn("SDL_WaitEvent failed: {}", SDL_GetError());
    }
  }
  // Pump once, then take the queued events without pumping again. SDL_PollEvent runs the whole pump
  // (the Windows message loop and SDL's maintenance) on every call, so a frame with 30 mouse events
  // pumped 30 times over: 10-16 ms on the game thread whenever the mouse moved over the window
  // (Dec 3, 2026 profile). Events pushed while handling these are taken in the same drain.
  if (!pump_profile()) { // the profile already pumped above, timed
    ZoneScopedN("SDL_PumpEvents");
    SDL_PumpEvents();
  }
  g_pumpMouseEvents = 0;
  while (true) {
    bool hasEvent = false;
    {
      ZoneScopedN("SDL_PeepEvents");
      hasEvent = SDL_PeepEvents(&event, 1, SDL_GETEVENT, SDL_EVENT_FIRST, SDL_EVENT_LAST) == 1;
    }
    if (hasEvent) {
      g_pumpMouseEvents += event.type == SDL_EVENT_MOUSE_MOTION ? 1u : 0u;
      process_event(event);
    } else {
      break;
    }
  }
  for (auto it = g_heldGamepads.begin(); it != g_heldGamepads.end();) {
    if (aurora_pad_cache_opening(*it)) {
      ++it;
      continue;
    }
    const SDL_JoystickID which = *it;
    it = g_heldGamepads.erase(it);
    gamepad_added(which);
  }
  reconcile_gamepads();
#ifdef AURORA_ENABLE_GX
  mirror::pump();
#endif
  const uint64_t drained = SDL_GetTicksNS();
  input::reconcile();
  input::sdl::update_cursor();
  update_mouse_pointer();
  g_pumpCursorMs = static_cast<double>(SDL_GetTicksNS() - drained) / 1e6;
  g_pumpEventsMs = static_cast<double>(drained - eventsStart) / 1e6;
  g_events.push_back(AuroraEvent{
      .type = AURORA_NONE,
  });
  return g_events.data();
}

bool create_window(AuroraBackend backend) {
  SDL_WindowFlags flags = SDL_WINDOW_HIGH_PIXEL_DENSITY;
#if TARGET_OS_IOS || TARGET_OS_TV
  flags |= SDL_WINDOW_FULLSCREEN;
  if (g_config.startHidden) {
    flags |= SDL_WINDOW_HIDDEN;
  }
#else
  flags |= SDL_WINDOW_HIDDEN | SDL_WINDOW_RESIZABLE;
  if (g_config.startFullscreen) {
    flags |= SDL_WINDOW_FULLSCREEN;
  }
#endif
  auto width = static_cast<Sint32>(g_config.windowWidth);
  auto height = static_cast<Sint32>(g_config.windowHeight);
  if (width == 0 || height == 0) {
    width = 1280;
    height = 960;
  }
  if (width < 640) {
    width = 640;
  }
  if (height < 480) {
    height = 480;
  }

  const Sint32 posX = g_config.hasWindowPosition ? g_config.windowPosX : SDL_WINDOWPOS_CENTERED;
  const Sint32 posY = g_config.hasWindowPosition ? g_config.windowPosY : SDL_WINDOWPOS_CENTERED;

  const auto props = SDL_CreateProperties();
  TRY(SDL_SetStringProperty(props, SDL_PROP_WINDOW_CREATE_TITLE_STRING, g_config.appName), "Failed to set {}: {}",
      SDL_PROP_WINDOW_CREATE_TITLE_STRING, SDL_GetError());
  TRY(SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_X_NUMBER, posX), "Failed to set {}: {}",
      SDL_PROP_WINDOW_CREATE_X_NUMBER, SDL_GetError());
  TRY(SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_Y_NUMBER, posY), "Failed to set {}: {}",
      SDL_PROP_WINDOW_CREATE_Y_NUMBER, SDL_GetError());
  TRY(SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER, width), "Failed to set {}: {}",
      SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER, SDL_GetError());
  TRY(SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER, height), "Failed to set {}: {}",
      SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER, SDL_GetError());
  TRY(SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_FLAGS_NUMBER, flags), "Failed to set {}: {}",
      SDL_PROP_WINDOW_CREATE_FLAGS_NUMBER, SDL_GetError());
  TRY(SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_EXTERNAL_GRAPHICS_CONTEXT_BOOLEAN, backend != BACKEND_NULL),
      "Failed to set {}: {}", SDL_PROP_WINDOW_CREATE_EXTERNAL_GRAPHICS_CONTEXT_BOOLEAN, SDL_GetError());
  g_windowShown.store(false, std::memory_order_release);
  g_window = SDL_CreateWindowWithProperties(props);
  if (g_window == nullptr) {
    Log.error("Failed to create window: {}", SDL_GetError());
    return false;
  }
  SDL_SetWindowMinimumSize(g_window, 640, 480);
  update_refresh_period();
  g_displayMode.store(g_config.startFullscreen ? AURORA_DISPLAY_MODE_BORDERLESS : AURORA_DISPLAY_MODE_WINDOWED,
                      std::memory_order_release);
#if defined(_WIN32)
  install_window_proc_hook();
#endif
  set_window_icon();
  return true;
}

bool create_renderer() {
  if (g_window == nullptr) {
    return false;
  }
  const auto props = SDL_CreateProperties();
  TRY(SDL_SetPointerProperty(props, SDL_PROP_RENDERER_CREATE_WINDOW_POINTER, g_window), "Failed to set {}: {}",
      SDL_PROP_RENDERER_CREATE_WINDOW_POINTER, SDL_GetError());
  // Never vsync: presentation must not throttle the guest's own pacing.
  TRY(SDL_SetNumberProperty(props, SDL_PROP_RENDERER_CREATE_PRESENT_VSYNC_NUMBER, SDL_RENDERER_VSYNC_DISABLED),
      "Failed to set {}: {}", SDL_PROP_RENDERER_CREATE_PRESENT_VSYNC_NUMBER, SDL_GetError());
  g_renderer = SDL_CreateRendererWithProperties(props);
  if (g_renderer == nullptr) {
    Log.error("Failed to create renderer: {}", SDL_GetError());
    return false;
  }
  return true;
}

void destroy_window() {
#if defined(_WIN32)
  uninstall_window_proc_hook();
#endif
  if (g_renderer != nullptr) {
    SDL_DestroyRenderer(g_renderer);
    g_renderer = nullptr;
  }
  if (g_window != nullptr) {
    SDL_DestroyWindow(g_window);
    g_window = nullptr;
  }
  g_windowShown.store(false, std::memory_order_release);
}

void show_window() {
  if (g_window != nullptr) {
    TRY_WARN(SDL_ShowWindow(g_window), "Failed to show window: {}", SDL_GetError());
    g_windowShown.store(true, std::memory_order_release);
  }
}

bool initialize() {
  /* We don't want to initialize anything input related here, otherwise the add events will get lost to the void */
  TRY(SDL_SetHint(SDL_HINT_ORIENTATIONS, "LandscapeLeft LandscapeRight"), "Error setting {}: {}", SDL_HINT_ORIENTATIONS,
      SDL_GetError());
  TRY(SDL_InitSubSystem(SDL_INIT_EVENTS | SDL_INIT_VIDEO), "Error initializing SDL: {}", SDL_GetError());
  time::internal::set_pause_reason(time::internal::PauseReason::Surface,
                                   !g_surfaceReady.load(std::memory_order_acquire));

#if !defined(_WIN32) && !defined(__APPLE__)
  TRY(SDL_SetHint(SDL_HINT_VIDEO_X11_NET_WM_BYPASS_COMPOSITOR, "0"), "Error setting {}: {}",
      SDL_HINT_VIDEO_X11_NET_WM_BYPASS_COMPOSITOR, SDL_GetError());
#endif
  TRY(SDL_SetHint(SDL_HINT_SCREENSAVER_INHIBIT_ACTIVITY_NAME, g_config.appName), "Error setting {}: {}",
      SDL_HINT_SCREENSAVER_INHIBIT_ACTIVITY_NAME, SDL_GetError());
  TRY(SDL_SetHint(SDL_HINT_JOYSTICK_HIDAPI_GAMECUBE_RUMBLE_BRAKE, "1"), "Error setting {}: {}",
      SDL_HINT_JOYSTICK_HIDAPI_GAMECUBE_RUMBLE_BRAKE, SDL_GetError());
  // Treat touch and mouse as separate input sources
  TRY(SDL_SetHint(SDL_HINT_TOUCH_MOUSE_EVENTS, "0"), "Error setting {}: {}", SDL_HINT_TOUCH_MOUSE_EVENTS,
      SDL_GetError());
  TRY(SDL_SetHint(SDL_HINT_MOUSE_TOUCH_EVENTS, "0"), "Error setting {}: {}", SDL_HINT_MOUSE_TOUCH_EVENTS,
      SDL_GetError());

  TRY(SDL_DisableScreenSaver(), "Error disabling screensaver: {}", SDL_GetError());
  if (g_config.allowJoystickBackgroundEvents) {
    TRY(SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1"), "Error setting {}: {}",
        SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, SDL_GetError());
  }

  return true;
}

bool initialize_event_watch() {
  TRY(SDL_AddEventWatch(lifecycle_event_watch, nullptr), "Error adding SDL event watch: {}", SDL_GetError());
  return true;
}

void shutdown() {
  SDL_RemoveEventWatch(lifecycle_event_watch, nullptr);
  destroy_window();
  TRY_WARN(SDL_EnableScreenSaver(), "Error enabling screensaver: {}", SDL_GetError());
  SDL_Quit();
}

AuroraWindowSize get_window_size() {
  int width = 0;
  int height = 0;
  int native_fb_w = 0;
  int native_fb_h = 0;
  AURORA_ASSERT(SDL_GetWindowSize(g_window, &width, &height), "Failed to get window size: {}", SDL_GetError());
  AURORA_ASSERT(SDL_GetWindowSizeInPixels(g_window, &native_fb_w, &native_fb_h), "Failed to get window size in pixels: {}",
         SDL_GetError());

  Vec2<int> shown;
  const auto [fb_w, fb_h] = frame_buffer_size(native_fb_w, native_fb_h,
                                              g_frameBufferScale.load(std::memory_order_acquire), shown);

  const float scale = SDL_GetWindowDisplayScale(g_window);
  return {
      .width = static_cast<uint32_t>(width),
      .height = static_cast<uint32_t>(height),
      .fb_width = static_cast<uint32_t>(fb_w),
      .fb_height = static_cast<uint32_t>(fb_h),
      .native_fb_width = static_cast<uint32_t>(native_fb_w),
      .native_fb_height = static_cast<uint32_t>(native_fb_h),
      .scale = scale,
  };
}

SDL_Window* get_sdl_window() { return g_window; }

SDL_Renderer* get_sdl_renderer() { return g_renderer; }

bool is_paused() noexcept {
  if (!is_presentable()) {
    return true;
  }
  const auto flags = SDL_GetWindowFlags(g_window);
  if ((flags & SDL_WINDOW_HIDDEN) != 0u) {
    return !g_config.startHidden;
  }
  // Wait until the window has received focus before respecting pauseOnFocusLost
  if (!g_gotFocus) {
    g_gotFocus = (flags & SDL_WINDOW_INPUT_FOCUS) != 0u;
    return false;
  }
  return g_config.pauseOnFocusLost && ((flags & SDL_WINDOW_INPUT_FOCUS) == 0u || (flags & SDL_WINDOW_MINIMIZED) != 0u);
}

bool is_headless() noexcept { return g_config.startHidden && !g_windowShown.load(std::memory_order_acquire); }

bool is_presentable() noexcept {
  return g_window != nullptr && !g_backgrounded.load(std::memory_order_acquire) &&
         g_surfaceReady.load(std::memory_order_acquire);
}

void set_surface_ready(bool ready) noexcept {
  g_surfaceReady.store(ready, std::memory_order_release);
  time::internal::set_pause_reason(time::internal::PauseReason::Surface, !ready);
}

SurfaceLock::SurfaceLock() noexcept {
#if defined(SDL_PLATFORM_ANDROID)
  Android_LockActivityMutex();
#endif
}

SurfaceLock::~SurfaceLock() {
#if defined(SDL_PLATFORM_ANDROID)
  Android_UnlockActivityMutex();
#endif
}

bool push_custom_event(CustomEvent eventType) {
  SDL_Event event{.type = g_sdlCustomEventsStart + eventType};
  return SDL_PushEvent(&event);
}

void set_title(const char* title) {
  TRY_WARN(SDL_SetWindowTitle(g_window, title), "Failed to set window title: {}", SDL_GetError());
}

void set_fullscreen(bool fullscreen) {
  set_display_mode(fullscreen ? AURORA_DISPLAY_MODE_BORDERLESS : AURORA_DISPLAY_MODE_WINDOWED);
}

bool get_fullscreen() { return (SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN) != 0u; }

void set_display_mode(AuroraDisplayMode mode) {
  if (g_window == nullptr) {
    return;
  }
  if (mode < AURORA_DISPLAY_MODE_WINDOWED || mode > AURORA_DISPLAY_MODE_EXCLUSIVE) {
    Log.warn("Ignoring invalid display mode {}", static_cast<int>(mode));
    return;
  }
  const AuroraDisplayMode currentMode = g_displayMode.load(std::memory_order_acquire);
  // Exclusive mode is re-applied even when already active: the desired refresh
  // rate tracks the frame interpolation target, which can change at runtime.
  if (mode == currentMode && mode != AURORA_DISPLAY_MODE_EXCLUSIVE) {
    return;
  }

  bool success = true;
  if (mode == AURORA_DISPLAY_MODE_WINDOWED) {
    success = SDL_SetWindowFullscreen(g_window, false);
    if (success) {
      success = SDL_SetWindowFullscreenMode(g_window, nullptr);
    }
  } else if (mode == AURORA_DISPLAY_MODE_BORDERLESS) {
    if (SDL_GetWindowFullscreenMode(g_window) != nullptr) {
      success = SDL_SetWindowFullscreen(g_window, false);
    }
    if (success) {
      success = SDL_SetWindowFullscreenMode(g_window, nullptr);
    }
    if (success) {
      success = SDL_SetWindowFullscreen(g_window, true);
    }
  } else {
    const SDL_DisplayID display = SDL_GetDisplayForWindow(g_window);
    const SDL_DisplayMode* desktop = display != 0 ? SDL_GetDesktopDisplayMode(display) : nullptr;
    const uint32_t interpolationFps = aurora_get_frame_interpolation_fps();
    const float targetHz = interpolationFps > 60 ? static_cast<float>(interpolationFps) : 60.0f;
    SDL_DisplayMode closest{};
    if (desktop == nullptr ||
        !SDL_GetClosestFullscreenDisplayMode(display, desktop->w, desktop->h, targetHz, true, &closest)) {
      Log.warn("No exclusive fullscreen mode near {:.0f} Hz is available: {}", targetHz, SDL_GetError());
      return;
    }
    const SDL_DisplayMode* active = SDL_GetWindowFullscreenMode(g_window);
    if (mode == currentMode && active != nullptr && active->w == closest.w && active->h == closest.h &&
        active->refresh_rate == closest.refresh_rate) {
      return;
    }
    if (get_fullscreen() && mode != currentMode) {
      success = SDL_SetWindowFullscreen(g_window, false);
    }
    if (success) {
      success = SDL_SetWindowFullscreenMode(g_window, &closest);
    }
    if (success) {
      success = SDL_SetWindowFullscreen(g_window, true);
    }
    if (success) {
      Log.info("Exclusive fullscreen requested at {}x{} {:.3f} Hz", closest.w, closest.h, closest.refresh_rate);
    }
  }

  if (!success) {
    Log.warn("Failed to change display mode: {}", SDL_GetError());
    return;
  }
  g_displayMode.store(mode, std::memory_order_release);
  g_nativeResizePending.store(true, std::memory_order_release);
  TRY_WARN(push_custom_event(CustomEvent::FutureResize), "Failed to queue fullscreen resize event: {}",
           SDL_GetError());
}

AuroraDisplayMode get_display_mode() { return g_displayMode.load(std::memory_order_acquire); }

uint64_t refresh_period_nanos() noexcept { return g_refreshPeriodNanos.load(std::memory_order_relaxed); }

void set_window_size(uint32_t width, uint32_t height) {
  TRY_WARN(SDL_RestoreWindow(g_window), "Failed to un-maximize window: {}", SDL_GetError());
  TRY_WARN(SDL_SetWindowSize(g_window, width, height), "Failed to set window size: {}", SDL_GetError());
}

void set_window_position(uint32_t x, uint32_t y) {
  TRY_WARN(SDL_SetWindowPosition(g_window, x, y), "Failed to set window position: {}", SDL_GetError());
}

void center_window() {
  TRY_WARN(SDL_SetWindowPosition(g_window, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED),
           "Failed to center window: {}", SDL_GetError());
}

void sync_frame_buffer_size() noexcept {
  if (g_window != nullptr) {
    resize_swapchain();
  }
}

static void push_future_resize_event() {
  TRY_WARN(push_custom_event(CustomEvent::FutureResize), "Failed to push SDL event for future resize: {}",
           SDL_GetError());
}

void request_frame_buffer_resize() {
  if (g_window != nullptr) {
    // Publish the request before waking the SDL loop: the render worker consumes it at an ordered
    // frame boundary, and the main thread must never recreate WebGPU targets mid-frame.
    g_nativeResizePending.store(true, std::memory_order_release);
    push_future_resize_event();
  }
}

void set_frame_buffer_scale(float scale) {
  if (scale < 0.f) {
    scale = 0.f;
  }
  if (g_frameBufferScale.exchange(scale, std::memory_order_acq_rel) == scale) {
    return;
  }
  request_frame_buffer_resize();
}

// The render size follows the shown shape (frame_buffer_size), which the policy setters below
// already cover, so the fit flag itself no longer changes it.
void set_frame_buffer_aspect_fit(bool) {}

void set_force_aspect_16_9(bool force) {
  if (g_forceAspect169.load(std::memory_order_relaxed) == force) {
    return;
  }
  g_forceAspect169.store(force, std::memory_order_release);
  request_frame_buffer_resize();
}

// The shown shape decides the render size (frame_buffer_size), so each change resizes it.
void set_present_surface_fill(bool fill) {
  if (g_presentSurfaceFill.exchange(fill, std::memory_order_acq_rel) == fill) {
    return;
  }
  request_frame_buffer_resize();
}

void lock_present_aspect_ratio(int width, int height) {
  if (width <= 0 || height <= 0) {
    unlock_present_aspect_ratio();
    return;
  }
  if (g_presentAspectWidth.load(std::memory_order_acquire) == width &&
      g_presentAspectHeight.load(std::memory_order_acquire) == height) {
    return;
  }
  g_presentAspectWidth.store(width, std::memory_order_release);
  g_presentAspectHeight.store(height, std::memory_order_release);
  request_frame_buffer_resize();
}

void unlock_present_aspect_ratio() {
  if (g_presentAspectWidth.exchange(0, std::memory_order_acq_rel) == 0 &&
      g_presentAspectHeight.load(std::memory_order_acquire) == 0) {
    return;
  }
  g_presentAspectHeight.store(0, std::memory_order_release);
  request_frame_buffer_resize();
}

void set_dual_canvas(bool on) noexcept {
  if (g_dualCanvas.exchange(on, std::memory_order_acq_rel) == on) {
    return;
  }
  Log.info("Dual display canvas {}", on ? "on (double-wide render: left half here, right half on the mirror)" : "off");
  request_frame_buffer_resize();
}

bool dual_canvas() noexcept { return g_dualCanvas.load(std::memory_order_acquire); }

uint32_t display_count() noexcept {
  int count = 0;
  if (SDL_DisplayID* displays = SDL_GetDisplays(&count)) {
    SDL_free(displays);
  }
  return count > 0 ? static_cast<uint32_t>(count) : 1u;
}

void set_display_copy_source(uint32_t width, uint32_t height) noexcept {
  const uint64_t packed = (static_cast<uint64_t>(width) << 32) | height;
  if (g_displayCopySource.exchange(packed, std::memory_order_acq_rel) == packed) {
    return;
  }
  if (g_frameBufferScale.load(std::memory_order_acquire) <= 0.f) {
    request_frame_buffer_resize();
  }
}

AuroraRenderSize render_size_for_scale(float scale) noexcept {
  AuroraRenderSize result{};
  if (g_window == nullptr) {
    return result;
  }
  int nativeW = 0;
  int nativeH = 0;
  if (!SDL_GetWindowSizeInPixels(g_window, &nativeW, &nativeH)) {
    return result;
  }
  Vec2<int> shown;
  const auto [w, h] = frame_buffer_size(nativeW, nativeH, scale, shown);
  result.width = static_cast<uint32_t>(std::max(w, 0));
  result.height = static_cast<uint32_t>(std::max(h, 0));
#ifdef AURORA_ENABLE_GX
  const auto budgeted = webgpu::fit_render_size_to_budget(result.width, result.height);
  result.width = budgeted.width;
  result.height = budgeted.height;
#endif
  result.shown_width = static_cast<uint32_t>(std::max(shown.x, 0));
  result.shown_height = static_cast<uint32_t>(std::max(shown.y, 0));
  const auto [baseW, baseH] = vi::configured_fb_size();
  const auto [visW, visH] = display_copy_source();
  if (baseW > 0 && baseH > 0 && visW > 0 && visH > 0 && visW <= baseW && visH <= baseH) {
    result.picture_width = static_cast<uint32_t>(std::lround(static_cast<double>(result.width) * visW / baseW));
    result.picture_height = static_cast<uint32_t>(std::lround(static_cast<double>(result.height) * visH / baseH));
  } else {
    result.picture_width = result.width;
    result.picture_height = result.height;
  }
  return result;
}

namespace {
// The runtime's one-display preview of the two-display flow (doc 92): a double-wide frame with no mirror window
// is shown whole, two window-shaped halves side by side, so its picture is twice as wide as the window's.
bool preview_double_wide() noexcept { return dual_canvas() && !mirror::dual_display_requested(); }
} // namespace

bool get_present_aspect_ratio(float& aspect) noexcept {
  if (preview_double_wide()) {
    if (!get_single_present_aspect_ratio(aspect)) {
      return false; // (the viewport then follows the frame's own size, which is already double-wide)
    }
    aspect *= 2.f;
    return true;
  }
  return get_single_present_aspect_ratio(aspect);
}

bool get_single_present_aspect_ratio(float& aspect) noexcept {
  if (g_forceAspect169.load(std::memory_order_acquire)) {
    aspect = 16.f / 9.f;
    return true;
  }
  if (g_presentSurfaceFill.load(std::memory_order_acquire) && g_window != nullptr) {
    // Queried once per presentation snapshot; use the cached native client size
    // instead of re-entering SDL for a value the window procedure already knows.
    uint32_t nativeWidth = 0;
    uint32_t nativeHeight = 0;
    if (query_native_client_size(nativeWidth, nativeHeight) && nativeWidth > 0 && nativeHeight > 0) {
      aspect = static_cast<float>(nativeWidth) / static_cast<float>(nativeHeight);
      return true;
    }
    int width = 0;
    int height = 0;
    if (SDL_GetWindowSizeInPixels(g_window, &width, &height) && width > 0 && height > 0) {
      aspect = static_cast<float>(width) / static_cast<float>(height);
      return true;
    }
  }
  const int lockW = g_presentAspectWidth.load(std::memory_order_acquire);
  const int lockH = g_presentAspectHeight.load(std::memory_order_acquire);
  if (lockW <= 0 || lockH <= 0) {
    aspect = 0.f;
    return false;
  }
  aspect = (static_cast<float>(lockW) / static_cast<float>(lockH)) * vi::present_aspect_correction();
  return aspect > 0.f;
}

void set_background_input(bool value) { SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, value ? "1" : "0"); }

} // namespace aurora::window

#if defined(SDL_PLATFORM_ANDROID)
extern "C" JNIEXPORT void JNICALL Java_dev_encounter_aurora_AuroraSurface_nativeSetSurfaceReady(JNIEnv*, jclass,
                                                                                                jboolean ready) {
  aurora::window::set_surface_ready(ready == JNI_TRUE);
}
#endif
