#pragma once

#include <aurora/aurora.h>
#include <aurora/event.h>

struct SDL_Window;
struct SDL_Renderer;

namespace aurora::window {

enum class CustomEvent {
  FutureResize,
  RefreshSurface,
  End,
};
static Uint32 operator+(Uint32 lhs, CustomEvent rhs) { return lhs + static_cast<Uint32>(rhs); }

// On Android in particular, we need to hold a mutex around critical areas like surface creation
// and presentation, so that the SDLActivity doesn't destroy the surface out from underneath us.
class SurfaceLock {
public:
  SurfaceLock() noexcept;
  ~SurfaceLock();

  SurfaceLock(const SurfaceLock&) = delete;
  SurfaceLock& operator=(const SurfaceLock&) = delete;
};

bool initialize();
bool initialize_event_watch();
bool push_custom_event(CustomEvent eventType);
void shutdown();
bool create_window(AuroraBackend backend);
bool create_renderer();
void destroy_window();
void show_window();
AuroraWindowSize get_window_size();
const AuroraEvent* poll_events();
// AURORA_PUMP_PROFILE (window.cpp): the last poll_events' parts, in ms.
bool pump_profile();
extern double g_pumpJoysticksMs;
extern double g_pumpMessagesMs;
extern double g_pumpEventsMs;
extern unsigned g_pumpSlowestMessage; // Windows message id (0: none, or not Windows)
extern double g_pumpSlowestMessageMs;
extern unsigned g_pumpMessageCount;
extern unsigned g_pumpMouseEvents; // mouse motion events handled in the last poll_events
extern double g_pumpCursorMs;      // input reconcile + cursor + mouse pointer updates
// Time in the game window's procedure during the pump, sent messages included (Windows).
extern double g_pumpWndProcMs;
extern unsigned g_pumpWndProcCount;
extern unsigned g_pumpWndProcSlowest;
extern double g_pumpWndProcSlowestMs;
SDL_Window* get_sdl_window();
SDL_Renderer* get_sdl_renderer();
bool is_paused() noexcept;
bool is_presentable() noexcept;
void set_surface_ready(bool ready) noexcept;
void set_title(const char* title);
void set_fullscreen(bool fullscreen);
bool get_fullscreen();
void set_display_mode(AuroraDisplayMode mode);
AuroraDisplayMode get_display_mode();
// Refresh period of the display showing the window, or 0 when unknown.
uint64_t refresh_period_nanos() noexcept;
// Whether the window is on the primary display (Windows; false where unknown or unsupported).
bool on_primary_display() noexcept;
void set_window_size(uint32_t width, uint32_t height);
void set_window_position(uint32_t x, uint32_t y);
void center_window();
void request_frame_buffer_resize();
// Applies swapchain resizes and surface refreshes queued by window events. GX producer, frame begin.
void apply_pending_surface_changes() noexcept;
void set_frame_buffer_scale(float scale);
void set_frame_buffer_aspect_fit(bool fit);
void set_force_aspect_16_9(bool force);
void set_present_surface_fill(bool fill);
void lock_present_aspect_ratio(int width, int height);
void unlock_present_aspect_ratio();
bool get_present_aspect_ratio(float& aspect) noexcept;
// The aspect for one window-shaped picture (get_present_aspect_ratio doubles it for the doc 92 preview).
bool get_single_present_aspect_ratio(float& aspect) noexcept;
AuroraRenderSize render_size_for_scale(float scale) noexcept;
// Logical (640x528-space) size of the area the game's display copy takes; Auto resolution uses it.
void set_display_copy_source(uint32_t width, uint32_t height) noexcept;
// Dual display (doc 91): a double-wide render, left half for this window, right half for the mirror window.
// Any thread; takes effect at the next frame boundary (frame buffer resize).
void set_dual_canvas(bool on) noexcept;
bool dual_canvas() noexcept;
// The half of it the player window shows with no mirror window for the other (AuroraSetShownCanvasHalf), or -1.
void set_shown_canvas_half(int half) noexcept;
int shown_canvas_half() noexcept;
// The number of displays connected now (SDL_GetDisplays), at least 1.
uint32_t display_count() noexcept;
void set_background_input(bool value);
}; // namespace aurora::window
