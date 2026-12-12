#pragma once

#include <aurora/gfx.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <optional>

namespace aurora::gfx::presentation {
// Records a successful surface present. `duplicated` marks a present that repeated the previous
// image instead of showing new motion, `interpolated` one that showed an interpolated slot rather
// than the native frame, and `waitNanos` how long acquiring and presenting the surface blocked.
void record_present(bool duplicated, bool interpolated = false, uint64_t waitNanos = 0, uint64_t deadlineNanos = 0,
                    uint64_t readyNanos = 0, uint64_t wakeNanos = 0, uint64_t presentCallNanos = 0,
                    bool viBlack = false, bool efbFallback = false, uint64_t acquireNanos = 0,
                    uint64_t acquireStartNanos = 0, uint64_t contentNanos = 0) noexcept;
// Black-frame detection (B36): the number the next record_present gives its sample, and the brightness
// (0-255) of that sample's image once its read-back arrives (any thread; ignored if the sample is gone).
uint64_t next_present_number() noexcept;
void set_present_brightness(uint64_t presentNumber, float brightness, const uint8_t* cells96) noexcept;
// Counts an interpolated slot that was dropped instead of presented.
// admitRefused: dropped as surplus to the display rate; otherwise it was already too late to show.
void record_skipped_slot(bool admitRefused) noexcept;
uint32_t copy_present_history(AuroraPresentSample* samples, uint32_t capacity) noexcept;
AuroraPresentTiming snapshot_timing() noexcept;

struct Schedule {
  uint64_t baseNanos = 0;
  uint64_t intervalNanos = 0;
};
// Schedule set by the producer for the frame currently being ended.
Schedule present_schedule() noexcept;

// A frame presented without interpolated slots goes out at a steady offset after the retrace that
// started it instead of the moment it is ready, so production-time variance does not become present
// jitter. The offset follows the slowest recent ready time. Render worker only; 0 means present
// immediately.
uint64_t native_present_deadline(const Schedule& schedule) noexcept;
// Reports when a slotless native frame was ready to present (all GPU work submitted).
void report_native_ready(const Schedule& schedule, uint64_t readyNanos) noexcept;
bool producer_paced() noexcept;

// Paces presents in blocking present modes to the display refresh so surplus frames are dropped
// instead of stalling the producer. Render worker only.
bool admit_display_present(uint64_t atNanos) noexcept;
// Reports how long acquiring and presenting the surface blocked.
void report_display_present_wait(uint64_t waitNanos) noexcept;
// The display's vblank grid: the last vblank and the refresh period, on the now_nanos() clock.
struct VBlankGrid {
  uint64_t vblankNanos = 0;
  uint64_t periodNanos = 0;
  // The first vblank strictly after `atNanos`.
  uint64_t first_after(uint64_t atNanos) const noexcept;
};
// The window's display vblank grid where the platform reports one (Windows: DWM, primary display).
std::optional<VBlankGrid> display_vblank_grid() noexcept;
// display_vblank_grid() filtered against single off-phase reports (render worker only).
std::optional<VBlankGrid> tracked_vblank_grid() noexcept;
// Makes the vblank pacer start over (pacing switched, surface configured or released).
void reset_vblank_pacing() noexcept;
// Whether presents are paced against the display's vblanks (aurora_set_vblank_paced_presents).
bool vblank_paced_presents() noexcept;
// How long before a vblank the compositor takes the image it shows at that vblank.
uint64_t vblank_latch_lead(uint64_t periodNanos) noexcept;
// The vblank the last presented image is shown at (0 before the first vblank-paced present).
uint64_t last_shown_vblank() noexcept;
// Records a vblank-paced present by when Present was called, which decides the vblank it shows at.
void note_vblank_present(const VBlankGrid& grid, uint64_t presentCallNanos) noexcept;
// Whether the display refreshes fast enough to show frames between native frames `intervalNanos` apart.
bool display_shows_interpolation(uint64_t intervalNanos) noexcept;
// The display's exact refresh rate from the desktop compositor (Windows: DwmGetCompositionTimingInfo's
// rational rate, e.g. 239.958 Hz where the display settings round to 239), or 0 when unknown.
double display_refresh_hz() noexcept;

// steady_clock time in nanoseconds, the clock present schedules are expressed in.
uint64_t now_nanos() noexcept;
// Glitch recorder (B36): one line in aurora's graphics event ring (aurora_get_gfx_events). Any thread.
void note_gfx_event(const std::string& text) noexcept;
// Render worker, after each successful present: keeps AuroraStats::presentedFrameCount / interpolatedFrameCount
// at the presents of the last second (they were never filled; the F10 overlay counted on its own).
void note_present_for_stats(bool interpolated) noexcept;
uint32_t copy_gfx_events(AuroraGfxEvent* events, uint32_t capacity) noexcept;
// Reads the GPU's memory budget and use into AuroraStats (Windows: DXGI); logs crossing 90% of a budget.
void poll_video_memory() noexcept;
// Blocks until `deadlineNanos` with sub-millisecond precision; 0 returns immediately.
void wait_until(uint64_t deadlineNanos) noexcept;

// Guest-RAM write generation for a host range, or AURORA_GUEST_WRITE_UNTRACKED.
uint64_t guest_write_generation(const void* hostPtr, size_t size) noexcept;
// Reports a write Aurora made to guest RAM.
void notify_guest_write(const void* hostPtr, size_t size) noexcept;
} // namespace aurora::gfx::presentation
