#ifndef AURORA_GFX_H
#define AURORA_GFX_H

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>

extern "C" {
#else
#include "stddef.h"
#include "stdint.h"
#endif

#if !defined(NDEBUG) && !defined(AURORA_GFX_DEBUG_GROUPS)
#define AURORA_GFX_DEBUG_GROUPS
#endif

void push_debug_group(const char* label);
void pop_debug_group();

typedef struct {
  uint32_t queuedPipelines;
  uint32_t createdPipelines;
  uint32_t drawCallCount;
  uint32_t mergedDrawCallCount;
  uint32_t lastVertSize;
  uint32_t lastUniformSize;
  uint32_t lastIndexSize;
  uint32_t lastStorageSize;
  uint32_t lastTextureUploadSize;
  uint32_t presentedFrameCount;
  uint32_t interpolatedFrameCount;
} AuroraStats;

typedef struct {
  uint64_t totalPresentCount;
  uint32_t sampleCount;
  double framesPerSecond;
  double averageFrameTimeMs;
  double p95FrameTimeMs;
  double jitterMs;
  // framesPerSecond with duplicated presentation slots scaled out: the rate of frames that
  // carried new motion.
  double effectiveFramesPerSecond;
} AuroraPresentTiming;

typedef struct {
  // steady_clock time of the present, in nanoseconds.
  uint64_t presentedAtNanos;
  // Time since the previous present.
  float intervalMs;
  // How long acquiring and presenting the surface blocked (display queue full or GPU behind).
  float waitMs;
  // Present time minus its scheduled deadline (0 when it had none); positive means late.
  float lateMs;
  // Deadline minus the time all its GPU work was submitted; negative means it was ready too late.
  float slackMs;
  // How far past the deadline the pacing wait woke up.
  float wakeLateMs;
  // Showed an interpolated slot rather than the native frame.
  uint8_t interpolated;
  uint8_t duplicated;
  // Of waitMs, how long acquiring the surface texture blocked.
  float acquireMs;
  // When the Present call was made (steady clock, 0 if unknown).
  uint64_t presentCallNanos;
  // When acquiring the surface texture started (steady clock, 0 if unknown).
  uint64_t acquireStartNanos;
  // The time the shown image depicts: its slot's deadline on the retrace grid (0 if unpaced).
  uint64_t contentNanos;
} AuroraPresentSample;

const AuroraStats* aurora_get_stats();
float aurora_get_fps();
void aurora_get_present_timing(AuroraPresentTiming* timing);
// Copies up to `capacity` of the most recent presents, oldest first; returns how many were copied.
uint32_t aurora_get_present_history(AuroraPresentSample* samples, uint32_t capacity);
// Interpolated slots dropped (late or refused by the display pacer) since startup.
uint64_t aurora_get_skipped_interpolation_slots();
// Of those, the slots dropped as surplus to the display rate, and those dropped as too late.
uint64_t aurora_get_admit_refused_interpolation_slots();
uint64_t aurora_get_late_interpolation_slots();
// A vblank time (may lie ahead) and the refresh period of the window's display, steady clock ns, as
// reported right now. False where there is no report.
bool aurora_get_display_vblank(uint64_t* vblankNanos, uint64_t* periodNanos);
// With vsync and frame interpolation, time each present against the display's vblanks instead of
// the retrace grid (Windows only; elsewhere this has no effect). Off by default.
void aurora_set_vblank_paced_presents(bool enabled);

// Interpolation health: the per-frame fields describe the last frame, the counters accumulate
// since it was configured.
typedef struct {
  uint32_t targetFps;
  uint32_t targetSamples;
  uint32_t activeSamples;
  uint32_t candidates;
  uint32_t matchable;
  uint32_t matches;
  // Matched transforms the motion gate rejected; their draws repeat the end pose in every slot.
  uint32_t frozen;
  // Of those: moved past the teleport distance even after removing camera rotation, or turned more
  // than 90 degrees in one frame. The rest had malformed matrices (non-finite, or collapsed to a point).
  uint32_t frozenMoved;
  uint32_t frozenTurned;
  // Matched transforms interpolated along the camera-rotation arc.
  uint32_t rotationCompensated;
  uint32_t eligible;
  uint32_t replaySafe;
  uint64_t framesSealed;
  uint64_t framesLowMatch;
  uint64_t framesReplayUnsafe;
  uint64_t slotReductions;
  uint64_t lateSealDrops;
} AuroraFrameInterpolationDiagnostics;

void aurora_get_frame_interpolation_diagnostics(AuroraFrameInterpolationDiagnostics* diagnostics);

// Generates transform-interpolated perspective frames between consecutive 60 Hz logical frames.
// Supported targets are 0 (off), 120, 180, 240, 300 and 360. Guest simulation and VI timing are unchanged.
void aurora_set_frame_interpolation_fps(uint32_t targetFps);
uint32_t aurora_get_frame_interpolation_fps();
// The number of screens the game's next frames draw (a race's split screen). Call while the race loads: the
// per-frame uniform staging is sized for it and the interpolation rate before the next frame begins, so the
// race itself never stalls to grow it. 1 screen, or no interpolation, keeps the 24 MiB start.
void aurora_set_view_count(uint32_t views);
// The guest's frame rate: 60 (default) or 30. At 30, a target of 60 inserts one frame between
// consecutive guest frames, 120 three. A target of 60 does nothing while the source is 60.
void aurora_set_frame_interpolation_source_fps(uint32_t sourceFps);

// When enabled, draws whose pipeline is still compiling are skipped instead of stalling.
void aurora_set_skip_unready_pipelines(bool enabled);
bool aurora_get_skip_unready_pipelines();
// Whether small color copies that recur every frame (menu model pictures) wait for compiling
// pipelines like one-off bakes do (default true). With false they skip like the main view, so a
// new model can be missing for a few frames instead of stalling the frame; a copy's first frames
// still wait. The game turns it off in menus (pipeline_popin_log.cpp).
void aurora_set_small_copies_wait_for_pipelines(bool enabled);
// Gives every mipmapped texture the configured anisotropy (16x), not only those the game asks it
// for, like Dolphin's forced anisotropic filtering. AURORA_FORCE_ANISO=1 turns it on too.
void aurora_set_force_texture_anisotropy(bool enabled);
// Evaluates the game's lighting (same lights and colours) per pixel instead of per vertex on lit models.
// AURORA_PER_PIXEL_LIGHTING=1 too. A change during play applies from the next frame and re-queues the
// pipeline warm-up (aurora_get_queued_pipeline_count), which the caller may wait for.
void aurora_set_per_pixel_lighting(bool enabled);
// MSAA samples of the game's frame buffer (1 = off, 2, 4, 8), changed during play: applied at the next
// frame begin (render targets recreated, pipeline warm-up re-queued for the new sample count).
void aurora_set_msaa(uint32_t samples);
// The MSAA samples in use, or the pending ones after aurora_set_msaa.
uint32_t aurora_get_msaa();
// Softer shadow edges (doc 55): the game's shadow mask copy is blurred by this radius in Wii pixels
// (scaled with the internal resolution); 0 = off. AURORA_SHADOW_SOFT=<radius> too.
void aurora_set_shadow_soft_edges(float wiiPixels);
// Shadows fade where they fall on steep surfaces (walls), rebuilt from the depth (doc 55).
void aurora_set_shadow_wall_fade(bool enabled);
// Bloom (doc 57): soft-knee threshold in linear light instead of the game's hard one (AURORA_BLOOM_SOFT=1 too).
void aurora_set_bloom_soft_threshold(bool enabled);
// Bloom (doc 57): a multi-step blur in linear light sized to each screen (AURORA_BLOOM_MODERN=1 too).
void aurora_set_bloom_modern_blur(bool enabled);
// Whether the runtime should mark the game's shadow volumes (AuroraMarkShadowVolumes): any shadow setting on.
bool aurora_shadow_markers_wanted();
// Total draws dropped so far because their pipeline was still compiling.
uint32_t aurora_get_skipped_draw_count();
uint32_t aurora_get_queued_pipeline_count();

// Controls whether display copies bypass the vertical copy filter.
void aurora_set_disable_copy_filter(bool disabled);
bool aurora_get_disable_copy_filter();

// Guest-RAM write tracking. `generation` changes whenever guest RAM covering a host range was
// written (or returns AURORA_GUEST_WRITE_UNTRACKED); `notify` reports writes aurora made itself.
#define AURORA_GUEST_WRITE_UNTRACKED UINT64_MAX
typedef uint64_t (*AuroraGuestWriteGenerationCallback)(const void* hostPtr, size_t size);
typedef void (*AuroraGuestWriteNotifyCallback)(const void* hostPtr, size_t size);
void aurora_set_guest_write_hooks(AuroraGuestWriteGenerationCallback generation,
                                  AuroraGuestWriteNotifyCallback notify);

void aurora_enable_vsync(bool enabled);

#ifdef __cplusplus
}
#endif

#endif
