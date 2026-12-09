#pragma once

#include "types.hpp"

namespace aurora::gfx::clear {
struct PipelineConfig;
} // namespace aurora::gfx::clear

namespace aurora::gx {
struct PipelineConfig;
} // namespace aurora::gx

namespace aurora::rmlui {
struct PipelineConfig;
} // namespace aurora::rmlui

namespace aurora::gfx {

enum class ShaderType : uint8_t {
  Clear = 0,
  GX = 1,
  Rml = 2,
};

struct CompiledPipeline {
  wgpu::RenderPipeline main;
  wgpu::RenderPipeline prepass;

  [[nodiscard]] uint32_t pipeline_count() const {
    return static_cast<uint32_t>(static_cast<bool>(main)) + static_cast<uint32_t>(static_cast<bool>(prepass));
  }
};

void initialize_pipeline_cache();
void shutdown_pipeline_cache();
void begin_pipeline_frame();
void end_pipeline_frame();
void rebuild_pipeline_cache();
// Any thread: queue the warm-up again at the next begin_pipeline_frame (a setting that changes the
// pipeline configs the game's draws look up, like per-pixel lighting, changed).
void request_pipeline_rewarm() noexcept;

PipelineRef find_pipeline(const gx::PipelineConfig& config, const RenderTargetLayout& layout, bool blocking = false);
// The same call, also reporting whether it found the pipeline compiled. From then on a repeat with
// the same arguments only returns the same ref (its config is recorded and persisted), for as long
// as pipeline_cache_generation() stays the same and the frame counter does not go back; a caller
// may then keep the ref and skip the call.
PipelineRef find_pipeline(const gx::PipelineConfig& config, const RenderTargetLayout& layout, bool blocking,
                          bool& settled);
// Changes whenever the cache forgets pipelines.
uint32_t pipeline_cache_generation() noexcept;
PipelineRef find_pipeline(const clear::PipelineConfig& config, const RenderTargetLayout& layout, bool blocking = false);
PipelineRef find_pipeline(const rmlui::PipelineConfig& config);

bool get_pipeline(PipelineRef ref, CompiledPipeline& pipeline);
uint32_t skipped_draw_count();

// While alive, get_pipeline on this thread waits for pending pipelines instead of skipping the draw.
struct RequireReadyPipelinesScope {
  explicit RequireReadyPipelinesScope(bool enabled) noexcept;
  ~RequireReadyPipelinesScope() noexcept;
  RequireReadyPipelinesScope(const RequireReadyPipelinesScope&) = delete;
  RequireReadyPipelinesScope& operator=(const RequireReadyPipelinesScope&) = delete;

private:
  bool m_previous;
};

} // namespace aurora::gfx
