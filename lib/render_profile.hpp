#pragma once
// AURORA_RENDER_PROFILE (off by default): where the render side spends a frame.
//   1  exclusive time by category on the two render-side threads (the FIFO processor and the render
//      worker) and per-frame counters, logged every 600 frames ("render profile: ...").
//   2  1, plus how much of the frame's vertex-array and vertex-stream bytes repeat inside one frame
//      (the same model data staged once per screen): every staged range is hashed, which costs time
//      of its own (counted apart as "profile's own hashing").
// A scope costs two timestamp reads; with the switch off it is one predictable branch. A category is
// written by one thread only, so the counters are plain relaxed loads and stores.
// Written for docs/8-player/58-render-side-profile.md (WiiCompiled 8-player fork).
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

namespace aurora::rprof {
enum Cat : uint8_t {
  // FIFO processor thread
  FifoWait,       // nothing published
  Decode,         // command decode and register state (BP/XF/CP writes), everything not below
  VertexCopy,     // raw vertex bytes of a draw into the staging buffer
  IndexBuild,     // index buffers for strips, fans and quads (per merged primitive: sampled)
  IndexOnce,      // AURORA_INDEX_ONCE: the open draw's indices built and staged in one piece (timed in full)
  ArrayUpload,    // indexed vertex arrays into the storage buffer
  TargetLayout,   // gfx::get_render_target_layout() per draw
  Pipeline,       // pipeline config build, front table, find_pipeline, shader info
  Textures,       // resolve_sampled_textures: texture cache lookups, hashing, uploads
  BindGroups,     // build_bind_groups: bind group and sampler lookups and creation
  Uniform,        // uniform block build and staging
  DrawRecord,     // the rest of recording a draw (immediates, fog, push_draw_command)
  ProfHash,       // mode 2: the profile's own hashing
  // render worker thread
  RwWait,         // queue empty
  RwBegin,        // begin-frame items
  RwEncode,       // encode-pass items: recorded draws replayed into Dawn's pass encoders
  RwEnd,          // end-frame items outside the three below
  RwSubmit,       // CommandEncoder::Finish and Queue::Submit
  RwPresentWait,  // waiting for the present time
  RwPresent,      // Surface::Present
  RwOther,        // sync and other items
  CatCount
};
enum Ctr : uint8_t {
  Frames, Prims, Draws, MergedPrims, VertexBytes, IndexBytes, ArrayPushes, ArrayBytes, PipeValid, PipeReused, PipeLookups,
  BindRebuilds, UniformBuilds, UniformBytes, EncodeItems,
  DupArrayPushes, DupArrayBytes, DupStreamDraws, DupStreamBytes, // mode 2: repeats of content already staged this frame
  PrevArrayPushes, PrevArrayBytes, PrevStreamDraws, PrevStreamBytes, // mode 2: content also staged in the frame before
  StreamDraws, // mode 2: draws whose vertex stream was hashed (the base of the two stream rows)
  BpWrites, CpWrites, XfLoads, XfWords, FifoBytes,
  CtrCount
};

// Read on first use, like aurora's other switches (function-local statics).
inline int mode() noexcept {
  static const int sMode = [] {
    const char* v = std::getenv("AURORA_RENDER_PROFILE");
    return v == nullptr || *v == 0 ? 0 : std::atoi(v);
  }();
  return sMode;
}
inline bool on() noexcept {
  const int m = mode();
  return m == 1 || m == 2;
}
// 3: only the FIFO processor's busy time per frame (two timestamp reads per processed batch), logged every
// 600 frames as median, 99th percentile and maximum. Modes 1 and 2 log it too.
inline bool frame_times() noexcept { return mode() != 0; }
inline std::array<std::atomic<uint64_t>, CatCount> g_ticks{};
inline std::array<std::atomic<uint64_t>, CtrCount> g_ctr{};
inline thread_local uint8_t t_cur = CatCount; // CatCount: this thread is not tracked yet
inline thread_local uint64_t t_last = 0;

inline uint64_t ticks() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  return __rdtsc();
#else
  return 0;
#endif
}
inline void switch_to(uint8_t cat) noexcept {
  const uint64_t now = ticks();
  if (t_cur < CatCount) {
    auto& slot = g_ticks[t_cur];
    slot.store(slot.load(std::memory_order_relaxed) + (now - t_last), std::memory_order_relaxed);
  }
  t_cur = cat;
  t_last = now;
}
// The thread's base category (what it is doing when no scope is open).
inline void thread_base(Cat cat) noexcept {
  if (on()) switch_to(cat);
}
struct Scope {
  uint8_t prev;
  explicit Scope(Cat cat) noexcept : prev(t_cur) {
    if (on()) switch_to(cat);
  }
  ~Scope() {
    if (on()) switch_to(prev);
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
};
inline void count(Ctr ctr, uint64_t n = 1) noexcept {
  if (on()) {
    auto& slot = g_ctr[ctr];
    slot.store(slot.load(std::memory_order_relaxed) + n, std::memory_order_relaxed);
  }
}
// A scope that only times one in kPrimSample of its uses (the per-primitive path runs 80,000 times a
// frame; timing each would be a tenth of the thread). The report scales those categories up and takes the
// untimed share out of the enclosing one.
inline constexpr uint32_t kPrimSample = 16;
inline thread_local uint32_t t_primTick = 0;
inline bool sample_prim() noexcept { return on() && (++t_primTick % kPrimSample) == 0; }
struct ScopeIf {
  uint8_t prev;
  bool timed;
  ScopeIf(Cat cat, bool timed) noexcept : prev(t_cur), timed(timed) {
    if (timed) switch_to(cat);
  }
  ~ScopeIf() {
    if (timed) switch_to(prev);
  }
  ScopeIf(const ScopeIf&) = delete;
  ScopeIf& operator=(const ScopeIf&) = delete;
};
// Mode 2, FIFO processor thread: notes one staged range's content (the bytes of an array, or a draw's
// vertex stream by its running hash). Bit 0: the same content was already staged this frame; bit 1: it was
// staged in the frame before. (Defined in gx/command_processor.cpp.)
unsigned note_content(uint64_t hash, bool array) noexcept;
uint64_t hash_bytes(const uint8_t* data, size_t size, uint64_t seed) noexcept;
// A draw's vertex stream: started by its first primitive, extended by each merged one, noted when the
// next draw starts.
void stream_begin(const uint8_t* data, size_t size) noexcept;
void stream_extend(const uint8_t* data, size_t size) noexcept;
// Render worker, once per end-frame item: logs the window when it is full (gfx/render_worker.cpp).
void frame_done() noexcept;
} // namespace aurora::rprof
