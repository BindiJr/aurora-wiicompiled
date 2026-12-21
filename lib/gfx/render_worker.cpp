#include "../render_profile.hpp"
#include "render_worker.hpp"

#include "../internal.hpp"
#include "../thread.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>

#include <tracy/Tracy.hpp>
#include <fmt/format.h>

#include <array>
#include <cstdio>
#include <string>

namespace aurora::gfx::render_worker {
namespace {
constexpr size_t QueueCapacity = 256;
constexpr auto IdlePumpInterval = std::chrono::milliseconds{1};

BoundedQueue g_queue{QueueCapacity};
thread::Thread g_thread;
std::atomic_bool g_running = false;
std::atomic_size_t g_pendingItems = 0;
std::thread::id g_workerThreadId;
std::atomic<ProducerWaitCallback> g_producerWaitCallback = nullptr;
// Time spent running queue items (WiiCompiled MKW_PERF_STATS=2).
std::atomic_uint64_t g_busyNs = 0;

void complete_sync(const std::shared_ptr<SyncState>& sync) {
  if (!sync) {
    return;
  }
  ZoneScoped;
  {
    std::lock_guard lock{sync->mutex};
    sync->complete = true;
  }
  sync->cv.notify_all();
}

void worker_main(std::stop_token token) {
  g_workerThreadId = std::this_thread::get_id();
  rprof::thread_base(rprof::RwWait);

  while (true) {
    bool closed = false;
    auto item = g_queue.pop_for(IdlePumpInterval, closed);
    if (!item) {
      if (closed || token.stop_requested()) {
        break;
      }
      continue;
    }

    const auto busyStart = std::chrono::steady_clock::now();
    {
      rprof::Scope profile{item->type == ItemType::BeginFrame   ? rprof::RwBegin
                           : item->type == ItemType::EncodePass ? rprof::RwEncode
                           : item->type == ItemType::EndFrame   ? rprof::RwEnd
                                                                : rprof::RwOther};
      if (item->work) {
        ZoneScopedN("QueueItem work");
        item->work();
      }
      complete_sync(item->sync);
    }
    g_busyNs.fetch_add(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - busyStart).count(),
        std::memory_order_relaxed);
    g_pendingItems.fetch_sub(1, std::memory_order_acq_rel);
    if (item->type == ItemType::Shutdown) {
      break;
    }
  }

  g_workerThreadId = {};
}

void enqueue(QueueItem item) {
  ZoneScoped;
  if (is_worker_thread()) {
    if (item.work) {
      item.work();
    }
    complete_sync(item.sync);
    return;
  }

  if (!g_running.load(std::memory_order_acquire)) {
    if (item.work) {
      item.work();
    }
    complete_sync(item.sync);
    return;
  }

  g_pendingItems.fetch_add(1, std::memory_order_acq_rel);
  if (!g_queue.push(std::move(item))) {
    g_pendingItems.fetch_sub(1, std::memory_order_acq_rel);
  }
}
} // namespace

BoundedQueue::BoundedQueue(size_t capacity) : m_items(capacity) {}

bool BoundedQueue::push(QueueItem item) {
  ZoneScoped;
  std::unique_lock lock{m_mutex};
  wait_servicing(m_notFull, lock, [&] { return m_closed || m_size < m_items.size(); });
  if (m_closed) {
    return false;
  }
  m_items[(m_head + m_size) % m_items.size()] = std::move(item);
  ++m_size;
  lock.unlock();
  m_notEmpty.notify_one();
  return true;
}

std::optional<QueueItem> BoundedQueue::pop_for(std::chrono::milliseconds timeout, bool& closed) {
  std::unique_lock lock{m_mutex};
  thread::wait_for(m_notEmpty, lock, timeout, [&] { return m_closed || m_size != 0; });
  closed = m_closed && m_size == 0;
  if (m_size == 0) {
    return std::nullopt;
  }
  auto item = std::move(m_items[m_head]);
  m_head = (m_head + 1) % m_items.size();
  --m_size;
  lock.unlock();
  m_notFull.notify_one();
  return item;
}

void BoundedQueue::close() {
  {
    std::lock_guard lock{m_mutex};
    m_closed = true;
  }
  m_notEmpty.notify_all();
  m_notFull.notify_all();
}

void BoundedQueue::reset() {
  {
    std::lock_guard lock{m_mutex};
    for (auto& item : m_items) {
      item = {};
    }
    m_head = 0;
    m_size = 0;
    m_closed = false;
  }
  m_notFull.notify_all();
}

size_t BoundedQueue::size() const {
  std::lock_guard lock{m_mutex};
  return m_size;
}

FrameSlotPool::FrameSlotPool(size_t slotCount) : m_freeSlots(slotCount, true) {}

size_t FrameSlotPool::acquire() {
  std::unique_lock lock{m_mutex};
  wait_servicing(m_cv, lock, [&] {
    for (const bool free : m_freeSlots) {
      if (free) {
        return true;
      }
    }
    return false;
  });
  for (size_t i = 0; i < m_freeSlots.size(); ++i) {
    if (m_freeSlots[i]) {
      m_freeSlots[i] = false;
      return i;
    }
  }
  return 0;
}

std::optional<size_t> FrameSlotPool::try_acquire() {
  std::lock_guard lock{m_mutex};
  for (size_t i = 0; i < m_freeSlots.size(); ++i) {
    if (m_freeSlots[i]) {
      m_freeSlots[i] = false;
      return i;
    }
  }
  return std::nullopt;
}

void FrameSlotPool::release(size_t slot) {
  {
    std::lock_guard lock{m_mutex};
    if (slot < m_freeSlots.size()) {
      m_freeSlots[slot] = true;
    }
  }
  m_cv.notify_one();
}

void FrameSlotPool::reset() {
  {
    std::lock_guard lock{m_mutex};
    std::fill(m_freeSlots.begin(), m_freeSlots.end(), true);
  }
  m_cv.notify_all();
}

size_t FrameSlotPool::free_count() const {
  std::lock_guard lock{m_mutex};
  return static_cast<size_t>(std::ranges::count(m_freeSlots, true));
}

void initialize() {
  if (g_running.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  g_queue.reset();
  g_pendingItems.store(0, std::memory_order_release);
  g_thread = thread::Thread{{
                                .name = "Aurora render worker",
                                .affinity = thread::Affinity::SharedCache,
                            },
                            worker_main};
}

void shutdown() {
  if (!g_running.load(std::memory_order_acquire)) {
    return;
  }
  enqueue({
      .type = ItemType::Shutdown,
  });
  if (g_thread.joinable()) {
    g_thread.join();
  }
  g_running.store(false, std::memory_order_release);
  g_queue.close();
  g_queue.reset();
  g_pendingItems.store(0, std::memory_order_release);
}

void enqueue_begin_frame(uint64_t frameId, WorkCallback work) {
  enqueue({
      .type = ItemType::BeginFrame,
      .frameId = frameId,
      .work = std::move(work),
  });
}

void enqueue_encode_pass(uint64_t frameId, uint32_t passIndex, WorkCallback work) {
  enqueue({
      .type = ItemType::EncodePass,
      .frameId = frameId,
      .passIndex = passIndex,
      .work = std::move(work),
  });
}

void enqueue_end_frame(uint64_t frameId, WorkCallback work) {
  enqueue({
      .type = ItemType::EndFrame,
      .frameId = frameId,
      .work = std::move(work),
  });
}

void enqueue_work(WorkCallback work) {
  enqueue({
      .type = ItemType::Sync,
      .work = std::move(work),
  });
}

void synchronize() {
  if (is_worker_thread()) {
    return;
  }

  ZoneScoped;
  auto sync = std::make_shared<SyncState>();
  enqueue({
      .type = ItemType::Sync,
      .sync = sync,
  });
  std::unique_lock lock{sync->mutex};
  wait_servicing(sync->cv, lock, [&] { return sync->complete; });
}

bool synchronize_for(std::chrono::microseconds timeout) {
  if (is_worker_thread()) {
    return true;
  }

  ZoneScoped;
  auto sync = std::make_shared<SyncState>();
  enqueue({
      .type = ItemType::Sync,
      .sync = sync,
  });
  std::unique_lock lock{sync->mutex};
  return thread::wait_for(sync->cv, lock, timeout, [&] { return sync->complete; });
}

bool is_worker_thread() noexcept { return g_workerThreadId == std::this_thread::get_id(); }

bool is_idle() noexcept { return g_pendingItems.load(std::memory_order_acquire) == 0; }

void set_producer_wait_callback(ProducerWaitCallback callback) noexcept {
  g_producerWaitCallback.store(callback, std::memory_order_release);
}

ProducerWaitCallback producer_wait_callback() noexcept {
  return g_producerWaitCallback.load(std::memory_order_acquire);
}

void service_producer_wait() noexcept {
  if (is_worker_thread()) {
    return;
  }
  if (const auto callback = producer_wait_callback()) {
    callback();
  }
}

} // namespace aurora::gfx::render_worker

// Total time the render worker has spent running queue items, for per-thread profiling.
extern "C" uint64_t aurora_get_render_worker_busy_ns() {
  return aurora::gfx::render_worker::g_busyNs.load(std::memory_order_relaxed);
}


// AURORA_RENDER_PROFILE: one log block per 600 frames (render_profile.hpp).
void aurora::rprof::frame_done() noexcept {
  if (!on()) {
    return;
  }
  count(Frames);
  static constexpr uint64_t kWindow = 600;
  static constexpr Module ProfLog{"aurora::rprof"};
  static uint64_t sFrames = 0;
  if (sFrames == 0) {
    ProfLog.info("render profile: on (AURORA_RENDER_PROFILE={}), a report every {} frames", mode(), kWindow);
  }
  static std::array<uint64_t, CatCount> sTicks{};
  static std::array<uint64_t, CtrCount> sCtr{};
  static uint64_t sTickStart = ticks();
  static auto sTimeStart = std::chrono::steady_clock::now();
  if (++sFrames % kWindow != 0) {
    return;
  }
  const uint64_t tickNow = ticks();
  const auto timeNow = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(timeNow - sTimeStart).count();
  const double msPerTick = tickNow != sTickStart ? ms / static_cast<double>(tickNow - sTickStart) : 0.0;
  static constexpr const char* kCat[CatCount] = {
      "fifo wait",   "decode+registers", "vertex copy", "index build", "index once", "array upload", "target layout", "pipeline",
      "textures",    "bind groups",      "uniform",     "draw record", "profile hashing", "rw wait",    "rw begin",
      "rw encode",   "rw end",           "rw submit",   "rw present wait", "rw present", "rw other"};
  static constexpr const char* kCtr[CtrCount] = {
      "frames", "prims", "draws", "merged prims", "vertex bytes", "index bytes", "array pushes", "array bytes",
      "pipeline valid", "pipeline reused", "pipeline lookups", "bind rebuilds", "uniform builds", "uniform bytes",
      "encode items", "dup array pushes", "dup array bytes", "dup stream draws", "dup stream bytes",
      "prev-frame array pushes", "prev-frame array bytes", "prev-frame stream draws", "prev-frame stream bytes",
      "stream draws hashed", "BP writes", "CP writes", "XF loads", "XF words", "FIFO bytes"};
  std::string line;
  // Vertex copy and the merged-primitive index build are timed for one primitive in kPrimSample: scaled up
  // here, and the untimed share taken out of decode, where it was counted.
  std::array<double, CatCount> msCat{};
  for (int c = 0; c < CatCount; ++c) {
    const uint64_t now = g_ticks[c].load(std::memory_order_relaxed);
    msCat[c] = static_cast<double>(now - sTicks[c]) * msPerTick / kWindow;
    sTicks[c] = now;
  }
  for (const int c : {static_cast<int>(VertexCopy), static_cast<int>(IndexBuild)}) {
    const double untimed = msCat[c] * (kPrimSample - 1);
    msCat[c] += untimed;
    msCat[Decode] -= untimed;
  }
  for (int c = 0; c < CatCount; ++c) {
    line += fmt::format("{} {:.3f}{}", kCat[c], msCat[c], c + 1 < CatCount ? " | " : "");
  }
  ProfLog.info("render profile: ms per frame over {} frames ({:.2f} ms wall): {}", kWindow, ms / kWindow, line);
  line.clear();
  for (int c = 0; c < CtrCount; ++c) {
    const uint64_t now = g_ctr[c].load(std::memory_order_relaxed);
    line += fmt::format("{} {:.1f}{}", kCtr[c], static_cast<double>(now - sCtr[c]) / kWindow, c + 1 < CtrCount ? " | " : "");
    sCtr[c] = now;
  }
  ProfLog.info("render profile: per frame: {}", line);
  sTickStart = tickNow;
  sTimeStart = timeNow;
}
