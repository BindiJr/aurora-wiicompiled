// The controller input thread and its snapshot; see include/aurora/pad_cache.h for why.

#include <aurora/pad_cache.h>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_joystick.h>
#include <SDL3/SDL_stdinc.h>
#include <SDL3/SDL_timer.h>

#include <array>
#include <atomic>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <objbase.h>
#endif

namespace {

struct PadState {
  SDL_Gamepad* pad = nullptr;
  SDL_JoystickID id = 0;
  uint64_t buttons = 0;
  std::array<Sint16, SDL_GAMEPAD_AXIS_COUNT> axes{};
  bool gyroOn = false;
  bool accelOn = false;
  std::array<float, 3> gyro{};
  std::array<float, 3> accel{};
  // Fixed per device, but asked for on every pad read (face-button labels for pads 5-8's layout).
  SDL_GamepadType type = SDL_GAMEPAD_TYPE_UNKNOWN;
  std::array<SDL_GamepadButtonLabel, 4> faceLabels{}; // SOUTH, EAST, WEST, NORTH
  bool hasGyro = false;
  bool hasAccel = false;
};

struct Rumble {
  SDL_JoystickID id;
  Uint16 low;
  Uint16 high;
  Uint32 duration;
};

std::atomic_bool g_active{false};
std::atomic_bool g_stop{false};
std::thread g_thread;
std::mutex g_lifecycleMutex;

// The published snapshot. Held only to copy a few bytes in or out, never across an SDL call.
std::mutex g_snapMutex;
std::vector<PadState> g_snap;

// Work for the thread: rumble to send, gamepads that appeared or went (from the event watch).
std::mutex g_workMutex;
std::vector<Rumble> g_rumble;
std::vector<SDL_JoystickID> g_added;
std::vector<SDL_JoystickID> g_removed;

// Gamepads this thread opened (its own reference, on top of aurora's), closed on removal.
std::vector<std::pair<SDL_JoystickID, SDL_Gamepad*>> g_ownRefs;

bool SDLCALL watch_devices(void*, SDL_Event* event) {
  if (event->type == SDL_EVENT_GAMEPAD_ADDED || event->type == SDL_EVENT_GAMEPAD_REMOVED) {
    std::lock_guard lock(g_workMutex);
    (event->type == SDL_EVENT_GAMEPAD_ADDED ? g_added : g_removed).push_back(event->gdevice.which);
  }
  return true;
}

const PadState* find(SDL_Gamepad* pad) {
  for (const PadState& s : g_snap) {
    if (s.pad == pad) {
      return &s;
    }
  }
  return nullptr;
}

void open_and_close() {
  std::vector<SDL_JoystickID> added;
  std::vector<SDL_JoystickID> removed;
  {
    std::lock_guard lock(g_workMutex);
    added.swap(g_added);
    removed.swap(g_removed);
  }
  for (const SDL_JoystickID id : removed) {
    for (auto it = g_ownRefs.begin(); it != g_ownRefs.end(); ++it) {
      if (it->first == id) {
        SDL_CloseGamepad(it->second);
        g_ownRefs.erase(it);
        break;
      }
    }
  }
  // Opening a gamepad can take a long time (HIDAPI handshakes, DirectInput): done here, aurora's own
  // SDL_OpenGamepad on the game thread then only adds a reference to the open device.
  for (const SDL_JoystickID id : added) {
    if (SDL_Gamepad* pad = SDL_OpenGamepad(id)) {
      g_ownRefs.emplace_back(id, pad);
    }
  }
}

void take_snapshot() {
  std::vector<PadState> next;
  int count = 0;
  if (SDL_JoystickID* ids = SDL_GetGamepads(&count)) {
    next.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
      SDL_Gamepad* pad = SDL_GetGamepadFromID(ids[i]);
      if (pad == nullptr) {
        continue;
      }
      PadState s;
      s.pad = pad;
      s.id = ids[i];
      for (int b = 0; b < SDL_GAMEPAD_BUTTON_COUNT; ++b) {
        if (SDL_GetGamepadButton(pad, static_cast<SDL_GamepadButton>(b))) {
          s.buttons |= uint64_t{1} << b;
        }
      }
      for (int a = 0; a < SDL_GAMEPAD_AXIS_COUNT; ++a) {
        s.axes[a] = SDL_GetGamepadAxis(pad, static_cast<SDL_GamepadAxis>(a));
      }
      s.gyroOn = SDL_GamepadSensorEnabled(pad, SDL_SENSOR_GYRO) &&
                 SDL_GetGamepadSensorData(pad, SDL_SENSOR_GYRO, s.gyro.data(), 3);
      s.accelOn = SDL_GamepadSensorEnabled(pad, SDL_SENSOR_ACCEL) &&
                  SDL_GetGamepadSensorData(pad, SDL_SENSOR_ACCEL, s.accel.data(), 3);
      s.type = SDL_GetGamepadType(pad);
      for (int b = 0; b < 4; ++b) {
        s.faceLabels[b] = SDL_GetGamepadButtonLabel(pad, static_cast<SDL_GamepadButton>(b));
      }
      s.hasGyro = SDL_GamepadHasSensor(pad, SDL_SENSOR_GYRO);
      s.hasAccel = SDL_GamepadHasSensor(pad, SDL_SENSOR_ACCEL);
      next.push_back(s);
    }
    SDL_free(ids);
  }
  std::lock_guard lock(g_snapMutex);
  g_snap.swap(next);
}

void send_rumble() {
  std::vector<Rumble> rumble;
  {
    std::lock_guard lock(g_workMutex);
    rumble.swap(g_rumble);
  }
  for (const Rumble& r : rumble) {
    if (SDL_Gamepad* pad = SDL_GetGamepadFromID(r.id)) {
      SDL_RumbleGamepad(pad, r.low, r.high, r.duration);
    }
  }
}

void run() {
#if defined(_WIN32)
  // DirectInput and Windows.Gaming.Input are COM: give this thread an apartment of its own.
  const HRESULT com = ::CoInitializeEx(nullptr, COINIT_MULTITHREADED);
  ::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
  while (!g_stop.load(std::memory_order_acquire)) {
    SDL_UpdateJoysticks();
    open_and_close();
    take_snapshot();
    send_rumble();
    SDL_DelayNS(1'000'000);
  }
  for (const auto& [id, pad] : g_ownRefs) {
    SDL_CloseGamepad(pad);
  }
  g_ownRefs.clear();
#if defined(_WIN32)
  if (SUCCEEDED(com)) {
    ::CoUninitialize();
  }
#endif
}

} // namespace

extern "C" {

void aurora_pad_cache_start(void) {
  std::lock_guard lifecycle(g_lifecycleMutex);
  if (g_active.load(std::memory_order_acquire)) {
    return;
  }
  const char* env = SDL_getenv("AURORA_INPUT_THREAD");
  if (env != nullptr && std::strcmp(env, "0") == 0) {
    return;
  }
  // From here SDL_PumpEvents leaves controllers alone; this thread updates them.
  SDL_SetHint(SDL_HINT_AUTO_UPDATE_JOYSTICKS, "0");
  SDL_AddEventWatch(watch_devices, nullptr);
  take_snapshot();
  g_stop.store(false, std::memory_order_release);
  g_thread = std::thread(run);
  g_active.store(true, std::memory_order_release);
}

void aurora_pad_cache_stop(void) {
  std::lock_guard lifecycle(g_lifecycleMutex);
  if (!g_active.load(std::memory_order_acquire)) {
    return;
  }
  g_stop.store(true, std::memory_order_release);
  if (g_thread.joinable()) {
    g_thread.join();
  }
  SDL_RemoveEventWatch(watch_devices, nullptr);
  SDL_SetHint(SDL_HINT_AUTO_UPDATE_JOYSTICKS, "1");
  g_active.store(false, std::memory_order_release);
  std::lock_guard lock(g_snapMutex);
  g_snap.clear();
}

bool aurora_pad_cache_active(void) { return g_active.load(std::memory_order_acquire); }

bool aurora_GetGamepadButton(SDL_Gamepad* gamepad, SDL_GamepadButton button) {
  if (g_active.load(std::memory_order_acquire) && button >= 0 && button < SDL_GAMEPAD_BUTTON_COUNT) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return (s->buttons >> button) & 1u;
    }
  }
  return SDL_GetGamepadButton(gamepad, button);
}

Sint16 aurora_GetGamepadAxis(SDL_Gamepad* gamepad, SDL_GamepadAxis axis) {
  if (g_active.load(std::memory_order_acquire) && axis >= 0 && axis < SDL_GAMEPAD_AXIS_COUNT) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return s->axes[axis];
    }
  }
  return SDL_GetGamepadAxis(gamepad, axis);
}

SDL_Gamepad* aurora_GetGamepadFromID(SDL_JoystickID instance_id) {
  if (g_active.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_snapMutex);
    for (const PadState& s : g_snap) {
      if (s.id == instance_id) {
        return s.pad;
      }
    }
  }
  return SDL_GetGamepadFromID(instance_id);
}

SDL_JoystickID aurora_GetGamepadID(SDL_Gamepad* gamepad) {
  if (g_active.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return s->id;
    }
  }
  return SDL_GetGamepadID(gamepad);
}

bool aurora_GetGamepadSensorData(SDL_Gamepad* gamepad, SDL_SensorType type, float* data, int num_values) {
  if (g_active.load(std::memory_order_acquire) && (type == SDL_SENSOR_GYRO || type == SDL_SENSOR_ACCEL) &&
      num_values <= 3) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      const bool on = type == SDL_SENSOR_GYRO ? s->gyroOn : s->accelOn;
      if (on) {
        const auto& values = type == SDL_SENSOR_GYRO ? s->gyro : s->accel;
        std::memcpy(data, values.data(), sizeof(float) * static_cast<size_t>(num_values));
        return true;
      }
      // Just enabled: the snapshot hasn't seen it yet; SDL has the answer.
    }
  }
  return SDL_GetGamepadSensorData(gamepad, type, data, num_values);
}

SDL_GamepadButtonLabel aurora_GetGamepadButtonLabel(SDL_Gamepad* gamepad, SDL_GamepadButton button) {
  if (g_active.load(std::memory_order_acquire) && button >= 0 && button < 4) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return s->faceLabels[button];
    }
  }
  return SDL_GetGamepadButtonLabel(gamepad, button);
}

SDL_GamepadType aurora_GetGamepadType(SDL_Gamepad* gamepad) {
  if (g_active.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return s->type;
    }
  }
  return SDL_GetGamepadType(gamepad);
}

bool aurora_GamepadHasSensor(SDL_Gamepad* gamepad, SDL_SensorType type) {
  if (g_active.load(std::memory_order_acquire) && (type == SDL_SENSOR_GYRO || type == SDL_SENSOR_ACCEL)) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return type == SDL_SENSOR_GYRO ? s->hasGyro : s->hasAccel;
    }
  }
  return SDL_GamepadHasSensor(gamepad, type);
}

bool aurora_RumbleGamepad(SDL_Gamepad* gamepad, Uint16 low_frequency_rumble, Uint16 high_frequency_rumble,
                          Uint32 duration_ms) {
  if (g_active.load(std::memory_order_acquire)) {
    SDL_JoystickID id = 0;
    {
      std::lock_guard lock(g_snapMutex);
      if (const PadState* s = find(gamepad)) {
        id = s->id;
      }
    }
    if (id != 0) {
      std::lock_guard lock(g_workMutex);
      // Only the newest request per gamepad matters (each one replaces the previous rumble).
      for (Rumble& r : g_rumble) {
        if (r.id == id) {
          r = {id, low_frequency_rumble, high_frequency_rumble, duration_ms};
          return true;
        }
      }
      g_rumble.push_back({id, low_frequency_rumble, high_frequency_rumble, duration_ms});
      return true;
    }
  }
  return SDL_RumbleGamepad(gamepad, low_frequency_rumble, high_frequency_rumble, duration_ms);
}

} // extern "C"
