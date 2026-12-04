// The controller input thread and its snapshot; see include/aurora/pad_cache.h for why.

#include <aurora/pad_cache.h>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_joystick.h>
#include <SDL3/SDL_stdinc.h>
#include <SDL3/SDL_timer.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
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
  SDL_PowerState power = SDL_POWERSTATE_UNKNOWN;
  int powerPercent = -1;
  Uint16 vendor = 0;
  Uint16 product = 0;
  SDL_GUID guid{};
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
// Gamepad names, read once on this thread; entries stay for the session so a returned name stays
// valid (aurora_GetGamepadName).
std::vector<std::pair<SDL_Gamepad*, std::string>> g_names;

// Work for the thread: rumble to send, gamepads that appeared or went (from the event watch).
std::mutex g_workMutex;
std::vector<Rumble> g_rumble;
std::vector<SDL_JoystickID> g_added;
std::vector<SDL_JoystickID> g_removed;
// Gamepads announced but not yet through this thread's open (aurora_pad_cache_opening).
std::vector<SDL_JoystickID> g_opening;
// References the game thread let go of (aurora_CloseGamepad), closed here.
std::vector<SDL_Gamepad*> g_toClose;
// Player indexes to hand to SDL, in order (aurora_SetGamepadPlayerIndex).
std::vector<std::pair<SDL_Gamepad*, int>> g_playerIndexes;
// Sensor switches to hand to SDL, in order (aurora_SetGamepadSensorEnabled).
struct SensorSwitch {
  SDL_Gamepad* pad;
  SDL_SensorType type;
  bool enabled;
};
std::vector<SensorSwitch> g_sensorSwitches;

// Gamepads this thread opened (its own reference, on top of aurora's), closed on removal.
std::vector<std::pair<SDL_JoystickID, SDL_Gamepad*>> g_ownRefs;

// Opened here and not yet taken by aurora (aurora_TakeOpenedGamepad), with what aurora reads at
// connect: handing over this thread's reference spares the game thread SDL_OpenGamepad and the
// getters, all of which take SDL's controller lock.
struct Opened {
  SDL_JoystickID id;
  SDL_Gamepad* pad;
  AuroraOpenedGamepad info;
};
std::vector<Opened> g_opened; // guarded by g_workMutex
// Opened this pass; they leave g_opening only once the snapshot has them.
std::vector<SDL_JoystickID> g_justOpened;

void copy_string(char* dst, size_t size, const char* src) {
  if (size == 0) {
    return;
  }
  SDL_strlcpy(dst, src != nullptr ? src : "", size);
}

bool SDLCALL watch_devices(void*, SDL_Event* event) {
  if (event->type == SDL_EVENT_GAMEPAD_ADDED || event->type == SDL_EVENT_GAMEPAD_REMOVED) {
    std::lock_guard lock(g_workMutex);
    (event->type == SDL_EVENT_GAMEPAD_ADDED ? g_added : g_removed).push_back(event->gdevice.which);
    if (event->type == SDL_EVENT_GAMEPAD_ADDED) {
      g_opening.push_back(event->gdevice.which);
    }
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
  std::vector<SDL_Gamepad*> toClose;
  std::vector<std::pair<SDL_Gamepad*, int>> playerIndexes;
  std::vector<SensorSwitch> sensorSwitches;
  {
    std::lock_guard lock(g_workMutex);
    added.swap(g_added);
    removed.swap(g_removed);
    toClose.swap(g_toClose);
    playerIndexes.swap(g_playerIndexes);
    sensorSwitches.swap(g_sensorSwitches);
  }
  for (const SensorSwitch& sw : sensorSwitches) {
    SDL_SetGamepadSensorEnabled(sw.pad, sw.type, sw.enabled);
  }
  // Before the closes: a set queued before a close refers to a reference that is still open.
  for (const auto& [pad, index] : playerIndexes) {
    SDL_SetGamepadPlayerIndex(pad, index);
  }
  for (SDL_Gamepad* pad : toClose) {
    SDL_CloseGamepad(pad);
  }
  for (const SDL_JoystickID id : removed) {
    for (auto it = g_ownRefs.begin(); it != g_ownRefs.end(); ++it) {
      if (it->first == id) {
        SDL_CloseGamepad(it->second);
        g_ownRefs.erase(it);
        break;
      }
    }
    // Gone before aurora took it: its reference was in g_opened, not g_ownRefs.
    SDL_Gamepad* untaken = nullptr;
    {
      std::lock_guard lock(g_workMutex);
      for (auto it = g_opened.begin(); it != g_opened.end(); ++it) {
        if (it->id == id) {
          untaken = it->pad;
          g_opened.erase(it);
          break;
        }
      }
    }
    if (untaken != nullptr) {
      SDL_CloseGamepad(untaken);
    }
  }
  // Opening a gamepad can take a long time (HIDAPI handshakes, DirectInput): done here, aurora's own
  // SDL_OpenGamepad on the game thread then only adds a reference to the open device.
  for (const SDL_JoystickID id : added) {
    if (SDL_Gamepad* pad = SDL_OpenGamepad(id)) {
      Opened opened{id, pad, {}};
      AuroraOpenedGamepad& info = opened.info;
      info.vendor = SDL_GetGamepadVendor(pad);
      info.product = SDL_GetGamepadProduct(pad);
      info.playerIndex = SDL_GetGamepadPlayerIndex(pad);
      copy_string(info.name, sizeof(info.name), SDL_GetGamepadName(pad));
      copy_string(info.path, sizeof(info.path), SDL_GetGamepadPath(pad));
      copy_string(info.serial, sizeof(info.serial), SDL_GetGamepadSerial(pad));
      SDL_GUIDToString(SDL_GetGamepadGUIDForID(id), info.guid, sizeof(info.guid));
      const SDL_PropertiesID props = SDL_GetGamepadProperties(pad);
      info.hasRumble = SDL_GetBooleanProperty(props, SDL_PROP_GAMEPAD_CAP_RUMBLE_BOOLEAN, true);
      info.hasRgbLed = SDL_GetBooleanProperty(props, SDL_PROP_GAMEPAD_CAP_RGB_LED_BOOLEAN, false);
      info.instance = SDL_GetJoystickID(SDL_GetGamepadJoystick(pad));
      std::lock_guard lock(g_workMutex);
      g_opened.push_back(opened);
    }
    g_justOpened.push_back(id);
  }
}

void release_opening() {
  if (g_justOpened.empty()) {
    return;
  }
  std::lock_guard lock(g_workMutex);
  for (const SDL_JoystickID id : g_justOpened) {
    std::erase(g_opening, id);
  }
  g_justOpened.clear();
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
      s.power = SDL_GetGamepadPowerInfo(pad, &s.powerPercent);
      s.vendor = SDL_GetGamepadVendor(pad);
      s.product = SDL_GetGamepadProduct(pad);
      s.guid = SDL_GetGamepadGUIDForID(ids[i]);
      next.push_back(s);
    }
    SDL_free(ids);
  }
  std::vector<std::pair<SDL_Gamepad*, std::string>> newNames;
  {
    std::lock_guard lock(g_snapMutex);
    for (const PadState& st : next) {
      const bool known = std::any_of(g_names.begin(), g_names.end(), [&](const auto& n) { return n.first == st.pad; });
      if (!known) {
        newNames.emplace_back(st.pad, std::string{});
      }
    }
  }
  for (auto& [pad, name] : newNames) {
    const char* n = SDL_GetGamepadName(pad);
    name = n != nullptr ? n : "";
  }
  std::lock_guard lock(g_snapMutex);
  for (auto& entry : newNames) {
    g_names.push_back(std::move(entry));
  }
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
    release_opening();
    send_rumble();
    SDL_DelayNS(1'000'000);
  }
  for (const auto& [id, pad] : g_ownRefs) {
    SDL_CloseGamepad(pad);
  }
  g_ownRefs.clear();
  release_opening();
  {
    std::lock_guard lock(g_workMutex);
    for (const Opened& opened : g_opened) {
      SDL_CloseGamepad(opened.pad);
    }
    g_opened.clear();
  }
#if defined(_WIN32)
  if (SUCCEEDED(com)) {
    ::CoUninitialize();
  }
#endif
}

// A gamepad missing from the snapshot while the thread runs is closed or removed (open ones are all
// in it: SDL_GetGamepadFromID returns the open gamepad whoever opened it, and a new one is released
// to aurora only once the snapshot has it). Asking SDL instead would take its controller lock, which a
// device rescan holds for 100 ms or more right after a plug or unplug: answer as SDL would for a gone
// gamepad. Called after a failed lookup.
bool miss() { return g_active.load(std::memory_order_acquire); }

} // namespace

extern "C" {

SDL_Gamepad* aurora_TakeOpenedGamepad(SDL_JoystickID instance_id, AuroraOpenedGamepad* info) {
  if (!g_active.load(std::memory_order_acquire)) {
    return nullptr;
  }
  std::lock_guard lock(g_workMutex);
  for (auto it = g_opened.begin(); it != g_opened.end(); ++it) {
    if (it->id == instance_id) {
      SDL_Gamepad* pad = it->pad;
      if (info != nullptr) {
        *info = it->info;
      }
      g_opened.erase(it);
      return pad;
    }
  }
  return nullptr;
}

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
  {
    std::lock_guard lock(g_workMutex);
    g_added.clear();
    g_removed.clear();
    g_opening.clear();
    for (const auto& [pad, index] : g_playerIndexes) {
      SDL_SetGamepadPlayerIndex(pad, index);
    }
    g_playerIndexes.clear();
    for (const SensorSwitch& sw : g_sensorSwitches) {
      SDL_SetGamepadSensorEnabled(sw.pad, sw.type, sw.enabled);
    }
    g_sensorSwitches.clear();
    for (SDL_Gamepad* pad : g_toClose) {
      SDL_CloseGamepad(pad);
    }
    g_toClose.clear();
  }
  SDL_SetHint(SDL_HINT_AUTO_UPDATE_JOYSTICKS, "1");
  g_active.store(false, std::memory_order_release);
  std::lock_guard lock(g_snapMutex);
  g_snap.clear();
}

bool aurora_pad_cache_active(void) { return g_active.load(std::memory_order_acquire); }

bool aurora_pad_cache_opening(SDL_JoystickID instance_id) {
  if (!g_active.load(std::memory_order_acquire)) {
    return false;
  }
  std::lock_guard lock(g_workMutex);
  return std::find(g_opening.begin(), g_opening.end(), instance_id) != g_opening.end();
}

bool aurora_GetGamepadButton(SDL_Gamepad* gamepad, SDL_GamepadButton button) {
  if (g_active.load(std::memory_order_acquire) && button >= 0 && button < SDL_GAMEPAD_BUTTON_COUNT) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return (s->buttons >> button) & 1u;
    }
  }
  return miss() ? false : SDL_GetGamepadButton(gamepad, button);
}

Sint16 aurora_GetGamepadAxis(SDL_Gamepad* gamepad, SDL_GamepadAxis axis) {
  if (g_active.load(std::memory_order_acquire) && axis >= 0 && axis < SDL_GAMEPAD_AXIS_COUNT) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return s->axes[axis];
    }
  }
  return miss() ? 0 : SDL_GetGamepadAxis(gamepad, axis);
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
  return miss() ? nullptr : SDL_GetGamepadFromID(instance_id);
}

SDL_JoystickID aurora_GetGamepadID(SDL_Gamepad* gamepad) {
  if (g_active.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return s->id;
    }
  }
  return miss() ? 0 : SDL_GetGamepadID(gamepad);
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
      // Off, or just switched on and not yet in the snapshot (within a millisecond): no data yet.
      return false;
    }
  }
  return miss() ? false : SDL_GetGamepadSensorData(gamepad, type, data, num_values);
}

SDL_GamepadButtonLabel aurora_GetGamepadButtonLabel(SDL_Gamepad* gamepad, SDL_GamepadButton button) {
  if (g_active.load(std::memory_order_acquire) && button >= 0 && button < 4) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return s->faceLabels[button];
    }
  }
  return miss() ? SDL_GAMEPAD_BUTTON_LABEL_UNKNOWN : SDL_GetGamepadButtonLabel(gamepad, button);
}

SDL_GamepadType aurora_GetGamepadType(SDL_Gamepad* gamepad) {
  if (g_active.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return s->type;
    }
  }
  return miss() ? SDL_GAMEPAD_TYPE_UNKNOWN : SDL_GetGamepadType(gamepad);
}

bool aurora_GamepadHasSensor(SDL_Gamepad* gamepad, SDL_SensorType type) {
  if (g_active.load(std::memory_order_acquire) && (type == SDL_SENSOR_GYRO || type == SDL_SENSOR_ACCEL)) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return type == SDL_SENSOR_GYRO ? s->hasGyro : s->hasAccel;
    }
  }
  return miss() ? false : SDL_GamepadHasSensor(gamepad, type);
}

void aurora_SetGamepadPlayerIndex(SDL_Gamepad* gamepad, int player_index) {
  if (gamepad == nullptr) {
    return;
  }
  if (g_active.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_workMutex);
    g_playerIndexes.emplace_back(gamepad, player_index);
    return;
  }
  SDL_SetGamepadPlayerIndex(gamepad, player_index);
}

bool aurora_SetGamepadSensorEnabled(SDL_Gamepad* gamepad, SDL_SensorType type, bool enabled) {
  if (gamepad == nullptr) {
    return false;
  }
  if (g_active.load(std::memory_order_acquire)) {
    if (!aurora_GamepadHasSensor(gamepad, type)) {
      return false; // as SDL: no such sensor
    }
    std::lock_guard lock(g_workMutex);
    g_sensorSwitches.push_back({gamepad, type, enabled});
    return true;
  }
  return SDL_SetGamepadSensorEnabled(gamepad, type, enabled);
}

Uint16 aurora_GetGamepadVendor(SDL_Gamepad* gamepad) {
  if (g_active.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return s->vendor;
    }
    return 0;
  }
  return SDL_GetGamepadVendor(gamepad);
}

Uint16 aurora_GetGamepadProduct(SDL_Gamepad* gamepad) {
  if (g_active.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return s->product;
    }
    return 0;
  }
  return SDL_GetGamepadProduct(gamepad);
}

SDL_GUID aurora_GetGamepadGUID(SDL_Gamepad* gamepad) {
  if (g_active.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      return s->guid;
    }
    return SDL_GUID{};
  }
  return SDL_GetGamepadGUIDForID(SDL_GetGamepadID(gamepad));
}

const char* aurora_GetGamepadName(SDL_Gamepad* gamepad) {
  if (g_active.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_snapMutex);
    for (const auto& [pad, name] : g_names) {
      if (pad == gamepad) {
        return name.empty() ? nullptr : name.c_str();
      }
    }
    return nullptr;
  }
  return SDL_GetGamepadName(gamepad);
}

void aurora_CloseGamepad(SDL_Gamepad* gamepad) {
  if (gamepad == nullptr) {
    return;
  }
  if (g_active.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_workMutex);
    g_toClose.push_back(gamepad);
    return;
  }
  SDL_CloseGamepad(gamepad);
}

SDL_PowerState aurora_GetGamepadPowerInfo(SDL_Gamepad* gamepad, int* percent) {
  if (g_active.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_snapMutex);
    if (const PadState* s = find(gamepad)) {
      if (percent != nullptr) {
        *percent = s->powerPercent;
      }
      return s->power;
    }
  }
  if (miss()) {
    if (percent != nullptr) {
      *percent = -1;
    }
    return SDL_POWERSTATE_UNKNOWN;
  }
  return SDL_GetGamepadPowerInfo(gamepad, percent);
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
    return false; // gone (see miss())
  }
  return SDL_RumbleGamepad(gamepad, low_frequency_rumble, high_frequency_rumble, duration_ms);
}

} // extern "C"
