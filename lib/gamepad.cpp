#include "gamepad.hpp"
#include "device.hpp"
#include "internal.hpp"
#include "io.hpp"

#include "magic_enum.hpp"

#include <SDL3/SDL_haptic.h>
#include <aurora/pad_cache.h>
#include <SDL3/SDL_properties.h>
#include <SDL3/SDL.h>
#include <absl/container/flat_hash_map.h>
#include <algorithm>
#include <array>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

using namespace std::string_view_literals;

namespace aurora::gamepad {
absl::flat_hash_map<Uint32, GameController> g_GameControllers;
static void (*g_wpadUpdate)() = nullptr;
static void (*g_wpadShutdown)() = nullptr;

void set_wpad_hooks(void (*update)(), void (*shutdown)()) noexcept {
	g_wpadUpdate = update;
	g_wpadShutdown = shutdown;
}

void update() noexcept {
	if (g_wpadUpdate) {
		g_wpadUpdate();
	}
}

namespace {
constexpr Module Log{"aurora::gamepad"};

constexpr uint32_t kPortPreferencesMagic = SBIG('CPRT');
// v2: identity is guid + serial. v3 (WiiCompiled): identity adds path + slot. v4: v3 plus a trailing
// device rumble preference. Upstream Aurora's own v3 (v2 plus the trailer) is never written here.
// Version 4, with an optional block after the device trailer: a u32 count and that many records for
// the slots past the console ports (Wiicompiled's players 5-8). A reader that doesn't know the block
// stops before it, so older builds keep reading the file.
constexpr uint32_t kPortPreferencesVersion = 4;
constexpr size_t kConsolePorts = 4;
constexpr uint32_t kMaxPersistedStringLength = 256;
constexpr uint16_t kDefaultDeviceRumbleIntensityLow = 0x8000;
constexpr uint16_t kDefaultDeviceRumbleIntensityHigh = 0x8000;

enum class PortPreferenceState : uint8_t {
  Unset = 0,
  None = 1,
  Controller = 2,
};

struct ControllerIdentity {
  std::string guid;
  std::string serial;
  std::string path;
  int32_t slot = -1;
};

struct PortPreference {
  PortPreferenceState state = PortPreferenceState::Unset;
  ControllerIdentity identity;
};

struct DevicePreference {
  uint16_t rumbleIntensityLow = kDefaultDeviceRumbleIntensityLow;
  uint16_t rumbleIntensityHigh = kDefaultDeviceRumbleIntensityHigh;
};

std::array<PortPreference, PAD_MAX_CONTROLLERS> g_portPreferences;
DevicePreference g_devicePreference;
bool g_portPreferencesLoaded = false;
// Startup controllers are added one by one via events; capture their SDL player index at init,
// before earlier port reassignments can move it.
absl::flat_hash_map<SDL_JoystickID, int32_t> g_connectSlots;

std::filesystem::path port_preferences_path() {
  if (g_config.userPath == nullptr) {
    return {};
  }
  return io::fs_path_from_string(g_config.userPath) / "controller_ports.dat";
}

std::string normalize_serial(const char* serial) {
  std::string normalized;
  if (serial == nullptr) {
    return normalized;
  }

  for (const char* c = serial; *c != '\0'; ++c) {
    if (*c == ':' || *c == '-') {
      continue;
    }
    normalized += *c >= 'A' && *c <= 'Z' ? static_cast<char>(*c - 'A' + 'a') : *c;
  }
  return normalized;
}

bool serial_matches(const std::string& saved, const std::string& current) {
  return !saved.empty() && !current.empty() && normalize_serial(saved.c_str()) == normalize_serial(current.c_str());
}

ControllerIdentity controller_identity(const GameController& controller) {
  ControllerIdentity identity;
  identity.guid = controller.m_guid;
  identity.serial = controller.m_serial;
  identity.path = controller.m_path;
  identity.slot = controller.m_slot;
  return identity;
}

template <typename T>
bool read_value(SDL_IOStream* file, T& value) {
  return io::read_exact(file, &value, sizeof(value));
}

template <typename T>
bool write_value(SDL_IOStream* file, const T& value) {
  return io::write_exact(file, &value, sizeof(value));
}

bool read_string(SDL_IOStream* file, std::string& value) {
  uint32_t size = 0;
  if (!read_value(file, size) || size > kMaxPersistedStringLength) {
    return false;
  }

  value.resize(size);
  return size == 0 || io::read_exact(file, value.data(), size);
}

bool write_string(SDL_IOStream* file, const std::string& value) {
  const uint32_t size = static_cast<uint32_t>(std::min<size_t>(value.size(), kMaxPersistedStringLength));
  return write_value(file, size) && (size == 0 || io::write_exact(file, value.data(), size));
}

bool read_identity(SDL_IOStream* file, uint32_t version, ControllerIdentity& identity) {
  if (!read_string(file, identity.guid) || !read_string(file, identity.serial)) {
    return false;
  }
  return version < 3 || (read_string(file, identity.path) && read_value(file, identity.slot));
}

bool write_identity(SDL_IOStream* file, const ControllerIdentity& identity) {
  return write_string(file, identity.guid) && write_string(file, identity.serial) &&
         write_string(file, identity.path) && write_value(file, identity.slot);
}

bool read_port_preferences_file(std::array<PortPreference, PAD_MAX_CONTROLLERS>& preferences) {
  const auto path = port_preferences_path();
  if (path.empty()) {
    return true;
  }

  auto file = io::open_file(path, "rb");
  if (!file) {
    return true;
  }

  uint32_t magic = 0;
  uint32_t version = 0;
  auto devicePreference = g_devicePreference;
  bool ok = read_value(file.get(), magic) && read_value(file.get(), version) && magic == kPortPreferencesMagic &&
            version >= 2 && version <= kPortPreferencesVersion;

  const auto readRecord = [&](PortPreference* preference) {
    uint8_t state = 0;
    ControllerIdentity identity;
    ok = ok && read_value(file.get(), state) && state <= static_cast<uint8_t>(PortPreferenceState::Controller) &&
         read_identity(file.get(), version, identity);
    if (ok && preference != nullptr) {
      preference->state = static_cast<PortPreferenceState>(state);
      preference->identity = std::move(identity);
    }
  };
  for (size_t port = 0; port < kConsolePorts; ++port) {
    readRecord(&preferences[port]);
  }
  if (ok && version >= 4) {
    ok = read_value(file.get(), devicePreference.rumbleIntensityLow) &&
         read_value(file.get(), devicePreference.rumbleIntensityHigh);
  }
  uint32_t extraSlots = 0;
  if (ok && version >= 4 && read_value(file.get(), extraSlots)) { // (absent in older files)
    ok = extraSlots <= 64;
    for (uint32_t k = 0; ok && k < extraSlots; ++k) {
      readRecord(kConsolePorts + k < preferences.size() ? &preferences[kConsolePorts + k] : nullptr);
    }
    if (!ok) { // a damaged block: keep the console ports' records, drop the rest
      ok = true;
      for (size_t slot = kConsolePorts; slot < preferences.size(); ++slot) {
        preferences[slot] = {};
      }
    }
  }

  if (!ok) {
    Log.warn("Ignoring invalid controller port preference file '{}'", io::fs_path_to_string(path));
  } else {
    g_devicePreference = devicePreference;
  }
  return ok;
}

void ensure_port_preferences_loaded() {
  if (g_portPreferencesLoaded) {
    return;
  }

  // Only the rumble strength is used: the port records are read past and written back empty, so the
  // file still reads in older builds (controller rules: no ports remembered between runs).
  std::array<PortPreference, PAD_MAX_CONTROLLERS> preferences;
  read_port_preferences_file(preferences);
  g_portPreferencesLoaded = true;
}

void save_port_preferences() {
  const auto path = port_preferences_path();
  if (path.empty()) {
    return;
  }

  const auto pathString = io::fs_path_to_string(path);
  auto file = io::open_atomic_file(path);
  if (!file) {
    Log.warn("Failed to open controller port preference file '{}': {}", pathString, SDL_GetError());
    return;
  }

  bool ok = write_value(file.get(), kPortPreferencesMagic) && write_value(file.get(), kPortPreferencesVersion);
  const auto writeRecord = [&](const PortPreference& preference) {
    const auto state = static_cast<uint8_t>(preference.state);
    ok = ok && write_value(file.get(), state) && write_identity(file.get(), preference.identity);
  };
  for (size_t port = 0; port < kConsolePorts; ++port) {
    writeRecord(g_portPreferences[port]);
  }
  ok = ok && write_value(file.get(), g_devicePreference.rumbleIntensityLow) &&
       write_value(file.get(), g_devicePreference.rumbleIntensityHigh);
  const uint32_t extraSlots = static_cast<uint32_t>(g_portPreferences.size() - kConsolePorts);
  ok = ok && write_value(file.get(), extraSlots);
  for (size_t slot = kConsolePorts; slot < g_portPreferences.size(); ++slot) {
    writeRecord(g_portPreferences[slot]);
  }
  if (!ok || !file.commit()) {
    Log.warn("Failed to write controller port preference file '{}': {}", pathString, SDL_GetError());
  }
}

// Zero means no match. Higher scores claim ports first: path+slot > GUID > VID/PID.
constexpr int kScoreVidPid = 1;
constexpr int kScoreGuid = 2;
constexpr int kScoreSlot = 1;
constexpr int kScorePath = 2;

int identity_score(const ControllerIdentity& saved, const ControllerIdentity& current) {
  if (saved.guid.empty()) {
    return 0;
  }
  if (saved.guid == current.guid) {
    if (!saved.serial.empty() && !serial_matches(saved.serial, current.serial)) {
      return 0;
    }
    int score = kScoreGuid;
    if (!saved.path.empty() && saved.path == current.path) {
      score += kScorePath;
    }
    if (saved.slot >= 0 && saved.slot == current.slot) {
      score += kScoreSlot;
    }
    return score;
  }
  if (!serial_matches(saved.serial, current.serial)) {
    return 0;
  }

  // Attempt to match against VID/PID as a fallback if the GUID changes
  uint16_t savedVendor = 0;
  uint16_t savedProduct = 0;
  uint16_t currentVendor = 0;
  uint16_t currentProduct = 0;
  SDL_GetJoystickGUIDInfo(SDL_StringToGUID(saved.guid.c_str()), &savedVendor, &savedProduct, nullptr, nullptr);
  SDL_GetJoystickGUIDInfo(SDL_StringToGUID(current.guid.c_str()), &currentVendor, &currentProduct, nullptr, nullptr);
  const bool sameDevice =
      savedVendor != 0 && savedVendor == currentVendor && savedProduct != 0 && savedProduct == currentProduct;
  return sameDevice ? kScoreVidPid : 0;
}

// While a plug or a move is being settled (add_controller, refresh_controller: place_new_controllers;
// move_to_port), ports change on aurora's copy only, and SDL is told each controller's final port once,
// at the end (flush_player_indexes), so a pad's player lights never show an in-between port.
bool g_settlingPorts = false;

// SDL's copy (through the input thread: its setter takes the controller lock, held by the device rescan
// right then), for each controller whose port differs from what SDL has.
void flush_player_indexes() {
  for (auto& [instance, controller] : g_GameControllers) {
    if (controller.m_sdlPlayerIndex != controller.m_playerIndex) {
      // (Logged: a pad whose player lights show its port goes dark at -1.)
      Log.info("controller '{}' player index {} -> {}", controller.m_name, controller.m_sdlPlayerIndex,
               controller.m_playerIndex);
      aurora_SetGamepadPlayerIndex(controller.m_controller, controller.m_playerIndex);
      controller.m_sdlPlayerIndex = controller.m_playerIndex;
    }
  }
}

void assign_player_index(GameController& controller, int32_t port) {
  controller.m_playerIndex = port;
  if (!g_settlingPorts) {
    flush_player_indexes();
  }
}

// The port a controller is on: aurora's own copy, which every change of SDL's index goes through
// (assign_player_index, set_player_index, move_to_port), set when a controller is placed
// (place_new_controllers, at connect and remap). Not asking SDL here matters: SDL_GetGamepadPlayerIndex
// takes SDL's controller lock, which a device rescan after any plug-in holds for 100 ms or more, and
// this runs for every port on every pad read (get_controller_for_player).
int32_t effective_player_index(const GameController& controller) { return controller.m_playerIndex; }

// Wiicompiled's controller rules (docs/8-player/39-controller-rules.md): a controller's port IS its
// player number (ports 1-4 the console's, 5-8 Wiicompiled's players 5-8), and its lights show it. A
// connected controller keeps its port; nobody moves when another comes or goes. Only the game moves
// controllers, by swapping two (move_to_port): the title screen's and join screen's presses, F10.
// Nothing is remembered between runs (the saved ports used to reorder pads at startup and at every
// plug-in, and disagreed with who pressed A on the title screen; Dec 6, 2026).
//
// Who was on each port when they went, this session: a controller that comes back gets its port back if
// it is still free, and a new one doesn't take a port someone is coming back to while another is free.
// Forgotten when a port is given on purpose (set_player_index) or the game goes back to the title
// screen (forget_left_controllers).
std::array<ControllerIdentity, PAD_MAX_CONTROLLERS> g_leftPort;

// Places the controllers that have no port yet (newly connected or newly mapped ones): their own port if
// they are coming back to it, else the lowest free port nobody is coming back to, else the lowest free.
void place_new_controllers() noexcept {
  std::array<bool, PAD_MAX_CONTROLLERS> held{};
  std::vector<Uint32> fresh;
  for (auto& [instance, controller] : g_GameControllers) {
    if (controller.m_portSettled) {
      const int32_t port = effective_player_index(controller);
      if (port >= 0 && port < PAD_MAX_CONTROLLERS) {
        held[port] = true;
      }
    } else {
      fresh.push_back(instance);
    }
  }
  // (Several at once, e.g. at startup: in SDL's order.)
  std::sort(fresh.begin(), fresh.end(), [&](Uint32 a, Uint32 b) {
    const int32_t ka = g_GameControllers[a].m_initialPlayerIndex;
    const int32_t kb = g_GameControllers[b].m_initialPlayerIndex;
    return ka != kb ? static_cast<uint32_t>(ka) < static_cast<uint32_t>(kb) : a < b;
  });
  for (const Uint32 instance : fresh) {
    auto& controller = g_GameControllers[instance];
    const auto identity = controller_identity(controller);
    int32_t port = -1;
    const char* why = "lowest free";
    // Coming back: only on a sure match, the same serial or the same device path. Two pads of one model
    // (Xbox pads on the wireless adapter have no serial) share their GUID, so a GUID alone isn't the
    // same pad (user, Dec 6, 2026: a second Xbox pad took player 6's place as soon as it came on).
    int best = 0;
    for (int32_t p = 0; p < PAD_MAX_CONTROLLERS; ++p) {
      const ControllerIdentity& left = g_leftPort[p];
      const int score = held[p] ? 0 : identity_score(left, identity);
      const bool sure = score > 0 && ((!left.serial.empty() && serial_matches(left.serial, identity.serial)) ||
                                      (!left.path.empty() && left.path == identity.path));
      if (sure && score > best) {
        best = score;
        port = p;
        why = "coming back";
      }
    }
    // Else the lowest free port nobody is coming back to. None: it stays without a number (a spare)
    // and takes a missing player's place only when it presses A (Wiicompiled: menu_texts.part.h,
    // SpareWithoutNumberTakesOver), or gets a number once the game is back on its title screen.
    for (int32_t p = 0; p < PAD_MAX_CONTROLLERS && port < 0; ++p) {
      if (!held[p] && g_leftPort[p].guid.empty()) {
        port = p;
      }
    }
    controller.m_playerIndex = port;
    controller.m_portSettled = true;
    controller.m_waitingForPort = port < 0;
    if (port >= 0) {
      held[port] = true;
      g_leftPort[port] = {};
    }
    if (port >= 0) {
      Log.info("controller '{}' placed on port {} ({})", controller.m_name, port + 1, why);
    } else {
      Log.info("controller '{}' has no port: the free ones wait for their own pads (a spare until it presses A)",
               controller.m_name);
    }
  }
  if (!g_settlingPorts) {
    flush_player_indexes();
  }
}

// The lowest port with no controller, other than `except`, or -1.
int32_t lowest_free_port(int32_t except) {
  for (int32_t p = 0; p < PAD_MAX_CONTROLLERS; ++p) {
    if (p == except) {
      continue;
    }
    const bool taken = std::any_of(g_GameControllers.begin(), g_GameControllers.end(),
                                   [&](const auto& entry) { return effective_player_index(entry.second) == p; });
    if (!taken) {
      return p;
    }
  }
  return -1;
}
} // namespace

GameController* get_controller_for_player(uint32_t player) noexcept {
  for (auto& [which, controller] : g_GameControllers) {
    if (player_index(which) == player) {
      return &controller;
    }
  }

  return nullptr;
}

Sint32 get_instance_for_player(uint32_t player) noexcept {
  for (const auto& [which, controller] : g_GameControllers) {
    if (player_index(which) == player) {
      return which;
    }
  }

  return {};
}

SDL_JoystickID add_controller(SDL_JoystickID which) noexcept {
  if (g_GameControllers.contains(which)) {
    return which;
  }
  // Normally the input thread already opened it and read what is needed here (aurora/pad_cache.h):
  // every SDL call below would otherwise take SDL's controller lock, which the device rescan that
  // follows a plug-in holds for 100 ms or more.
  AuroraOpenedGamepad info{};
  SDL_Gamepad* ctrl = aurora_TakeOpenedGamepad(which, &info);
  if (ctrl == nullptr) {
    ctrl = SDL_OpenGamepad(which);
    if (ctrl == nullptr) {
      g_connectSlots.erase(which);
      return -1;
    }
    info.vendor = SDL_GetGamepadVendor(ctrl);
    info.product = SDL_GetGamepadProduct(ctrl);
    info.playerIndex = SDL_GetGamepadPlayerIndex(ctrl);
    SDL_strlcpy(info.name, SDL_GetGamepadName(ctrl) != nullptr ? SDL_GetGamepadName(ctrl) : "", sizeof(info.name));
    SDL_strlcpy(info.path, SDL_GetGamepadPath(ctrl) != nullptr ? SDL_GetGamepadPath(ctrl) : "", sizeof(info.path));
    SDL_strlcpy(info.serial, SDL_GetGamepadSerial(ctrl) != nullptr ? SDL_GetGamepadSerial(ctrl) : "",
                sizeof(info.serial));
    SDL_GUIDToString(SDL_GetGamepadGUIDForID(which), info.guid, sizeof(info.guid));
    const auto props = SDL_GetGamepadProperties(ctrl);
    info.hasRumble = SDL_GetBooleanProperty(props, SDL_PROP_GAMEPAD_CAP_RUMBLE_BOOLEAN, true);
    info.hasRgbLed = SDL_GetBooleanProperty(props, SDL_PROP_GAMEPAD_CAP_RGB_LED_BOOLEAN, false);
    info.instance = SDL_GetJoystickID(SDL_GetGamepadJoystick(ctrl));
  }
  {
    GameController controller;
    controller.m_controller = ctrl;
    controller.m_index = which;
    controller.m_vid = info.vendor;
    controller.m_pid = info.product;
    if (controller.m_vid == 0x05ac /* USB_VENDOR_APPLE */ && controller.m_pid == 3) {
      // Ignore Apple TV remote
      g_connectSlots.erase(which);
      aurora_CloseGamepad(ctrl);
      return -1;
    }
    controller.m_isGameCube = controller.m_vid == 0x057E && controller.m_pid == 0x0337;
    controller.m_path = info.path;
    if (const auto slot = g_connectSlots.find(which); slot != g_connectSlots.end()) {
      controller.m_slot = slot->second;
      g_connectSlots.erase(slot);
    } else {
      controller.m_slot = info.playerIndex;
    }
    const char* serial = info.serial[0] != '\0' ? info.serial : nullptr;
    controller.m_gameCubeUseOrdinaryStop = controller.m_isGameCube && serial && "GCP+"sv == serial;
    controller.m_serial = normalize_serial(serial);
    controller.m_name = info.name;
    controller.m_guid = info.guid;
    controller.m_initialPlayerIndex = info.playerIndex;
    // Written once whatever SDL gave it at open: what the pad's lights show then isn't known (Steam Input
    // may have set them; user playtest, Dec 6, 2026: player 1's lights never came on). The input thread
    // keeps them right from then on (pad_cache.cpp, keep_player_lights).
    controller.m_sdlPlayerIndex = -2;
    if (controller.m_isGameCube ||
        (aurora_GetGamepadType(ctrl) == SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_PRO && controller.m_pid == 0x2073)) {
      controller.m_deadZones.emulateTriggers = false;
    }
    controller.m_hasRumble = info.hasRumble;
    controller.m_hasRgbLed = info.hasRgbLed;
    SDL_JoystickID instance = info.instance;
    Log.info("Added controller '{}' (instance {}, vid {:04x}, pid {:04x}, type {})",
             !controller.m_name.empty() ? controller.m_name.c_str() : "unknown", instance, controller.m_vid,
             controller.m_pid, static_cast<int>(aurora_GetGamepadType(ctrl)));
    g_GameControllers[instance] = controller;
    g_settlingPorts = true;
    place_new_controllers();
    g_settlingPorts = false;
    flush_player_indexes();
    return instance;
  }

  return -1;
}

bool refresh_controller(SDL_JoystickID instance) noexcept {
  const auto it = g_GameControllers.find(instance);
  if (it == g_GameControllers.end()) {
    return false;
  }
  // The SDL mapping changed underneath us; drop the cached PAD bindings so they
  // are rebuilt from the new one.
  it->second.m_mappingLoaded = false;
  g_settlingPorts = true;
  if (effective_player_index(it->second) < 0) {
    it->second.m_portSettled = false; // mapped only now: place it like a new one
  }
  place_new_controllers();
  g_settlingPorts = false;
  flush_player_indexes();
  return true;
}

void remove_controller(Uint32 instance) noexcept {
  g_connectSlots.erase(instance);
  if (auto it = g_GameControllers.find(instance); it != g_GameControllers.end()) {
    Log.info("Removed controller '{}' (instance {}) at {} ms",
             !it->second.m_name.empty() ? it->second.m_name.c_str() : "unknown", instance, SDL_GetTicks());
    // Closed on the input thread when it runs (SDL_CloseGamepad takes SDL's controller lock).
    aurora_CloseGamepad(it->second.m_controller);
    // Nobody moves: the others keep their ports. Its port waits for it (place_new_controllers).
    if (const int32_t port = effective_player_index(it->second); port >= 0 && port < PAD_MAX_CONTROLLERS) {
      g_leftPort[port] = controller_identity(it->second);
    }
    g_GameControllers.erase(it);
  }
}

bool is_gamecube(Uint32 instance) noexcept {
  if (auto it = g_GameControllers.find(instance); it != g_GameControllers.end()) {
    return it->second.m_isGameCube;
  }
  return false;
}

int32_t player_index(Uint32 instance) noexcept {
  if (auto it = g_GameControllers.find(instance); it != g_GameControllers.end()) {
    return effective_player_index(it->second);
  }
  return -1;
}

void set_player_index(Uint32 instance, Sint32 index) noexcept {
  if (auto it = g_GameControllers.find(instance); it != g_GameControllers.end()) {
    it->second.m_portSettled = true; // set on purpose (port page, -1 to clear): it stays there
    it->second.m_waitingForPort = false;
    if (index >= 0 && index < PAD_MAX_CONTROLLERS) {
      g_leftPort[index] = {}; // given to this one on purpose: nobody is waiting for it now
    }
    assign_player_index(it->second, index);
  }
}

void move_to_port(Uint32 instance, Sint32 port) noexcept {
  const auto it = g_GameControllers.find(instance);
  if (it == g_GameControllers.end() || port < 0 || port >= PAD_MAX_CONTROLLERS) {
    return;
  }
  const int32_t from = effective_player_index(it->second);
  if (from == port) {
    return;
  }
  g_settlingPorts = true;
  for (auto& [other, controller] : g_GameControllers) {
    if (other != instance && effective_player_index(controller) == port) {
      // Swapped onto the mover's old port (one with none: the lowest free one).
      const int32_t to = from >= 0 ? from : lowest_free_port(port);
      controller.m_portSettled = true;
      controller.m_playerIndex = to;
      Log.info("controller '{}' swapped from port {} to port {}", controller.m_name, port + 1, to + 1);
    }
  }
  it->second.m_portSettled = true;
  it->second.m_waitingForPort = false;
  it->second.m_playerIndex = port;
  g_leftPort[port] = {};
  Log.info("controller '{}' moved from port {} to port {}", it->second.m_name, from + 1, port + 1);
  g_settlingPorts = false;
  flush_player_indexes();
}

void forget_left_controllers() noexcept {
  g_leftPort = {};
  // The spares that waited for a port get one now (the lowest free).
  bool any = false;
  for (auto& [instance, controller] : g_GameControllers) {
    if (controller.m_waitingForPort && effective_player_index(controller) < 0) {
      controller.m_portSettled = false;
      any = true;
    }
  }
  if (any) {
    place_new_controllers();
  }
}

std::string controller_name(Uint32 instance) noexcept {
  if (auto it = g_GameControllers.find(instance); it != g_GameControllers.end()) {
    return it->second.m_name;
  }
  return {};
}

bool controller_has_rumble(Uint32 instance) noexcept {
  if (auto it = g_GameControllers.find(instance); it != g_GameControllers.end()) {
    return it->second.m_hasRumble;
  }
  return false;
}

void controller_rumble(uint32_t instance, uint16_t low_freq_intensity, uint16_t high_freq_intensity,
                       uint16_t duration_ms) noexcept {
  if (auto it = g_GameControllers.find(instance); it != g_GameControllers.end()) {
    // GC Pocket+ has been observed continuing to vibrate after a hard stop;
    // an ordinary stop cleared it. With GAMECUBE_RUMBLE_BRAKE enabled, SDL
    // encodes (0, 1) as adapter command 0, whereas (0, 0) sends command 2.
    // Apply the workaround here so shutdown uses the same stop as PAD calls.
    if (it->second.m_gameCubeUseOrdinaryStop && low_freq_intensity == 0 && high_freq_intensity == 0) {
      high_freq_intensity = 1;
    }
    aurora_RumbleGamepad(it->second.m_controller, low_freq_intensity, high_freq_intensity, duration_ms);
  }
}

void get_device_rumble_intensity(uint16_t* low_freq_intensity, uint16_t* high_freq_intensity) noexcept {
  ensure_port_preferences_loaded();
  *low_freq_intensity = g_devicePreference.rumbleIntensityLow;
  *high_freq_intensity = g_devicePreference.rumbleIntensityHigh;
}

void set_device_rumble_intensity(const uint16_t low_freq_intensity, const uint16_t high_freq_intensity) noexcept {
  ensure_port_preferences_loaded();
  g_devicePreference.rumbleIntensityLow = low_freq_intensity;
  g_devicePreference.rumbleIntensityHigh = high_freq_intensity;
  save_port_preferences();
}

uint32_t controller_count() noexcept { return g_GameControllers.size(); }

void initialize() noexcept {
  /* Make sure we initialize everything input related now, this will automatically add all of the connected controllers
   * as expected */
  AURORA_ASSERT(SDL_Init(SDL_INIT_HAPTIC | SDL_INIT_JOYSTICK | SDL_INIT_GAMEPAD | SDL_INIT_SENSOR),
                "Failed to initialize SDL subsystems: {}", SDL_GetError());

  int count = 0;
  if (SDL_JoystickID* ids = SDL_GetGamepads(&count)) {
    for (int i = 0; i < count; ++i) {
      g_connectSlots[ids[i]] = SDL_GetGamepadPlayerIndexForID(ids[i]);
    }
    SDL_free(ids);
  }
}

struct MouseStatus {
  float scrollX;
  float scrollY;
  float pointerX;
  float pointerY;
  bool pointerValid;
};

static MouseStatus g_MouseStatus;

void set_mouse_pointer(float x, float y, bool valid) noexcept {
	g_MouseStatus.pointerX = x;
	g_MouseStatus.pointerY = y;
	g_MouseStatus.pointerValid = valid;
}


bool get_mouse_pointer(float* x, float* y) noexcept {
	*x = g_MouseStatus.pointerX;
	*y = g_MouseStatus.pointerY;
	return g_MouseStatus.pointerValid;
}


void set_mouse_scroll(const float scrollX, const float scrollY) noexcept {
  g_MouseStatus.scrollX = scrollX;
  g_MouseStatus.scrollY = scrollY;
}

void get_mouse_scroll(float* scrollX, float* scrollY) noexcept {
  *scrollX = g_MouseStatus.scrollX;
  *scrollY = g_MouseStatus.scrollY;
}

void shutdown() noexcept {
	set_mouse_pointer(0, 0, false);

  if (g_wpadShutdown) {
    g_wpadShutdown();
  }
  // Upon shutdown we want to ensure all controllers are in a default state, so force all rumble supporting controllers
  // to shut off their rumble motors.
  for (const auto& controller : g_GameControllers) {
    if (!controller.second.m_hasRumble) {
      continue;
    }
    controller_rumble(controller.first, 0, 0, 0);
  }
  device::shutdown();
}
} // namespace aurora::gamepad
