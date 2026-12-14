// Controller bridge source (include/aurora/controller_bridge.h; WiiCompiled controller-bridge/README.md has the
// wire format). Two threads:
//   - the serial thread (here): finds the module's COM port, reads and checks frames, keeps the newest state of
//     each controller, writes the frames the input thread queued (RUMBLE, PLAYER). It never calls SDL's joystick
//     functions.
//   - aurora's input thread (pad_cache.cpp calls poll()): attaches / detaches one SDL virtual gamepad per
//     controller and copies the newest state into it, right before SDL_UpdateJoysticks reads it.
#include "controller_bridge.hpp"

#include <aurora/controller_bridge.h>

#include <SDL3/SDL.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace aurora::input::bridge {
namespace {

constexpr int kMaxPads = 4; // per module (the firmware's limit); one module in this stage
constexpr uint8_t kSync = 0xB5;
constexpr uint8_t kHello = 0x01, kPadUp = 0x02, kPadState = 0x03, kPadDown = 0x04;
constexpr uint8_t kRumble = 0x81, kPlayer = 0x82;

// What the module last said about one controller. Guarded by g_mutex.
struct Wire {
  bool up = false;
  uint32_t upCount = 0; // +1 per PAD_UP: a quick down/up is still seen as a new connection
  uint32_t stateCount = 0;
  uint8_t address[6]{};
  uint16_t vendor = 0, product = 0;
  char name[32]{};
  uint32_t buttons = 0;
  int16_t axes[4]{};
  uint16_t triggers[2]{};
};

std::mutex g_mutex;
std::array<Wire, kMaxPads> g_wire;        // g_mutex
std::vector<uint8_t> g_out;               // g_mutex: frames for the module
bool g_connected = false;                 // g_mutex: HELLO seen on the open port
uint64_t g_moduleId = 0;                  // g_mutex
std::string g_port;                       // g_mutex: e.g. "COM3", empty while looking

std::atomic<bool> g_enabled{false};
std::atomic<bool> g_started{false}; // the serial thread exists
std::atomic<bool> g_quit{false};
std::thread g_serial;

uint8_t crc8(const uint8_t* bytes, size_t length) {
  uint8_t crc = 0;
  for (size_t i = 0; i < length; ++i) {
    crc ^= bytes[i];
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc & 0x80u) != 0 ? static_cast<uint8_t>((crc << 1) ^ 0x07u) : static_cast<uint8_t>(crc << 1);
    }
  }
  return crc;
}

// Queues one frame for the module (any thread).
void queue_frame(uint8_t type, const uint8_t* payload, uint8_t length) {
  uint8_t frame[72];
  frame[0] = kSync;
  frame[1] = static_cast<uint8_t>(length + 1u);
  frame[2] = type;
  std::memcpy(&frame[3], payload, length);
  frame[3u + length] = crc8(&frame[1], length + 2u);
  std::lock_guard lock(g_mutex);
  if (g_connected && g_out.size() < 4096) {
    g_out.insert(g_out.end(), frame, frame + length + 4u);
  }
}

uint16_t read16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }

void all_down_locked() {
  for (Wire& w : g_wire) {
    w.up = false;
  }
  g_connected = false;
  g_out.clear();
}

// One checked frame from the module.
void on_frame(uint8_t type, const uint8_t* p, size_t n) {
  std::lock_guard lock(g_mutex);
  if (type == kHello && n == 19) {
    g_connected = true;
    std::memcpy(&g_moduleId, &p[4], 8);
    return;
  }
  if (!g_connected || n < 1 || p[0] >= kMaxPads) {
    return;
  }
  Wire& w = g_wire[p[0]];
  if (type == kPadUp && n >= 12 && n == 12u + p[11] && p[11] < sizeof(w.name)) {
    w = Wire{.up = true, .upCount = w.upCount + 1, .stateCount = w.stateCount + 1};
    std::memcpy(w.address, &p[1], 6);
    w.vendor = read16(&p[7]);
    w.product = read16(&p[9]);
    std::memcpy(w.name, &p[12], p[11]);
  } else if (type == kPadState && n == 24 && w.up) {
    w.buttons = static_cast<uint32_t>(read16(&p[7])) | (static_cast<uint32_t>(read16(&p[9])) << 16);
    for (int i = 0; i < 4; ++i) {
      w.axes[i] = static_cast<int16_t>(read16(&p[11 + i * 2]));
    }
    w.triggers[0] = read16(&p[19]);
    w.triggers[1] = read16(&p[21]);
    ++w.stateCount;
  } else if (type == kPadDown && (n == 2 || n == 3)) { // 3 from firmware 0.2 on (the HCI reason)
    w.up = false;
  }
}

// Frames out of a byte stream; garbage, bad lengths and bad CRCs are skipped a byte at a time.
struct Decoder {
  std::vector<uint8_t> buffer;
  bool sawFrame = false;

  void feed(const uint8_t* bytes, size_t length) {
    buffer.insert(buffer.end(), bytes, bytes + length);
    size_t at = 0;
    while (true) {
      while (at < buffer.size() && buffer[at] != kSync) {
        ++at;
      }
      if (buffer.size() - at < 2) {
        break;
      }
      const size_t body = buffer[at + 1];
      if (body < 1 || body > 65) {
        ++at;
        continue;
      }
      if (buffer.size() - at < body + 3) {
        break;
      }
      if (crc8(&buffer[at + 1], body + 1) != buffer[at + 2 + body]) {
        ++at;
        continue;
      }
      sawFrame = true;
      on_frame(buffer[at + 2], &buffer[at + 3], body - 1);
      at += body + 3;
    }
    buffer.erase(buffer.begin(), buffer.begin() + static_cast<ptrdiff_t>(at));
  }
};

#if defined(_WIN32)
// COM ports of USB devices with vendor 2E8A (Raspberry Pi), from the registry's device list. Entries of devices
// that are not plugged in are listed too; opening them fails, which is how they drop out.
std::vector<std::string> pico_ports() {
  std::vector<std::string> ports;
  HKEY usb = nullptr;
  if (::RegOpenKeyExA(HKEY_LOCAL_MACHINE, "SYSTEM\\CurrentControlSet\\Enum\\USB", 0, KEY_READ, &usb) != ERROR_SUCCESS) {
    return ports;
  }
  char device[256];
  for (DWORD i = 0;; ++i) {
    DWORD size = sizeof(device);
    if (::RegEnumKeyExA(usb, i, device, &size, nullptr, nullptr, nullptr, nullptr) != ERROR_SUCCESS) {
      break;
    }
    if (::_strnicmp(device, "VID_2E8A", 8) != 0) {
      continue;
    }
    HKEY dev = nullptr;
    if (::RegOpenKeyExA(usb, device, 0, KEY_READ, &dev) != ERROR_SUCCESS) {
      continue;
    }
    char instance[256];
    for (DWORD j = 0;; ++j) {
      DWORD instanceSize = sizeof(instance);
      if (::RegEnumKeyExA(dev, j, instance, &instanceSize, nullptr, nullptr, nullptr, nullptr) != ERROR_SUCCESS) {
        break;
      }
      const std::string key = std::string(instance) + "\\Device Parameters";
      char port[32]{};
      DWORD portSize = sizeof(port) - 1;
      if (::RegGetValueA(dev, key.c_str(), "PortName", RRF_RT_REG_SZ, nullptr, port, &portSize) == ERROR_SUCCESS &&
          ::_strnicmp(port, "COM", 3) == 0) {
        ports.emplace_back(port);
      }
    }
    ::RegCloseKey(dev);
  }
  ::RegCloseKey(usb);
  return ports;
}

HANDLE open_port(const std::string& port) {
  const std::string path = "\\\\.\\" + port;
  HANDLE h = ::CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    return h;
  }
  DCB dcb{};
  dcb.DCBlength = sizeof(dcb);
  if (::GetCommState(h, &dcb)) {
    dcb.BaudRate = CBR_115200; // ignored by USB CDC; never 1200, which reboots a Pico into its boot loader
    dcb.ByteSize = 8;
    dcb.Parity = NOPARITY;
    dcb.StopBits = ONESTOPBIT;
    dcb.fBinary = TRUE;
    dcb.fDtrControl = DTR_CONTROL_ENABLE; // "a program has the port open": the module then starts with HELLO
    dcb.fRtsControl = RTS_CONTROL_ENABLE;
    dcb.fOutxCtsFlow = dcb.fOutxDsrFlow = dcb.fOutX = dcb.fInX = FALSE;
    ::SetCommState(h, &dcb);
  }
  // A read returns with what has arrived, or after 2 ms with nothing.
  COMMTIMEOUTS timeouts{};
  timeouts.ReadIntervalTimeout = MAXDWORD;
  timeouts.ReadTotalTimeoutMultiplier = MAXDWORD;
  timeouts.ReadTotalTimeoutConstant = 2;
  timeouts.WriteTotalTimeoutConstant = 50;
  ::SetCommTimeouts(h, &timeouts);
  ::EscapeCommFunction(h, SETDTR);
  return h;
}

void serial_thread() {
  HANDLE port = INVALID_HANDLE_VALUE;
  std::string portName;
  Decoder decoder;
  Uint64 openedMs = 0, lastFrameMs = 0, nextScanMs = 0;
  bool hello = false;
  std::vector<std::pair<std::string, Uint64>> skip; // ports that gave no HELLO, and until when to leave them

  const auto close_port = [&] {
    if (port != INVALID_HANDLE_VALUE) {
      ::CloseHandle(port);
      port = INVALID_HANDLE_VALUE;
    }
    std::lock_guard lock(g_mutex);
    all_down_locked();
    g_port.clear();
  };

  while (!g_quit.load(std::memory_order_acquire)) {
    const Uint64 now = SDL_GetTicks();
    if (!g_enabled.load(std::memory_order_acquire)) {
      close_port();
      SDL_Delay(100);
      continue;
    }
    if (port == INVALID_HANDLE_VALUE) {
      if (now < nextScanMs) {
        SDL_Delay(50);
        continue;
      }
      nextScanMs = now + 1000;
      for (const std::string& candidate : pico_ports()) {
        bool skipped = false;
        for (const auto& [name, until] : skip) {
          skipped = skipped || (name == candidate && now < until);
        }
        if (skipped) {
          continue;
        }
        port = open_port(candidate);
        if (port != INVALID_HANDLE_VALUE) {
          portName = candidate;
          decoder = Decoder{};
          hello = false;
          openedMs = lastFrameMs = now;
          break;
        }
      }
      continue;
    }

    uint8_t bytes[512];
    DWORD got = 0;
    if (!::ReadFile(port, bytes, sizeof(bytes), &got, nullptr)) {
      close_port(); // unplugged
      continue;
    }
    if (got != 0) {
      decoder.sawFrame = false;
      decoder.feed(bytes, got);
      if (decoder.sawFrame) {
        lastFrameMs = now;
      }
      if (!hello) {
        std::lock_guard lock(g_mutex);
        if (g_connected) {
          hello = true;
          g_port = portName;
        }
      }
    }
    // Not our firmware (no HELLO in 2 s), or it went quiet (4 heartbeats a second are expected): let go.
    if ((!hello && now - openedMs > 2000) || (hello && now - lastFrameMs > 2000)) {
      if (!hello) {
        skip.emplace_back(portName, now + 10000);
      }
      close_port();
      continue;
    }
    std::vector<uint8_t> out;
    {
      std::lock_guard lock(g_mutex);
      out.swap(g_out);
    }
    if (!out.empty()) {
      DWORD wrote = 0;
      ::WriteFile(port, out.data(), static_cast<DWORD>(out.size()), &wrote, nullptr);
    }
  }
  close_port();
}
#else
void serial_thread() {} // Windows only for now
#endif

// ----- input thread --------------------------------------------------------------------------------------------

struct Virtual {
  int handle = 0;
  SDL_JoystickID id = 0;
  SDL_Joystick* joystick = nullptr;
  uint32_t upCount = 0, stateCount = 0;
  uint8_t address[6]{};
  uint64_t moduleId = 0;
};
std::array<Virtual, kMaxPads> g_virtual;

bool SDLCALL on_rumble(void* userdata, Uint16 low, Uint16 high) {
  const auto* v = static_cast<const Virtual*>(userdata);
  // RUMBLE: handle, weak, strong, duration ms. SDL ends a rumble by calling this with zeros and sends a lasting one
  // again every 2 s, so 2.5 s only matters if this program stops.
  const bool on = low != 0 || high != 0;
  const uint8_t p[5] = {static_cast<uint8_t>(v->handle), static_cast<uint8_t>(high >> 8), static_cast<uint8_t>(low >> 8),
                        static_cast<uint8_t>(on ? 2500 & 0xFF : 0), static_cast<uint8_t>(on ? 2500 >> 8 : 0)};
  queue_frame(kRumble, p, sizeof(p));
  return true;
}

void SDLCALL on_player_index(void* userdata, int playerIndex) {
  const auto* v = static_cast<const Virtual*>(userdata);
  const uint8_t p[2] = {static_cast<uint8_t>(v->handle),
                        static_cast<uint8_t>(playerIndex >= 0 && playerIndex < 12 ? playerIndex + 1 : 0)};
  queue_frame(kPlayer, p, sizeof(p));
}

void detach(Virtual& v) {
  if (v.joystick != nullptr) {
    SDL_CloseJoystick(v.joystick);
    v.joystick = nullptr;
  }
  if (v.id != 0) {
    SDL_DetachVirtualJoystick(v.id);
    v.id = 0;
  }
}

constexpr uint32_t bit(int n) { return 1u << n; }

void attach(Virtual& v, const Wire& w, uint64_t moduleId) {
  SDL_VirtualJoystickDesc desc;
  SDL_INIT_INTERFACE(&desc);
  desc.type = SDL_JOYSTICK_TYPE_GAMEPAD;
  desc.vendor_id = w.vendor; // the real controller's, so SDL knows its kind (button labels, type)
  desc.product_id = w.product;
  desc.naxes = SDL_GAMEPAD_AXIS_COUNT;
  desc.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
  desc.button_mask = bit(SDL_GAMEPAD_BUTTON_SOUTH) | bit(SDL_GAMEPAD_BUTTON_EAST) | bit(SDL_GAMEPAD_BUTTON_WEST) |
                     bit(SDL_GAMEPAD_BUTTON_NORTH) | bit(SDL_GAMEPAD_BUTTON_BACK) | bit(SDL_GAMEPAD_BUTTON_GUIDE) |
                     bit(SDL_GAMEPAD_BUTTON_START) | bit(SDL_GAMEPAD_BUTTON_LEFT_STICK) |
                     bit(SDL_GAMEPAD_BUTTON_RIGHT_STICK) | bit(SDL_GAMEPAD_BUTTON_LEFT_SHOULDER) |
                     bit(SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER) | bit(SDL_GAMEPAD_BUTTON_DPAD_UP) |
                     bit(SDL_GAMEPAD_BUTTON_DPAD_DOWN) | bit(SDL_GAMEPAD_BUTTON_DPAD_LEFT) |
                     bit(SDL_GAMEPAD_BUTTON_DPAD_RIGHT) | bit(SDL_GAMEPAD_BUTTON_MISC1);
  desc.axis_mask = bit(SDL_GAMEPAD_AXIS_LEFTX) | bit(SDL_GAMEPAD_AXIS_LEFTY) | bit(SDL_GAMEPAD_AXIS_RIGHTX) |
                   bit(SDL_GAMEPAD_AXIS_RIGHTY) | bit(SDL_GAMEPAD_AXIS_LEFT_TRIGGER) | bit(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER);
  desc.name = w.name[0] != '\0' ? w.name : "Bridge controller";
  desc.userdata = &v;
  desc.Rumble = on_rumble;
  desc.SetPlayerIndex = on_player_index;
  v.upCount = w.upCount;
  v.stateCount = w.stateCount - 1; // the first state is written below
  v.moduleId = moduleId;
  std::memcpy(v.address, w.address, 6);
  v.id = SDL_AttachVirtualJoystick(&desc);
  if (v.id == 0) {
    return;
  }
  v.joystick = SDL_OpenJoystick(v.id);
  if (v.joystick == nullptr) {
    detach(v);
  }
}

void apply(Virtual& v, const Wire& w) {
  // Bridge button bits (controller-bridge/README.md) to SDL's. Trigger clicks (bits 6, 7) have no SDL button.
  static constexpr std::pair<int, SDL_GamepadButton> kButtons[] = {
      {0, SDL_GAMEPAD_BUTTON_SOUTH},          {1, SDL_GAMEPAD_BUTTON_EAST},
      {2, SDL_GAMEPAD_BUTTON_WEST},           {3, SDL_GAMEPAD_BUTTON_NORTH},
      {4, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER},  {5, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER},
      {8, SDL_GAMEPAD_BUTTON_LEFT_STICK},     {9, SDL_GAMEPAD_BUTTON_RIGHT_STICK},
      {10, SDL_GAMEPAD_BUTTON_DPAD_UP},       {11, SDL_GAMEPAD_BUTTON_DPAD_DOWN},
      {12, SDL_GAMEPAD_BUTTON_DPAD_RIGHT},    {13, SDL_GAMEPAD_BUTTON_DPAD_LEFT},
      {14, SDL_GAMEPAD_BUTTON_GUIDE},         {15, SDL_GAMEPAD_BUTTON_BACK},
      {16, SDL_GAMEPAD_BUTTON_START},         {17, SDL_GAMEPAD_BUTTON_MISC1},
  };
  for (const auto& [from, to] : kButtons) {
    SDL_SetJoystickVirtualButton(v.joystick, to, (w.buttons & bit(from)) != 0);
  }
  // Sticks: -512..511 to -32768..32767. Triggers: 0..1023 over the whole axis, which SDL reads as 0..32767.
  static constexpr SDL_GamepadAxis kSticks[] = {SDL_GAMEPAD_AXIS_LEFTX, SDL_GAMEPAD_AXIS_LEFTY, SDL_GAMEPAD_AXIS_RIGHTX,
                                                SDL_GAMEPAD_AXIS_RIGHTY};
  for (int i = 0; i < 4; ++i) {
    const int value = SDL_clamp(static_cast<int>(w.axes[i]) * 64, -32768, 32767);
    SDL_SetJoystickVirtualAxis(v.joystick, kSticks[i], static_cast<Sint16>(value));
  }
  for (int i = 0; i < 2; ++i) {
    const int value = -32768 + SDL_min(static_cast<int>(w.triggers[i]), 1023) * 65535 / 1023;
    SDL_SetJoystickVirtualAxis(v.joystick, i == 0 ? SDL_GAMEPAD_AXIS_LEFT_TRIGGER : SDL_GAMEPAD_AXIS_RIGHT_TRIGGER,
                               static_cast<Sint16>(value));
  }
  v.stateCount = w.stateCount;
}

void start_once() {
  static std::once_flag once;
  std::call_once(once, [] {
    for (int i = 0; i < kMaxPads; ++i) {
      g_virtual[i].handle = i;
    }
    g_serial = std::thread(serial_thread);
    g_started.store(true, std::memory_order_release);
  });
}

// AURORA_CONTROLLER_BRIDGE: 1 on at start, 0 off whatever is set later.
int env_switch() {
  static const int value = [] {
    const char* v = SDL_getenv("AURORA_CONTROLLER_BRIDGE");
    return v == nullptr ? -1 : std::strcmp(v, "1") == 0 ? 1 : std::strcmp(v, "0") == 0 ? 0 : -1;
  }();
  return value;
}

} // namespace

void poll() {
  static const bool envOn = [] {
    if (env_switch() == 1) {
      g_enabled.store(true, std::memory_order_release);
    }
    return true;
  }();
  (void)envOn;
  if (g_enabled.load(std::memory_order_acquire)) {
    start_once();
  }
  if (!g_started.load(std::memory_order_acquire)) {
    return;
  }
  std::array<Wire, kMaxPads> wire;
  uint64_t moduleId;
  {
    std::lock_guard lock(g_mutex);
    wire = g_wire;
    moduleId = g_moduleId;
  }
  const bool enabled = g_enabled.load(std::memory_order_acquire);
  for (int i = 0; i < kMaxPads; ++i) {
    Virtual& v = g_virtual[i];
    const Wire& w = wire[i];
    const bool want = enabled && w.up;
    if (v.id != 0 && (!want || v.upCount != w.upCount)) {
      detach(v);
    }
    if (want && v.id == 0) {
      attach(v, w, moduleId);
    }
    if (v.id != 0 && v.stateCount != w.stateCount) {
      apply(v, w);
    }
  }
}

void stop() {
  for (Virtual& v : g_virtual) {
    detach(v);
  }
  if (g_started.exchange(false)) {
    g_quit.store(true, std::memory_order_release);
    if (g_serial.joinable()) {
      g_serial.join();
    }
  }
}

bool identity(SDL_JoystickID id, char* path, size_t pathSize, char* serial, size_t serialSize) {
  for (const Virtual& v : g_virtual) {
    if (v.id != 0 && v.id == id) {
      const uint8_t* a = v.address;
      SDL_snprintf(serial, serialSize, "%02X:%02X:%02X:%02X:%02X:%02X", a[0], a[1], a[2], a[3], a[4], a[5]);
      SDL_snprintf(path, pathSize, "bridge/%016llX/%d", static_cast<unsigned long long>(v.moduleId), v.handle);
      return true;
    }
  }
  return false;
}

} // namespace aurora::input::bridge

extern "C" {

void aurora_controller_bridge_set_enabled(bool on) {
  using namespace aurora::input::bridge;
  g_enabled.store(on && env_switch() != 0, std::memory_order_release);
}

bool aurora_controller_bridge_enabled(void) {
  return aurora::input::bridge::g_enabled.load(std::memory_order_acquire);
}

int aurora_controller_bridge_status(char* text, size_t size) {
  using namespace aurora::input::bridge;
  int pads = 0;
  std::string port;
  bool connected;
  {
    std::lock_guard lock(g_mutex);
    connected = g_connected;
    port = g_port;
    for (const Wire& w : g_wire) {
      pads += w.up ? 1 : 0;
    }
  }
  if (text != nullptr && size != 0) {
    if (!g_enabled.load(std::memory_order_acquire)) {
      SDL_snprintf(text, size, "off");
    } else if (!connected || port.empty()) {
      SDL_snprintf(text, size, "looking for a Pico");
    } else {
      SDL_snprintf(text, size, "Pico on %s: %d controller%s", port.c_str(), pads, pads == 1 ? "" : "s");
    }
  }
  return pads;
}

} // extern "C"
