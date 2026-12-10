#pragma once

// The controller input thread and its snapshot (lib/input/pad_cache.cpp).
//
// SDL guards every controller call with one lock, and its device scan holds that lock: with the
// DirectInput backend on, every plug or unplug of any device re-enumerates DirectInput, about
// 110-320 ms. Running that scan in SDL's event pump on the game thread froze races whenever a
// controller connected or dropped out (Dec 3, 2026 trace: 120-320 ms stalls, a 1.2 s one on a connect).
//
// With the thread running, SDL's controllers are updated there (about 1000 times a second), new
// controllers are opened there, and after each update every open gamepad's buttons, axes and
// enabled sensors are copied into a snapshot. The functions below read that snapshot and never
// take SDL's lock, so the game thread can't be held up by a device scan. Each one has the same
// signature and meaning as the SDL function it is named after, and falls back to it when the
// thread isn't running or the gamepad isn't in the snapshot yet (just opened on another thread).
// AURORA_INPUT_THREAD=0 keeps SDL's own updates in the event pump instead.

#include <SDL3/SDL_gamepad.h>
#include <SDL3/SDL_guid.h>
#include <SDL3/SDL_power.h>
#include <SDL3/SDL_sensor.h>

#ifdef __cplusplus
extern "C" {
#endif

// What aurora reads about a gamepad at connect, read on the input thread right after it opened it.
typedef struct AuroraOpenedGamepad {
  Uint16 vendor;
  Uint16 product;
  int playerIndex;
  SDL_JoystickID instance;
  bool hasRumble;
  bool hasRgbLed;
  char name[128];
  char path[260];
  char serial[128];
  char guid[33];
} AuroraOpenedGamepad;

// Starts the thread (aurora calls this once controllers are initialized). Idempotent.
void aurora_pad_cache_start(void);
// Stops and joins the thread. Idempotent.
void aurora_pad_cache_stop(void);
// Whether the thread is running (SDL's own joystick updates in the event pump are off then).
bool aurora_pad_cache_active(void);
// Whether the input thread is still opening this newly connected gamepad. Opening one takes SDL's
// lock for 100 ms or more (HIDAPI handshakes, DirectInput), so the event pump holds back its
// "gamepad added" until this turns false: aurora's own open is then only a reference count.
bool aurora_pad_cache_opening(SDL_JoystickID instance_id);
// The instance ids of the gamepads in the snapshot (connected and open in SDL), up to max_ids of them;
// returns how many there are, or -1 when the thread isn't running. The event pump checks its own list
// against this, in case SDL's event queue dropped a "gamepad added" or "removed" (audit B3).
int aurora_pad_cache_gamepad_ids(SDL_JoystickID* ids, int max_ids);

bool aurora_GetGamepadButton(SDL_Gamepad* gamepad, SDL_GamepadButton button);
Sint16 aurora_GetGamepadAxis(SDL_Gamepad* gamepad, SDL_GamepadAxis axis);
SDL_Gamepad* aurora_GetGamepadFromID(SDL_JoystickID instance_id);
SDL_JoystickID aurora_GetGamepadID(SDL_Gamepad* gamepad);
// Sensor data as of the last update; false when the sensor isn't enabled (as SDL).
bool aurora_GetGamepadSensorData(SDL_Gamepad* gamepad, SDL_SensorType type, float* data, int num_values);
// Fixed per device; cached because they're asked for on every pad read.
SDL_GamepadButtonLabel aurora_GetGamepadButtonLabel(SDL_Gamepad* gamepad, SDL_GamepadButton button);
SDL_GamepadType aurora_GetGamepadType(SDL_Gamepad* gamepad);
bool aurora_GamepadHasSensor(SDL_Gamepad* gamepad, SDL_SensorType type);
// Queued for the input thread when it runs; true when the gamepad has the sensor (SDL's own answer
// for a working sensor). Its data shows up in aurora_GetGamepadSensorData within a millisecond.
bool aurora_SetGamepadSensorEnabled(SDL_Gamepad* gamepad, SDL_SensorType type, bool enabled);
// SDL_GetGamepadGUIDForID(SDL_GetGamepadID(gamepad)), from the snapshot.
SDL_GUID aurora_GetGamepadGUID(SDL_Gamepad* gamepad);
Uint16 aurora_GetGamepadVendor(SDL_Gamepad* gamepad);
Uint16 aurora_GetGamepadProduct(SDL_Gamepad* gamepad);
// The gamepad's name, read once on the input thread; valid for the rest of the session.
const char* aurora_GetGamepadName(SDL_Gamepad* gamepad);
// Sets SDL's player index (which drives player LEDs): queued for the input thread when it runs.
void aurora_SetGamepadPlayerIndex(SDL_Gamepad* gamepad, int player_index);
// Writes every gamepad's player lights again, in about delay_ms (something outside the game, such as
// Steam Input switching layouts, may have changed them).
void aurora_ReassertPlayerLights(unsigned delay_ms);
// The gamepad the input thread opened for this newly connected device, handed over with its reference
// (aurora closes it with aurora_CloseGamepad) and its details; nullptr when the thread isn't running
// or couldn't open it (then SDL_OpenGamepad as before).
SDL_Gamepad* aurora_TakeOpenedGamepad(SDL_JoystickID instance_id, AuroraOpenedGamepad* info);
// Releases aurora's reference: queued for the input thread when it runs (SDL_CloseGamepad takes
// SDL's controller lock), closed right away otherwise.
void aurora_CloseGamepad(SDL_Gamepad* gamepad);
// Battery state and percentage (-1 when unknown) as of the last update.
SDL_PowerState aurora_GetGamepadPowerInfo(SDL_Gamepad* gamepad, int* percent);
// Queued for the input thread, which sends it within a millisecond; returns true when queued.
bool aurora_RumbleGamepad(SDL_Gamepad* gamepad, Uint16 low_frequency_rumble, Uint16 high_frequency_rumble,
                          Uint32 duration_ms);
// Sets an RGB light (SDL_SetGamepadLED): queued for the input thread when it runs, as rumble (SDL's
// call takes SDL's controller lock and waits on the pad, 100-280 ms seen on the game thread).
bool aurora_SetGamepadLED(SDL_Gamepad* gamepad, Uint8 red, Uint8 green, Uint8 blue);

// Connection health (diagnostic, off by default): with it on, the input thread times every report each
// gamepad sends (SDL_EVENT_GAMEPAD_UPDATE_COMPLETE, which is otherwise switched off) and how long its own
// pass takes (a stall there freezes every pad's input). Readers take the numbers since their last take.
typedef struct AuroraPadHealth {
  Uint32 reports;         // reports in the window
  Uint32 avgIntervalUs;   // mean time between reports
  Uint32 maxIntervalUs;   // longest time between two reports
  Uint32 spikes;          // gaps over 25 ms (a lag spike: two frames without news from the pad)
  Uint32 gaps;            // gaps over 250 ms (input frozen, a near-disconnect)
  Uint32 sinceLastUs;     // time since the pad's last report, at the take
} AuroraPadHealth;
void aurora_pad_health_enable(bool on);
bool aurora_pad_health_enabled(void);
// The window for this gamepad (by instance id) since the last take; false when it has no reports yet.
bool aurora_pad_health_take(SDL_JoystickID instance_id, AuroraPadHealth* out);
// The input thread's longest pass (input, opens, snapshot, rumble, lights) since the last take, in us.
Uint32 aurora_pad_health_take_loop_max_us(void);
// Wireless-friendly output (off by default): a rumble that only repeats one still running is not sent
// again, and a pad gets at most one rumble write per 50 ms (the newest wins; a stop always goes out).
// Fewer output reports leave a Bluetooth link more room for the pad's input reports.
void aurora_pad_set_wireless_friendly(bool on);

#ifdef __cplusplus
}
#endif
