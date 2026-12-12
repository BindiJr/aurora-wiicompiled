#pragma once

#include <SDL3/SDL_joystick.h>

#include <cstddef>

// The input thread's side of the controller bridge (include/aurora/controller_bridge.h).
namespace aurora::input::bridge {

// Once per pass of the input thread, before SDL_UpdateJoysticks: attaches and detaches the virtual gamepads and
// writes the newest state into them. Costs one atomic read while the bridge has never been on.
void poll();
// When the input thread ends: detaches the virtual gamepads and stops the serial thread.
void stop();
// For a virtual gamepad of the bridge: its controller's Bluetooth address as the serial and
// "bridge/<module id>/<handle>" as the path (SDL has neither for a virtual device), so a reconnect is
// recognised as the same controller. False for every other gamepad; the strings are then left alone.
bool identity(SDL_JoystickID id, char* path, size_t pathSize, char* serial, size_t serialSize);

} // namespace aurora::input::bridge
