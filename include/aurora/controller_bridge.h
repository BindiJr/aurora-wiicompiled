#ifndef AURORA_CONTROLLER_BRIDGE_H
#define AURORA_CONTROLLER_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>

// Controller bridge (WiiCompiled docs/8-player/72, controller-bridge/README.md): a Raspberry Pi Pico 2 W running
// the bridge firmware holds the Bluetooth controllers and sends their state over USB serial. With the bridge on,
// aurora finds the module (USB vendor 2E8A, then the firmware's HELLO frame), and every controller on it becomes
// an SDL virtual gamepad on the input thread, so the rest of the program sees an ordinary gamepad: buttons,
// sticks, triggers, rumble (sent back as a RUMBLE frame) and the player number (a PLAYER frame).
// Off by default. AURORA_CONTROLLER_BRIDGE=1 in the environment turns it on at start; =0 keeps it off whatever
// is set here.

#ifdef __cplusplus
extern "C" {
#endif

void aurora_controller_bridge_set_enabled(bool on);
bool aurora_controller_bridge_enabled(void);
// One line for a settings page, e.g. "Pico on COM3: 1 controller" or "looking for a Pico". Returns the number of
// controllers the module reports.
int aurora_controller_bridge_status(char* text, size_t size);

#ifdef __cplusplus
}
#endif

#endif
