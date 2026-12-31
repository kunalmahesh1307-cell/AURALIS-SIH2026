# AURALIS — Hardware Architecture

## Target board family
Radxa ZERO 3W / ZERO 3E (Rockchip RK3566, quad-core Cortex-A55 up to 1.6 GHz). Both variants share the same compute platform and support the same ARM64 software path.

- **ZERO 3W:** onboard Wi-Fi 6 / Bluetooth; choose when wireless networking is preferred.
- **ZERO 3E:** Gigabit Ethernet; choose when wired networking is preferred.
- **Recommended memory:** 4 GB RAM. Avoid 1 GB; 2 GB is not preferred for the dual-model runtime.
- **Power:** stable 5V/2A minimum.
- **Boot/storage:** microSD supported; use a reliable 32 GB card for OS, Python and model assets.
- **Audio:** USB audio interface / USB microphone and USB playback device are the assumed path. I2S codec wiring is not yet configured.

Official board preparation and specs: https://docs.radxa.com/en/zero/zero3

## Software deployment
See [Radxa deployment guide](../docs/RADXA_DEPLOYMENT.md). The repository includes a Debian 12 ARM64 installer and headless dual-model runner. DFN2 is primary; GTCRN is selectable backup. The optional stateful streaming bridge is currently DFN2-only.

## Validation boundary
The laptop software prototype is verified; the Radxa package is prepared but not tested on physical hardware. USB audio compatibility, ARM64 dependencies, actual inference, thermal behaviour and real-time performance must be confirmed on the purchased board. A hardware architecture is not a completed physical prototype until assembled and measured.

AURALIS is digital AI speech enhancement, not a physical closed-loop ANC system.
