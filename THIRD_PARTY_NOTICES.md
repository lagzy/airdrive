# Third-party notices

AirDrive includes or builds on the following open-source work. Their licenses
apply to the respective portions; AirDrive itself is MIT-licensed (see
`LICENSE`).

## OpenSky

AirDrive's local command layer, workflow semantics, numbered-control layout,
streaming voice/trust concepts, and the multilingual command phrases in
`phrases.json` are adapted from **Opensky 0.9.4**
(https://github.com/saadkamal/opensky). Opensky is distributed under the MIT
License:

```text
MIT License

Copyright (c) 2026 Saad Kamal and Opensky contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Freefall

Portions of the engine core in `airdrive/core/` are derived from **Freefall**
(https://github.com/walidboulanouar/freefall), Copyright (c) 2026 Freefall
contributors, distributed under the MIT License. The full MIT permission text
appears in `LICENSE`.

## Pi coding-agent harness

AirDrive uses the **Pi** coding-agent SDK packages
`@earendil-works/pi-coding-agent`, `@earendil-works/pi-ai`, and `typebox`
(installed from npm by `install.ps1` on Windows or `install.sh` on Linux into
`airdrive/pi_runtime/node_modules`, not vendored in this repository). All
three packages declare the MIT License; their full license texts ship with
their npm packages.

## Speech models

Local speech-to-text weights are not bundled in this repository; `services/download_models.py`
downloads them on request from Hugging Face:

- **Cohere Transcribe 2.0** int8 sherpa-onnx export (`sakurasui/cohere-transcribe-2.0-sherpa-onnx-int8`):
  Cohere Labs / Cohere Transcribe 2.0, Apache-2.0; ONNX export by LucaR84 and
  sherpa-onnx wrapping scripts, Apache-2.0.
- **NVIDIA Parakeet TDT 0.6B v2** int8 sherpa-onnx export
  (`csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8`): NVIDIA weights
  licensed CC BY 4.0; ONNX export by the sherpa-onnx project (Apache-2.0).
  NVIDIA does not endorse this package.
- **GigaAM-v4 RNN-T** int8 export (`ai-babai/gigaam-v4-onnx`): MIT License,
  Copyright (c) 2026 Giga.
- **Silero VAD** (`services/silero_vad.onnx`): MIT License, Silero Team
  (https://github.com/snakers4/silero-vad).

## Windows desktop capture and COM

- **dxcam 0.3.0** (MIT License), Copyright (c) 2022 Rain
  (https://github.com/ra1nty/DXcam) — optional Windows-only DXGI Desktop
  Duplication capture backend. `requirements.txt` installs it on Windows;
  AirDrive falls back automatically to `mss` when dxcam is unavailable or
  DXGI capture fails repeatedly, and Linux does not install it. Its license
  text ships with the package.
- **comtypes 1.5.0** (MIT License), Copyright (c) 2006-2013 Thomas Heller and
  Copyright (c) 2014 Comtypes Developers
  (https://github.com/enthought/comtypes) — Windows COM bindings, installed on
  Windows as a transitive dependency of `uiautomation` and `dxcam`. Its
  license text ships with the package.

## Python, Windows, and Linux components

AirDrive depends on PySide6 (LGPLv3), Pillow, mss, numpy, sherpa-onnx,
sounddevice, httpx, and their transitive dependencies. On Windows it uses the
WinRT Python projections, UI Automation via `uiautomation`, and optional DXGI
capture via `dxcam` (Windows-only; `mss` fallback), with `comtypes` as a
transitive dependency. On Linux it uses `python-xlib` (LGPL-2.1) for XTEST
input, active hotkey grabs, and input monitoring, and optional system components:
Tesseract OCR (Apache-2.0, invoked locally as a CLI), AT-SPI2/`pyatspi`
(LGPL-2.1, optional accessibility bridge), PortAudio (MIT, via sounddevice),
and X11/xcb libraries. Their licenses ship with the installed packages or
distribution packages; see `requirements.txt` and the Linux package list in
`install.sh`.
