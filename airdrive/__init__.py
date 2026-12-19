"""AirDrive for Windows and Linux — voice-first computer-use desktop agent.

Modules:
  theme.py        palette, draw colour resolution, capture-exclusion helper
  bridge.py       Qt signal hub between the asyncio engine and the UI
  overlay.py      full-screen drawing/answer/pointer/number overlay
  porcelain.py    Porcelain Light orb facade, ask panel, settings and confirm UI
  orb.py          floating aurora orb + icon painter
  hotkeys.py      global hotkeys (Ctrl+Space, Ctrl+D, PTT; XGrabKey on Linux X11)
  voice.py        continuous local microphone -> local STT -> VoicePipeline
  engine.py       Pi harness + built-in planner + zero-AI fast path + workflows
  core/           vendored engine core (capture, input, safety, providers, voice)
  fastpath.py     local whole-phrase commands (no model call)
  workflows.py    saved local workflows with typed inputs and replay
  ocr.py          on-device WinRT/Tesseract OCR, target matching and numbered controls
  open_targets.py safe Windows/Linux app, folder and URL opening
  app.py          entry point wiring UI + engine
"""
__version__ = "0.3.0"
