<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/airdrive-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/airdrive-logo-light.png">
    <img src="assets/airdrive-logo-light.png" alt="AirDrive for Windows" width="420">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%20%7C%2011-0078D4?logo=windows&logoColor=white" alt="Windows 10 and 11">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Node.js-22.19%2B-339933?logo=nodedotjs&logoColor=white" alt="Node.js 22.19 or newer">
  <img src="https://img.shields.io/badge/Pi%20harness-1.10.0-FF6A3D" alt="Pi coding-agent harness 1.10.0">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-black" alt="License: MIT"></a>
</p>

<p align="center"><b>Describe it once. Watch it happen.</b><br>
A voice-first desktop agent for Windows with a coding-agent brain, local speech, and a calm Porcelain Light shell.</p>

<p align="center">
  <img src="assets/airdrive-hero.png" alt="AirDrive on a Windows desktop: the headline 'Describe it once. Watch it happen.', Drive, Dry-run and Guide mode pills, a working aurora orb, and the AirDrive panel mid-task finding an invoice email and downloading its PDF." width="1080">
</p>

AirDrive is a standalone Windows desktop agent. Talk or type what you want done; its brain — **Pi's coding-agent harness**, running locally as a Node sidecar — observes your screen, finds controls through Windows UI Automation and on-device OCR, and acts through a safety gate. Speech is transcribed on this PC by default, and exact everyday commands plus saved workflows never call a model at all.

## Install

AirDrive runs on **Windows 10/11 x64**. The installer sets up Python, Node.js, the Pi runtime, loopback speech and model-proxy services, a local speech model, your API key, and a desktop shortcut. Run it in a normal PowerShell window:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/lagzy/airdrive/main/install.ps1 | iex"
```

Or clone and run the installer from source:

```powershell
git clone https://github.com/lagzy/airdrive.git
cd airdrive
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
```

You can also double-click `install.cmd` inside the checkout.

**What the installer does**

- Installs `uv`, Python 3.12, and (if missing) Node.js LTS 22.19+ through `winget`, with official fallbacks where available.
- Creates the app environment in `.venv` and installs `requirements.txt`.
- Installs the pinned Pi coding-agent runtime in `airdrive\pi_runtime`.
- Sets up `~/airdrive-services` with its own `.venv`, `server.py`, and the bundled Silero VAD model.
- Downloads a local speech model — **Parakeet** (~631 MB) by default — unless you choose another engine or pass `-SkipModels`.
- Seeds `~/.config/airdrive/config.toml` and `airdrive.json` only when they do not exist; existing settings are never overwritten.
- Checks your User environment for an OpenCode Go key. If none is present, it offers a hidden prompt and saves the key to your User environment without logging it.
- Creates the **AirDrive** desktop shortcut.

Optional installer flags:

```powershell
# Most accurate local speech model (~2.1 GB)
.\install.ps1 -SttEngine cohere

# Other choices: parakeet (default), gigaam (ru+en, ~244 MB), mimo (cloud)
.\install.ps1 -SttEngine gigaam

# Skip the local model download, Node setup, desktop shortcut, or key prompt
.\install.ps1 -SkipModels
.\install.ps1 -SkipNode -SkipShortcut -NoPrompt

# Launch AirDrive when installation finishes
.\install.ps1 -Launch
```

> [!NOTE]
> The default Parakeet model keeps the first install light and fast. Cohere Transcribe 2.0 is the most accurate local option; the installer and the in-app model switch both handle the download for you.

### Set your model key

AirDrive uses an **OpenCode Go** API key for planning and the loopback model proxy. If the installer did not prompt you, or you want to set it later:

```powershell
[Environment]::SetEnvironmentVariable("OPENCODE_GO_API_KEY", "YOUR_KEY", "User")
```

The installer also writes the key to `OPENAI_COMPATIBLE_API_KEY` and `TYPESAFE_API_KEY` in your User environment, matching the three aliases the app reads. Keys never enter this repository, the Pi sidecar process, or its logs: Node receives a dummy `local-proxy` key and all real key variables are scrubbed from its environment. Exact local commands, numbered targets, and workflows work without a key.

### First run

Launch **AirDrive** from the desktop shortcut, or:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start-airdrive.ps1
```

The orb appears at the top centre. Hotkeys work from any window:

| Shortcut | Action |
| --- | --- |
| `Ctrl + Space` | Open or hide the AirDrive panel (`Ctrl + Shift + Space` if taken) |
| `Ctrl + D` | Toggle voice / typing mode |
| `Ctrl + Alt + Space` | Push-to-talk (hold to speak) in Push-to-talk mode |
| `Esc` twice | Stop the active task and release the mouse |
| `Esc` in the panel | Stop a running task, or hide an idle panel |

Start in **Dry-run** or **Guide** if you want to watch how AirDrive plans before letting it act. Or try a zero-model command first: `scroll down`, `show numbers`, or `point to Save`.

### Install with an AI agent

You can hand this README to a coding agent. It can clone the repo and run `install.ps1 -NoPrompt -SkipShortcut`; only you should enter the API key:

```powershell
git clone https://github.com/lagzy/airdrive.git
cd airdrive
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1 -NoPrompt
```

## Meet the orb

<p align="center">
  <img src="assets/airdrive-orb-states.png" alt="Seven AirDrive orb states arranged as tiles: Idle with a slow aurora drift, Listening with soft ripples, Processing with a clean arc, Thinking with a quiet pulse, Working with an amber-violet comet, Done with a green check, and Error with a red pulse." width="1050">
</p>

One quiet status light tells you what AirDrive is doing before you read a word: idle drift, listening ripples, a processing arc, a thinking pulse, a working comet, a green check, or a red error pulse. The orb is draggable, always on top, and excluded from screen capture.

## How it works

<p align="center">
  <img src="assets/airdrive-how-it-works.png" alt="AirDrive architecture: you ask by voice or typing; local speech-to-text on port 8178 or the Pi sidecar plans; Windows UI Automation and OCR ground targets; the safety gate checks actions; the executor acts and feeds fresh frames back into the same session." width="1080">
</p>

```mermaid
flowchart LR
    M[Mic or typed task] --> L{Exact local<br/>command or workflow?}
    L -->|yes| F[Fast path<br/>no model call]
    L -->|no| V[Local speech-to-text<br/>127.0.0.1:8178]
    V --> P[Pi sidecar · Node<br/>createAgentSession]
    P -->|desktop_* tools<br/>UIA first, then OCR| G[Safety gate<br/>deny · confirm · risk]
    G --> E[Executor + overlay<br/>Drive · Dry-run · Guide]
    E --> S[Your Windows desktop]
    S -->|fresh frame| P
    P -.->|loopback proxy 127.0.0.1:8179| C[OpenCode Go<br/>planner model]
    U[You, mid-run] -.->|speak to steer · Esc ×2 stops| P
```

Pi owns the model loop: native tool calls, a persistent session per app launch, mid-run steering, and automatic context compaction. Python owns the hands: screen capture, Windows input, UI Automation, OCR, the overlay, and the safety gate. The two talk through a local JSONL bridge; the real API key stays in the Python proxy.

## Features

### A coding-agent harness, not a command streamer

Pi's `createAgentSession` drives AirDrive with **13 native desktop tools** executed sequentially:

| Tool | What it does |
| --- | --- |
| `desktop_observe` | Capture the screen and return active app, window, cursor, frame size, and a fresh screenshot to the model |
| `desktop_find_control` | Rank visible controls by Windows UI Automation, then OCR; return candidates with IDs and boxes |
| `desktop_point` | Draw an arrow or highlight at a target without clicking |
| `desktop_click` | Click a grounded target (single, double, right/middle) |
| `desktop_drag` | Drag from one target or point to another |
| `desktop_scroll` | Scroll at the pointer or a target point |
| `desktop_type` | Type literal text into the focused app |
| `desktop_keys` | Press a key or chord (`ctrl+l`, `return`, `alt+tab`) |
| `desktop_open` | Open an allow-listed app, folder, or validated `http(s)`/`mailto` link |
| `desktop_draw` | Draw arrows, lines, boxes, highlights, circles, labels, cards, answers, and steps |
| `desktop_answer` | Show a written markdown answer card over the screen |
| `desktop_wait` | Wait briefly for an app or screen to settle |
| `desktop_screenshot` | Copy the current screen to the clipboard as a PNG |

Because the session persists across tasks, follow-ups such as *“now at the edge”* or *“open Amazon”* use conversation history. Speaking while AirDrive works steers the current run immediately instead of waiting for it to finish. Saying *“stop”* or pressing `Esc` twice cancels the loop and any active tool call.

### Grounded targets, not guesses

`desktop_find_control` ranks Windows UI Automation controls first and falls back to WinRT OCR text. Candidates carry boxes and `control_id`s; action tools revalidate a chosen ID right before acting and **fail closed** if the screen changed or two matches are equally likely. Duplicate matches are refused rather than guessed.

`show numbers` badges up to 48 readable on-screen controls for 20 seconds; `click 3` revalidates the target before clicking. Pointing and drawing tools never post mouse or keyboard input.

### A quiet panel that keeps up

<p align="center">
  <img src="assets/airdrive-feature-panel.png" alt="The AirDrive panel beside a headline reading 'A quiet panel that keeps up': an ask field, Drive/Dry-run/Guide selector, live transcript, and current task card with timed steps Locate the invoice email, Open the message, and Download the PDF attachment." width="1020">
</p>

Speak or type a request, pick a mode, and follow every step in a timed task card. The panel keeps the current task, steps, elapsed time, transcript, and Stop button in one calm place; when a task starts it tucks away so AirDrive can work on your desktop. Live speech subtitles appear as a small pill under the orb when the panel is closed.

### Three modes, one decision

<p align="center">
  <img src="assets/airdrive-feature-modes.png" alt="Three AirDrive mode cards: Drive acts live with a click ripple and agent cursor on a Save button, Dry-run shows a dashed preview box without moving the mouse, and Guide draws an arrow and Press Save label without clicking." width="1020">
</p>

| Mode | What happens | Pointer |
| --- | --- | --- |
| **Drive** (default) | Acts live with real mouse and keyboard through the safety gate | Moves like a person |
| **Dry-run** | Previews every step; posts nothing | Untouched |
| **Guide** | Observes, answers, and draws arrows, highlights, labels, and cards; mutations are refused | Never moves |

There is no hidden or background mode: in Drive mode AirDrive uses the real mouse and keyboard, and `Esc` twice or *“stop”* stops everything.

### Shown, not just done

<p align="center">
  <img src="assets/airdrive-feature-overlay.png" alt="AirDrive's click-through overlay over a report window: numbered step labels, an orange highlight around the Save button, an arrow labeled Click Save, and a pointer target. The overlay is excluded from screen capture." width="1020">
</p>

A transparent, click-through overlay draws highlights, numbered targets, arrows, labels, answer cards, and a distinct agent cursor. The overlay is **excluded from screen capture**, so AirDrive's own drawings never feed back into the model's screenshot and confuse visual tasks. Hover a drawing to dismiss it; answer and highlight tasks are verified from recorded overlay state rather than a screenshot that cannot see them.

### Local speech-to-text, on loopback

Voice runs through a local loopback service on `127.0.0.1:8178`. Continuous audio is processed by VAD and streamed into partial and final transcripts; subtitles appear as a pill under the orb. Auto-talk listens hands-free; Push-to-talk waits for `Ctrl + Alt + Space`. Muted audio is discarded before VAD, so muted speech is never transcribed. Choosing a different speech model in Settings restarts the loopback service and queues the switch behind any active task.

### Zero-AI fast path and saved workflows

Exact phrases work immediately under Drive/Dry-run/Guide without calling a model or the risk decider:

| Say or type | What happens |
| --- | --- |
| `scroll down`, `scroll up 5`, `page down`, `again` | Scrolls at the pointer |
| `open chrome`, `open downloads`, `open https://example.com` | Launches an allow-listed app, known folder, or validated link |
| `press ctrl+l`, `press alt+tab` | Sends a key chord |
| `type "literal text"` | Types literal text |
| `click`, `double click`, `right click` | Clicks at the pointer |
| `select all`, `copy selection`, `paste`, `save`, `print`, `switch apps` | Common whole-phrase shortcuts |
| `take a screenshot` | Copies the captured screen to the clipboard as PNG |
| `label Hello` | Draws a local label overlay |
| `show numbers` / `hide numbers` | Toggles numbered badges on readable controls (20 s) |
| `point to the Save button` / `highlight Close` | OCR then UI Automation; a unique target gets an arrow or highlight box |
| `click 3` / `click number three` | Clicks the verified numbered control |

Workflows save a short local script once and replay it with no model call (voice `list` and `run`; typed-only `save` and `delete`):

```text
save workflow find-text ["open downloads", "press ctrl+f", "type {{query}}", "wait for Save", "click Save"]
list workflows
run workflow find-text with ferry tickets
delete workflow find-text
```

Steps are local commands, `wait [ms]`, `click LABEL`, `wait for LABEL`, `expect LABEL`, and `screenshot`. Placeholders use a separate typed input and cannot inject commands. Workflows tolerate 1–8 steps and are stored at `~/.config/airdrive/airdrive_workflows.json`.

## Safety and control

<p align="center">
  <img src="assets/airdrive-feature-confirm.png" alt="AirDrive's confirmation card beside the headline 'Risky steps pause for your yes.' The card asks to allow press ctrl+s to save report.docx with Cancel and Allow buttons and a 28-second countdown." width="960">
</p>

- **YOLO** (default) acts immediately, but quit/close shortcuts still ask, and hard deny rules always apply.
- **Ask when risky** runs the full safety gate: deny rules, always-confirm rules, the Jev risk decider, and a risky-target floor. Risky actions pause for a confirmation card; `Y` or `Ctrl + Shift + Enter` allows, `Esc` or `N` cancels, and 28 seconds of silence declines. Hiding the panel while a confirmation is pending declines immediately.
- **Gate order:** hard denies (for example dangerous typed shell text — it is never executed) → always-confirm actions such as send, delete, pay, credentials, quit/close, and multi-line typing → risk decider (`Jev` via TypeSafe when configured; local heuristic fallback) → risky-named-target floor (buttons named Delete, Pay, or Send ask even on a low score). A low score never overrides deny or confirm rules.
- **Fail closed:** stale `control_id`s, duplicate OCR/UIA matches, off-screen targets, and actions whose target app lost focus return an error to the model instead of acting.
- **Passwords:** secure/password fields are skipped by element fast paths and number badges skip sensitive labels — but a screenshot shown to a model is still a screenshot. Treat any model-connected session as sensitive.

## What leaves your computer

| Destination | What | When |
| --- | --- | --- |
| Local loopback only | Microphone audio → local speech-to-text on `127.0.0.1:8178`; planner calls → proxy on `127.0.0.1:8179` | While AirDrive runs |
| OpenCode Go (via local proxy) | Task text, screenshots, and control/OCR context for the selected planner model | During model-backed tasks |
| OpenCode Go (direct, MiMo STT only) | Utterance audio | Only if you select MiMo speech-to-text |
| TypeSafe / Jev (via OpenCode Go, if configured) | Action and context for the risk score | Only in Ask-when-risky checks |
| Nowhere else by design | Real API keys never enter the Node sidecar; it gets a dummy `local-proxy` key and key variables are scrubbed from its environment | Always |

Choose Cohere, Parakeet, or GigaAM for speech that stays on the PC. Exact local commands and saved workflows run without any model call.

## Speech and models

<p align="center">
  <img src="assets/airdrive-settings.png" alt="AirDrive Settings dialog showing custom instructions, action speed, voice mode, talk mode, confirmations, local speech-to-text model, planner model, and reasoning effort controls." width="360">
</p>

### Local speech-to-text

Choose the engine in **Settings → Speech-to-text model (local)**. The installer defaults to Parakeet; switch any time.

| Engine | Runtime model | Size | Notes |
| --- | --- | --- | --- |
| **Parakeet** | `parakeet-tdt-0.6b-v2-int8` | ~631 MB | NVIDIA Parakeet TDT 0.6B v2 int8 via sherpa-onnx; fast and light (installer default) |
| **Cohere** | `cohere-transcribe-2.0-int8` | ~2.1 GB | Cohere Transcribe 2.0 full int8; most accurate, slower to load |
| **GigaAM** | `gigaam-v4-rnnt-int8` | ~244 MB | GigaAM-v4 RNN-T int8 via onnxruntime; Russian + English |
| **MiMo** | `mimo-v2.6-flash` | cloud | MiMo v2.6 Flash audio model via OpenCode Go; no local weights (the one cloud STT option) |

Download a local model later with:

```powershell
& "$HOME\airdrive-services\.venv\Scripts\python.exe" "$HOME\airdrive-services\download_models.py" --model cohere
```

Setup uses `AIRDRIVE_STT_ENGINE`, `AIRDRIVE_STT_MODEL`, `AIRDRIVE_STT_LANGUAGE`, `AIRDRIVE_STT_PORT`, `AIRDRIVE_STT_THREADS`, and `AIRDRIVE_PROXY_PORT` under the hood.

### Planner models

Choose a planner and reasoning effort in **Settings → LLM model** and **Reasoning effort**. Models are reached through AirDrive's local proxy (`127.0.0.1:8179`) using your OpenCode Go subscription; the default is `muse-ember-1.1` at `low` effort.

| Model | Default effort |
| --- | --- |
| `muse-ember-1.1` | `low` — recommended all-round default |
| `deepseek-v4.1-flash-fast` | `low` — quick vision |
| `glm-5.3-flash` | `low` — fast vision |
| `gpt-6-luna` | `low` — strong all-round |
| `claude-haiku-5-5` | `low` — fast frontier |
| `gemini-4-argon` | `low` — multimodal |
| `kimi-k3.1-pro` | `high` — deep reasoning |

Pi switches model and thinking level per task; the planner connects through an OpenAI-compatible chat-completions endpoint that supports images and tool calls. The template at `config/airdrive.toml` documents the loopback URLs and decider.

### Files and logs

| Location | Contents |
| --- | --- |
| `~/.config/airdrive/airdrive.json` | App settings (mode, speech model, planner, effort, confirmations) |
| `~/.config/airdrive/config.toml` | Planner/decider endpoints and defaults |
| `~/.config/airdrive/pi-agent/` | Pi `models.json` (dummy local proxy key only) |
| `~/.airdrive/pi-sessions/` | Persistent Pi task sessions |
| `~/.airdrive/airdrive.log` | App log |
| `~/airdrive-services/` | Loopback service source, `.venv`, models, and `services.log` / `services.log.err` |

## Troubleshooting

| Symptom | Check | Fix |
| --- | --- | --- |
| Voice or planner fails at startup | `~/airdrive-services` missing, ports 8178/8179 closed, or model files missing | Re-run `install.ps1`; check `~/airdrive-services/services.log.err`; ensure the selected speech model was downloaded (or pick MiMo/none). |
| Log says *Pi harness unavailable; using built-in planner* | Node missing, `airdrive/pi_runtime/node_modules` missing, or `AIRDRIVE_DISABLE_PI=1` set | Install Node.js 22.19+ and re-run `install.ps1`; the built-in planner still works as a fallback. |
| `Ctrl + Space` does nothing | Another app owns the shortcut | Use `Ctrl + Shift + Space`; AirDrive falls back automatically. |
| Model switch seems ignored mid-task | Speech service restarts are queued | It applies after the current task finishes; Cohere takes longer to reload. |
| Agent refuses a click or says it could not locate a control | Duplicate or changed screen targets fail closed by design | Use `show numbers` and `click N`, or restate the exact visible label. |
| Keyboard action skipped with a focus warning | AirDrive's own panel had focus | Click the target app first, then retry. |
| Wrong clicks after a dialog moved | Control IDs expire when the screen changes | Let AirDrive observe/find the control again, or start a fresh request. |
| Installer fails on Node or uv | `winget` unavailable or PATH stale | Install [uv](https://docs.astral.sh/uv/) and [Node.js 22.19+](https://nodejs.org/) manually, open a new terminal, and re-run `install.ps1`. |

Logs: `~/.airdrive/airdrive.log` and `~/airdrive-services/services.log(.err)`.

## FAQ

**Do I need an API key?**
For model-backed tasks, yes — an OpenCode Go key in your User environment. The installer can prompt for it once without echoing or logging it. Exact local commands, `show numbers`, and saved workflows work with no key and no model call.

**Does AirDrive work on macOS or Linux?**
No. AirDrive is a Windows 10/11 desktop app: its UI, WinRT OCR, UI Automation, input executor, installer, and shortcuts target Windows. The vendored engine core keeps some cross-platform modules for shared logic, but only Windows is supported here.

**What leaves my PC?**
Mic audio stays in the loopback speech service unless you pick MiMo STT. Model tasks send task text and screenshots through the local proxy to OpenCode Go; Ask-when-risky checks may send action context to TypeSafe/Jev through Go. Real keys never enter the Pi sidecar process. See [What leaves your computer](#what-leaves-your-computer).

**Will AirDrive take over my mouse?**
Only in **Drive** mode, and every action passes through the safety gate. **Dry-run** posts nothing; **Guide** never clicks or types. Say *“stop”* or press `Esc` twice to stop everything.

**Why did it refuse to click something?**
Grounding is fail-closed. If two controls match equally, a `control_id` is stale, or the target is off-screen, AirDrive returns an error instead of guessing. Re-observe or use numbered targets.

**Can I use it without a local speech model?**
Yes. Pick **MiMo** in Settings (cloud transcription through your OpenCode Go key) or run `install.ps1 -SkipModels`, then choose a model later. The local fast-path commands don't need speech-to-text either.

**Can I run multi-step routines without a model?**
Yes. Save a workflow (for example `save workflow find-text [...]`) and replay it locally; placeholders are typed separately and cannot become commands.

**Where are my settings, sessions, and logs?**
`~/.config/airdrive/airdrive.json`, `~/.config/airdrive/config.toml`, `~/.airdrive/pi-sessions/`, `~/.airdrive/airdrive.log`, and `~/airdrive-services/services.log`.

## Development

The app package lives in `airdrive/` with the engine core in `airdrive/core/` and the Pi sidecar in `airdrive/pi_runtime/`. Loopback service sources live in `services/`. Run the installer once to create `.venv` and the Pi runtime before developing.

```powershell
# add the test runner
uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt

# run the tests
.\.venv\Scripts\python.exe -m pytest -q

# regenerate the README/social images
$env:QT_QPA_PLATFORM = "offscreen"
$env:QT_QPA_FONTDIR = "C:\Windows\Fonts"
.\.venv\Scripts\python.exe scripts\make_readme_assets.py
```

Test suite: `tests/test_airdrive_fastpath.py` and `tests/test_airdrive_pi.py` cover local parsing, workflows, OCR/UIA matching, settings, safety-gate behavior, Pi models config, secret scrubbing, grounding tools, and steering/stop helpers.

## Credits and license

AirDrive is released under the **MIT License** (see [LICENSE](LICENSE)). Portions of the engine core are derived from the Freefall project (MIT); command-layer and workflow semantics are adapted from OpenSky (MIT). The Pi coding-agent SDK packages are MIT. Local speech model credits and licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

If you find AirDrive useful, star the repository and share a screenshot of your favourite orb state.
