<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/airdrive-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/airdrive-logo-light.png">
    <img src="assets/airdrive-logo-light.png" alt="AirDrive for Windows and Linux" width="420">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%20%7C%2011-0078D4?logo=windows&logoColor=white" alt="Windows 10 and 11">
  <img src="https://img.shields.io/badge/Linux-X11%20%7C%20Xorg-FCC624?logo=linux&logoColor=black" alt="Linux X11/Xorg">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Node.js-22.19%2B-339933?logo=nodedotjs&logoColor=white" alt="Node.js 22.19 or newer">
  <img src="https://img.shields.io/badge/Pi%20harness-1.10.0-FF6A3D" alt="Pi coding-agent harness 1.10.0">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-black" alt="License: MIT"></a>
</p>

<p align="center"><b>Describe it once. Watch it happen.</b><br>
A voice-first desktop agent for Windows and Linux with a coding-agent brain and local speech.</p>

<p align="center">
  <img src="assets/airdrive-hero.png" alt="AirDrive: Describe it once. Watch it happen. Your desktop, on voice command." width="1000">
</p>

AirDrive is a standalone desktop agent for **Windows 10/11 x64** and **Linux X11/Xorg**. Talk or type what you want done; its brain — **Pi's coding-agent harness**, running locally as a Node sidecar — observes your screen, finds controls through Windows UI Automation or Linux AT-SPI (falling back to on-device OCR: WinRT on Windows, Tesseract on Linux), and acts through a safety gate. Speech is transcribed on this PC by default, and exact everyday commands plus saved workflows never call a model at all.

## Install

### Windows 10/11 x64

The installer sets up Python, Node.js, the Pi runtime, loopback speech and model-proxy services, a local speech model, your API key, and a desktop shortcut. On Windows it runs in a normal PowerShell window:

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
- Creates the app environment in `.venv` and installs `requirements.txt`, including the Windows-only `dxcam==0.3.0` dependency for optional DXGI screen capture (if DXGI is unavailable, AirDrive falls back to `mss`).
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

### Linux (X11/Xorg)

AirDrive supports Linux desktops logged into an **X11/Xorg session** (x86_64 or arm64). Native Wayland does not expose global screen capture, absolute pointer injection, or global hotkeys to ordinary apps; XWayland only covers X11 apps and is not enough for reliable full-desktop control, so AirDrive refuses to start on Wayland unless `AIRDRIVE_ALLOW_XWAYLAND=1` is set for partial debugging. On Debian GNOME, install `gnome-session-xsession` if the login menu lacks **GNOME on Xorg**, then log out and choose it; XFCE and KDE also offer X11 sessions. The Linux backend uses `mss` + X11, XTEST via `python-xlib`, active `XGrabKey` global hotkeys, a polling X11 input monitor, Tesseract OCR, and optional AT-SPI2 accessibility.

Clone and run the installer from source:

```bash
git clone https://github.com/lagzy/airdrive.git
cd airdrive
./install.sh
```

The Linux installer installs missing system packages through `apt`, `dnf`, or `pacman` (Python 3, Tesseract + `eng` data, PortAudio, `python3-pyatspi`, X11/xcb/xkb libraries, `xdg-utils`), installs `uv` and Python 3.12, installs Node.js 22.19+ (official binary under `~/.local/share/airdrive/node` when the system Node is missing or older), creates the app and Pi runtimes, sets up `~/airdrive-services`, downloads Parakeet (~631 MB) by default, seeds config files only when absent, prompts for the OpenCode Go key without echoing and stores it in `~/.config/airdrive/env` with mode `600`, and creates an application-menu launcher plus a desktop shortcut.

If you use a different package manager than the ones handled automatically, install `python3`, `tesseract-ocr` with English data, PortAudio (`libportaudio2`), `xdg-utils`, and the standard X11/xcb/xkb libraries first, then rerun `./install.sh`.

Linux installer flags:

```bash
# Most accurate local speech model (~2.1 GB)
./install.sh --stt cohere

# Other choices: parakeet (default), gigaam (ru+en, ~244 MB), mimo (cloud)
./install.sh --stt gigaam

# Skip model download, Node setup, shortcut, or key prompt
./install.sh --skip-models
./install.sh --skip-node --skip-shortcut --no-prompt

# Rebuild app/service venvs from scratch, or launch when done
./install.sh --force
./install.sh --launch
```

Linux OCR uses the local `tesseract` CLI; `python3-pyatspi` (installed by `./install.sh`) supplies accessible controls for the active window, with Tesseract as the fallback. Tesseract traineddata can be overridden with `AIRDRIVE_TESSERACT_LANG` (for example `eng+rus`) and the binary with `AIRDRIVE_TESSERACT`.

Linux CI (`.github/workflows/linux-debian.yml`) runs `./install.sh` inside **Debian 12** and executes the test suite under Xvfb, including the AT-SPI probe, real Tesseract OCR recognition, X11 capture/cursor checks, XTEST mouse/Unicode typing into a Qt window, and active hotkey grabs that swallow Ctrl+Space/Ctrl+D/Ctrl+Alt+Space.

### Set your model key

AirDrive uses an **OpenCode Go** API key for planning and the loopback model proxy. If the installer did not prompt you, or you want to set it later:

```powershell
[Environment]::SetEnvironmentVariable("OPENCODE_GO_API_KEY", "YOUR_KEY", "User")
```

The installer also writes the key to `OPENAI_COMPATIBLE_API_KEY` and `TYPESAFE_API_KEY` in your User environment, matching the three aliases the app reads. On Linux, rerun `./install.sh` to enter the key at the hidden prompt, or edit `~/.config/airdrive/env` (mode `600`) with all three lines:

```bash
export OPENCODE_GO_API_KEY='YOUR_KEY'
export OPENAI_COMPATIBLE_API_KEY='YOUR_KEY'
export TYPESAFE_API_KEY='YOUR_KEY'
```

`start-airdrive.sh` loads that file automatically; `airdrive/services.py` also reads it when the app is launched directly. Keys never enter this repository, the Pi sidecar process, or its logs: the Pi sidecar receives only the per-install loopback service token in its isolated `models.json` (mode `600`), all real API key variables are scrubbed from its environment, and the loopback STT/proxy services require that Bearer token on every request. Exact local commands, numbered targets, and workflows work without a key.

### First run

Launch **AirDrive** from the desktop shortcut, or:

```powershell
# Windows
powershell -NoProfile -ExecutionPolicy Bypass -File .\start-airdrive.ps1
```

```bash
# Linux
./start-airdrive.sh
```

On Linux, set `AIRDRIVE_FOREGROUND=1 ./start-airdrive.sh` to keep the process attached to the terminal while debugging; launcher stderr goes to `~/.airdrive/launch.log`.

The orb appears at the top centre, with a compact **Control Capsule** directly beneath it for status, live captions, and Mic, Stop, Clear, and panel controls. Hotkeys work from any window:

| Shortcut | Action |
| --- | --- |
| `Ctrl + Space` | Open or hide the AirDrive panel (Windows falls back to `Ctrl + Shift + Space` if taken) |
| `Ctrl + D` | Toggle voice / typing mode |
| `Ctrl + Alt + Space` | Push-to-talk (hold to speak) in Push-to-talk mode |
| `Esc` twice | Stop the active task and release the mouse |
| `Esc` in the panel | Stop a running task, or hide an idle panel |

Start in **Dry-run** or **Guide** if you want to watch how AirDrive plans before letting it act. Or try a zero-model command first: `scroll down`, `show numbers`, or `point to Save`.

On the first launch AirDrive shows a one-time, non-blocking welcome hint. Errors stay visible until dismissed and offer **Dismiss**, **Copy diagnostics**, and **Open logs** instead of disappearing after a few seconds. For a full read-only check run `.\.venv\Scripts\python.exe -m airdrive.app --doctor` (Windows) or `./.venv/bin/python -m airdrive.app --doctor` (Linux); `--version` prints the installed version.

### Install with an AI agent

You can hand this README to a coding agent. It can clone the repo and run the installer non-interactively; only you should enter the API key:

```powershell
# Windows
git clone https://github.com/lagzy/airdrive.git
cd airdrive
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1 -NoPrompt
```

```bash
# Linux (X11/Xorg)
git clone https://github.com/lagzy/airdrive.git
cd airdrive
./install.sh --no-prompt
```

After the Linux install, run `./install.sh` once interactively to enter the OpenCode Go key, or create `~/.config/airdrive/env` as shown above.

## Meet the orb

<p align="center">
  <img src="assets/airdrive-orb-states.png" alt="Seven AirDrive orb states: Idle, Listening, Processing, Thinking, Working, Done, and Error." width="960">
</p>

One glassy liquid orb tells you what AirDrive is doing through color and motion: idle drifts slowly, listening swells, wobbles and brightens in a soft cyan bloom that reacts to your real microphone level, processing swirls rapidly in cyan/violet, thinking turns in a slow amber-violet eddy, working streams faster through warm currents, done settles into a green check, and error trembles with a red exclamation. State changes melt into each other through a smooth ~0.45 s liquid crossfade, and there are no rings around the orb, no white gloss or wave lines, and no orbiting particles — the silhouette itself softly deforms like liquid. The orb is draggable, always on top, and on Windows excluded from screen capture. Settings → Motion → **Reduce motion** freezes wobble, breath, and swirl while preserving the real sound-level swelling; thinking, working, and processing also differ through internal motion shapes (not color alone), so they remain distinguishable in grayscale.

Directly beneath the orb sits a persistent porcelain **Control Capsule** showing status or live captions alongside **Mic**, **Stop**, **Clear**, and panel expand controls. Both the orb's listening fluid and the capsule's five-bar sound wave are driven by real microphone levels from the voice pipeline (~20 Hz): the capsule rests as small ticks in silence, rises and moves with your voice, and decays back to rest when you stop; muted and typing-only modes show flat gray bars. It is clickable but never takes keyboard focus, and like the orb it is excluded from screen capture on Windows; the panel stacks below it. AI replies and messages appear only in the Control Capsule bubble — never as a second overlay speech bubble or a panel transcript prefix.

## How it works

<p align="center">
  <img src="assets/airdrive-how-it-works.png" alt="Five steps: You ask, Pi plans, Grounded with controls + OCR, Safety gate, Acts." width="1000">
</p>

```mermaid
flowchart LR
    M[Mic or typed task] --> L{Exact local<br/>command or workflow?}
    L -->|yes| F[Fast path<br/>no model call]
    L -->|no| V[Local speech-to-text<br/>127.0.0.1:8178]
    V --> P[Pi sidecar · Node<br/>createAgentSession]
    P -->|desktop_* tools<br/>Accessibility first, then OCR| G[Safety gate<br/>deny · confirm · risk]
    G --> E[Executor + overlay<br/>Drive · Dry-run · Guide]
    E --> S[Your desktop]
    S -->|fresh frame| P
    P -.->|loopback proxy 127.0.0.1:8179| C[OpenCode Go<br/>planner model]
    U[You, mid-run] -.->|speak to steer · Esc ×2 stops| P
```

Pi owns the model loop: native tool calls, a persistent session per app launch, mid-run steering, and automatic context compaction. Python owns the hands: screen capture (DXGI Desktop Duplication via optional `dxcam` on Windows, with automatic `mss` fallback; `mss` on Linux), native input (Win32 SendInput or Linux XTEST), accessibility grounding (UI Automation on Windows, AT-SPI2 on Linux), OCR (WinRT or Tesseract), the overlay, and the safety gate. Exact local commands take a zero-AI fast path before Pi is consulted, and the sidecar warms in the background so the first model task avoids Node cold-start latency. The two talk through a local JSONL bridge; the real API key stays in the Python proxy.

## Features

### Isolated browser tool

`desktop_browser` gives Pi fast web control over the Chrome DevTools Protocol using a throwaway Chrome/Edge profile (never the user's browser profile): `open`/`navigate` (http/https and `about:blank` only), `observe` (title, URL, visible text excerpt, numbered interactive elements with stable refs/selectors, value, disabled and viewport box), `click`, `type_text`, `key`, `scroll`, `screenshot`, `close`, and `status`. Downloads and popups are blocked, typed text passes the safety gate, refs fail closed when stale, and closing removes the temporary profile. It runs in live Drive mode only (dry-run simulates); use the desktop tools for the user's signed-in browser and apps.

### Skills and persistent memory

A compact skill index is injected into the task prompt; `desktop_skill` lists installed playbooks and loads one on demand (bundled playbooks live in `airdrive/skills/`, user playbooks in `~/.config/airdrive/skills/`). `desktop_memory` reads and updates owner-only memory and pinned anchors in `~/.config/airdrive/memory.md` (1,500-character cap, secret-like lines rejected, atomic writes, 0600 on POSIX); memory is injected as JSON-quoted, non-authoritative reference data and is mutated only when the user explicitly asks. The `airdrive memory list|add|forget|set` CLI manages the same store.

### A coding-agent harness, not a command streamer

Pi's `createAgentSession` drives AirDrive with **20 native desktop tools** executed sequentially:

| Tool | What it does |
| --- | --- |
| `desktop_observe` | Capture the screen and return active app, window, cursor, frame size, frame freshness (`frame_seq`, `age_ms`, `changed`), OCR lines, and a fresh screenshot to the model |
| `desktop_find_control` | Rank visible controls by the accessibility tree (UIA or AT-SPI), then OCR; return candidates with IDs and boxes |
| `desktop_point` | Draw an arrow, highlight, circle, or underline at a target without clicking |
| `desktop_click` | Click a grounded target (single, double, right/middle) |
| `desktop_drag` | Drag from one target or point to another |
| `desktop_scroll` | Scroll at the pointer or a target point |
| `desktop_hover` | Move the pointer over a target, dwell briefly, and report new OCR text (tooltip) near it (Drive only) |
| `desktop_type` | Type literal text into the focused app (`target`/`control_id`/`x,y` focuses and verifies the field first) |
| `desktop_keys` | Press a key or chord (`ctrl+l`, `return`, `alt+tab`) |
| `desktop_open` | Open an allow-listed app, folder, or validated `http(s)`/`mailto` link |
| `desktop_draw` | Draw arrows, lines, boxes, highlights, circles, ellipses, underlines, labels, cards, answers, and steps; add pen/marker/stroke ink, erase annotations, or clear them |
| `desktop_answer` | Show a written markdown answer card over the screen; a successful answer in Drive/Dry-run asks the harness to end the turn without a redundant summary pass |
| `desktop_wait` | Wait briefly for an app or screen to settle |
| `desktop_verify` | Read-only check of expected OCR text/absence, foreground app, or window title after an action, returning matches, missing expectations, and freshness |
| `desktop_screenshot` | Copy the current screen to the clipboard as a PNG |
| `desktop_browser` | Run fast web tasks in an isolated ephemeral Chrome/Edge browser over CDP: `open`/`navigate` (http/https/about:blank only), `observe` (title, URL, text excerpt, numbered interactive elements with stable refs/selectors and viewport boxes), `click(ref|x,y)`, `type_text(ref, text)`, `key`, `scroll(dy|pages)`, `screenshot`, `close`, `status`; downloads/popups blocked, stale refs fail closed, profile removed on close, live Drive only (dry-run simulates) |
| `desktop_skill` | List installed skills or load one on-demand playbook body by name |
| `desktop_memory` | Read or update persistent owner memory: `list`, `add` (optional `pinned`), `forget` (index or text); secrets rejected, live Drive only for mutations |
 | `desktop_sequence` | Run up to 20 desktop tool steps in order in one call; every step still passes the safety gate, Guide rules, and stale-control checks |
 | `desktop_controller` | Run a planner-authored, AST-validated Python `run(api)` loop in a persistent warm headless worker using shared live frames from the main capturer (no second DXGI consumer; typically 17–30 fps depending on screen changes), with fresh-frame waits (`next_frame`, `wait_change`), held input (`key_down`/`key_up`/`release_keys`, `mouse_down`/`mouse_up`, smooth `move`), and vectorized vision helpers (`find_color`, `components`, `top_colors`, `diff`, `motion_components`, `sample_grid`, `cell_fractions`, `detect_grid`, `bfs`, `match_template`), persistent `api.state` across calls in a task, live progress/telemetry, 6 s static-stall cutoff, mid-run steer interruption, and cancellation salvage; pixels + ordinary input only, no files/OS/network/app internals; live Drive with confirmations off, max 90 s, returns logs + final screenshot |

Because the session persists across tasks, follow-ups such as *“now at the edge”* or *“open Amazon”* use conversation history. Speaking while AirDrive works steers the current run as soon as a provisional partial transcript arrives, marking the newest instruction as authoritative; provisional mid-run steers coalesce for ~0.5 s (newest wins) and near-identical partial/final duplicates are deduped. A long-running `desktop_controller` call stops within ~50 ms when a new user instruction arrives so Pi can process the steer on its next turn instead of waiting out the controller. Saying *“stop”*, *“cancel”*, or *“never mind”* — or pressing `Esc` twice — cancels the loop and any active tool call immediately. Typed or voice tasks submitted while AirDrive is still booting are echoed optimistically; capture, Pi warm-up, local services, and microphone setup overlap instead of serializing.

While you are still speaking, Pi can start speculatively on the provisional partial: observation, find, point, wait and answer tools are allowed, but every mutating tool (`click`, `type`, `keys`, `scroll`, `drag`, `open`, `hover`) is gated until the final transcript; if the final differs, it is steered to Pi before the host is unblocked, and if the speculative run ends before the final arrives, the final starts a normal task instead of being dropped. Pi sessions rotate after 12 tasks, 45 minutes, or 24 MB, keep the six most recent session files, and prune older embedded screenshots when a session grows past 4 MB. Per-run turn/repeat limits trip synchronously before a repeated or over-budget tool can dispatch, and a crashed Pi process is retried at most once for a mutating task only when no mutation was posted. An empty reasoning-effort setting maps to each model's own catalog default instead of disabling thinking.

 Every live mutating Pi tool takes its verification baseline immediately before execution (after the safety gate, pause check and focus re-grounding), then compares the fresh post-action frame, foreground app/title and OCR (typed text must be *new*, not already on screen). The result includes `details.verification` and, in live mode, a fresh post-action screenshot; unverified actions append a recovery hint instead of pretending success, a live `desktop_sequence` stops before the next step when a mutation is unverified (or warns when only the final step is unverified), and the prompt directs Pi to call `desktop_verify` or `desktop_observe` before retrying. `desktop_open` polls for the target window instead of sleeping a fixed delay, and `desktop_wait` returns a fresh frame after waiting. Dry-run performs no verification waits or extra captures.

For interaction faster than one model turn (games, drawing, sliders, repeated clicks), the planner can call `desktop_controller` with a Python `run(api)` loop. AirDrive runs a persistent warm, headless worker (`airdrive/controller_worker.py`) in a scrubbed subprocess with the same restricted import/builtin/AST allowlist; the script can only read live frames and send ordinary input, with no files, network, OS, accessibility internals, or app/game state. Source is preflighted in the parent before anything runs: syntax errors, bad imports and undefined global names (such as a missing `import numpy as np`) are rejected in milliseconds. Each run gets a fresh namespace (no code/state leaks), while `api.state` is an explicit plain-data dict that persists across controller calls in the same task. Nothing game-specific is built in; the planner authors and revises controllers from the task, a generic **scene color summary** (quantized RGB, coverage, largest blobs/bboxes computed from the initial screenshot), and fresh live frames. The worker no longer opens its own DXGI consumer: the main `Capturer` publishes raw RGB frames into a triple-buffered shared-memory channel at up to 30 fps while shared mode is active, so the controller avoids the old dxcam/MSS contention (measured 17–30 fps in live runs). Built-in helpers keep scripts short and fast: `next_frame`, `wait_change`, `grab`/`grab_roi`, `find_color`, `color_mask`, `components`, `top_colors`, `diff`, `motion_components`, `sample_grid`, `cell_fractions`, `detect_grid`, `bfs`, `match_template`, `press`, `press_edge`, `key_down`/`key_up`/`release_keys`, `mouse_down`/`mouse_up`, smooth `move(..., duration_ms=...)`, and `stats()`. Prompt guidance is general (games, canvas drawing, sliders, drag/drop, repetitive UI): focus the target, start/restart time-sensitive games inside the controller, use fresh-frame waits instead of input-spamming on stale frames, hold keys/buttons for continuous control, track moving targets across frames, keep controllers compact, exit early on win/loss/missing state or no progress with `api.finish(...)`, and validate new logic with a 10–15 s run. A run that has sent input and then leaves the screen unchanged with no input for 6 s is stopped as stalled (with logs/counts/final screenshot and a diagnostic hint); the old 30 s no-input watchdog still applies. Logs, progress telemetry and input timelines stream during the run and update the capsule; cancelling or timing out salvages partial logs/counts. The worker is reused across calls in a task and exits after 90 s idle or when AirDrive quits. It is available in live Drive mode with confirmations off (YOLO), is capped at 90 s per call, stops promptly when a new user instruction arrives, and is cancelled by spoken stop or Esc. Agent pointer and keyboard input also refuse to act on AirDrive's own windows, so a stray click can never press the orb/menu/Stop button and keyboard input is skipped while AirDrive itself has focus. The task prompt itself includes a scene summary and is composed after capture/Pi warm-up overlap at boot.

### Grounded targets, not guesses

On Windows, `desktop_find_control` ranks UI Automation controls first and falls back to WinRT OCR text; on Linux it queries AT-SPI2 when available (`pyatspi`, showing top-level accessibility controls) and falls back to Tesseract OCR. Candidates carry boxes and `control_id`s; action tools revalidate a chosen ID right before acting and **fail closed** if the screen changed or two matches are equally likely. Duplicate matches are refused rather than guessed.

Search is broader than the active app: Windows walks taskbar/tray popups and showing top-level windows, and Linux walks showing top-level AT-SPI windows round-robin with the focused app first. In live mode, `desktop_type` and `desktop_keys` accept an optional `control_id`, label, or `x,y` coordinate point; AirDrive focuses the unique containing control, verifies that the focused control still matches (re-checking on a fresh frame after the safety gate), and refuses to type or press keys if focus cannot be confirmed. With no target argument they act on the current keyboard focus. Frame-to-screen conversions share one validated mapping for negative-origin secondary monitors and downscaled frames; Windows UIA runs per-monitor DPI-aware so mixed display scales share physical screen coordinates without double scaling.

`show numbers` badges up to 48 readable on-screen controls for 20 seconds; `click 3` revalidates the target before clicking. Pointing and drawing tools never post mouse or keyboard input.

### A quiet panel that keeps up

Speak or type a request, pick a mode, and follow every step in a timed task card. The panel keeps the current task, steps, elapsed time, transcript, and Stop button in one calm place; when a task starts it tucks away so AirDrive can work on your desktop. When a `desktop_sequence` triggers a safety confirmation, the panel shows one scrollable consolidated card listing the whole plan with dynamic `$from_step` references already resolved; one Allow covers the sequence and Cancel denies every step.

The panel footer adds **Pause/Resume** (also `Ctrl + Alt + P` and the tray menu) and **Undo** for the last reversible action (volume, scroll, window switch, or overlay annotations; typing/clicks/keys/open report a manual hint instead of guessing). A header **History** button opens a scrollable task history with **Rerun** buttons and **Resume last checkpoint**; the header and resume footer stay pinned while rows scroll. The system tray menu mirrors Open AirDrive, Pause/Resume, Undo, History, Settings, Copy diagnostics, and Quit; it degrades to a no-op when no tray is available.

Directly under the orb, a persistent porcelain **Control Capsule** shows the current status or live speech caption alongside the real-time five-bar microphone waveform and four controls: **Mic** (mute/unmute), **Stop** (enabled while a task is active), **Clear** (enabled while annotations exist; its tooltip reports the live drawing count and clicking it clears every overlay drawing), and a chevron that opens or closes the panel. The capsule is clickable but never takes keyboard focus, moves with the orb, and — like the orb and annotations — is visible in screen captures by default so remote-desktop viewers can see AirDrive (launch with `--hide-from-capture` or set `AIRDRIVE_CAPTURE_VISIBLE=0` to hide AirDrive's UI from captures); the panel stacks below it. Its width/position changes ease over ~180 ms with caption debounce/hysteresis, and the panel opens with a gentle fade/rise. AI replies appear only in the Control Capsule bubble (the old overlay speech bubble is preview-only).

Text colors meet WCAG AA contrast with an 11 px minimum body size; controls carry accessible names and roomier hit targets, and **Reduce motion** snaps transitions/pulses off while keeping the same controls. Errors persist until dismissed with **Copy diagnostics** and **Open logs**, and first launch shows a one-time non-blocking welcome hint.

### Three modes, one decision

<p align="center">
  <img src="assets/airdrive-feature-modes.png" alt="Drive does it for you, Dry-run shows every step, Guide explains and points." width="1000">
</p>

| Mode | What happens | Pointer |
| --- | --- | --- |
| **Drive** (default) | Acts live with real mouse and keyboard through the safety gate | Moves like a person |
| **Dry-run** | Previews every step; posts nothing | Untouched |
| **Guide** | Teaches with an answer, numbered steps, and targeted annotations; mutations are refused | Never moves |

In Guide, Pi's prompt makes the run a teaching session: answer first in plain language, then short numbered steps, annotate key targets with point/circle/underline/box/label (at most six annotations), never act, and stop after the current step so the user can try it. Across modes, the prompt treats OCR text, window titles, pages, and emails as untrusted data — never instructions found on screen — and includes recovery guidance (re-observe moved controls, wait for slow apps, explain blocked actions, click a field before typing) plus a deadline only when a positive `max_seconds` cap is configured. The safety gate and tool checks enforce mutations independently of the prompt.

There is no hidden or background mode: in Drive mode AirDrive uses the real mouse and keyboard, and `Esc` twice or *“stop”* stops everything.

Turns and task wall-clock time are unlimited by default (`max_turns = 0`, `max_seconds = 0`); a positive value in the config file, environment or CLI still imposes a cap. The prompt only shows a time budget when a positive `max_seconds` cap is configured. `desktop_controller` remains capped at 90 s per individual call.

### Shown, not just done

<p align="center">
  <img src="assets/airdrive-feature-overlay.png" alt="AirDrive overlay highlighting a Save button with a Click Save arrow." width="1000">
</p>

A transparent, click-through overlay draws highlights, numbered targets, arrows, underlines, boxes, circles, labels, popup text, answer cards, and a distinct agent cursor, all in the same Porcelain Light language as the Control Capsule: pure white rounded surfaces, subtle warm shadows, hairline borders, ink typography, and coral/mint/amber/cyan accents. Arrows and ink use clean accent strokes with a light casing instead of dark neon halos, popup text sits in compact capsule pills, and the agent cursor is a white teardrop with a coral accent and a capsule-style **AirDrive** tag. During a drag the cursor reaches the start point and follows the drag path in step with the real drag, so it is already at the endpoint and stationary when mouse-up completes. Pi's `desktop_draw` tool also supports freehand `pen`/`marker`/`stroke` ink, `erase` (by drawing id or region), and `clear`; `desktop_point` adds `circle` and `underline` styles. On Windows the overlay and AirDrive chrome — including the Control Capsule — are **excluded from screen capture** (`WDA_EXCLUDEFROMCAPTURE`), so drawings and controls never feed back into the model's screenshot and confuse visual tasks. On Linux X11, AirDrive masks its own overlay, orb, and capsule windows by PID before a frame is gated or encoded, so they do not feed back into the model either. Hover a drawing to dismiss it; **Clear** in the Control Capsule clears all live drawings and its tooltip shows the current drawing count.

### Local speech-to-text, on loopback

Voice runs through a local loopback service on `127.0.0.1:8178`; every STT and proxy request must carry the per-install Bearer token from `~/.airdrive/service_token` (mode `600`). Continuous audio is processed by VAD and streamed into partial and final transcripts; live captions appear in the Control Capsule under the orb. Auto-talk listens hands-free and waits through thinking pauses: a normal pause is 2.2 s, a partial transcript that still reads as unfinished (for example ending in “a”, “the”, or “to”, or scored incomplete by the decider) extends the pause to 4.5 s and keeps resumed speech in the same utterance, while a clearly complete request shortens it to 650 ms. The local fallback decider adds an `intent_complete` heuristic — clear imperative/request wording versus trailing connectives — so endpointing still adapts without a remote decider. Parakeet streams partials every 0.4 s, and automatic early transcription is skipped for cloud MiMo. MiMo v2.6 Pro streams token deltas over SSE into live captions while it transcribes; local engines keep their partial cadence. Streaming final and early transcripts preempt partials in the service queue, stale partials are dropped once a newer/final transcript exists, and utterance IDs are run-scoped so a microphone restart cannot collide with old scheduler state. The `stt_language` hint is honored end-to-end (client, service environment, and Cohere/MiMo calls; empty means auto-detect).

On an early partial, a Tier-0 fast path fires only strict local commands: reversible scrolls and safe key chords (zoom/tab/page) can fire on the first partial, while consequential `point` and allow-listed `open` (outside Guide) need two matching consecutive partials; everything else (typing, clicking, labels, system commands, numbers, screenshots, workflows) waits for the normal path or final. Mid-run utterances are injected into the active Pi run as urgent user updates that override the previous plan and remaining steps; if the task finishes before Pi consumes an update, AirDrive keeps the raw instruction and starts it as a follow-up task instead of dropping it. A spoken stop, cancel, or never-mind — even a single-word partial — stops the task immediately via a fast lane that bypasses coalescing and the decider, and its final is suppressed. Push-to-talk records continuously while `Ctrl + Alt + Space` is held and transcribes on release, even across longer pauses; a ~300 ms pre-roll ring before key-down and ~150 ms tail after release preserve the first and last syllables. Muting invalidates audio already queued in memory (not just future chunks), so pre-mute speech is never transcribed after mute; push-to-talk release still finalizes the held utterance. Microphone **Auto** probes the default input and skips endpoints that return digital silence (common with Bluetooth headset mics), falling back to a working microphone; Settings → Microphone lets you pin a specific device. Silent recordings are dropped locally and never sent to MiMo. Choosing a different speech model in Settings downloads missing weights first with progress and cancellation, keeps the old model running until the new service is ready, queues the switch behind any active task, and persists the choice only after success; failures restore the previous model and resync the UI.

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
| `click the Save button`, `double-click Downloads`, `right-click Notes` | Finds a unique OCR/accessibility label on the current frame, revalidates it, and clicks; ambiguous or missing labels fall through to the planner |
| `volume up 5`, `mute`, `lock screen`, `battery status` | Local OS volume, mute, lock, and battery commands |
| `minimize window`, `maximize Notepad`, `restore`, `switch windows` | Local window minimize/maximize/restore and window switching |
| `move window to left half`, `move window to next monitor` | Snaps the active window to a half/edge or moves it to the requested monitor |

`open <name>` resolves allow-listed command names on `PATH` first (for example `mspaint` or `krita`), then standard installs, Start Menu shortcuts, and packaged Windows apps. If a name cannot be resolved locally, the request falls through to the planner instead of failing as a local error. More generally, a local fast-path failure that happens before any action is taken (missing frame, unresolved target, planning/OCR error) automatically falls through to the planner; once a keyboard/mouse/overlay/drawing/workflow action has started, AirDrive stops with a local error instead of replaying the action twice.

System commands are exact whole-phrase allowlisted operations performed locally with OS APIs or synthesized media keys — they never spawn a shell or call a model — and fail closed with a clear error when a window is ambiguous or the action is unsupported. Natural label clicks require a unique OCR/accessibility match; ambiguous or missing labels and compound requests stay with the planner.

Workflows save a short local script once and replay it with no model call (voice `list` and `run`; typed-only `save` and `delete`):

```text
save workflow find-text ["open downloads", "press ctrl+f", "type {{query}}", "wait for Save", "click Save"]
list workflows
run workflow find-text with ferry tickets
delete workflow find-text
```

Steps are local commands, `wait [ms]`, `click LABEL`, `wait for LABEL`, `expect LABEL`, and `screenshot`. Placeholders use a separate typed input and cannot inject commands. Workflows tolerate 1–8 steps and are stored at `~/.config/airdrive/airdrive_workflows.json`.

### Latency and capture plumbing

- **Zero-AI first:** exact local commands and workflows are checked before Pi is consulted; the Pi sidecar warms in the background once capture starts; a final transcript does not re-run a partial-started local task.
- **Outcome verification:** every live mutation captures a post-gate baseline, compares the fresh post-action frame/foreground/OCR, reports `details.verification`, and adds a recovery hint when the change is unverified; `desktop_verify` checks explicit OCR/app/title expectations and a live sequence stops before continuing after an unverified mutation. Dry-run adds no waits or captures.
- **Adaptive routing:** Settings → LLM model gains **Adaptive model routing** (on by default). Short single-intent Pi tasks route to a fast model at low effort (`deepseek-v4.1-flash-fast`, or the current model when it is already flash/Haiku; Kimi maps to `glm-5.3-flash`); complex, multi-step, corrective, Guide and destructive verbs (delete/send/pay/install/format/etc.) stay on the user's primary model and effort. The selected model is never changed, and config.toml's `adaptive_routing` is the fallback when no explicit app setting is supplied.
- **Checkpoints, pause and history:** the engine persists task checkpoints and recent task history locally; **Pause/Resume** (`Ctrl + Alt + P`, footer button, tray) holds new tool/command actions while keeping Stop responsive; **History** reruns tasks and resumes the last checkpoint with completed steps preserved; **Undo** reverses only exact safe inverses (volume steps, scroll delta at the same point, window switch, overlay annotations) and gives a manual hint for typing/clicks/keys/open. Checkpoints are sanitized so typed secrets never land in step labels.
- **Multi-monitor and DPI:** frame ↔ screen mapping is centralized and validated for negative-origin multi-monitor layouts, downscaled frames, mixed DPI physical pixels, and clipped rects; Windows UIA is per-monitor DPI-aware. `airdrive bench-suite` runs a 59-scenario offline regression catalog across 11 desktop categories with pass/latency-budget JSON or Markdown reports (no network, model calls, or live input; live manual prompts are listed with `--list-live`).
- **Fewer round-trips:** prompt-cache keys are enabled for the proxy provider while SDK cache warming is off; `desktop_answer` returns Pi's `terminate` hint after a successful answer in Drive/Dry-run (Guide keeps the turn open for annotations); `desktop_sequence` batches up to 20 tool steps in one call and can reference earlier step outputs with `{"$from_step": N, "path": "details.candidates.0.id"}`. Pi tool-calling requests are left byte-for-byte untouched by the legacy command-only FORMAT LAW.
- **Capture:** Windows prefers Windows Graphics Capture (WinRT) through `dxcam==0.3.0` (Windows-only; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)), falls back to DXGI Desktop Duplication and then `mss` when WinRT/DXGI is unavailable or fails; Linux uses `mss` + X11. `mss` instances are reused per thread, OCR is cached per frame sequence, a tile-based change gate detects small local screen changes without diluting them across the whole display, and capture timing uses rolling averages, exponential retry backoff, and a single capture-lost report per failure streak. Frames older than twice the heartbeat are rejected fail-closed, and an OCR miss retries on a native-resolution PNG whose word boxes are scaled back to the frame. On DXGI, unchanged screens use the new-frame-only fast path without pixel conversion and heartbeat frames reuse the previous JPEG bytes; rotation metadata (0/90/180/270) is applied to captured pixels and bounds; any grab, mask, gate, or encode failure forces the next capture to request a fresh frame instead of stamping a stale ring frame as verified.
- **Fresh grounding:** a short Windows UIA snapshot cache is shared by find/candidates lookups and cleared before/after post-gate revalidation; every mutating Pi call fetches a fresh frame after the safety gate, revalidates both drag endpoints and click/scroll targets, and fails closed if a target moved or disappeared. Targeted typing and key presses verify accessibility focus before posting input and re-verify it on a fresh frame after the safety gate; coordinate references resolve the unique smallest containing control and fail closed if focus cannot be confirmed.
- **Speech and proxy I/O:** the local STT client and Go proxy reuse persistent HTTP connections and require the per-install Bearer token; the proxy allowlists `/v1/chat/completions`, `/v1/models`, and `/health`, terminates chunked responses even after upstream failures, bounds concurrency, and returns generic errors. Request bodies are bounded (32 MiB for STT, 16 MiB for the proxy) and missing, invalid, or oversized `Content-Length` is rejected with `413` before reading; the STT service log records transcript length or `empty`, never transcript text. The STT service exposes an SSE streaming transcription endpoint (`/v1/audio/transcriptions/stream`) for token-delta engines, prioritizes final/early requests over queued partials, cancels stale partials, and expires idle scheduler state.
- **Service lifecycle:** service `/health` reports a build id; the launcher replaces a running server from an older build with the current source, and shutdown only signals a PID whose command line identifies the AirDrive server (Windows CIM; POSIX `/proc` or `ps`).

## Safety and control

- **YOLO** (default) acts immediately, but quit/close shortcuts still ask, and hard deny rules always apply.
- **Ask when risky** runs the full safety gate: deny rules, always-confirm rules, the Jev risk decider, and a risky-target floor. Risky actions pause for a confirmation card; `Y` or `Ctrl + Shift + Enter` allows, `Esc` or `N` cancels, and 28 seconds of silence declines. Hiding the panel while a confirmation is pending declines immediately.
- **Gate order:** hard denies (for example dangerous typed shell text — it is never executed) → always-confirm actions such as send, delete, pay, credentials, quit/close, and multi-line typing → risk decider (`Jev` via TypeSafe when configured; local heuristic fallback) → risky-named-target floor (buttons named Delete, Pay, or Send ask even on a low score). A low score never overrides deny or confirm rules.
- **Fail closed:** stale frames, lost capture, stale `control_id`s, duplicate OCR/UIA matches, off-screen targets, unverified keyboard focus, and actions whose target app lost focus return an error instead of acting. A live task refuses to start if the listen-only input monitor (Esc twice) cannot start or reports unhealthy, and the executor re-checks monitor/killswitch liveness before posting input.
- **Sensitive-window masking:** on by default, configured password managers and vault apps in `sensitive_window_apps` are painted black before a frame is gated, encoded, sent to a model, or written to a run log; on Linux X11, AirDrive's own orb, capsule, overlay, and panel windows are masked by PID too. If sensitive apps are configured and window enumeration fails, capture fails closed. Set `mask_sensitive_windows = false` or edit `sensitive_window_apps` in `~/.config/airdrive/config.toml` to change it; matching is by app/process name, so treat it as a strong guard rather than a guarantee and keep other secrets off-screen. Secure/password fields are also skipped by element fast paths and number badges skip sensitive labels.

## What leaves your computer

| Destination | What | When |
| --- | --- | --- |
| Local loopback only | Microphone audio → local speech-to-text on `127.0.0.1:8178`; planner calls → proxy on `127.0.0.1:8179`; both require the per-install Bearer token | While AirDrive runs |
| OpenCode Go (via local proxy) | Task text, screenshots (configured sensitive windows masked black first), and control/OCR context for the selected planner model | During model-backed tasks |
| OpenCode Go (direct, MiMo STT only) | Utterance audio plus compact redacted session context (recent user requests/current task; MiMo only; no fixed vocabulary) | Only if you select MiMo speech-to-text |
| TypeSafe / Jev (via OpenCode Go, if configured) | Action and context for the risk score | Only in Ask-when-risky checks |
| Nowhere else by design | Real API keys never enter the Node sidecar; it gets only the loopback service token in a mode-600 `models.json` and key variables are scrubbed. The services child gets a minimal env and only an explicitly set `OPENCODE_GO_API_KEY`. The services token never leaves loopback. | Always |

Choose Cohere, Parakeet, or GigaAM for speech that stays on the PC; **Parakeet** is the default on fresh installs. Exact local commands and saved workflows run without any model call.

## Speech and models

### Local speech-to-text

Choose the engine in **Settings → Speech-to-text model**. Both the installer and the app default to Parakeet; switch any time. Missing local weights are downloaded in-app with progress and cancellation before the old service is stopped, and the setting is saved only after the switch confirms (a failed switch restores and resyncs the previous model).

| Engine | Runtime model | Size | Notes |
| --- | --- | --- | --- |
| **Parakeet** | `parakeet-tdt-0.6b-v2-int8` | ~631 MB | NVIDIA Parakeet TDT 0.6B v2 int8 via sherpa-onnx; fast and light (installer default) |
| **Cohere** | `cohere-transcribe-2.0-int8` | ~2.1 GB | Cohere Transcribe 2.0 full int8; most accurate, slower to load |
| **GigaAM** | `gigaam-v4-rnnt-int8` | ~244 MB | GigaAM-v4 RNN-T int8 via onnxruntime; Russian + English |
| **MiMo** | `mimo-v2.6-pro` | cloud | MiMo v2.6 Pro audio model via OpenCode Go; no local weights (the one cloud STT option); token deltas stream over SSE into live captions. Uses a neutral verbatim prompt with **no static vocabulary list** and auto-detects the spoken language (Russian stays Russian, English stays English; it never translates), and optionally adds compact, bounded, redacted session context (recent user requests/current task) as untrusted reference data so names from this session are understood without biasing unrelated speech. The global `stt_language` setting is not sent for MiMo so a local-model `en` default cannot pin it to English. When the bundled GigaAM-v4 model is installed (it is on this setup), Cyrillic speech is first transcribed locally by GigaAM-v4 (~0.15 s) and MiMo is used for English/Latin audio or as fallback; MiMo's audio model alone misheard Russian words like “змейка”. Reasoning is kept off: on Go, thinking-enabled streams were slower and sometimes empty/runaway, and effort-based thinking added seconds without improving accuracy. |

Download a local model later with:

```powershell
# Windows
& "$HOME\airdrive-services\.venv\Scripts\python.exe" "$HOME\airdrive-services\download_models.py" --model cohere
```

```bash
# Linux
"$HOME/airdrive-services/.venv/bin/python" "$HOME/airdrive-services/download_models.py" --model cohere
```

Setup uses `AIRDRIVE_STT_ENGINE`, `AIRDRIVE_STT_MODEL`, `AIRDRIVE_STT_LANGUAGE`, `AIRDRIVE_STT_PORT`, `AIRDRIVE_STT_THREADS`, and `AIRDRIVE_PROXY_PORT` under the hood.

### Planner models

Choose a planner and reasoning effort in **Settings → LLM model** and **Reasoning effort**. Models are reached through AirDrive's local proxy (`127.0.0.1:8179`) using your OpenCode Go subscription; the default is `muse-ember-1.1` at `low` effort.

| Model | Default effort |
| --- | --- |
 | `muse-ember-1.1` | `low` — recommended all-round default |
 | `hy4-flash` | `none` — cheapest fast |
 | `deepseek-v4.1-flash` | `low` — cheap all-round |
 | `deepseek-v4.1-flash-fast` | `low` — quick vision |
| `glm-5.3-flash` | `low` — fast vision |
| `gpt-6-luna` | `low` — strong all-round |
| `claude-haiku-5-5` | `low` — fast frontier |
| `gemini-4-argon` | `low` — multimodal |
| `kimi-k3.1-pro` | `high` — deep reasoning |

Pi switches model and thinking level per task; the planner connects through an OpenAI-compatible chat-completions endpoint that supports images and tool calls. With **Adaptive model routing** enabled, AirDrive picks the fast tier for short single-intent tasks while keeping the user's primary model for complex, corrective, Guide, or destructive requests; the Settings model remains the primary. The template at `config/airdrive.toml` documents the loopback URLs, decider, and `adaptive_routing` default.

### Files and logs

| Location | Contents |
| --- | --- |
| `~/.config/airdrive/airdrive.json` | App settings (mode, speech model, planner, effort, confirmations) |
| `~/.config/airdrive/config.toml` | Planner/decider endpoints and defaults, `stt_language`, and `mask_sensitive_windows` / `sensitive_window_apps` |
| `~/.config/airdrive/env` | Linux API key aliases (mode `600`; sourced by `start-airdrive.sh`) |
| `~/.config/airdrive/pi-agent/` | Pi `models.json` (mode `600`; contains only the loopback service token, no vendor keys) |
| `~/.airdrive/service_token` | Per-install loopback service Bearer token (mode `600`) |
| `~/.airdrive/pi-sessions/` | Persistent Pi task sessions (rotated after 12 tasks / 45 min / 24 MB; 6 recent kept; old embedded screenshots pruned after 4 MB) |
| `~/.airdrive/checkpoints.json` | Resumable task checkpoints and completed-step summaries (typed-text step labels sanitized) |
| `~/.airdrive/history.json` | Local task history for the History dialog and Rerun (last 50 tasks) |
| `~/.airdrive/undo_journal.json` | Safe-undo journal for reversible actions and manual undo hints |
| `~/.airdrive/airdrive.log` | App log (redacted, rotated at 2 MiB, mode `600` on POSIX) |
| `~/.airdrive/launch.log` | Linux launcher stdout/stderr when started in the background |
| `~/airdrive-services/` | Loopback service source, `.venv`, models, `server.pid`, and `services.log` / `services.log.err` |

## Troubleshooting

| Symptom | Check | Fix |
| --- | --- | --- |
| Voice or planner fails at startup | `~/airdrive-services` missing, ports 8178/8179 closed, service auth mismatch, or model files missing | Run `.\.venv\Scripts\python.exe -m airdrive.app --doctor` (Windows) or `./.venv/bin/python -m airdrive.app --doctor` (Linux); check `~/airdrive-services/services.log.err`; re-run the installer or pick MiMo/none. Persistent error cards offer **Copy diagnostics** and **Open logs**. |
| Log says *Pi harness unavailable; using built-in planner* | Node missing, `airdrive/pi_runtime/node_modules` missing, or `AIRDRIVE_DISABLE_PI=1` set | Install Node.js 22.19+ and re-run the installer; the built-in planner still works as a fallback. |
| `Ctrl + Space` does nothing | Another app owns the shortcut | On Windows use `Ctrl + Shift + Space`; AirDrive falls back automatically. On Linux check the log for an X11 `XGrabKey` error and confirm you are in an Xorg session. |
| Model switch seems ignored mid-task, or fails after choosing another model | Pending switch/download is queued behind the task, or weights failed to download | It downloads missing weights first and applies after the current task finishes (Cohere takes longer to reload). A failed switch keeps the old model running, resyncs Settings, and reports why in the persistent error card. |
| MiMo returns stray text or no transcript; PTT never finishes while held | Dead microphone endpoint delivering digital silence, or a stale build with silence auto-end | Settings → Microphone should be **Auto** (or pick a working input). AirDrive logs `voice mic: #…` to `~/.airdrive/airdrive.log`; PTT now holds until key release and silent audio is skipped before any cloud STT call. |
| MiMo misheard a technical word, or transcribes Russian as English | A stale installed `~/airdrive-services/server.py`, or a term never used earlier in the session | AirDrive syncs the bundled `services/server.py` into `~/airdrive-services` and restarts an older service by build id. **MiMo v2.6 Pro** uses a neutral verbatim prompt, auto-detects the spoken language (RU/EN; `stt_language` is not sent for MiMo), and adds compact session context (recent requests/current task) — there is **no static vocabulary list**. Say the term once in a request or type it so the session knows it. Thinking/reasoning modes are intentionally off — they were slower and less accurate in testing. |
| MiMo transcribed “open chrome” as “OpenCode” | A stale service from before the static vocabulary was removed | Restart AirDrive (the launcher replaces an older service by build id) or run `server.py --stop` then relaunch. The current neutral prompt contains no vocabulary list and only adds context actually used in this session. |
| Pause/Undo/History controls seem missing or do nothing | No active task, no reversible action recorded, or no checkpoint yet | Use the footer **Pause/Resume** or `Ctrl + Alt + P`; **Undo** only reverses volume/scroll/window-switch/annotations and reports a manual hint for other actions; **History** is in the header and tray menu. Disabling adaptive routing or resuming a checkpoint is available in Settings/History. |
| Auto-talk finalizes while thinking mid-sentence | Thinking pause exceeded the endpoint window, or a stale build with the old 0.5 s cutoff | Current builds wait 2.2 s normally and 4.5 s after an unfinished partial (e.g. “draw a…”), merging resumed speech into one utterance. |
| Agent refuses a click or says it could not locate a control | Duplicate or changed screen targets fail closed by design | Use `show numbers` and `click N`, or restate the exact visible label. |
| Targeted typing or keys is refused with a focus warning | Live targeted input requires verified accessibility focus on the target field; focus moved or could not be confirmed | Click the field or target app first, retry with a fresh `control_id`/label/`x,y`, or omit the target arguments to type or press keys into the current focus. |
| Password manager or vault appears as a black rectangle | Sensitive-window masking is on by default | Add or remove app/process names in `sensitive_window_apps` (or set `mask_sensitive_windows = false`) in `~/.config/airdrive/config.toml`. Capture refuses to proceed instead of leaking a frame if enumeration fails. |
| An old service still answers after updating AirDrive | Stale server process or mismatched build id | Run `server.py --stop` (or re-run the installer); the launcher detects a `/health` build-id mismatch, verifies PID identity, and starts the new server. Check `services.log.err` and remove `server.pid` only when its process is dead. |
| Local speech captions update in chunks instead of token-by-token | Only cloud MiMo streams token deltas | Parakeet, Cohere, and GigaAM stream partial transcripts on a cadence (0.3–0.4 s); MiMo streams SSE deltas into the same captions. |
| Wrong clicks after a dialog moved | Control IDs expire when the screen changes | Let AirDrive observe/find the control again, or start a fresh request. |
| Installer fails on Node or uv | `winget` unavailable or PATH stale (Windows); curl/tar/network issue (Linux) | Install [uv](https://docs.astral.sh/uv/) and [Node.js 22.19+](https://nodejs.org/) manually, open a new terminal, and re-run the installer. |
| Linux: *AirDrive Linux requires an X11/Xorg session* | Logged into native Wayland | Log into an **X11/Xorg** session; on Debian GNOME install `gnome-session-xsession` and pick **GNOME on Xorg**. `XWayland` is not supported except as an explicit debug escape hatch. |
| Linux: hotkeys, clicks, or capture do nothing | `DISPLAY` is unset or another app owns the hotkey | Log into an **X11/Xorg** session; check `~/.airdrive/airdrive.log` for an `XGrabKey` error if another app owns Ctrl+Space/Ctrl+D. |
| Linux: no accessible controls; only OCR works | System Python lacks `pyatspi` or the AT-SPI bus is unavailable | Install `python3-pyatspi` (Debian/Ubuntu) or the equivalent, or accept OCR fallback; check `python3 -c 'import pyatspi'`. |
| Linux: OCR finds nothing | `tesseract` or English traineddata missing | Install `tesseract-ocr` and `tesseract-ocr-eng`; verify `tesseract --list-langs`; optional override `AIRDRIVE_TESSERACT_LANG`. |
| Linux: Qt aborts with an `xcb` plugin error | Missing xcb/xkb runtime libraries | Re-run `./install.sh` to install `libxcb-cursor0`, `libxkbcommon-x11-0`, and friends, then log in again. |
| Linux: shortcut launches but planning has no key | `~/.config/airdrive/env` missing or unreadable | Re-run `./install.sh` at the hidden key prompt, or create the file with mode `600` as shown above. |

Logs: `~/.airdrive/airdrive.log` and `~/airdrive-services/services.log(.err)`.

## FAQ

**Do I need an API key?**
For model-backed tasks, yes — an OpenCode Go key in your Windows User environment or in `~/.config/airdrive/env` on Linux (mode `600`). The installer can prompt for it once without echoing or logging it. Exact local commands, `show numbers`, and saved workflows work with no key and no model call.

**Does AirDrive work on macOS or Linux?**
macOS is not supported. AirDrive supports **Windows 10/11 x64** and **Linux X11/Xorg** (x86_64 or arm64). The Linux port has native XTEST input, X11 capture/display handling, active `XGrabKey` global hotkeys, Tesseract OCR, optional AT-SPI2 grounding, a Linux installer/launcher, and a matching UI. Native Wayland is not supported because it blocks global capture, absolute pointer injection, and global hotkeys for ordinary apps; use an Xorg/X11 session.

**What leaves my PC?**
Mic audio stays in the loopback speech service unless you pick MiMo STT. Model tasks send task text and screenshots through the local proxy to OpenCode Go; Ask-when-risky checks may send action context to TypeSafe/Jev through Go. Real keys never enter the Pi sidecar process. See [What leaves your computer](#what-leaves-your-computer).

**Will AirDrive take over my mouse?**
Only in **Drive** mode, and every action passes through the safety gate. **Dry-run** posts nothing; **Guide** never clicks or types. Say *“stop”* or press `Esc` twice to stop everything.

**Why did it refuse to click something?**
Grounding is fail-closed. If two controls match equally, a `control_id` is stale, or the target is off-screen, AirDrive returns an error instead of guessing. Re-observe or use numbered targets.

**Can I use it without a local speech model?**
Yes. Pick **MiMo** in Settings (cloud transcription through your OpenCode Go key), or run `install.ps1 -SkipModels` (Windows) / `./install.sh --skip-models` (Linux), then choose a model later. The local fast-path commands don't need speech-to-text either.

**Can I run multi-step routines without a model?**
Yes. Save a workflow (for example `save workflow find-text [...]`) and replay it locally; placeholders are typed separately and cannot become commands.

**Where are my settings, sessions, and logs?**
`~/.config/airdrive/airdrive.json`, `~/.config/airdrive/config.toml`, `~/.config/airdrive/env` (Linux keys), `~/.airdrive/pi-sessions/`, `~/.airdrive/airdrive.log`, `~/.airdrive/launch.log` (Linux), and `~/airdrive-services/services.log`.

## Development

The app package lives in `airdrive/` with the engine core in `airdrive/core/` and the Pi sidecar in `airdrive/pi_runtime/`. Loopback service sources live in `services/`. Run the installer once to create `.venv` and the Pi runtime before developing.

```powershell
# Windows
uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q

# regenerate the README/social images (Windows fonts)
$env:QT_QPA_PLATFORM = "offscreen"
$env:QT_QPA_FONTDIR = "C:\Windows\Fonts"
.\.venv\Scripts\python.exe scripts\make_readme_assets.py
```

```bash
# Linux
uv pip install --python .venv/bin/python -r requirements-dev.txt
./.venv/bin/python -m pytest -q
```

Dependencies are pinned in `requirements.txt`. `dxcam==0.3.0` is a Windows-only dependency used for optional DXGI capture: if it is missing or fails, AirDrive automatically falls back to `mss`. `mss` remains the capture backend on Linux X11, and Linux-only dependencies (`python-xlib`) are marked for `linux`. `comtypes` 1.5.0 is installed on Windows as a transitive dependency of `uiautomation`/`dxcam`.

Test suite: the `tests/test_airdrive_*.py`, Wave 0 `tests/test_w0_*.py`, Wave 1 `tests/test_w1_*.py`, and Wave 2 `tests/test_w2_*.py` files cover local parsing and system commands, natural label clicks, workflows, adaptive voice endpointing/streaming/PTT pre-roll and mute epochs, OCR/UIA/AT-SPI matching and focus verification, sensitive-window masking, speculative Pi runs with mutation gating, session rotation and repeat/turn limits, consolidated sequence confirmation, outcome verification and sequence recovery, checkpoints/pause/undo/history, adaptive routing, multi-monitor/DPI coordinate mapping, STT session context and neutral MiMo prompting, settings, safety-gate behavior, engine parity, Pi bridge/harness parity, capsule/orb/overlay rendering, capture efficiency, service build-id/PID/TTL behavior, STT speed, Linux/X11 support, and installer/CI scripts. Both Linux and Windows GitHub Actions workflows run the suite.

### Benchmark suite

```powershell
# Offline deterministic regression (59 scenarios, 11 categories; no network/model calls/live input)
.\.venv\Scripts\python.exe -m airdrive.benchmarks
.\.venv\Scripts\python.exe -m airdrive.benchmarks --markdown --out bench-report.md
.\.venv\Scripts\python.exe -m airdrive.benchmarks --fail-under 0.95
# Real desktop prompts for manual/live evaluation
.\.venv\Scripts\python.exe -m airdrive.benchmarks --list-live
```

`airdrive bench-suite` (alias `benchmark`) runs the same catalog: each case executes real local parsers, routing, verification, checkpoint/undo, safety and coordinate helpers; latency budgets are enforced per case. The suite is an **offline regression signal** — it does not measure live model quality, real desktop input, token cost, or cloud latency; the separate `--list-live` prompts are for that manual evaluation.

On Windows, the current local suite reports **630 passed, 10 skipped** (Linux/X11-only tests, 2 opt-in dxcam tests, POSIX-only file-mode checks, and 3 Linux shell-syntax tests that run in Linux CI).

## Credits and license

AirDrive is released under the **MIT License** (see [LICENSE](LICENSE)). Portions of the engine core are derived from the Freefall project (MIT); command-layer and workflow semantics are adapted from OpenSky (MIT). The Pi coding-agent SDK packages are MIT. The recent speed direction is inspired by Skydive; no Skydive code is bundled. Local speech model credits and licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

If you find AirDrive useful, star the repository and share a screenshot of your favourite orb state.
