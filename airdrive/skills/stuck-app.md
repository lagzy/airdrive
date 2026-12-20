---
name: stuck-app
description: Diagnose a frozen, hidden, unresponsive, or misbehaving app and recover safely without losing the user's work.
triggers: app frozen, not responding, stuck, hung, unresponsive, spinning, won't open, stopped working
tools: desktop_observe, desktop_wait, desktop_verify, desktop_find_control, desktop_hover, desktop_click, desktop_keys, desktop_sequence
---
# Troubleshooting a stuck app

Use this when an app is frozen, slow, hidden behind another window, or not
responding to input. Protect unsaved work first; never force-kill an app as a
first move.

## Check what is actually happening
1. `desktop_observe` and read the foreground app, window title, freshness
   (`frame_seq`, `age_ms`, `changed`), OCR text, and the screenshot. A screen
   that does not change can mean a frozen app, a blocking dialog, or a busy
   spinner.
2. Wait 1-2 seconds with `desktop_wait` (`ms: 1500`), then `desktop_observe`
   again. Slow launches and saves often recover on their own.
3. Look for a hidden or off-screen modal: a dimmed window, a taskbar
   flash/highlight, a second window in the task switcher (`alt+tab`), or a
   small dialog behind the main window. Read any dialog text before acting.
4. Check for a progress indicator or status bar. Hover unclear controls with
   `desktop_hover` to reveal a tooltip. Use `desktop_verify` (`expect_app`,
   `expect_title`, or `expect_text`) to confirm whether the app actually
   changed state.

## Try safe recovery steps
- Refocus the app with `desktop_keys` (`keys: "alt+tab"`) or by clicking its
  visible taskbar button or title bar, then wait and observe again. Confirm
  focus with `desktop_verify` before sending more keys.
- If a non-destructive dialog is blocking the app, dismiss it with
  `Escape` or its `Cancel`/`Close`/`Not now` button. Never click `Discard`,
  `Delete`, `Replace`, or `Force Quit` unless the user explicitly approves
  losing that work.
- Click once on a responsive-looking control and wait; do not click the same
  spot repeatedly. Repeated clicks can queue actions or trigger duplicate
  dialogs once the app unfreezes.
- Avoid closing the window or ending the process while a save, upload, or
  install is in progress. If the title bar shows an asterisk or "unsaved",
  assume closing will lose work.
- Keep everything in the app UI. AirDrive cannot inspect processes; do not
  claim an app is dead unless the screen shows an error or the window
  refuses to change across several waits.

## When it will not recover
- Report exactly what you observed: app and window title, whether the frame
  changed, any error text, what you tried, and how long you waited.
- Suggest safe next steps for the user: wait longer, check the taskbar or
  system tray for a hidden prompt, confirm a network/drive connection, or
  save elsewhere if possible.
- If the user asks to close or restart the stuck app, first confirm whether
  unsaved work matters. Use the app's own close path (`alt+f4` or the close
  button) and handle any save prompt carefully; leave Task Manager or forced
  termination to the user unless they explicitly direct it and accept losing
  unsaved changes.
- After any recovery, verify with `desktop_verify` and `desktop_observe`
  that the app is responding and the expected document or dialog is visible.
