---
name: file-organization
description: Organize, rename, move, or tidy files and folders through the file manager UI without destructive mistakes.
triggers: organize files, clean downloads, move files, rename folder, sort documents, tidy desktop
tools: desktop_open, desktop_observe, desktop_find_control, desktop_click, desktop_drag, desktop_keys, desktop_type, desktop_verify, desktop_sequence, desktop_wait
---
# File organization

Use this when the user wants files or folders sorted, renamed, moved, grouped
into folders, or tidied. Work only through the visible file manager; AirDrive
has no filesystem tools.

## Confirm scope first
- Confirm the folder and the goal (for example, group Downloads into
  "Invoices", "Photos", "Installers") and whether anything may be deleted.
- If the request is vague ("clean up my files"), inspect first, then propose
  a concrete plan and ask before moving or deleting anything.
- Never delete files, empty the Recycle Bin, or overwrite an existing file
  without explicit user confirmation. Prefer moving into a folder over
  deleting.

## Open the folder
- Use `desktop_open` with a known folder name such as `downloads`,
  `documents`, or `desktop` when available.
- For any other location, open File Explorer, press `desktop_keys`
  (`keys: "ctrl+l"`), `desktop_type` the path into the address bar, and press
  `desktop_keys` (`keys: "return"`).
- `desktop_observe` and confirm the window title and address bar match the
  intended folder. Use `desktop_verify` with `expect_title` if unsure.

## Basic file operations
- Inspect the listing first. Switch view or sort order with the toolbar or
  column headers so names, dates, and types are readable.
- Select one item with `desktop_click`. For several non-adjacent items, hold
  `ctrl` and click each one; for a range, click the first, hold `shift`, and
  click the last. Avoid `ctrl+a` unless the user explicitly wants every item.
- Rename with `desktop_keys` (`keys: "f2"`), type the new name with
  `desktop_type`, and confirm with `return`. Keep the existing extension
  unless the user asked to change the file type.
- Create a folder with `desktop_keys` (`keys: "ctrl+shift+n"`), type its name,
  and press `return`.
- Move items with `ctrl+x` (cut), open the destination folder, and `ctrl+v`
  (paste). Dragging with `desktop_drag` works for a visible destination but
  is easier to misdrop; prefer cut and paste.
- Use `desktop_sequence` for known-safe batches such as create folder, type
  name, confirm, verify. Keep batches small and inspect the final screenshot.

## Verify and report
- After moving or renaming, `desktop_observe` (or `desktop_verify` with
  `expect_text` on the file name) to confirm the item appears in the
  destination with the right name.
- If a name conflict dialog appears, stop and read both names; do not choose
  Replace unless the user approved replacing that specific file.
- Report exactly what changed: source folder, destination folder, files
  renamed or moved, and anything skipped.
