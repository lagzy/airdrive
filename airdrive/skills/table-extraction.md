---
name: table-extraction
description: Extract rows and columns from spreadsheets, web tables, or on-screen tables without inventing values.
triggers: spreadsheet, table, extract rows, csv, copy columns, excel, google sheets, tabular data
tools: desktop_observe, desktop_browser, desktop_scroll, desktop_click, desktop_type, desktop_keys, desktop_verify, desktop_sequence, desktop_answer
---
# Spreadsheet and table extraction

Use this to pull values out of a spreadsheet, web table, report, or PDF-like
table shown on screen, or to enter a small table into a sheet.

## Identify the source and output
- Web table: prefer `desktop_browser`. `observe` returns the page title,
  URL, visible text excerpt, and interactive elements; `scroll` (`pages` or
  `dy`) moves down, and `observe` again after every scroll so refs and text
  stay current.
- Spreadsheet or desktop app: use `desktop_observe`. OCR lines and the
  attached screenshot are your data source; there is no clipboard or
  filesystem read tool, so values must be visible on screen.
- Confirm with the user what output they want: a compact markdown table in
  the answer, a specific column, totals, or rows typed into a sheet.

## Read carefully
1. Capture the header row first and write down the exact column names and
   order, including units, dates, and currency symbols.
2. Read rows in small batches. Scroll or page down, overlap the last visible
   row with the next screen, and keep a running index so no row is skipped
   or duplicated. Note row numbers when visible.
3. OCR can confuse look-alike characters (`0`/`O`, `1`/`l`/`I`, `5`/`S`,
   decimals, minus signs). If a value matters and is ambiguous, zoom in with
   `desktop_keys` (`keys: "ctrl+plus"`), widen the column, or ask the user.
4. Do not guess hidden rows, clipped cells, filtered-out records, merged-cell
   labels, or formula results that are not displayed. Say what was off-screen
   or unreadable and what you skipped.
5. Watch for totals, footnotes, repeated headers, blank separator rows, and
   multi-line cell text; keep them out of the data rows and report them
   separately.

## Entering data into a spreadsheet
- Navigate to the target cell with `desktop_click`, or move with
  `desktop_keys` (`tab`, `return`, arrows). Type each value with
  `desktop_type` into the selected cell.
- Some apps keep the cell in edit mode after typing: confirm with
  `desktop_keys` (`return` or `tab`) before moving on. There is no clipboard
  paste tool, so enter cells individually or in small `desktop_sequence`
  batches, and verify a few populated cells with `desktop_observe`.
- Before overwriting existing cells, check whether the range is empty. Never
  clear or replace a populated sheet without explicit confirmation.

## Report
- Present the extracted table clearly, with the header row and units. State
  the source (page/app, sheet/tab, visible range) and any rows or columns
  that were skipped or uncertain.
- For large extracts, summarize the counts and show representative rows
  rather than claiming complete coverage you could not see.
