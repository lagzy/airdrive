"""Local real-time controller runtime for AirDrive's ``desktop_controller`` tool.

The planner writes a small Python controller (``def run(api): ...``) for fast,
repetitive or real-time desktop interaction. AirDrive runs it in a subprocess
at capture speed, so cloud-model turn latency stays out of the per-action loop.

No game/app-specific behavior lives here. A controller can only:
  * observe the live screen via ``api.grab()``/``api.grab_roi()`` (RGB numpy
    array, same pixel space as ``desktop_observe``; latest frame immediately),
    or wait for a newer frame via ``api.next_frame()``/``api.wait_change()``,
    and  * send ordinary keyboard/mouse input via ``api.press/click/drag/scroll/...``;
    pointer coordinates are frame pixels in ``[0, frame_width) x [0, frame_height)``
    and keys may be single keys or modifier chords (e.g. ``shift+w``, ``alt+tab``);
    OCR menu helpers ``api.click_text(text, ...)`` and ``api.wait_for_text(...)``
    find and click visible labels.

Source is AST-checked and runs with a restricted builtin/import set: no files,
OS, network, window handles or app/game internals. It is therefore a general
"eyes + hands" loop, not a cheat path.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import builtins
import json
import types
import math
import numbers
import os
import re
import subprocess
import symtable
import sys
import threading
import time
import traceback
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any

from .core.act.self_window import point_is_own_window

MAX_CODE_BYTES = 80_000
MAX_CODE_LINES = 1_500
MAX_AST_NODES = 30_000
MAX_LOGS = 250
MAX_LOG_CHARS = 2_000
MAX_TYPED_CHARS = 1_000
STATE_SNAPSHOT_MAX_KEYS = 32
STATE_SNAPSHOT_MAX_BYTES = 3072
MAX_CHECKPOINTS = 16
MAX_CHECKPOINT_BYTES = 4096
MAX_CHECKPOINT_TAG_CHARS = 64
MAX_MOUSE_RELATIVE = 10_000.0
MAX_HOLD_MS = 2_000
MAX_DRAG_MS = 5_000
MAX_MOVE_MS = 2_000
DEFAULT_HOLD_MS = 30
# wait_change only reports a meaningful change: a single noisy pixel must not
# count. A region counts as changed when at least max(16, 0.05% of its pixels)
# differ above the threshold.
CHANGE_MIN_PIXELS = 16.0
CHANGE_MIN_FRACTION = 0.0005
# A long controller call that has already sent input and then goes this long
# without any new input is almost always stuck on an unrecognized screen
# (start/menu/game-over prompt) or a broken detection loop. Stop it early so
# the planner gets the final frame + diagnostics instead of waiting out the
# full run (held keys/buttons count as continuous input and are exempt).
NO_INPUT_STALL_SECONDS = 30.0
# Faster static-screen detector: after the controller has sent input, a screen
# that shows no change and receives no input for this long is dead (e.g. a
# start/game-over menu it does not recognize). This applies to short validation
# runs too; without it a 20s pilot can burn its whole budget on one menu.
STATIC_STALL_SECONDS = 6.0
# Observation-only dead loop: a controller that keeps grabbing frames for this
# long without sending ANY input (e.g. a menu/region it never recognizes) is
# stuck even though the input-based stall watchdogs are not armed yet.
ZERO_INPUT_STALL_SECONDS = 25.0
# Target-window guard: how long to wait for the target to regain focus after
# focus moves to another app (e.g. Chrome loses focus to the console/desktop),
# and how often to poll while waiting.
TARGET_FOCUS_WAIT_SECONDS = 2.0
TARGET_FOCUS_POLL_SECONDS = 0.02
# Keyboard games keep running while focus is elsewhere.  Waiting 0.35 s
# before restoring the target window lets a fast snake cover several cells
# blind (and crash), so attempt the first safe refocus almost immediately.
TARGET_REFOCUS_FIRST_DELAY_S = 0.02
TARGET_REFOCUS_RETRY_DELAY_S = 0.35
# Process/window checks can enumerate all top-level windows; cache them briefly
# so check_stop() stays cheap when called before every input/grab/sleep.
TARGET_CHECK_CACHE_SECONDS = 0.15
# Repeated identical click guard: a click on the same coordinate/button repeated
# this many times in a short window almost always means a stuck menu/retry loop.
DEFAULT_REPEAT_CLICK_LIMIT = 6
DEFAULT_REPEAT_CLICK_WINDOW_S = 3.0
# OCR diagnostics attached to abnormal stops: bounded JSON-safe text lines.
DIAG_VISIBLE_TEXT_MAX_LINES = 12
DIAG_VISIBLE_TEXT_MAX_CHARS = 40

ALLOWED_IMPORTS = frozenset(
    {
        "__future__",
        "collections",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "numpy",
        "PIL",
        "PIL.Image",
        "PIL.ImageChops",
        "PIL.ImageDraw",
        "PIL.ImageFilter",
        "PIL.ImageOps",
        "PIL.ImageStat",
        "random",
        "re",
        "statistics",
        "time",
        "typing",
    }
)
BLOCKED_NAMES = frozenset(
    {
        "__builtins__",
        "__import__",
        "breakpoint",
        "compile",
        "ctypes",
        "delattr",
        "dir",
        "eval",
        "exec",
        "format",
        "getattr",
        "globals",
        "help",
        "input",
        "locals",
        "memoryview",
        "object",
        "open",
        "os",
        "pathlib",
        "property",
        "setattr",
        "shutil",
        "socket",
        "subprocess",
        "super",
        "sys",
        "tempfile",
        "threading",
        "type",
        "vars",
    }
)
BLOCKED_ATTRS = frozenset(
    {
        "chmod",
        "chown",
        "chdir",
        "close",
        "connect",
        "ctypes",
        "ctypeslib",
        "DataSource",
        "distutils",
        "dump",
        "environ",
        "eval",
        "exec",
        "execl",
        "execle",
        "execlp",
        "execv",
        "execve",
        "execvp",
        "f2py",
        "fdopen",
        "fileno",
        "fork",
        "format",
        "format_map",
        "fromfile",
        "fromregex",
        "genfromtxt",
        "getcwd",
        "getenv",
        "getstate",
        "glob",
        "importlib",
        "inspect",
        "io",
        "kill",
        "link",
        "listdir",
        "load",
        "loadtxt",
        "lstat",
        "marshal",
        "memmap",
        "mkdir",
        "mkdtemp",
        "mkstemp",
        "open",
        "os",
        "pathlib",
        "pickle",
        "pkgload",
        "popen",
        "putenv",
        "read",
        "read_text",
        "readlink",
        "recfromcsv",
        "recfromtxt",
        "remove",
        "rename",
        "rmdir",
        "save",
        "savetxt",
        "savez",
        "savez_compressed",
        "scandir",
        "sendall",
        "setstate",
        "shutil",
        "socket",
        "source",
        "spawn",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "stat",
        "subprocess",
        "symlink",
        "sys",
        "system",
        "tempfile",
        "testing",
        "threading",
        "tofile",
        "tmpfile",
        "unlink",
        "urlopen",
        "walk",
        "write",
        "write_text",
    }
)
SAFE_NUMPY_ATTRS = frozenset(
    {
        "abs",
        "absolute",
        "add",
        "all",
        "allclose",
        "amax",
        "amin",
        "angle",
        "any",
        "arange",
        "argmax",
        "argmin",
        "argpartition",
        "argsort",
        "argwhere",
        "around",
        "array",
        "array_equal",
        "array_split",
        "asanyarray",
        "asarray",
        "asarray_chkfinite",
        "ascontiguousarray",
        "atleast_1d",
        "atleast_2d",
        "average",
        "bincount",
        "bitwise_and",
        "bitwise_or",
        "bitwise_xor",
        "block",
        "bool_",
        "bool8",
        "broadcast_to",
        "ceil",
        "choose",
        "compress",
        "clip",
        "column_stack",
        "concatenate",
        "convolve",
        "copy",
        "corrcoef",
        "count_nonzero",
        "cross",
        "cumprod",
        "cumsum",
        "deg2rad",
        "diag",
        "diagonal",
        "diff",
        "digitize",
        "divide",
        "dot",
        "dstack",
        "dtype",
        "e",
        "empty",
        "empty_like",
        "equal",
        "exp",
        "expand_dims",
        "extract",
        "eye",
        "fabs",
        "flatnonzero",
        "flip",
        "fliplr",
        "flipud",
        "float16",
        "float32",
        "float_",
        "float64",
        "double",
        "half",
        "int_",
        "intp",
        "linalg",
        "longdouble",
        "matrix",
        "object_",
        "single",
        "str_",
        "uint",
        "uintp",
        "void",
        "complex_",
        "complex64",
        "complex128",
        "floor",
        "floor_divide",
        "fmod",
        "full",
        "full_like",
        "greater",
        "greater_equal",
        "hstack",
        "histogram",
        "hypot",
        "identity",
        "indices",
        "ix_",
        "imag",
        "int8",
        "int16",
        "int32",
        "int64",
        "interp",
        "intersect1d",
        "isclose",
        "isfinite",
        "isinf",
        "isnan",
        "isreal",
        "isscalar",
        "isin",
        "kron",
        "left_shift",
        "lexsort",
        "less",
        "less_equal",
        "linspace",
        "log",
        "log10",
        "log2",
        "logical_and",
        "logical_not",
        "logical_or",
        "logical_xor",
        "matmul",
        "max",
        "maximum",
        "mean",
        "median",
        "meshgrid",
        "mgrid",
        "min",
        "minimum",
        "mod",
        "moveaxis",
        "multiply",
        "nanmax",
        "nanmean",
        "nanmedian",
        "nanmin",
        "nanstd",
        "nansum",
        "ndarray",
        "negative",
        "newaxis",
        "nonzero",
        "not_equal",
        "ogrid",
        "ones",
        "ones_like",
        "outer",
        "pad",
        "partition",
        "percentile",
        "pi",
        "piecewise",
        "polyfit",
        "polyval",
        "power",
        "prod",
        "ptp",
        "quantile",
        "rad2deg",
        "ravel",
        "real",
        "remainder",
        "repeat",
        "ravel_multi_index",
        "reshape",
        "right_shift",
        "rint",
        "roll",
        "rollaxis",
        "rot90",
        "round",
        "row_stack",
        "searchsorted",
        "select",
        "setdiff1d",
        "shape",
        "sign",
        "sin",
        "sinh",
        "sort",
        "split",
        "sqrt",
        "square",
        "squeeze",
        "stack",
        "std",
        "subtract",
        "sum",
        "swapaxes",
        "take",
        "tan",
        "tanh",
        "tile",
        "trace",
        "transpose",
        "tril",
        "triu",
        "true_divide",
        "trunc",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "union1d",
        "unique",
        "unravel_index",
        "unwrap",
        "var",
        "vdot",
        "vstack",
        "where",
        "zeros",
        "zeros_like",
    }
)
SAFE_NUMPY_LINALG_ATTRS = frozenset(
    {
        "cholesky",
        "det",
        "eig",
        "eigh",
        "inv",
        "lstsq",
        "matrix_rank",
        "multi_dot",
        "norm",
        "pinv",
        "qr",
        "solve",
        "svd",
        "tensordot",
        "trace",
    }
)
SAFE_NUMPY_RANDOM_ATTRS = frozenset(
    {
        "Generator",
        "choice",
        "default_rng",
        "integers",
        "normal",
        "permutation",
        "rand",
        "randint",
        "randn",
        "random",
        "seed",
        "shuffle",
        "uniform",
    }
)
_PIL_SUBMODULES = ("Image", "ImageChops", "ImageDraw", "ImageFilter", "ImageOps", "ImageStat")
_PIL_SUBMODULES_STR = frozenset(_PIL_SUBMODULES)
# Read-only standard-library regex surface. ``compile`` is normally in
# BLOCKED_NAMES (to hide the builtin compile), but re.compile is a safe
# pattern compiler and is explicitly allow-listed on re module aliases.
SAFE_RE_ATTRS = frozenset(
    {
        "A",
        "ASCII",
        "DOTALL",
        "I",
        "IGNORECASE",
        "L",
        "LOCALE",
        "M",
        "MULTILINE",
        "Match",
        "NOFLAG",
        "Pattern",
        "RegexFlag",
        "S",
        "T",
        "TEMPLATE",
        "U",
        "UNICODE",
        "VERBOSE",
        "X",
        "compile",
        "error",
        "escape",
        "findall",
        "finditer",
        "fullmatch",
        "match",
        "search",
        "split",
        "sub",
        "subn",
    }
)


class ControllerValidationError(ValueError):
    """The submitted controller source is invalid or uses a blocked feature."""


class ControllerStopped(RuntimeError):
    """User stop, kill switch or controller time limit was reached."""


class ControllerFinished(RuntimeError):
    """The controller called ``api.finish(...)``."""


def _module_bound_names(tree: ast.AST) -> tuple[set[str], bool]:
    """Names bound at module scope; also report a star import (conservative)."""
    names: set[str] = set()
    has_star = False

    def scan(node: ast.AST) -> None:
        nonlocal has_star
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            # Decorators/defaults can reference names but cannot bind module
            # names; skip function/class bodies (their locals are not globals).
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".", 1)[0])
            return
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    has_star = True
                else:
                    names.add(alias.asname or alias.name)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
            return
        if isinstance(node, ast.ExceptHandler) and node.name:
            names.add(str(node.name))
        for child in ast.iter_child_nodes(node):
            scan(child)

    scan(tree)
    return names, has_star


def _undefined_global_names(code: str, tree: ast.AST) -> dict[str, int]:
    """Find referenced global names with no module binding or allowed builtin.

    This catches common controller-authoring mistakes (forgetting
    ``import numpy as np``, a stray helper reference) immediately, before a
    subprocess is spawned and screen capture warms up.
    """
    bound, has_star = _module_bound_names(tree)
    if has_star:
        return {}
    allowed_builtins = set(_safe_builtins(lambda *a, **k: None).keys())
    allowed = bound | allowed_builtins
    try:
        table = symtable.symtable(code, "<controller>", "exec")
    except (SyntaxError, ValueError):
        return {}
    missing: set[str] = set()

    def visit(tbl) -> None:
        for sym in tbl.get_symbols():
            name = sym.get_name()
            if (
                sym.is_referenced()
                and sym.is_global()
                and not sym.is_assigned()
                and not sym.is_imported()
                and name not in allowed
            ):
                missing.add(name)
        for child in tbl.get_children():
            visit(child)

    visit(table)
    if not missing:
        return {}
    lines: dict[str, int] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in missing
            and node.id not in lines
        ):
            lines[node.id] = int(getattr(node, "lineno", 0) or 0)
    return lines


def validate_controller_code(code: Any) -> str:
    """Validate source with a strict AST allowlist; return runnable source.

    The only repair performed is normalizing the common
    ``frame, changed = api.next_frame(...)`` mistake into one assignment.
    """
    if not isinstance(code, str):
        raise ControllerValidationError("code must be a string")
    if not code.strip():
        raise ControllerValidationError("code is empty; define def run(api): ...")
    encoded = code.encode("utf-8", "replace")
    if len(encoded) > MAX_CODE_BYTES:
        raise ControllerValidationError(f"code is too large ({len(encoded)} bytes; max {MAX_CODE_BYTES})")
    if code.count("\n") + 1 > MAX_CODE_LINES:
        raise ControllerValidationError(f"code has too many lines (max {MAX_CODE_LINES})")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ControllerValidationError(f"SyntaxError at line {exc.lineno}: {exc.msg}") from None
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise ControllerValidationError(f"code is too complex ({len(nodes)} AST nodes; max {MAX_AST_NODES})")
    re_aliases: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if str(alias.name) == "re":
                    re_aliases.add(str(alias.asname or "re"))

    for node in nodes:
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if str(alias.name) not in ALLOWED_IMPORTS:
                    raise ControllerValidationError(
                        f"line {line}: import {alias.name!r} is not allowed; only screen/input + math/imaging imports are available"
                    )
                # Aliasing an allow-listed module (even as ``_m``) is safe: the
                # facade only exposes allowed attributes.
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise ControllerValidationError(f"line {line}: relative imports are not allowed")
            mod = str(node.module or "")
            if mod not in ALLOWED_IMPORTS:
                raise ControllerValidationError(
                    f"line {line}: import from {mod!r} is not allowed; only screen/input + math/imaging imports are available"
                )
            for alias in node.names:
                name = str(alias.name)
                if name == "*":
                    raise ControllerValidationError(f"line {line}: star imports are not allowed")
                if mod == "re":
                    if name not in SAFE_RE_ATTRS:
                        raise ControllerValidationError(
                            f"line {line}: re attribute {name!r} is not allowed in controllers"
                        )
                elif name.startswith("_") or name in BLOCKED_NAMES or name in BLOCKED_ATTRS:
                    raise ControllerValidationError(f"line {line}: import name {name!r} is not allowed")
                if mod == "numpy" and name not in SAFE_NUMPY_ATTRS:
                    raise ControllerValidationError(
                        f"line {line}: numpy attribute {name!r} is not allowed in controllers"
                    )
        elif isinstance(node, ast.AsyncFunctionDef):
            raise ControllerValidationError(
                f"line {line}: async functions are not supported; define a synchronous def run(api):"
            )
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if str(node.name).startswith("_"):
                raise ControllerValidationError(f"line {line}: private/dunder name {node.name!r} is not allowed")
        elif isinstance(node, ast.Attribute):
            attr = str(node.attr)
            blocked_attr = (
                attr.startswith("_") or attr in BLOCKED_ATTRS or attr in BLOCKED_NAMES
            )
            if blocked_attr:
                # Allow ``re.compile(...)`` on a validated/imported re alias.
                re_compile = (
                    attr == "compile"
                    and isinstance(node.value, ast.Name)
                    and node.value.id in re_aliases
                )
                if not re_compile:
                    raise ControllerValidationError(f"line {line}: attribute {attr!r} is not allowed")
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                raise ControllerValidationError(
                    f"line {line}: attribute assignment/deletion is not allowed in controllers"
                )
        elif isinstance(node, ast.Name):
            name = str(node.id)
            if name.startswith("__") or name in BLOCKED_NAMES:
                raise ControllerValidationError(f"line {line}: name {name!r} is not allowed")
    try:
        compile(tree, "<controller>", "exec")
    except SyntaxError as exc:
        raise ControllerValidationError(
            f"SyntaxError at line {exc.lineno or 0}: {exc.msg}"
        ) from None
    except ValueError as exc:
        raise ControllerValidationError(f"invalid controller code: {exc}") from None
    missing = _undefined_global_names(code, tree)
    if missing:
        names = sorted(missing)
        first = names[0]
        line = missing.get(first, 0)
        label = "name" if len(names) == 1 else "names"
        listed = ", ".join(repr(name) for name in names[:4])
        raise ControllerValidationError(
            f"NameError at line {line}: undefined {label} {listed}. "
            "Import the module (for example `import numpy as np`) or define the helper before use."
        )
    return _rewrite_next_frame_unpack(code)


_NEXT_FRAME_PAIR_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)(?P<a>[A-Za-z]\w*)[ \t]*,[ \t]*(?P<b>[A-Za-z]\w*)"
    r"[ \t]*=[ \t]*(?P<call>api\.next_frame\([^)\n]*\))"
    r"(?P<comment>[ \t]*(?:#.*)?)$"
)


def _rewrite_next_frame_unpack(code: str) -> str:
    """Repair the common ``frame, changed = api.next_frame(...)`` mistake.

    ``next_frame`` returns one frame (``wait_change`` returns a pair). Models
    repeatedly unpack it despite the prompt; rewriting the assignment avoids
    an otherwise wasted controller run. ``changed`` is set True because
    next_frame already waits for the newest published frame.
    """

    def repl(match: re.Match[str]) -> str:
        indent = match.group("indent")
        return (
            f"{indent}{match.group('a')} = {match.group('call')}{match.group('comment')}\n"
            f"{indent}{match.group('b')} = True"
        )

    return _NEXT_FRAME_PAIR_RE.sub(repl, code)


class _ModuleFacade:
    """Read-only facade over an allowed module; hides modules/OS/file APIs."""

    __slots__ = ("_module", "_label", "_allow", "_nested")

    def __init__(self, module, label: str, allow=None, nested=None) -> None:
        object.__setattr__(self, "_module", module)
        object.__setattr__(self, "_label", str(label))
        object.__setattr__(self, "_allow", allow)
        object.__setattr__(self, "_nested", nested or {})

    def __getattr__(self, attr: str):
        if not isinstance(attr, str) or attr.startswith("_"):
            raise AttributeError(f"{self._label}.{attr} is not available")
        allow = object.__getattribute__(self, "_allow")
        allowlisted = allow is not None and attr in allow
        if (attr in BLOCKED_ATTRS or attr in BLOCKED_NAMES) and not allowlisted:
            raise AttributeError(f"{self._label}.{attr} is not available")
        nested = object.__getattribute__(self, "_nested")
        if attr in nested:
            return nested[attr]
        if allow is not None and attr not in allow:
            raise AttributeError(f"{self._label}.{attr} is not available")
        val = getattr(self._module, attr)
        if isinstance(val, types.ModuleType):
            raise AttributeError(f"{self._label}.{attr} (module) is not available")
        return val

    def __setattr__(self, name, value) -> None:
        raise AttributeError("module facades are read-only")

    def __dir__(self):
        allow = object.__getattribute__(self, "_allow")
        if allow is None:
            return []
        nested = object.__getattribute__(self, "_nested")
        return sorted(set(allow) | set(nested))


_PUBLIC_API_ATTRS = frozenset(
    {
        "auto_restarts",
        "bfs",
        "cell_fractions",
        "checkpoint",
        "click",
        "click_text",
        "color_mask",
        "components",
        "detect_grid",
        "describe_scene",
        "diff",
        "drag",
        "elapsed_s",
        "estimate_motion",
        "find_all_color",
        "find_board_grid",
        "find_buttons",
        "find_color",
        "find_playfield",
        "find_text",
        "finish",
        "game_grid_chase",
        "frame_height",
        "frame_info",
        "frame_width",
        "grab",
        "grab_roi",
        "hsv_mask",
        "key_down",
        "key_up",
        "log",
        "match_template",
        "mask_grid",
        "maze_step",
        "motion_components",
        "mouse_down",
        "mouse_up",
        "move",
        "move_relative",
        "nearest",
        "next_frame",
        "ocr",
        "press",
        "press_edge",
        "progress",
        "range_mask",
        "read_screen",
        "release_keys",
        "sample_cells",
        "start_game",
        "sample_grid",
        "scroll",
        "sleep",
        "state",
        "stats",
        "stop_requested",
        "top_colors",
        "type_text",
        "wait_change",
        "wait_for_text",
        "bfs_distances",
    }
)


class _ControllerFacade:
    """Read-only public API object handed to controller code."""

    __slots__ = ("_api",)

    def __init__(self, api) -> None:
        object.__setattr__(self, "_api", api)

    def __getattribute__(self, name: str):
        # Block private/dunder names even through hasattr() probing; only the
        # explicit public controller API is readable.
        if not isinstance(name, str) or name.startswith("_") or name not in _PUBLIC_API_ATTRS:
            raise AttributeError(name)
        api = object.__getattribute__(self, "_api")
        return getattr(api, name)

    def __setattr__(self, name, value) -> None:
        raise AttributeError("the controller api object is read-only")


_FACADE_CACHE: dict[str, _ModuleFacade] = {}


def _numpy_facade() -> _ModuleFacade:
    key = "numpy"
    cached = _FACADE_CACHE.get(key)
    if cached is not None:
        return cached
    import numpy as _np

    random_facade = _ModuleFacade(
        _np.random, "numpy.random", allow=SAFE_NUMPY_RANDOM_ATTRS
    )
    linalg_facade = _ModuleFacade(
        _np.linalg, "numpy.linalg", allow=SAFE_NUMPY_LINALG_ATTRS
    )
    facade = _ModuleFacade(
        _np,
        "numpy",
        allow=SAFE_NUMPY_ATTRS,
        nested={"random": random_facade, "linalg": linalg_facade},
    )
    _FACADE_CACHE[key] = facade
    return facade


def _pil_root_facade() -> _ModuleFacade:
    key = "PIL"
    cached = _FACADE_CACHE.get(key)
    if cached is not None:
        return cached
    import PIL  # noqa: F401
    import PIL.Image  # noqa: F401
    import PIL.ImageChops  # noqa: F401
    import PIL.ImageDraw  # noqa: F401
    import PIL.ImageFilter  # noqa: F401
    import PIL.ImageOps  # noqa: F401
    import PIL.ImageStat  # noqa: F401

    nested: dict[str, _ModuleFacade] = {}
    for sub in _PIL_SUBMODULES:
        module = getattr(PIL, sub)
        nested[sub] = _ModuleFacade(module, f"PIL.{sub}", allow=None)
    facade = _ModuleFacade(
        PIL,
        "PIL",
        allow=_PIL_SUBMODULES_STR,
        nested=nested,
    )
    _FACADE_CACHE[key] = facade
    return facade


def _re_facade() -> _ModuleFacade:
    key = "re"
    cached = _FACADE_CACHE.get(key)
    if cached is not None:
        return cached
    import re as _re

    facade = _ModuleFacade(_re, "re", allow=SAFE_RE_ATTRS)
    _FACADE_CACHE[key] = facade
    return facade


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    if level != 0:
        raise ImportError("relative imports are not allowed in an AirDrive controller")
    mod_name = str(name or "")
    # NumPy/Pillow C helpers occasionally perform lazy internal imports using
    # the caller frame's builtins (e.g. numpy._core._methods while converting
    # a scalar). Allow those internal implementation modules through but never
    # expose them to controller bytecode: validation rejects importing them,
    # and module facades hide all submodule attributes.
    if mod_name.startswith("numpy._") or mod_name.startswith("PIL._"):
        return builtins.__import__(mod_name, globals, locals, fromlist or (), level)
    if mod_name not in ALLOWED_IMPORTS:
        raise ImportError(f"import {mod_name!r} is not allowed in an AirDrive controller")
    fl = tuple(str(x) for x in (fromlist or ()))
    if "*" in fl:
        raise ImportError("star imports are not allowed in an AirDrive controller")
    if mod_name == "__future__":
        return builtins.__import__("__future__", globals, locals, fromlist or (), level)
    if mod_name == "numpy":
        return _numpy_facade()
    if mod_name == "re":
        return _re_facade()
    if mod_name == "PIL" or mod_name.startswith("PIL."):
        root = _pil_root_facade()
        if mod_name == "PIL":
            return root
        sub = mod_name[len("PIL."):]
        if fl:
            return getattr(root, sub)
        # ``import PIL.Image`` binds through the top-level package; Python
        # then resolves the submodule attribute on the returned root.
        return root
    cached = _FACADE_CACHE.get(mod_name)
    if cached is not None:
        return cached
    real = builtins.__import__(mod_name, globals, locals, fromlist or (), level)
    facade = _ModuleFacade(real, mod_name, allow=None)
    _FACADE_CACHE[mod_name] = facade
    return facade


def _safe_builtins(print_fn) -> dict[str, Any]:
    allowed = (
        "ArithmeticError",
        "AssertionError",
        "Exception",
        "IndexError",
        "KeyError",
        "MemoryError",
        "OverflowError",
        "RuntimeError",
        "StopIteration",
        "TypeError",
        "ValueError",
        "ZeroDivisionError",
        "abs",
        "all",
        "any",
        "bool",
        "bytes",
        "callable",
        "chr",
        "dict",
        "divmod",
        "enumerate",
        "filter",
        "float",
        "frozenset",
        "hash",
        "hasattr",
        "hex",
        "int",
        "isinstance",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "oct",
        "ord",
        "pow",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    )
    out: dict[str, Any] = {name: getattr(builtins, name) for name in allowed}
    out.update(
        {
            "__build_class__": builtins.__build_class__,
            "__import__": _safe_import,
            "print": print_fn,
            "True": True,
            "False": False,
            "None": None,
        }
    )
    return out


def _foreground_pid() -> int:
    """Foreground window PID (0 when unavailable), matching the app's guard."""
    if sys.platform.startswith("linux"):
        try:
            from Xlib import X, display as xdisplay

            disp = xdisplay.Display()
            try:
                root = disp.screen().root
                prop = root.get_full_property(disp.intern_atom("_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
                wid = int(prop.value[0]) if prop is not None and prop.value else 0
                if not wid:
                    return 0
                win = disp.create_resource_object("window", wid)
                pid_prop = win.get_full_property(disp.intern_atom("_NET_WM_PID"), X.AnyPropertyType)
                return int(pid_prop.value[0]) if pid_prop is not None and pid_prop.value else 0
            finally:
                try:
                    disp.close()
                except Exception:
                    pass
        except Exception:
            return 0
    if sys.platform != "win32":
        return 0
    try:
        import ctypes

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)
    except Exception:
        return 0


def _pid_alive(pid: int) -> bool:
    """Best-effort: whether an OS process with ``pid`` is still running."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.windll.kernel32
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.OpenProcess.argtypes = [
                wintypes.DWORD,
                wintypes.BOOL,
                wintypes.DWORD,
            ]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.GetExitCodeProcess.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(wintypes.DWORD),
            ]
            kernel32.CloseHandle.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
            )
            if not handle:
                # Access denied can still mean the process exists (protected).
                try:
                    return int(kernel32.GetLastError()) == 5
                except Exception:
                    return False
            try:
                code = wintypes.DWORD(0)
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return True
                return int(code.value) == 259  # STILL_ACTIVE
            finally:
                try:
                    kernel32.CloseHandle(handle)
                except Exception:
                    pass
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _has_visible_window(pid: int) -> bool:
    """Best-effort: whether ``pid`` owns a visible, non-minimized top-level window.

    Win32 uses EnumWindows + IsWindowVisible + !IsIconic. Linux uses X11
    ``_NET_CLIENT_LIST``/``_NET_WM_PID`` with map state (best effort; returns
    True when X11 inspection is unavailable so the guard never bricks a
    headless environment it cannot inspect).
    """
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
            user32.EnumWindows.restype = wintypes.BOOL
            user32.GetWindowThreadProcessId.argtypes = [
                wintypes.HWND,
                ctypes.POINTER(wintypes.DWORD),
            ]
            user32.GetWindowThreadProcessId.restype = wintypes.DWORD
            user32.IsWindowVisible.argtypes = [wintypes.HWND]
            user32.IsWindowVisible.restype = wintypes.BOOL
            user32.IsIconic.argtypes = [wintypes.HWND]
            user32.IsIconic.restype = wintypes.BOOL
            found = [False]

            def _callback(hwnd, _lparam):
                try:
                    win_pid = wintypes.DWORD(0)
                    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(win_pid))
                    if int(win_pid.value) == pid:
                        if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
                            found[0] = True
                            return False
                except Exception:
                    pass
                return True

            user32.EnumWindows(WNDENUMPROC(_callback), 0)
            return bool(found[0])
        except Exception:
            return False
    if not sys.platform.startswith("linux"):
        return True
    try:
        from Xlib import X, display as xdisplay
    except Exception:
        return True
    try:
        disp = xdisplay.Display()
        if disp is None:
            return True
    except Exception:
        return True
    try:
        root = disp.screen().root
        atom = disp.intern_atom
        wids: list[int] = []
        try:
            client_list = root.get_full_property(atom("_NET_CLIENT_LIST"), X.AnyPropertyType)
            if client_list is not None and client_list.value:
                wids = [int(w) for w in client_list.value]
        except Exception:
            wids = []
        if not wids:
            try:
                wids = [int(w.id) for w in root.query_tree().children]
            except Exception:
                wids = []
        state_atom = atom("_NET_WM_STATE")
        hidden_atom = atom("_NET_WM_STATE_HIDDEN")
        for wid in wids:
            try:
                win = disp.create_resource_object("window", wid)
                pid_prop = win.get_full_property(atom("_NET_WM_PID"), X.AnyPropertyType)
                if pid_prop is None or not pid_prop.value:
                    continue
                if int(pid_prop.value[0]) != pid:
                    continue
                attrs = win.get_attributes()
                if int(getattr(attrs, "map_state", 0)) != int(X.IsViewable):
                    continue
                state_prop = win.get_full_property(state_atom, X.AnyPropertyType)
                if state_prop is not None and state_prop.value:
                    states = {int(v) for v in state_prop.value}
                    if int(hidden_atom) in states:
                        continue
                return True
            except Exception:
                continue
        return False
    except Exception:
        return True
    finally:
        try:
            disp.close()
        except Exception:
            pass


def _focus_target_window(target_pids: Any) -> bool:
    """Best-effort Win32: bring a target PID's visible window to foreground.

    Finds a visible top-level window owned by one of ``target_pids``, restores
    it if minimized, then uses AttachThreadInput + BringWindowToTop +
    SetForegroundWindow (plus a synthetic Alt tap to bypass the foreground
    lock) and verifies GetForegroundWindow. Returns False on Linux/other
    platforms (best-effort skip) or when focus could not be confirmed.
    """
    if sys.platform != "win32":
        return False
    pids: set[int] = set()
    if isinstance(target_pids, (int, float, str)):
        target_pids = (target_pids,)
    try:
        for raw_pid in target_pids:
            try:
                pid = int(raw_pid)
            except (TypeError, ValueError):
                continue
            if pid > 0:
                pids.add(pid)
    except TypeError:
        return False
    if not pids:
        return False
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
        user32.EnumWindows.restype = wintypes.BOOL
        user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        ]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.IsIconic.argtypes = [wintypes.HWND]
        user32.IsIconic.restype = wintypes.BOOL
        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.ShowWindow.restype = wintypes.BOOL
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.SetForegroundWindow.restype = wintypes.BOOL
        user32.BringWindowToTop.argtypes = [wintypes.HWND]
        user32.BringWindowToTop.restype = wintypes.BOOL
        user32.AttachThreadInput.argtypes = [
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.BOOL,
        ]
        user32.AttachThreadInput.restype = wintypes.BOOL
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD

        candidates: list[tuple[int, bool]] = []

        def _enum_cb(hwnd, _lparam):
            try:
                hwnd_val = hwnd if isinstance(hwnd, int) else getattr(hwnd, "value", None)
                if not hwnd_val:
                    return True
                win_pid = wintypes.DWORD(0)
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(win_pid))
                if int(win_pid.value) in pids and user32.IsWindowVisible(hwnd):
                    candidates.append((int(hwnd_val), bool(user32.IsIconic(hwnd))))
            except Exception:
                pass
            return True

        user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
        if not candidates:
            return False
        non_iconic = [hwnd for hwnd, iconic in candidates if not iconic]
        hwnd = non_iconic[0] if non_iconic else candidates[0][0]

        def _foreground_pid() -> int:
            try:
                fg = user32.GetForegroundWindow()
                if not fg:
                    return 0
                pid = wintypes.DWORD(0)
                user32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
                return int(pid.value)
            except Exception:
                return 0

        def _is_target_fg() -> bool:
            return _foreground_pid() in pids

        if _is_target_fg():
            return True
        SW_RESTORE = 9
        SW_SHOW = 5
        try:
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, SW_RESTORE)
            else:
                user32.ShowWindow(hwnd, SW_SHOW)
        except Exception:
            pass
        current_tid = int(kernel32.GetCurrentThreadId())
        fg_hwnd = user32.GetForegroundWindow()
        attached: list[int] = []
        thread_ids: set[int] = set()
        try:
            if fg_hwnd:
                fg_pid = wintypes.DWORD(0)
                fg_tid = int(
                    user32.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(fg_pid)) or 0
                )
                if fg_tid:
                    thread_ids.add(fg_tid)
            target_pid_tmp = wintypes.DWORD(0)
            target_tid = int(
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(target_pid_tmp))
                or 0
            )
            if target_tid:
                thread_ids.add(target_tid)
            for tid in thread_ids:
                if tid and tid != current_tid:
                    try:
                        if user32.AttachThreadInput(current_tid, tid, True):
                            attached.append(tid)
                    except Exception:
                        pass
            try:
                user32.BringWindowToTop(hwnd)
                user32.SetForegroundWindow(hwnd)
            except Exception:
                pass
            if _is_target_fg():
                return True
            # Synthetic Alt tap: unlocks SetForegroundWindow restrictions.
            try:
                VK_MENU = 0x12
                KEYEVENTF_KEYUP = 0x0002
                user32.keybd_event(VK_MENU, 0, 0, 0)
                user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
                time.sleep(0.03)
                user32.BringWindowToTop(hwnd)
                user32.SetForegroundWindow(hwnd)
            except Exception:
                pass
            return _is_target_fg()
        finally:
            for tid in attached:
                try:
                    user32.AttachThreadInput(current_tid, tid, False)
                except Exception:
                    pass
    except Exception:
        return False


def _blob_with_aliases(blob: Any) -> Any:
    """Copy a vision blob adding x/y/w/h compatibility aliases.

    Blob dicts keep their canonical ``area``/``center``/``bbox``/``width``/
    ``height`` keys; controllers that mistakenly access ``c['x']``/``c['y']``/
    ``c['w']``/``c['h']`` get bbox-origin/size aliases instead of KeyError.
    """
    if not isinstance(blob, dict):
        return blob
    try:
        bbox = blob.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 2:
            return blob
        x = int(bbox[0])
        y = int(bbox[1])
        if len(bbox) >= 4:
            width = int(bbox[2]) - x
            height = int(bbox[3]) - y
        else:
            width = int(blob.get("width", 0) or 0)
            height = int(blob.get("height", 0) or 0)
        if "width" in blob:
            width = int(blob.get("width") or width)
        if "height" in blob:
            height = int(blob.get("height") or height)
        out = dict(blob)
        out["x"] = x
        out["y"] = y
        out["w"] = width
        out["h"] = height
        return out
    except Exception:
        return blob


def _blobs_with_aliases(blobs: Any) -> Any:
    if blobs is None:
        return None
    try:
        return [_blob_with_aliases(blob) for blob in blobs]
    except Exception:
        return blobs


def _clean_visible_text(raw: Any) -> list[str]:
    """Bounded, JSON-safe OCR text lines attached to abnormal stop outcomes."""
    out: list[str] = []
    try:
        items = list(raw or ())
    except Exception:
        return out
    for item in items:
        try:
            text = " ".join(str(item or "").split())
        except Exception:
            continue
        if not text:
            continue
        out.append(text[:DIAG_VISIBLE_TEXT_MAX_CHARS])
        if len(out) >= DIAG_VISIBLE_TEXT_MAX_LINES:
            break
    return out


def _display_geometry(config: dict[str, Any]):
    from .core.types import DisplayGeometry

    raw = config.get("display") or {}
    return DisplayGeometry(
        display_id=int(raw.get("display_id", 1) or 1),
        x=float(raw.get("x", 0.0) or 0.0),
        y=float(raw.get("y", 0.0) or 0.0),
        width_pt=float(raw.get("width_pt", 0.0) or 0.0),
        height_pt=float(raw.get("height_pt", 0.0) or 0.0),
        scale=float(raw.get("scale", 1.0) or 1.0),
        is_main=bool(raw.get("is_main", True)),
    )


class ControllerAPI:
    """The complete surface exposed to planner-authored controller scripts."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        backend: Any = None,
        capture: Any = None,
        clock=time.monotonic,
        state: dict[str, Any] | None = None,
        event_cb=None,
        ocr_service: Any = None,
        foreground_pid_fn=None,
        pid_alive_fn=None,
        visible_window_fn=None,
        sleep_fn=None,
        focus_window_fn=None,
    ) -> None:
        self.frame_width = int(config.get("frame_width", 1280) or 1280)
        self.frame_height = int(config.get("frame_height", 720) or 720)
        self.seconds = float(config.get("seconds", 20.0) or 20.0)
        self._display = _display_geometry(config)
        stop_raw = config.get("stop_file") or ""
        self._stop_file = Path(str(stop_raw)) if stop_raw else None
        self._clock = clock
        self._start = float(clock())
        try:
            self._owner_pid = int(config.get("owner_pid") or 0)
        except (TypeError, ValueError):
            self._owner_pid = 0
        self._backend = backend
        self._capture = capture
        self._capture_created_here = False
        self._ocr_service = ocr_service
        self._ocr_owned = False
        self._ocr_calls = 0
        self._ocr_ms = 0.0
        self._ocr_available = False
        self._ocr_cache: "OrderedDict[Any, Any]" = OrderedDict()
        self._ocr_lock = threading.RLock()
        # Persistent plain-data workspace shared by controller runs in the
        # same AirDrive task (e.g. learned board geometry/thresholds).
        self.state: dict[str, Any] = state if isinstance(state, dict) else {}
        cached_state = self.state.get("_airdrive_grid_cache")
        self._last_board_grid = dict(cached_state) if isinstance(cached_state, dict) else None
        self._grid_checked_at: float | None = None
        self._grid_checked_ok = False
        self._auto_game_menu = bool(config.get("auto_game_menu"))
        self._auto_menu_busy = False
        self._auto_menu_restarts = 0
        self._auto_menu_last_click = 0.0
        self._auto_menu_candidate = None
        self._auto_menu_initial_checked = False
        self._auto_menu_initial_tries = 0
        self._auto_menu_initial_pos = None
        self._safety_gate = None
        self._stop_lock = threading.RLock()
        self._stop_flag = False
        self._stop_reason = "stopped by user"
        self._abnormal_stop = False
        self._stop_category = ""
        self._target_lost = False
        # Optional target-window safety: PID(s) of the app/game the controller
        # is allowed to drive. When configured, check_stop() verifies the
        # window still exists and (by default) owns OS focus before any input.
        raw_pids = config.get("target_pids") or ()
        if isinstance(raw_pids, (int, float, str)):
            raw_pids = (raw_pids,)
        target_pids: set[int] = set()
        try:
            pid_iter = list(raw_pids)
        except TypeError:
            pid_iter = []
        for raw_pid in pid_iter:
            try:
                pid = int(raw_pid)
            except (TypeError, ValueError):
                continue
            if pid > 0:
                target_pids.add(pid)
        self._target_pids: tuple[int, ...] = tuple(sorted(target_pids))
        self._target_app = str(config.get("target_app") or "").strip()
        self._target_title = str(config.get("target_title") or "").strip()
        raw_require_focus = config.get("require_target_focus")
        if raw_require_focus is None:
            require_focus = bool(self._target_pids)
        elif isinstance(raw_require_focus, str):
            require_focus = raw_require_focus.strip().lower() not in (
                "",
                "0",
                "false",
                "no",
                "off",
            )
        else:
            require_focus = bool(raw_require_focus)
        self._require_target_focus = bool(require_focus and self._target_pids)
        raw_zero_stall = config.get("zero_input_stall_s", ZERO_INPUT_STALL_SECONDS)
        if raw_zero_stall is None:
            raw_zero_stall = ZERO_INPUT_STALL_SECONDS
        try:
            zero_stall_s = float(raw_zero_stall)
        except (TypeError, ValueError):
            zero_stall_s = ZERO_INPUT_STALL_SECONDS
        if not math.isfinite(zero_stall_s):
            zero_stall_s = ZERO_INPUT_STALL_SECONDS
        self._zero_input_stall_s = max(0.0, zero_stall_s)
        self._foreground_pid_fn = foreground_pid_fn or (lambda: _foreground_pid())
        self._pid_alive_fn = pid_alive_fn or (lambda pid: _pid_alive(pid))
        self._visible_window_fn = visible_window_fn or (lambda pid: _has_visible_window(pid))
        self._sleep_fn = sleep_fn or (lambda seconds: time.sleep(seconds))
        self._focus_window_fn = focus_window_fn or (
            lambda pids: _focus_target_window(pids)
        )
        self._target_lock = threading.RLock()
        self._target_cache_at: float | None = None
        self._target_cache_ok = False
        # Repeated identical click guard (config-tunable; <=0 disables).
        raw_guard = config.get("repeat_click_guard")
        guard_disabled = False
        if raw_guard is not None:
            if isinstance(raw_guard, str):
                guard_disabled = raw_guard.strip().lower() in ("0", "false", "no", "off")
            else:
                guard_disabled = not bool(raw_guard)
        raw_click_limit = config.get(
            "repeat_click_limit",
            config.get(
                "repeated_click_limit",
                DEFAULT_REPEAT_CLICK_LIMIT,
            ),
        )
        if raw_click_limit is None:
            raw_click_limit = DEFAULT_REPEAT_CLICK_LIMIT
        try:
            self._repeat_click_limit = 0 if guard_disabled else int(raw_click_limit)
        except (TypeError, ValueError):
            self._repeat_click_limit = (
                0 if guard_disabled else DEFAULT_REPEAT_CLICK_LIMIT
            )
        raw_click_window = config.get(
            "repeat_click_window_s", config.get("repeated_click_window_s")
        )
        if raw_click_window is None and "repeat_click_window_ms" in config:
            try:
                raw_click_window = float(config.get("repeat_click_window_ms")) / 1000.0
            except (TypeError, ValueError):
                raw_click_window = None
        if raw_click_window is None:
            raw_click_window = DEFAULT_REPEAT_CLICK_WINDOW_S
        try:
            click_window = float(raw_click_window)
        except (TypeError, ValueError):
            click_window = DEFAULT_REPEAT_CLICK_WINDOW_S
        if not math.isfinite(click_window) or click_window <= 0.0:
            click_window = DEFAULT_REPEAT_CLICK_WINDOW_S
        self._repeat_click_window_s = click_window
        self._click_history: list[tuple[float, tuple[str, int, int]]] = []
        self._event_cb = event_cb
        self._checkpoints: list[dict[str, Any]] = []
        self._shared_name = str(config.get("shared_frame_name") or "")
        self._shared_reader = None
        self._shared_failed = not bool(self._shared_name)
        self._shared_last_seq: int | None = None
        self._last_seq_seen: int | None = None
        self._frame_info_seq: int | None = None
        self._frame_info_at: float | None = None
        self._frame_info_capture_ts: float | None = None
        try:
            self._frame_wait_s = max(0.0, min(0.25, float(config.get("frame_wait_s", 0.04) or 0.04)))
        except (TypeError, ValueError):
            self._frame_wait_s = 0.04
        self.logs: list[str] = []
        self.result: str = ""
        self.finished_message: str = ""
        # True only when the controller called api.finish(..., success=True).
        # Used by the planner to end the task on a verified goal.
        self.result_success: bool = False
        self._inputs_sent = 0
        self._last_input_at = self._start
        self._last_frame_at = self._start
        self._first_frame_at: float | None = None
        self._frame_times: list[float] = []
        self._grab_ms: deque[float] = deque(maxlen=240)
        self._input_events: deque[dict[str, Any]] = deque(maxlen=200)
        self._last_frame: Any = None
        self._last_frame_sig: bytes | None = None
        self._last_change_at = self._start
        self._screen_changes = 0
        self._capture_backend = "shared" if self._shared_name else "unknown"
        self._last_press_edge: str | None = None
        # Held input state for key_down/key_up/mouse_down/mouse_up. A
        # controller that holds a key/button keeps it down across API calls
        # until it releases it or the run/close/stop tears input down.
        self._held_keys = None
        self._held_buttons: dict[str, tuple[float, float]] = {}
        self._mouse_pos: tuple[float, float] | None = None
        self._input_lock = threading.RLock()
        self.counts: dict[str, int] = {
            "frames": 0,
            "keys": 0,
            "mouse": 0,
            "mouse_relative": 0,
            "typed_chars": 0,
            "scrolls": 0,
        }

    # -------------------------------------------------------------- lifecycle
    def request_stop(self, reason: str = "stopped by user") -> None:
        with self._stop_lock:
            self._stop_flag = True
            if reason:
                self._stop_reason = str(reason)
        # Release held input immediately: a controller stuck in pure Python
        # computation may never reach check_stop/close before the worker dies.
        self._release_all_input()

    def _mark_input(self, kind: str = "input", detail: str = "") -> None:
        self._inputs_sent += 1
        now = float(self._clock())
        self._last_input_at = now
        try:
            self._input_events.append(
                {"t": round(now - self._start, 2), "kind": kind, "detail": str(detail)[:80]}
            )
        except Exception:
            pass

    def _raise_stopped(self, message: str, *, category: str | None = None) -> None:
        if category:
            self._stop_category = str(category)
            self._abnormal_stop = True
        self._release_all_input()
        raise ControllerStopped(message)

    # ------------------------------------------------------ target safety
    def _target_label(self) -> str:
        parts = [part for part in (self._target_app, self._target_title) if part]
        return " — ".join(parts)

    def _target_closed_message(self) -> str:
        label = self._target_label()
        return "target window closed" + (f" — {label}" if label else "")

    def _target_window_ok(self, *, force: bool = False) -> bool:
        """Whether a configured target PID is alive with a visible window."""
        if not self._target_pids:
            return True
        now = float(self._clock())
        if not force:
            with self._target_lock:
                if (
                    self._target_cache_at is not None
                    and (now - self._target_cache_at) < TARGET_CHECK_CACHE_SECONDS
                ):
                    return self._target_cache_ok
        any_alive = False
        any_visible = False
        for pid in self._target_pids:
            try:
                alive = bool(self._pid_alive_fn(pid))
            except Exception:
                alive = False
            if not alive:
                continue
            any_alive = True
            try:
                visible = bool(self._visible_window_fn(pid))
            except Exception:
                visible = False
            if visible:
                any_visible = True
                break
        ok = bool(any_alive and any_visible)
        with self._target_lock:
            self._target_cache_at = now
            self._target_cache_ok = ok
        return ok

    def _current_foreground_pid(self) -> int:
        try:
            return int(self._foreground_pid_fn() or 0)
        except Exception:
            return 0

    def _try_refocus_target(self) -> bool:
        fn = getattr(self, "_focus_window_fn", None)
        if not callable(fn):
            return False
        try:
            try:
                result = fn(self._target_pids)
            except TypeError:
                # Tolerate simple test hooks taking no argument or one pid.
                try:
                    result = fn()
                except TypeError:
                    if len(self._target_pids) == 1:
                        result = fn(self._target_pids[0])
                    else:
                        raise
            return bool(result)
        except Exception:
            return False

    def _target_focus_lost_message(self, fg_pid: int) -> str:
        details = [f"foreground pid {int(fg_pid)}"]
        if self._target_pids:
            details.append("target pids " + ",".join(str(p) for p in self._target_pids))
        label = self._target_label()
        if label:
            details.append(f"target {label}")
        return (
            "target window lost focus — paused/aborted before touching another app "
            f"({'; '.join(details)})"
        )

    def _await_target_focus(self, fg_pid: int) -> None:
        """Wait/retry briefly for target focus, without sending controller input.

        Held keys/buttons are released immediately. The target window is
        verified alive throughout (abort immediately if it disappears). After
        ~0.35s a safe OS refocus is attempted via ``focus_window_fn`` and
        retried ~0.7s later; if focus is still elsewhere at the deadline the
        run aborts with observed foreground/target diagnostics.
        """
        # Never leave a key/button pressed while focus is on another app.
        self._release_all_input()
        with self._stop_lock:
            if self._stop_flag:
                self._raise_stopped(self._stop_reason or "stopped by user")
        wait_started = float(self._clock())
        deadline = wait_started + max(0.0, float(TARGET_FOCUS_WAIT_SECONDS))
        next_attempt_at = wait_started + TARGET_REFOCUS_FIRST_DELAY_S
        attempts = 0
        max_attempts = 2
        current_fg = int(fg_pid)
        while True:
            with self._stop_lock:
                stopped = self._stop_flag
                reason = self._stop_reason
            if stopped:
                self._raise_stopped(reason or "stopped by user")
            if not self._target_window_ok(force=True):
                self._target_lost = True
                self._raise_stopped(self._target_closed_message(), category="target_closed")
            current_fg = self._current_foreground_pid()
            if current_fg in self._target_pids:
                return
            now = float(self._clock())
            if now >= deadline:
                self._target_lost = True
                self._raise_stopped(
                    self._target_focus_lost_message(current_fg),
                    category="target_focus",
                )
            if attempts < max_attempts and now >= next_attempt_at:
                self._try_refocus_target()
                attempts += 1
                if attempts < max_attempts:
                    next_attempt_at = now + TARGET_REFOCUS_RETRY_DELAY_S
                with self._stop_lock:
                    stopped = self._stop_flag
                    reason = self._stop_reason
                if stopped:
                    self._raise_stopped(reason or "stopped by user")
                if not self._target_window_ok(force=True):
                    self._target_lost = True
                    self._raise_stopped(
                        self._target_closed_message(), category="target_closed"
                    )
                current_fg = self._current_foreground_pid()
                if current_fg in self._target_pids:
                    return
                now = float(self._clock())
                if now >= deadline:
                    self._target_lost = True
                    self._raise_stopped(
                        self._target_focus_lost_message(current_fg),
                        category="target_focus",
                    )
            remaining = max(0.0, deadline - now)
            self._release_all_input()
            sleep_s = min(TARGET_FOCUS_POLL_SECONDS, remaining)
            if sleep_s > 0.0:
                self._sleep_fn(sleep_s)

    def _check_target_window(self) -> None:
        if not self._target_pids:
            return
        if not self._target_window_ok():
            self._target_lost = True
            self._raise_stopped(self._target_closed_message(), category="target_closed")
        if not self._require_target_focus:
            return
        fg_pid = self._current_foreground_pid()
        if fg_pid in self._target_pids:
            return
        self._await_target_focus(fg_pid)

    def _visible_text_diagnostics(self) -> list[str]:
        """OCR the last captured frame once on an abnormal stop (never raises)."""
        if not self._abnormal_stop:
            return []
        frame = self._last_frame
        if frame is None:
            return []
        try:
            if self._ocr_service is not None and not self._ocr_is_available():
                return []
            import numpy as np

            frame_copy = np.array(frame, dtype=np.uint8, copy=True)
            lines = self.ocr(frame=frame_copy)
        except (ControllerStopped, ControllerFinished):
            return []
        except Exception:
            return []
        texts: list[str] = []
        for line in lines or ():
            try:
                if isinstance(line, dict):
                    texts.append(line.get("text"))
                else:
                    texts.append(getattr(line, "text", ""))
            except Exception:
                continue
        return _clean_visible_text(texts)

    def _check_repeated_click(
        self, x: float, y: float, gx: float, gy: float, button: str
    ) -> None:
        limit = int(getattr(self, "_repeat_click_limit", DEFAULT_REPEAT_CLICK_LIMIT))
        if limit <= 0:
            return
        now = float(self._clock())
        window = float(
            getattr(self, "_repeat_click_window_s", DEFAULT_REPEAT_CLICK_WINDOW_S)
        )
        key = (str(button), int(round(float(gx))), int(round(float(gy))))
        history = [
            (t, k)
            for (t, k) in getattr(self, "_click_history", [])
            if (now - t) <= window
        ]
        history.append((now, key))
        keep = max(limit * 2, 32)
        if len(history) > keep:
            history = history[-keep:]
        self._click_history = history
        count = sum(1 for _, k in history if k == key)
        if count >= limit:
            self._raise_stopped(
                f"controller stopped: stuck repeated click at ({float(x):.0f},{float(y):.0f}) "
                f"button {button} — {count} identical clicks within {window:g}s. "
                "The app/game did not respond (broken menu/control or wrong target); "
                "inspect the final screenshot and finish early with api.finish(...) "
                "instead of retrying the same click.",
                category="repeat_click",
            )

    def _has_held_input(self) -> bool:
        """Whether a key or mouse button is currently held down.

        A held key/button is continuous input (e.g. game movement or a
        static-screen hold), so the no-input/static-screen stall watchdogs
        must not treat that wait as a dead controller.
        """
        held = self._held_keys
        return bool((held is not None and getattr(held, "keys", None)) or self._held_buttons)

    def check_stop(self) -> None:
        with self._stop_lock:
            stopped = self._stop_flag
            stop_reason = self._stop_reason
        if stopped:
            self._raise_stopped(stop_reason or "stopped by user")
        if self._stop_file is not None:
            try:
                if self._stop_file.exists():
                    self._raise_stopped("stopped by user")
            except OSError:
                pass
        now = float(self._clock())
        elapsed = now - self._start
        if self.seconds > 0 and elapsed >= self.seconds:
            self._raise_stopped(f"controller time limit ({self.seconds:g}s) reached")
        self._check_target_window()
        zero_stall_s = float(
            getattr(self, "_zero_input_stall_s", ZERO_INPUT_STALL_SECONDS)
        )
        if (
            zero_stall_s > 0.0
            and self._inputs_sent == 0
            and self.counts["frames"] >= 5
            and not self._has_held_input()
            and (self.seconds <= 0 or self.seconds > zero_stall_s)
            and elapsed >= zero_stall_s
        ):
            self._raise_stopped(
                f"controller stalled: no input sent after {elapsed:.1f}s "
                f"({self.counts['frames']} frames) — the app/game menu/region was not "
                "found or the controller only observed the screen; inspect the visible "
                "text/final frame and act or exit early with api.finish(...).",
                category="stall",
            )
        if (
            self._inputs_sent > 0
            and not self._has_held_input()
            and self.seconds > NO_INPUT_STALL_SECONDS
            and elapsed >= NO_INPUT_STALL_SECONDS
            and (now - self._last_input_at) >= NO_INPUT_STALL_SECONDS
        ):
            idle = now - self._last_input_at
            self._raise_stopped(
                f"controller stalled: no keyboard/mouse input for {idle:.0f}s after "
                f"{self._inputs_sent} earlier input action(s). The app/game may not be active "
                "(start/menu/game-over prompt?) or the controller got stuck on an unchanged "
                "screen. Handle that state or exit early with api.finish(...) instead of looping.",
                category="stall",
            )
        # Short but dead runs: at least two frames seen, the controller has
        # already sent input, and since then neither the screen changed nor has
        # any new input been sent. Catches a missed start/game-over menu in
        # ~6s instead of burning a 20s pilot.
        if (
            self._inputs_sent > 0
            and not self._has_held_input()
            and self._last_frame_sig is not None
            and self.counts["frames"] >= 2
            and elapsed >= STATIC_STALL_SECONDS
        ):
            static_idle = now - max(self._last_change_at, self._last_input_at)
            if static_idle >= STATIC_STALL_SECONDS:
                self._raise_stopped(
                    f"controller stalled: screen unchanged and no input for {static_idle:.1f}s "
                    f"after {self._inputs_sent} input action(s) ({self.counts['frames']} frames). "
                    "The app/game is probably showing a start/menu/game-over prompt or the "
                    "controller is looking at the wrong area. Inspect the final screenshot, "
                    "handle that state, and exit early with api.finish(...) if needed.",
                    category="stall",
                )

    @property
    def stop_requested(self) -> bool:
        with self._stop_lock:
            if self._stop_flag:
                return True
        if self._stop_file is not None:
            try:
                if self._stop_file.exists():
                    return True
            except OSError:
                pass
        return self.seconds > 0 and (float(self._clock()) - self._start) >= self.seconds

    @property
    def elapsed_s(self) -> float:
        return max(0.0, float(self._clock()) - self._start)

    @property
    def auto_restarts(self) -> int:
        """Number of automatic game-menu Play restarts done by this API."""
        return int(self._auto_menu_restarts)

    def _check_keyboard_focus(self) -> None:
        if self._owner_pid and self._current_foreground_pid() == self._owner_pid:
            raise RuntimeError(
                "AirDrive's own window has keyboard focus; skipped controller keyboard input "
                "so it does not type into itself. Focus the target app and retry."
            )

    def _check_controller_safety(self, cmd) -> None:
        """Apply AirDrive's rules-only safety policy to controller input.

        Hard-deny rules (dangerous shell text, typed-line rules, close/system
        combos) still apply in YOLO/full-Drive mode. Controllers get no
        confirmation UI, so any rule that would need confirmation is refused.
        """
        try:
            if self._safety_gate is None:
                from .core.safety.gate import SafetyGate

                self._safety_gate = SafetyGate(confirmations=False, live=False)
            from .core.safety.gate import Verdict

            gate = self._safety_gate
            verdict = gate.ordered_verdict(
                cmd, Verdict("allow", "", None, 0.0, "controller")
            )
            if verdict.action == "deny":
                raise RuntimeError(
                    f"Blocked by safety: {verdict.reason or 'not allowed'}"
                )
            if verdict.action == "confirm":
                raise RuntimeError(
                    "Confirmation required but not granted: "
                    f"{verdict.reason or 'confirmation declined'}"
                )
            gate.track_line(cmd)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Safety check failed: {type(exc).__name__}: {exc}"
            ) from None

    def _check_not_own_window(self, gx: float, gy: float, action: str = "input") -> None:
        if self._owner_pid and point_is_own_window(gx, gy, self._owner_pid):
            raise RuntimeError(
                f"Refused {action} at screen ({gx:.0f},{gy:.0f}): that point is over "
                "AirDrive's own window/controls. Pick the target app instead; never press "
                "AirDrive's Stop/menu buttons."
            )

    def _get_backend(self):
        if self._backend is None:
            from .core.act.backend import make_input_backend

            self._backend = make_input_backend(live=True)
        return self._backend

    def _get_capture(self):
        if self._capture is None:
            from .core.capture.backends import make_backend

            self._capture = make_backend("auto")
            self._capture_created_here = True
        return self._capture

    def close(self) -> None:
        self._release_all_input()
        with self._ocr_lock:
            ocr_service = self._ocr_service
            ocr_owned = self._ocr_owned
            self._ocr_service = None
            self._ocr_owned = False
            self._ocr_cache.clear()
        if ocr_service is not None and ocr_owned:
            stopper = getattr(ocr_service, "stop", None) or getattr(ocr_service, "close", None)
            if callable(stopper):
                try:
                    stopper()
                except Exception:
                    pass
        reader = self._shared_reader
        self._shared_reader = None
        if reader is not None:
            try:
                close_reader = getattr(reader, "close", None)
                if callable(close_reader):
                    close_reader()
            except Exception:
                pass
        cap = self._capture
        if cap is not None and self._capture_created_here:
            try:
                cap.close()
            except Exception:
                pass
            self._capture = None

    # --------------------------------------------------------------- controls
    def _to_global(self, x: Any, y: Any) -> tuple[float, float]:
        """Map a frame-pixel point to screen coordinates; reject out-of-frame."""
        from .core.act.mapping import frame_to_screen

        width = int(self.frame_width)
        height = int(self.frame_height)
        try:
            fx = float(x)
            fy = float(y)
        except (TypeError, ValueError):
            fx = fy = None
        if (
            fx is None
            or fy is None
            or not (math.isfinite(fx) and math.isfinite(fy))
            or not (0.0 <= fx < float(width) and 0.0 <= fy < float(height))
        ):
            def _fmt(value: Any, parsed: float | None) -> str:
                if parsed is not None and math.isfinite(parsed):
                    return f"{parsed:g}"
                return repr(value)

            raise ValueError(
                f"point ({_fmt(x, fx)}, {_fmt(y, fy)}) is outside the "
                f"{width}x{height} frame; use frame pixel coordinates"
            )
        point = frame_to_screen(
            fx,
            fy,
            self._display,
            float(width),
            float(height),
        )
        if point is None:
            raise ValueError(
                f"point ({fx:g}, {fy:g}) is outside the {width}x{height} frame "
                "or display geometry is invalid"
            )
        return point

    def _keys_for_press(self, key: Any) -> str:
        """Normalize one key or a modifier chord to canonical '+'-joined form.

        Supports one non-modifier key plus any modifiers, e.g. ``shift+w``,
        ``ctrl+shift+t``, ``alt+tab`` (``alt`` aliases ``option``). Duplicate
        modifiers are collapsed and modifiers are placed before the main key so
        hold/release happen in a safe order.
        """
        from .core.act.keys import MODIFIERS, parse_combo

        raw = str(key or "").strip().lower()
        if not raw:
            raise ValueError("key is empty")
        keys = parse_combo(raw)
        if not keys:
            raise ValueError(f"unknown key {key!r}")
        mods: list[str] = []
        mains: list[str] = []
        for name in keys:
            if name in MODIFIERS:
                if name not in mods:
                    mods.append(name)
            else:
                mains.append(name)
        if len(keys) == 1:
            return keys[0]
        if len(mains) == 1:
            return "+".join(mods + mains)
        if not mains:
            raise ValueError(
                "key chord needs a non-modifier key (for example 'alt+tab' or 'ctrl+shift+t')"
            )
        raise ValueError(
            "controller scripts support one key plus modifiers "
            f"(for example 'shift+w' or 'alt+tab'); got {key!r}"
        )

    def _held_key_state(self):
        if self._held_keys is None:
            from .core.act.events import HeldState

            self._held_keys = HeldState()
        return self._held_keys

    def _release_held_keys(self) -> None:
        """Best-effort key_up for every held key, in reverse press order."""
        held = self._held_keys
        if held is None or not held.keys:
            return
        backend = self._backend
        if backend is None:
            held.keys.clear()
            return
        from .core.act.events import OSEvent
        from .core.act.keys import KEY_CODES

        with self._input_lock:
            while held.keys:
                name = held.keys.pop()
                try:
                    backend.post(
                        OSEvent(
                            "key_up",
                            keycode=KEY_CODES[name],
                            key=name,
                            flags=held.flags,
                        )
                    )
                except Exception:
                    pass

    def _release_held_buttons(self) -> None:
        """Best-effort mouse_up for every held button, in reverse press order."""
        if not self._held_buttons:
            return
        from .core.act.events import OSEvent

        backend = self._backend
        with self._input_lock:
            for btn in reversed(list(self._held_buttons.keys())):
                pos = self._held_buttons.pop(btn, None)
                if backend is None:
                    continue
                try:
                    backend.post(
                        OSEvent(
                            "mouse_up",
                            x=pos[0] if pos else None,
                            y=pos[1] if pos else None,
                            button=btn,
                        )
                    )
                except Exception:
                    pass

    def _release_all_input(self) -> None:
        """Release held keys and mouse buttons (never raises, safe to repeat)."""
        self._release_held_keys()
        self._release_held_buttons()

    def key_down(self, key: str) -> None:
        """Hold a key or modifier chord (e.g. ``shift+w``, ``alt+tab``) down."""
        self.check_stop()
        from .core.act.events import OSEvent
        from .core.act.keys import KEY_CODES
        from .core.commands import Command

        combo = self._keys_for_press(key)
        keys = combo.split("+")
        self._check_keyboard_focus()
        self._check_controller_safety(Command("press", {"keys": keys}, f"press {combo}"))
        backend = self._get_backend()
        held = self._held_key_state()
        pressed: list[str] = []
        try:
            with self._input_lock:
                # Re-check under the lock so a stop racing this call cannot
                # leave a freshly held key behind.
                self.check_stop()
                for name in keys:
                    if name in held.keys:
                        continue
                    held.keys.append(name)
                    try:
                        backend.post(
                            OSEvent(
                                "key_down",
                                keycode=KEY_CODES[name],
                                key=name,
                                flags=held.flags,
                            )
                        )
                    except Exception:
                        held.keys.remove(name)
                        raise
                    pressed.append(name)
        except Exception:
            # A partial or failed hold must never leave keys stuck.
            self._release_held_keys()
            raise
        if pressed:
            self.counts["keys"] += len(pressed)
            self._mark_input("key_down", combo)

    def key_up(self, key: str) -> None:
        """Release a key or modifier chord held by key_down.

        Releases are unconditional: they skip stop/time/focus/safety gates so
        a held key can always come back up even after focus moves away.
        """
        from .core.act.events import OSEvent
        from .core.act.keys import KEY_CODES

        combo = self._keys_for_press(key)
        keys = combo.split("+")
        held = self._held_keys
        if held is None or not any(name in held.keys for name in keys):
            return
        backend = self._backend or self._get_backend()
        released: list[str] = []
        try:
            with self._input_lock:
                for name in reversed(keys):
                    if name not in held.keys:
                        continue
                    idx = held.keys.index(name)
                    held.keys.pop(idx)
                    try:
                        backend.post(
                            OSEvent(
                                "key_up",
                                keycode=KEY_CODES[name],
                                key=name,
                                flags=held.flags,
                            )
                        )
                    except Exception:
                        held.keys.insert(idx, name)
                        raise
                    released.append(name)
        except Exception:
            self._release_held_keys()
            raise
        if released:
            self._mark_input("key_up", combo)

    def release_keys(self) -> None:
        """Release every key currently held by key_down (always safe to call)."""
        self._release_held_keys()

    def press(self, key: str, hold_ms: float = DEFAULT_HOLD_MS) -> None:
        """Press a key or modifier chord (e.g. ``shift+w``, ``alt+tab``)."""
        self.check_stop()
        from .core.act.events import HeldState, plan_events
        from .core.commands import Command

        combo = self._keys_for_press(key)
        try:
            hold = float(hold_ms)
        except (TypeError, ValueError):
            raise ValueError("hold_ms must be a number") from None
        if not math.isfinite(hold) or hold < 0 or hold > MAX_HOLD_MS:
            raise ValueError(f"hold_ms must be between 0 and {MAX_HOLD_MS}")
        self._check_keyboard_focus()
        cmd = Command("press", {"keys": combo.split("+")}, f"press {combo}")
        self._check_controller_safety(cmd)
        held = HeldState()
        events = plan_events(cmd, None, held)
        downs = [ev for ev in events if ev.kind == "key_down"]
        ups = [ev for ev in events if ev.kind == "key_up"]
        backend = self._get_backend()
        posted_any = False
        try:
            for ev in downs:
                backend.post(ev)
                posted_any = True
            if hold > 0:
                self.sleep(hold)
        finally:
            if posted_any:
                for ev in ups:
                    try:
                        backend.post(ev)
                    except Exception:
                        pass
        self.counts["keys"] += 1
        self._mark_input("key", combo)

    def press_edge(self, key: str, hold_ms: float = DEFAULT_HOLD_MS) -> bool:
        """Press ``key`` only when it differs from the last edge-pressed key.

        Avoids flip-flopping a held direction on every frame; returns True when
        a key was actually sent and False when it was coalesced. Coalesced calls
        still honor stop/time limits and a failed press does not poison state.
        """
        self.check_stop()
        combo = self._keys_for_press(key)
        if combo == self._last_press_edge:
            return False
        self.press(combo, hold_ms=hold_ms)
        self._last_press_edge = combo
        return True

    def sleep(self, ms: float) -> None:
        """Sleep up to 5000 ms while remaining responsive to stop requests."""
        try:
            value = float(ms)
        except (TypeError, ValueError):
            raise ValueError("ms must be a number") from None
        if not math.isfinite(value) or value < 0 or value > 5_000:
            raise ValueError("ms must be between 0 and 5000")
        deadline = time.monotonic() + value / 1000.0
        while True:
            self.check_stop()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 0.05))

    def move(self, x: float, y: float, duration_ms: float = 0) -> None:
        """Move the pointer to (x, y), interpolating smoothly when duration_ms > 0."""
        self.check_stop()
        from .core.act.events import OSEvent

        try:
            duration = float(duration_ms)
        except (TypeError, ValueError):
            raise ValueError("duration_ms must be a number") from None
        if not math.isfinite(duration) or duration < 0 or duration > MAX_MOVE_MS:
            raise ValueError(f"duration_ms must be between 0 and {MAX_MOVE_MS}")
        gx, gy = self._to_global(x, y)
        self._check_not_own_window(gx, gy, "mouse move")
        backend = self._get_backend()
        start = self._mouse_pos
        held_buttons = list(self._held_buttons.keys())

        def post_pointer(px: float, py: float) -> None:
            if held_buttons:
                # Held-button motion must be a drag event for apps that track
                # drag state explicitly (and for Quartz/GTK pointer models).
                for btn in held_buttons:
                    backend.post(OSEvent("mouse_drag", x=px, y=py, button=btn))
            else:
                backend.post(OSEvent("mouse_move", x=px, y=py))

        if duration <= 0 or start is None:
            post_pointer(gx, gy)
        else:
            sx, sy = start
            steps = max(1, min(125, int(round(duration / 16.0))))
            step_s = (duration / 1000.0) / steps
            for i in range(1, steps + 1):
                self.check_stop()
                if step_s > 0:
                    time.sleep(step_s)
                t = i / steps
                post_pointer(sx + (gx - sx) * t, sy + (gy - sy) * t)
        self._mouse_pos = (gx, gy)
        self.counts["mouse"] += 1
        detail = f"{float(x):.0f},{float(y):.0f}"
        if duration > 0:
            detail += f" in {duration:g}ms"
        self._mark_input("move", detail)

    @staticmethod
    def _relative_delta(value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"{name} must be a finite number")
        delta = float(value)
        if not math.isfinite(delta):
            raise ValueError(f"{name} must be finite")
        if abs(delta) > MAX_MOUSE_RELATIVE:
            raise ValueError(
                f"{name} must be between -{MAX_MOUSE_RELATIVE:g} and {MAX_MOUSE_RELATIVE:g}"
            )
        return delta

    def move_relative(self, dx: float, dy: float) -> None:
        """Move the pointer by relative pixels (dx, dy); for mouse-look/aiming."""
        self.check_stop()
        from .core.act.events import OSEvent

        ddx = self._relative_delta(dx, "dx")
        ddy = self._relative_delta(dy, "dy")
        self._check_keyboard_focus()
        with self._input_lock:
            self.check_stop()
            backend = self._get_backend()
            backend.post(OSEvent("mouse_relative", dx=ddx, dy=ddy))
        self.counts["mouse"] += 1
        self.counts["mouse_relative"] = self.counts.get("mouse_relative", 0) + 1
        self._mark_input("mouse_relative", f"{ddx:.1f},{ddy:.1f}")

    @staticmethod
    def _mouse_button(button: Any) -> str:
        btn = str(button or "left").strip().lower()
        if btn not in ("left", "right", "middle"):
            raise ValueError("button must be left, right or middle")
        return btn

    def mouse_down(self, x: float, y: float, button: str = "left") -> None:
        """Hold a mouse button down at (x, y) until mouse_up/close."""
        self.check_stop()
        from .core.act.events import OSEvent

        btn = self._mouse_button(button)
        gx, gy = self._to_global(x, y)
        self._check_not_own_window(gx, gy, "mouse down")
        with self._input_lock:
            if btn in self._held_buttons:
                return
            self.check_stop()
            backend = self._get_backend()
            backend.post(OSEvent("mouse_down", x=gx, y=gy, button=btn))
            self._held_buttons[btn] = (gx, gy)
            self._mouse_pos = (gx, gy)
        self.counts["mouse"] += 1
        self._mark_input("mouse_down", f"{float(x):.0f},{float(y):.0f} {btn}")

    def mouse_up(
        self,
        x: float | None = None,
        y: float | None = None,
        button: str = "left",
    ) -> None:
        """Release a held mouse button, defaulting to where it was pressed.

        Releases are unconditional: they skip stop/time/own-window gates so a
        held button can always come back up even if focus/position changed.
        """
        from .core.act.events import OSEvent

        btn = self._mouse_button(button)
        if (x is None) != (y is None):
            raise ValueError(
                "pass both x and y, or neither to release at the last position"
            )
        explicit_point = self._to_global(x, y) if x is not None else None
        with self._input_lock:
            pos = self._held_buttons.get(btn)
            if pos is None:
                return
            if explicit_point is None:
                gx, gy = pos
            else:
                gx, gy = explicit_point
            backend = self._backend
            if backend is None:
                self._held_buttons.pop(btn, None)
                return
            backend.post(OSEvent("mouse_up", x=gx, y=gy, button=btn))
            self._held_buttons.pop(btn, None)
            self._mouse_pos = (gx, gy)
        self._mark_input("mouse_up", f"{float(gx):.0f},{float(gy):.0f} {btn}")

    def click(
        self,
        x: float,
        y: float,
        button: str = "left",
        count: int = 1,
    ) -> None:
        self.check_stop()
        from .core.act.events import OSEvent

        btn = str(button or "left").strip().lower()
        if btn not in ("left", "right", "middle"):
            raise ValueError("button must be left, right or middle")
        try:
            n = int(count)
        except (TypeError, ValueError):
            raise ValueError("count must be 1..3") from None
        if n < 1 or n > 3:
            raise ValueError("count must be 1..3")
        gx, gy = self._to_global(x, y)
        self._check_not_own_window(gx, gy, "click")
        self._check_repeated_click(x, y, gx, gy, btn)
        self._mouse_pos = (gx, gy)
        backend = self._get_backend()
        for k in range(n):
            self.check_stop()
            backend.post(OSEvent("mouse_down", x=gx, y=gy, button=btn))
            backend.post(OSEvent("mouse_up", x=gx, y=gy, button=btn))
            self.counts["mouse"] += 1
            self._mark_input("click", f"{float(x):.0f},{float(y):.0f} {btn}")
            if k + 1 < n:
                self.sleep(40)

    def drag(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        duration_ms: float = 150,
        button: str = "left",
    ) -> None:
        self.check_stop()
        from .core.act.events import OSEvent

        btn = str(button or "left").strip().lower()
        if btn not in ("left", "right", "middle"):
            raise ValueError("button must be left, right or middle")
        try:
            duration = float(duration_ms)
        except (TypeError, ValueError):
            raise ValueError("duration_ms must be a number") from None
        if not math.isfinite(duration) or duration < 0 or duration > MAX_DRAG_MS:
            raise ValueError(f"duration_ms must be between 0 and {MAX_DRAG_MS}")
        sx, sy = self._to_global(x1, y1)
        ex, ey = self._to_global(x2, y2)
        self._check_not_own_window(sx, sy, "drag start")
        self._check_not_own_window(ex, ey, "drag end")
        self._mouse_pos = (ex, ey)
        backend = self._get_backend()
        backend.post(OSEvent("mouse_move", x=sx, y=sy))
        backend.post(OSEvent("mouse_down", x=sx, y=sy, button=btn))
        try:
            steps = max(1, min(80, int(round(max(40.0, duration) / 16.0))))
            step_s = (duration / 1000.0) / steps
            for i in range(1, steps + 1):
                self.check_stop()
                if step_s > 0:
                    time.sleep(step_s)
                t = i / steps
                backend.post(
                    OSEvent(
                        "mouse_drag",
                        x=sx + (ex - sx) * t,
                        y=sy + (ey - sy) * t,
                        button=btn,
                    )
                )
        finally:
            try:
                backend.post(OSEvent("mouse_up", x=ex, y=ey, button=btn))
            except Exception:
                pass
        self.counts["mouse"] += 1
        self._mark_input("drag", f"{float(x1):.0f},{float(y1):.0f}->{float(x2):.0f},{float(y2):.0f}")

    def scroll(
        self,
        x: float,
        y: float,
        dy_lines: float = 0,
        dx_lines: float = 0,
    ) -> None:
        """Scroll at (x, y). Positive dy_lines scrolls down, positive dx_lines right."""
        self.check_stop()
        from .core.act.events import OSEvent

        gx, gy = self._to_global(x, y)
        self._check_not_own_window(gx, gy, "scroll")
        self._mouse_pos = (gx, gy)
        try:
            dy = float(dy_lines)
            dx = float(dx_lines)
        except (TypeError, ValueError):
            raise ValueError("scroll deltas must be numbers") from None
        if not (math.isfinite(dy) and math.isfinite(dx)):
            raise ValueError("scroll deltas must be finite")
        # OSEvent scroll uses CGEvent-style line units: negative dy = down,
        # negative dx = right.
        self._get_backend().post(
            OSEvent(
                "scroll",
                x=gx,
                y=gy,
                dx=-int(round(dx)),
                dy=-int(round(dy)),
            )
        )
        self.counts["scrolls"] += 1
        self._mark_input("scroll", f"{float(x):.0f},{float(y):.0f} dy={dy:g} dx={dx:g}")

    def type_text(self, text: str) -> None:
        """Type literal text via Unicode keyboard input."""
        self.check_stop()
        from .core.act.events import OSEvent

        if not isinstance(text, str):
            raise ValueError("text must be a string")
        value = text.replace("\r\n", "\n").replace("\r", "\n")
        if len(value) > MAX_TYPED_CHARS:
            raise ValueError(f"text is too long ({len(value)} characters; max {MAX_TYPED_CHARS} per call)")
        self._check_keyboard_focus()
        from .core.commands import Command

        self._check_controller_safety(Command("type", {"text": value}, "type"))
        backend = self._get_backend()
        for i in range(0, len(value), 20):
            self.check_stop()
            backend.post(OSEvent("unicode", text=value[i : i + 20]))
        self.counts["typed_chars"] += len(value)
        if value:
            self._mark_input("type", f"{len(value)} chars")

    # ------------------------------------------------------------- perception
    def _get_shared_reader(self):
        if self._shared_failed:
            return None
        if self._shared_reader is not None:
            return self._shared_reader
        try:
            from .core.capture.shared import SharedFrameReader

            self._shared_reader = SharedFrameReader(self._shared_name)
        except Exception:
            self._shared_failed = True
            self._shared_reader = None
        return self._shared_reader

    @staticmethod
    def _frame_signature(frame) -> bytes:
        """Cheap downsampled fingerprint for identical-frame detection."""
        import numpy as np

        try:
            step_y = max(1, frame.shape[0] // 72)
            step_x = max(1, frame.shape[1] // 128)
            return np.ascontiguousarray(frame[::step_y, ::step_x, :3]).tobytes()
        except Exception:
            return b""

    def _record_frame(self, frame, *, grab_ms: float, seq: int | None = None) -> None:
        import numpy as np

        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
            raise RuntimeError("screen frame has an unexpected shape")
        now = float(self._clock())
        self.counts["frames"] += 1
        self._last_frame = frame
        self._last_frame_at = now
        if self._first_frame_at is None:
            self._first_frame_at = now
        # Only count a new shared-memory sequence as a new frame; repeated
        # waits on the same seq must not inflate the reported FPS.
        if seq is None or self._last_seq_seen is None or int(seq) != self._last_seq_seen:
            self._frame_times.append(now)
            if len(self._frame_times) > 500:
                del self._frame_times[:250]
        if seq is not None:
            self._last_seq_seen = int(seq)
        self._grab_ms.append(float(grab_ms))
        sig = self._frame_signature(frame)
        if sig:
            if self._last_frame_sig is None or sig != self._last_frame_sig:
                self._last_frame_sig = sig
                self._last_change_at = now
                self._screen_changes += 1

    def _capture_rgb(
        self,
        *,
        wait_s: float | None = None,
        copy: bool = False,
        skip_unchanged: bool = False,
    ):
        """Return an RGB uint8 ndarray from shared capture or fallback backend.

        Shared frames are always read with ``copy=True`` so the controller
        never touches a mutable triple-buffer view (no torn frames or false
        diffs). ``skip_unchanged`` keeps waiting past identical heartbeat
        republishes until timeout or a visibly different frame.
        """
        self.check_stop()
        import time as _time
        import numpy as np
        from PIL import Image

        t0 = _time.perf_counter()
        frame = None
        seq = None
        reader = self._get_shared_reader()
        if reader is not None:
            wait = self._frame_wait_s if wait_s is None else max(0.0, float(wait_s))
            try:
                deadline = _time.monotonic() + wait
                wait_after = self._shared_last_seq
                snap = None
                while True:
                    remaining = max(0.0, deadline - _time.monotonic())
                    if wait_after is not None and remaining > 0.05:
                        remaining = 0.05
                    snap = reader.read_latest(
                        wait_seq_after=wait_after,
                        timeout_s=remaining,
                        copy=True,
                    )
                    if snap is None:
                        snap = reader.read_latest(copy=True)
                    if snap is None or wait_after is None:
                        break
                    seen = int(snap.seq)
                    if seen > wait_after:
                        self._shared_last_seq = seen
                        wait_after = seen
                        if (
                            skip_unchanged
                            and self._last_frame_sig is not None
                            and self._frame_signature(snap.array) == self._last_frame_sig
                        ):
                            if _time.monotonic() >= deadline:
                                break
                            self.check_stop()
                            continue
                        break
                    if _time.monotonic() >= deadline:
                        break
                    self.check_stop()
                if snap is not None:
                    ts = float(getattr(snap, "timestamp", 0.0) or 0.0)
                    if ts > 1_000_000_000.0 and (time.time() - ts) > 3.0:
                        raise RuntimeError(
                            "shared screen frames are stale (capture loop stopped updating)"
                        )
                    frame = snap.array
                    seq = int(snap.seq)
                    self._shared_last_seq = seq
                    if self._frame_info_seq != seq:
                        self._frame_info_seq = seq
                        self._frame_info_at = float(self._clock())
                        self._frame_info_capture_ts = ts or None
                    self._capture_backend = "shared"
            except ControllerStopped:
                raise
            except Exception:
                self._shared_failed = True
                self._shared_reader = None
        if frame is None:
            cap = self._get_capture()
            self._capture_backend = str(getattr(cap, "name", None) or "backend")
            img = cap.grab_fresh(self._display, max_edge=max(self.frame_width, self.frame_height))
            if img is None:
                raise RuntimeError("screen capture returned no frame")
            if getattr(img, "mode", "") != "RGB":
                img = img.convert("RGB")
            if img.size != (self.frame_width, self.frame_height):
                img = img.resize((self.frame_width, self.frame_height), Image.Resampling.BILINEAR)
            if copy:
                frame = np.array(img, dtype=np.uint8, copy=True)
            else:
                frame = np.asarray(img, dtype=np.uint8)
        else:
            if frame.ndim != 3 or frame.shape[2] < 3:
                raise RuntimeError("shared frame has an unexpected shape")
            if frame.shape[:2] != (self.frame_height, self.frame_width):
                img = Image.fromarray(frame[:, :, :3], mode="RGB")
                img = img.resize((self.frame_width, self.frame_height), Image.Resampling.BILINEAR)
                frame = np.array(img, dtype=np.uint8, copy=True)
        if self._auto_game_menu and not self._auto_menu_busy:
            try:
                frame = self._auto_game_menu_recover(frame)
            except (ControllerStopped, ControllerFinished):
                raise
            except Exception:
                pass
        grab_ms = (_time.perf_counter() - t0) * 1000.0
        self._record_frame(frame, grab_ms=grab_ms, seq=seq)
        return frame

    def _normal_menu_buttons(self, frame, region=None):
        """Filtered primary/stacked menu buttons, never own UI or art cards."""
        try:
            import numpy as np

            arr = np.asarray(frame)
            if arr.ndim != 3 or arr.shape[2] < 3:
                return []
            h, w = int(arr.shape[0]), int(arr.shape[1])
            buttons = self.find_buttons(frame=arr[:, :, :3], region=region)
        except (ControllerStopped, ControllerFinished):
            raise
        except Exception:
            return []
        out = []
        max_h = max(44.0, min(130.0, 0.16 * h))
        for b in buttons or ():
            if not isinstance(b, dict):
                continue
            try:
                bw = int(b.get("width", 0) or 0)
                bh = int(b.get("height", 0) or 0)
                detail = float(b.get("detail", 0.0) or 0.0)
                cx, cy = b.get("center", (0.0, 0.0))
                cx, cy = float(cx), float(cy)
            except Exception:
                continue
            if bw < 120 or bh < 18 or bh > max_h or detail < 0.01:
                continue
            if not (0.08 * w <= cx <= 0.92 * w and 0.20 * h <= cy <= 0.93 * h):
                continue
            # Reject AirDrive's own orb/capsule/overlay controls at their true
            # window geometry, not a guessed top-margin heuristic.
            if getattr(self, "_owner_pid", 0):
                try:
                    gx, gy = self._to_global(cx, cy)
                    if point_is_own_window(gx, gy, self._owner_pid):
                        continue
                except Exception:
                    pass
            out.append(b)
        return out

    def _menu_overlay_fast(self, frame, bbox) -> bool:
        """Cheap (downscaled) check for two stacked normal menu buttons.

        Called only during full board-grid detection (never cached frames).
        Full-resolution find_buttons on a 500x440 board can take seconds under
        load and tripped the controller stall watchdog; a 220px thumbnail is
        ~10x faster while preserving button shapes/labels.
        """
        try:
            import numpy as np
            from PIL import Image

            arr = np.asarray(frame)[:, :, :3]
            h, w = int(arr.shape[0]), int(arr.shape[1])
            x0, y0, x1, y1 = (int(v) for v in bbox)
            x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
            y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
            if x1 - x0 < 24 or y1 - y0 < 24:
                return False
            roi = arr[y0:y1, x0:x1]
            rh, rw = roi.shape[:2]
            scale = min(1.0, 220.0 / float(max(rh, rw)))
            if scale < 1.0:
                sw = max(32, int(round(rw * scale)))
                sh = max(32, int(round(rh * scale)))
                small = np.asarray(
                    Image.fromarray(roi, "RGB").resize(
                        (sw, sh), Image.Resampling.BILINEAR
                    )
                )
            else:
                small = roi
            sh, sw = int(small.shape[0]), int(small.shape[1])
            buttons = self.find_buttons(frame=small, region=None)
        except (ControllerStopped, ControllerFinished):
            raise
        except Exception:
            return False
        max_h = max(10.0, 0.16 * sh)
        min_w = max(36.0, 0.22 * sw)
        count = 0
        for b in buttons or ():
            if not isinstance(b, dict):
                continue
            try:
                bw = int(b.get("width", 0) or 0)
                bh = int(b.get("height", 0) or 0)
                detail = float(b.get("detail", 0.0) or 0.0)
            except Exception:
                continue
            if bw < min_w or bh < 4 or bh > max_h or detail < 0.01:
                continue
            count += 1
            if count >= 2:
                return True
        return False

    def _primary_play_button(self, frame, region=None):
        """Return the topmost normal-sized Play/menu button, never own UI.

        Prefer a button that belongs to a tightly stacked vertical menu group
        (Play + Settings + ...); this skips isolated illustrations inside a
        preview card that happen to look like a wide blue bar.
        """
        items = self._normal_menu_buttons(frame, region=region)
        if not items:
            return None
        for a in items:
            for b in items:
                if a is b:
                    continue
                try:
                    ax0, ay0, ax1, ay1 = (float(v) for v in a["bbox"])
                    bx0, by0, bx1, by1 = (float(v) for v in b["bbox"])
                    aw, ah = ax1 - ax0, ay1 - ay0
                    bw, bh = bx1 - bx0, by1 - by0
                except Exception:
                    continue
                overlap = min(ax1, bx1) - max(ax0, bx0)
                if overlap < 0.5 * min(aw, bw):
                    continue
                gap = max(by0 - ay1, ay0 - by1)
                if -2.0 <= gap <= max(18.0, 0.9 * min(ah, bh)):
                    return a
        # No stacked menu group: only accept a single wide, short, labeled
        # button (a lone Play/New Game). Tall preview cards/illustrations are
        # never a menu action; better to wait one frame than click the art.
        if len(items) == 1:
            a = items[0]
            try:
                ax0, ay0, ax1, ay1 = (float(v) for v in a["bbox"])
                aw, ah = ax1 - ax0, ay1 - ay0
                detail = float(a.get("detail", 0.0) or 0.0)
            except Exception:
                return None
            if ah >= 20.0 and ah <= 80.0 and aw >= 2.8 * ah and detail >= 0.02:
                return a
        return None

    def _auto_game_menu_recover(self, frame):
        """Click the primary menu button after an active board disappears.

        Only active for game tasks and only after a board grid was already
        found, so initial menus remain under the generated controller's
        ``api.start_game()`` control.  On a game-over/restart menu the board
        grid validation fails quickly; a wide labeled button (Play/New Game)
        is clicked once and a fresh frame is returned.
        """
        cache = getattr(self, "_last_board_grid", None)
        if not isinstance(cache, dict):
            # Initial start: if the controller starts on a menu with a
            # visible Play/Start button, click it immediately instead of
            # letting generated scripts stall on grid polling.  If the menu
            # is still showing after a click (slow page load or a click that
            # landed during a transition), retry the same confirmed button a
            # bounded number of times so the controller never stalls on the
            # initial screen.
            import time as _time

            now = _time.monotonic()
            if getattr(self, "_auto_menu_initial_checked", False):
                if (
                    self._auto_menu_initial_tries >= 3
                    or (now - getattr(self, "_auto_menu_last_click", 0.0)) < 0.9
                ):
                    return frame
            else:
                self._auto_menu_initial_checked = True
            try:
                pf = self.find_playfield(frame=frame)
            except (ControllerStopped, ControllerFinished):
                raise
            except Exception:
                pf = None
            region = tuple(pf["bbox"]) if isinstance(pf, dict) and pf.get("bbox") else None
            pick = self._primary_play_button(frame, region=region)
            if not isinstance(pick, dict) and region is not None:
                pick = self._primary_play_button(frame)
            if not isinstance(pick, dict):
                return frame
            try:
                cx, cy = pick.get("center", (0.0, 0.0))
                pos = (round(float(cx) / 8.0), round(float(cy) / 8.0))
            except Exception:
                pos = None
            if self._auto_menu_initial_tries > 0:
                # Retry: require the same button on two consecutive checks
                # (and at the same place as the first click) so in-game
                # artwork is never clicked.
                cand = getattr(self, "_auto_menu_candidate", None)
                if (
                    pos is None
                    or pos != getattr(self, "_auto_menu_initial_pos", None)
                    or not isinstance(cand, tuple)
                    or cand[0] != pos
                    or (now - float(cand[1])) > 1.2
                ):
                    self._auto_menu_candidate = (pos, now) if pos is not None else None
                    return frame
                self._auto_menu_candidate = None
            self._auto_menu_busy = True
            try:
                try:
                    cx, cy = pick.get("center", (0.0, 0.0))
                    self.click(float(cx), float(cy))
                    self._grid_checked_at = None
                    self._grid_checked_ok = False
                    self._auto_menu_last_click = time.monotonic()
                    self._auto_menu_initial_tries += 1
                    if pos is not None and self._auto_menu_initial_pos is None:
                        self._auto_menu_initial_pos = pos
                    label = "auto_menu_start" if self._auto_menu_initial_tries == 1 else "auto_menu_start_retry"
                    self.log(
                        f"{label}: clicked primary button at ({float(cx):.0f},{float(cy):.0f})"
                    )
                except (ControllerStopped, ControllerFinished):
                    raise
                except Exception:
                    return frame
                self.sleep(220)
                return self._capture_rgb(copy=True)
            finally:
                self._auto_menu_busy = False
        import time as _time

        now = _time.monotonic()
        last_check = float(getattr(self, "_auto_menu_last_check", 0.0) or 0.0)
        if now - last_check < 0.30:
            return frame
        self._auto_menu_last_check = now
        import numpy as np

        from . import vision_kit

        self._grid_checked_ok = self._validate_cached_grid(frame, cache, now)
        self._grid_checked_at = now
        if self._grid_checked_ok:
            self._auto_menu_candidate = None
            return frame
        # Cap consecutive auto-restarts and space them out. A broken
        # controller can otherwise die immediately, get auto-restarted, and
        # loop until the user stops the task.
        if self._auto_menu_restarts >= 12 or (now - self._auto_menu_last_click) < 0.9:
            return frame
        # Menus are overlaid on the board, so the cached board bbox contains
        # Play/New Game while excluding browser chrome and AirDrive's own
        # top-center orb/capsule.  Fall back to playfield only when the cached
        # rect has no normal-sized primary button.
        try:
            pick = self._primary_play_button(frame, region=tuple(cache["bbox"]))
        except (ControllerStopped, ControllerFinished):
            raise
        except Exception:
            pick = None
        if not isinstance(pick, dict):
            try:
                pf = self.find_playfield(frame=frame)
            except (ControllerStopped, ControllerFinished):
                raise
            except Exception:
                pf = None
            region = tuple(pf["bbox"]) if isinstance(pf, dict) and pf.get("bbox") else None
            pick = self._primary_play_button(frame, region=region)
        if not isinstance(pick, dict):
            self._auto_menu_candidate = None
            return frame
        # Require the same button at the same place on two checks (~0.3s apart)
        # so mid-animation preview art can never be mistaken for Play.
        try:
            cx, cy = pick.get("center", (0.0, 0.0))
            pos = (round(float(cx) / 8.0), round(float(cy) / 8.0))
        except Exception:
            pos = None
        cand = getattr(self, "_auto_menu_candidate", None)
        if pos is None or not isinstance(cand, tuple) or cand[0] != pos or (now - float(cand[1])) > 1.2:
            self._auto_menu_candidate = (pos, now)
            return frame
        self._auto_menu_candidate = None
        self._auto_menu_busy = True
        try:
            try:
                cx, cy = pick.get("center", (0.0, 0.0))
                self.click(float(cx), float(cy))
                self._grid_checked_at = None
                self._grid_checked_ok = False
                self._auto_menu_restarts += 1
                self._auto_menu_last_click = now
                self.log(f"auto_menu_restart: clicked primary button at ({float(cx):.0f},{float(cy):.0f})")
            except (ControllerStopped, ControllerFinished):
                raise
            except Exception:
                return frame
            self.sleep(220)
            fresh = self._capture_rgb(copy=True)
            return fresh
        finally:
            self._auto_menu_busy = False

    @staticmethod
    def _wait_seconds(wait_ms: Any) -> float:
        """Parse an optional shared-frame freshness wait in milliseconds."""
        if wait_ms is None:
            return 0.0
        try:
            wait_value = float(wait_ms)
        except (TypeError, ValueError):
            raise ValueError("wait_ms must be a number") from None
        if not math.isfinite(wait_value) or wait_value < 0:
            raise ValueError("wait_ms must be a finite number >= 0")
        return wait_value / 1000.0

    def grab(self, copy: bool = True, wait_ms: float = 0.0):
        """Return the latest screen immediately as an RGB numpy array.

        Shape is ``(frame_height, frame_width, 3)``. By default (``wait_ms=0``)
        this returns the newest shared frame with no waiting; pass a positive
        ``wait_ms`` only when you explicitly need a newer shared sequence. For
        normal frame waits use ``api.next_frame()`` or ``api.wait_change()``.
        Shared frames are always read as an owned snapshot; ``copy=False`` may
        skip a redundant second copy but still never exposes shared memory.
        """
        return self._capture_rgb(
            wait_s=self._wait_seconds(wait_ms), copy=copy
        )

    def next_frame(self, timeout_ms: float = 500, copy: bool = True):
        """Waiting primitive: return the newest frame, waiting up to timeout_ms.

        Waits for a shared-frame sequence newer than the last frame this
        controller observed, skipping identical heartbeat republishes. When no
        shared reader is available it falls back to ``grab`` immediately. On
        timeout the newest available frame is still returned; callers that
        need confirmed screen change should use ``wait_change``. ``copy=True``
        returns a fresh writeable array.
        """
        self.check_stop()
        try:
            timeout = float(timeout_ms)
        except (TypeError, ValueError):
            raise ValueError("timeout_ms must be a number") from None
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout_ms must be >= 0")
        if self._get_shared_reader() is None:
            frame = self.grab(copy=copy)
        else:
            frame = self._capture_rgb(
                wait_s=timeout / 1000.0,
                copy=copy,
                skip_unchanged=True,
            )
        self.check_stop()
        return frame

    def wait_change(
        self,
        previous_frame,
        region=None,
        threshold: float = 12,
        timeout_ms: float = 800,
        copy: bool = True,
    ):
        """Waiting primitive: poll fresh frames until ``previous_frame`` changes.

        Returns ``(frame, changed)``. A pixel changes when its max channel
        delta exceeds ``threshold`` (``vision_kit.frame_diff`` semantics). The
        region only counts as changed once at least
        ``max(16, 0.0005 * region_area)`` pixels changed, so single-pixel noise
        does not trigger false positives. On timeout the newest frame is
        returned with ``changed=False`` when still unchanged.
        """
        import time as _time

        from . import vision_kit

        self.check_stop()
        try:
            timeout = float(timeout_ms)
        except (TypeError, ValueError):
            raise ValueError("timeout_ms must be a number") from None
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout_ms must be >= 0")
        try:
            limit = float(threshold)
        except (TypeError, ValueError):
            raise ValueError("threshold must be a number") from None
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("threshold must be >= 0")
        deadline = _time.monotonic() + timeout / 1000.0
        first = True
        frame = None
        changed = False
        while True:
            remaining_ms = max(0.0, (deadline - _time.monotonic()) * 1000.0)
            has_shared = self._get_shared_reader() is not None
            if has_shared:
                frame = self.next_frame(
                    timeout_ms=0.0 if first else remaining_ms, copy=False
                )
            else:
                frame = self.grab(copy=False)
            first = False
            diff = vision_kit.frame_diff(
                previous_frame, frame, threshold=limit, region=region
            )
            pixels = int(diff.get("changed_pixels") or 0)
            changed = False
            if pixels > 0:
                fraction = float(diff.get("changed_fraction") or 0.0)
                area = float(pixels) / fraction if fraction > 0 else 0.0
                changed = pixels >= max(
                    CHANGE_MIN_PIXELS, CHANGE_MIN_FRACTION * area
                )
            if changed or _time.monotonic() >= deadline:
                break
            if not has_shared:
                pause = min(20.0, max(0.0, (deadline - _time.monotonic()) * 1000.0))
                if pause > 0:
                    self.sleep(pause)
        if copy:
            import numpy as np

            frame = np.array(frame, dtype=np.uint8, copy=True)
        return frame, changed

    def grab_roi(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        copy: bool = True,
        wait_ms: float = 0.0,
    ):
        """Grab a rectangular region from the latest frame immediately.

        ``(x0, y0, x1, y1)`` are half-open frame coordinates. By default
        (``wait_ms=0``) no waiting is done; use ``api.next_frame()`` or
        ``api.wait_change()`` when you need a newer frame, or pass a positive
        ``wait_ms`` to explicitly wait for a newer shared sequence.
        """
        wait_s = self._wait_seconds(wait_ms)
        frame = self._capture_rgb(wait_s=wait_s)
        h, w = int(frame.shape[0]), int(frame.shape[1])
        try:
            ax = max(0, min(w, int(round(float(x0)))))
            ay = max(0, min(h, int(round(float(y0)))))
            bx = max(0, min(w, int(round(float(x1)))))
            by = max(0, min(h, int(round(float(y1)))))
        except (TypeError, ValueError):
            raise ValueError("grab_roi coordinates must be numbers") from None
        if bx <= ax or by <= ay:
            raise ValueError("grab_roi rectangle is empty or outside the frame")
        roi = frame[ay:by, ax:bx]
        if copy:
            import numpy as np

            return np.array(roi, dtype=np.uint8, copy=True)
        return roi

    def stats(self) -> dict[str, Any]:
        """Runtime telemetry for controller code (fps, grab latency, inputs)."""
        grabs = sorted(self._grab_ms)
        p50 = p95 = 0.0
        if grabs:
            p50 = grabs[int((len(grabs) - 1) * 0.50)]
            p95 = grabs[int((len(grabs) - 1) * 0.95)]
        times = self._frame_times
        fps = 0.0
        if len(times) >= 2 and times[-1] > times[0]:
            fps = (len(times) - 1) / (times[-1] - times[0])
        elif self.counts["frames"] > 0:
            fps = self.counts["frames"] / max(self.elapsed_s, 1e-6)
        return {
            "frames": int(self.counts["frames"]),
            "fps": round(float(fps), 1),
            "grab_ms_p50": round(float(p50), 2),
            "grab_ms_p95": round(float(p95), 2),
            "inputs": int(self._inputs_sent),
            "keys": int(self.counts["keys"]),
            "mouse": int(self.counts["mouse"]),
            "elapsed_s": round(float(self.elapsed_s), 2),
            "backend": self._capture_backend,
            "screen_changes": int(self._screen_changes),
            "held_keys": len(self._held_keys.keys) if self._held_keys else 0,
            "held_buttons": len(self._held_buttons),
            "ocr_calls": int(self._ocr_calls),
            "ocr_ms": round(float(self._ocr_ms), 2),
            "ocr_available": bool(self._ocr_is_available()),
        }

    # Generic, app-agnostic vision helpers (pure numpy; implemented in
    # airdrive.vision_kit so controller code stays short and fast).
    def color_mask(self, frame, rgb, tol: int = 40, region=None):
        from . import vision_kit

        return vision_kit.rgb_mask(frame, rgb, tol=tol, region=region)

    def range_mask(self, frame, low, high, region=None):
        from . import vision_kit

        return vision_kit.range_mask(frame, low, high, region=region)

    def hsv_mask(self, frame, low_hsv, high_hsv, region=None):
        """HSV color-range mask (RGB frame; h 0-360, s/v 0-255; bool 2D)."""
        from . import vision_kit

        return vision_kit.hsv_mask(frame, low_hsv, high_hsv, region=region)

    def components(self, mask, min_area: int = 4, max_components: int = 64):
        """Connected blobs from a boolean mask.

        Each dict keeps ``area``/``center``/``bbox``/``width``/``height`` and
        also includes compatibility aliases ``x``, ``y``, ``w``, ``h``
        (``x=bbox[0]``, ``y=bbox[1]``, ``w=width``, ``h=height``).
        """
        from . import vision_kit

        return _blobs_with_aliases(
            vision_kit.connected_components(
                mask, min_area=min_area, max_components=max_components
            )
        )

    def find_color(self, frame, rgb, tol: int = 40, min_area: int = 6, region=None):
        """Largest blob matching ``rgb`` (or None).

        Includes the same ``x``/``y``/``w``/``h`` aliases in addition to
        ``area``/``center``/``bbox``/``width``/``height``.
        """
        from . import vision_kit

        return _blob_with_aliases(
            vision_kit.find_color(
                frame, rgb, tol=tol, min_area=min_area, region=region
            )
        )

    def find_all_color(
        self,
        frame,
        rgb,
        tol: int = 40,
        min_area: int = 6,
        region=None,
        limit: int = 32,
    ):
        """All blobs matching ``rgb``, sorted by area descending (bounded).

        Each blob also carries ``x``/``y``/``w``/``h`` aliases alongside
        ``area``/``center``/``bbox``/``width``/``height``.
        """
        from . import vision_kit

        return _blobs_with_aliases(
            vision_kit.find_all_color(
                frame, rgb, tol=tol, min_area=min_area, region=region, limit=limit
            )
        )

    def top_colors(self, frame, count: int = 8, quantize: int = 16, region=None, n: int | None = None):
        if n is not None:
            count = n
        from . import vision_kit

        return vision_kit.top_colors(frame, count=count, quantize=quantize, region=region)

    def diff(self, prev, cur, threshold: int = 24, region=None):
        from . import vision_kit

        return vision_kit.frame_diff(prev, cur, threshold=threshold, region=region)

    def motion_components(
        self,
        prev,
        cur,
        region=None,
        threshold: int = 24,
        min_area: int = 12,
        max_components: int = 16,
    ):
        """Changed-pixel blobs between two frames.

        Each blob keeps ``area``/``center``/``bbox``/``width``/``height`` and
        adds ``x``/``y``/``w``/``h`` aliases (bbox origin and size).
        """
        from . import vision_kit

        return _blobs_with_aliases(
            vision_kit.motion_components(
                prev,
                cur,
                region=region,
                threshold=threshold,
                min_area=min_area,
                max_components=max_components,
            )
        )

    def estimate_motion(self, prev, cur, region=None, max_shift: int = 64):
        """Estimate integer content displacement prev->cur; None on bad input."""
        try:
            from . import vision_kit

            return vision_kit.estimate_motion(
                prev, cur, region=region, max_shift=max_shift
            )
        except Exception:
            return None

    def sample_grid(self, frame, rect, cols: int, rows: int):
        from . import vision_kit

        return vision_kit.sample_grid(frame, rect, cols, rows)

    def cell_fractions(self, frame, rect, cols: int, rows: int, rgb, tol: int = 40):
        from . import vision_kit

        return vision_kit.color_fraction_grid(frame, rect, cols, rows, rgb, tol=tol)

    def mask_grid(self, mask, rect, cols: int, rows: int, threshold: float = 0.0):
        """JSON-safe rows x cols occupancy grid from a 2D mask (fractions or bool)."""
        from . import vision_kit

        return vision_kit.mask_grid(mask, rect, cols, rows, threshold=threshold)

    def detect_grid(
        self,
        frame,
        rect,
        min_cell: float = 8.0,
        max_cols: int = 64,
        max_rows: int = 64,
        cols: int | None = None,
        rows: int | None = None,
    ):
        """Detect a board grid; optional cols/rows hints fall back when detection fails."""
        from . import vision_kit

        detected = vision_kit.detect_grid(
            frame, rect, min_cell=min_cell, max_cols=max_cols, max_rows=max_rows
        )
        if detected is not None or cols is None or rows is None:
            return detected
        if not self._is_positive_int(cols) or not self._is_positive_int(rows):
            return None
        cols_i = int(cols)
        rows_i = int(rows)
        import numpy as np

        arr = np.asarray(frame)
        if arr.ndim < 2:
            return None
        x0, y0, x1, y1 = vision_kit._clip_region(arr.shape, rect)
        if x1 <= x0 or y1 <= y0:
            return None
        return {
            "cols": cols_i,
            "rows": rows_i,
            "cell_w": (x1 - x0) / cols_i,
            "cell_h": (y1 - y0) / rows_i,
            "source": "hint",
            "confidence": 0.0,
        }

    @staticmethod
    def _is_positive_int(value: Any) -> bool:
        return (
            isinstance(value, numbers.Integral)
            and not isinstance(value, bool)
            and int(value) > 0
        )

    def bfs(self, start, goal, blocked, width: int | None = None, height: int | None = None):
        from . import vision_kit

        if callable(blocked):
            if width is None or height is None:
                raise ValueError("pass width and height when blocked is callable")
            w, h = int(width), int(height)
            if w <= 0 or h <= 0 or w * h > vision_kit.MAX_BFS_CELLS:
                raise ValueError(
                    f"path grid is too large ({h}x{w}); max {vision_kit.MAX_BFS_CELLS} cells"
                )
            # Common controller idiom: blocked=lambda y, x: (y, x) in walls
            import numpy as np

            blocked = np.array(
                [[bool(blocked(y, x)) for x in range(w)] for y in range(h)],
                dtype=bool,
            )
        else:
            if width is None or height is None:
                import numpy as np

                arr = np.asarray(blocked)
                if arr.ndim != 2:
                    raise ValueError("blocked must be a 2D [y][x] array")
                height, width = int(arr.shape[0]), int(arr.shape[1])
            w, h = int(width), int(height)
        return vision_kit.bfs_path(start, goal, blocked, w, h)

    def bfs_distances(self, starts, blocked, width: int | None = None, height: int | None = None, max_dist: int = 0):
        """Flat 4-neighbor BFS distance list (-1 unreachable) from one/many starts."""
        from . import vision_kit

        return vision_kit.bfs_distances(
            starts, blocked, width=width, height=height, max_dist=max_dist
        )

    def nearest(self, start, targets, blocked, width: int | None = None, height: int | None = None):
        """Nearest reachable target: {"target": (x, y), "distance": int} or None."""
        from . import vision_kit

        return vision_kit.nearest(
            start, targets, blocked, width=width, height=height
        )

    def maze_step(
        self,
        player,
        targets,
        enemies,
        blocked,
        power=None,
        speed_ratio: float = 0.95,
        margin: float = 1.0,
        max_cells: int = 16384,
    ):
        """Generic grid pursuit/escape planner; returns a JSON-safe step dict.

        Cells are ``(x, y)`` in a bounded ``blocked`` ``[y][x]`` grid (<=128x128,
        <=max_cells). ``enemies`` may be cells or dicts
        ``{"pos": (x, y), "frightened": bool, "speed": float}``. Picks the
        nearest safe target/power cell (preferring safe power when enemies are
        close), else the first step toward the safest flee cell. Result:
        ``{"step", "target", "kind", "safe", "dist", "danger", "reason"}``.
        """
        from . import vision_kit

        return vision_kit.maze_step(
            player,
            targets,
            enemies,
            blocked,
            power=power,
            speed_ratio=speed_ratio,
            margin=margin,
            max_cells=max_cells,
        )

    def match_template(self, frame, template, threshold: float = 0.85, region=None):
        from . import vision_kit

        return vision_kit.match_template(frame, template, threshold=threshold, region=region)

    # ------------------------------------------------------------- perception
    _OCR_CACHE_LIMIT = 16

    def _ocr_is_available(self) -> bool:
        service = self._ocr_service
        if service is None:
            return False
        try:
            available = getattr(service, "available", True)
            if callable(available):
                available = available()
            return bool(available)
        except Exception:
            return False

    def _ensure_ocr_service(self):
        with self._ocr_lock:
            if self._ocr_service is not None:
                return self._ocr_service
            try:
                from . import ocr as ocr_mod

                service = ocr_mod.make_ocr()
            except Exception:
                service = None
            self._ocr_service = service
            self._ocr_owned = service is not None
            self._ocr_available = bool(service is not None)
            return service

    @staticmethod
    def _call_ocr_service(service, jpeg: bytes, width: int, height: int):
        read_sync = getattr(service, "read_sync", None)
        if callable(read_sync):
            return read_sync(jpeg, width, height)
        read = getattr(service, "read", None)
        if not callable(read):
            return None
        result = read(jpeg, width, height)
        if asyncio.iscoroutine(result) or hasattr(result, "__await__"):
            try:
                asyncio.get_running_loop()
                running = True
            except RuntimeError:
                running = False
            if not running:
                return asyncio.run(result)
            box: dict[str, Any] = {}

            def _worker() -> None:
                try:
                    box["result"] = asyncio.run(result)
                except BaseException:
                    pass

            helper = threading.Thread(target=_worker, name="airdrive-ocr-call", daemon=True)
            helper.start()
            helper.join(max(1.0, float(getattr(service, "timeout", 2.5) or 2.5)) + 2.0)
            return box.get("result")
        return result

    @staticmethod
    def _normalize_ocr_lines(result, crop_w: int, crop_h: int, src_w: int, src_h: int, ocr_mod):
        """Convert an OcrResult (scaled source coords) to crop-origin line dicts."""
        sx = float(crop_w) / float(max(1, int(src_w)))
        sy = float(crop_h) / float(max(1, int(src_h)))
        lines = getattr(result, "lines", None)
        if lines is None and isinstance(result, dict):
            lines = result.get("lines")
        try:
            line_iter = list(lines or [])
        except Exception:
            return []
        out: list[dict[str, Any]] = []
        for li, line in enumerate(line_iter):
            words = getattr(line, "words", None)
            if words is None and isinstance(line, dict):
                words = line.get("words")
            try:
                word_iter = list(words or [])
            except Exception:
                continue
            line_words: list[dict[str, Any]] = []
            for word in word_iter:
                try:
                    if isinstance(word, dict):
                        text = str(word.get("text") or "").strip()
                        wx = float(word.get("x", 0.0))
                        wy = float(word.get("y", 0.0))
                        ww = float(word.get("w", 0.0))
                        wh = float(word.get("h", 0.0))
                    else:
                        text = str(getattr(word, "text", "") or "").strip()
                        wx = float(getattr(word, "x", 0.0))
                        wy = float(getattr(word, "y", 0.0))
                        ww = float(getattr(word, "w", 0.0))
                        wh = float(getattr(word, "h", 0.0))
                except Exception:
                    continue
                if not text:
                    continue
                fx = wx * sx
                fy = wy * sy
                fw = ww * sx
                fh = wh * sy
                if fw <= 0.0 or fh <= 0.0:
                    continue
                line_words.append(
                    {
                        "text": text,
                        "x": float(fx),
                        "y": float(fy),
                        "w": float(fw),
                        "h": float(fh),
                        "cx": float(fx + fw / 2.0),
                        "cy": float(fy + fh / 2.0),
                        "line": int(li),
                        "last": False,
                    }
                )
            if not line_words:
                continue
            line_words[-1]["last"] = True
            line_text = " ".join(w["text"] for w in line_words).strip()
            if not line_text:
                continue
            if ocr_mod._SENSITIVE.search(line_text):
                continue
            lx = min(w["x"] for w in line_words)
            ly = min(w["y"] for w in line_words)
            lx2 = max(w["x"] + w["w"] for w in line_words)
            ly2 = max(w["y"] + w["h"] for w in line_words)
            lw = max(0.0, lx2 - lx)
            lh = max(0.0, ly2 - ly)
            out.append(
                {
                    "text": line_text,
                    "x": float(lx),
                    "y": float(ly),
                    "w": float(lw),
                    "h": float(lh),
                    "cx": float(lx + lw / 2.0),
                    "cy": float(ly + lh / 2.0),
                    "words": line_words,
                }
            )
        return out

    @staticmethod
    def _shift_ocr_lines(lines, dx: float, dy: float) -> list[dict[str, Any]]:
        """Return fresh line dicts translated by ``(dx, dy)`` into frame coords."""
        out: list[dict[str, Any]] = []
        try:
            dx = float(dx)
            dy = float(dy)
        except Exception:
            dx = dy = 0.0
        for line in lines or ():
            words_out: list[dict[str, Any]] = []
            for word in line.get("words", ()) or ():
                try:
                    wx = float(word.get("x", 0.0)) + dx
                    wy = float(word.get("y", 0.0)) + dy
                    ww = float(word.get("w", 0.0))
                    wh = float(word.get("h", 0.0))
                except Exception:
                    continue
                words_out.append(
                    {
                        "text": str(word.get("text", "")),
                        "x": wx,
                        "y": wy,
                        "w": ww,
                        "h": wh,
                        "cx": wx + ww / 2.0,
                        "cy": wy + wh / 2.0,
                        "line": int(word.get("line", 0) or 0),
                        "last": bool(word.get("last", False)),
                    }
                )
            if not words_out:
                continue
            lx = min(w["x"] for w in words_out)
            ly = min(w["y"] for w in words_out)
            lx2 = max(w["x"] + w["w"] for w in words_out)
            ly2 = max(w["y"] + w["h"] for w in words_out)
            lw = max(0.0, lx2 - lx)
            lh = max(0.0, ly2 - ly)
            out.append(
                {
                    "text": str(line.get("text", " ".join(w["text"] for w in words_out))),
                    "x": float(lx),
                    "y": float(ly),
                    "w": float(lw),
                    "h": float(lh),
                    "cx": float(lx + lw / 2.0),
                    "cy": float(ly + lh / 2.0),
                    "words": words_out,
                }
            )
        return out

    def ocr(self, frame=None, region=None, scale: float = 1.0):
        """Read visible text lines from the current frame (full-frame coords).

        Returns a list of plain dicts, one per line::

            {"text", "x", "y", "w", "h", "cx", "cy",
             "words": [{"text", "x", "y", "w", "h", "cx", "cy", "line", "last"}]}

        Coordinates are in full frame pixels.  Optional ``region=(x0, y0, x1,
        y1)`` restricts OCR to a half-open crop and ``scale`` resizes that crop
        before recognition (results are mapped back).  Credential-like lines
        are omitted.  Results are cached by crop content; when OCR is
        unavailable or errors, returns ``[]`` and never raises.
        """
        t0 = time.perf_counter()
        self._ocr_calls += 1
        try:
            import hashlib
            import io

            import numpy as np
            from PIL import Image

            from . import ocr as ocr_mod

            if frame is None:
                frame = self.grab()
            arr = np.asarray(frame)
            if arr.ndim != 3 or arr.shape[2] < 3:
                return []
            arr = arr[:, :, :3]
            height, width = int(arr.shape[0]), int(arr.shape[1])
            if width <= 0 or height <= 0:
                return []
            if region is None:
                x0, y0, x1, y1 = 0, 0, width, height
            else:
                try:
                    rx0, ry0, rx1, ry1 = (int(round(float(v))) for v in region)
                except Exception:
                    return []
                x0 = max(0, min(width, rx0))
                x1 = max(0, min(width, rx1))
                y0 = max(0, min(height, ry0))
                y1 = max(0, min(height, ry1))
                if x1 < x0:
                    x1 = x0
                if y1 < y0:
                    y1 = y0
            if x1 <= x0 or y1 <= y0:
                return []
            try:
                scale_f = float(scale)
            except Exception:
                scale_f = 1.0
            if not math.isfinite(scale_f) or scale_f <= 0.0:
                scale_f = 1.0
            crop = np.ascontiguousarray(arr[y0:y1, x0:x1])
            crop_h, crop_w = int(crop.shape[0]), int(crop.shape[1])
            digest = hashlib.blake2b(crop.tobytes(), digest_size=16).digest()
            cache_key = (digest, crop_w, crop_h, round(scale_f, 4))
            with self._ocr_lock:
                cached = self._ocr_cache.get(cache_key)
                if cached is not None:
                    self._ocr_cache.move_to_end(cache_key)
            if cached is None:
                service = self._ensure_ocr_service()
                if service is None:
                    self._ocr_available = False
                    return []
                starter = getattr(service, "start", None)
                if callable(starter):
                    try:
                        starter()
                    except Exception:
                        pass
                self._ocr_available = self._ocr_is_available()
                if not self._ocr_available:
                    return []
                src_w = max(1, int(round(crop_w * scale_f)))
                src_h = max(1, int(round(crop_h * scale_f)))
                img = Image.fromarray(crop, mode="RGB")
                if src_w != crop_w or src_h != crop_h:
                    img = img.resize((src_w, src_h), Image.Resampling.BILINEAR)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=92)
                jpeg = buf.getvalue()
                try:
                    result = self._call_ocr_service(service, jpeg, src_w, src_h)
                except Exception:
                    self._ocr_available = self._ocr_is_available()
                    return []
                if result is None:
                    self._ocr_available = self._ocr_is_available()
                    return []
                normalized = self._normalize_ocr_lines(
                    result, crop_w, crop_h, src_w, src_h, ocr_mod
                )
                with self._ocr_lock:
                    self._ocr_cache[cache_key] = normalized
                    self._ocr_cache.move_to_end(cache_key)
                    while len(self._ocr_cache) > self._OCR_CACHE_LIMIT:
                        self._ocr_cache.popitem(last=False)
                self._ocr_available = self._ocr_is_available()
                cached = normalized
            return self._shift_ocr_lines(cached, x0, y0)
        except (ControllerStopped, ControllerFinished):
            raise
        except Exception:
            return []
        finally:
            try:
                self._ocr_ms += (time.perf_counter() - t0) * 1000.0
            except Exception:
                pass

    def find_playfield(
        self,
        frame=None,
        min_area_frac: float = 0.03,
        max_edge_margin: float = 0.03,
        min_fill: float = 0.55,
        tol: int = 35,
    ):
        """Generic largest uniform rectangular playfield/canvas detector.

        Finds the best large, uniform, roughly rectangular color region away
        from screen edges, using ``vision_kit.top_colors`` + ``rgb_mask`` +
        ``connected_components`` (plus dark-color candidates such as
        ``(0, 43, 43)`` / black).  It is a generic screen-geometry primitive for
        games/video canvases/boards, not game-specific: no game rules or fixed
        coordinates live here.  Edge-touching full-width bars (browser chrome,
        taskbar) and low-fill fragmented regions are rejected so ads/text
        blobs are not mistaken for the playfield.

        Components with bbox ``(x0, y0, x1, y1)`` must:
          * not touch/near edges: ``x0 > W*max_edge_margin``,
            ``x1 < W*(1-max_edge_margin)`` (same for y);
          * have pixel area >= ``min_area_frac * W * H``;
          * have ``fill = area / bbox_area >= min_fill``.

        Candidates are ranked by ``area * fill**2``.  Returns a plain dict::

            {"bbox": (x0, y0, x1, y1), "x0", "y0", "x1", "y1",
             "width", "height", "center": (cx, cy),
             "area", "fill", "rgb"}

        or ``None`` when no suitable candidate exists.
        """
        if frame is None:
            frame = self.grab()
        import numpy as np
        from . import vision_kit

        try:
            arr = np.asarray(frame)
        except Exception:
            return None
        if arr.ndim != 3 or arr.shape[2] < 3:
            return None
        arr = arr[:, :, :3]
        height, width = int(arr.shape[0]), int(arr.shape[1])
        if width <= 0 or height <= 0:
            return None

        def _frac(value: Any, default: float) -> float:
            try:
                out = float(value)
            except (TypeError, ValueError):
                return default
            if not math.isfinite(out):
                return default
            return out

        min_area_frac = max(0.0, min(1.0, _frac(min_area_frac, 0.03)))
        max_edge_margin = max(0.0, min(0.45, _frac(max_edge_margin, 0.03)))
        min_fill = max(0.0, min(1.0, _frac(min_fill, 0.55)))
        try:
            tol = int(tol)
        except (TypeError, ValueError):
            tol = 35
        tol = max(0, min(255, tol))

        min_area_px = max(1.0, float(min_area_frac) * float(width) * float(height))
        margin_x = float(width) * float(max_edge_margin)
        margin_y = float(height) * float(max_edge_margin)
        x_edge_hi = float(width) * (1.0 - float(max_edge_margin))
        y_edge_hi = float(height) * (1.0 - float(max_edge_margin))

        # Coarse pass on a subsampled frame keeps 1280x720 calls fast (full-res
        # top_colors/masks across ~0.9M pixels are tens of ms per candidate).
        # Final bbox/area/fill are always measured at full resolution.
        longest = max(width, height)
        step = 4 if longest >= 900 else (2 if longest >= 480 else 1)
        coarse = arr[::step, ::step, :]
        c_height, c_width = int(coarse.shape[0]), int(coarse.shape[1])
        if c_width <= 0 or c_height <= 0:
            return None

        raw_colors: list[tuple[int, int, int]] = []
        try:
            top = vision_kit.top_colors(coarse, count=6)
        except Exception:
            top = []
        for entry in top or ():
            try:
                if isinstance(entry, (list, tuple)) and entry:
                    rgb_raw = entry[0]
                elif isinstance(entry, dict):
                    rgb_raw = entry.get("rgb")
                else:
                    continue
                rgb = (int(rgb_raw[0]), int(rgb_raw[1]), int(rgb_raw[2]))
            except (TypeError, ValueError, IndexError):
                continue
            raw_colors.append(rgb)
        # Always consider dark/black candidates even if they miss top_colors
        # (e.g. a dark canvas plus brighter page/ads dominating the histogram).
        raw_colors.append((0, 43, 43))
        raw_colors.append((0, 0, 0))

        unique_colors: list[tuple[int, int, int]] = []
        for rgb in raw_colors:
            if any(
                max(
                    abs(rgb[0] - seen[0]),
                    abs(rgb[1] - seen[1]),
                    abs(rgb[2] - seen[2]),
                )
                <= 8
                for seen in unique_colors
            ):
                continue
            unique_colors.append(rgb)

        comp_min_area = int(max(1, math.floor(min_area_px)))
        coarse_min_area = int(
            max(1, math.floor((min_area_px / float(step * step)) * 0.5))
        )
        coarse_min_fill = max(0.0, min_fill - 0.1)
        coarse_candidates: list[
            tuple[float, tuple[int, int, int], tuple[int, int, int, int]]
        ] = []
        for rgb in unique_colors:
            try:
                mask = vision_kit.rgb_mask(coarse, rgb, tol=tol)
                comps = vision_kit.connected_components(
                    mask, min_area=coarse_min_area, max_components=6
                )
            except Exception:
                continue
            for comp in comps or ():
                if not isinstance(comp, dict):
                    continue
                try:
                    area_c = float(comp.get("area", 0) or 0)
                    bbox_c = comp.get("bbox")
                    cx0 = int(bbox_c[0])
                    cy0 = int(bbox_c[1])
                    cx1 = int(bbox_c[2])
                    cy1 = int(bbox_c[3])
                except (TypeError, ValueError, IndexError):
                    continue
                if cx1 <= cx0 or cy1 <= cy0:
                    continue
                if area_c * float(step * step) < min_area_px * 0.5:
                    continue
                # Coarse edge prefilter is deliberately lenient on the high
                # side (rounded up by at most one coarse step); full-res pass
                # below applies the exact edge rules.
                if (
                    cx0 == 0
                    or cy0 == 0
                    or cx1 >= c_width
                    or cy1 >= c_height
                ):
                    continue
                if (
                    cx0 * step <= margin_x
                    or cx1 * step >= x_edge_hi + step
                    or cy0 * step <= margin_y
                    or cy1 * step >= y_edge_hi + step
                ):
                    continue
                c_bbox_area = float((cx1 - cx0) * (cy1 - cy0))
                if c_bbox_area <= 0.0:
                    continue
                c_fill = area_c / c_bbox_area
                if c_fill < coarse_min_fill:
                    continue
                coarse_candidates.append(
                    (
                        area_c * (c_fill * c_fill),
                        rgb,
                        (cx0, cy0, cx1, cy1),
                    )
                )

        # Refine only the best coarse candidates on the full-resolution ROI.
        coarse_candidates.sort(key=lambda item: -item[0])
        best: dict[str, Any] | None = None
        best_score = -1.0
        best_fill = -1.0
        for _c_score, rgb, cbbox in coarse_candidates[:2]:
            cx0, cy0, cx1, cy1 = cbbox
            pad = step * 2 + 2
            rx0 = max(0, cx0 * step - pad)
            ry0 = max(0, cy0 * step - pad)
            rx1 = min(width, cx1 * step + pad)
            ry1 = min(height, cy1 * step + pad)
            if rx1 <= rx0 or ry1 <= ry0:
                continue
            try:
                roi = arr[ry0:ry1, rx0:rx1]
                mask = vision_kit.rgb_mask(roi, rgb, tol=tol)
                comps = vision_kit.connected_components(
                    mask, min_area=comp_min_area, max_components=8
                )
            except Exception:
                continue
            for comp in comps or ():
                if not isinstance(comp, dict):
                    continue
                try:
                    area = float(comp.get("area", 0) or 0)
                    bbox = comp.get("bbox")
                    bx0 = int(bbox[0])
                    by0 = int(bbox[1])
                    bx1 = int(bbox[2])
                    by1 = int(bbox[3])
                except (TypeError, ValueError, IndexError):
                    continue
                x0 = rx0 + bx0
                y0 = ry0 + by0
                x1 = rx0 + bx1
                y1 = ry0 + by1
                if area < min_area_px:
                    continue
                if x1 <= x0 or y1 <= y0:
                    continue
                # Reject full-width/edge-touching bars: taskbar, browser chrome,
                # page headers, window borders.
                if (
                    x0 <= margin_x
                    or x1 >= x_edge_hi
                    or y0 <= margin_y
                    or y1 >= y_edge_hi
                ):
                    continue
                bbox_area = float((x1 - x0) * (y1 - y0))
                if bbox_area <= 0.0:
                    continue
                fill = area / bbox_area
                if fill < min_fill:
                    continue
                score = area * (fill * fill)
                if score > best_score or (score == best_score and fill > best_fill):
                    best_score = score
                    best_fill = fill
                    report_rgb = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
                    try:
                        sub_mask = mask[by0:by1, bx0:bx1]
                        if bool(sub_mask.any()):
                            pixels = roi[by0:by1, bx0:bx1][sub_mask]
                            mean = pixels.mean(axis=0)
                            report_rgb = (
                                int(round(float(mean[0]))),
                                int(round(float(mean[1]))),
                                int(round(float(mean[2]))),
                            )
                    except Exception:
                        pass
                    best = {
                        "bbox": (x0, y0, x1, y1),
                        "x0": x0,
                        "y0": y0,
                        "x1": x1,
                        "y1": y1,
                        "width": int(x1 - x0),
                        "height": int(y1 - y0),
                        "center": (
                            float(x0 + x1) / 2.0,
                            float(y0 + y1) / 2.0,
                        ),
                        "area": int(round(area)),
                        "fill": float(fill),
                        "rgb": report_rgb,
                    }
        return best

    def find_board_grid(
        self,
        frame=None,
        region=None,
        min_cell: float = 8.0,
        max_cols: int = 64,
        max_rows: int = 64,
        min_area_frac: float = 0.02,
    ):
        """Locate a regular board grid inside the active playfield.

        Generic board/grid calibration primitive (no game rules or fixed
        geometry).  It first asks :meth:`find_playfield` for the largest
        uniform playfield then detects its cell grid; if that fails (for
        example the outer game panel includes a header/margin around the
        actual checkerboard/tile board), it scans the dominant color
        components inside the search region for a rectangular candidate and
        detects the grid on it.

        Call this on the ACTIVE play frame after dismissing menus/overlays:
        menus dim or cover the board, so calibrating on a menu produces the
        wrong rect.  Returns a JSON-safe dict with ``bbox``/``rect``,
        ``cols``, ``rows``, ``cell_w``, ``cell_h``, ``confidence`` and
        ``source`` (``playfield`` or ``component``), or ``None`` when no
        reliable grid is visible.
        """
        if frame is None:
            frame = self.grab()
        import numpy as np

        from . import vision_kit

        try:
            arr = np.asarray(frame)
        except Exception:
            return None
        if arr.ndim != 3 or arr.shape[2] < 3:
            return None
        arr = arr[:, :, :3]
        height, width = int(arr.shape[0]), int(arr.shape[1])
        if width <= 0 or height <= 0:
            return None
        try:
            min_cell = float(min_cell)
            max_cols = int(max_cols)
            max_rows = int(max_rows)
            min_area_frac = float(min_area_frac)
        except (TypeError, ValueError):
            return None
        if (
            not math.isfinite(min_cell)
            or min_cell < 1.0
            or max_cols < 2
            or max_rows < 2
            or not math.isfinite(min_area_frac)
        ):
            return None
        min_area_frac = max(0.002, min(0.5, min_area_frac))
        if region is None:
            rx0, ry0, rx1, ry1 = 0, 0, width, height
        else:
            rx0, ry0, rx1, ry1 = vision_kit._clip_region((height, width), region)
        if rx1 - rx0 < 2 * min_cell or ry1 - ry0 < 2 * min_cell:
            return None
        frame_area = float(width * height)
        min_area_px = max(64.0, frame_area * min_area_frac)

        # Fast path: once a board was found, validate that same rect instead
        # of rescanning the whole screen every frame.  On an active board this
        # is ~10-20ms; on a menu/overlay (dimmed board) it fails fast and
        # returns None so game loops can detect game-over/restart cheaply.
        cached = getattr(self, "_last_board_grid", None)
        if isinstance(cached, dict) and region is None:
            cached_shape = cached.get("shape")
            if cached_shape is not None and tuple(cached_shape) != (height, width):
                self._last_board_grid = None
                self._grid_checked_at = None
                self._grid_checked_ok = False
                self.state.pop("_airdrive_grid_cache", None)
                cached = None
            if isinstance(cached, dict):
                import time as _time

                now = _time.monotonic()
                checked = getattr(self, "_grid_checked_at", None)
                if checked is not None and (now - float(checked)) < 0.30:
                    if getattr(self, "_grid_checked_ok", False):
                        out = dict(cached)
                        out["source"] = "cached"
                        return out
                    return None
                valid = self._validate_cached_grid(
                    arr,
                    cached,
                    now,
                    min_cell=min_cell,
                    max_cols=max_cols,
                    max_rows=max_rows,
                )
                self._grid_checked_at = now
                self._grid_checked_ok = valid
                if valid:
                    out = dict(cached)
                    out["source"] = "cached"
                    return out
                return None

        def _roi_ref_rgb(rect):
            """Median board RGB: stable across active play, drops on dim menus."""
            x0, y0, x1, y1 = (int(v) for v in rect)
            x0, x1 = max(0, min(width, x0)), max(0, min(width, x1))
            y0, y1 = max(0, min(height, y0)), max(0, min(height, y1))
            if x1 - x0 < 8 or y1 - y0 < 8:
                return None
            roi = arr[y0:y1:4, x0:x1:4, :3].reshape(-1, 3)
            if roi.size == 0:
                return None
            med = np.median(roi.astype(np.float32), axis=0)
            return [int(round(float(v))) for v in med]

        def _finalize_grid(out):
            """Cache only a verified active board (no Play/menu overlay)."""
            if out is None:
                return None
            # Two or more stacked normal-size buttons inside the detected
            # board mean the checkerboard is a dimmed menu backdrop, not an
            # active board (a single horizontal entity can resemble a button).
            try:
                if self._menu_overlay_fast(arr, out["bbox"]):
                    return None
            except (ControllerStopped, ControllerFinished):
                raise
            except Exception:
                pass
            ref = _roi_ref_rgb(out["bbox"])
            remembered = dict(out)
            remembered["shape"] = (height, width)
            if ref is not None:
                remembered["ref_rgb"] = ref
            self._last_board_grid = remembered
            self._grid_checked_at = time.monotonic()
            self._grid_checked_ok = True
            try:
                self.state["_airdrive_grid_cache"] = remembered
            except Exception:
                pass
            return out

        def _grid_result(rect, source, rgb=None):
            gx0, gy0, gx1, gy1 = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
            if gx1 <= gx0 or gy1 <= gy0:
                return None
            if (gx1 - gx0) * (gy1 - gy0) < min_area_px:
                return None
            try:
                g = vision_kit.detect_grid(
                    arr,
                    (gx0, gy0, gx1, gy1),
                    min_cell=min_cell,
                    max_cols=max_cols,
                    max_rows=max_rows,
                )
            except Exception:
                return None
            if not isinstance(g, dict):
                return None
            cols = int(g.get("cols") or 0)
            rows = int(g.get("rows") or 0)
            if cols < 2 or rows < 2:
                return None
            bx0 = int(g.get("x0", gx0))
            by0 = int(g.get("y0", gy0))
            bx1 = int(g.get("x1", gx1))
            by1 = int(g.get("y1", gy1))
            out = {
                "bbox": (bx0, by0, bx1, by1),
                "rect": (bx0, by0, bx1, by1),
                "x0": bx0,
                "y0": by0,
                "x1": bx1,
                "y1": by1,
                "width": int(bx1 - bx0),
                "height": int(by1 - by0),
                "cols": cols,
                "rows": rows,
                "cell_w": float(g.get("cell_w") or (bx1 - bx0) / max(1, cols)),
                "cell_h": float(g.get("cell_h") or (by1 - by0) / max(1, rows)),
                "confidence": float(g.get("confidence") or 0.0),
                "source": str(source),
            }
            if rgb is not None:
                try:
                    out["rgb"] = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
                except Exception:
                    pass
            return out

        sub = arr[ry0:ry1, rx0:rx1]
        tried: set[tuple[int, int, int, int]] = set()
        best: dict[str, Any] | None = None

        def _consider(rect, source, rgb=None):
            nonlocal best
            gx0, gy0, gx1, gy1 = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
            key = (gx0, gy0, gx1, gy1)
            if key in tried:
                return None
            tried.add(key)
            out = _grid_result(key, source, rgb=rgb)
            if out is None:
                return None
            if best is None or (
                float(out.get("confidence", 0.0)), int(out.get("width", 0)) * int(out.get("height", 0))
            ) > (
                float(best.get("confidence", 0.0)), int(best.get("width", 0)) * int(best.get("height", 0))
            ):
                best = out
            return out

        # 1) Largest uniform playfield in the search region. On an active
        # board this is usually the board itself; one detect_grid call is fast.
        try:
            pf = self.find_playfield(
                frame=sub,
                min_area_frac=min(0.03, max(0.002, min_area_frac)),
                max_edge_margin=0.03,
                min_fill=0.55,
                tol=35,
            )
        except Exception:
            pf = None
        if isinstance(pf, dict) and pf.get("bbox"):
            b = pf["bbox"]
            out = _consider(
                (int(b[0]) + rx0, int(b[1]) + ry0, int(b[2]) + rx0, int(b[3]) + ry0),
                "playfield",
                rgb=pf.get("rgb"),
            )
            if out is not None and float(out.get("confidence", 0.0)) >= 0.5:
                fin = _finalize_grid(out)
                if fin is not None:
                    return fin

        # 2) Direct grid detection on the requested region.
        out = _consider((rx0, ry0, rx1, ry1), "region")
        if out is not None and float(out.get("confidence", 0.0)) >= 0.5:
            fin = _finalize_grid(out)
            if fin is not None:
                return fin

        # 3) Dominant rectangular color components inside the region (catches
        # an inner checkerboard/tile board surrounded by a header/margin).
        try:
            top = vision_kit.top_colors(sub, count=8, quantize=16)
        except Exception:
            top = []
        colors: list[tuple[int, int, int]] = []
        for entry in top or ():
            try:
                rgb_raw = entry[0] if isinstance(entry, (list, tuple)) else entry.get("rgb")
                rgb = (int(rgb_raw[0]), int(rgb_raw[1]), int(rgb_raw[2]))
                frac = float(entry[1]) if isinstance(entry, (list, tuple)) else float(entry.get("fraction") or 0.0)
            except Exception:
                continue
            if frac <= 0.001:
                continue
            if any(max(abs(rgb[i] - c[i]) for i in range(3)) <= 28 for c in colors):
                continue
            colors.append(rgb)
            if len(colors) >= 6:
                break
        region_area = max(1, (rx1 - rx0) * (ry1 - ry0))
        comp_min = max(200, int(min(min_area_px * 0.5, region_area * 0.02)))
        for rgb in colors:
            try:
                mask = vision_kit.rgb_mask(sub, rgb, tol=35)
                comps = vision_kit.connected_components(
                    mask, min_area=comp_min, max_components=4
                )
            except Exception:
                continue
            for comp in comps or ():
                try:
                    bx0, by0, bx1, by1 = (int(v) for v in comp["bbox"])
                    area = float(comp.get("area", 0) or 0)
                except Exception:
                    continue
                if bx1 <= bx0 or by1 <= by0:
                    continue
                bw, bh = bx1 - bx0, by1 - by0
                bbox_area = float(bw * bh)
                if bbox_area <= 0.0 or area < min_area_px:
                    continue
                fill = area / bbox_area
                if fill < 0.55 or bw < 2 * min_cell or bh < 2 * min_cell:
                    continue
                out = _consider((bx0 + rx0, by0 + ry0, bx1 + rx0, by1 + ry0), "component", rgb=rgb)
                if out is not None and float(out.get("confidence", 0.0)) >= 0.5:
                    fin = _finalize_grid(out)
                    if fin is not None:
                        return fin
        return _finalize_grid(best)

    def _validate_cached_grid(
        self,
        frame,
        cache: dict[str, Any],
        now: float,
        *,
        min_cell: float = 8.0,
        max_cols: int = 64,
        max_rows: int = 64,
    ) -> bool:
        """Fast validation of the cached board rect (~5-10ms).

        Validates at half resolution when possible: exact grid columns/rows
        must still match.  Menus/overlays dim or cover the grid and fail fast.
        """
        try:
            import numpy as np
            from PIL import Image

            from . import vision_kit

            arr = np.asarray(frame)[:, :, :3]
            x0, y0, x1, y1 = (int(v) for v in cache["bbox"])
            h, w = arr.shape[:2]
            x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
            y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
            if x1 - x0 < 24 or y1 - y0 < 24:
                return False
            roi = arr[y0:y1, x0:x1]
            ref = cache.get("ref_rgb")
            if not isinstance(ref, (list, tuple)) or len(ref) != 3:
                return False
            try:
                sample = roi[::4, ::4, :3].reshape(-1, 3).astype(np.float32)
                if sample.size == 0:
                    return False
                cur = np.median(sample, axis=0)
                if float(np.mean(np.abs(cur - np.asarray(ref, dtype=np.float32)))) > 28.0:
                    return False
            except Exception:
                return False
            target_w = max(16, int(roi.shape[1] * 0.5))
            target_h = max(16, int(roi.shape[0] * 0.5))
            if roi.shape[1] >= 80 and roi.shape[0] >= 80:
                scaled = np.asarray(
                    Image.fromarray(roi, "RGB").resize(
                        (target_w, target_h), Image.Resampling.BILINEAR
                    )
                )
                g = vision_kit.detect_grid(
                    scaled,
                    (0, 0, target_w, target_h),
                    min_cell=max(4.0, float(min_cell) * 0.5),
                    max_cols=max_cols,
                    max_rows=max_rows,
                )
            else:
                g = vision_kit.detect_grid(
                    roi,
                    (0, 0, roi.shape[1], roi.shape[0]),
                    min_cell=min_cell,
                    max_cols=max_cols,
                    max_rows=max_rows,
                )
            return bool(
                isinstance(g, dict)
                and int(g.get("cols") or 0) == int(cache.get("cols") or 0)
                and int(g.get("rows") or 0) == int(cache.get("rows") or 0)
            )
        except Exception:
            return False

    def find_buttons(
        self,
        frame=None,
        region=None,
        min_width: int = 24,
        min_height: int = 14,
        min_fill: float = 0.6,
        tol: int = 35,
        limit: int = 12,
    ):
        """Find rectangular button/card-like colored components in a region.

        Generic visual fallback for menus when OCR is unavailable or the UI is
        non-Latin/stylized.  Uses ``top_colors`` + ``rgb_mask`` +
        ``connected_components``; keeps filled, wide rectangle candidates and
        rejects full-page panels/boards.  Returns plain JSON-safe dicts
        (largest first) with ``bbox``/``rect``/``center``/``width``/``height``
        and ``x``/``y``/``w``/``h``/``area``/``fill``/``rgb``; never game rules.
        """
        if frame is None:
            frame = self.grab()
        import numpy as np

        from . import vision_kit

        try:
            arr = np.asarray(frame)
        except Exception:
            return []
        if arr.ndim != 3 or arr.shape[2] < 3:
            return []
        arr = arr[:, :, :3]
        height, width = int(arr.shape[0]), int(arr.shape[1])
        if width <= 0 or height <= 0:
            return []
        try:
            min_width = max(4, int(min_width))
            min_height = max(4, int(min_height))
            limit = max(1, min(64, int(limit)))
            min_fill = max(0.0, min(1.0, float(min_fill)))
            tol = max(0, min(255, int(tol)))
        except (TypeError, ValueError):
            return []
        if region is None:
            rx0, ry0, rx1, ry1 = 0, 0, width, height
        else:
            rx0, ry0, rx1, ry1 = vision_kit._clip_region((height, width), region)
        if rx1 - rx0 < min_width or ry1 - ry0 < min_height:
            return []
        sub = arr[ry0:ry1, rx0:rx1]
        frame_area = float(width * height)
        max_area = frame_area * 0.08
        try:
            top = vision_kit.top_colors(sub, count=32, quantize=16)
        except Exception:
            top = []
        colors: list[tuple[int, int, int]] = []
        for entry in top or ():
            try:
                rgb_raw = entry[0] if isinstance(entry, (list, tuple)) else entry.get("rgb")
                rgb = (int(rgb_raw[0]), int(rgb_raw[1]), int(rgb_raw[2]))
                frac = float(entry[1]) if isinstance(entry, (list, tuple)) else float(entry.get("fraction") or 0.0)
            except Exception:
                continue
            if frac <= 0.0005:
                continue
            # Ignore near-black/near-gray page backgrounds; keep saturated
            # buttons/cards and bright white UI pills.
            if max(rgb) - min(rgb) < 22 and max(rgb) < 200:
                continue
            if any(max(abs(rgb[i] - c[i]) for i in range(3)) <= 28 for c in colors):
                continue
            colors.append(rgb)
            if len(colors) >= 10:
                break
        found: list[dict[str, Any]] = []
        seen: set[tuple[int, int, int, int]] = set()
        min_area = max(160, int(min_width * min_height))
        for rgb in colors:
            try:
                mask = vision_kit.rgb_mask(sub, rgb, tol=tol)
                comps = vision_kit.connected_components(
                    mask, min_area=min_area, max_components=16
                )
            except Exception:
                continue
            for comp in comps or ():
                try:
                    bx0, by0, bx1, by1 = (int(v) for v in comp["bbox"])
                    area = float(comp.get("area", 0) or 0)
                except Exception:
                    continue
                if bx1 <= bx0 or by1 <= by0:
                    continue
                w, h = bx1 - bx0, by1 - by0
                if w < min_width or h < min_height:
                    continue
                aspect = float(w) / float(max(1, h))
                if aspect < 1.05 or aspect > 12.0:
                    continue
                bbox_area = float(w * h)
                fill = area / bbox_area if bbox_area > 0 else 0.0
                if fill < min_fill or area > max_area:
                    continue
                gx0, gy0, gx1, gy1 = bx0 + rx0, by0 + ry0, bx1 + rx0, by1 + ry0
                key = (gx0, gy0, gx1, gy1)
                if key in seen:
                    continue
                seen.add(key)
                # Buttons normally carry a label/icon, so 1-fill is a cheap
                # "has content" proxy.  A uniform rectangle above the real
                # menu (e.g. a game preview strip) can otherwise outrank the
                # Play button under top-to-bottom ordering.
                detail = max(0.0, 1.0 - float(fill))
                found.append(
                    {
                        "bbox": key,
                        "rect": key,
                        "x0": gx0,
                        "y0": gy0,
                        "x1": gx1,
                        "y1": gy1,
                        "x": gx0,
                        "y": gy0,
                        "w": w,
                        "h": h,
                        "width": w,
                        "height": h,
                        "center": ((gx0 + gx1) / 2.0, (gy0 + gy1) / 2.0),
                        "cx": (gx0 + gx1) / 2.0,
                        "cy": (gy0 + gy1) / 2.0,
                        "area": int(round(area)),
                        "fill": float(fill),
                        "detail": float(detail),
                        "rgb": rgb,
                    }
                )
        # Wide labeled buttons (content >=1% of bbox) rank ahead of small
        # icons and uniform rectangles (e.g. preview strips); when labeled
        # wide buttons exist, drop uniform rectangles entirely so callers
        # cannot click a large decorative preview strip instead of Play.
        labeled_wide = [
            item
            for item in found
            if float(item.get("detail", 0.0)) >= 0.01 and int(item["width"]) >= 120
        ]
        if labeled_wide:
            found = [item for item in found if float(item.get("detail", 0.0)) >= 0.01]
        found.sort(
            key=lambda item: (
                0
                if float(item.get("detail", 0.0)) >= 0.01
                and int(item["width"]) >= 120
                else (1 if float(item.get("detail", 0.0)) >= 0.01 else 2),
                int(item["y0"]),
                -int(item["area"]),
                int(item["x0"]),
            )
        )
        return found[:limit]

    def start_game(
        self,
        frame=None,
        region=None,
        labels: tuple[str, ...] | list[str] | None = None,
    ):
        """Click the primary Play/Start control on a menu (generic).

        Tries localized OCR labels first (Play/Start/Играть/Начать/Continue
        etc.), then the topmost wide labeled visual button from
        :meth:`find_buttons`.  Uses the largest uniform playfield as a region
        when ``region`` is omitted so browser chrome/taskbar are excluded.
        Returns ``{"clicked": bool, "method": "ocr"|"button"|None, ...}``.
        Never calls ``finish``; the caller verifies the active board after a
        short wait and may press one movement/Enter/Space key if still on a
        splash screen.
        """
        if frame is None:
            frame = self.grab()
        import numpy as np

        try:
            arr = np.asarray(frame)
        except Exception:
            return {"clicked": False, "method": None}
        if arr.ndim != 3 or arr.shape[2] < 3:
            return {"clicked": False, "method": None}
        arr = arr[:, :, :3]
        height, width = int(arr.shape[0]), int(arr.shape[1])
        if region is None:
            try:
                pf = self.find_playfield(frame=arr)
            except Exception:
                pf = None
            if isinstance(pf, dict) and pf.get("bbox"):
                region = tuple(pf["bbox"])
        if labels is None:
            labels = (
                "Play",
                "Play Again",
                "Start",
                "Start Game",
                "Continue",
                "Resume",
                "Играть",
                "Играть снова",
                "Начать",
                "Начать игру",
                "Продолжить",
            )
        try:
            g0 = self.find_board_grid(arr)
        except (ControllerStopped, ControllerFinished):
            raise
        except Exception:
            g0 = None
        if isinstance(g0, dict):
            return {
                "clicked": False,
                "method": "active",
                "active": True,
                "bbox": g0.get("bbox"),
            }
        # Fast visual path first (~0.1-0.2s): labeled wide buttons are
        # already ranked topmost-primary and uniform preview strips are
        # filtered out.  OCR is a fallback because a controller-worker OCR
        # call can take seconds/be unavailable.
        pick = self._primary_play_button(arr, region=region)
        if not isinstance(pick, dict) and region is not None:
            pick = self._primary_play_button(arr)
        if isinstance(pick, dict):
            try:
                cx, cy = pick.get("center", (0.0, 0.0))
                cx, cy = float(cx), float(cy)
            except Exception:
                pick = None
            if isinstance(pick, dict):
                self.click(cx, cy)
                self._grid_checked_at = None
                return {
                    "clicked": True,
                    "method": "button",
                    "text": "",
                    "cx": cx,
                    "cy": cy,
                    "bbox": pick.get("bbox"),
                }
        clean_labels = []
        for label in labels or ():
            text = str(label or "").strip()
            if text and text not in clean_labels:
                clean_labels.append(text)
        for label in clean_labels:
            try:
                match = self.find_text(
                    label, frame=arr, region=region, scale=1.25
                )
            except (ControllerStopped, ControllerFinished):
                raise
            except Exception:
                match = None
            if isinstance(match, dict):
                cx = float(match.get("cx", 0.0))
                cy = float(match.get("cy", 0.0))
                self.click(cx, cy)
                self._grid_checked_at = None
                return {
                    "clicked": True,
                    "method": "ocr",
                    "text": str(match.get("text") or label),
                    "cx": cx,
                    "cy": cy,
                }
        return {"clicked": False, "method": None}

    def find_text(self, text, frame=None, region=None, near=None, scale: float = 1.0):
        """Find one unambiguous OCR label; return a match dict or ``None``.

        Uses the same full-frame pixel coordinates as :meth:`ocr`.  The
        returned dict has ``text, x, y, w, h, cx, cy, number, badge_x,
        badge_y``.  Duplicate/ambiguous labels return ``None`` unless
        ``near=(x, y)`` narrows them to one.
        """
        try:
            import numpy as np

            from . import ocr as ocr_mod

            target = str(text or "").strip()
            if not target:
                return None
            if frame is None:
                frame = self.grab()
            arr = np.asarray(frame)
            if arr.ndim != 3 or arr.shape[2] < 3:
                return None
            lines = self.ocr(frame=arr[:, :, :3], region=region, scale=scale)
            if not lines:
                return None
            ocr_lines: list[Any] = []
            for li, line in enumerate(lines):
                words = []
                for word in line.get("words", ()) or ():
                    try:
                        words.append(
                            ocr_mod.OcrWord(
                                text=str(word.get("text", "")),
                                x=float(word.get("x", 0.0)),
                                y=float(word.get("y", 0.0)),
                                w=float(word.get("w", 0.0)),
                                h=float(word.get("h", 0.0)),
                                line=int(word.get("line", li) or 0),
                                last=bool(word.get("last", False)),
                            )
                        )
                    except Exception:
                        continue
                if words:
                    ocr_lines.append(ocr_mod.OcrLine(tuple(words)))
            if not ocr_lines:
                return None
            result = ocr_mod.OcrResult(
                lines=tuple(ocr_lines),
                width=int(arr.shape[1]),
                height=int(arr.shape[0]),
            )
            near_xy = None
            if near is not None:
                try:
                    near_xy = (float(near[0]), float(near[1]))
                except Exception:
                    return None
            found = ocr_mod.find_label(result, target, near=near_xy)
            if found is None:
                return None
            return {
                "text": str(found.text),
                "x": float(found.x),
                "y": float(found.y),
                "w": float(found.w),
                "h": float(found.h),
                "cx": float(found.x + found.w / 2.0),
                "cy": float(found.y + found.h / 2.0),
                "number": int(getattr(found, "number", 0) or 0),
                "badge_x": float(getattr(found, "badge_x", 0.0) or 0.0),
                "badge_y": float(getattr(found, "badge_y", 0.0) or 0.0),
            }
        except (ControllerStopped, ControllerFinished):
            raise
        except Exception:
            return None

    def _fuzzy_text_match(
        self, text, *, region=None, scale: float = 1.0
    ) -> dict[str, Any] | None:
        """Case-insensitive whole-word fuzzy match for ``click_text(exact=False)``.

        Safety/matching rules (single-line first, then split same-row labels):

        * Normalized targets shorter than 2 characters are rejected: single
          letters/digits like ``"1"`` must use ``exact=True``. A lone glyph is
          too ambiguous and can hit Windows taskbar/notification icons.
        * Single-line matches require the target as a whole-word sequence
          inside the OCR line (not an arbitrary mid-word substring, e.g.
          ``"7"`` will not match ``"17"``/"Display").
        * If no single line matches, tokens (line words, or the line text when
          it has no word list) matching the target tokens in order are merged
          when they sit on the same horizontal band, increase left-to-right,
          and are separated by a small gap (<= max(80px, 2*line height)).
        * Ambiguous single-line or merged matches return ``None``.

        The bottom taskbar area is intentionally not blanket-ignored because
        desktop-control tasks may legitimately target taskbar controls; the
        2-character + whole-word + ambiguity rules are the guard.
        """
        target = str(text or "").strip()
        if not target:
            return None
        from . import ocr as ocr_mod

        norm_target = ocr_mod.norm_label(target)
        if len(norm_target) < 2:
            return None
        target_tokens = norm_target.split()
        lines = self.ocr(region=region, scale=scale)
        exact: list[dict[str, Any]] = []
        partial: list[dict[str, Any]] = []
        tokens: list[dict[str, Any]] = []

        def add_token(
            raw_text: str,
            x: float,
            y: float,
            w: float,
            h: float,
            order: int,
        ) -> None:
            norm = ocr_mod.norm_label(raw_text)
            if not norm or w <= 0.0 or h <= 0.0:
                return
            tokens.append(
                {
                    "text": str(raw_text),
                    "norm": norm,
                    "x": float(x),
                    "y": float(y),
                    "w": float(w),
                    "h": float(h),
                    "cx": float(x + w / 2.0),
                    "cy": float(y + h / 2.0),
                    "order": int(order),
                }
            )

        for line_index, line in enumerate(lines or ()):
            if not isinstance(line, dict):
                continue
            line_text = str(line.get("text") or "")
            norm_line = ocr_mod.norm_label(line_text)
            words = line.get("words")
            if isinstance(words, (list, tuple)) and words:
                for word_index, word in enumerate(words):
                    if not isinstance(word, dict):
                        continue
                    try:
                        wx = float(word.get("x", 0.0))
                        wy = float(word.get("y", 0.0))
                        ww = float(word.get("w", 0.0))
                        wh = float(word.get("h", 0.0))
                    except (TypeError, ValueError):
                        continue
                    add_token(
                        str(word.get("text") or ""),
                        wx,
                        wy,
                        ww,
                        wh,
                        line_index * 1000 + word_index,
                    )
            elif norm_line and " " not in norm_line:
                try:
                    wx = float(line.get("x", 0.0))
                    wy = float(line.get("y", 0.0))
                    ww = float(line.get("w", 0.0))
                    wh = float(line.get("h", 0.0))
                except (TypeError, ValueError):
                    continue
                add_token(line_text, wx, wy, ww, wh, line_index * 1000)
            if not norm_line:
                continue
            matched = norm_line == norm_target or (
                f" {norm_target} " in f" {norm_line} "
            )
            if not matched:
                continue
            try:
                x = float(line.get("x", 0.0))
                y = float(line.get("y", 0.0))
                w = float(line.get("w", 0.0))
                h = float(line.get("h", 0.0))
                cx = float(line.get("cx", x + w / 2.0))
                cy = float(line.get("cy", y + h / 2.0))
            except (TypeError, ValueError):
                continue
            entry = {
                "text": line_text,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "cx": cx,
                "cy": cy,
                "number": 0,
                "badge_x": 0.0,
                "badge_y": 0.0,
            }
            if norm_line == norm_target:
                exact.append(entry)
            else:
                partial.append(entry)

        if len(exact) == 1:
            return exact[0]
        if len(partial) == 1 and not exact:
            return partial[0]
        if exact or partial:
            # There was at least one single-line match but it was ambiguous.
            return None

        # Split-label fallback: multi-token target assembled from same-row
        # OCR tokens (e.g. "ONE PLAYER" split into "ONE" + "PLAYER").
        if len(target_tokens) < 2:
            return None
        candidates: list[list[dict[str, Any]]] = []

        def band_ok(seq: list[dict[str, Any]]) -> bool:
            max_h = max((t["h"] for t in seq), default=0.0)
            cys = [t["cy"] for t in seq]
            return (max(cys) - min(cys)) <= (0.75 * max_h) + 1e-9

        def extend(seq: list[dict[str, Any]], next_index: int) -> None:
            if next_index >= len(target_tokens):
                candidates.append(list(seq))
                return
            last = seq[-1]
            want = target_tokens[next_index]
            for token in tokens:
                if token is last or token["norm"] != want:
                    continue
                if token["cx"] <= last["cx"] or token["x"] < last["x"]:
                    continue
                gap = token["x"] - (last["x"] + last["w"])
                max_gap = max(80.0, 2.0 * max(last["h"], token["h"]))
                if gap > max_gap:
                    continue
                next_seq = seq + [token]
                if not band_ok(next_seq):
                    continue
                extend(next_seq, next_index + 1)

        for token in tokens:
            if token["norm"] == target_tokens[0]:
                extend([token], 1)

        if not candidates:
            return None
        merged_by_bbox: dict[tuple[int, int, int, int], dict[str, Any]] = {}
        for seq in candidates:
            x = min(t["x"] for t in seq)
            y = min(t["y"] for t in seq)
            x2 = max(t["x"] + t["w"] for t in seq)
            y2 = max(t["y"] + t["h"] for t in seq)
            w = max(0.0, x2 - x)
            h = max(0.0, y2 - y)
            if w <= 0.0 or h <= 0.0:
                continue
            key = (int(round(x)), int(round(y)), int(round(w)), int(round(h)))
            if key in merged_by_bbox:
                continue
            merged_by_bbox[key] = {
                "text": " ".join(t["text"] for t in seq),
                "x": float(x),
                "y": float(y),
                "w": float(w),
                "h": float(h),
                "cx": float(x + w / 2.0),
                "cy": float(y + h / 2.0),
                "number": 0,
                "badge_x": 0.0,
                "badge_y": 0.0,
            }
        if len(merged_by_bbox) != 1:
            return None
        return next(iter(merged_by_bbox.values()))

    def _find_text_match(
        self, text, *, region=None, scale: float = 1.0, exact: bool = True
    ) -> dict[str, Any] | None:
        if exact:
            return self.find_text(text, region=region, scale=scale)
        return self._fuzzy_text_match(text, region=region, scale=scale)

    def click_text(
        self,
        text,
        exact: bool = True,
        region=None,
        scale: float = 1.0,
        button: str = "left",
    ):
        """Click the center of a visible OCR label; return a dict or ``None``.

        With ``exact=True`` matching first uses :meth:`find_text` label
        semantics; if that finds nothing and the normalized target is at least
        2 characters, it falls back to the same safe unique whole-word
        partial/split-row merge as ``exact=False`` (so ``"ONE PLAYER"`` can
        match an OCR line like ``"1 ONE PLAYER"`` uniquely). Single-character
        targets remain exact-only.  ``exact=False`` allows the case-insensitive
        whole-word match directly.  Returns ``{"clicked": True, "text", "x",
        "y", "cx", "cy"}`` after clicking, or ``None`` when no match is visible.
        Honors stop/time, own-window and target-window guards before clicking.
        """
        self.check_stop()
        if exact:
            match = self.find_text(text, region=region, scale=scale)
            if match is None:
                match = self._fuzzy_text_match(text, region=region, scale=scale)
        else:
            match = self._fuzzy_text_match(text, region=region, scale=scale)
        if match is None:
            return None
        self.check_stop()
        cx = float(match.get("cx", 0.0))
        cy = float(match.get("cy", 0.0))
        self.click(cx, cy, button=button)
        return {
            "clicked": True,
            "text": str(match.get("text") or text),
            "x": float(match.get("x", 0.0)),
            "y": float(match.get("y", 0.0)),
            "cx": cx,
            "cy": cy,
        }

    def wait_for_text(
        self,
        text,
        timeout_ms: float = 3000,
        region=None,
        poll_ms: float = 150,
        exact: bool = True,
    ):
        """Poll OCR until ``text`` appears; return its match dict or ``None``.

        Uses strict :meth:`find_text` semantics when ``exact=True`` (unlike
        :meth:`click_text`, ``wait_for_text`` does not add the fuzzy fallback),
        or the case-insensitive whole-word/split-row match when
        ``exact=False``.  Stop/time and target-window guards stay active while
        waiting.
        """
        self.check_stop()
        try:
            timeout = float(timeout_ms)
        except (TypeError, ValueError):
            raise ValueError("timeout_ms must be a number") from None
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout_ms must be >= 0")
        try:
            poll = float(poll_ms)
        except (TypeError, ValueError):
            raise ValueError("poll_ms must be a number") from None
        if not math.isfinite(poll) or poll <= 0:
            raise ValueError("poll_ms must be > 0")
        deadline = time.monotonic() + timeout / 1000.0
        while True:
            match = self._find_text_match(text, region=region, exact=exact)
            if match is not None:
                return match
            self.check_stop()
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None
            wait_ms = min(poll, max(1.0, remaining * 1000.0))
            self.sleep(wait_ms)

    def game_grid_chase(
        self,
        player_rgb=(70, 120, 235),
        target_rgb=(225, 65, 35),
        target: int = 20,
        timeout_s: float = 170.0,
        debug: bool = False,
    ):
        """Run the generic grid-chase controller (moving body eats targets).

        Uses only live pixels and ordinary keyboard input: color masks give
        board occupancy, sprite eyes + body endpoints give the head, and
        two-step direction queueing handles input latency.  Adapt the colors
        and target count for the observed grid-chase game.
        """
        from .game_templates import run_grid_chase

        return run_grid_chase(
            self,
            player_rgb=player_rgb,
            target_rgb=target_rgb,
            target=target,
            timeout_s=timeout_s,
            debug=debug,
        )

    def describe_scene(self, frame=None, max_colors: int = 12):
        """Plain scene summary: dominant colors with their largest blobs.

        Returns a list of plain dicts ``{"rgb", "fraction", "blobs"}`` where
        each blob is ``{"area", "bbox", "center"}`` in full-frame pixels.
        Uses :func:`vision_kit.describe_scene` with ``max_colors`` entries.
        """
        if frame is None:
            frame = self.grab()
        from . import vision_kit

        scene = vision_kit.describe_scene(frame, max_colors=int(max_colors))
        out: list[dict[str, Any]] = []
        for entry in scene or ():
            rgb = tuple(int(v) for v in entry.get("rgb", (0, 0, 0)))
            blobs = []
            for blob in entry.get("blobs", ()) or ():
                center = tuple(float(v) for v in blob.get("center", (0.0, 0.0)))
                bbox = tuple(int(v) for v in blob.get("bbox", (0, 0, 0, 0)))
                blobs.append(
                    {
                        "area": int(blob.get("area", 0)),
                        "bbox": bbox,
                        "center": center,
                    }
                )
            out.append(
                {
                    "rgb": rgb,
                    "fraction": float(entry.get("fraction", 0.0)),
                    "blobs": blobs,
                }
            )
        return out

    def sample_cells(self, frame, rect, cols: int, rows: int, inset: float = 0.3):
        """Median RGB per grid cell as plain nested lists ``rows x cols x 3``.

        ``rect=(x0, y0, x1, y1)`` is split into ``cols`` x ``rows`` cells; each
        cell trims ``inset`` (0..0.5) of its width/height from every side
        before taking the per-channel median, avoiding borders and glyphs.
        """
        if frame is None:
            frame = self.grab()
        from . import vision_kit

        grid = vision_kit.cell_colors(frame, rect, cols, rows, inset=inset)
        return grid.tolist()

    def frame_info(self) -> dict[str, Any]:
        """Info about the last shared-memory frame: width, height, seq, age_ms.

        ``width``/``height`` are the configured frame pixels.  ``seq`` and
        ``age_ms`` describe the newest shared frame observed (``None`` when no
        shared frame is available).
        """
        seq = self._frame_info_seq
        age_ms = None
        if seq is not None and self._frame_info_at is not None:
            try:
                age_ms = round(
                    max(0.0, (float(self._clock()) - float(self._frame_info_at)) * 1000.0),
                    1,
                )
            except Exception:
                age_ms = None
        capture_age_ms = None
        if seq is not None and self._frame_info_capture_ts:
            try:
                capture_age_ms = round(
                    max(0.0, (time.time() - float(self._frame_info_capture_ts)) * 1000.0),
                    1,
                )
            except Exception:
                capture_age_ms = None
        return {
            "width": int(self.frame_width),
            "height": int(self.frame_height),
            "seq": int(seq) if seq is not None else None,
            "age_ms": age_ms,
            "capture_age_ms": capture_age_ms,
        }

    # --------------------------------------------------------------- reporting
    def log(self, *args: Any) -> None:
        text = " ".join(str(a) for a in args)
        if len(text) > MAX_LOG_CHARS:
            text = text[: MAX_LOG_CHARS - 1] + "…"
        self.logs.append(text)
        if len(self.logs) > MAX_LOGS:
            del self.logs[: MAX_LOGS // 2]
        if self._event_cb is not None:
            try:
                self._event_cb({"type": "log", "line": text, "elapsed_s": round(self.elapsed_s, 2)})
            except Exception:
                pass
            return
        try:
            print(text, flush=True)
        except Exception:
            pass

    def checkpoint(self, tag: Any, payload: Any = None, wake: bool = False) -> dict[str, Any]:
        """Store a bounded JSON-safe milestone in ``api._checkpoints`` and log it.

        ``tag`` must be a short non-empty string; ``payload`` is sanitized and
        capped. When ``wake=True`` the controller finishes cleanly with a
        summary containing the tag/payload so the model can inspect progress.
        """
        if not isinstance(tag, str):
            raise ValueError("checkpoint tag must be a string")
        clean_tag = " ".join(tag.split())
        if not clean_tag:
            raise ValueError("checkpoint tag must not be empty")
        if len(clean_tag) > MAX_CHECKPOINT_TAG_CHARS:
            raise ValueError(
                f"checkpoint tag is too long (max {MAX_CHECKPOINT_TAG_CHARS} chars)"
            )
        clean_payload = _checkpoint_payload(payload)
        entry = {
            "t": round(float(self.elapsed_s), 2),
            "tag": clean_tag,
            "payload": clean_payload,
        }
        self._checkpoints.append(entry)
        while len(self._checkpoints) > MAX_CHECKPOINTS or (
            self._checkpoints and _json_size(self._checkpoints) > MAX_CHECKPOINT_BYTES
        ):
            self._checkpoints.pop(0)
        summary = f"checkpoint {clean_tag}"
        if clean_payload is not None:
            try:
                encoded = json.dumps(
                    clean_payload,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            except Exception:
                encoded = str(clean_payload)
            summary += f": {encoded[:300]}"
        self.log(summary)
        if wake:
            self.finish(summary[:1_000])
        return entry

    def finish(self, message: str = "", success: bool = False) -> None:
        """Stop the controller with a summary.

        Pass ``success=True`` (optionally positionally: ``api.finish("won",
        True)``) only when the controller verified the requested goal from
        live screen state; that lets the planner end the task immediately.
        """
        if not isinstance(success, bool):
            raise ValueError("finish success must be a boolean")
        self.result_success = success
        self.finished_message = str(message or "")[:2_000]
        self._release_all_input()
        raise ControllerFinished(self.finished_message)

    def read_screen(self):
        """Alias for grab(): returns the latest frame immediately (no wait)."""
        return self.grab()

    def progress(self, note: Any = "") -> None:
        """Emit a lightweight progress line (useful for long look/waits)."""
        self.log(note if str(note).strip() else f"progress {self.elapsed_s:.1f}s")


def _snapshot_value(value: Any, depth: int = 0) -> Any:
    """Convert one state value into a small JSON-safe plain Python value."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, str):
        return value if len(value) <= 200 else value[:197] + "..."
    if depth < 2:
        if isinstance(value, (list, tuple)):
            return [_snapshot_value(v, depth + 1) for v in list(value)[:8]]
        if isinstance(value, dict):
            out: dict[str, Any] = {}
            for k, v in list(value.items())[:8]:
                out[str(k)[:64]] = _snapshot_value(v, depth + 1)
            return out
    try:
        text = repr(value)
    except Exception:
        text = f"<{type(value).__name__}>"
    return text if len(text) <= 200 else text[:197] + "..."


def _state_snapshot(
    state: Any,
    *,
    max_keys: int = STATE_SNAPSHOT_MAX_KEYS,
    max_bytes: int = STATE_SNAPSHOT_MAX_BYTES,
) -> dict[str, Any]:
    """Bounded JSON-safe view of controller state for model-facing reports."""
    out: dict[str, Any] = {}
    if not isinstance(state, dict):
        return out
    for key, value in list(state.items())[: max(0, int(max_keys))]:
        name = str(key)[:80]
        if not name:
            name = "key"
        out[name] = _snapshot_value(value)

    def _size(obj: Any) -> int:
        try:
            data = json.dumps(
                obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
            return len(data.encode("utf-8"))
        except Exception:
            return int(max_bytes) + 1

    while out and _size(out) > int(max_bytes):
        last_key = next(reversed(out))
        last_val = out[last_key]
        if isinstance(last_val, str) and len(last_val) > 8:
            excess = max(1, _size(out) - int(max_bytes))
            new_len = max(8, len(last_val) - excess - 4)
            if new_len >= len(last_val):
                new_len = len(last_val) // 2
            out[last_key] = last_val[:new_len]
            continue
        out.pop(last_key)
    return out


def _json_size(obj: Any) -> int:
    try:
        data = json.dumps(
            obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        return len(data.encode("utf-8"))
    except Exception:
        return 0


def _checkpoint_payload(payload: Any) -> Any:
    """Return a small JSON-safe copy of a checkpoint payload."""
    if payload is None:
        return None
    limit = 2048
    try:
        clean = _snapshot_value(payload)
    except Exception:
        clean = None
    try:
        json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except Exception:
        clean = _snapshot_value(str(clean))
    if _json_size({"payload": clean}) > limit:
        if isinstance(clean, dict):
            trimmed: dict[str, Any] = {}
            for key, value in clean.items():
                trial = dict(trimmed)
                trial[str(key)] = value
                if _json_size({"payload": trial}) > limit:
                    break
                trimmed = trial
            clean = trimmed or None
        elif isinstance(clean, list):
            trimmed_list: list[Any] = []
            for value in clean:
                trial_list = trimmed_list + [value]
                if _json_size({"payload": trial_list}) > limit:
                    break
                trimmed_list = trial_list
            clean = trimmed_list or None
        else:
            text = str(clean)
            clean = text[:200]
    return clean


def _checkpoint_snapshot(checkpoints: Any) -> list[dict[str, Any]]:
    """Copy recent checkpoint entries into a bounded result-safe list."""
    out: list[dict[str, Any]] = []
    if not isinstance(checkpoints, (list, tuple)):
        return out
    for entry in list(checkpoints)[-MAX_CHECKPOINTS:]:
        if isinstance(entry, dict):
            out.append(entry)
    while len(out) > 1 and _json_size(out) > MAX_CHECKPOINT_BYTES:
        out.pop(0)
    return out


def _controller_env() -> dict[str, str]:
    """Minimal child environment with no API keys or provider secrets."""
    keep = (
        "SYSTEMROOT",
        "WINDIR",
        "SYSTEMDRIVE",
        "PATH",
        "PATHEXT",
        "COMSPEC",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "ALLUSERSPROFILE",
        "PUBLIC",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "COMMONPROGRAMFILES",
        "COMMONPROGRAMFILES(X86)",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "OS",
        "USERNAME",
        "USERDOMAIN",
        "COMPUTERNAME",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TMPDIR",
        "TZ",
        "LANG",
        "LANGUAGE",
        "XDG_RUNTIME_DIR",
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "PYTHONUTF8",
        "PYTHONIOENCODING",
    )
    env = {k: os.environ[k] for k in keep if k in os.environ}
    repo_root = str(Path(__file__).resolve().parent.parent)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = repo_root + (os.pathsep + existing if existing else "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _read_result(result_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(result_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _hidden_process_options() -> dict[str, Any]:
    """Keep controller subprocesses completely windowless on Windows.

    ``python.exe`` is used so redirected stdin/stdout pipes are reliable in
    pythonw-launched AirDrive builds. Without CREATE_NO_WINDOW each call opens
    a visible console, steals focus from the target app and covers the screen
    (the controller's own ``api.grab()`` then sees the console instead of the
    game/app). CREATE_NO_WINDOW prevents any console from being attached; the
    SW_HIDE startup hint covers wrappers that ignore it.
    """
    if sys.platform != "win32":
        return {}
    opts: dict[str, Any] = {
        "creationflags": int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)),
    }
    try:
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= int(getattr(subprocess, "STARTF_USESHOWWINDOW", 1))
        startup.wShowWindow = int(getattr(subprocess, "SW_HIDE", 0))
        opts["startupinfo"] = startup
    except Exception:
        pass
    return opts


def _python_exe() -> str:
    exe = sys.executable
    try:
        path = Path(exe)
        if path.name.lower() == "pythonw.exe":
            alt = path.with_name("python.exe")
            if alt.is_file():
                return str(alt)
    except Exception:
        pass
    return exe


async def run_controller_subprocess(
    code: str,
    config: dict[str, Any],
    *,
    timeout_s: float | None = None,
    script_path: Path | None = None,
    result_path: Path | None = None,
    stop_file: Path | None = None,
    progress_cb=None,
    cancel_event=None,
) -> dict[str, Any]:
    """Run validated controller source in an isolated subprocess.

    When ``config["worker_key"]`` is present, a persistent warm controller
    worker handles the call (and streams logs/progress via ``progress_cb``).
    Without it, a one-shot hidden process is used for standalone callers/tests.

    Returns a result dict with ok/status/error/result/logs/counts/stats/
    stdout/stderr/exit_code/duration_ms/timed_out. On cancellation the child
    is asked to stop and partial diagnostics are salvaged where possible.
    """
    import shutil
    import tempfile

    code = validate_controller_code(code)
    worker_key = str(config.get("worker_key") or "")
    if worker_key:
        return await _session_for(worker_key).run(
            code,
            config,
            timeout_s=timeout_s,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
    work = script_path.parent if script_path is not None else Path(tempfile.mkdtemp(prefix="airdrive-controller-"))
    owns_work = script_path is None
    work.mkdir(parents=True, exist_ok=True)
    script_file = script_path or (work / "controller.py")
    result_file = result_path or (work / "result.json")
    stop_marker = stop_file or (work / "stop")
    config_file = work / "config.json"
    script_file.write_text(code, encoding="utf-8")
    runtime_cfg = dict(config)
    runtime_cfg["stop_file"] = str(stop_marker)
    config_file.write_text(json.dumps(runtime_cfg), encoding="utf-8")
    try:
        stop_marker.unlink()
    except OSError:
        pass

    limit = float(timeout_s if timeout_s is not None else float(config.get("seconds", 20.0)) + 10.0)
    args = [
        _python_exe(),
        "-m",
        "airdrive.script_runner",
        "--script",
        str(script_file),
        "--config",
        str(config_file),
        "--result",
        str(result_file),
    ]
    started = time.monotonic()
    proc = None
    comm_task = None
    out = b""
    err = b""
    timed_out = False
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(Path(__file__).resolve().parent.parent),
            env=_controller_env(),
            **_hidden_process_options(),
        )
        comm_task = asyncio.create_task(proc.communicate())
        try:
            out, err = await asyncio.wait_for(asyncio.shield(comm_task), timeout=limit)
        except asyncio.TimeoutError:
            timed_out = True
            try:
                stop_marker.write_text("timeout", encoding="utf-8")
            except OSError:
                pass
            done, _ = await asyncio.wait({comm_task}, timeout=1.0)
            if done:
                try:
                    out, err = comm_task.result()
                except Exception:
                    out, err = b"", b""
            else:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
                except Exception:
                    pass
                try:
                    out, err = await asyncio.wait_for(comm_task, timeout=1.0)
                except Exception:
                    out, err = b"", b""
        except asyncio.CancelledError:
            try:
                stop_marker.write_text("cancelled", encoding="utf-8")
            except OSError:
                pass
            if comm_task is not None:
                done, _ = await asyncio.wait({comm_task}, timeout=0.8)
                if not done:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except Exception:
                pass
            raise
    finally:
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except Exception:
                pass
        if comm_task is not None and not comm_task.done():
            comm_task.cancel()
        duration_ms = round((time.monotonic() - started) * 1000.0, 1)
        data = _read_result(result_file)
        if owns_work:
            try:
                shutil.rmtree(work, ignore_errors=True)
            except Exception:
                pass
    exit_code = getattr(proc, "returncode", None)
    status = str(data.get("status") or "")
    if timed_out:
        status = "timeout"
    elif not status:
        status = "done" if exit_code == 0 else "error"
    ok = bool(data.get("ok")) if data else (exit_code == 0 and not timed_out)
    if timed_out:
        ok = False
    snap_raw = data.get("state_snapshot") if isinstance(data, dict) else None
    state_snapshot = dict(snap_raw) if isinstance(snap_raw, dict) else {}
    return {
        "ok": ok,
        "status": status,
        "result": str(data.get("result") or ""),
        "error": str(data.get("error") or ""),
        "logs": list(data.get("logs") or []),
        "counts": dict(data.get("counts") or {}),
        "stats": dict(data.get("stats") or {}),
        "input_events": list(data.get("input_events") or []),
        "state_keys": list(data.get("state_keys") or []),
        "state_snapshot": state_snapshot,
        "checkpoints": _checkpoint_snapshot(data.get("checkpoints")),
        "visible_text": _clean_visible_text(data.get("visible_text")),
        "target_lost": bool(data.get("target_lost")),
        "result_success": bool(
            ok
            and not timed_out
            and status == "finished"
            and data.get("result_success") is True
        ),
        "stdout": (out or b"").decode("utf-8", "replace"),
        "stderr": (err or b"").decode("utf-8", "replace"),
        "exit_code": exit_code,
        "duration_ms": float(data.get("duration_ms") or duration_ms),
        "timed_out": timed_out,
    }


class ControllerSession:
    """Persistent, warm controller worker on the Python side.

    Keeps one hidden ``airdrive.controller_worker`` process alive across
    controller calls so numpy/PIL/input/capture setup is paid once. Each run
    still executes in a fresh sandboxed namespace with the same AST/import
    allowlist. Streams logs/progress while running and can stop/cancel with
    salvage instead of losing all diagnostics.
    """

    IDLE_CLOSE_S = 90.0

    def __init__(self, key: str = "default", *, ready_timeout_s: float = 20.0) -> None:
        self.key = str(key or "default")
        self.ready_timeout_s = float(ready_timeout_s)
        self._last_used = time.monotonic()
        self._idle_task: asyncio.Task | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._ready = asyncio.Event()
        self._ready_info: dict[str, Any] = {}
        self._read_task: asyncio.Task | None = None
        self._err_task: asyncio.Task | None = None
        self._send_lock = asyncio.Lock()
        self._run_lock = asyncio.Lock()
        self._pending: dict[str, asyncio.Queue] = {}
        self._seq = 0
        self._stderr_tail: deque[str] = deque(maxlen=30)
        self.last_result: dict[str, Any] | None = None
        self._start_lock = asyncio.Lock()

    # ------------------------------------------------------------ process
    async def _start(self) -> None:
        async with self._start_lock:
            proc = self._proc
            if proc is not None and proc.returncode is None and self._ready.is_set():
                return
            await self._kill()
            self._ready = asyncio.Event()
            self._ready_info = {}
            self._stderr_tail.clear()
            args = [_python_exe(), "-m", "airdrive.controller_worker"]
            try:
                proc = await asyncio.create_subprocess_exec(
                    *args,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=str(Path(__file__).resolve().parent.parent),
                    env=_controller_env(),
                    limit=16 * 1024 * 1024,
                    **_hidden_process_options(),
                )
            except Exception as exc:
                raise RuntimeError(f"could not start controller worker: {type(exc).__name__}: {exc}") from None
            self._proc = proc
            self._read_task = asyncio.create_task(self._read_stdout(proc), name="controller-worker-stdout")
            self._err_task = asyncio.create_task(self._read_stderr(proc), name="controller-worker-stderr")
            try:
                await asyncio.wait_for(self._ready.wait(), timeout=self.ready_timeout_s)
            except asyncio.TimeoutError:
                tail = " | ".join(list(self._stderr_tail)[-4:])
                await self._kill()
                raise RuntimeError(
                    "controller worker startup timed out"
                    + (f" ({tail})" if tail else "")
                ) from None
            except Exception:
                await self._kill()
                raise
            if self._idle_task is None or self._idle_task.done():
                try:
                    self._idle_task = asyncio.create_task(
                        self._idle_reap(), name="controller-worker-idle-reaper"
                    )
                except Exception:
                    self._idle_task = None

    async def _read_stderr(self, proc) -> None:
        try:
            while True:
                raw = await proc.stderr.readline()
                if not raw:
                    return
                line = raw.decode("utf-8", "replace").strip()
                if line:
                    self._stderr_tail.append(line[:500])
        except Exception:
            return

    async def _read_stdout(self, proc) -> None:
        try:
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    raise EOFError("controller worker closed stdout")
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line.decode("utf-8", "replace"))
                except Exception:
                    continue
                if not isinstance(msg, dict):
                    continue
                kind = str(msg.get("type") or "")
                if kind == "ready":
                    self._ready_info = msg
                    self._ready.set()
                    continue
                rid = str(msg.get("id") or "")
                q = self._pending.get(rid)
                if q is not None:
                    q.put_nowait(msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self._ready.is_set():
                self._ready.set()
            for rid, q in list(self._pending.items()):
                try:
                    q.put_nowait(
                        {
                            "type": "result",
                            "id": rid,
                            "ok": False,
                            "status": "error",
                            "error": f"controller worker stopped: {type(exc).__name__}: {exc}",
                        }
                    )
                except Exception:
                    pass
            if self._proc is proc:
                self._proc = None
            # Never leave a wedged worker blocked on stdout after a protocol
            # parse/limit error: kill and reap it so its pipes close.
            try:
                if proc is not None and proc.returncode is None:
                    proc.kill()
            except Exception:
                pass
            if proc is not None:
                try:
                    asyncio.create_task(self._reap_proc(proc))
                except Exception:
                    pass

    @staticmethod
    async def _reap_proc(proc) -> None:
        try:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except Exception:
            pass

    async def _send(self, record: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise RuntimeError("controller worker is not running")
        data = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._send_lock:
            try:
                proc.stdin.write(data)
                await proc.stdin.drain()
            except Exception as exc:
                raise RuntimeError(f"lost connection to controller worker: {type(exc).__name__}") from None

    async def _kill(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except Exception:
                pass
        for task in (self._read_task, self._err_task):
            if task is not None and not task.done():
                task.cancel()
        tasks = [t for t in (self._read_task, self._err_task) if t is not None]
        if tasks:
            try:
                await asyncio.gather(*tasks, return_exceptions=True)
            except Exception:
                pass
        self._read_task = None
        self._err_task = None
        # Drain any waiters so cancelled callers do not hang.
        for rid, q in list(self._pending.items()):
            try:
                q.put_nowait(
                    {
                        "type": "result",
                        "id": rid,
                        "ok": False,
                        "status": "stopped",
                        "error": "controller worker stopped",
                    }
                )
            except Exception:
                pass

    async def _idle_reap(self) -> None:
        try:
            while True:
                await asyncio.sleep(5.0)
                proc = self._proc
                if (proc is None or proc.returncode is not None) and not self._pending:
                    return
                if self._pending:
                    self._last_used = time.monotonic()
                    continue
                if time.monotonic() - self._last_used >= self.IDLE_CLOSE_S:
                    _SESSIONS.pop(self.key, None)
                    await self.close()
                    return
        except asyncio.CancelledError:
            return
        except Exception:
            return

    async def close(self) -> None:
        try:
            idle = self._idle_task
            self._idle_task = None
            if idle is not None and idle is not asyncio.current_task() and not idle.done():
                idle.cancel()
        except Exception:
            pass
        proc = self._proc
        if proc is not None and proc.stdin is not None and proc.returncode is None:
            try:
                await self._send({"op": "shutdown"})
            except Exception:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.2)
            except Exception:
                pass
        await self._kill()

    # ------------------------------------------------------------ running
    async def _drain_result(self, q: asyncio.Queue, budget_s: float) -> dict[str, Any] | None:
        """Collect the real worker result within an absolute deadline.

        Streaming log/progress frames may arrive faster than a per-message
        timeout, so each iteration must use the remaining overall budget.
        """
        deadline = time.monotonic() + max(0.0, float(budget_s))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                msg = await asyncio.wait_for(q.get(), timeout=min(remaining, 0.2))
            except asyncio.CancelledError:
                raise
            except Exception:
                return None
            if isinstance(msg, dict) and msg.get("type") == "result":
                return msg

    async def run(
        self,
        code: str,
        config: dict[str, Any],
        *,
        timeout_s: float | None = None,
        progress_cb=None,
        cancel_event=None,
    ) -> dict[str, Any]:
        async with self._run_lock:
            return await self._run_unlocked(
                code,
                config,
                timeout_s=timeout_s,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )

    async def _run_unlocked(
        self,
        code: str,
        config: dict[str, Any],
        *,
        timeout_s: float | None = None,
        progress_cb=None,
        cancel_event=None,
    ) -> dict[str, Any]:
        code = validate_controller_code(code)
        await self._start()
        self._seq += 1
        rid = f"{self.key}-{self._seq}"
        self._last_used = time.monotonic()
        q: asyncio.Queue = asyncio.Queue()
        self._pending[rid] = q
        started = time.monotonic()
        limit = float(
            timeout_s if timeout_s is not None else float(config.get("seconds", 20.0) or 20.0) + 10.0
        )
        partial: dict[str, Any] = {
            "logs": [],
            "counts": {},
            "stats": {},
            "input_events": [],
            "checkpoints": [],
        }
        timed_out = False

        def _notify(event: dict[str, Any]) -> None:
            if progress_cb is None:
                return
            try:
                progress_cb(event)
            except Exception:
                pass

        try:
            await self._send({"op": "run", "id": rid, "code": code, "config": config})
        except Exception as exc:
            self._pending.pop(rid, None)
            return self._error_outcome(str(exc), partial, started)

        result: dict[str, Any] | None = None
        steered = False
        try:
            while True:
                if cancel_event is not None:
                    try:
                        if cancel_event.is_set():
                            steered = True
                            break
                    except Exception:
                        pass
                remaining = limit - (time.monotonic() - started)
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=min(remaining, 0.05))
                except asyncio.TimeoutError:
                    continue
                kind = str(msg.get("type") or "")
                if kind == "log":
                    line = str(msg.get("line") or "")
                    partial["logs"].append(line)
                    if len(partial["logs"]) > MAX_LOGS:
                        del partial["logs"][: MAX_LOGS // 2]
                    _notify(msg)
                    continue
                if kind == "progress":
                    partial["stats"] = {
                        k: msg.get(k)
                        for k in (
                            "frames",
                            "fps",
                            "grab_ms_p50",
                            "grab_ms_p95",
                            "inputs",
                            "keys",
                            "mouse",
                            "elapsed_s",
                            "backend",
                            "screen_changes",
                        )
                        if k in msg
                    }
                    partial["counts"].update(
                        {
                            "frames": msg.get("frames", partial["counts"].get("frames", 0)),
                            "keys": msg.get("keys", partial["counts"].get("keys", 0)),
                            "mouse": msg.get("mouse", partial["counts"].get("mouse", 0)),
                        }
                    )
                    _notify(msg)
                    continue
                if kind == "result":
                    result = msg
                    break
        except asyncio.CancelledError:
            # Stop the child promptly and try to salvage its logs/diagnostics.
            try:
                await asyncio.wait_for(
                    self._send({"op": "stop", "reason": "cancelled", "id": rid}), timeout=0.5
                )
            except Exception:
                pass
            try:
                salvage = await self._drain_result(q, 0.8)
            except asyncio.CancelledError:
                self._pending.pop(rid, None)
                await self._kill()
                raise
            if salvage is not None:
                self.last_result = salvage
                _notify({"type": "salvage", "result": salvage})
            else:
                _notify({"type": "salvage", "result": {"logs": partial["logs"], "counts": partial["counts"]}})
            self._pending.pop(rid, None)
            if salvage is None:
                await self._kill()
            raise

        if steered:
            # New user instruction arrived mid-controller: stop the local loop
            # promptly so Pi's agent loop can consume the queued URGENT steer
            # on the very next turn instead of waiting out a 20-90s run.
            try:
                await asyncio.wait_for(
                    self._send({"op": "stop", "reason": "new user instruction", "id": rid}),
                    timeout=0.5,
                )
            except Exception:
                pass
            try:
                salvage = await self._drain_result(q, 1.2)
            except asyncio.CancelledError:
                self._pending.pop(rid, None)
                raise
            if salvage is not None:
                result = salvage
            else:
                await self._kill()
                result = {
                    "type": "result",
                    "id": rid,
                    "ok": True,
                    "status": "steered",
                    "result": "",
                    "error": "",
                    "logs": list(partial["logs"]),
                    "counts": dict(partial["counts"]),
                    "stats": dict(partial["stats"]),
                    "input_events": list(partial["input_events"]),
                    "state_snapshot": {},
                    "checkpoints": [],
                    "visible_text": [],
                    "target_lost": False,
                    "exit_code": 0,
                    "duration_ms": round((time.monotonic() - started) * 1000.0, 1),
                    "timed_out": False,
                    "result_success": False,
                }
            result["status"] = "steered"
            result["ok"] = True
            result["error"] = ""
            result["timed_out"] = False
            result["result_success"] = False
        elif timed_out or result is None:
            try:
                await asyncio.wait_for(
                    self._send({"op": "stop", "reason": "timeout", "id": rid}), timeout=0.5
                )
            except Exception:
                pass
            try:
                salvage = await self._drain_result(q, 1.0)
            except asyncio.CancelledError:
                self._pending.pop(rid, None)
                raise
            if salvage is not None:
                result = salvage
                result["status"] = "timeout"
                result["ok"] = False
                result["timed_out"] = True
                result["result_success"] = False
            else:
                # Worker is wedged in pure computation; kill so the next call
                # gets a fresh process instead of an unusable one.
                await self._kill()
                result = {
                    "type": "result",
                    "id": rid,
                    "ok": False,
                    "status": "timeout",
                    "result": "",
                    "error": f"Controller timed out after {limit:.1f}s",
                    "logs": list(partial["logs"]),
                    "counts": dict(partial["counts"]),
                    "stats": dict(partial["stats"]),
                    "input_events": list(partial["input_events"]),
                    "state_snapshot": {},
                    "checkpoints": [],
                    "visible_text": [],
                    "target_lost": False,
                    "exit_code": None,
                    "duration_ms": round((time.monotonic() - started) * 1000.0, 1),
                    "timed_out": True,
                    "result_success": False,
                }

        duration_ms = float(result.get("duration_ms") or 0.0)
        if duration_ms <= 0.0:
            duration_ms = round((time.monotonic() - started) * 1000.0, 1)
        snap_raw = result.get("state_snapshot")
        state_snapshot = dict(snap_raw) if isinstance(snap_raw, dict) else {}
        outcome_status = str(
            result.get("status") or ("done" if result.get("ok") else "error")
        )
        outcome_ok = bool(result.get("ok"))
        outcome_timed_out = bool(result.get("timed_out") or timed_out)
        outcome = {
            "ok": outcome_ok,
            "status": outcome_status,
            "result": str(result.get("result") or ""),
            "error": str(result.get("error") or ""),
            "logs": list(result.get("logs") or partial["logs"]),
            "counts": dict(result.get("counts") or partial["counts"]),
            "stats": dict(result.get("stats") or partial["stats"]),
            "input_events": list(result.get("input_events") or []),
            "state_keys": list(result.get("state_keys") or []),
            "state_snapshot": state_snapshot,
            "checkpoints": _checkpoint_snapshot(result.get("checkpoints")),
            "visible_text": _clean_visible_text(result.get("visible_text")),
            "target_lost": bool(result.get("target_lost")),
            "result_success": bool(
                outcome_ok
                and not outcome_timed_out
                and outcome_status in ("finished", "done")
                and result.get("result_success") is True
            ),
            "stdout": "",
            "stderr": "",
            "exit_code": result.get("exit_code"),
            "duration_ms": duration_ms,
            "timed_out": outcome_timed_out,
        }
        self._pending.pop(rid, None)
        self.last_result = outcome
        self._last_used = time.monotonic()
        _notify({"type": "done", "outcome": outcome})
        return outcome

    def _error_outcome(self, error: str, partial: dict[str, Any], started: float) -> dict[str, Any]:
        return {
            "ok": False,
            "status": "error",
            "result": "",
            "error": error,
            "logs": list(partial.get("logs") or []),
            "counts": dict(partial.get("counts") or {}),
            "stats": dict(partial.get("stats") or {}),
            "input_events": [],
            "state_keys": [],
            "state_snapshot": {},
            "checkpoints": [],
            "visible_text": [],
            "target_lost": False,
            "stdout": "",
            "stderr": "",
            "exit_code": None,
            "duration_ms": round((time.monotonic() - started) * 1000.0, 1),
            "timed_out": False,
            "result_success": False,
        }


_SESSIONS: dict[str, ControllerSession] = {}


def _session_for(key: str) -> ControllerSession:
    key = str(key or "default")
    session = _SESSIONS.get(key)
    if session is None:
        session = ControllerSession(key)
        _SESSIONS[key] = session
    return session


async def close_controller_sessions(key: str | None = None) -> None:
    """Gracefully stop persistent controller workers (engine teardown)."""
    keys = [key] if key is not None else list(_SESSIONS.keys())
    for k in keys:
        session = _SESSIONS.pop(str(k or "default"), None)
        if session is not None:
            try:
                await session.close()
            except Exception:
                pass


def _run_script(
    code: str,
    config: dict[str, Any],
    *,
    script_name: str = "<controller>",
    api: ControllerAPI | None = None,
) -> dict[str, Any]:
    code = validate_controller_code(code)
    own_api = api is None
    if api is None:
        api = ControllerAPI(config)
    api.result_success = False
    started = time.monotonic()

    def print_fn(*args, sep=" ", end="\n", **_kwargs):
        text = sep.join(str(a) for a in args)
        if end and end != "\n":
            text += str(end)
        try:
            builtins.print(text, end="\n", flush=True)
        except Exception:
            pass
        api.logs.append(text.rstrip("\n"))
        if len(api.logs) > MAX_LOGS:
            del api.logs[: MAX_LOGS // 2]

    safe_builtins = _safe_builtins(print_fn)
    namespace: dict[str, Any] = {"__builtins__": safe_builtins, "__name__": "airdrive_controller"}
    status = "done"
    result_text = ""
    error_text = ""
    ok = False
    try:
        compiled = compile(code, script_name, "exec")
        exec(compiled, namespace, namespace)  # noqa: S102 - AST validated, sandboxed API
        run = namespace.get("run")
        if not callable(run):
            raise ControllerValidationError("controller source must define def run(api):")
        returned = run(_ControllerFacade(api))
        if returned is not None:
            result_text = str(returned)[:2_000]
        ok = True
    except ControllerFinished as exc:
        ok = True
        status = "finished"
        result_text = api.finished_message or str(exc) or result_text
    except ControllerStopped as exc:
        ok = False
        status = "stopped"
        error_text = str(exc)
    except ControllerValidationError as exc:
        ok = False
        status = "error"
        error_text = str(exc)
    except Exception:
        ok = False
        status = "error"
        error_text = traceback.format_exc(limit=12)
    finally:
        elapsed_ms = round((time.monotonic() - started) * 1000.0, 1)
        try:
            api._release_all_input()
        except Exception:
            pass
        visible_text: list[str] = []
        try:
            if status == "stopped" and bool(getattr(api, "_abnormal_stop", False)):
                collect = getattr(api, "_visible_text_diagnostics", None)
                if callable(collect):
                    visible_text = _clean_visible_text(collect())
        except Exception:
            visible_text = []
        if own_api:
            api.close()
    return {
        "ok": ok,
        "status": status,
        "result": result_text,
        "error": error_text[:4_000],
        "logs": list(api.logs[-80:]),
        "counts": dict(api.counts),
        "stats": api.stats() if hasattr(api, "stats") else {},
        "input_events": list(getattr(api, "_input_events", []) or [])[-40:],
        "state_keys": sorted(str(k) for k in (getattr(api, "state", {}) or {}).keys()),
        "state_snapshot": _state_snapshot(getattr(api, "state", {}) or {}),
        "checkpoints": _checkpoint_snapshot(getattr(api, "_checkpoints", []) or []),
        "visible_text": visible_text,
        "target_lost": bool(getattr(api, "_target_lost", False)),
        "result_success": bool(
            ok and status == "finished" and getattr(api, "result_success", False) is True
        ),
        "elapsed_ms": elapsed_ms,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an AirDrive local controller")
    parser.add_argument("--script", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    ns = parser.parse_args(argv)
    result_file = Path(ns.result)
    payload: dict[str, Any] = {
        "ok": False,
        "status": "error",
        "result": "",
        "error": "",
        "logs": [],
        "counts": {},
        "duration_ms": 0.0,
    }
    try:
        config = json.loads(Path(ns.config).read_text(encoding="utf-8"))
        code = Path(ns.script).read_text(encoding="utf-8")
        if sys.platform == "win32":
            from .core._win32 import ensure_dpi_aware

            ensure_dpi_aware()
        payload = _run_script(code, config, script_name=str(Path(ns.script)))
    except Exception as exc:
        payload["ok"] = False
        payload["status"] = "error"
        payload["error"] = f"{type(exc).__name__}: {exc}"
    try:
        result_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    if payload.get("error"):
        try:
            sys.stderr.write(str(payload.get("error")) + "\n")
            sys.stderr.flush()
        except Exception:
            pass
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
