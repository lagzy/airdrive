"""Linux platform helpers: X11 key names, Tesseract parser, AT-SPI rows, env file."""
from __future__ import annotations

import sys
import time

import pytest

from airdrive import ocr, uia
from airdrive.core.act import linux as linux_act
from airdrive.core.capture import displays_linux
from airdrive.core.platforms import local_platform, resolve_platform
from airdrive.services import KEY_NAMES, _load_env_file


def test_local_platform_and_resolve_platform(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert local_platform() == "windows"
    assert resolve_platform(None) == "windows"
    assert resolve_platform("linux") == "linux"

    monkeypatch.setattr(sys, "platform", "linux")
    assert local_platform() == "linux"
    assert resolve_platform(None) == "linux"

    monkeypatch.setattr(sys, "platform", "darwin")
    assert local_platform() == "macos"
    assert resolve_platform(None) == "macos"

    with pytest.raises(ValueError):
        resolve_platform("plan9")


def test_x11_key_names_and_recent_injection_tracking(monkeypatch):
    assert linux_act.x11_keysym_name("Return") == "Return"
    assert linux_act.x11_keysym_name("return") == "Return"
    assert linux_act.x11_keysym_name("delete") == "BackSpace"
    assert linux_act.x11_keysym_name("forwarddelete") == "Delete"
    assert linux_act.x11_keysym_name("cmd") == "Super_L"
    assert linux_act.x11_keysym_name("rightoption") == "Alt_R"
    assert linux_act.x11_keysym_name("f12") == "F12"
    assert linux_act.x11_keysym_name("a") == "a"
    assert linux_act.x11_keysym_name("unknown-key") is None

    monkeypatch.setattr(linux_act, "_LAST_POST", 0.0)
    assert linux_act.is_recent_injection(5.0) is False
    monkeypatch.setattr(linux_act, "_LAST_POST", time.monotonic())
    assert linux_act.is_recent_injection(5.0) is True
    monkeypatch.setattr(linux_act, "_LAST_POST", time.monotonic() - 10.0)
    assert linux_act.is_recent_injection(0.25) is False


def test_linux_backend_and_display_require_x11(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)
    with pytest.raises(RuntimeError, match="DISPLAY"):
        linux_act.LinuxBackend()
    with pytest.raises(RuntimeError, match="DISPLAY"):
        displays_linux._x11_display()


def test_wayland_session_is_rejected_unless_xwayland_allowed(monkeypatch):
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("AIRDRIVE_ALLOW_XWAYLAND", raising=False)
    with pytest.raises(RuntimeError, match="X11/Xorg"):
        displays_linux.list_displays()
    with pytest.raises(RuntimeError, match="X11/Xorg"):
        displays_linux._x11_display()


def test_tesseract_language_mapping_and_tsv_parser(monkeypatch):
    monkeypatch.delenv("AIRDRIVE_TESSERACT_LANG", raising=False)
    assert ocr.tesseract_language("en-US") == "eng"
    assert ocr.tesseract_language("ru") == "rus"
    assert ocr.tesseract_language("de-AT") == "deu"
    assert ocr.tesseract_language("xx") == "eng"
    monkeypatch.setenv("AIRDRIVE_TESSERACT_LANG", "eng+rus")
    assert ocr.tesseract_language("en-US") == "eng+rus"

    tsv = "\n".join(
        [
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext",
            "4\t1\t1\t1\t1\t0\t0\t0\t300\t100\t-1\t",
            "5\t1\t1\t1\t1\t1\t10\t20\t30\t12\t96.0\tSave",
            "5\t1\t1\t1\t1\t2\t50\t20\t40\t12\t91.5\tfile",
            "5\t1\t1\t1\t2\t1\t10\t50\t60\t15\t-1\tignored",
            "5\t1\t1\t1\t2\t2\t80\t50\t70\t15\t88.0\tCancel",
            "5\t1\t1\t1\t2\t3\t200\t50\t20\t15\t-1\t ",
        ]
    )
    result = ocr.parse_tesseract_tsv(tsv, width=1280, height=720)
    assert (result.width, result.height) == (1280, 720)
    assert len(result.lines) == 2
    first, second = result.lines
    assert [w.text for w in first.words] == ["Save", "file"]
    assert [w.line for w in first.words] == [0, 0]
    assert [w.last for w in first.words] == [False, True]
    assert (first.words[0].x, first.words[0].y, first.words[0].w, first.words[0].h) == (10, 20, 30, 12)
    assert [w.text for w in second.words] == ["Cancel"]
    assert second.words[0].line == 1 and second.words[0].last is True
    assert ocr.parse_tesseract_tsv("", 10, 10).empty


def test_atspi_rows_feed_accessibility_ranking_in_frame_coordinates():
    rows = uia.LinuxAtspiResolver._rows(
        [
            {"name": "Save", "role": "push button", "x": 300, "y": 150, "w": 100, "h": 40},
            {"name": "Cancel", "role": "push button", "x": 500, "y": 150, "w": 100, "h": 40},
        ]
    )
    assert rows[0] == {
        "name": "Save",
        "automation_id": "",
        "control_type": "push button",
        "x": 300.0,
        "y": 150.0,
        "w": 100.0,
        "h": 40.0,
        "offscreen": False,
    }
    target = uia.match_controls(
        rows,
        "Save",
        display=(100.0, 50.0, 1000.0, 500.0),
        frame_w=2000,
        frame_h=1000,
    )
    assert target is not None
    assert target.text == "Save"
    assert (target.x, target.y, target.w, target.h) == (400.0, 200.0, 200.0, 80.0)
    assert target.control_type == "push button"


def test_env_file_loads_known_keys_only_without_overwriting(monkeypatch, tmp_path):
    for name in KEY_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TYPESAFE_API_KEY", "keep-existing")
    env_file = tmp_path / "env"
    env_file.write_text(
        "# comment\n"
        "export OPENCODE_GO_API_KEY='go-key'\n"
        "OPENAI_COMPATIBLE_API_KEY=\"compat-key\"\n"
        "TYPESAFE_API_KEY='replacement-ignored'\n"
        "PATH='/tmp/evil'\n"
        "UNRELATED=value\n",
        encoding="utf-8",
    )
    _load_env_file(env_file)
    assert __import__("os").environ["OPENCODE_GO_API_KEY"] == "go-key"
    assert __import__("os").environ["OPENAI_COMPATIBLE_API_KEY"] == "compat-key"
    assert __import__("os").environ["TYPESAFE_API_KEY"] == "keep-existing"
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)
