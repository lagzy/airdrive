"""AirDrive local fast-path features: zero-AI commands, workflows, OCR, open targets."""
from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path

import pytest

from airdrive import fastpath, ocr, open_targets, uia, workflows


# ------------------------------------------------------------------ fast path
@pytest.mark.parametrize(
    ("text", "kind", "action", "value"),
    [
        ("scroll down", "instant", "", "scroll"),
        ("page down", "instant", "", "scroll"),
        ("open chrome", "instant", "", "open"),
        ("open downloads.", "instant", "", "open"),
        ("press ctrl+l", "instant", "", "press"),
        ('type "hello world"', "instant", "", "type"),
        ("click", "instant", "", "click"),
        ("double click", "instant", "", "click"),
        ("right click", "instant", "", "click"),
        ("show numbers", "numbers", "show", ""),
        ("hide the numbers", "numbers", "hide", ""),
        ("click 2", "numbers", "click", 2),
        ("click number two", "numbers", "click", 2),
        ("click forty eight", "numbers", "click", 48),
        ("point to the Save button", "point", "point", "Save button"),
        ("highlight the Close button", "point", "highlight", "Close button"),
        ("label Hello", "label", "", "Hello"),
        ("take a screenshot", "screenshot", "", ""),
        ("select all", "instant", "", "press"),
        ("go to tab 3", "instant", "", "press"),
    ],
)
def test_parse_local_positive(text, kind, action, value):
    parsed = fastpath.parse_local(text, platform="windows", app="chrome")
    assert parsed is not None, text
    assert parsed.kind == kind
    if kind == "instant":
        assert parsed.intent is not None and parsed.intent.kind == value
    elif kind == "numbers":
        assert parsed.action == action
        if action == "click":
            assert parsed.number == value
    elif kind == "point":
        assert parsed.action == action and parsed.text == value
    elif kind == "label":
        assert parsed.text == value


def test_parse_local_instant_intents_specific():
    assert fastpath.parse_local("scroll down", platform="windows").intent.kind == "scroll"
    assert fastpath.parse_local("open chrome", platform="windows", app="chrome").intent.kind == "open"
    assert fastpath.parse_local("open chrome.", platform="windows", app="chrome").intent.text == "chrome"
    assert fastpath.parse_local("press ctrl+l", platform="windows").intent.kind == "press"
    assert fastpath.parse_local('type "hello world"', platform="windows").intent.text == "hello world"
    assert fastpath.parse_local("click", platform="windows").intent.kind == "click"


@pytest.mark.parametrize(
    "text",
    [
        "open the settings and turn on dark mode",
        "scroll down and then click",
        "click the blue button",
        "type a reply to Anna",
        "click 99",
        "",
    ],
)
def test_parse_local_leaves_tasks_and_bad_numbers_right(text):
    parsed = fastpath.parse_local(text, platform="windows", app="chrome")
    if text == "click 99":
        assert parsed is not None and parsed.kind == "numbers" and parsed.number == 0
    else:
        assert parsed is None


def test_parse_local_prefixes_and_shortcuts():
    parsed = fastpath.parse_local("hey airdrive, scroll down please", platform="windows")
    assert parsed.kind == "instant" and parsed.intent.kind == "scroll"
    parsed = fastpath.parse_local("can you open downloads", platform="windows")
    assert parsed.kind == "instant" and parsed.intent.kind == "open"
    parsed = fastpath.parse_local("select all", platform="windows")
    assert parsed.kind == "instant" and parsed.intent.kind == "press"
    assert list(parsed.intent.keys) == ["control", "a"]


def test_parse_local_numbers_active_bare_click():
    parsed = fastpath.parse_local("click", platform="windows", numbers_active=True)
    assert parsed is not None and parsed.kind == "numbers" and parsed.number == 0
    parsed = fastpath.parse_local("click", platform="windows", numbers_active=False)
    assert parsed is not None and parsed.kind == "instant"


def test_multilingual_quick_commands():
    cases = {
        "Прокрути вниз": ("scroll", "", 600),
        "向下滚动": ("scroll", "", 600),
        "Desplázate hacia abajo": ("scroll", "", 600),
        "Défile vers le bas": ("scroll", "", 600),
        "Scrolle nach unten": ("scroll", "", 600),
        "مرر للأسفل": ("scroll", "", 600),
        "下にスクロール": ("scroll", "", 600),
        "아래로 스크롤": ("scroll", "", 600),
    }
    for text, (kind, value, dy) in cases.items():
        parsed = fastpath.parse_local(text, platform="windows", app="chrome")
        assert parsed is not None, text
        assert parsed.kind == "instant" and parsed.intent.kind == kind
        assert parsed.intent.dy == dy
    calc = fastpath.parse_local("Abre la calculadora", platform="windows")
    assert calc.kind == "instant" and calc.intent.kind == "open" and calc.intent.text == "calculator"
    browser = fastpath.parse_local("Ouvre le navigateur", platform="windows")
    assert browser.kind == "instant" and browser.intent.kind == "open" and browser.intent.text == "browser"

    phrasebook = json.loads((Path(__file__).resolve().parents[1] / "airdrive" / "phrases.json").read_text(encoding="utf-8"))
    assert len(phrasebook) >= 60
    for code, row in phrasebook.items():
        down = row["down"] if isinstance(row["down"], list) else [row["down"]]
        assert any(fastpath.parse_local(t, platform="windows") is not None for t in down), code


def test_parse_selection_rules():
    assert fastpath.parse_selection("1") == 1
    assert fastpath.parse_selection("48") == 48
    assert fastpath.parse_selection("49") == 0
    assert fastpath.parse_selection("forty eight") == 48
    assert fastpath.parse_selection("forty-nine") == 0
    assert fastpath.parse_selection("the blue button") is None


def test_parse_local_reserves_workflows():
    parsed = fastpath.parse_local("save workflow demo [\"open downloads\"]", platform="windows")
    assert parsed is not None and parsed.kind == "workflow"
    assert parsed.workflow_req.op == "save" and parsed.workflow_req.name == "demo"
    parsed = fastpath.parse_local("run workflow", platform="windows")
    assert parsed is not None and parsed.kind == "workflow"
    assert parsed.workflow_req.op == "error"


# ------------------------------------------------------------------ workflows
def test_workflows_save_list_run_delete(tmp_path):
    path = tmp_path / "workflows.json"

    def execute(text, voice=False):
        req = workflows.parse_request(text)
        return workflows.execute_request(req, path, voice=voice)

    out = execute("list workflows")
    assert out.kind == "message" and out.message == "No saved workflows."

    out = execute('save workflow find-text ["open downloads", "type {{query}}", "wait 100", "click Save"]')
    assert out.kind == "message" and "query" in out.message
    assert execute("list workflows").message == "find-text"

    out = execute("run workflow find-text with ferry tickets")
    assert out.kind == "run"
    assert out.steps[0] == {"kind": "instant", "line": "open downloads", "raw": "open downloads"}
    assert out.steps[1]["line"] == 'type "ferry tickets"'
    assert out.steps[2]["kind"] == "wait" and out.steps[2]["ms"] == 100
    assert out.steps[3]["kind"] == "target" and out.steps[3]["action"] == "click"
    assert out.steps[3]["text"] == "Save"

    # JSON form works for one or many fields.
    out = execute('run workflow find-text with {"query": "abc"}')
    assert out.steps[1]["line"] == 'type "abc"'

    out = execute('save workflow two ["click {{a}}", "type {{b}}"]')
    assert out.kind == "message" and "a, b" in out.message
    out = execute('run workflow two with {"a": "Save", "b": "hello"}')
    assert out.steps[0]["text"] == "Save" and out.steps[1]["line"] == 'type "hello"'

    # Input is quoted literally, never becomes another command.
    execute('save workflow quote ["type {{q}}"]')
    out = execute('run workflow quote with {"q": "hi\\"; done\\nopen chrome"}')
    assert out.steps[0]["kind"] == "instant"
    assert out.steps[0]["line"].startswith('type "')
    assert "\\\"" in out.steps[0]["line"] and "\\n" in out.steps[0]["line"]
    assert "\n" not in out.steps[0]["line"]

    assert execute("delete workflow find-text").message == "Deleted find-text"
    assert "find-text" not in execute("list workflows").message


def test_workflows_validation_and_voice_guard(tmp_path):
    path = tmp_path / "workflows.json"

    def run_req(text, voice=False):
        return workflows.execute_request(workflows.parse_request(text), path, voice=voice)

    with pytest.raises(workflows.WorkflowError):
        run_req('save workflow bad ["scroll down and click"]')
    with pytest.raises(workflows.WorkflowError):
        run_req('save workflow bad ["type x {{b}}"]')
    with pytest.raises(workflows.WorkflowError):
        run_req('save workflow bad ["not a command"]')
    with pytest.raises(workflows.WorkflowError):
        run_req('save workflow bad [not json]')
    with pytest.raises(workflows.WorkflowError):
        run_req('save workflow bad ["wait 99999"]')

    out = run_req('save workflow good ["open downloads"]')
    assert out.kind == "message"
    with pytest.raises(workflows.WorkflowError):
        run_req('save workflow good ["open downloads"]')
    with pytest.raises(workflows.WorkflowError):
        run_req("run workflow good with extra")
    with pytest.raises(workflows.WorkflowError):
        run_req('save workflow spoken ["open downloads"]', voice=True)
    with pytest.raises(workflows.WorkflowError):
        run_req("run workflow missing")
    with pytest.raises(workflows.WorkflowError):
        run_req("delete workflow missing")

    # list voice is allowed; malformed definitions stay reserved locally.
    assert run_req("list workflows", voice=True).kind == "message"
    req = workflows.parse_request("save workflow")
    assert req is not None and req.op == "error"
    with pytest.raises(workflows.WorkflowError):
        workflows.execute_request(req, path)
    with pytest.raises(workflows.WorkflowError):
        run_req("save workflow broken")


def test_workflows_store_atomic_and_corrupt(tmp_path):
    path = tmp_path / "nested" / "wf.json"
    workflows.save_store(path, {"a": ["open downloads"]})
    assert workflows.load_store(path) == {"a": ["open downloads"]}
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(workflows.WorkflowError):
        workflows.load_store(path)


# ------------------------------------------------------------------ OCR logic
def _line(words, y=100, h=20, x0=10):
    out = []
    x = x0
    for i, w in enumerate(words):
        width = max(8, len(w) * 8)
        out.append(ocr.OcrWord(w, x, y, width, h, 0, i == len(words) - 1))
        x += width + 6
    return ocr.OcrLine(tuple(out))


def test_ocr_find_label_rules():
    res = ocr.OcrResult(
        lines=(
            _line(["File", "Edit", "View"]),
            _line(["Save"], y=200),
            _line(["Sign", "in"], y=300),
            _line(["Save"], y=400),
            _line(["Click", "Save", "to", "continue", "with", "this", "sentence", "now"], y=500),
        ),
        width=800,
        height=600,
    )
    # Duplicate visible Save is ambiguous and never guessed.
    assert ocr.find_label(res, "Save") is None
    # Role suffix and leading "the" are accepted.
    assert ocr.find_label(res, "the Sign in button").text == "Sign in"
    assert ocr.find_label(res, "Edit").text == "Edit"
    # Interior words of a long sentence are ignored (not a control).
    assert ocr.find_label(res, "continue") is None
    # Near disambiguates a duplicate for numbered-control revalidation.
    hit = ocr.find_label(res, "Save", near=(20, 210), max_dist=60)
    assert hit is not None and abs(hit.center[1] - 210) < 20


def test_ocr_number_controls_and_layout():
    lines = (
        _line(["Save"], y=100, x0=100),
        _line(["Cancel"], y=100, x0=400),
        _line(["Sign", "in"], y=200, x0=100),
        _line(["password"], y=300, x0=100),
        _line(["user@example.com"], y=350, x0=100),
        _line(["A", "long", "sentence", "that", "is", "not", "a", "control"], y=400, x0=100),
    )
    res = ocr.OcrResult(lines=lines, width=1280, height=720)
    controls = ocr.number_controls(res)
    texts = [c.text for c in controls]
    assert "Save" in texts and "Cancel" in texts and "Sign in" in texts
    assert "password" not in texts
    assert "user@example.com" not in texts
    assert not any("long" in t for t in texts)

    layout = ocr.layout_numbers(controls, 1280, 720)
    assert [c.number for c in layout] == list(range(1, len(layout) + 1))
    # Badges are inside the frame and do not overlap each other.
    for c in layout:
        assert 15 <= c.badge_x <= 1265 and 15 <= c.badge_y <= 705
    for i, a in enumerate(layout):
        for b in layout[i + 1 :]:
            assert abs(a.badge_x - b.badge_x) >= 30 or abs(a.badge_y - b.badge_y) >= 30


@pytest.mark.skipif(sys.platform != "win32", reason="WinRT OCR is Windows-only")
def test_winrt_ocr_reads_generated_frame():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        pytest.skip("Pillow not available")
    font_path = Path(r"C:\Windows\Fonts\arial.ttf")
    if not font_path.is_file():
        pytest.skip("test font not available")
    img = Image.new("RGB", (1280, 720), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(font_path), 64)
    draw.text((100, 260), "Save", fill="black", font=font)
    draw.text((700, 260), "Cancel", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)

    async def go():
        svc = ocr.WinOcr()
        svc.start()
        try:
            if not svc.available:
                return None
            return await svc.read(buf.getvalue(), 1280, 720)
        finally:
            svc.stop()

    result = asyncio.run(go())
    if result is None:
        pytest.skip("Windows OCR language pack unavailable")
    assert ocr.find_label(result, "Save") is not None
    assert ocr.find_label(result, "Cancel") is not None
    controls = ocr.number_controls(result)
    assert {"Save", "Cancel"}.issubset({c.text for c in controls})


# ------------------------------------------------------------------ open targets
def test_open_targets_resolution(tmp_path, monkeypatch):
    folder = tmp_path / "Some Folder"
    folder.mkdir()
    spec = open_targets.resolve_target(str(folder))
    assert spec.kind == "folder" and Path(spec.target) == folder

    spec = open_targets.resolve_target("https://example.com/a?b=1")
    assert spec.kind == "url" and spec.target.startswith("https://example.com")
    spec = open_targets.resolve_target("mailto:user@example.com")
    assert spec.kind == "draft"

    with pytest.raises(open_targets.OpenTargetError):
        open_targets.resolve_target("javascript:alert(1)")
    with pytest.raises(open_targets.OpenTargetError):
        open_targets.resolve_target("https://exa mple.com")
    file_path = tmp_path / "notes.txt"
    file_path.write_text("hi", encoding="utf-8")
    with pytest.raises(open_targets.OpenTargetError):
        open_targets.resolve_target(str(file_path))
    with pytest.raises(open_targets.OpenTargetNotFound):
        open_targets.resolve_target("definitely-not-an-installed-app-xyz")

    launched: list[str] = []
    monkeypatch.setattr(open_targets, "_shell_open", lambda target: launched.append(target))
    spec = open_targets.open_target(str(folder))
    assert spec.kind == "folder" and launched == [str(folder)]
    launched.clear()
    spec = open_targets.open_target("browser")
    assert spec.kind == "url" and len(launched) == 1 and launched[0].startswith("http")


def test_paint_and_krita_resolve_through_command_lookup(monkeypatch):
    def fake_which(cmd):
        if cmd in ("mspaint", "mspaint.exe"):
            return r"C:\Users\example\AppData\Local\Microsoft\WindowsApps\mspaint.exe"
        if cmd in ("krita", "krita.exe"):
            return r"C:\Program Files\Krita (x64)\bin\krita.exe"
        return None

    monkeypatch.setattr(open_targets.shutil, "which", fake_which)
    for name in ("Microsoft Paint", "ms paint", "mspaint", "paint"):
        spec = open_targets.resolve_target(name)
        assert spec.kind == "app" and spec.label == "Microsoft Paint"
        assert spec.target.endswith("mspaint.exe")
    spec = open_targets.resolve_target("Krita")
    assert spec.kind == "app" and spec.label == "Krita" and spec.target.endswith("krita.exe")


# ------------------------------------------------------------------ settings
def test_confirm_mode_setting_roundtrip(tmp_path, monkeypatch):
    from airdrive import app as appmod

    monkeypatch.setattr(appmod, "SETTINGS_PATH", tmp_path / "airdrive.json")
    data = dict(appmod.DEFAULTS)
    data["confirm_mode"] = "risky"
    appmod.save_settings(data)
    loaded = appmod.load_settings()
    assert loaded["confirm_mode"] == "risky"

    saved = json.loads((tmp_path / "airdrive.json").read_text(encoding="utf-8"))
    saved["confirm_mode"] = "nonsense"
    (tmp_path / "airdrive.json").write_text(json.dumps(saved), encoding="utf-8")
    assert appmod.load_settings()["confirm_mode"] == "yolo"


# --------------------------------------------------- pointing / done checks
def test_point_request_strips_explanation_clause():
    parsed = fastpath.parse_local("Point at the terminal, it's half far.", platform="windows")
    assert parsed is not None and parsed.kind == "point"
    assert parsed.action == "point" and parsed.text == "terminal"
    parsed = fastpath.parse_local("point at the Chrome icon", platform="windows")
    assert parsed is not None and parsed.text == "Chrome icon"
    # STT near-miss for "point at edge" must use deterministic pointing.
    parsed = fastpath.parse_local("now at edge", platform="windows")
    assert parsed is not None and parsed.kind == "point"
    assert parsed.action == "point" and parsed.text == "edge"
    parsed = fastpath.parse_local("now at the edge icon", platform="windows")
    assert parsed is not None and parsed.action == "point" and parsed.text == "edge icon"


def test_uia_match_controls_prefers_appid_and_refuses_ambiguity():
    controls = [
        {
            "name": "Приложение Google Chrome закреплено",
            "automation_id": "Appid: Chrome",
            "control_type": "ButtonControl",
            "x": 936, "y": 1020, "w": 55, "h": 60, "offscreen": False,
        },
        {
            "name": "Vlad - Chrome — 1 запущенное окно",
            "automation_id": "Appid: Chrome.UserData.Profile5",
            "control_type": "ButtonControl",
            "x": 1321, "y": 1020, "w": 55, "h": 60, "offscreen": False,
        },
    ]
    hit = uia.match_controls(
        controls, "chrome", display=(0, 0, 1920, 1080), frame_w=1280, frame_h=720,
    )
    assert hit is not None
    assert hit.automation_id == "Appid: Chrome"
    assert (hit.screen_x, hit.screen_y) == (936.0, 1020.0)
    assert abs(hit.x - 624.0) < 0.1 and abs(hit.y - 680.0) < 0.1
    hit_icon = uia.match_controls(
        controls, "the Chrome icon", display=(0, 0, 1920, 1080), frame_w=1280, frame_h=720,
    )
    assert hit_icon is not None and hit_icon.automation_id == "Appid: Chrome"

    # Misheard STT app names resolve to the matching taskbar button.
    edge_controls = [
        {
            "name": "Приложение Microsoft Edge закреплено",
            "automation_id": "Appid: MSEdge",
            "control_type": "ButtonControl",
            "x": 826, "y": 1020, "w": 55, "h": 60, "offscreen": False,
        },
        controls[0],
    ]
    for query in ("enge icon", "edge icon", "the enge icon"):
        hit_edge = uia.match_controls(
            edge_controls, query, display=(0, 0, 1920, 1080), frame_w=1280, frame_h=720,
        )
        assert hit_edge is not None and hit_edge.automation_id == "Appid: MSEdge", query
        assert (hit_edge.screen_x, hit_edge.screen_y) == (826.0, 1020.0)

    # Two exact Save buttons: never guess.
    ambiguous = [
        {"name": "Save", "automation_id": "a", "x": 100, "y": 100, "w": 60, "h": 30},
        {"name": "Save", "automation_id": "b", "x": 400, "y": 100, "w": 60, "h": 30},
    ]
    assert uia.match_controls(
        ambiguous, "Save", display=(0, 0, 1920, 1080), frame_w=1280, frame_h=720,
    ) is None
    # Out-of-display controls are ignored.
    assert uia.match_controls(
        [{"name": "Save", "automation_id": "a", "x": 3000, "y": 100, "w": 60, "h": 30}],
        "Save", display=(0, 0, 1920, 1080), frame_w=1280, frame_h=720,
    ) is None


def test_point_arrow_targets_taskbar_control():
    from types import SimpleNamespace
    from airdrive.core.commands import Command, parse_line
    from airdrive.engine import AirDriveEngine

    target = SimpleNamespace(x=624.0, y=680.0, w=36.67, h=40.0)
    line = AirDriveEngine._point_arrow(target, 1280, 720, "chrome")
    assert line is not None
    cmd = parse_line(line, width=1280, height=720)
    assert isinstance(cmd, Command) and cmd.verb == "arrow"
    assert cmd.args["x1"] == 642 and cmd.args["y1"] == 590
    assert cmd.args["x2"] == 642 and cmd.args["y2"] == 674
    assert cmd.args["label"] == "chrome"


def test_airdrive_brain_skips_overlay_only_verification():
    from types import SimpleNamespace
    from airdrive.engine import AirDriveBrain

    brain = AirDriveBrain.__new__(AirDriveBrain)
    brain.cfg = SimpleNamespace(draw_visible=False)
    brain.executor = SimpleNamespace(visual_only=True)
    brain.task = "point at chrome"
    brain.print = lambda _msg: None
    assert asyncio.run(brain._verify_done("done")) == 1.0
    brain.task = "open chrome"
    assert brain._overlay_only_result() is False
    brain.task = "point at chrome"
    brain.executor = SimpleNamespace(visual_only=False)  # an action ran: verify normally
    assert brain._overlay_only_result() is False
