"""Wave 1 UI tests: multiline/sequence confirm card, panel relayout, offscreen render."""
from __future__ import annotations

import os
import sys
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and sys.platform == "win32":
    font_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(font_dir):
        os.environ.setdefault("QT_QPA_FONTDIR", font_dir)

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from PySide6.QtWidgets import QApplication

from airdrive.porcelain import AirDriveUi, ConfirmCard


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def ui(qapp):
    instance = AirDriveUi()
    yield instance
    try:
        if instance.panel.confirm_active():
            instance.panel.close_confirm()
        instance.panel.hide_panel()
    except Exception:
        pass
    for widget in (instance.subtitles, instance.panel, instance.orb):
        widget.hide()
    instance.deleteLater()
    qapp.processEvents()


def _pump(app, n: int = 4) -> None:
    for _ in range(n):
        app.processEvents()


def _steps(count: int) -> str:
    actions = ("Click the Save button", "Type the project name", "Press Enter to confirm")
    return "\n".join(f"{i}. {actions[i % len(actions)]}" for i in range(1, count + 1))


def _arm_confirm(card) -> None:
    """Deterministically finish the card's arming guard in unit tests."""
    card._arm_deadline = time.monotonic() - 0.001
    card._check_armed()


def test_confirm_card_single_and_sequence_content_and_accessibility(qapp):
    card = ConfirmCard()
    try:
        card.resize(528, 180)
        card.show()
        card.set_content("click the Save button", "sends a click")
        _pump(qapp)

        assert card.title.text() == "Allow this action?"
        assert card.sequence_count == 0
        assert card.cmd.text() == "click the Save button"
        assert card.reason.isVisible()
        assert card.reason.text() == "sends a click"
        assert card.cmd_body.height() < card.cmd_body.MAX_HEIGHT
        assert card.cmd_body.accessibleName().strip()
        assert card.cmd_body.toolTip().strip()
        assert card.title.accessibleName() == "Allow this action?"
        assert card.accessibleName().strip() and card.toolTip().strip()
        assert card.allow_btn.accessibleName().strip() and card.allow_btn.toolTip().strip()
        assert card.cancel_btn.accessibleName() == "Cancel"
        assert card.cancel_btn.toolTip().strip()
        assert card.badge.accessibleName().strip()
        assert card.cancel_btn.focusPolicy() != Qt.FocusPolicy.NoFocus
        assert card.allow_btn.focusPolicy() != Qt.FocusPolicy.NoFocus

        # Empty command falls back to a visible placeholder and empty reason hides.
        card.set_content("", "")
        assert card.cmd.text() == "(no command)"
        assert not card.reason.isVisible()

        # Multiple numbered lines switch to a clear sequence title.
        steps = _steps(3)
        card.set_content(steps, "runs three actions")
        _pump(qapp)
        assert card.sequence_count == 3
        assert card.title.text() == "Allow these 3 steps?"
        assert card.title.accessibleName() == "Allow these 3 steps?"
        assert card.cmd.text() == steps
        assert card.reason.isVisible()
        assert "3" in card.cmd_body.accessibleName()
        assert "steps" in card.cmd_body.toolTip().lower()
        assert "3" in card.allow_btn.accessibleName()
        assert "3" in card.allow_btn.toolTip()
        assert card.allow_btn.text() == "Allow"
        assert card.cancel_btn.text() == "Cancel"

        # A single numbered line is still a single action.
        card.set_content("1. Click the Save button", "one action")
        _pump(qapp)
        assert card.sequence_count == 0
        assert card.title.text() == "Allow this action?"

        canceled: list[bool] = []
        allowed: list[bool] = []
        card.cancel_clicked.connect(lambda: canceled.append(True))
        card.allow_clicked.connect(lambda: allowed.append(True))
        QTest.mouseClick(card.cancel_btn, Qt.MouseButton.LeftButton)
        assert canceled == [True]
        # Allow is armed only after the guard delay; Cancel works immediately.
        QTest.mouseClick(card.allow_btn, Qt.MouseButton.LeftButton)
        assert allowed == []
        _arm_confirm(card)
        QTest.mouseClick(card.allow_btn, Qt.MouseButton.LeftButton)
        assert allowed == [True]
    finally:
        card.close()
        card.deleteLater()
        qapp.processEvents()


def test_confirm_card_long_sequence_caps_height_and_scrolls_without_clipping(qapp):
    steps = _steps(60)
    card = ConfirmCard()
    try:
        card.resize(528, 180)
        card.show()
        card.set_content(steps, "runs 60 actions")
        hint = card.sizeHint()
        card.resize(528, hint.height())
        _pump(qapp)

        body = card.cmd_body
        assert body.height() == body.MAX_HEIGHT == 220
        assert body.maximumHeight() == 220
        assert card.cmd.text() == steps
        assert card.title.text() == "Allow these 60 steps?"
        assert card.reason.isVisible()

        bar = body.verticalScrollBar()
        assert bar.maximum() > 0
        assert body.viewport().height() < card.cmd.height()
        assert bar.maximum() + body.viewport().height() >= card.cmd.height()
        bar.setValue(bar.maximum())
        _pump(qapp)
        assert bar.value() == bar.maximum()

        # Every visible card child stays within the card bounds (no clipping).
        for child in (
            card.badge,
            card.title,
            card.countdown,
            body,
            card.reason,
            card.cancel_btn,
            card.allow_btn,
        ):
            if child.isVisible():
                g = child.geometry()
                assert g.left() >= 0 and g.top() >= 0, (child, g)
                assert g.right() < card.width(), (child, g, card.size())
                assert g.bottom() < card.height(), (child, g, card.size())

        assert card.cancel_btn.height() >= 32
        assert card.allow_btn.height() >= 32
        assert not body.grab().isNull()
        pix = card.grab()
        assert not pix.isNull()
        assert pix.width() == card.width()
        assert pix.height() == card.height()
    finally:
        card.close()
        card.deleteLater()
        qapp.processEvents()


def test_panel_sequence_confirm_relayout_focus_and_offscreen_render(ui, qapp):
    panel = ui.panel
    ui.show()
    ui.show_panel()
    _pump(qapp)
    panel.finish_animations()
    idle_pix = panel.grab()
    assert not idle_pix.isNull()
    assert idle_pix.width() == panel.width()
    assert idle_pix.height() == panel.height()
    idle_h = panel.height()

    replies: list[bool] = []
    ui.confirm_reply.connect(replies.append)

    # Single-action confirmation keeps the compact title/card and settled layout.
    panel.show_confirm("click the Save button", "sends a click", 10.0)
    _pump(qapp)
    panel.finish_animations()
    _pump(qapp)
    panel.finish_animations()
    card = panel.confirm_card
    assert panel.confirm_active()
    assert card.title.text() == "Allow this action?"
    assert card.sequence_count == 0
    assert card.cmd.text() == "click the Save button"
    assert card.cmd_body.height() < card.cmd_body.MAX_HEIGHT
    assert not card.cmd_body.verticalScrollBar().isVisible()
    assert panel.height() == panel._panel_height
    assert card.cancel_btn.hasFocus()

    steps = _steps(30)
    ui.show_confirm(steps, "Runs a 30-step sequence in the active window", 20.0)
    _pump(qapp)
    panel.finish_animations()
    _pump(qapp)
    panel.finish_animations()

    assert panel.isVisible()
    assert panel.confirm_active()
    assert card.isVisible()
    assert card.sequence_count == 30
    assert card.title.text() == "Allow these 30 steps?"
    assert card.cmd_body.height() <= card.cmd_body.MAX_HEIGHT
    assert card.cmd_body.verticalScrollBar().maximum() > 0
    assert not panel._height_anim
    assert not panel._reveal_anim
    assert not panel._anim_timer.isActive()
    assert panel.height() == panel._panel_height
    assert panel.height() > idle_h
    card_bottom = card.mapTo(panel, card.rect().bottomLeft()).y()
    assert card_bottom < panel.height()
    assert card.cancel_btn.hasFocus()
    assert card.allow_btn.focusPolicy() != Qt.FocusPolicy.NoFocus

    cancel_btn, allow_btn, cmd_label = card.cancel_btn, card.allow_btn, card.cmd
    _arm_confirm(card)
    QTest.keyClick(card.cancel_btn, Qt.Key.Key_Tab)
    assert card.allow_btn.hasFocus()

    # Replacing the pending confirmation reuses widgets, refocuses Cancel, and
    # settles the panel height with finish_animations().
    panel.show_confirm(steps, "Updated reason", 15.0)
    _pump(qapp)
    panel.finish_animations()
    assert card.cancel_btn is cancel_btn
    assert card.allow_btn is allow_btn
    assert card.cmd is cmd_label
    assert not panel._height_anim
    assert not panel._anim_timer.isActive()
    assert panel.height() == panel._panel_height
    assert card.reason.text() == "Updated reason"
    assert card.cancel_btn.hasFocus()

    seq_pix = panel.grab()
    assert not seq_pix.isNull()
    assert seq_pix.width() == panel.width()
    assert seq_pix.height() == panel.height()
    assert seq_pix.size() != idle_pix.size()

    # Keyboard activation of Allow resolves once and hides the panel/card.
    _arm_confirm(card)
    card.allow_btn.setFocus()
    QTest.keyClick(card.allow_btn, Qt.Key.Key_Space)
    _pump(qapp)
    assert replies == [True]
    assert not panel.confirm_active()
    assert not card.isVisible()
    assert not panel.isVisible()
    assert not panel._anim_timer.isActive()
