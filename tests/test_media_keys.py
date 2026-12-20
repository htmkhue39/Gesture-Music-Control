"""Tests for sending commands as media keys (task 16)."""
import pytest
from pynput.keyboard import Key

from src.decision import DEFAULT_COMMANDS
from src.media_keys import COMMAND_KEYS, PERMISSION_HINT, MediaKeySender, PrintSender


class FakeController:
    """Records key presses instead of pressing real keys."""

    def __init__(self, fail: bool = False):
        self.calls = []
        self.fail = fail

    def press(self, key):
        if self.fail:
            raise OSError("not allowed")
        self.calls.append(("press", key))

    def release(self, key):
        self.calls.append(("release", key))


def test_every_default_command_has_a_key():
    assert set(DEFAULT_COMMANDS.values()) == set(COMMAND_KEYS)


def test_send_presses_and_releases_the_key():
    controller = FakeController()
    assert MediaKeySender(controller).send("volume_up") is True
    assert controller.calls == [("press", Key.media_volume_up), ("release", Key.media_volume_up)]


def test_unknown_command_raises():
    with pytest.raises(ValueError):
        MediaKeySender(FakeController()).send("louder")


def test_failed_press_prints_hint_once(capsys):
    sender = MediaKeySender(FakeController(fail=True))
    assert sender.send("next") is False
    assert sender.send("next") is False
    assert capsys.readouterr().out.count(PERMISSION_HINT) == 1


def test_print_sender(capsys):
    assert PrintSender().send("next") is True
    assert capsys.readouterr().out == "-> next\n"
