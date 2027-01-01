"""Task 16: send gesture commands to the music player as media keys.

The commands of the decision rule (task 15) become the media keys of the keyboard
(play/pause, next, previous, volume up/down), so any player that listens to them reacts:
YouTube Music in a browser, Spotify, Apple Music, Windows media apps.
"""
from __future__ import annotations

# Command -> name of the key in pynput.keyboard.Key.
COMMAND_KEYS = {
    "play_pause": "media_play_pause",
    "volume_up": "media_volume_up",
    "volume_down": "media_volume_down",
    "next": "media_next",
    "previous": "media_previous",
}

PERMISSION_HINT = (
    "Could not press a media key. On macOS, allow your terminal (or IDE) in "
    "System Settings > Privacy & Security > Accessibility, then restart it."
)


class MediaKeySender:
    """Press the media key of a command.

    controller: anything with press(key) and release(key); a pynput keyboard Controller by
    default (tests pass a fake one).
    """

    def __init__(self, controller=None):
        # Imported here, not at the top: without a display (Linux server, CI) this import fails,
        # and a dry run does not need it.
        from pynput.keyboard import Controller, Key

        self.controller = controller if controller is not None else Controller()
        self._keys = {command: Key[name] for command, name in COMMAND_KEYS.items()}
        self._hint_shown = False

    def send(self, command: str) -> bool:
        """Press and release the key; return False if the system refused the key press."""
        if command not in self._keys:
            raise ValueError(f"unknown command {command!r}; known: {sorted(self._keys)}")
        key = self._keys[command]
        try:
            self.controller.press(key)
            self.controller.release(key)
        except Exception:                      # pynput raises OS-specific errors
            self._show_hint_once()
            return False
        return True

    def _show_hint_once(self) -> None:
        if not self._hint_shown:
            print(PERMISSION_HINT)
            self._hint_shown = True


class PrintSender:
    """Dry run: print the command instead of pressing a key."""

    def send(self, command: str) -> bool:
        print(f"-> {command}")
        return True
