"""Tests for the live evaluation (task 22): src/live_eval.py and scripts/live_eval.py."""
import csv

import pytest

from scripts import gesture_control as gc
from scripts import live_eval as script
from src.decision import DecisionRule, Prediction, RuleSettings
from src.live_eval import (FrameRow, SessionInfo, events, frames_per_second, gesture_summary,
                           hand_share, logged_mismatches, minutes, normal_summary, parse_name,
                           pooled_delays, read_log)

DEFAULT = RuleSettings()      # min_frames 6, threshold 0.75, repeats for like and dislike
FRAME_MS = 40                 # 25 frames per second
PROCESSING_MS = 30            # capture -> classified


def session(frames, settings=DEFAULT):
    """Frame rows for [(label, confidence), ...], with the commands the live rule would send."""
    rule = DecisionRule(settings)
    rows = []
    for index, (label, confidence) in enumerate(frames):
        command = rule.update(Prediction(label, confidence))
        capture = 1000 + index * FRAME_MS
        rows.append(FrameRow(index, capture + PROCESSING_MS, label, confidence, command, capture))
    return rows


def hold(label, n, confidence=0.9):
    return [(label, confidence)] * n


NO_HAND = [(None, 0.0)]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_log(path, rows):
    """Write rows the way the demo does."""
    with gc.FrameLog(path) as log:
        for row in rows:
            log.write(row.frame, row.time_ms, Prediction(row.label, row.confidence), row.command,
                      row.capture_ms)


# --- file names -----------------------------------------------------------------------------

def test_parse_name():
    assert parse_name("logs/Linh_normal_typing.csv") == SessionInfo("linh", "normal", "typing")
    assert parse_name("khue_palm.csv") == SessionInfo("khue", "palm", "")
    assert parse_name("nhi_like_2.csv") == SessionInfo("nhi", "like", "2")


@pytest.mark.parametrize("name", ["linh.csv", "linh_fist.csv", "linh palm.csv", "_palm.csv"])
def test_parse_name_rejects_bad_names(name):
    with pytest.raises(ValueError):
        parse_name(name)


# --- reading logs ---------------------------------------------------------------------------

def test_read_log_round_trip_with_the_demo_log(tmp_path):
    rows = session(NO_HAND * 2 + hold("palm", 7))
    path = tmp_path / "linh_palm.csv"
    write_log(path, rows)
    assert read_log(path) == rows


def test_read_log_without_capture_time(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text("frame,time_ms,label,confidence,command\n0,10,palm,0.9,\n1,50,,0.0,\n")
    rows = read_log(path)
    assert rows[0] == FrameRow(0, 10, "palm", 0.9, None, None)
    assert rows[1].label is None and rows[1].start_ms == 50


def test_session_length_rate_and_hand_share():
    rows = session(NO_HAND * 5 + hold("palm", 6))
    assert minutes(rows) == pytest.approx(10 * FRAME_MS / 60_000)
    assert frames_per_second(rows) == pytest.approx(25)
    assert hand_share(rows) == pytest.approx(6 / 11)


# --- events and delay -----------------------------------------------------------------------

def test_delay_counts_from_the_first_frame_of_the_gesture():
    # 3 frames without hand, 2 unsure palm frames, then palm until the rule fires.
    rows = session(NO_HAND * 3 + hold("palm", 2, confidence=0.5) + hold("palm", 6))
    [event] = events(rows, DEFAULT)
    assert (event.command, event.index, event.onset) == ("play_pause", 10, 3)
    assert event.delay_frames == 7
    assert event.delay_ms == 7 * FRAME_MS + PROCESSING_MS


def test_delay_without_capture_time_uses_classification_time():
    rows = [FrameRow(r.frame, r.time_ms, r.label, r.confidence, r.command, None)
            for r in session(hold("peace", 6))]
    [event] = events(rows, DEFAULT)
    assert event.delay_ms == 5 * FRAME_MS


def test_volume_repeats_are_key_presses_not_events():
    rows = session(hold("like", 40))
    summary = normal_summary(rows, DEFAULT)
    # fires at frame 5, repeats 18 and 27 frames later
    assert summary["key_presses"] == 3
    assert summary["events"] == 1 and summary["events_volume_up"] == 1


def test_normal_summary_per_minute():
    # 1501 frames = 60 s at 25 fps, with two separate false palms
    frames = NO_HAND * 700 + hold("palm", 10) + NO_HAND * 100 + hold("palm", 10)
    frames += NO_HAND * (1501 - len(frames))
    summary = normal_summary(session(frames), DEFAULT)
    assert summary["minutes"] == pytest.approx(1.0)
    assert summary["events"] == 2 and summary["events_per_min"] == pytest.approx(2.0)
    assert summary["events_play_pause"] == 2 and summary["events_next"] == 0


def test_gesture_summary_hits_extra_and_wrong():
    attempt = hold("palm", 8) + NO_HAND * 5
    rows = session(attempt * 3 + hold("peace", 8))
    summary, right = gesture_summary(rows, "palm", attempts=2, settings=DEFAULT)
    assert summary["hits"] == 2 and summary["recall"] == 1.0
    assert summary["extra"] == 1                      # 3 palm commands for 2 attempts
    assert summary["wrong"] == 1 and summary["wrong_commands"] == "next"
    assert len(right) == 3
    assert summary["delay_median_ms"] == pytest.approx(5 * FRAME_MS + PROCESSING_MS)


def test_gesture_summary_misses():
    rows = session(hold("call", 8) + NO_HAND * 5 + hold("call", 3))   # second attempt too short
    summary, _ = gesture_summary(rows, "call", attempts=2, settings=DEFAULT)
    assert summary["hits"] == 1 and summary["recall"] == 0.5 and summary["extra"] == 0


def test_gesture_summary_needs_attempts():
    with pytest.raises(ValueError):
        gesture_summary(session(hold("palm", 6)), "palm", attempts=0, settings=DEFAULT)


def test_logged_mismatches_spot_other_settings():
    rows = session(hold("palm", 10), RuleSettings(min_frames=3))
    assert logged_mismatches(rows, RuleSettings(min_frames=3)) == 0
    assert logged_mismatches(rows, DEFAULT) == 2      # fired at frame 2 instead of frame 5


def test_pooled_delays():
    assert pooled_delays([100, 200, 300])["median_ms"] == 200
    assert pooled_delays([])["n"] == 0


# --- the script -----------------------------------------------------------------------------

def test_script_end_to_end(tmp_path, capsys):
    logs = tmp_path / "logs"
    logs.mkdir()
    attempt_palm = hold("palm", 8) + NO_HAND * 10
    write_log(logs / "linh_palm.csv", session(attempt_palm * 2))
    write_log(logs / "linh_normal_typing.csv",
              session(NO_HAND * 500 + hold("peace", 8) + NO_HAND * 500))
    (logs / "notes.csv").write_text("frame,time_ms,label,confidence,command\n")
    out = tmp_path / "out"

    assert script.main(["--logs", str(logs), "--attempts", "2", "--out", str(out)]) == 0

    sessions = read_csv(out / "task22_sessions.csv")
    by_file = {row["file"]: row for row in sessions}
    assert set(by_file) == {"linh_palm.csv", "linh_normal_typing.csv"}
    assert by_file["linh_palm.csv"]["hits"] == "2"
    assert by_file["linh_normal_typing.csv"]["events"] == "1"
    assert all(row["logged_mismatches"] == "0" for row in sessions)
    delays = read_csv(out / "task22_delays.csv")
    assert [row["delay_frames"] for row in delays] == ["5", "5"]
    replay = read_csv(out / "task22_replay.csv")
    assert len(replay) == len(script.REPLAY_THRESHOLDS) * len(script.REPLAY_MIN_FRAMES)
    assert sum(row["chosen"] == "True" for row in replay) == 1
    printed = capsys.readouterr().out
    assert "skipped: notes.csv" in printed and "false commands per minute" in printed


def test_script_without_logs(tmp_path):
    assert script.main(["--logs", str(tmp_path / "missing"), "--out", str(tmp_path)]) == 1
