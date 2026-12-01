"""Exercise the normal file entry point with a local pose fixture."""
import json
import sys

import cv2
import numpy as np
import pytest
import torch

from argus.apps import live
from argus.core.model import DyadNet
from argus.core.schema import Frame, WINDOW_FRAMES
from tests.synthetic import make_person


def test_recording_only_reports_completed_windows(tmp_path, monkeypatch):
    source = tmp_path / "input.mp4"
    size = (420, 320)
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 15, size)
    for _ in range(WINDOW_FRAMES + 2):
        writer.write(np.zeros((*size[::-1], 3), np.uint8))
    writer.release()

    class FixturePose:
        device = "cpu"

        def __init__(self, **kwargs):
            pass

        def infer(self, image, index, t):
            people = [make_person(1, (100, 140), 50), make_person(2, (180, 140), 50)]
            if index == WINDOW_FRAMES:
                people.pop()
            return Frame(index=index, t=t, people=people, width=size[0], height=size[1])

    checkpoint = tmp_path / "fixture.pt"
    torch.save({"model": DyadNet().state_dict(), "eval": {"threshold": 0.75}}, checkpoint)
    recording, trace = tmp_path / "output.mp4", tmp_path / "frames.jsonl"
    monkeypatch.setattr(live, "YoloPose", FixturePose)
    monkeypatch.setattr(live, "score_dyad", lambda _: pytest.fail("heuristic fallback"))
    monkeypatch.setattr(sys, "argv", ["live", "--source", str(source), "--record", str(recording),
                                     "--model", str(checkpoint), "--trace", str(trace), "--features"])
    live.main()

    rows = [json.loads(row) for row in trace.read_text().splitlines()]
    assert all(row["scores"] == {} for row in rows[:WINDOW_FRAMES - 1])
    ready = rows[WINDOW_FRAMES - 1]
    assert ready["panel_pair"] == [1, 2]
    assert 0 <= ready["scores"]["1-2"] <= 1
    assert ready["threshold"] == 0.75
    assert ready["strike_predictions"] == []
    assert ready["involved"] in ([], [1, 2])
    assert all(row["scores"] == {} for row in rows[WINDOW_FRAMES:])
    output = cv2.VideoCapture(str(recording))
    try:
        assert output.get(cv2.CAP_PROP_FPS) == 15
        assert int(output.get(cv2.CAP_PROP_FRAME_COUNT)) == len(rows) == WINDOW_FRAMES + 2
        assert output.read()[0]
    finally:
        output.release()


def test_reject_checkpoint_in_scripted_demo(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["live", "--demo", "mob", "--model", "fixture.pt"])
    with pytest.raises(SystemExit):
        live.main()
    assert "heuristic scoring" in capsys.readouterr().err
