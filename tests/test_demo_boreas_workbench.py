"""Demo and source-typing regressions. Real validation files are intentionally not bundled."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from data.boreas_workbench import BoreasWorkbenchDataset
from server import CalibrationApp, main


def test_demo_starter_pairs_distinguish_fitted_and_rejected(tmp_path):
    app = CalibrationApp()
    prepared = app.load_demo()
    assert prepared["source"]["kind"] == "demo"
    assert prepared["dataset_root"] is None
    assert prepared["frames"] == 96 and not prepared["calibration"]["ready"]
    assert len(prepared["points"]) == 12
    assert prepared["frame"]["reference_time"] == {
        "source": "simulated_clock", "value": 0, "unit": "ms",
    }
    fit = app.compute(5)["calibration"]
    assert fit["inliers"] == 10
    assert [i for i, v in enumerate(fit["inlier_mask"]) if not v] == [4, 10]
    assert fit["mean_error"] < 2 and fit["p95_error"] > 15
    assert app._frame(38)["available"] == {"radar": True, "vision": False, "image": False}
    assert app._frame(63)["available"] == {"radar": False, "vision": True, "image": True}
    assert app.calibration_json()["dataset_kind"] == "demo"
    assert app.calibration_json()["point_source"] == "example"
    assert not list(tmp_path.iterdir())


def _sample(root: Path, image="frame.png"):
    path = root / "boreas_replay.json"
    doc = {"schema": "boreas-replay-v1", "frames": [
        {"radar_time_us": 100_000, "camera_time_us": 99_000, "image": image,
         "returns": [{"x": 2, "y": 15, "uv": [6, 7], "power": 157}]},
        {"radar_time_us": 350_000, "camera_time_us": 375_000, "image": "frame.png",
         "returns": []},
    ]}
    path.write_text(json.dumps(doc), encoding="utf-8")
    return doc


def test_boreas_keeps_returns_and_reference_projection_apart_from_fit(tmp_path, capsys):
    assert cv2.imwrite(str(tmp_path / "frame.png"), np.zeros((24, 40, 3), dtype=np.uint8))
    _sample(tmp_path)
    app = CalibrationApp()
    result = app.load(tmp_path)
    assert result["source"]["radar_content"] == "power_returns"
    assert result["source"]["timing"]["max_abs_ms"] == 25
    assert not result["source"]["association_available"]
    frame = result["frame"]
    assert frame["timing"]["camera_minus_radar_ms"] == -1
    assert frame["available"] == {"radar": True, "vision": False, "image": True}
    assert frame["radar"][0]["projected_nominal"] == [6, 7]
    assert "projected" not in frame["radar"][0]
    assert app._frame(1)["radar"] == []
    with pytest.raises(ValueError, match="not independent"):
        app.compute()
    report = app.analyze({})
    assert not report["radar_tracks"]
    assert report["metrics"]["radar"] == 1 and report["metrics"]["radar_recall"] is None
    capsys.readouterr()
    assert main(["--check-dataset", "--dataset-root", str(tmp_path)]) == 0
    saved = capsys.readouterr().out
    assert str(tmp_path) not in saved
    assert json.loads(saved)["samples"][0]["image_size"] == [40, 24]
    assert not app._frame(0)["vision"]


@pytest.mark.parametrize("image", ["../forbidden.png", "/tmp/forbidden.png", "a.txt"])
def test_boreas_rejects_images_outside_sample_or_invalid_types(tmp_path, image):
    _sample(tmp_path, image=image)
    with pytest.raises(ValueError, match="Boreas|image within"):
        BoreasWorkbenchDataset(tmp_path)


def test_boreas_rejects_unpaired_times_nonfinite_numbers_and_disordered_frames(tmp_path):
    import copy

    doc = _sample(tmp_path)
    for mutate, match in (
        (lambda d: d["frames"][0].update(camera_time_us=10), "50 ms"),
        (lambda d: d["frames"][0]["returns"][0].update(x=float("inf")), "finite"),
        (lambda d: d["frames"].reverse(), "ordered"),
        (lambda d: d["frames"][0]["returns"][0].update(uv=[1]), "u,v"),
    ):
        wrong = copy.deepcopy(doc)
        mutate(wrong)
        (tmp_path / "boreas_replay.json").write_text(json.dumps(wrong), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            BoreasWorkbenchDataset(tmp_path)
