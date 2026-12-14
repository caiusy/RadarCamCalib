"""Workbench regression tests. All sensor frames here are synthetic, never field measurements."""
import json
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from association.association_models import Match
from evaluation.effective_range import compute_effective_detection_area
from server import CalibrationApp, create_server, main
from tools.generate_mock_dataset import generate_mock_dataset
from vision.vision_models import VisionObject


SAMPLE = Path(__file__).resolve().parents[1] / "data/supplemental/calibration_points_example.json"
PAIRS = [{"radar_x": x, "radar_y": y, "image_u": x, "image_v": y}
         for x, y in [(0, 0), (10, 0), (10, 20), (0, 20), (4, 6), (6, 10), (3, 14), (7, 17)]]


def test_quality_scope_outlier_and_edit_invalidation():
    app = CalibrationApp()
    app.replace_points(PAIRS + [dict(PAIRS[0], radar_x=9, radar_y=11, image_u=900)])
    calibration = app.compute(2)["calibration"]
    assert calibration["scope"] == "fit_only"
    assert calibration["inlier_mask"] == [True] * len(PAIRS) + [False]
    assert calibration["inlier_ratio"] == pytest.approx(8 / 9)
    assert calibration["mean_error"] < 1e-5 < calibration["p95_error"] < calibration["max_error"]
    assert app.calibration_json()["quality"]["ransac_threshold"] == 2
    edited = app.add_point(PAIRS[0])
    assert not edited["calibration"]["ready"] and edited["point_source"] == "mixed"
    assert all("inlier" not in p and "reprojection_error" not in p for p in edited["points"])
    with pytest.raises(ValueError):
        app.calibration_json()


def test_example_roundtrip_does_not_restore_stale_residuals():
    app = CalibrationApp()
    app.replace_points(json.loads(SAMPLE.read_text(encoding="utf-8")))
    app.compute()
    exported = app.calibration_json()
    assert exported["dataset_kind"] is None and exported["point_source"] == "example"
    reloaded = app.replace_points(exported)
    assert reloaded["point_source"] == "example"
    assert "inlier" not in reloaded["points"][0]
    assert app.replace_points([])["point_source"] is None


def test_import_and_recompute_fail_atomically():
    app = CalibrationApp()
    app.replace_points(PAIRS)
    before = app.compute(3)
    for bad in [None, True, float("nan"), "inf", [], {}]:
        with pytest.raises(ValueError, match="Pair 2"):
            app.replace_points([PAIRS[0], {**PAIRS[1], "radar_x": bad}])
    with pytest.raises(ValueError, match="Pair 1"):
        app.replace_points([{"radar_point": {"x": 1}, "image_point": {"u": 3, "v": 4}}])
    for threshold in [0, -1, None, True, "NaN", float("inf")]:
        with pytest.raises(ValueError):
            app.compute(threshold)
    assert app.snapshot() == before


def test_reject_degenerate_pairs():
    app = CalibrationApp()
    for pairs in ([PAIRS[0]] * 4, [dict(p, image_v=3) for p in PAIRS]):
        app.replace_points(pairs)
        with pytest.raises(ValueError, match="4 distinct"):
            app.compute()


def test_bad_load_preserves_previous_fit(tmp_path):
    app = CalibrationApp()
    app.replace_points(PAIRS)
    before = app.compute()
    np.save(tmp_path / "radarTrack.npy", np.array([{"no_data": 1}], dtype=object))
    with pytest.raises(ValueError):
        app.load(tmp_path)
    assert app.snapshot() == before


def test_mock_preflight_and_no_absolute_path_export(tmp_path, capsys):
    generate_mock_dataset(str(tmp_path), num_frames=5, image_width=640, image_height=480)
    capsys.readouterr()
    assert main(["--check-dataset", "--dataset-root", str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True and report["source"]["kind"] == "mock"
    assert report["source"]["stream_frames"] == {"radar": 5, "vision": 5, "image": 5}
    assert [s["index"] for s in report["samples"]] == [0, 2, 4]
    assert all(s["image_size"] == [640, 480] for s in report["samples"])
    app = CalibrationApp()
    app.load(tmp_path)
    app.replace_points(PAIRS)
    app.compute()
    assert str(tmp_path) not in json.dumps(app.calibration_json())


def test_incomplete_native_probe(tmp_path, capsys):
    np.save(tmp_path / "radarTrack.npy", np.array([{"time": 0, "data": []}] * 3, dtype=object))
    tracks = tmp_path / "tracks.npy"
    np.save(tracks, np.array([{"boxes": []}], dtype=object))
    assert main(["--check-dataset", "--dataset-root", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["samples"][0]["radar_objects"] == 0
    assert main(["--check-dataset", "--dataset-root", str(tmp_path), "--camera-tracks", str(tracks)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["issues"] == [{"index": idx, "missing_or_unreadable": "vision"} for idx in (1, 2)]


def test_missing_frames_do_not_count_as_negative_evidence(tmp_path):
    # A fixture exercising ES-MEOT schema, not downloaded ES-MEOT observations.
    frames = [{"time": i, "data": [{"id": 3, "x": 2, "y": -9, "z": 6}]} for i in range(3)]
    np.save(tmp_path / "radarTrack.npy", np.array(frames, dtype=object))
    tracks = tmp_path / "tracks.npy"
    np.save(tracks, np.array([{"boxes": [[1, 4, 3, 6]], "ids": [12]}, {"boxes": []}], dtype=object))
    app = CalibrationApp()
    start = app.load(tmp_path, camera_tracks=tracks)
    assert start["source"]["alignment"] == "frame_index"
    assert start["source"]["stream_frames"] == {"radar": 3, "vision": 2, "image": 0}
    assert start["frame"]["radar"][0]["y"] == 6
    assert start["frame"]["reference_time"] == {"source": "radar", "value": 0.0}
    assert start["frame"]["available"] == {"radar": True, "vision": True, "image": False}
    assert app._frame(1)["available"]["vision"] is True  # valid empty frame
    missing = app._frame(2)
    assert missing["available"]["vision"] is False and not missing["vision"]
    app.replace_points(PAIRS)
    app.compute()
    report = app.analyze({})
    # One match, one true empty camera frame, one missing camera frame.
    assert report["paired"] == {"frames": 2, "radar": 2, "vision": 1}
    assert report["metrics"]["radar"] == 3
    assert report["metrics"]["matched"] == 1
    assert report["metrics"]["radar_fp_rate"] == pytest.approx(0.5)
    assert report["metrics"]["radar_recall"] == 1
    no_reference = app.analyze({"start": 2})
    assert no_reference["metrics"]["radar_fp_rate"] is None
    assert no_reference["effective_area"] is None
    with pytest.raises(ValueError):
        app.analyze({"step": 1.9})


def test_recall_uses_vision_cells_and_preserves_singletons():
    vision = [VisionObject(i, i, "vehicle", [x - 1, 1, x + 1, 2])
              for i, x in enumerate([4.9, -0.1, 8.1])]
    radar = np.array([[5.1, 2], [-0.1, 2], [8.1, 2]])
    result = compute_effective_detection_area(
        [[Match(0, 0, 0), Match(0, 0, 0)]], [vision], [radar], np.eye(3),
        {"x_range": [0, 8], "y_range": [0, 5], "grid_size": 5, "min_vision_count": 1},
    )
    assert result["stats"]["total_vision_detections"] == result["stats"]["total_matched"] == 1
    assert result["stats"]["blind_zone_cells"] == 0
    assert result["radar_effective_detection_polygon"] == [[[0, 0], [5, 0], [5, 5], [0, 5]]]
    assert result["radar_observed_coverage_polygon"] == [[[5, 0], [8, 0], [8, 5], [5, 5]]]


def test_http_fit_export_clear_and_validation():
    server = create_server(port=0)
    assert server.server_address[0] == "127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def request(route, data=None):
        body = json.dumps(data).encode() if data is not None else None
        url = f"http://127.0.0.1:{server.server_port}/api/{route}"
        with urlopen(Request(url, data=body, headers={"Content-Type": "application/json"}), timeout=4) as response:
            return json.load(response)

    try:
        request("points/replace", PAIRS)
        assert request("calibrate", {"ransac_threshold": 1.5})["calibration"]["inliers"] == len(PAIRS)
        for path, bad_input in [("points", []), ("load", {}), ("calibrate", {"ransac_threshold": -1})]:
            with pytest.raises(HTTPError) as error:
                request(path, bad_input)
            assert error.value.code == 400 and "error" in json.load(error.value)
        assert request("export")["quality"]["ransac_threshold"] == 1.5
        assert request("points/clear", {})["point_source"] is None
        with pytest.raises(HTTPError) as error:
            request("export")
        assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
