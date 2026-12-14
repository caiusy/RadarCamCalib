"""Lightweight local web server for the RadarCamCalib workbench.

The calibration algorithms remain in the existing Python packages.  This module
only provides a small JSON API and serves the dependency-free browser client;
it deliberately uses the Python standard library so the remote WSL machine
does not need a desktop session or a Qt installation.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import mimetypes
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

from calibration.calibration_session import CalibrationSession
from calibration.projector import project_radar_to_image
from data.data_models import MatchedPoint
from data.demo_workbench import SyntheticWorkbenchDataset
from data.boreas_workbench import BoreasWorkbenchDataset, FILE as BOREAS_MANIFEST
from data.workbench_dataset import WorkbenchDataset


WEB_ROOT = Path(__file__).resolve().parent / "web"


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def _number(value: Any, field: str) -> float:
    try:
        if isinstance(value, bool):
            raise ValueError
        number = float(value)
        if np.isfinite(number):
            return number
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"{field} must be a finite number")


def _point(item: dict) -> MatchedPoint:
    """Do not trust stale residuals, flags, or implicit zeros in imported files."""
    if not isinstance(item, dict):
        raise ValueError("Each point pair must be an object")
    if "radar_x" in item:
        values = [item.get(k) for k in ("radar_x", "radar_y", "image_u", "image_v")]
    else:
        radar = item.get("radar_point", item.get("radar"))
        image = item.get("image_point", item.get("image"))
        if not isinstance(radar, dict) or not isinstance(image, dict):
            raise ValueError("Expected radar_point.x/y and image_point.u/v")
        values = [radar.get("x"), radar.get("y"), image.get("u"), image.get("v")]
    return MatchedPoint(*(_number(v, k) for v, k in zip(values, ("x", "y", "u", "v"))))


def _open_dataset(root, sync_folder="sync", camera_tracks=None, video=None):
    if (Path(root).expanduser() / BOREAS_MANIFEST).is_file():
        if camera_tracks or video:
            raise ValueError("The Boreas manifest already selects its per-frame images")
        return BoreasWorkbenchDataset(root)
    return WorkbenchDataset(root, sync_folder=sync_folder, camera_tracks=camera_tracks, video=video)


class CalibrationApp:
    """In-memory state for one browser session.

    The server is intentionally local and single-workspace.  A browser can
    load a dataset, select point pairs, compute a fit and export it without
    keeping a second copy of the dataset in the repository.
    """

    def __init__(self):
        self.lock = threading.RLock()
        self.dataset: WorkbenchDataset | SyntheticWorkbenchDataset | BoreasWorkbenchDataset | None = None
        self.dataset_root: Path | None = None
        self.current_index = -1
        self.session = CalibrationSession()
        self.last_error: str | None = None
        self.point_source: str | None = None

    def load(self, root: str | Path, sync_folder: str = "sync", camera_tracks: str | None = None,
             video: str | None = None) -> dict:
        if not isinstance(root, (str, Path)) or not str(root).strip():
            raise ValueError("dataset_root is required")
        if any(path is not None and not isinstance(path, (str, Path)) for path in (camera_tracks, video)):
            raise ValueError("Expected local paths for camera tracks and video")
        return self._activate(_open_dataset(root, sync_folder, camera_tracks, video))

    def load_demo(self) -> dict:
        dataset = SyntheticWorkbenchDataset()
        return self._activate(dataset, example_points=dataset.starter_pairs())

    def _activate(self, dataset, *, example_points=None):
        # Stage the first frame before discarding a previously usable dataset and fit.
        staged = CalibrationApp()
        staged.dataset = dataset
        staged.dataset_root = staged.dataset.root
        staged.current_index = staged.dataset.current_index
        try:
            if example_points:
                staged.session.set_points([_point(point) for point in example_points])
                staged.point_source = "example"
            preview = staged.snapshot()
            json.dumps(preview, default=_json_default, allow_nan=False)
        except Exception:
            staged.dataset.close()
            raise
        with self.lock:
            if self.dataset is not None:
                self.dataset.close()
            self.dataset = staged.dataset
            self.dataset_root = staged.dataset_root
            self.current_index = staged.current_index
            self.session = staged.session
            self.point_source = staged.point_source
            self.last_error = None
            return preview

    def _frame(self, index: int | None = None) -> dict:
        if self.dataset is None:
            return {"index": -1, "total": 0, "image": None, "radar": [], "vision": []}
        if index is not None:
            index = max(0, min(int(index), self.dataset.num_frames - 1))
            self.dataset.go_to(index)
            self.current_index = index
        frame = self.dataset.current_frame
        if frame is None:
            return {"index": -1, "total": 0, "image": None, "radar": [], "vision": []}
        radar_objects, vision_objects = self.dataset.observations(self.current_index)
        image_array = self.dataset.image(self.current_index)
        radar_items = []
        points = []
        if radar_objects:
            for obj in radar_objects:
                item = {
                    "id": obj.track_id,
                    "class": obj.obj_class,
                    "x": obj.x,
                    "y": obj.y,
                    "speed": obj.speed,
                    "speed_x": obj.speed_x,
                    "speed_y": obj.speed_y,
                }
                radar_items.append(item)
                points.append([obj.x, obj.y])
        if hasattr(self.dataset, "radar_metadata"):
            for item, metadata in zip(radar_items, self.dataset.radar_metadata(self.current_index)):
                item.update(metadata)
        projected = None
        if self.session.H is not None and points:
            projected = project_radar_to_image(np.asarray(points, dtype=float), self.session.H)
        for item, uv in zip(radar_items, projected if projected is not None else []):
            item["projected"] = [float(uv[0]), float(uv[1])]
        image_payload = None
        if image_array is not None:
            ok, encoded = cv2.imencode(".jpg", image_array, [cv2.IMWRITE_JPEG_QUALITY, 84])
            if ok:
                image_payload = {
                    "data": "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii"),
                    "width": int(image_array.shape[1]), "height": int(image_array.shape[0]),
                }
        vision_items = [obj.to_dict() for obj in (vision_objects or [])]
        return {
            "index": self.current_index,
            "total": self.dataset.num_frames,
            "batch": self.current_index,
            "reference_time": {
                "source": getattr(self.dataset, "time_source", "radar" if self.dataset.native else "sync_manifest"),
                "value": self.dataset.timestamp(self.current_index),
                **({"unit": self.dataset.time_unit} if hasattr(self.dataset, "time_unit") else {}),
            },
            **({"timing": self.dataset.timing(self.current_index)} if hasattr(self.dataset, "timing") else {}),
            "available": {"radar": radar_objects is not None, "vision": vision_objects is not None,
                          "image": image_payload is not None},
            "image": image_payload,
            "radar": radar_items,
            "vision": vision_items,
            "points": [p.to_dict() for p in self.session.matched_points],
        }

    def _quality(self) -> dict:
        result = self.session.result
        mask = result.inlier_mask.tolist() if result and result.inlier_mask is not None else []
        errors = [point.reprojection_error for point in result.matched_points] if result else []
        return {
            "scope": "fit_only", "unit": "px", "ransac_threshold": self.session.ransac_threshold,
            "inliers": sum(mask), "inlier_mask": mask,
            "inlier_ratio": sum(mask) / len(mask) if mask else None,
            "mean_error": result.mean_error if result else None,  # inliers only
            "max_error": result.max_error if result else None,    # all pairs
            "p95_error": float(np.percentile(errors, 95)) if errors else None,  # all pairs
        }

    def _provenance(self) -> dict:
        source = self.dataset.source if self.dataset else None
        return {"dataset_kind": source["kind"] if source else None,
                "source": source, "point_source": self.point_source}

    def snapshot(self) -> dict:
        with self.lock:
            result = self.session.result
            return {
                **self._provenance(),
                "dataset_root": str(self.dataset_root) if self.dataset_root else None,
                "frames": self.dataset.num_frames if self.dataset else 0,
                "current": self.current_index,
                "points": [p.to_dict() for p in self.session.matched_points],
                "calibration": {
                    "ready": result is not None,
                    **self._quality(),
                    "H": result.H.tolist() if result else None,
                },
                "frame": self._frame(),
                "error": self.last_error,
            }

    def add_point(self, payload: dict) -> dict:
        point = _point(payload)
        with self.lock:
            self.session.add_point(point.radar_x, point.radar_y, point.image_u, point.image_v)
            self.point_source = "manual" if self.point_source in (None, "manual") else "mixed"
            return self.snapshot()

    def replace_points(self, payload: dict | list) -> dict:
        raw = payload.get("matched_points") if isinstance(payload, dict) else payload
        if not isinstance(raw, list):
            raise ValueError("matched_points must be a list")
        source = payload.get("point_source") if isinstance(payload, dict) else None
        if source not in (None, "example", "manual", "imported", "mixed"):
            raise ValueError("Unrecognized point_source")
        points = []
        for index, item in enumerate(raw):
            try:
                points.append(_point(item))
            except ValueError as exc:
                raise ValueError(f"Pair {index + 1}: {exc}") from exc
        with self.lock:
            self.session.set_points(points)
            self.point_source = (source or "imported") if points else None
            return self.snapshot()

    def compute(self, threshold: float = 5.0) -> dict:
        with self.lock:
            if getattr(self.dataset, "point_return_scope", False):
                raise ValueError("Boreas power returns are a projection reference, not independent calibration points")
            candidate = CalibrationSession(_number(threshold, "ransac_threshold"))
            candidate.set_points(self.session.matched_points)
            candidate.compute()
            self.session = candidate
            return self.snapshot()

    def calibration_json(self) -> dict:
        with self.lock:
            if self.session.result is None:
                raise ValueError("compute a calibration before exporting")
            result = self.session.result
            return {
                **self._provenance(),
                "quality": self._quality(),
                "version": "1.0",
                "calibration_type": "radar_to_camera_homography",
                "homography": result.H.tolist(),
                "inverse_homography": result.H_inv.tolist(),
                "matched_points": [p.to_dict() for p in result.matched_points],
                "mean_reprojection_error": round(result.mean_error, 4),
                "max_reprojection_error": round(result.max_error, 4),
            }

    def analyze(self, payload: dict) -> dict:
        with self.lock:
            if self.dataset is None:
                raise ValueError("load a dataset before analysis")
            from web_service import analyze as analyze_dataset
            result = analyze_dataset(self.dataset, self.session, payload.get("start", 0),
                                     payload.get("end"), payload.get("step", 1))
            return {**self._provenance(), **result}


class Handler(BaseHTTPRequestHandler):
    server_version = "RadarCamCalib/2.0"

    @property
    def app(self) -> CalibrationApp:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, fmt, *args):
        # Keep the remote terminal readable; errors are returned as JSON.
        if self.command != "GET" or self.path.startswith("/api"):
            super().log_message(fmt, *args)

    def _send(self, status: int, body: bytes, content_type: str = "application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value: Any, status: int = HTTPStatus.OK):
        self._send(status, json.dumps(value, ensure_ascii=False, allow_nan=False, default=_json_default).encode("utf-8"))

    def _error(self, message: str, status: int = HTTPStatus.BAD_REQUEST):
        self._json({"error": message}, status)

    def _body(self) -> dict | list:
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 <= length <= 2_000_000:
            raise ValueError("Invalid request body length (maximum 2 MB)")
        raw = self.rfile.read(length)
        return json.loads(raw or b"{}")

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/" or parsed.path == "/index.html":
                body = (WEB_ROOT / "index.html").read_bytes()
                return self._send(HTTPStatus.OK, body, "text/html; charset=utf-8")
            if parsed.path == "/api/health":
                return self._json({"ok": True, "service": "radarcamcalib-web", "qt": False})
            if parsed.path == "/api/session":
                return self._json(self.app.snapshot())
            if parsed.path == "/api/frame":
                query = parse_qs(parsed.query)
                index = int(query["index"][0]) if query.get("index") else None
                with self.app.lock:
                    return self._json(self.app._frame(index))
            if parsed.path == "/api/export":
                return self._json(self.app.calibration_json())
            if parsed.path == "/media":
                return self._media(parse_qs(parsed.query).get("path", [""])[0])
            self._error("not found", HTTPStatus.NOT_FOUND)
        except (ValueError, FileNotFoundError) as exc:
            self._error(str(exc))
        except Exception as exc:  # pragma: no cover - defensive boundary
            self._error(f"server error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    def _media(self, raw_path: str):
        if not self.app.dataset_root or not raw_path:
            return self._error("dataset is not loaded", HTTPStatus.NOT_FOUND)
        root = self.app.dataset_root.resolve()
        target = (root / unquote(raw_path)).resolve()
        if root != target and root not in target.parents:
            return self._error("media path is outside dataset", HTTPStatus.FORBIDDEN)
        if not target.is_file():
            return self._error("media file not found", HTTPStatus.NOT_FOUND)
        content_type = mimetypes.guess_type(target.name)[0]
        if content_type not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
            return self._error("Only image previews are supported", HTTPStatus.FORBIDDEN)
        return self._send(HTTPStatus.OK, target.read_bytes(), content_type)

    def do_POST(self):  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
                return self._error("Use this workbench from its own origin", HTTPStatus.FORBIDDEN)
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc.lower() != self.headers.get("Host", "").lower():
                return self._error("Use this workbench from its own origin", HTTPStatus.FORBIDDEN)
            payload = self._body()
            if parsed.path != "/api/points/replace" and not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
            if parsed.path == "/api/demo":
                return self._json(self.app.load_demo())
            if parsed.path == "/api/load":
                return self._json(self.app.load(payload["dataset_root"], payload.get("sync_folder", "sync"),
                                                payload.get("camera_tracks"), payload.get("video")))
            if parsed.path == "/api/points":
                return self._json(self.app.add_point(payload))
            if parsed.path == "/api/points/replace":
                return self._json(self.app.replace_points(payload))
            if parsed.path == "/api/points/clear":
                return self._json(self.app.replace_points([]))
            if parsed.path == "/api/calibrate":
                return self._json(self.app.compute(payload.get("ransac_threshold", 5.0)))
            if parsed.path == "/api/analyze":
                return self._json(self.app.analyze(payload))
            self._error("not found", HTTPStatus.NOT_FOUND)
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            self._error(str(exc))
        except Exception as exc:  # pragma: no cover - defensive boundary
            self._error(f"server error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, int(port)), Handler)
    server.app = CalibrationApp()  # type: ignore[attr-defined]
    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RadarCamCalib lightweight web workbench")
    parser.add_argument("--host", default="127.0.0.1", help="loopback address; use an SSH tunnel for remote access")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--check-dataset", action="store_true",
                        help="probe stream lengths and 3 frames in trusted local data, then exit")
    parser.add_argument("--sync-folder", default="sync")
    parser.add_argument("--camera-tracks", default=None, help="trusted ES-MEOT ByteTrack object-array NPY")
    parser.add_argument("--video", default=None, help="ES-MEOT video used for lazy frame preview")
    args = parser.parse_args(argv)
    if args.check_dataset:
        if not args.dataset_root:
            parser.error("--check-dataset requires --dataset-root")
        try:
            # Keep reader diagnostics on stderr so stdout is a single JSON report.
            with contextlib.redirect_stdout(sys.stderr):
                dataset = _open_dataset(args.dataset_root, args.sync_folder, args.camera_tracks, args.video)
                with contextlib.closing(dataset):
                    report = dataset.probe()
            print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
            return 0 if report["ok"] else 1
        except Exception as exc:
            print(f"Dataset check failed: {exc}", file=sys.stderr)
            return 1
    server = create_server(args.host, args.port)
    if args.dataset_root:
        try:
            server.app.load(args.dataset_root, args.sync_folder, args.camera_tracks, args.video)  # type: ignore[attr-defined]
        except Exception as exc:
            print(f"[WARN] dataset not loaded: {exc}")
    print(f"RadarCamCalib web workbench: http://{args.host}:{args.port}")
    print("No PyQt desktop dependency; access remotely with an SSH tunnel.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if server.app.dataset is not None:
            server.app.dataset.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
