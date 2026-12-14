"""Bounded reader for a local Boreas radar/camera review manifest.

A radar return is not an object, a tracked ID or a ground truth correspondence.
Nominal image coordinates are kept apart from a user-fitted homography.
"""
from pathlib import Path
import json
import math

import cv2
import numpy as np

from data.data_models import RadarObject

FILE = "boreas_replay.json"
MAX_FRAMES = 3000
MAX_RETURNS = 2500


def _finite(value, name):
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a number")
    try:
        numeric = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    return numeric


def _time(value, name):
    if type(value) is not int or not 0 <= value < 2**53:
        raise ValueError(f"{name} must be an integer microsecond timestamp")
    return value


class BoreasWorkbenchDataset:
    native = False
    time_source = "radar"
    time_unit = "us"
    point_return_scope = True

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        path = self.root / FILE
        if not path.is_file() or path.stat().st_size > 50_000_000:
            raise ValueError("Expected a local Boreas replay manifest no larger than 50 MB")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Expected a Boreas replay manifest")
        if "schema" in raw and raw["schema"] != "boreas-replay-v1":
            raise ValueError("Unsupported Boreas manifest version")
        frames = raw.get("frames")
        if not isinstance(frames, list) or not 1 <= len(frames) <= MAX_FRAMES:
            raise ValueError(f"Boreas replay requires 1–{MAX_FRAMES} frames")
        self.frames = []
        prior_radar = prior_camera = -1
        for row in frames:
            if not isinstance(row, dict):
                raise ValueError("Expected Boreas frame objects")
            rt = _time(row.get("radar_time_us"), "radar_time_us")
            ct = _time(row.get("camera_time_us"), "camera_time_us")
            if rt <= prior_radar or ct < prior_camera:
                raise ValueError("Boreas frame times must be ordered")
            if abs(rt-ct) > 50_000:
                raise ValueError("Nearest Boreas camera frame exceeds 50 ms")
            prior_radar, prior_camera = rt, ct
            image = row.get("image")
            path = None
            if image is not None:
                if not isinstance(image, str) or not image or Path(image).is_absolute():
                    raise ValueError("Use a relative Boreas image path")
                path = (self.root / image).resolve()
                if self.root not in path.parents or path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                    raise ValueError("Use an image within the Boreas sample directory")
            detections = row.get("returns")
            if detections is not None:
                if not isinstance(detections, list) or len(detections) > MAX_RETURNS:
                    raise ValueError(f"Boreas frame accepts at most {MAX_RETURNS} radar returns")
                returns = []
                for d in detections:
                    if not isinstance(d, dict):
                        raise ValueError("Expected a radar return object")
                    x, y = _finite(d.get("x"), "x"), _finite(d.get("y"), "y")
                    uv, power = d.get("uv"), d.get("power")
                    if uv is not None:
                        if not isinstance(uv, list) or len(uv) != 2:
                            raise ValueError("Nominal projection requires [u,v]")
                        uv = [_finite(v, "nominal image coordinate") for v in uv]
                    if power is not None:
                        power = _finite(power, "power")
                    returns.append((x, y, uv, power))
            else:
                returns = None
            self.frames.append((rt, ct, path, returns))
        self.num_frames = len(self.frames)
        self.current_index = 0
        offsets = np.asarray([(ct-rt)/1000 for rt, ct, _, _ in self.frames])
        absolute = np.sort(np.abs(offsets))
        has_nominal = any(any(ret[2] is not None for ret in (returns or ())) for _,_,_,returns in self.frames)
        self.source = {
            "kind": "boreas", "label": "Boreas · 公开雷视记录", "frames": self.num_frames,
            "stream_frames": {"radar": sum(returns is not None for _,_,_,returns in self.frames),
                              "vision": 0, "image": sum(path is not None and path.is_file() for _,_,path,_ in self.frames)},
            "axis": "x/y (m)", "alignment": "nearest_timestamp", "count_basis": "local_public_sample",
            "radar_content": "power_returns", "association_available": False,
            "projection": "published_extrinsics_ground_plane_review" if has_nominal else None,
            "timing": {"median_abs_ms": float(np.median(np.abs(offsets))),
                       "p95_abs_ms": float(absolute[math.ceil(.95 * len(absolute)) - 1]),
                       "max_abs_ms": float(np.max(np.abs(offsets)))},
            "warnings": [
                "最近时间戳配对不等于硬件同步；雷达旋转扫描本身也有采集时长。",
                "回波不是检测、轨迹或真值。地平面名义投影未作逐方位运动补偿，只供对照。",
            ],
        }

    @property
    def current_frame(self):
        return self.current_index

    def close(self):
        pass

    def go_to(self, index):
        if not 0 <= index < self.num_frames:
            return False
        self.current_index = index
        return True

    def timestamp(self, index):
        return self.frames[index][0]

    def timing(self, index):
        rt, ct, _, _ = self.frames[index]
        return {"camera_minus_radar_ms": (ct-rt)/1000, "basis": "provided_timestamps"}

    def radar_metadata(self, index):
        returns = self.frames[index][3]
        return [{"projected_nominal": uv, "power": power, "identity": "frame_local_return"}
                for _, _, uv, power in (returns or ())]

    def observations(self, index):
        returns = self.frames[index][3]
        if returns is None:
            return None, None
        return ([RadarObject(i+1, "radar_return", x, y) for i,(x,y,_,_) in enumerate(returns)], None)

    def image(self, index):
        path = self.frames[index][2]
        return cv2.imread(str(path)) if path is not None and path.is_file() else None

    def probe(self):
        sample, issues = [], []
        for i in sorted({0, self.num_frames//2, self.num_frames-1}):
            radar, _ = self.observations(i)
            frame = self.image(i)
            for key, value in (("radar", radar), ("image", frame)):
                if value is None:
                    issues.append({"index": i, "missing_or_unreadable": key})
            sample.append({"index": i, "radar_objects": len(radar) if radar is not None else None,
                           "vision_objects": None, **self.timing(i),
                           "image_size": [int(frame.shape[1]), int(frame.shape[0])] if frame is not None else None})
        return {"ok": not issues, "source": self.source, "samples": sample, "issues": issues}
