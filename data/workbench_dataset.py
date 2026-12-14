"""Adapters used by the web workbench; datasets stay on their host machine."""
from pathlib import Path

import cv2
import numpy as np

from data.data_models import RadarObject
from data.sync_dataset import SyncDataset
from vision.vision_models import VisionObject


class WorkbenchDataset:
    def __init__(self, root, sync_folder="sync", camera_tracks=None, video=None):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError("Dataset root must be an existing local directory")
        if not isinstance(sync_folder, str) or not sync_folder.strip():
            raise ValueError("sync_folder must be a non-empty directory name")
        self.native = (self.root / "radarTrack.npy").is_file() and not (self.root / sync_folder).is_dir()
        self.video = None
        self.current_index = 0
        self.radar_frames = None
        self.camera_frames = None
        self.camera_parameters = None
        if self.native:
            # Object arrays are only read from the user's trusted dataset paths.
            from data.es_meot_adapter import ESMeotDataset
            native = ESMeotDataset(self.root)
            self.radar_frames = native._array()
            if not isinstance(self.radar_frames, np.ndarray) or self.radar_frames.ndim != 1:
                raise ValueError("Expected a one-dimensional array of radar frames")
            self.num_frames = len(self.radar_frames)
            try:
                self.camera_parameters = native.camera_parameters()
            except FileNotFoundError:
                pass
            if camera_tracks:
                path = Path(camera_tracks).expanduser()
                if not path.is_file() or path.suffix.lower() != ".npy":
                    raise ValueError("Expected a trusted local .npy camera track file")
                self.camera_frames = np.load(path, allow_pickle=True)
                if not isinstance(self.camera_frames, np.ndarray) or not self.camera_frames.ndim:
                    raise ValueError("Expected a camera track array indexed by frame")
            if video:
                path = Path(video).expanduser().resolve()
                if not path.is_file() or path.suffix.lower() not in {".mp4", ".mov", ".mkv", ".avi", ".m4v"}:
                    raise ValueError("Expected a local MP4, MOV, MKV, AVI or M4V file")
                self.video = cv2.VideoCapture(str(path))
                if not self.video.isOpened():
                    self.video.release()
                    raise ValueError("Cannot open video")
        else:
            self.sync = SyncDataset()
            self.sync.load(self.root, sync_folder)
            self.num_frames = self.sync.num_frames
        if not self.num_frames:
            self.close()
            raise ValueError("Dataset contains no usable frames")

        self.source = self._describe()

    def _describe(self):
        """Report stream lengths, not proof of clock sync or ground truth."""
        warnings = []
        if self.native:
            kind = "es-meot"
            counts = {
                "radar": self.num_frames,
                "vision": len(self.camera_frames) if self.camera_frames is not None else 0,
                "image": max(0, int(self.video.get(cv2.CAP_PROP_FRAME_COUNT))) if self.video is not None else 0,
            }
            warnings.append("按帧索引对齐，未核验传感器时钟。")
        else:
            kind = "mock" if (self.root / "mock_dataset_config.json").is_file() else "sync"
            if kind == "mock":
                warnings.append("合成数据，仅用于演示和回归。")
            counts = {"radar": 0, "vision": 0, "image": 0}
            for frame in self.sync.sync_frames:
                types = {item.data_type for item in frame.sensor_data}
                for key, name in (("radar", "radar"), ("vision", "vision_detection"), ("image", "image")):
                    counts[key] += int(name in types)
        for key, name in (("radar", "雷达"), ("vision", "视觉检测"), ("image", "图像")):
            if counts[key] != self.num_frames:
                warnings.append(f"{name}帧数 {counts[key]}，数据集共 {self.num_frames} 帧。")
        return {
            "kind": kind, "frames": self.num_frames, "stream_frames": counts,
            "axis": "x/z (m)" if self.native else "x/y (m)",
            "alignment": "frame_index" if self.native else "sync_batch",
            "count_basis": "array_length/video_metadata" if self.native else "manifest_references",
            "warnings": warnings,
        }

    def probe(self):
        """Decode a bounded sample on this host, retaining no sensor contents."""
        samples, issues = [], []
        declared = self.source["stream_frames"]
        for index in sorted({0, self.num_frames // 2, self.num_frames - 1}):
            radar, vision = self.observations(index)
            image = self.image(index)
            for name, value in (("radar", radar), ("vision", vision), ("image", image)):
                if value is None and (name == "radar" or declared[name] > 0):
                    issues.append({"index": index, "missing_or_unreadable": name})
            samples.append({
                "index": index, "radar_objects": None if radar is None else len(radar),
                "vision_objects": None if vision is None else len(vision),
                "image_size": [int(image.shape[1]), int(image.shape[0])] if image is not None else None,
            })
        return {"ok": not issues, "source": self.source, "samples": samples, "issues": issues}

    def close(self):
        if self.video is not None:
            self.video.release()

    @property
    def current_frame(self):
        """Compatibility marker for the browser state; data is loaded lazily."""
        return self.current_index if self.num_frames else None

    def go_to(self, index):
        if not 0 <= int(index) < self.num_frames:
            return False
        self.current_index = int(index)
        if not self.native:
            self.sync.go_to(self.current_index)
        return True

    def objects(self, index):
        radar, vision = self.observations(index)
        return radar or [], vision or []

    def observations(self, index):
        """None means missing/unreadable; [] means a valid empty frame."""
        if not 0 <= index < self.num_frames:
            raise ValueError("Frame index is outside dataset")
        if not self.native:
            self.sync.go_to(index)
            radar, vision = self.sync.get_radar(), self.sync.get_vision()
            return radar.objects if radar else None, vision.objects if vision else None
        frame = self.radar_frames[index]
        if not isinstance(frame, dict) or "data" not in frame:
            raise ValueError(f"Invalid radar frame at index {index}")
        radar = [RadarObject(
            track_id=obj["id"], obj_class="vehicle", x=float(obj["x"]), y=float(obj["z"]),
            speed_x=float(obj.get("vx", 0)), speed_y=float(obj.get("vz", 0)),
        ) for obj in frame.get("data", [])]
        vision = None
        if self.camera_frames is not None and index < len(self.camera_frames):
            frame = self.camera_frames[index]
            if frame is None:
                return radar, None
            vision = []
            # Official ES-MEOT ByteTrack arrays use a dict with boxes/ids;
            # older exports may contain one dict per detection.
            if isinstance(frame, dict) and "boxes" in frame:
                boxes = np.asarray(frame.get("boxes", []), dtype=float).reshape(-1, 4)
                ids = np.asarray(frame.get("ids", []), dtype=object)
                scores = np.asarray(frame.get("scores", []), dtype=float)
                for i, box in enumerate(boxes):
                    vision.append(VisionObject(i, int(ids[i]) if i < len(ids) else i,
                                               "vehicle", box.tolist(),
                                               float(scores[i]) if i < len(scores) else 0.0))
            else:
                for i, obj in enumerate(frame):
                    bbox = np.asarray(obj["bbox"], dtype=float).reshape(4).tolist()
                    vision.append(VisionObject(i, int(obj.get("id", i)), "vehicle", bbox,
                                               float(obj.get("score", 0.0))))
        return radar, vision

    def image(self, index):
        if not 0 <= index < self.num_frames:
            raise ValueError("Frame index is outside dataset")
        if self.native:
            if self.video is None:
                return None
            self.video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = self.video.read()
            return image if ok else None
        self.sync.go_to(index)
        frame = self.sync.get_image()
        return frame.image if frame else None

    def timestamp(self, index):
        if self.native:
            return float(self.radar_frames[index]["time"])
        self.sync.go_to(index)
        frame = self.sync.current_frame
        return frame.sensors[0].time_stamp if frame.sensors else None
