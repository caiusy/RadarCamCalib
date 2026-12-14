"""Extract measured Boreas intensity peaks for visual inspection only.

For a user-provided *local* copy of UTIAS ASRL's Boreas example sequence
boreas-2021-09-02-11-42 (CC BY 4.0). No downloads. Never fit/evaluate on
the projected pairs: they come from the very calibration being displayed.
See https://github.com/utiasASRL/pyboreas/blob/master/DATA_REFERENCE.md .
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from bisect import bisect_left

import cv2
import numpy as np

REF = "https://github.com/utiasASRL/pyboreas/blob/master/DATA_REFERENCE.md"
LICENSE = "https://github.com/utiasASRL/pyboreas/blob/master/DATA_LICENSE.md"
SEQUENCE = "boreas-2021-09-02-11-42"
SCHEMA = "boreas_intensity_peaks"
SOURCE = {"name": "Boreas · University of Toronto ASRL", "source": REF,
          "description": "FLIR Blackfly S + Navtech CIR204-H · CC BY 4.0 · 雷达强度峰，名义外参零高投影，未补偿运动，非目标或真值。",
          "sample_kind": "boreas_intensity_peaks"}


def read_pairs(root):
    cam = sorted(int(p.stem) for p in (root / "camera").glob("*.png") if p.stem.isdecimal())
    rad = sorted(int(p.stem) for p in (root / "radar").glob("*.png") if p.stem.isdecimal())
    if not cam or not rad:
        raise ValueError("Expected camera/<microseconds>.png and radar/<microseconds>.png")
    for rt in rad:
        pos = bisect_left(cam, rt)
        ct = min(cam[max(0, pos-1):pos+1], key=lambda t: abs(rt-t))
        if abs(rt-ct) > 50000:
            raise ValueError("Nearest camera timestamp exceeds 50 ms; supply the matching frame")
        yield rt, ct


def matrices(root):
    def mat(name):
        m = np.loadtxt(root / "calib" / (name+".txt"))
        if m.shape != (4, 4) or not np.isfinite(m).all():
            raise ValueError("Invalid calibration matrix: " + name)
        return m
    return mat("P_camera"), mat("T_camera_lidar") @ np.linalg.inv(mat("T_radar_lidar"))


def peaks(file, rt, P, T, width, height):
    a = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
    if a is None or a.dtype != np.uint8 or a.shape != (400, 3371):
        raise ValueError("Expected a 400 × 3371 Navtech CIR204-H polar PNG")
    stamp = np.ascontiguousarray(a[:, :8]).view("<i8").ravel()
    enc = np.ascontiguousarray(a[:, 8:10]).view("<u2").ravel()
    if stamp[199] != rt or not np.all(np.diff(stamp) > 0) or np.any(enc >= 5600):
        raise ValueError("Scan timing or azimuth is inconsistent")
    # Only for this older sequence. Later Boreas sensors use a different resolution.
    if not 1630597330000000 < rt < 1630598500000000:
        raise ValueError("This adapter is restricted to " + SEQUENCE)
    power = a[:, 11:]
    kernel = np.ones((3, 17), np.uint8)
    ring = np.concatenate([power[-1:], power, power[:1]])
    maximum = cv2.dilate(ring, kernel)[1:-1]
    az, bn = np.nonzero((power == maximum) & (power >= 64) & (a[:, 10:11] == 255))
    theta = enc[az].astype(float)*np.pi/2800.
    radius = bn*.0596 - .31
    forward, right = radius*np.cos(theta), radius*np.sin(theta)
    # Native radar X forward, Y right. Elevation is *not* measured.
    xyz1 = np.stack([forward, right, np.zeros_like(radius), np.ones_like(radius)])
    cam = T @ xyz1
    pix = P @ cam
    with np.errstate(invalid="ignore", divide="ignore"):
        u, v = pix[0]/pix[2], pix[1]/pix[2]
    mask = ((radius >= 3) & (radius <= 100) & (cam[2] > .1) &
            (u >= 0) & (u < width) & (v >= 0) & (v < height))
    idx = np.flatnonzero(mask)
    idx = idx[np.argsort(-power[az[idx],bn[idx]].astype(int),kind="stable")]
    returns, cloud = [], []
    seen = set()
    for j in idx:
        key = (int(az[j]), int(bn[j]))
        if any((key[0],key[1]+k) in seen for k in range(-8,9)):
            continue
        seen.add(key)
        uv = [float(u[j]), float(v[j])]
        strength = int(power[key])
        beam_time = int(stamp[az[j]])
        returns.append({"x": float(right[j]), "y": float(forward[j]), "power": strength,
                        "uv": uv, "beam_time_us": beam_time})
        cloud.append({"xyz": cam[:3,j].tolist(), "uv": uv, "power": strength,
                      "beam_time_us": beam_time})
        if len(returns) == 256:
            break
    return returns, cloud


def run(root, out):
    root = root.resolve()
    out = out.resolve()
    root.relative_to(out)  # All calibration image paths stay under the local manifest.
    P,T = matrices(root)
    pairs = list(read_pairs(root))
    if len(pairs)>64:
        raise ValueError("Supply a small curated raw subset of at most 64 pairs")
    if any((out/name).exists() for name in ("boreas_replay.json","scene.jsonl","scene.manifest.json","video.avi")):
        raise FileExistsError("Provide a fresh staging folder; existing exports are not overwritten")
    writer = None
    frames, scenes = [], []
    width, height = 2448, 2048
    try:
        for index,(rt,ct) in enumerate(pairs):
            f = root / "camera" / (str(ct)+".png")
            image = cv2.imread(str(f))
            if image is None or image.shape != (height,width,3):
                raise ValueError("Expected a 2448 × 2048 rectified Boreas camera image")
            if writer is None:
                writer = cv2.VideoWriter(str(out/"video.avi"),cv2.VideoWriter_fourcc(*"MJPG"),
                                         4.0,(width,height))
                if not writer.isOpened():
                    raise RuntimeError("MJPG AVI export is unavailable")
            writer.write(image)
            rs,cloud = peaks(root/"radar"/(str(rt)+".png"),rt,P,T,width,height)
            timing = {"camera_s":ct/1e6, "radar_s":rt/1e6, "skew_ms":(rt-ct)/1000.,
                      "alignment":"timestamp_pair"}
            frames.append({"radar_time_us":rt, "camera_time_us":ct,
                           "image":f.resolve().relative_to(out).as_posix(), "returns":rs})
            scenes.append({"frame_index":index, "timestamp":rt/1e6, "timing":timing,
                           "source":SCHEMA,"radar_cloud":cloud})
    finally:
        if writer is not None:
            writer.release()
    manifest = {"dataset":SOURCE,"source_size":[width,height],"video_fps":4.0,
                "camera":{"fx":float(P[0,0]),"fy":float(P[1,1]),
                          "cx":float(P[0,2]),"cy":float(P[1,2])},
                "near_m":3,"far_m":100,"sequence":SEQUENCE,"license":LICENSE,
                "projection":"nominal_extrinsics_zero_radar_elevation_no_motion_compensation"}
    def save(name,data):
        (out/name).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    save("boreas_replay.json", {"schema": "boreas-replay-v1", **manifest, "frames":frames})
    save("scene.manifest.json",manifest)
    (out/"scene.jsonl").write_text("".join(json.dumps(x, allow_nan=False)+"\n" for x in scenes),
                                   encoding="utf-8")
    print("frames",len(scenes),"visible peaks",[len(s["radar_cloud"]) for s in scenes],
          "radar minus camera [ms]", [s['timing']['skew_ms'] for s in scenes])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,help="Fresh private staging folder containing raw/{camera,radar,calib}")
    args=parser.parse_args()
    run(args.directory/"raw",args.directory)

