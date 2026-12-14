"""Self-contained simulated road scene; no captured or external material."""
from functools import lru_cache
import math

import cv2
import numpy as np

from data.data_models import RadarObject
from vision.vision_models import VisionObject


_WIDTH, _HEIGHT = 1280, 720
_DT_MS = 80
_FRAMES = 96
_CAM_GAP = (38, 39)
_RAD_GAP = (63,)
# (lateral metres, starting range in metres, forward speed m/s, colour BGR)
_VEHICLES = (
    (-5.1, 13.5, 5.8, (109, 167, 242)),
    (-1.85, 23.0, 5.4, (174, 205, 223)),
    (1.8, 34.0, -1.85, (174, 102, 55)),
    (5.2, 46.0, -2.65, (93, 102, 207)),
    (-2.0, 56.0, 4.9, (172, 206, 167)),
    (5.1, 75.0, -2.6, (138, 162, 219)),
)
_CLIP = cv2.LINE_AA


def _project(x, y):
    return 640 + 1200 * x / (y + 10), 230 + 10500 / (y + 10)


def _position(index, track):
    x0, y0, speed, _ = _VEHICLES[track]
    return x0 + .16 * math.sin(index / 17 + track), y0 + speed * index * _DT_MS / 1000


def _point(value):
    return tuple(round(v) for v in value)


def _panel(canvas, xy, text, color):
    x, y = xy
    canvas[y:y + 27, x:x + 252] = (28, 24, 18)
    cv2.putText(canvas, text, (x + 9, y + 18), cv2.FONT_HERSHEY_SIMPLEX, .46, color, 1, _CLIP)


@lru_cache(maxsize=1)
def _background():
    image = np.empty((_HEIGHT, _WIDTH, 3), dtype=np.uint8)
    for j in range(_HEIGHT):
        t = min(1, j / 320)
        image[j, :] = (int(65 + 80*t), int(46 + 63*t), int(30 + 50*t))
    rng = np.random.default_rng(374821)
    # Procedural skyline, verge, road markings and roadside posts.
    for j in range(33):
        x = j * 43 - 10
        height = int(rng.integers(18, 87))
        y = 318 - height
        tint = int(rng.integers(42, 64))
        cv2.rectangle(image, (x, y), (x + int(rng.integers(21, 55)), 318),
                      (tint + 20, tint + 9, tint), -1)
        for y2 in range(y + 7, 309, 11):
            if (x + y2) % 4 == 0:
                cv2.line(image, (x + 7, y2), (x + 11, y2), (103, 132, 143), 1, _CLIP)
    cv2.rectangle(image, (0, 318), (_WIDTH, _HEIGHT), (57, 68, 58), -1)
    for i in range(55):
        x = int(rng.integers(0, _WIDTH))
        y = int(rng.integers(324, 680))
        w = int(rng.integers(5, 30))
        cv2.ellipse(image, (x, y), (w, max(1, w//6)), 0, 0, 360, (63, 77, 67), -1, _CLIP)
    def strip(a, b, color):
        poly = np.array([_point(_project(x, y)) for x, y in ((a, 6.5), (b, 6.5), (b, 108), (a, 108))])
        cv2.fillConvexPoly(image, poly, color, _CLIP)
    strip(-8.4, 8.4, (135, 124, 104))
    strip(-7.7, 7.7, (62, 60, 54))
    strip(-.08, .08, (123, 182, 201))
    for x in (-7.4, 7.4):
        strip(x - .05, x + .05, (198, 201, 188))
    for x in (-3.65, 3.65):
        for y in range(9, 101, 9):
            p = np.array([_point(_project(a, b)) for a, b in ((x-.04,y),(x+.04,y),(x+.04,y+4),(x-.04,y+4))])
            cv2.fillConvexPoly(image, p, (162, 169, 160), _CLIP)
    for x in (-8.0, 8.0):
        for y in (10, 19, 29, 39, 52, 67, 84, 101):
            u, v = _point(_project(x, y))
            h = round(570 / (y + 5))
            cv2.line(image, (u,v), (u,v-h), (194, 198, 178), max(1, h//8), _CLIP)
            cv2.circle(image, (u,v-h), max(1,h//9), (103, 185, 237), -1, _CLIP)
    image.setflags(write=False)
    return image


def _dimensions(y, track):
    size = 1.24 if track in (1, 4) else 1.0
    return 2050 * size / (y + 10), 1250 * size / (y + 10)


def _car(canvas, u, v, w, h, main):
    ux, vy = round(u), round(v)
    w, h = round(w), round(h)
    cv2.ellipse(canvas, (ux+2, vy+1), (w//2+2, max(2, h//7)), 0, 0, 360, (36, 36, 34), -1, _CLIP)
    def poly(fracs, color):
        contour = np.array([(round(ux+x*w), round(vy+y*h)) for x,y in fracs])
        cv2.fillConvexPoly(canvas, contour, color, _CLIP)
    dark = tuple(round(c*.55) for c in main)
    light = tuple(min(255, round(c*1.15+12)) for c in main)
    poly([(-.48,-.05),(-.52,-.46),(-.34,-.7),(-.22,-.92),(.23,-.92),(.35,-.7),(.52,-.46),(.48,-.05)], dark)
    poly([(-.50,-.30),(-.34,-.7),(-.22,-.92),(.23,-.92),(.35,-.7),(.50,-.30)], main)
    poly([(-.32,-.66),(-.2,-.87),(.2,-.87),(.32,-.66)], (75, 83, 76))
    poly([(-.35,-.58),(.35,-.58),(.44,-.35),(-.44,-.35)], light)
    cv2.line(canvas, (ux-w//3,vy-h//4),(ux+w//3,vy-h//4),(121,120,110),1,_CLIP)
    for side in (-1, 1):
        cv2.circle(canvas,(round(ux+side*.36*w),round(vy-.22*h)),max(1,w//19),(180,225,255),-1,_CLIP)


class SyntheticWorkbenchDataset:
    native = False
    root = None
    num_frames = _FRAMES
    time_source = "simulated_clock"
    time_unit = "ms"

    def __init__(self):
        self.current_index = 0
        self.source = {
            "kind": "demo", "label": "城市道路 · 合成演示", "frames": self.num_frames,
            "stream_frames": {"radar": _FRAMES-len(_RAD_GAP), "vision": _FRAMES-len(_CAM_GAP),
                              "image": _FRAMES-len(_CAM_GAP)},
            "axis": "x/y (m)", "alignment": "simulated_clock", "count_basis": "generator",
            "warnings": ["程序独立生成。故意模拟相机与雷达缺帧，不代表实测精度。"],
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
        return index * _DT_MS

    def observations(self, index):
        radar, vision = [], []
        for k, (_, _, speed, _) in enumerate(_VEHICLES):
            x, y = _position(index, k)
            rx = x + .043 * math.sin(index * .27 + k)
            ry = y + .086 * math.cos(index * .19 + k)
            radar.append(RadarObject(101+k, "vehicle", rx, ry, abs(speed), 0, speed))
            u, v = _project(x, y)
            u += .8 * math.sin(index * .38 + k)
            v += .7 * math.cos(index * .23 + k)
            w, h = _dimensions(y, k)
            box = [u - w/2, v - h, u + w/2, v]
            if index % 23 != 18 or k != 2:
                vision.append(VisionObject(k, 301+k, "vehicle", box, .96))
        return (None if index in _RAD_GAP else radar,
                None if index in _CAM_GAP else vision)

    def image(self, index):
        if index in _CAM_GAP:
            return None
        canvas = _background().copy()
        order = sorted(range(len(_VEHICLES)), key=lambda k: _position(index, k)[1], reverse=True)
        for k in order:
            x, y = _position(index, k)
            u, v = _project(x, y)
            _car(canvas, u, v, *_dimensions(y, k), _VEHICLES[k][3])
        _panel(canvas, (18, 18), "SYNTHETIC  /  ROAD LAB", (224, 205, 159))
        _panel(canvas, (18, 50), f"INDEX {index:02d}   T+{self.timestamp(index)/1000:05.2f}s", (200, 195, 176))
        return canvas

    def starter_pairs(self):
        pairs = []
        for index in (0, 28):
            radar, vision = self.observations(index)
            for r, q in zip(radar, vision):
                u, v = q.bottom_center
                if len(pairs) in (4, 10):
                    u += 32
                    v -= 19
                pairs.append({"radar_x": r.x, "radar_y": r.y, "image_u": u, "image_v": v})
        return pairs
