"""
Retro Lens v4 - Real-time Hand Gesture Filter Pipeline

Dependensi:  pip install opencv-python mediapipe numpy

Mode:
  2D QUAD : portal bersudut lancip di antara ibu jari & telunjuk
            - 2 tangan (ibu jari + telunjuk): segi empat; putar / turunkan satu tangan -> berubah jadi PITA (bowtie)
            - 1 tangan: persegi panjang yang ikut berputar mengikuti arah tangan
  3D MESH : 2 tangan: 4 jari tiap tangan (ibu jari, telunjuk, tengah, manis) = 8 sudut kubus,
            tiap sisi kubus memakai filter berbeda (kubus kaca: ke-8 sudut selalu ikut terlihat). 1 tangan: portal di ujung 4 jari.
            Kelingking TIDAK membentuk bentuk, hanya untuk ganti filter

Gesture:
  Cubit (ibu jari + kelingking) : filter berikutnya
  Kepal dua tangan              : ganti mode

Keyboard:
  C  ganti mode          N / P  filter berikutnya / sebelumnya
  S  simpan foto         F      layar penuh on/off
  V  isi layar (crop) / muat (letterbox)
  L  landmark on/off     H      HUD on/off
  Q / Esc  keluar
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np

Point = Tuple[int, int]
Filter = Callable[[np.ndarray], np.ndarray]

TIP_IDS = (4, 8, 12, 16, 20)
HAND_CONNECTIONS = tuple(mp.solutions.hands.HAND_CONNECTIONS)


# =============================================================================
# Konfigurasi
# =============================================================================
@dataclass
class Config:
    # Kamera
    cam_index: int = 0
    cam_width: int = 1280
    cam_height: int = 720
    cam_fps: int = 30
    mirror: bool = True

    # Jendela / tampilan
    window_name: str = "Retro Lens"
    start_fullscreen: bool = True
    fill_screen: bool = True
    show_hud: bool = True
    show_landmarks: bool = True
    ref_width: float = 1280.0

    # Deteksi & gesture
    detect_conf: float = 0.7
    track_conf: float = 0.7
    pinch_ratio: float = 0.38
    fist_ratio: float = 1.35
    filter_cooldown_sec: float = 0.30
    mode_cooldown_sec: float = 1.2

    # Bentuk portal
    smooth_min: float = 0.30          # kehalusan dasar landmark (kecil = halus, tapi lag)
    smooth_gain: float = 3.0          # makin cepat tangan bergerak, makin responsif
    min_portal_area: float = 600.0    # luas minimum (px^2 pada resolusi acuan)


class Mode(Enum):
    QUAD = ("2D QUAD", (70, 175, 255))
    MESH = ("3D MESH", (235, 130, 200))

    @property
    def label(self) -> str:
        return self.value[0]

    @property
    def color(self) -> Tuple[int, int, int]:
        return self.value[1]

    def next(self) -> "Mode":
        members = list(Mode)
        return members[(members.index(self) + 1) % len(members)]


# =============================================================================
# Filter
# =============================================================================
# Pola tekstur dikunci ke koordinat LAYAR (bukan ke bentuk portal), jadi tidak "berenang" saat tangan bergerak.
_STATE = {"scale": 1.0, "ox": 0, "oy": 0}
_RNG = np.random.default_rng()
_LUTS: Dict[tuple, np.ndarray] = {}


def _px(n: float) -> int:
    """Ukuran piksel pola, diskalakan terhadap resolusi kamera."""
    return max(1, int(round(n * _STATE["scale"])))


def _gray01(roi: np.ndarray) -> np.ndarray:
    """Abu-abu 0..1 dengan kontras dimaksimalkan, supaya warna & tekstur selalu tampak jelas."""
    return cv2.equalizeHist(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 255.0


def _coords(h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    gx = (np.arange(w, dtype=np.int32) + _STATE["ox"])[None, :]
    gy = (np.arange(h, dtype=np.int32) + _STATE["oy"])[:, None]
    return gx, gy


def _ramp(g: np.ndarray, stops: tuple) -> np.ndarray:
    """Gradasi warna (BGR) berdasarkan nilai 0..1 -> array float32 (h, w, 3)."""
    lut = _LUTS.get(stops)
    if lut is None:
        pos = [p for p, _ in stops]
        lut = np.stack([np.interp(np.linspace(0, 1, 256), pos, [c[i] for _, c in stops]) for i in range(3)], axis=1)
        lut = lut.astype(np.float32)
        _LUTS[stops] = lut
    return lut[np.clip(g * 255.0, 0, 255).astype(np.uint8)]


def _cell_sample(img: np.ndarray, c: int, gx: np.ndarray, gy: np.ndarray, h: int, w: int) -> np.ndarray:
    """Nilai rata-rata tiap sel (c x c) pada grid layar, dipetakan kembali ke tiap piksel."""
    blurred = cv2.blur(img, (c, c))
    cy = np.clip((gy // c) * c + c // 2 - _STATE["oy"], 0, h - 1)
    cx = np.clip((gx // c) * c + c // 2 - _STATE["ox"], 0, w - 1)
    return blurred[cy, cx]


def _round_dot(c: int, gx: np.ndarray, gy: np.ndarray, radius) -> np.ndarray:
    lx = (gx % c) - (c - 1) / 2.0
    ly = (gy % c) - (c - 1) / 2.0
    return np.clip(radius - np.hypot(lx, ly) + 0.5, 0.0, 1.0)[..., None]


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0, 255).astype(np.uint8)


SUNSET = ((0.0, (160, 40, 120)), (0.5, (100, 60, 255)), (1.0, (60, 215, 255)))
OCEAN = ((0.0, (90, 25, 0)), (0.5, (225, 165, 25)), (1.0, (255, 255, 205)))
GOLD_PAPER = ((0.0, (60, 150, 205)), (1.0, (200, 238, 252)))
COOL = ((0.0, (255, 230, 40)), (1.0, (255, 40, 255)))
ICE = ((0.0, (95, 40, 10)), (0.5, (240, 190, 110)), (1.0, (255, 250, 240)))
GAMEBOY = np.array([(15, 56, 15), (48, 98, 48), (15, 172, 139), (15, 188, 155)], dtype=np.uint8)
BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) / 16.0


class FilterBank:
    """Setiap filter: warna sendiri + tekstur sendiri."""

    @staticmethod
    def sunset_dots(roi: np.ndarray) -> np.ndarray:
        """Titik halftone senja: ungu -> merah -> kuning, titik besar di area terang."""
        h, w = roi.shape[:2]
        if h < 8 or w < 8:
            return roi
        c = _px(12)
        gx, gy = _coords(h, w)
        cg = _cell_sample(_gray01(roi), c, gx, gy, h, w)
        a = _round_dot(c, gx, gy, (0.14 + 0.86 * cg) * c * 0.64)
        bg = np.array((70, 15, 45), dtype=np.float32)
        return _u8(bg * (1 - a) + _ramp(cg, SUNSET) * a)

    @staticmethod
    def ocean_scan(roi: np.ndarray) -> np.ndarray:
        """Layar CRT biru laut: garis pindai + pita cahaya yang bergulir."""
        h, w = roi.shape[:2]
        if h < 4 or w < 4:
            return roi
        _, gy = _coords(h, w)
        p = _px(4)
        line = np.where((gy % p) < max(1, p // 2), 1.0, 0.42)
        band = 0.14 * np.sin(gy * (2 * np.pi / (p * 45)) - time.time() * 3.0)
        return _u8(_ramp(_gray01(roi), OCEAN) * (line + band)[..., None])

    @staticmethod
    def gold_hatch(roi: np.ndarray) -> np.ndarray:
        """Ukiran emas: arsiran silang seperti gambar pena pada kertas emas."""
        h, w = roi.shape[:2]
        if h < 8 or w < 8:
            return roi
        g = _gray01(cv2.GaussianBlur(roi, (0, 0), 1.2))
        gx, gy = _coords(h, w)
        p = _px(7)
        t = max(1, int(round(p * 0.3)))
        d = 1.0 - g
        ink = ((((gx + gy) % p) < t) & (d > 0.2)) | ((((gx - gy) % p) < t) & (d > 0.45)) | (((gy % p) < t) & (d > 0.72))
        out = np.where(ink[..., None], np.array((15, 30, 60), dtype=np.float32), _ramp(g, GOLD_PAPER))
        return cv2.GaussianBlur(_u8(out), (3, 3), 0.6)

    @staticmethod
    def led_cool(roi: np.ndarray) -> np.ndarray:
        """Layar LED: lampu bulat cyan -> magenta di atas latar gelap."""
        h, w = roi.shape[:2]
        if h < 8 or w < 8:
            return roi
        c = _px(11)
        gx, gy = _coords(h, w)
        cg = _cell_sample(_gray01(roi), c, gx, gy, h, w)
        a = _round_dot(c, gx, gy, c * 0.44)
        lit = _ramp(cg, COOL) * (0.3 + 0.7 * cg)[..., None]
        return _u8(np.array((16, 8, 12), dtype=np.float32) * (1 - a) + lit * a)

    @staticmethod
    def gameboy(roi: np.ndarray) -> np.ndarray:
        """Konsol jadul: 4 warna hijau + dithering berpetak."""
        h, w = roi.shape[:2]
        if h < 4 or w < 4:
            return roi
        b = _px(3)
        gx, gy = _coords(h, w)
        cg = _cell_sample(_gray01(roi), b, gx, gy, h, w)
        thr = BAYER4[(gy // b) % 4, (gx // b) % 4]
        idx = np.clip(np.floor(cg * 3.0 + (thr - 0.5) + 0.5), 0, 3).astype(np.int32)
        return GAMEBOY[idx]

    @staticmethod
    def candy(roi: np.ndarray) -> np.ndarray:
        """Permen: garis diagonal pink-putih, makin terang makin tebal."""
        h, w = roi.shape[:2]
        if h < 4 or w < 4:
            return roi
        g = _gray01(cv2.GaussianBlur(roi, (0, 0), 2))
        gx, gy = _coords(h, w)
        p = _px(16)
        u = ((gx + gy) % p).astype(np.float32) / p
        a = np.clip((0.1 + 0.8 * g - u) * p * 0.5 + 0.5, 0.0, 1.0)[..., None]
        white = np.array((245, 248, 255), dtype=np.float32)
        pink = np.array((150, 40, 255), dtype=np.float32)
        return _u8((white * (1 - a) + pink * a) * (0.85 + 0.15 * g)[..., None])

    @staticmethod
    def topo(roi: np.ndarray) -> np.ndarray:
        """Peta kontur: pita warna pelangi dipisah garis kontur hitam."""
        h, w = roi.shape[:2]
        if h < 8 or w < 8:
            return roi
        g = _gray01(cv2.GaussianBlur(roi, (0, 0), 2))
        n = 9
        lbl = np.minimum((g * n).astype(np.uint8), n - 1)
        cmap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
        out = cv2.applyColorMap((lbl.astype(np.float32) / (n - 1) * 255).astype(np.uint8), cmap)
        edge = cv2.morphologyEx(lbl, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        k = _px(2) + 1
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        out[edge] = (25, 20, 25)
        return out

    @staticmethod
    def frost(roi: np.ndarray) -> np.ndarray:
        """Es beku: biru-putih dengan butiran salju yang berkilau."""
        h, w = roi.shape[:2]
        if h < 4 or w < 4:
            return roi
        base = _ramp(_gray01(roi), ICE) + _RNG.standard_normal((h, w), dtype=np.float32)[..., None] * 26.0
        out = _u8(base)
        sparkle = (_RNG.random((h, w)) < 0.0025).astype(np.uint8)
        out[cv2.dilate(sparkle, np.ones((3, 3), np.uint8)) > 0] = 255
        return out

    @staticmethod
    def lava(roi: np.ndarray) -> np.ndarray:
        """Lava panas: warna inferno dengan gelombang panas yang naik."""
        h, w = roi.shape[:2]
        if h < 4 or w < 4:
            return roi
        g = _gray01(cv2.GaussianBlur(roi, (0, 0), 1.5))
        _, gy = _coords(h, w)
        g2 = np.clip(g + 0.22 * np.sin(2 * np.pi * gy / _px(10) + time.time() * 4.0 + g * 5.0), 0.0, 1.0)
        return cv2.applyColorMap((g2 * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    @staticmethod
    def line_art(roi: np.ndarray) -> np.ndarray:
        """Cetakan uang kertas: garis bergelombang ungu, makin gelap makin tebal."""
        h, w = roi.shape[:2]
        if h < 8 or w < 8:
            return roi
        g = _gray01(cv2.GaussianBlur(roi, (0, 0), 1.0))
        gx, gy = _coords(h, w)
        p = _px(7)
        wave = 2.0 * _STATE["scale"] * np.sin(gx * 0.035)
        fy = ((gy + wave) % p) - p / 2.0
        a = np.clip((1.0 - g) * p * 0.95 / 2.0 - np.abs(fy) + 0.5, 0.0, 1.0)[..., None]
        ink = np.array((150, 40, 110), dtype=np.float32)
        paper = np.array((225, 240, 250), dtype=np.float32)
        return _u8(paper * (1 - a) + ink * a)

    @staticmethod
    def mosaic(roi: np.ndarray) -> np.ndarray:
        """Kaca patri: ubin persegi warna plasma, tiap ubin sedikit berbeda terangnya."""
        h, w = roi.shape[:2]
        if h < 8 or w < 8:
            return roi
        c = _px(15)
        gx, gy = _coords(h, w)
        cg = _cell_sample(_gray01(roi), c, gx, gy, h, w)
        col = cv2.applyColorMap((cg * 255).astype(np.uint8), cv2.COLORMAP_PLASMA).astype(np.float32)
        ci, cj = (gx // c).astype(np.int64), (gy // c).astype(np.int64)
        jitter = 0.86 + 0.26 * (((ci * 73856093) ^ (cj * 19349663)) & 255).astype(np.float32) / 255.0
        out = _u8(col * jitter[..., None])
        gw = max(1, c // 9)
        out[((gx % c) < gw) | ((gy % c) < gw)] = (30, 15, 30)
        return out


# Urutan dibuat agar filter yang bersebelahan berbeda warna & tekstur (dipakai untuk sisi-sisi kubus)
FILTERS: Dict[str, Filter] = {
    "sunset-dots": FilterBank.sunset_dots,
    "ocean-scan": FilterBank.ocean_scan,
    "gold-hatch": FilterBank.gold_hatch,
    "led-cool": FilterBank.led_cool,
    "gameboy": FilterBank.gameboy,
    "candy": FilterBank.candy,
    "topo": FilterBank.topo,
    "frost": FilterBank.frost,
    "lava": FilterBank.lava,
    "line-art": FilterBank.line_art,
    "mosaic": FilterBank.mosaic,
}
FILTER_NAMES: List[str] = list(FILTERS)


# =============================================================================
# Geometri bentuk portal
# =============================================================================
class Shapes:
    @staticmethod
    def is_hand_rotated(thumb: Point, index: Point, scale: float = 1.0, keep: bool = False) -> bool:
        """Pasangan ibu jari-telunjuk 'terputar' (telunjuk di bawah / jari mendatar) -> bentuk jadi pita.
        keep=True: ambang dilonggarkan (histeresis) agar pita tidak berkedip di batas."""
        dx, dy = index[0] - thumb[0], index[1] - thumb[1]
        f = 0.6 if keep else 1.0
        return (dy > 25 * scale * f) or (abs(dx) > abs(dy) * (0.95 if keep else 1.1))

    @staticmethod
    def order_quad(pts: Sequence[Point], bowtie: bool = False) -> np.ndarray:
        """Segi empat biasa, atau pita (diagonal menyilang) jika bowtie=True."""
        arr = np.array(pts, dtype=np.float32)
        xs = arr[np.argsort(arr[:, 0])]
        left = xs[:2][np.argsort(xs[:2, 1])]
        right = xs[2:][np.argsort(xs[2:, 1])]
        order = [left[0], right[1], right[0], left[1]] if bowtie else [left[0], right[0], right[1], left[1]]
        return np.array(order, dtype=np.int32)

    @staticmethod
    def signed_area(poly: np.ndarray) -> float:
        x, y = poly[:, 0], poly[:, 1]
        return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    @staticmethod
    def order_by_angle(pts: Sequence[Sequence[float]]) -> np.ndarray:
        """Urutkan titik berdasarkan sudut terhadap titik pusat -> poligon sederhana (tidak menyilang)."""
        arr = np.asarray(pts, dtype=np.float64)
        c = arr.mean(axis=0)
        return arr[np.argsort(np.arctan2(arr[:, 1] - c[1], arr[:, 0] - c[0]))]

    @staticmethod
    def oriented_rect(a: np.ndarray, b: np.ndarray, axis: np.ndarray) -> Optional[np.ndarray]:
        """Persegi panjang dengan diagonal a-b, sisinya sejajar `axis` (arah tangan)."""
        n = float(np.linalg.norm(axis))
        if n < 1e-6:
            return None
        u = axis / n
        v = np.array([-u[1], u[0]])
        d = b - a
        du, dv = float(d @ u), float(d @ v)
        return np.array([a, a + u * du, b, a + v * dv], dtype=np.float64)


# =============================================================================
# Tangan: tracking + gesture
# =============================================================================
@dataclass
class Hand:
    pts: np.ndarray      # (21, 3) piksel; sudah dihaluskan antar frame
    palm: float
    is_fist: bool
    is_pinch: bool

    @property
    def tips(self) -> List[Point]:
        return [(int(self.pts[i, 0]), int(self.pts[i, 1])) for i in TIP_IDS]

    @classmethod
    def from_landmarks(cls, landmarks, w: int, h: int, cfg: Config) -> "Hand":
        pts = np.array([[l.x * w, l.y * h, l.z * w] for l in landmarks], dtype=np.float64)
        palm = max(float(np.linalg.norm(pts[0, :2] - pts[9, :2])), 1.0)
        tip_dist = float(np.linalg.norm(pts[[8, 12, 16, 20], :2] - pts[0, :2], axis=1).mean())
        is_fist = tip_dist / palm < cfg.fist_ratio
        pinch = float(np.linalg.norm(pts[4, :2] - pts[20, :2])) / palm < cfg.pinch_ratio
        return cls(pts, palm, is_fist, pinch and not is_fist)


class HandTracker:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._prev: Optional[List[np.ndarray]] = None
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=cfg.detect_conf,
            min_tracking_confidence=cfg.track_conf,
        )

    def _smooth(self, hands: List[Hand]) -> None:
        """EMA adaptif: pelan = halus (hilangkan getar), cepat = responsif (tidak ketinggalan)."""
        cfg = self.cfg
        if self._prev is None or len(self._prev) != len(hands):
            self._prev = [h.pts.copy() for h in hands]
            return
        for i, h in enumerate(hands):
            speed = np.linalg.norm(h.pts[:, :2] - self._prev[i][:, :2], axis=1) / h.palm
            a = np.clip(cfg.smooth_min + cfg.smooth_gain * speed, cfg.smooth_min, 1.0)[:, None]
            h.pts = a * h.pts + (1.0 - a) * self._prev[i]
            self._prev[i] = h.pts.copy()

    def detect(self, bgr: np.ndarray) -> List[Hand]:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self._hands.process(rgb)
        if not res.multi_hand_landmarks:
            self._prev = None
            return []
        hands = [Hand.from_landmarks(hl.landmark, w, h, self.cfg) for hl in res.multi_hand_landmarks]
        hands.sort(key=lambda x: x.pts[9, 0])  # kiri -> kanan
        self._smooth(hands)
        return hands

    def close(self) -> None:
        self._hands.close()


# =============================================================================
# Renderer portal
# =============================================================================
def render_portal(frame: np.ndarray, shape: np.ndarray, filter_fn: Filter, source: np.ndarray,
                  accent: Tuple[int, int, int], min_area: float, alpha: float = 1.0) -> None:
    """Isi poligon dengan hasil filter (tepi anti-alias lewat alpha), tanpa garis tepi."""
    H, W = frame.shape[:2]
    poly = np.asarray(shape, dtype=np.int32)
    if len(poly) < 3:
        return

    m = 2  # margin kecil untuk tepi anti-alias
    x, y, w, h = cv2.boundingRect(poly)
    x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
    if x1 - x0 <= 10 or y1 - y0 <= 10:
        return

    local = poly - np.array([x0, y0], dtype=np.int32)
    roi = frame[y0:y1, x0:x1]

    # Isi: alpha lembut di tepi (tanpa efek bergerigi)
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [local], 255, cv2.LINE_AA)
    if cv2.countNonZero(mask) < min_area:   # luas nyata (benar juga untuk pita yang menyilang)
        return
    _STATE["ox"], _STATE["oy"] = x0, y0   # pola tekstur menempel ke layar
    processed = filter_fn(source[y0:y1, x0:x1].copy())
    a = (mask.astype(np.float32) * (alpha / 255.0))[..., None]
    blended = roi.astype(np.float32) * (1.0 - a) + processed.astype(np.float32) * a
    roi[:] = np.clip(blended, 0, 255).astype(np.uint8)


def render_cuboid(frame: np.ndarray, front: np.ndarray, back: np.ndarray, front_fn: Filter, back_fn: Filter,
                  side_fns: Sequence[Filter], source: np.ndarray, accent: Tuple[int, int, int],
                  min_area: float) -> None:
    """Kubus 'kaca' dari 8 titik jari: keenam sisi digambar (belakang dulu), tiap sisi filter berbeda.
    Sisi yang menghadap kita dibuat sedikit tembus pandang, jadi sudut yang tersembunyi tetap terlihat."""
    front_area = Shapes.signed_area(front)
    if abs(front_area) < min_area:
        return

    sides = []
    for j in range(4):
        j2 = (j + 1) % 4
        quad = np.round(np.array([front[j], front[j2], back[j2], back[j]], dtype=np.float64)).astype(np.int32)
        sides.append((j, quad, Shapes.signed_area(quad.astype(np.float64)) * front_area < 0))

    small = min_area * 0.1
    glass = 0.75
    render_portal(frame, np.round(back).astype(np.int32), back_fn, source, accent, small)   # sisi belakang
    for j, quad, visible in sides:
        if not visible:                                                                      # sisi samping tersembunyi
            render_portal(frame, quad, side_fns[j], source, accent, small)
    for j, quad, visible in sides:
        if visible:                                                                          # sisi samping terlihat
            render_portal(frame, quad, side_fns[j], source, accent, small, glass)
    render_portal(frame, np.round(front).astype(np.int32), front_fn, source, accent, min_area, glass)


# =============================================================================
# HUD
# =============================================================================
class Toast:
    FADE = 0.35

    def __init__(self) -> None:
        self.text = ""
        self._until = 0.0

    def show(self, text: str, duration: float = 1.6) -> None:
        self.text = text
        self._until = time.time() + duration

    def alpha(self) -> float:
        remaining = self._until - time.time()
        return 0.0 if remaining <= 0 else float(min(1.0, remaining / self.FADE))


@dataclass
class HudState:
    mode: Mode
    mode_label: str
    filter_names: Sequence[str]
    active: int
    fps: float
    n_hands: int
    toast: str = ""
    toast_alpha: float = 0.0


class Hud:
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_B = cv2.FONT_HERSHEY_DUPLEX
    PANEL = (30, 27, 25)
    TEXT = (246, 246, 246)
    MUTED = (190, 190, 190)
    DARK = (24, 24, 24)

    CONTROLS = "C mode    N/P filter    S foto    F layar penuh    V fit/fill    L landmark    H HUD    Q keluar"
    IDLE_HINT = "Tunjukkan tangan ke kamera   |   Cubit ibu jari + kelingking: ganti filter   |   Kepal dua tangan: ganti mode"
    MODE_HINTS = {
        Mode.QUAD: "2 tangan: portal ibu jari & telunjuk (putar / turunkan satu tangan = pita)   |   1 tangan: portal mengikuti arah tangan",
        Mode.MESH: "2 tangan: 4 jari tiap tangan = kubus kaca 8 sudut, tiap sisi beda filter   |   kelingking hanya ganti filter",
    }

    @staticmethod
    def _size(text: str, scale: float, thickness: int, font: int) -> Tuple[int, int]:
        (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
        return w, h

    def _text(self, img, text, org, scale, color, thickness=1, font=None, shadow=False) -> None:
        font = self.FONT if font is None else font
        if shadow:
            cv2.putText(img, text, (org[0] + 1, org[1] + 1), font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
        cv2.putText(img, text, org, font, scale, color, thickness, cv2.LINE_AA)

    @staticmethod
    def _rounded_rect(img, p1, p2, color, radius, alpha=1.0) -> None:
        H, W = img.shape[:2]
        x1, y1 = p1
        x2, y2 = p2
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if cx2 <= cx1 or cy2 <= cy1:
            return
        roi = img[cy1:cy2, cx1:cx2]
        layer = roi.copy()
        r = int(max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2)))
        ax, ay, bx, by = x1 - cx1, y1 - cy1, x2 - cx1 - 1, y2 - cy1 - 1
        cv2.rectangle(layer, (ax + r, ay), (bx - r, by), color, -1, cv2.LINE_AA)
        cv2.rectangle(layer, (ax, ay + r), (bx, by - r), color, -1, cv2.LINE_AA)
        for cx, cy in ((ax + r, ay + r), (bx - r, ay + r), (ax + r, by - r), (bx - r, by - r)):
            cv2.circle(layer, (cx, cy), r, color, -1, cv2.LINE_AA)
        cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0, dst=roi)

    def _fit_scale(self, text: str, scale: float, max_w: int, font: int) -> float:
        while scale > 0.25 and self._size(text, scale, 1, font)[0] > max_w:
            scale *= 0.92
        return scale

    def _centered(self, img, text, baseline_y, scale, color, max_w) -> int:
        scale = self._fit_scale(text, scale, max_w, self.FONT)
        w, h = self._size(text, scale, 1, self.FONT)
        self._text(img, text, ((img.shape[1] - w) // 2, baseline_y), scale, color, 1, shadow=True)
        return h

    def _top_left(self, img, s: float, st: HudState) -> None:
        pad, ip = int(18 * s), int(14 * s)
        accent = st.mode.color
        title, t_scale = "RETRO LENS", 0.62 * s
        f_scale = 0.5 * s
        flt = st.filter_names[st.active].upper()

        tw, th = self._size(title, t_scale, 1, self.FONT_B)
        mw, mh = self._size(st.mode_label, f_scale, 1, self.FONT)
        sep = "   /   "
        sw, _ = self._size(sep, f_scale, 1, self.FONT)
        fw, _ = self._size(flt, f_scale, 1, self.FONT)
        dot_r, gap = max(3, int(5 * s)), int(10 * s)

        row2 = dot_r * 2 + gap + mw + sw + fw
        line_gap = int(10 * s)
        card_w = max(tw, row2) + ip * 2
        card_h = ip + th + line_gap + mh + ip

        self._rounded_rect(img, (pad, pad), (pad + card_w, pad + card_h), self.PANEL, int(12 * s), 0.62)
        x = pad + ip
        ty = pad + ip + th
        self._text(img, title, (x, ty), t_scale, self.TEXT, 1, self.FONT_B)

        ry = ty + line_gap + mh
        cv2.circle(img, (x + dot_r, ry - mh // 2), dot_r, accent, -1, cv2.LINE_AA)
        x += dot_r * 2 + gap
        self._text(img, st.mode_label, (x, ry), f_scale, accent)
        x += mw
        self._text(img, sep, (x, ry), f_scale, self.MUTED)
        x += sw
        self._text(img, flt, (x, ry), f_scale, self.TEXT)

    def _top_right(self, img, s: float, st: HudState) -> None:
        H, W = img.shape[:2]
        pad, ip = int(18 * s), int(12 * s)
        label = f"{st.fps:3.0f} FPS    {st.n_hands} TANGAN"
        scale = 0.46 * s
        tw, th = self._size(label, scale, 1, self.FONT)
        w, h = tw + ip * 2, th + ip * 2
        x2 = W - pad
        self._rounded_rect(img, (x2 - w, pad), (x2, pad + h), self.PANEL, int(10 * s), 0.55)
        self._text(img, label, (x2 - w + ip, pad + ip + th), scale, self.MUTED)

    def _bottom(self, img, s: float, st: HudState) -> None:
        H, W = img.shape[:2]
        pad = int(18 * s)
        accent = st.mode.color

        c_scale = self._fit_scale(self.CONTROLS, 0.42 * s, W - pad * 2, self.FONT)
        cw, ch = self._size(self.CONTROLS, c_scale, 1, self.FONT)
        ctrl_y = H - pad
        self._text(img, self.CONTROLS, ((W - cw) // 2, ctrl_y), c_scale, self.MUTED, 1, shadow=True)

        chip_h, gap, ip = int(30 * s), int(8 * s), int(14 * s)
        f_scale = 0.46 * s
        names = [n.upper() for n in st.filter_names]
        n = len(names)
        count = min(7, n if n % 2 else n - 1)
        while True:
            half = count // 2
            idxs = [(st.active + k) % n for k in range(-half, half + 1)]
            widths = [self._size(names[i], f_scale, 1, self.FONT)[0] + ip * 2 for i in idxs]
            total = sum(widths) + gap * (count - 1)
            if total <= W - pad * 2 or count <= 1:
                break
            count -= 2

        chip_bottom = ctrl_y - ch - int(14 * s)
        chip_top = chip_bottom - chip_h
        x = (W - total) // 2
        for i, w in zip(idxs, widths):
            active = i == st.active
            if active:
                self._rounded_rect(img, (x, chip_top), (x + w, chip_bottom), accent, chip_h // 2, 0.95)
                color = self.DARK
            else:
                self._rounded_rect(img, (x, chip_top), (x + w, chip_bottom), self.PANEL, chip_h // 2, 0.5)
                color = self.MUTED
            tw, th = self._size(names[i], f_scale, 1, self.FONT)
            self._text(img, names[i], (x + (w - tw) // 2, chip_top + (chip_h + th) // 2), f_scale, color)
            x += w + gap

        hint = self.IDLE_HINT if st.n_hands == 0 else self.MODE_HINTS[st.mode]
        self._centered(img, hint, chip_top - int(16 * s), 0.5 * s, self.TEXT, W - pad * 2)

    def _toast(self, img, s: float, st: HudState) -> None:
        H, W = img.shape[:2]
        scale = 0.62 * s
        tw, th = self._size(st.toast, scale, 1, self.FONT)
        ipx, ipy = int(22 * s), int(12 * s)
        w, h = tw + ipx * 2, th + ipy * 2
        x, y = (W - w) // 2, int(H * 0.10)
        if x < 0 or x + w > W or y + h > H:
            return
        roi = img[y:y + h, x:x + w]
        layer = roi.copy()
        self._rounded_rect(layer, (0, 0), (w, h), self.PANEL, h // 2, 0.9)
        self._text(layer, st.toast, (ipx, ipy + th), scale, self.TEXT)
        a = float(np.clip(st.toast_alpha, 0.0, 1.0))
        cv2.addWeighted(layer, a, roi, 1.0 - a, 0, dst=roi)

    def draw(self, img: np.ndarray, st: HudState) -> None:
        s = float(np.clip(img.shape[0] / 720.0, 0.6, 2.2))
        self._top_left(img, s, st)
        self._top_right(img, s, st)
        self._bottom(img, s, st)
        if st.toast and st.toast_alpha > 0:
            self._toast(img, s, st)


# =============================================================================
# Pipeline utama
# =============================================================================
class PortalProcessor:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.tracker = HandTracker(cfg)
        self.toast = Toast()

        self.mode = Mode.QUAD
        self.filter_idx = 0
        self.show_landmarks = cfg.show_landmarks

        self._bowtie = False
        self._front_side = 0          # sisi balok yang dianggap depan: 0 = tangan kiri, 1 = tangan kanan
        self._pinch_prev = False
        self._fist_prev = False
        self._last_filter_t = 0.0
        self._last_mode_t = 0.0

    @property
    def current_filter_name(self) -> str:
        return FILTER_NAMES[self.filter_idx]

    def filter_at(self, offset: int) -> Filter:
        return FILTERS[FILTER_NAMES[(self.filter_idx + offset) % len(FILTER_NAMES)]]

    @property
    def mode_label(self) -> str:
        return "2D BOWTIE" if (self.mode is Mode.QUAD and self._bowtie) else self.mode.label

    def cycle_filter(self, step: int = 1) -> None:
        self.filter_idx = (self.filter_idx + step) % len(FILTER_NAMES)
        self.toast.show(f"Filter  {self.current_filter_name.upper()}")

    def cycle_mode(self) -> None:
        self.mode = self.mode.next()
        self.toast.show(f"Mode  {self.mode.label}")

    def toggle_landmarks(self) -> None:
        self.show_landmarks = not self.show_landmarks
        self.toast.show(f"Landmark  {'ON' if self.show_landmarks else 'OFF'}")

    def hud_state(self, fps: float, n_hands: int) -> HudState:
        a = self.toast.alpha()
        return HudState(self.mode, self.mode_label, FILTER_NAMES, self.filter_idx, fps, n_hands,
                        self.toast.text if a > 0 else "", a)

    def _handle_gestures(self, hands: List[Hand], now: float) -> None:
        cfg = self.cfg
        pinch = any(h.is_pinch for h in hands)
        if pinch and not self._pinch_prev and now - self._last_filter_t > cfg.filter_cooldown_sec:
            self.cycle_filter(1)
            self._last_filter_t = now
        self._pinch_prev = pinch

        fists = len(hands) == 2 and all(h.is_fist for h in hands)
        if fists and not self._fist_prev and now - self._last_mode_t > cfg.mode_cooldown_sec:
            self.cycle_mode()
            self._last_mode_t = now
        self._fist_prev = fists

    # ---------- bentuk portal ----------
    def _quad_shape(self, hands: List[Hand], res: float) -> Optional[np.ndarray]:
        """Segi empat bersudut lancip. Dua tangan: jadi PITA bila pasangan ibu jari-telunjuk terputar / diturunkan."""
        if len(hands) >= 2:
            a, b = hands[0].tips, hands[1].tips
            corners = [a[0], a[1], b[0], b[1]]
            keep = self._bowtie
            rotated = (Shapes.is_hand_rotated(corners[0], corners[1], res, keep)
                       or Shapes.is_hand_rotated(corners[2], corners[3], res, keep))
            self._bowtie = rotated
            return Shapes.order_quad(corners, bowtie=rotated)
        p = hands[0].pts
        rect = Shapes.oriented_rect(p[4, :2], p[8, :2], p[9, :2] - p[0, :2])
        return None if rect is None else np.round(rect).astype(np.int32)

    def apply_effects(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Hand]]:
        H, W = frame.shape[:2]
        res = W / self.cfg.ref_width
        min_area = self.cfg.min_portal_area * res * res
        _STATE["scale"] = res
        clean = frame.copy()  # sumber tekstur tanpa gambar apa pun

        now = time.time()
        hands = self.tracker.detect(frame)
        self._handle_gestures(hands, now)
        if len(hands) < 2 or self.mode is not Mode.QUAD:
            self._bowtie = False
        if not hands:
            return frame, hands

        accent = self.mode.color
        primary = FILTERS[self.current_filter_name]

        if self.mode is Mode.MESH:
            if len(hands) >= 2:
                # 4 jari (ibu jari, telunjuk, tengah, manis) tiap tangan = 8 sudut balok; kelingking tidak dipakai
                left = hands[0].pts[[4, 8, 12, 16], :2]
                right = hands[1].pts[[4, 8, 12, 16], :2]
                area_l, area_r = abs(Shapes.signed_area(left)), abs(Shapes.signed_area(right))
                if self._front_side == 0 and area_r > area_l * 1.15:   # sisi yang lebih besar = lebih dekat
                    self._front_side = 1
                elif self._front_side == 1 and area_l > area_r * 1.15:
                    self._front_side = 0
                front, back = (left, right) if self._front_side == 0 else (right, left)
                side_fns = [self.filter_at(1 + j) for j in range(4)]   # tiap sisi samping: filter berbeda
                render_cuboid(frame, front, back, primary, self.filter_at(5), side_fns, clean, accent, min_area)
            else:
                hull = cv2.convexHull(np.array(hands[0].tips[:4], dtype=np.int32)).reshape(-1, 2)
                render_portal(frame, hull, primary, clean, accent, min_area)
        else:  # QUAD
            shape = self._quad_shape(hands, res)
            if shape is not None:
                render_portal(frame, shape, primary, clean, accent, min_area)

        return frame, hands

    def draw_overlay(self, frame: np.ndarray, hands: List[Hand]) -> None:
        """Skeleton tangan yang tipis & semi-transparan (di atas efek)."""
        if not (self.show_landmarks and hands):
            return
        k = frame.shape[1] / self.cfg.ref_width
        accent = self.mode.color
        layer = frame.copy()
        line_w = max(1, round(1.5 * k))
        for hand in hands:
            p = [(int(x), int(y)) for x, y in hand.pts[:, :2]]
            for a, b in HAND_CONNECTIONS:
                cv2.line(layer, p[a], p[b], (255, 255, 255), line_w, cv2.LINE_AA)
            for i, pt in enumerate(p):
                if i in TIP_IDS:
                    cv2.circle(layer, pt, max(4, round(7 * k)), (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(layer, pt, max(3, round(5 * k)), accent, -1, cv2.LINE_AA)
                else:
                    cv2.circle(layer, pt, max(2, round(2.5 * k)), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(layer, 0.75, frame, 0.25, 0, dst=frame)

    def close(self) -> None:
        self.tracker.close()


# =============================================================================
# Kamera & jendela
# =============================================================================
class Camera:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.cap = cv2.VideoCapture(cfg.cam_index)
        if not self.cap.isOpened():
            raise RuntimeError("Kamera tidak terdeteksi!")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.cam_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.cam_height)
        self.cap.set(cv2.CAP_PROP_FPS, cfg.cam_fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    @property
    def size(self) -> Tuple[int, int]:
        return (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def read(self) -> Optional[np.ndarray]:
        ok, frame = self.cap.read()
        if not ok:
            return None
        return cv2.flip(frame, 1) if self.cfg.mirror else frame

    def release(self) -> None:
        self.cap.release()


class Display:
    """Menampilkan frame dengan rasio asli (tanpa peregangan) memenuhi jendela / layar."""

    def __init__(self, cfg: Config, initial_size: Tuple[int, int]):
        self.cfg = cfg
        self.name = cfg.window_name
        self.fullscreen = cfg.start_fullscreen
        self.fill = cfg.fill_screen
        cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.name, *initial_size)
        self._apply_fullscreen()

    def _apply_fullscreen(self) -> None:
        flag = cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(self.name, cv2.WND_PROP_FULLSCREEN, flag)

    def toggle_fullscreen(self) -> None:
        self.fullscreen = not self.fullscreen
        self._apply_fullscreen()

    def window_size(self, fallback: Tuple[int, int]) -> Tuple[int, int]:
        try:
            _, _, w, h = cv2.getWindowImageRect(self.name)
            if w > 1 and h > 1:
                return int(w), int(h)
        except cv2.error:
            pass
        return fallback

    def compose(self, frame: np.ndarray) -> np.ndarray:
        fh, fw = frame.shape[:2]
        ww, wh = self.window_size((fw, fh))
        scale = max(ww / fw, wh / fh) if self.fill else min(ww / fw, wh / fh)
        nw, nh = max(1, round(fw * scale)), max(1, round(fh * scale))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        img = cv2.resize(frame, (nw, nh), interpolation=interp)

        if self.fill:
            if nw < ww or nh < wh:
                img = cv2.resize(img, (max(nw, ww), max(nh, wh)), interpolation=cv2.INTER_LINEAR)
                nh, nw = img.shape[:2]
            x0, y0 = (nw - ww) // 2, (nh - wh) // 2
            return np.ascontiguousarray(img[y0:y0 + wh, x0:x0 + ww])

        canvas = np.zeros((wh, ww, 3), dtype=np.uint8)
        x0, y0 = (ww - nw) // 2, (wh - nh) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = img
        return canvas

    def show(self, canvas: np.ndarray) -> None:
        cv2.imshow(self.name, canvas)


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    cfg = Config()
    try:
        camera = Camera(cfg)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        return

    cam_size = camera.size
    print(f"[INFO] Kamera aktif: {cam_size[0]}x{cam_size[1]}")

    processor = PortalProcessor(cfg)
    display = Display(cfg, cam_size)
    hud = Hud()

    show_hud = cfg.show_hud
    pending_shot = False
    fps, last = 0.0, time.perf_counter()

    try:
        while True:
            frame = camera.read()
            if frame is None:
                print("[ERROR] Gagal membaca frame kamera.")
                break

            frame, hands = processor.apply_effects(frame)

            if pending_shot:  # simpan hasil efek tanpa skeleton & HUD
                path = f"retrolens_{int(time.time())}.png"
                ok = cv2.imwrite(path, frame)
                processor.toast.show(f"Foto disimpan: {path}" if ok else "Gagal menyimpan foto")
                pending_shot = False

            processor.draw_overlay(frame, hands)
            canvas = display.compose(frame)

            now = time.perf_counter()
            dt, last = now - last, now
            if dt > 0:
                fps = 1.0 / dt if fps == 0 else fps * 0.9 + (1.0 / dt) * 0.1

            if show_hud:
                hud.draw(canvas, processor.hud_state(fps, len(hands)))
            display.show(canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                processor.cycle_mode()
            elif key == ord("n"):
                processor.cycle_filter(1)
            elif key == ord("p"):
                processor.cycle_filter(-1)
            elif key == ord("s"):
                pending_shot = True
            elif key == ord("f"):
                display.toggle_fullscreen()
            elif key == ord("v"):
                display.fill = not display.fill
                processor.toast.show("Tampilan  ISI LAYAR" if display.fill else "Tampilan  MUAT (LETTERBOX)")
            elif key == ord("l"):
                processor.toggle_landmarks()
            elif key == ord("h"):
                show_hud = not show_hud
    finally:
        processor.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
