"""Agente de The Six & Seven para SuperTuxKart (solo RGB).

LarpNet ve la pista: desde 4 frames RGB predice 10 puntos de la trayectoria
por delante del kart (3..46 m), la velocidad, el ancho de pista, el desvío
hacia items y si se tiene powerup o energía de nitro. Un controlador
geométrico (pure pursuit) convierte esa geometría en volante, drift, freno
y nitro. El reset usa el velocímetro del HUD solo cuando el kart está
realmente detenido.

Autocontenido: solo necesita numpy y torch.
"""


import math
from collections import deque
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
WAYPOINT_DISTS = np.array([3, 6, 9, 12, 16, 20, 25, 30, 38, 46], dtype=np.float64)
N_POINTS = len(WAYPOINT_DISTS)
WP_SCALE = 10.0
SPEED_SCALE = 10.0
TRACKS = [
    "abyss", "black_forest", "candela_city", "cocoa_temple",
    "cornfield_crossing", "fortmagma", "gran_paradiso_island", "hacienda",
    "lighthouse", "mines", "minigolf", "olivermath", "ravenbridge_mansion",
    "sandtrack", "scotland", "snowmountain", "snowtuxpeak", "stk_enterprise",
    "volcano_island", "xr591", "zengarden",
]


# --------------------------------------------------------------------- red
class _Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = (
            nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
            if (stride != 1 or cin != cout) else nn.Identity()
        )

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return torch.relu(y + self.skip(x))


class LarpNet(nn.Module):
    def __init__(self, in_frames: int = 4, width: int = 96, extra_heads: bool = True,
                 width_head: bool = True):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(3 * in_frames, w, 5, 2, 2, bias=False),
                                  nn.BatchNorm2d(w), nn.ReLU())
        self.body = nn.Sequential(
            _Block(w, w, 1), _Block(w, 2 * w, 2), _Block(2 * w, 2 * w, 1),
            _Block(2 * w, 4 * w, 2), _Block(4 * w, 4 * w, 1), _Block(4 * w, 4 * w, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d((3, 5))
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(4 * w * 15, 512), nn.ReLU(), nn.Dropout(0.1))
        self.wp = nn.Linear(512, N_POINTS * 2)
        self.speed = nn.Linear(512, 1)
        self.flags = nn.Linear(512, 2)
        self.extra_heads = extra_heads
        if extra_heads:
            self.item = nn.Linear(512, 1)
            self.state = nn.Linear(512, 2)
            self.track = nn.Linear(512, len(TRACKS))
        self.width_head = width_head
        if width_head:
            self.widths = nn.Linear(512, N_POINTS)

    def forward(self, obs_u8: torch.Tensor) -> dict:
        x = obs_u8.float().div(255.0).permute(0, 3, 1, 2).contiguous()
        h = self.fc(self.pool(self.body(self.stem(x))))
        out = {"waypoints": self.wp(h).view(-1, N_POINTS, 2) * WP_SCALE,
               "speed": self.speed(h).squeeze(-1) * SPEED_SCALE,
               "flags": self.flags(h)}
        if self.extra_heads:
            out["item_offset"] = self.item(h).squeeze(-1) * 3.0
            out["state"] = self.state(h)
            out["track"] = self.track(h)
        if self.width_head:
            out["widths"] = torch.nn.functional.softplus(self.widths(h)) * WP_SCALE
        return out


# ------------------------------------------------------------- controlador
@dataclass
class ControlParams:
    lookahead_base: float = 6.0
    lookahead_per_speed: float = 0.75
    steer_gain: float = 2.0
    steer_sign: float = -1.0
    drift_angle: float = 1.0
    drift_min_speed: float = 12.0
    brake_angle: float = 0.9
    brake_min_speed: float = 18.0
    cut: float = 0.0
    cut_angle: float = 0.5

    @classmethod
    def from_dict(cls, d: dict) -> "ControlParams":
        names = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in (d or {}).items() if k in names})


def _point_at(points: np.ndarray, d: float) -> np.ndarray:
    d = float(np.clip(d, WAYPOINT_DISTS[0], WAYPOINT_DISTS[-1]))
    return np.array([np.interp(d, WAYPOINT_DISTS, points[:, 0]),
                     np.interp(d, WAYPOINT_DISTS, points[:, 1])])


def control(points: np.ndarray, speed: float, p: ControlParams,
            item_offset: float = 0.0, widths: np.ndarray | None = None) -> dict:
    look = p.lookahead_base + p.lookahead_per_speed * max(0.0, speed)
    far = _point_at(points, look * 2.0)
    far_signed = math.atan2(far[0], far[1])
    far_angle = abs(far_signed)
    tgt = _point_at(points, look)
    shift = item_offset
    if shift == 0.0 and p.cut > 0.0 and widths is not None:
        half = 0.5 * float(np.interp(np.clip(look, WAYPOINT_DISTS[0], WAYPOINT_DISTS[-1]),
                                     WAYPOINT_DISTS, widths))
        shift = math.copysign(p.cut * half * min(1.0, far_angle / max(1e-3, p.cut_angle)), far_signed)
    angle = math.atan2(tgt[0] + shift, tgt[1])
    act = {"steer": float(np.clip(p.steer_sign * p.steer_gain * angle, -1.0, 1.0)),
           "acceleration": 1.0, "brake": False, "drift": False, "far_angle": far_angle}
    if far_angle > p.drift_angle and speed > p.drift_min_speed:
        act["drift"] = True
    if abs(angle) > p.brake_angle and speed > p.brake_min_speed:
        act["brake"] = True
        act["acceleration"] = 0.3
    return act


# ------------------------------------------------------------- utilidades
def resize_frame(rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    rgb = np.asarray(rgb)
    h, w = rgb.shape[:2]
    if h == out_h and w == out_w:
        return rgb.astype(np.uint8, copy=False)
    if h % out_h == 0 and w % out_w == 0:
        fy, fx = h // out_h, w // out_w
        return rgb.reshape(out_h, fy, out_w, fx, 3).mean(axis=(1, 3)).astype(np.uint8)
    ys = np.linspace(0, h - 1, out_h).astype(np.int64)
    xs = np.linspace(0, w - 1, out_w).astype(np.int64)
    return rgb[ys][:, xs]


def gauge_pixels(rgb: np.ndarray) -> float:
    """Velocidad leída del velocímetro del HUD (píxeles del arco, escala 240x136)."""
    h, w = rgb.shape[:2]
    y0, x0 = int(round(h * 90 / 136)), int(round(w * 190 / 240))
    crop = np.asarray(rgb[y0:, x0:], dtype=np.int16)
    r, g, b = crop[..., 0], crop[..., 1], crop[..., 2]
    mask = (r > 190) & (g > 60) & (b < 90) & (r - b > 120)
    return float(mask.sum()) * (136 * 240) / float(h * w)


# ------------------------------------------------------------------ agente
class Agent:
    name = "the_six_and_seven"

    def __init__(self, config: dict | None = None):
        config = dict(config or {})
        ckpt_path = Path(config.get("checkpoint", "weights/model.pt"))
        if not ckpt_path.is_absolute():
            ckpt_path = HERE / ckpt_path
        dev = config.get("device", "cuda")
        self.device = torch.device(dev if (dev != "cuda" or torch.cuda.is_available()) else "cpu")
        self.general, ckpt = self._load(ckpt_path)
        self.net = self.general
        # Modelos especializados por pista: se activan cuando la cabeza de pista
        # del modelo general reconoce el mapa con confianza (y quedan fijos).
        self.track_models = {}
        for track, rel in (config.get("per_track_models") or {}).items():
            path = Path(rel) if Path(rel).is_absolute() else HERE / rel
            self.track_models[track] = self._load(path)[0]
        self.min_track_steps = int(config.get("min_track_steps", 24))
        self.base_params = {**(ckpt.get("control") or {}), **(config.get("control") or {})}
        self.params = ControlParams.from_dict(self.base_params)
        self.per_track = dict(config.get("per_track") or {})
        self.track_conf = float(config.get("track_conf", 0.85))
        self.gauge_threshold = float(config.get("gauge_threshold", 15.0))
        self.stuck_frames = int(config.get("stuck_frames", 72))
        self.rescue_cooldown = int(config.get("rescue_cooldown", 72))
        self.start_grace = int(config.get("start_grace", 240))
        self.nitro_angle = float(config.get("nitro_angle", 0.2))
        self.nitro_min_speed = float(config.get("nitro_min_speed", 8.0))
        self.fire_hold = int(config.get("fire_hold", 12))
        self.frames: deque[np.ndarray] = deque(maxlen=4)
        self.reset()

    def _load(self, path: Path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        net = LarpNet(width=int(ckpt.get("width", 96)), extra_heads=bool(ckpt.get("extra_heads", True)),
                      width_head=bool(ckpt.get("width_head", True)))
        net.load_state_dict(ckpt["state_dict"])
        return net.to(self.device).eval(), ckpt

    def reset(self):
        self.net = self.general
        self._locked = None
        self.frames.clear()
        self._steps = 0
        self._stuck = 0
        self._moved = False
        self._last_rescue = -(10**9)
        self._item_steps = 0
        self._votes = None

    @torch.no_grad()
    def act(self, rgb: np.ndarray) -> dict:
        small = resize_frame(rgb, 90, 160)
        if not self.frames:
            for _ in range(4):
                self.frames.append(small)
        else:
            self.frames.append(small)
        obs = torch.from_numpy(np.concatenate(tuple(self.frames), axis=-1)).unsqueeze(0).to(self.device)
        out = self.net(obs)
        wp = out["waypoints"][0].float().cpu().numpy()
        speed = float(out["speed"][0])
        params = self.params
        if self._locked is None and "track" in out and (self.per_track or self.track_models):
            probs = torch.softmax(out["track"][0].float(), -1).cpu().numpy()
            self._votes = probs if self._votes is None else 0.95 * self._votes + 0.05 * probs
            k = int(np.argmax(self._votes))
            if self._steps >= self.min_track_steps and self._votes[k] > self.track_conf:
                self._locked = TRACKS[k]
                if self._locked in self.track_models:
                    self.net = self.track_models[self._locked]
        if self._locked is not None and self._locked in self.per_track:
            params = ControlParams.from_dict({**self.base_params, **self.per_track[self._locked]})
        item_off = float(out["item_offset"][0]) if "item_offset" in out else 0.0
        widths = out["widths"][0].float().cpu().numpy() if "widths" in out else None
        ctl = control(wp, speed, params, item_offset=item_off, widths=widths)
        if "state" in out:
            st = torch.sigmoid(out["state"][0].float()).cpu().numpy()
            has_item, has_energy = bool(st[0] > 0.5), bool(st[1] > 0.5)
        else:
            has_item, has_energy = self._steps % 24 == 23, True
        nitro = bool(ctl["far_angle"] < self.nitro_angle and speed > self.nitro_min_speed
                     and has_energy and not ctl["brake"])
        self._item_steps = self._item_steps + 1 if has_item else 0
        fire = self._item_steps >= self.fire_hold
        if fire:
            self._item_steps = 0

        # Reset solo si el kart está realmente detenido (velocímetro ~0) por ~3 s.
        self._steps += 1
        px = gauge_pixels(rgb)
        if px >= self.gauge_threshold:
            self._moved = True
        self._stuck = self._stuck + 1 if (self._moved and px < self.gauge_threshold) else 0
        rescue = (self._steps > self.start_grace and self._steps - self._last_rescue > self.rescue_cooldown
                  and self._stuck >= self.stuck_frames)
        if rescue:
            self._stuck = 0
            self._last_rescue = self._steps
        return {"steer": ctl["steer"], "acceleration": ctl["acceleration"], "brake": ctl["brake"],
                "nitro": nitro, "drift": ctl["drift"], "fire": bool(fire), "rescue": bool(rescue),
                "look_back": False}

    def close(self):
        pass
