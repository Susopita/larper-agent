"""WaypointLarper: agente de inferencia "ve la pista y conduce como el experto".

La red (``WaypointNet``) predice desde el RGB los puntos de la línea central
por delante y la velocidad; el volante, el drift y el freno los calcula el
controlador del experto (``control_from_waypoints``). Nitro y fire salen de
cabezas de la red. El rescue usa el velocímetro del HUD, igual que ``Larper``.
No depende de Ray: solo PyTorch.
"""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402

from stk_rl.env import resize_frame  # noqa: E402
from stk_rl.expert import ExpertParams, control_from_waypoints  # noqa: E402
from stk_rl.policy_agent import gauge_pixels  # noqa: E402

AGENT_NAME = "larper"


class WaypointLarper:
    name = AGENT_NAME

    def __init__(self, config: dict):
        import torch

        from stk_rl.waypoint_net import WaypointNet

        self._torch = torch
        self._device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(Path(config["waypoint_model"]).resolve(), map_location="cpu", weights_only=False)
        self.net = WaypointNet(width=int(ckpt.get("width", 64)),
                               extra_heads=bool(ckpt.get("extra_heads", False)),
                               width_head=bool(ckpt.get("width_head", False)))
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.to(self._device).eval()
        ep = dict(ckpt.get("expert_params") or {})
        ep.update(config.get("expert_overrides") or {})
        self.params = ExpertParams(**ep)
        self.base_ep = ep
        # Especialización por pista: {pista: {param: valor}}; se aplica solo si
        # la cabeza de pista está segura (track_conf); si no, parámetros generales.
        self.per_track = dict(config.get("per_track_params") or {})
        self.track_conf = float(config.get("track_conf", 0.85))
        # nitro: "geom" (en recta y con energía) o "net" (cabeza de la red).
        self.nitro_mode = str(config.get("nitro_mode", "geom"))
        self.nitro_angle = float(config.get("nitro_angle", 0.2))
        self.nitro_min_speed = float(config.get("nitro_min_speed", 8.0))
        self.fire_hold = int(config.get("fire_hold", 12))
        self.use_item_offset = bool(config.get("use_item_offset", True))
        self.obs_h, self.obs_w, self.frame_stack = 90, 160, 4
        self.frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self.gauge_threshold = float(config.get("gauge_threshold", 15.0))
        self.stuck_frames = int(config.get("stuck_frames", 72))
        self.rescue_cooldown = int(config.get("rescue_cooldown", 72))
        self.start_grace = int(config.get("start_grace", 240))
        self.nitro_threshold = float(config.get("nitro_threshold", 0.5))
        self.fire_threshold = float(config.get("fire_threshold", 0.5))
        # speed_source: "net" (cabeza de la red) o "gauge" (velocímetro, px->m/s).
        self.speed_source = str(config.get("speed_source", "net"))
        self.stats_path = config.get("stats_path")
        self.reset()

    def reset(self):
        if getattr(self, "_steps", 0):
            self._flush_stats()
        self.frames.clear()
        self._steps = 0
        self._stuck = 0
        self._moved = False
        self._last_rescue = -(10**9)
        self._item_steps = 0
        self._track_votes = None
        self._stats = {"rescue_stuck": 0, "gauge": [], "nitro": 0, "drift": 0, "brake": 0,
                       "abs_steer": 0.0}

    def _flush_stats(self):
        if not self.stats_path or self._steps == 0:
            return
        g = np.asarray(self._stats["gauge"] or [0.0], dtype=np.float32)
        row = {
            "steps": self._steps,
            "rescue_stuck": self._stats["rescue_stuck"],
            "rescue_periodic": 0,
            "rescue_model": 0,
            "mean_accel": 1.0,
            "nitro_frac": round(self._stats["nitro"] / self._steps, 3),
            "drift_frac": round(self._stats["drift"] / self._steps, 3),
            "brake_frac": round(self._stats["brake"] / self._steps, 3),
            "mean_abs_steer": round(self._stats["abs_steer"] / self._steps, 3),
            "gauge_p": {str(q): round(float(np.percentile(g, q)), 1) for q in (5, 25, 50, 75, 95)},
            "slow_frac": round(float(np.mean(g < self.gauge_threshold)), 3),
        }
        if self._track_votes is not None:
            from stk_rl.waypoint_net import TRACKS
            k = int(np.argmax(self._track_votes))
            row["track_guess"] = TRACKS[k]
            row["track_conf"] = round(float(self._track_votes[k]), 3)
            row["specialized_steps"] = self._stats.get("spec", 0)
        try:
            with open(self.stats_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        except OSError:
            pass

    def act(self, rgb: np.ndarray) -> dict:
        torch = self._torch
        small = resize_frame(rgb, self.obs_h, self.obs_w)
        if not self.frames:
            for _ in range(self.frame_stack):
                self.frames.append(small)
        else:
            self.frames.append(small)
        obs = np.concatenate(tuple(self.frames), axis=-1)
        with torch.no_grad():
            out = self.net(torch.from_numpy(obs).unsqueeze(0).to(self._device))
        wp = out["waypoints"][0].float().cpu().numpy()
        flags = torch.sigmoid(out["flags"][0].float()).cpu().numpy()
        px = gauge_pixels(rgb)
        if self.speed_source == "gauge":
            speed = px / 250.0 * 15.0
        else:
            speed = float(out["speed"][0])

        extra = "state" in out
        item_off = float(out["item_offset"][0]) if (extra and self.use_item_offset) else 0.0
        params = self.params
        if extra and self.per_track:
            probs = torch.softmax(out["track"][0].float(), -1).cpu().numpy()
            self._track_votes = probs if self._track_votes is None else 0.98 * self._track_votes + 0.02 * probs
            from stk_rl.waypoint_net import TRACKS
            k = int(np.argmax(self._track_votes))
            if self._track_votes[k] > self.track_conf and TRACKS[k] in self.per_track:
                params = ExpertParams(**{**self.base_ep, **self.per_track[TRACKS[k]]})
                self._stats["spec"] = self._stats.get("spec", 0) + 1
        widths = out["widths"][0].float().cpu().numpy() if "widths" in out else None
        ctl = control_from_waypoints(wp, speed, params, item_offset=item_off, widths=widths)
        if extra:
            st = torch.sigmoid(out["state"][0].float()).cpu().numpy()
            has_item, has_energy = st[0] > 0.5, st[1] > 0.5
        else:
            has_item, has_energy = bool(flags[1] > self.fire_threshold), True
        straight = ctl["far_angle"] < self.nitro_angle and speed > self.nitro_min_speed
        if self.nitro_mode == "geom":
            nitro = bool(straight and has_energy and not ctl["brake"])
        else:
            nitro = bool(flags[0] > self.nitro_threshold)
        # Fire: con powerup visible durante fire_hold pasos (sin powerup no hace nada).
        self._item_steps = self._item_steps + 1 if has_item else 0
        fire = self._item_steps >= self.fire_hold
        if fire:
            self._item_steps = 0
        if not extra and self._steps % 24 == 23:
            fire = True     # modelos sin cabeza de powerup: pulso cada 1 s
        action = {
            "steer": ctl["steer"],
            "acceleration": ctl["acceleration"],
            "brake": ctl["brake"],
            "nitro": nitro,
            "drift": ctl["drift"],
            "fire": bool(fire),
            "rescue": False,
            "look_back": False,
        }

        # Rescue por velocímetro (armado recién cuando el kart arrancó).
        self._steps += 1
        if px >= self.gauge_threshold:
            self._moved = True
        self._stuck = self._stuck + 1 if (self._moved and px < self.gauge_threshold) else 0
        if (self._steps > self.start_grace and self._steps - self._last_rescue > self.rescue_cooldown
                and self._stuck >= self.stuck_frames):
            action["rescue"] = True
            self._stuck = 0
            self._last_rescue = self._steps
            self._stats["rescue_stuck"] += 1
        self._stats["gauge"].append(px)
        self._stats["nitro"] += int(action["nitro"])
        self._stats["drift"] += int(action["drift"])
        self._stats["brake"] += int(action["brake"])
        self._stats["abs_steer"] += abs(action["steer"])
        return action

    def close(self):
        self._flush_stats()


Agent = WaypointLarper
