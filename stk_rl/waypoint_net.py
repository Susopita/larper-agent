"""Red de percepción del alumno "waypoints" (solo RGB).

Entrada: pila de 4 frames RGB uint8 (H, W, 12). Salidas:

* ``waypoints``: (K, 2) puntos de la línea central por delante en el marco del
  kart (lateral, frente), en metros, a ``WAYPOINT_DISTS``;
* ``speed``: velocidad del kart (m/s), visible en el velocímetro y en el flujo
  entre frames;
* logits binarios de nitro y fire (dependen del HUD: energía y powerup).

El volante, el drift y el freno NO los predice la red: los calcula el mismo
controlador del experto (``control_from_waypoints``) con la geometría vista.
"""

from __future__ import annotations

import torch
from torch import nn

from stk_rl.expert import WAYPOINT_DISTS

N_POINTS = len(WAYPOINT_DISTS)
WP_SCALE = 10.0     # metros -> unidades de la red
SPEED_SCALE = 10.0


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


TRACKS = [
    "abyss", "black_forest", "candela_city", "cocoa_temple",
    "cornfield_crossing", "fortmagma", "gran_paradiso_island", "hacienda",
    "lighthouse", "mines", "minigolf", "olivermath", "ravenbridge_mansion",
    "sandtrack", "scotland", "snowmountain", "snowtuxpeak", "stk_enterprise",
    "volcano_island", "xr591", "zengarden",
]


class WaypointNet(nn.Module):
    def __init__(self, in_frames: int = 4, width: int = 64, extra_heads: bool = False,
                 width_head: bool = False):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            nn.Conv2d(3 * in_frames, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
        )
        self.body = nn.Sequential(
            _Block(w, w, 1),
            _Block(w, 2 * w, 2),
            _Block(2 * w, 2 * w, 1),
            _Block(2 * w, 4 * w, 2),
            _Block(4 * w, 4 * w, 1),
            _Block(4 * w, 4 * w, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d((3, 5))
        feat = 4 * w * 3 * 5
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(feat, 512), nn.ReLU(), nn.Dropout(0.1))
        self.wp = nn.Linear(512, N_POINTS * 2)
        self.speed = nn.Linear(512, 1)
        self.flags = nn.Linear(512, 2)   # nitro, fire (logits binarios)
        # v2: desvío hacia items (m), tiene powerup, tiene energía, pista.
        self.extra_heads = extra_heads
        if extra_heads:
            self.item = nn.Linear(512, 1)
            self.state = nn.Linear(512, 2)
            self.track = nn.Linear(512, len(TRACKS))
        # v3: ancho de pista en cada punto (para el corte de curva).
        self.width_head = width_head
        if width_head:
            self.widths = nn.Linear(512, N_POINTS)

    def forward(self, obs_u8: torch.Tensor) -> dict:
        """``obs_u8``: (B, H, W, 3*F) uint8 o float en [0, 1]."""
        x = obs_u8
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        x = x.permute(0, 3, 1, 2).contiguous()
        h = self.fc(self.pool(self.body(self.stem(x))))
        out = {
            "waypoints": self.wp(h).view(-1, N_POINTS, 2) * WP_SCALE,
            "speed": self.speed(h).squeeze(-1) * SPEED_SCALE,
            "flags": self.flags(h),
        }
        if self.extra_heads:
            out["item_offset"] = self.item(h).squeeze(-1) * 3.0
            out["state"] = self.state(h)      # logits: has_item, has_energy
            out["track"] = self.track(h)
        if self.width_head:
            out["widths"] = torch.nn.functional.softplus(self.widths(h)) * WP_SCALE
        return out
