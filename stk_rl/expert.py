"""Piloto experto con información privilegiada (profesor para imitación).

Usa la línea central de la pista (``track["path_nodes"]``) y el estado del
kart (posición, frente, velocidad, distancia recorrida) para conducir con
*pure pursuit*: apunta a un punto de la línea central a una distancia que
crece con la velocidad. No ve píxeles; sirve para generar demostraciones
ilimitadas y para etiquetar lo que el alumno (que solo ve RGB) debió hacer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

POWERUP_NOTHING = 0


@dataclass
class ExpertParams:
    lookahead_base: float = 6.0      # metros mínimos de anticipación
    lookahead_per_speed: float = 0.55  # metros extra por m/s
    steer_gain: float = 2.2           # ganancia sobre el ángulo (rad)
    steer_sign: float = 1.0           # convención del motor (se calibra)
    drift_angle: float = 0.55         # rad: derrapar en curvas cerradas
    drift_min_speed: float = 12.0
    brake_angle: float = 0.9          # rad: frenar si la curva es muy cerrada
    brake_min_speed: float = 18.0
    nitro_max_angle: float = 0.12     # rad: nitro solo casi en recta
    fire_items: bool = True
    # Línea de carrera: desplaza el objetivo hacia el interior de la curva que
    # viene, hasta ``cut`` * medio ancho de pista (0 = línea central).
    cut: float = 0.0
    cut_angle: float = 0.5            # rad de curva a la que se aplica el corte completo
    # Búsqueda de items: desviarse hacia cajas/nitro y esquivar bananas/chicle.
    item_seek: bool = False
    item_max_ahead: float = 28.0      # m por delante en los que se considera un item
    item_min_ahead: float = 4.0
    item_lateral_frac: float = 0.9    # fracción del medio ancho de pista alcanzable
    hazard_clearance: float = 1.8     # m de distancia lateral a una banana/chicle
    # Atajos: en cada bifurcación del grafo tomar la rama más corta.
    take_shortcuts: bool = False
    # Evasión de karts: adelantar por el lado con más espacio en vez de embestir.
    avoid_karts: bool = False
    kart_ahead: float = 15.0          # m por delante en los que se mira
    kart_clearance: float = 1.7       # m laterales mínimos al pasar a otro kart
    # Modo por puesto: la evasión solo se activa con puesto >= avoid_min_pos
    # (2 = en el pelotón; en 1.º se sigue la línea óptima).
    avoid_min_pos: int = 1
    # Drift con mini-turbo: histéresis (entrar en curva, sostener, soltar al salir).
    drift_hold: bool = False
    drift_enter: float = 0.6          # rad de curva por delante para empezar el drift
    drift_exit: float = 0.25          # rad: por debajo se suelta (dispara el mini-turbo)
    drift_hold_min_speed: float = 10.0
    # Pasos iniciales sin acelerar (evita la penalización por acelerar en la
    # cuenta regresiva de salida).
    start_hold: int = 0
    stuck_speed: float = 1.5
    stuck_steps: int = 24
    rescue_cooldown: int = 72
    start_grace: int = 72


@dataclass
class ExpertState:
    steps: int = 0
    slow: int = 0
    last_rescue: int = -(10**9)
    item_hold: int = 0
    moved: bool = False   # el rescue se arma recién cuando el kart arrancó
    offroad: int = 0
    backwards: int = 0
    extra: dict = field(default_factory=dict)


def _xz(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    return np.array([a[0], a[2]])


class ExpertDriver:
    """Conductor pure-pursuit sobre la línea central de la pista."""

    def __init__(self, track: dict, params: ExpertParams | None = None):
        self.p = params or ExpertParams()
        nodes = np.asarray(track["path_nodes"], dtype=np.float64)   # (N, 2, 3)
        dist = np.asarray(track["path_distance"], dtype=np.float64)  # (N, 2)
        self.length = float(np.asarray(track["length"]).reshape(-1)[0])
        self.start = nodes[:, 0, :]
        self.end = nodes[:, 1, :]
        self.d0 = dist[:, 0]
        self.d1 = dist[:, 1]
        self.width = np.asarray(track["path_width"], dtype=np.float64).reshape(-1)
        self.seg = self.end - self.start
        self.seg_len = np.maximum(np.linalg.norm(self.seg, axis=1), 1e-6)
        # Grafo de la pista: las pistas con bifurcaciones tienen varias ramas
        # que comparten rango de distancia; hay que seguir los sucesores.
        offsets = np.asarray(track.get("successor_offsets", []), dtype=np.int64)
        values = np.asarray(track.get("successor_values", []), dtype=np.int64)
        n = len(self.start)
        if offsets.size == n + 1:
            self.succ = [values[offsets[i]:offsets[i + 1]].tolist() for i in range(n)]
        else:
            self.succ = [[(i + 1) % n] for i in range(n)]
        self.state = ExpertState()
        self.branch_info = self._shortest_branches()

    def _shortest_branches(self) -> dict[int, dict]:
        """Para cada bifurcación: longitud de cada rama hasta que se reúnen.

        Se sigue cada rama (por su primer sucesor) hasta 600 nodos y se busca
        el primer nodo común a todas; la rama con menos metros hasta ahí es el
        atajo. Devuelve {nodo: {"succ": [...], "len": [...], "best": s}}.
        """
        info = {}
        n = len(self.start)
        for i, nxt in enumerate(self.succ):
            if len(nxt) < 2:
                continue
            chains = []
            for s0 in nxt:
                order, cum, j, total = {}, [], int(s0), float(self.seg_len[i])
                for _ in range(600):
                    if j in order:
                        break
                    order[j] = total
                    total += float(self.seg_len[j])
                    j = int(self.succ[j][0]) if self.succ[j] else (j + 1) % n
                chains.append(order)
            common = set(chains[0])
            for c in chains[1:]:
                common &= set(c)
            if not common:
                continue
            merge = min(common, key=lambda m: max(c[m] for c in chains))
            lens = [c[merge] for c in chains]
            info[i] = {"succ": [int(x) for x in nxt], "len": lens,
                       "best": int(nxt[int(np.argmin(lens))]), "merge": int(merge)}
        return info

    def current_node(self, kart: dict, loc3: np.ndarray) -> tuple[int, float]:
        """Segmento en el que está el kart y fracción recorrida (0..1)."""
        rel = loc3[None, :] - self.start
        t = np.clip(np.sum(rel * self.seg, axis=1) / self.seg_len**2, 0.0, 1.0)
        proj = self.start + t[:, None] * self.seg
        dist = np.linalg.norm(proj - loc3[None, :], axis=1)
        node = kart.get("node")
        try:
            node = int(node)
        except (TypeError, ValueError):
            node = -1
        if 0 <= node < len(self.start) and dist[node] < max(6.0, self.width[node]):
            return node, float(t[node])
        i = int(np.argmin(dist))
        return i, float(t[i])

    def walk(self, node: int, frac: float, ahead: float) -> tuple[np.ndarray, int]:
        """Punto ``ahead`` metros adelante siguiendo los sucesores del grafo."""
        i, t, remaining = node, frac, ahead
        for _ in range(400):
            avail = (1.0 - t) * self.seg_len[i]
            if remaining <= avail:
                tt = t + remaining / self.seg_len[i]
                return self.start[i] + tt * self.seg[i], i
            remaining -= avail
            nxt = self.succ[i]
            if self.p.take_shortcuts and i in self.branch_info:
                i = self.branch_info[i]["best"]
            else:
                i = int(nxt[0]) if nxt else (i + 1) % len(self.start)
            t = 0.0
        return self.end[i], i

    def reset(self) -> None:
        self.state = ExpertState()

    def point_at(self, d: float) -> np.ndarray:
        """Punto de la línea central a distancia ``d`` (m) desde la salida."""
        d = d % self.length
        idx = np.where((self.d0 <= d) & (d < self.d1))[0]
        if idx.size == 0:
            # Segmentos que cruzan la meta o huecos numéricos: el más cercano.
            i = int(np.argmin(np.abs(self.d0 - d)))
            return self.start[i]
        i = int(idx[0])
        span = max(1e-6, self.d1[i] - self.d0[i])
        t = (d - self.d0[i]) / span
        return self.start[i] + t * (self.end[i] - self.start[i])

    def width_at(self, d: float) -> float:
        d = d % self.length
        idx = np.where((self.d0 <= d) & (d < self.d1))[0]
        i = int(idx[0]) if idx.size else int(np.argmin(np.abs(self.d0 - d)))
        return float(self.width[i]) if i < self.width.size else 8.0

    def item_offset(self, kart: dict, items: list | None, heading: np.ndarray,
                    loc: np.ndarray, node: int, frac: float) -> float:
        """Desvío lateral (m, marco del kart) hacia el mejor item por delante."""
        if not items:
            return 0.0
        p = self.p
        lat_dir = np.array([-heading[1], heading[0]])
        best, best_f = 0.0, float("inf")
        hazard = 0.0
        for it in items:
            t = int(it.get("type", -1))
            v = _xz(it["location"]) - loc
            f = float(np.dot(heading, v))
            if not (p.item_min_ahead <= f <= p.item_max_ahead):
                continue
            lat = float(np.dot(lat_dir, v))
            c_pt, c_node = self.walk(node, frac, f)
            c_lat = float(np.dot(lat_dir, _xz(c_pt) - loc))
            half = 0.5 * float(self.width[c_node])
            off = lat - c_lat
            if abs(off) > p.item_lateral_frac * half:
                continue
            if t in (0, 2, 3):          # caja, nitro grande, nitro chico
                if f < best_f:
                    best, best_f = off, f
            elif t in (1, 4):           # banana, chicle: esquivar
                if abs(off) < p.hazard_clearance and f < 18.0:
                    side = -1.0 if off >= 0 else 1.0
                    hazard = side * min(half * 0.6, p.hazard_clearance * 1.5)
        if hazard != 0.0 and (best_f == float("inf") or abs(best - hazard) < p.hazard_clearance):
            return hazard
        return best if best_f < float("inf") else hazard

    def kart_offset(self, kart: dict, karts: list | None, heading: np.ndarray,
                    loc: np.ndarray, node: int, frac: float, planned: float) -> float | None:
        """Desvío lateral (m, desde la línea central) para pasar al kart más
        cercano que bloquea la trayectoria planeada (``planned``). None = libre."""
        if not karts:
            return None
        p = self.p
        lat_dir = np.array([-heading[1], heading[0]])
        my_id = int(kart.get("id", 0))
        best_f, result = float("inf"), None
        for k in karts:
            if int(k.get("id", -1)) == my_id or k.get("location") is None:
                continue
            v = _xz(k["location"]) - loc
            f = float(np.dot(heading, v))
            if not (1.5 <= f <= p.kart_ahead) or f >= best_f:
                continue
            lat = float(np.dot(lat_dir, v))
            c_pt, c_node = self.walk(node, frac, f)
            c_lat = float(np.dot(lat_dir, _xz(c_pt) - loc))
            rel = lat - c_lat                       # posición del otro respecto al centro
            if abs(rel - planned) >= p.kart_clearance:
                continue                            # no bloquea
            half = 0.5 * float(self.width[c_node])
            limit = 0.8 * half
            left, right = rel + p.kart_clearance, rel - p.kart_clearance
            # Lado con más espacio dentro de la pista; si ninguno cabe, el menos malo.
            cands = [c for c in (left, right) if abs(c) <= limit]
            if cands:
                choice = min(cands, key=lambda c: abs(c - planned))
            else:
                choice = float(np.clip(left if abs(left) < abs(right) else right, -limit, limit))
            best_f, result = f, choice
        return result

    def act(self, kart: dict, items: list | None = None, karts: list | None = None) -> dict:
        p, s = self.p, self.state
        s.steps += 1
        speed = float(kart.get("speed") or 0.0)
        loc = _xz(kart["location"])
        heading = _xz(kart["front"]) - loc
        norm = np.linalg.norm(heading)
        heading = heading / norm if norm > 1e-6 else np.array([0.0, 1.0])

        look = p.lookahead_base + p.lookahead_per_speed * max(0.0, speed)
        node, frac = self.current_node(kart, np.asarray(kart["location"], dtype=np.float64).reshape(-1)[:3])

        # Curvatura a más distancia para decidir drift/freno/corte con anticipación.
        far_pt, _ = self.walk(node, frac, look * 2.0)
        far = _xz(far_pt) - loc
        far_signed = math.atan2(
            heading[0] * far[1] - heading[1] * far[0], float(np.dot(heading, far))
        )
        far_angle = abs(far_signed)

        target_pt, target_node = self.walk(node, frac, look)
        center = _xz(target_pt)
        lateral = np.array([-heading[1], heading[0]])
        shift = 0.0
        if p.cut > 0.0:
            half_width = 0.5 * float(self.width[target_node])
            amount = p.cut * half_width * min(1.0, far_angle / max(1e-3, p.cut_angle))
            shift = math.copysign(amount, far_signed)
        self.last_item_offset = 0.0
        if p.item_seek:
            off = self.item_offset(kart, items, heading, loc, node, frac)
            if off != 0.0:
                # El item manda sobre el corte (desvío medido desde la línea central).
                shift = off
                self.last_item_offset = off
        my_pos = int(kart.get("position") or 99)
        if p.avoid_karts and my_pos >= p.avoid_min_pos:
            ko = self.kart_offset(kart, karts, heading, loc, node, frac, shift)
            if ko is not None:
                # Evitar un choque manda sobre items y corte; se etiqueta igual
                # (desvío respecto al centro que el alumno debe ver en la imagen).
                shift = ko
                self.last_item_offset = ko
        target = center + lateral * shift
        to_target = target - loc
        cross = heading[0] * to_target[1] - heading[1] * to_target[0]
        dot = float(np.dot(heading, to_target))
        angle = math.atan2(cross, dot)

        steer = float(np.clip(p.steer_sign * p.steer_gain * angle, -1.0, 1.0))
        action = {
            "steer": steer,
            "acceleration": 1.0,
            "brake": False,
            "nitro": False,
            "drift": False,
            "fire": False,
            "rescue": False,
            "look_back": False,
        }
        if p.drift_hold:
            on = s.extra.get("drifting", False)
            side = s.extra.get("drift_side", 0.0)
            if not on and far_angle > p.drift_enter and speed > p.drift_hold_min_speed:
                on, side = True, math.copysign(1.0, far_signed)
            elif on and (far_angle < p.drift_exit or math.copysign(1.0, far_signed) != side or speed < 5.0):
                on = False                       # soltar: dispara el mini-turbo
            s.extra["drifting"], s.extra["drift_side"] = on, side
            action["drift"] = on
        elif far_angle > p.drift_angle and speed > p.drift_min_speed:
            action["drift"] = True
        if abs(angle) > p.brake_angle and speed > p.brake_min_speed:
            action["brake"] = True
            action["acceleration"] = 0.3
        if s.steps <= p.start_hold:
            action["acceleration"] = 0.0
        if far_angle < p.nitro_max_angle and speed > 5.0 and float(kart.get("energy") or 0.0) > 0.0:
            action["nitro"] = True

        powerup = kart.get("powerup") or {}
        if p.fire_items and int(powerup.get("type") or 0) != POWERUP_NOTHING:
            s.item_hold += 1
            if s.item_hold > 12:   # medio segundo después de recogerlo
                action["fire"] = True
                s.item_hold = 0
        else:
            s.item_hold = 0

        direction = self.seg[node][[0, 2]]
        dn = np.linalg.norm(direction)
        backwards = dn > 1e-6 and float(np.dot(heading, direction / dn)) < -0.2
        s.backwards = s.backwards + 1 if backwards else 0
        s.offroad = s.offroad + 1 if not bool(kart.get("is_on_road", True)) else 0

        # La cuenta regresiva de salida dura más que start_grace: sin esto el
        # kart quieto en la parrilla "parece atascado" y se rescata 2 veces.
        if speed > 3.0:
            s.moved = True
        s.slow = s.slow + 1 if speed < p.stuck_speed else 0
        if (
            s.moved
            and s.steps > p.start_grace
            and s.steps - s.last_rescue > p.rescue_cooldown
            and s.slow >= p.stuck_steps
        ):
            action["rescue"] = True
            s.last_rescue = s.steps
            s.slow = 0
        self.rescue_label = bool(
            s.moved
            and s.steps - s.last_rescue > 48
            and (s.offroad >= 12 or s.backwards >= 12 or s.slow >= 8)
        ) or action["rescue"]
        return action


# --------------------------------------------------------------------------
# Percepción separada del control (alumno "waypoints").
#
# El experto decide con dos cosas: la geometría de la pista por delante y su
# velocidad. Si el alumno aprende a VER esa geometría desde el RGB (puntos de la
# línea central en el marco del kart), el mismo controlador conduce con ella y
# gira exactamente como el experto. Es mucho más fácil de aprender que imitar
# 21 bins de volante: la etiqueta es densa, continua y no depende del timing.

WAYPOINT_DISTS = np.array([3, 6, 9, 12, 16, 20, 25, 30, 38, 46], dtype=np.float64)


def waypoints_kart_frame(driver: "ExpertDriver", kart: dict,
                         dists: np.ndarray = WAYPOINT_DISTS) -> np.ndarray:
    """Puntos de la línea central a ``dists`` metros por delante, en el marco
    del kart: columna 0 = lateral (signo de ``cross`` del experto), 1 = frente."""
    loc = _xz(kart["location"])
    heading = _xz(kart["front"]) - loc
    norm = np.linalg.norm(heading)
    heading = heading / norm if norm > 1e-6 else np.array([0.0, 1.0])
    node, frac = driver.current_node(kart, np.asarray(kart["location"], dtype=np.float64).reshape(-1)[:3])
    out = np.empty((len(dists), 2), dtype=np.float32)
    for j, d in enumerate(dists):
        pt, _ = driver.walk(node, frac, float(d))
        v = _xz(pt) - loc
        out[j, 0] = heading[0] * v[1] - heading[1] * v[0]
        out[j, 1] = float(np.dot(heading, v))
    return out


def widths_ahead(driver: "ExpertDriver", kart: dict,
                 dists: np.ndarray = WAYPOINT_DISTS) -> np.ndarray:
    """Ancho de pista (m) en cada punto de ``dists`` por delante."""
    node, frac = driver.current_node(kart, np.asarray(kart["location"], dtype=np.float64).reshape(-1)[:3])
    out = np.empty(len(dists), dtype=np.float32)
    for j, d in enumerate(dists):
        _, n = driver.walk(node, frac, float(d))
        out[j] = float(driver.width[n]) if n < driver.width.size else 8.0
    return out


def _point_at(points: np.ndarray, dists: np.ndarray, d: float) -> np.ndarray:
    d = float(np.clip(d, dists[0], dists[-1]))
    return np.array([np.interp(d, dists, points[:, 0]), np.interp(d, dists, points[:, 1])])


def control_from_waypoints(points: np.ndarray, speed: float, p: ExpertParams,
                           dists: np.ndarray = WAYPOINT_DISTS, item_offset: float = 0.0,
                           widths: np.ndarray | None = None) -> dict:
    """Mismas reglas que ``ExpertDriver.act`` a partir de los puntos. Con
    ``widths`` (ancho de pista por punto) aplica también el corte de curva."""
    look = p.lookahead_base + p.lookahead_per_speed * max(0.0, speed)
    far = _point_at(points, dists, look * 2.0)
    far_signed = math.atan2(far[0], far[1])
    far_angle = abs(far_signed)
    tgt = _point_at(points, dists, look)
    cut = 0.0
    if p.cut > 0.0 and widths is not None:
        half = 0.5 * float(np.interp(np.clip(look, dists[0], dists[-1]), dists, widths))
        cut = math.copysign(p.cut * half * min(1.0, far_angle / max(1e-3, p.cut_angle)), far_signed)
    # Con un item a buscar, el desvío del item manda sobre el corte.
    tgt = np.array([tgt[0] + (item_offset if item_offset != 0.0 else cut), tgt[1]])
    angle = math.atan2(tgt[0], tgt[1])
    steer = float(np.clip(p.steer_sign * p.steer_gain * angle, -1.0, 1.0))
    act = {"steer": steer, "acceleration": 1.0, "brake": False, "drift": False,
           "angle": angle, "far_angle": far_angle}
    if far_angle > p.drift_angle and speed > p.drift_min_speed:
        act["drift"] = True
    if abs(angle) > p.brake_angle and speed > p.brake_min_speed:
        act["brake"] = True
        act["acceleration"] = 0.3
    return act
