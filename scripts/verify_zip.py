#!/usr/bin/env python3
"""Verificación propia de un zip de entrega (estructura, manifiesto, carga e inferencia).

    python3 -I scripts/verify_zip.py submissions/ruta1_2/the_six_and_seven.zip

Se ejecuta en una carpeta temporal aislada (sin el repo en sys.path).
"""

import importlib.util
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

GROUP = "the_six_and_seven"
KEYS = {"steer", "acceleration", "brake", "nitro", "drift", "fire", "rescue"}


def check(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    return cond


def main():
    zpath = Path(sys.argv[1]).resolve()
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zpath) as z:
            names = z.namelist()
            ok &= check(all(n.startswith(f"{GROUP}/") for n in names), f"todo dentro de {GROUP}/")
            z.extractall(tmp)
        root = Path(tmp) / GROUP
        for f in ("agent.json", "requirements.txt"):
            ok &= check((root / f).is_file(), f"existe {f}")
        man = json.loads((root / "agent.json").read_text())
        ok &= check(man.get("name") == GROUP, f'name == "{GROUP}"')
        entry = root / man.get("entry", "")
        ok &= check(entry.is_file(), f'entry "{man.get("entry")}" existe')
        ok &= check(bool(man.get("class")), f'class "{man.get("class")}"')
        cfg = man.get("config", {})
        ckpt = root / cfg.get("checkpoint", "")
        ok &= check(ckpt.is_file(), f'checkpoint "{cfg.get("checkpoint")}" existe ({ckpt.stat().st_size/1e6:.1f} MB)' if ckpt.is_file() else "checkpoint existe")
        for t, rel in (cfg.get("per_track_models") or {}).items():
            ok &= check((root / rel).is_file(), f"modelo de pista {t}: {rel}")
        size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) / 1e6
        print(f"INFO tamaño descomprimido: {size:.1f} MB")
        # Carga aislada desde otra carpeta de trabajo.
        import os
        os.chdir(tempfile.gettempdir())
        sys.path.insert(0, str(entry.parent))
        # Carga 1: importlib SIN registrar en sys.modules (cargador mínimo).
        spec = importlib.util.spec_from_file_location("agent_min", entry)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        check(True, "importlib sin sys.modules: carga OK")
        # Carga 2: importlib registrando en sys.modules (cargador típico).
        spec = importlib.util.spec_from_file_location("agent_mod", entry)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["agent_mod"] = mod
        spec.loader.exec_module(mod)
        check(True, "importlib con sys.modules: carga OK")
        t0 = time.time()
        agent = getattr(mod, man["class"])(cfg)
        ok &= check(True, f"Agent(config) construido en {time.time() - t0:.1f}s")
        if hasattr(agent, "reset"):
            agent.reset()
        rng = np.random.default_rng(0)
        t0 = time.time()
        for _ in range(30):
            act = agent.act(rng.integers(0, 255, (136, 240, 3), dtype=np.uint8))
        dt = (time.time() - t0) / 30 * 1000
        ok &= check(KEYS <= set(act), f"act() devuelve {sorted(act)}")
        ok &= check(-1.0 <= act["steer"] <= 1.0 and 0.0 <= act["acceleration"] <= 1.0, "rangos de steer/acceleration válidos")
        print(f"INFO {dt:.1f} ms por paso")
        try:
            import torch
            if torch.cuda.is_available():
                print(f"INFO VRAM pico: {torch.cuda.max_memory_allocated() / 1e6:.0f} MB (límite 5000 MB)")
        except Exception:
            pass
        if hasattr(agent, "close"):
            agent.close()
    print("RESULTADO:", "TODO OK" if ok else "HAY PROBLEMAS")


if __name__ == "__main__":
    main()
