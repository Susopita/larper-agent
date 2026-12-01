#!/usr/bin/env python3
"""Ciclo DAgger automático: entrenar alumno -> evaluar -> recolectar con él -> repetir.

Corre en el head (pc01). En cada ronda k:

1. Entrena ``student_d{k}`` en el nodo de entrenamiento (``--train-node``)
   partiendo del alumno anterior, con TODOS los datos (experto + rondas DAgger).
2. Lo evalúa a 3 vueltas con 20 karts Hard (``/srv/dldata/speed``, visible en
   el panel de estado).
3. Relanza los recolectores en ``--collect-nodes`` con ``student_d{k}``
   conduciendo (beta = prob. de que conduzca el experto, decreciente) hacia
   ``dagger_r{k+1}``.

Mientras un alumno entrena, los recolectores siguen generando datos con el
anterior (pipeline), así ningún recurso queda ocioso.

    PYTHONPATH=. /data/stk/venv/bin/python scripts/dagger_loop.py \
        --start-round 2 --init /srv/dldata/pretrained/student_v3.pt
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import time
from pathlib import Path

EXPERT = Path("/srv/dldata/expert")
PRETRAINED = Path("/srv/dldata/pretrained")
SPEED = Path("/srv/dldata/speed")
LOGS = EXPERT / "logs"
REPO = "/srv/dldata/repo"
PY = "/data/stk/venv/bin/python"
EXPERT_SET = "lookahead_base=6 lookahead_per_speed=0.55 steer_gain=1.5 drift_angle=0.55"
EVAL_TRACKS = "lighthouse candela_city cocoa_temple zengarden"
INFER = ("--periodic-rescue 0 --stuck-mode gauge --stuck-frames 24 --rescue-cooldown 72 "
         "--start-grace 72 --steer-mode mean --allow-drift-brake")


def sh(cmd: str, timeout: float = 120) -> str:
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (out.stdout + out.stderr).strip()


def ssh(ip: str, cmd: str, timeout: float = 60) -> str:
    return sh(
        f"timeout {int(timeout)} ssh -n -i ~/.ssh/labcluster -o BatchMode=yes "
        f"trainer@192.168.1.{ip} {shlex.quote(cmd)}",
        timeout=timeout + 10,
    )


def log(msg: str) -> None:
    print(f"[dagger {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def data_dirs() -> list[str]:
    dirs = [str(EXPERT / "data_v2")]
    dirs += sorted(str(d) for d in EXPERT.glob("dagger_r*") if d.is_dir())
    return dirs


def free_gpu_mb(ip: str) -> int:
    out = ssh(ip, "nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits", timeout=20)
    try:
        return int(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return 0


def pick_train_node(args) -> str:
    """Nodo con más VRAM libre: los learners de Ray (PPO) pueden ocupar 20+ GB."""
    while True:
        free = {ip: free_gpu_mb(ip) for ip in args.train_nodes}
        best = max(free, key=free.get)
        log(f"VRAM libre por nodo: {free} -> {best}")
        if free[best] >= args.min_free_mb:
            return best
        time.sleep(120)


def train(k: int, init: Path, args) -> Path:
    out = PRETRAINED / f"student_d{k}.pt"
    dirs = " ".join(data_dirs())
    for attempt in range(1, 4):
        logf = LOGS / f"distill_d{k}{'' if attempt == 1 else f'_try{attempt}'}.log"
        node = pick_train_node(args)
        # Caché por nodo (disco local); el primer uso en un nodo lo construye.
        cmd = (
            f"cd {REPO} && PYTHONPATH={REPO} setsid nohup {PY} -m stk_rl.distill "
            f"--data {dirs} --init {init} --output {out} --steps {args.steps} --lr {args.lr} "
            f"--eval-every 1000 --holdout-tracks zengarden --cache /data/stk/distill_cache2 "
            f"> {logf} 2>&1 < /dev/null &"
        )
        log(f"ronda {k}: entrenando {out.name} desde {init.name} en 192.168.1.{node} (intento {attempt})")
        ssh(node, cmd)
        while True:
            time.sleep(60)
            text = logf.read_text(errors="replace") if logf.exists() else ""
            if "[distill] OK" in text:
                log(f"ronda {k}: entrenamiento listo")
                return out
            if "Traceback" in text:
                log(f"ronda {k}: falló el intento {attempt} (ver {logf.name}); reintento")
                ssh(node, "pkill -f '^/data/stk/venv/bin/python -m stk_rl.distill' || true")
                time.sleep(30)
                break
    raise RuntimeError(f"distill d{k} falló 3 veces")


def evaluate(k: int, student: Path) -> None:
    out = SPEED / f"student_d{k}_3laps"
    cmd = (
        f"cd {REPO} && PYTHONPATH={REPO} setsid nohup {PY} scripts/eval_suite.py "
        f"--pretrained-state {student} --out {out} --tracks {EVAL_TRACKS} --laps 3 "
        f"--num-karts 20 --max-seconds 600 {INFER} > {SPEED}/student_d{k}_3laps.log 2>&1 < /dev/null &"
    )
    sh(cmd)
    log(f"ronda {k}: evaluación lanzada -> {out.name}")


def collect(k: int, student: Path, args) -> None:
    beta = max(args.beta_min, args.beta0 - args.beta_step * (k - 1))
    out = EXPERT / f"dagger_r{k + 1}"
    extra = (
        f"--laps 3 --num-karts 20 --noise-prob 0 --student {student} --beta {beta:.2f} "
        f"--set {EXPERT_SET}"
    )
    for i, ip in enumerate(args.collect_nodes):
        seed_base = 10000 * (k + 1) + 100 * (i + 1)
        cmd = (
            "for p in $(pgrep -f '^/data/stk/venv/bin/python scripts/expert_collect.py'); "
            "do kill $p; done; sleep 1; "
            f"bash {REPO}/scripts/launch_collect.sh {out} {seed_base} {args.procs} {args.races} {extra}"
        )
        log(ssh(ip, cmd))
    log(f"ronda {k}: recolectando con {student.name} (beta={beta:.2f}) -> {out.name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start-round", type=int, default=2)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--init", required=True)
    p.add_argument("--train-nodes", nargs="+", default=["16", "12", "13", "14"])
    p.add_argument("--min-free-mb", type=int, default=14000)
    p.add_argument("--collect-nodes", nargs="+", default=["11", "12", "14", "16"])
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--races", type=int, default=4)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--beta0", type=float, default=0.3)
    p.add_argument("--beta-step", type=float, default=0.05)
    p.add_argument("--beta-min", type=float, default=0.1)
    p.add_argument("--min-wait", type=float, default=900,
                   help="Segundos mínimos de recolección antes de reentrenar")
    args = p.parse_args()

    student = Path(args.init)
    k0 = args.start_round
    # El alumno inicial ya existe: evaluarlo y ponerlo a recolectar.
    evaluate(k0 - 1, student)
    collect(k0 - 1, student, args)
    for k in range(k0, k0 + args.rounds):
        time.sleep(args.min_wait)
        student = train(k, student, args)
        evaluate(k, student)
        collect(k, student, args)


if __name__ == "__main__":
    main()
