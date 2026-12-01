#!/usr/bin/env python3
"""Panel HTTP de solo lectura para progreso, checkpoints y videos."""

from __future__ import annotations

import json
import os
import time
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

RESULTS = Path("/srv/dldata/ray_results")
WATCH = Path("/srv/dldata/repo/watch")
RUN_GLOBS = tuple(os.environ.get("RUN_GLOBS", "ft_*,larper20_*").split(","))


def tail_jsonl(path: Path, n=200):
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines[-n:]:
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows


def latest_checkpoint(run: Path):
    best = None
    for p in run.glob("checkpoint_*"):
        if not p.is_dir():
            continue
        suffix = p.name.replace("checkpoint_", "").split("_")[0]
        try:
            n = int(suffix)
        except ValueError:
            continue
        if best is None or n > best[0]:
            best = (n, p)
    return best


def status():
    runs = []
    candidates = {p for g in RUN_GLOBS for p in RESULTS.glob(g)}
    for run in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)[:12]:
        if not run.is_dir():
            continue
        rows = tail_jsonl(run / "progress.jsonl")
        last = rows[-1] if rows else None
        ckpt = latest_checkpoint(run)
        runs.append({
            "name": run.name,
            "mtime": time.strftime("%H:%M:%S", time.localtime(run.stat().st_mtime)),
            "iter": last.get("iter") if last else None,
            "steps": last.get("num_env_steps") if last else None,
            "return": last.get("episode_return_mean") if last else None,
            "dt": last.get("dt_s") if last else None,
            "ep_len": last.get("episode_len_mean") if last else None,
            "bc_kl": last.get("bc_kl") if last else None,
            "returns": [r.get("episode_return_mean") for r in rows[-40:]],
            "checkpoint": ckpt[1].name if ckpt else None,
            "checkpoint_n": ckpt[0] if ckpt else None,
            "last_rows": rows[-8:],
        })
    evals = []
    if WATCH.is_dir():
        for d in sorted(WATCH.glob("larper20_*"), key=lambda p: p.stat().st_mtime, reverse=True)[:8]:
            if not d.is_dir():
                continue
            summary = d / "summary.json"
            if not summary.is_file():
                continue
            try:
                data = json.loads(summary.read_text(encoding="utf-8"))
            except Exception:
                continue
            detail = (data.get("details") or [{}])[-1]
            video = None
            for v in d.rglob("view_0.mp4"):
                video = str(v.relative_to(WATCH))
                break
            evals.append({
                "name": d.name,
                "track": detail.get("track"),
                "position": detail.get("position"),
                "finished": detail.get("finished"),
                "top1": data.get("top1"),
                "top14": data.get("top14"),
                "video": video,
                "mtime": time.strftime("%H:%M:%S", time.localtime(d.stat().st_mtime)),
            })
    return {
        "runs": runs,
        "evals": evals,
        "experiments": experiments_status(),
        "notes": read_notes(),
        "now": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


# Barridos de inferencia (scripts/eval_suite.py) guardados en /srv/dldata/speed.
SPEED = Path(os.environ.get("SPEED_DIR", "/srv/dldata/speed"))
CONFIG_KEYS = (
    "periodic_rescue_steps", "stuck_mode", "gauge_threshold", "stuck_frames",
    "rescue_cooldown", "steer_mode", "accel_floor", "nitro",
)


def read_notes() -> str:
    try:
        return (SPEED / "NOTES.md").read_text(encoding="utf-8")
    except OSError:
        return ""


def experiments_status(limit: int = 16) -> list[dict]:
    """Estado en vivo de cada experimento: carreras terminadas y la que corre."""
    if not SPEED.is_dir():
        return []
    dirs = [d for d in SPEED.iterdir() if d.is_dir() and (d / "manifest.json").is_file()]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for d in dirs[:limit]:
        try:
            cfg = json.loads((d / "manifest.json").read_text(encoding="utf-8")).get("config", {})
        except Exception:
            cfg = {}
        races, current, total = [], None, None
        log = SPEED / f"{d.name}.log"
        try:
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
        for line in lines:
            if line.startswith("[eval] race "):
                # "[eval] race 2/6 track=abyss seed=..."
                parts = line.split()
                try:
                    total = int(parts[2].split("/")[1])
                except (IndexError, ValueError):
                    pass
                current = next((p.split("=", 1)[1] for p in parts if p.startswith("track=")), None)
            elif line.startswith('{"track"'):
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                stats = row.get("agent_stats") or {}
                races.append({
                    "track": row.get("track"),
                    "finished": row.get("finished"),
                    "time": row.get("finish_time"),
                    "distance": row.get("overall_distance"),
                    "position": row.get("position"),
                    "rescues": (stats.get("rescue_stuck") or 0) + (stats.get("rescue_periodic") or 0),
                    "slow_frac": stats.get("slow_frac"),
                })
        done = (d / "summary.json").is_file()
        finished = [r for r in races if r["finished"] and r["time"]]
        out.append({
            "name": d.name,
            "config": {k: cfg.get(k) for k in CONFIG_KEYS if k in cfg},
            "model": Path(str(cfg.get("pretrained_state") or cfg.get("checkpoint") or "")).name,
            "done": done,
            "current": None if done or (current and races and races[-1]["track"] == current) else current,
            "progress": f"{len(races)}/{total or '?'}",
            "finished": f"{len(finished)}/{len(races)}",
            "mean_time": round(sum(r["time"] for r in finished) / len(finished), 1) if finished else None,
            "races": races,
            "mtime": time.strftime("%H:%M:%S", time.localtime(d.stat().st_mtime)),
        })
    return out


def html():
    return """<!doctype html><html><head><meta charset="utf-8">
<title>LarpNet monitor</title>
<style>
body{font-family:system-ui,Segoe UI,sans-serif;margin:24px;background:#10131a;color:#e7ebf3}
h1{font-size:20px} h2{font-size:16px;margin-top:24px;color:#9fb3d1}
table{border-collapse:collapse;width:100%;margin-top:8px}
th,td{padding:6px 8px;border-bottom:1px solid #2a3140;text-align:left;font-size:13px}
th{color:#9fb3d1;font-weight:600} tr:hover{background:#181d27}
a{color:#7db7ff} .muted{color:#72809a} .ok{color:#71e0a0}
pre{background:#161b24;padding:8px;border-radius:6px;overflow:auto;font-size:11px}
</style></head><body>
<h1>LarpNet · monitor de entrenamiento</h1>
<div class="muted" id="clock"></div>
<h2>Objetivo y notas</h2><pre id="notes" style="white-space:pre-wrap;font-size:13px"></pre>
<h2>Experimentos de inferencia (20 karts · Hard)</h2><table id="exps"></table>
<h2>Runs</h2><table id="runs"></table>
<h2>Últimas evaluaciones / videos</h2><table id="evals"></table>
<div class="muted">Se actualiza cada 5 s. Panel de solo lectura.</div>
<script>
function spark(v){v=(v||[]).filter(x=>x!=null);if(v.length<2)return '';
  const lo=Math.min(...v),hi=Math.max(...v),w=120,h=24,r=(hi-lo)||1;
  const pts=v.map((y,i)=>`${(i/(v.length-1)*w).toFixed(1)},${(h-(y-lo)/r*h).toFixed(1)}`).join(' ');
  return `<svg width="${w}" height="${h}"><polyline fill="none" stroke="#7db7ff" stroke-width="1.5" points="${pts}"/></svg>`;}
async function tick(){
  try{
    const r=await fetch('/api/status',{cache:'no-store'}); const d=await r.json();
    document.getElementById('clock').textContent='actualizado '+d.now;
    document.getElementById('notes').textContent=d.notes||'(sin notas)';
    const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
    const cfg=c=>Object.entries(c||{}).map(([k,v])=>`${esc(k)}=${esc(v)}`).join(' ');
    const race=r=>{const t=r.finished?`<span class="ok">${Number(r.time).toFixed(1)}s</span>`:`<span style="color:#ff8a80">DNF ${Math.round(r.distance||0)}m</span>`;
      return `${esc(r.track)}: ${t} · P${esc(r.position)} · ${esc(r.rescues)} resc`+(r.slow_frac==null?'':` · lento ${(100*r.slow_frac).toFixed(0)}%`);};
    document.getElementById('exps').innerHTML='<tr><th>experimento</th><th>estado</th><th>terminadas</th><th>tiempo medio</th><th>carreras</th><th>config</th></tr>'+
      (d.experiments||[]).map(x=>`<tr><td>${esc(x.name)}<div class="muted">${esc(x.model)}</div></td>`+
        `<td>${x.done?'<span class="ok">listo</span>':'⏳ '+esc(x.progress)+(x.current?'<div class="muted">corriendo '+esc(x.current)+'</div>':'')}</td>`+
        `<td>${esc(x.finished)}</td><td>${x.mean_time==null?'':x.mean_time+' s'}</td>`+
        `<td style="font-size:12px">${x.races.map(race).join('<br>')}</td><td class="muted" style="font-size:11px">${cfg(x.config)}</td></tr>`).join('');
    document.getElementById('runs').innerHTML='<tr><th>run</th><th>iter</th><th>steps</th><th>return</th><th>tendencia (últimas 40)</th><th>ep len (s)</th><th>bc_kl</th><th>dt</th><th>checkpoint</th></tr>'+
      d.runs.map(x=>`<tr><td>${x.name}</td><td>${x.iter??''}</td><td>${x.steps??''}</td><td>${x.return==null?'':x.return.toFixed(2)}</td><td>${spark(x.returns)}</td><td>${x.ep_len==null?'':(x.ep_len/24).toFixed(0)}</td><td>${x.bc_kl==null?'':Number(x.bc_kl).toFixed(3)}</td><td>${x.dt??''}</td><td>${x.checkpoint??''}</td></tr>`).join('');
    document.getElementById('evals').innerHTML='<tr><th>eval</th><th>track</th><th>pos</th><th>top1</th><th>top14</th><th>video</th></tr>'+
      d.evals.map(x=>`<tr><td>${x.name}</td><td>${x.track??''}</td><td>${x.position??''}</td><td>${x.top1??''}</td><td>${x.top14??''}</td><td>${x.video?`<a href="/watch/${x.video}" target="_blank">MP4</a>`:''}</td></tr>`).join('');
  }catch(e){document.getElementById('clock').textContent='error: '+e}
}
tick(); setInterval(tick,5000);
</script></body></html>"""


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WATCH), **kwargs)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            body = html().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/api/status":
            body = json.dumps(status(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/watch/"):
            rel = unquote(self.path[len("/watch/"):])
            target = (WATCH / rel).resolve()
            try:
                target.relative_to(WATCH.resolve())
            except ValueError:
                self.send_error(403); return
            if not target.is_file():
                self.send_error(404); return
            self.send_response(200)
            ctype = "video/mp4" if target.suffix == ".mp4" else "application/octet-stream"
            size = target.stat().st_size
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with target.open("rb") as f:
                while True:
                    chunk = f.read(1024 * 256)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            return
        self.send_error(404)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("MONITOR_PORT", "8080"))
    print(f"monitor http://0.0.0.0:{port}/", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
