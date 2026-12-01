import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from stk_agent.config import RaceSettings
from stk_agent.gym_env import STKPixelEnv
def main():
    s = RaceSettings(track="lighthouse", kart="random", bot_kart="random", avoid_duplicate_karts=False, laps=1,
                     num_karts=5, difficulty=2, seed=3, width=240, height=136, tick_hz=24, policy_hz=24, rgb_hz=24,
                     quality="sd", max_seconds=30)
    env = STKPixelEnv(settings=s, privileged=True, enable_look_back=True)
    rgb, info = env.reset(seed=3)
    for _ in range(100):
        rgb, r, t, tr, info = env.step(env.action_space.sample())
    pv = info.get("privileged") or {}
    global desc
    def desc(v, d=0):
        if isinstance(v, dict): return {k: desc(x, d+1) for k, x in list(v.items())[:40]}
        if isinstance(v, list): return [f"list[{len(v)}]", desc(v[0], d+1) if v else None]
        if isinstance(v, np.ndarray): return f"array{v.shape}"
        return type(v).__name__ + ":" + str(v)[:40]
    print(json.dumps(desc(pv), indent=1)[:4000])
    print("track keys:", list(env.base.track.keys()))
    env.close()

if __name__ == "__main__":
    main()
