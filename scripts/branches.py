"""Lista las bifurcaciones del grafo de cada pista y la longitud de cada rama."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from stk_agent.config import RaceSettings
    from stk_agent.gym_env import STKPixelEnv
    from stk_rl.expert import ExpertDriver, ExpertParams
    for t in sys.argv[1:]:
        s = RaceSettings(track=t, kart="random", bot_kart="random", avoid_duplicate_karts=False, laps=1,
                         num_karts=2, difficulty=2, seed=1, width=240, height=136, tick_hz=24, policy_hz=24,
                         rgb_hz=24, quality="sd", max_seconds=5)
        try:
            env = STKPixelEnv(settings=s, privileged=True, enable_look_back=True)
            env.reset(seed=1)
            d = ExpertDriver(env.base.track, ExpertParams())
            env.close()
        except Exception as e:
            print(t, "error", str(e)[:80]); continue
        rows = [f"n{i}: ramas {v['succ']} largo {[round(x) for x in v['len']]} -> {v['best']}"
                for i, v in d.branch_info.items()]
        print(f"{t:22s} bifurcaciones={len(rows)}  " + " | ".join(rows[:4]))


if __name__ == "__main__":
    main()
