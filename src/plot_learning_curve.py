"""Generate a clean dark-mode SVG learning curve from live_training_log.csv (zero extra deps)."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_CSV = ROOT / "stages" / "03_train" / "output" / "live_training_log.csv"
OUT_SVG = ROOT / "stages" / "04_eval" / "output" / "learning_curve.svg"


def main() -> None:
    if not LOG_CSV.exists():
        print(f"No log found at {LOG_CSV}. Run `python src/train_live_ppo.py` first.")
        return

    runs, waves, rewards = [], [], []
    with LOG_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            runs.append(int(row["run_id"]))
            waves.append(int(row["max_wave"]))
            rewards.append(float(row["run_reward"]))

    if not runs:
        print("Log file is empty.")
        return

    w, h = 760, 340
    ml, mr, mt, mb = 58, 28, 48, 46
    pw, ph = w - ml - mr, h - mt - mb

    max_x = max(2, len(runs))
    max_y = max(5, max(waves) + 1)

    def sx(i: int) -> float:
        return ml + (i / max(1, max_x - 1)) * pw

    def sy(val: float) -> float:
        return mt + ph - (val / max_y) * ph

    # Rolling mean (window=5)
    roll = []
    for i in range(len(waves)):
        win = waves[max(0, i - 4) : i + 1]
        roll.append(sum(win) / len(win))

    raw_pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(waves))
    roll_pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(roll))

    grid_lines = []
    for yv in range(0, max_y + 1, max(1, max_y // 5)):
        yy = sy(yv)
        grid_lines.append(
            f'<line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" stroke="#30363d" stroke-dasharray="4 4"/>'
            f'<text x="{ml - 10}" y="{yy + 4:.1f}" fill="#8b949e" font-size="11" text-anchor="end">{yv}</text>'
        )

    dots = "\n".join(
        f'<circle cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="3.2" fill="#58a6ff" opacity="0.75"/>'
        for i, v in enumerate(waves)
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="100%" height="100%" rx="10" fill="#0d1117"/>
  <text x="{ml}" y="28" fill="#f0f6fc" font-family="Segoe UI, sans-serif" font-size="16" font-weight="600">
    Brotato Live PPO Learning Curve (Runs: {len(runs)} | Best Wave: {max(waves)} | Mean: {sum(waves)/len(waves):.2f})
  </text>
  {''.join(grid_lines)}
  <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{h - mb}" stroke="#8b949e"/>
  <line x1="{ml}" y1="{h - mb}" x2="{w - mr}" y2="{h - mb}" stroke="#8b949e"/>
  <polyline fill="none" stroke="#58a6ff" stroke-width="1.5" opacity="0.45" points="{raw_pts}"/>
  {dots}
  <polyline fill="none" stroke="#3fb950" stroke-width="3" points="{roll_pts}"/>
  <text x="{w / 2:.1f}" y="{h - 12}" fill="#8b949e" font-family="Segoe UI, sans-serif" font-size="12" text-anchor="middle">Live Episode #</text>
  <text x="18" y="{mt + ph / 2:.1f}" fill="#8b949e" font-family="Segoe UI, sans-serif" font-size="12" text-anchor="middle" transform="rotate(-90 18 {mt + ph / 2:.1f})">Max Wave Reached</text>
  <rect x="{w - 210}" y="14" width="10" height="10" rx="2" fill="#58a6ff"/>
  <text x="{w - 195}" y="23" fill="#c9d1d9" font-family="Segoe UI, sans-serif" font-size="11">Episode wave</text>
  <rect x="{w - 115}" y="14" width="10" height="10" rx="2" fill="#3fb950"/>
  <text x="{w - 100}" y="23" fill="#c9d1d9" font-family="Segoe UI, sans-serif" font-size="11">5-run avg</text>
</svg>
"""
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(svg, encoding="utf-8")
    print(f"Wrote {OUT_SVG} ({len(runs)} runs, best_wave={max(waves)}, mean_wave={sum(waves)/len(waves):.2f})")


if __name__ == "__main__":
    main()
