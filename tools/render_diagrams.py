"""Generate committed SVG hero banner, architecture diagram, social card, and chart.

Every SVG uses explicit width/height/viewBox and zero <foreignObject> elements
so GitHub renders them reliably in both light and dark themes. All numeric
annotations on the social card and chart are loaded directly from docs/metrics.json.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
ASSETS_DIR = REPO_ROOT / "assets"
SHOTS_DIR = DOCS_DIR / "screenshots"
TMPL_DIR = REPO_ROOT / "tools" / "templates"


def _load_metrics() -> dict:
    return json.loads((DOCS_DIR / "metrics.json").read_text(encoding="utf-8"))["metrics"]


def _load_exp(name: str) -> dict:
    return json.loads((DOCS_DIR / "experiments" / name).read_text(encoding="utf-8"))


def write_svgs() -> None:
    shutil.copyfile(TMPL_DIR / "banner.svg", DOCS_DIR / "banner.svg")
    shutil.copyfile(TMPL_DIR / "architecture.svg", DOCS_DIR / "architecture.svg")


def _load_fonts() -> tuple:
    base = "/usr/share/fonts/truetype/dejavu"
    try:
        return (
            ImageFont.truetype(f"{base}/DejaVuSans-Bold.ttf", 52),
            ImageFont.truetype(f"{base}/DejaVuSans.ttf", 24),
            ImageFont.truetype(f"{base}/DejaVuSans.ttf", 21),
            ImageFont.truetype(f"{base}/DejaVuSans-Bold.ttf", 32),
            ImageFont.truetype(f"{base}/DejaVuSans-Bold.ttf", 15),
        )
    except OSError:
        d = ImageFont.load_default()
        return (d, d, d, d, d)


def write_social_preview_png(m: dict) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1280, 640), color=(11, 18, 32))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 1280, 12], fill=(56, 189, 248))
    draw.rounded_rectangle([40, 44, 1240, 596], radius=18, outline=(30, 58, 95), width=2)

    font_title, font_sub, font_body, font_stat, font_lbl = _load_fonts()

    draw.text(
        (84, 86),
        "jayanthkodamachili / stockout-censored-demand",
        fill=(148, 163, 184),
        font=font_lbl,
    )
    draw.text((84, 124), "stockout-censored-demand", fill=(56, 189, 248), font=font_title)
    draw.text(
        (84, 204),
        "A POS sales table records units sold rather than units demanded,",
        fill=(226, 232, 240),
        font=font_sub,
    )
    draw.text(
        (84, 238),
        "so naive models mistake empty shelves for zero demand.",
        fill=(226, 232, 240),
        font=font_sub,
    )

    cards = [
        ("OBSERVED RMSE TRAP", f"+{m['observed_rmse_delta']:.4f} worse", (248, 113, 113)),
        ("180-DAY NET SAVINGS", f"${m['net_cost_savings_usd']:,.2f}", (52, 211, 153)),
        (
            "LOSING SKUS (HONEST)",
            f"{m['skus_where_imputation_lost']} / {m['total_skus']} SKUs",
            (251, 191, 36),
        ),
        (
            "VERIFIED RECEIPTS",
            f"{m['tests_total']} tests | {m['coverage_line_pct']:.1f}%",
            (129, 140, 248),
        ),
    ]
    card_w = 262
    gap = 20
    start_x = 84
    y0 = 330
    for idx, (label, val, accent) in enumerate(cards):
        x0 = start_x + idx * (card_w + gap)
        draw.rounded_rectangle(
            [x0, y0, x0 + card_w, y0 + 148],
            radius=12,
            fill=(19, 34, 56),
            outline=accent,
            width=2,
        )
        draw.text((x0 + 18, y0 + 22), label, fill=(148, 163, 184), font=font_lbl)
        draw.text((x0 + 18, y0 + 70), val, fill=accent, font=font_stat)

    draw.text(
        (84, 526),
        "Offline SQL window reconstruction + Newton-boosted trees + (R, S) replenishment audit",
        fill=(148, 163, 184),
        font=font_body,
    )
    img.save(ASSETS_DIR / "social-preview.png")


def write_report_screenshot(m: dict, e2: dict, e4: dict) -> None:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=140)
    fig.patch.set_facecolor("#ffffff")

    ax1 = axes[0]
    sweep = e2["sweep"]
    xs = [row["train_stockout_prevalence_pct"] for row in sweep]
    ys = [row["net_cost_savings_usd"] / 1000.0 for row in sweep]
    colors = ["#dc2626" if y < 0 else "#0284c7" for y in ys]
    ax1.axhline(0.0, color="#475569", linestyle="--", linewidth=1.0)
    ax1.plot(xs, ys, color="#0284c7", linewidth=2.0, zorder=2)
    ax1.scatter(xs, ys, c=colors, s=55, zorder=3)
    ax1.set_title("Net 180-Day Savings vs. Stockout Prevalence", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Training Stockout Prevalence (%)", fontsize=10)
    ax1.set_ylabel("Net Inventory Savings ($ Thousands)", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2 = axes[1]
    tiers = [r["abc_tier"] + f"-Tier ({r['sku_count']})" for r in e4["by_abc_tier"]]
    vals = [r["net_savings_usd"] / 1000.0 for r in e4["by_abc_tier"]]
    bars = ax2.bar(tiers, vals, color=["#059669", "#0284c7", "#64748b"], width=0.55)
    ax2.set_title("Net Savings Concentration by ABC Tier", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Net 180-Day Savings ($ Thousands)", fontsize=10)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    for bar, v in zip(bars, vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 2.0,
            f"${v:.1f}k",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(
        f"stockout-censored-demand: Observed RMSE +{m['observed_rmse_delta']:.4f} worse, "
        f"yet Net Savings ${m['net_cost_savings_usd']:,.2f} ({m['rows_total']:,} rows)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(SHOTS_DIR / "report_overview.png")
    plt.close(fig)

    manifest = {
        "screenshots": [
            {
                "file": "docs/screenshots/report_overview.png",
                "source_data": [
                    "docs/metrics.json",
                    "docs/experiments/exp2_stockout_frequency_crossover.json",
                    "docs/experiments/exp4_abc_xyz_tier_breakdown.json",
                ],
                "dimensions": [1750, 672],
                "legible_light_background": True,
            }
        ]
    }
    (SHOTS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> int:
    m = _load_metrics()
    e2 = _load_exp("exp2_stockout_frequency_crossover.json")
    e4 = _load_exp("exp4_abc_xyz_tier_breakdown.json")
    write_svgs()
    write_social_preview_png(m)
    write_report_screenshot(m, e2, e4)
    print(
        "[render_diagrams] Generated banner.svg, architecture.svg, "
        "social-preview.png, and report_overview.png"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
