"""Generate the 2-panel SIMAX performance figure from saved JSON benchmark results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = REPO_ROOT / "results_simax"
FIG_DIR = REPO_ROOT / "manuscript_simax" / "figures"


def main() -> None:
    tab3 = json.loads((RES_DIR / "table3_random_scaling.json").read_text(encoding="utf-8"))
    tab4 = json.loads((RES_DIR / "table4_structured_scaling.json").read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.labelsize": 8.8,
            "axes.titlesize": 9.0,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.65), constrained_layout=True)

    # Panel (a): Full-spectrum recovery rate (%) vs tensor order m across random dense tensors
    orders = [3, 4, 5, 6, 8]
    ours_pct, hom_pct, sdp_pct = [], [], []
    for m in orders:
        rows_m = [r for r in tab3 if r["m"] == m]
        tot_t = sum(r["trials"] for r in rows_m)
        ours_ok = sum(int(str(r["ours_cert_rate"]).split("/")[0]) for r in rows_m)
        hom_ok = sum(r["trials"] - r["hom_real_mismatch_trials"] for r in rows_m)
        sdp_ok = 0
        for r in rows_m:
            if r["sdp_ok_rate"] != "scale limit" and r["sdp_ok_rate"] is not None:
                sdp_ok += int(str(r["sdp_ok_rate"]).split("/")[0])
        ours_pct.append(100.0 * ours_ok / tot_t)
        hom_pct.append(100.0 * hom_ok / tot_t)
        sdp_pct.append(100.0 * sdp_ok / tot_t)

    ax1.plot(orders, ours_pct, "-o", color="#111111", lw=1.5, ms=4.8, label="Projective Interval Newton")
    ax1.plot(orders, hom_pct, "--^", color="#2b5c8f", lw=1.3, ms=4.6, label="Complex Homotopy (Chen et al.)")
    ax1.plot(orders, sdp_pct, ":s", color="#9e2a2b", lw=1.4, ms=4.5, label="Jacobian SDP (Cui et al.)")
    ax1.set_xticks(orders)
    ax1.set_ylim(-6, 108)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_xlabel(r"Tensor order $m$ (random $\mathcal{A}\in\mathtt{S}^m(\mathbb{R}^n)$)")
    ax1.set_ylabel("Complete recovery rate (%)")
    ax1.set_title("(a) Completeness across tensor orders")
    ax1.grid(True, ls=":", lw=0.5, alpha=0.65)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.02, 0.09), frameon=True, framealpha=0.95)

    # Panel (b): Dimensional runtime scaling on Trigonometric Quartic (n = 5..16) & Pairwise Quartic (n = 4..7)
    pq = tab4["pairwise_quartic"]
    sq = tab4["sin_quartic"]

    ax2.plot(
        [r["n"] for r in pq],
        [r["ours_time"] for r in pq],
        "-o",
        color="#111111",
        lw=1.5,
        ms=4.8,
        label=r"Ours: $\sum_{i<j}(x_i-x_j)^4$",
    )
    ax2.plot(
        [r["n"] for r in pq],
        [r["hom_time"] for r in pq],
        "--^",
        color="#2b5c8f",
        lw=1.3,
        ms=4.5,
        label=r"Homotopy: $\sum_{i<j}(x_i-x_j)^4$",
    )
    ax2.plot(
        [r["n"] for r in sq],
        [r["ours_time"] for r in sq],
        "-d",
        color="#2d6a4f",
        lw=1.5,
        ms=4.6,
        label=r"Ours: $\sin(\sum i_q)$",
    )
    sq_hom = [r for r in sq if r["hom_time"] is not None]
    ax2.plot(
        [r["n"] for r in sq_hom],
        [r["hom_time"] for r in sq_hom],
        ":v",
        color="#9e2a2b",
        lw=1.3,
        ms=4.5,
        label=r"Homotopy: $\sin(\sum i_q)$",
    )
    ax2.axhline(30.0, color="#777777", lw=0.7, ls="-.")
    ax2.text(11.3, 16.5, "30 s timeout", fontsize=7.0, color="#555555")
    ax2.set_yscale("log")
    ax2.set_xticks([4, 6, 8, 10, 12, 14, 16])
    ax2.set_ylim(1e-2, 6000.0)
    ax2.set_xlabel(r"Ambient dimension $n$ ($m=4$)")
    ax2.set_ylabel("CPU time (s, log scale)")
    ax2.set_title("(b) Dimensional runtime scaling")
    ax2.grid(True, which="both", ls=":", lw=0.5, alpha=0.65)
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=6.5, columnspacing=0.8)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "fig_performance.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved updated SIMAX figure to {out_path}")


if __name__ == "__main__":
    main()
