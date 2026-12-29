"""Reproducible benchmark: 50 Ohm CPW synthesis, 240-trial bias-tee Monte Carlo S21
across 5 MHz-25 GHz, and DC-40 GHz multi-lane coupled-line crosstalk.

All results are analytical and passive network models (not hardware VNA measurements).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optical_io_modeling import (
    HR_SILICON_SUBSTRATE,
    RT5880_SUBSTRATE,
    BiasTeeParams,
    CoupledLineParams,
    coupled_line_crosstalk,
    cpw_attenuation_db_per_cm,
    cpw_quasi_tem,
    run_bias_tee_monte_carlo,
    solve_cpw_gap_for_z0,
)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 50 Ohm CPW, 240-trial bias-tee S21 MC, and DC-40 GHz crosstalk study."
    )
    parser.add_argument("--trials", type=int, default=240, help="Bias-tee Monte Carlo trials.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "figures",
        help="Output directory for generated PNG figure.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    _configure_style()

    # 1. 50 Ohm CPW design curves (RT5880 CBCPW and HR-Si CPW)
    gaps_um = np.linspace(15.0, 180.0, 120)
    z0_rt = [
        cpw_quasi_tem(500.0, float(s), RT5880_SUBSTRATE, conductor_backed=True).z0_ohm
        for s in gaps_um
    ]
    z0_si = [
        cpw_quasi_tem(60.0, float(s), HR_SILICON_SUBSTRATE, conductor_backed=False).z0_ohm
        for s in gaps_um
    ]
    cpw_rt_50 = solve_cpw_gap_for_z0(50.0, 500.0, RT5880_SUBSTRATE, conductor_backed=True)
    cpw_si_50 = solve_cpw_gap_for_z0(50.0, 60.0, HR_SILICON_SUBSTRATE, conductor_backed=False)
    att_rt_25g = float(cpw_attenuation_db_per_cm([25e9], cpw_rt_50, RT5880_SUBSTRATE)["total_db_per_cm"][0])
    att_si_25g = float(cpw_attenuation_db_per_cm([25e9], cpw_si_50, HR_SILICON_SUBSTRATE)["total_db_per_cm"][0])

    # 2. Bias-tee 5 MHz - 25 GHz 240-trial Monte Carlo S21 insertion loss
    freqs_bt = np.logspace(np.log10(5e6), np.log10(25e9), 260)
    mc = run_bias_tee_monte_carlo(freqs_bt, BiasTeeParams(), n_trials=args.trials, seed=args.seed)

    # 3. Coupled-line DC-40 GHz crosstalk (tight pitch vs guard-grounded pitch)
    freqs_xt = np.linspace(0.05e9, 40e9, 400)
    xt_tight = coupled_line_crosstalk(
        freqs_xt,
        CoupledLineParams(
            coupling_k=0.018, eps_eff_even=2.02, eps_eff_odd=1.94, coupled_length_mm=6.0
        ),
    )
    xt_guard = coupled_line_crosstalk(
        freqs_xt,
        CoupledLineParams(
            coupling_k=0.006, eps_eff_even=1.99, eps_eff_odd=1.96, coupled_length_mm=6.0
        ),
    )

    # Generate 3-panel publication-grade figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.7), constrained_layout=True)

    # Panel (a): CPW Z0 vs slot gap
    ax1.axhline(50.0, color="#64748b", linestyle=":", lw=1.5, label="50 $\\Omega$ Target")
    ax1.plot(gaps_um, z0_rt, color="#0f766e", lw=2.3, label="RT5880 CBCPW ($w=500\\,\\mu$m)")
    ax1.plot(gaps_um, z0_si, color="#2563eb", lw=2.3, label="HR-Si CPW ($w=60\\,\\mu$m)")
    ax1.plot(cpw_rt_50.slot_gap_um, cpw_rt_50.z0_ohm, "*", color="#0f766e", ms=10.5, zorder=5)
    ax1.plot(cpw_si_50.slot_gap_um, cpw_si_50.z0_ohm, "*", color="#2563eb", ms=10.5, zorder=5)
    ax1.annotate(
        f"RT5880: s = {cpw_rt_50.slot_gap_um:.1f} $\\mu$m",
        xy=(cpw_rt_50.slot_gap_um, 50.0),
        xytext=(cpw_rt_50.slot_gap_um + 16.0, 39.5),
        fontsize=8.3,
        color="#0f766e",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.1},
    )
    ax1.annotate(
        f"HR-Si: s = {cpw_si_50.slot_gap_um:.1f} $\\mu$m",
        xy=(cpw_si_50.slot_gap_um, 50.0),
        xytext=(24.0, 71.0),
        fontsize=8.3,
        color="#2563eb",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 1.1},
    )
    ax1.set_title("(a) 50 $\\Omega$ CPW Impedance Synthesis")
    ax1.set_xlabel("CPW Slot Gap $s$ [$\\mu$m]")
    ax1.set_ylabel("Characteristic Impedance $Z_0$ [$\\Omega$]")
    ax1.set_xlim(15, 180)
    ax1.set_ylim(28, 86)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel (b): Bias-tee S21 insertion loss Monte Carlo
    f_ghz_bt = freqs_bt / 1e9
    ax2.fill_between(
        f_ghz_bt,
        mc["p05_il_db"],
        mc["p95_il_db"],
        color="#99f6e4",
        alpha=0.65,
        label=f"5th–95th %ile ({args.trials} MC trials)",
    )
    ax2.plot(f_ghz_bt, mc["nominal_il_db"], color="#0f766e", lw=2.2, label="Nominal Bias-Tee IL")
    ax2.plot(f_ghz_bt, mc["worst_case_il_db"], color="#b45309", lw=1.4, linestyle="--", label="Worst-Case Envelope")
    ax2.axhline(0.25, color="#dc2626", linestyle=":", lw=1.6, label="<0.25 dB Passband Target")
    ax2.set_xscale("log")
    ax2.set_xlim(5e-3, 25.0)
    ax2.set_ylim(0.0, 0.30)
    ax2.set_xticks([1e-2, 1e-1, 1.0, 10.0])
    ax2.xaxis.set_major_formatter(
        mticker.FuncFormatter(
            lambda x, _: f"{int(round(x * 1000))} MHz" if x < 1.0 else f"{int(round(x))} GHz"
        )
    )
    ax2.set_title(f"(b) Bias-Tee $S_{{21}}$ Loss ({args.trials}-Trial MC)")
    ax2.set_xlabel("Frequency (5 MHz – 25 GHz)")
    ax2.set_ylabel("Insertion Loss $-20\\log_{10}|S_{21}|$ [dB]")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
    sv_cmp = "<= 1" if float(mc["max_singular_value"]) <= 1.0 + 1e-12 else "> 1"
    ax2.text(
        0.97,
        0.08,
        f"Global P95 IL: {mc['global_p95_il_db']:.3f} dB\n"
        f"Global Max IL: {mc['global_worst_il_db']:.3f} dB\n"
        f"SVD $\\sigma_{{\\max}}(S)$: {mc['max_singular_value']:.4f} {sv_cmp}",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    # Panel (c): DC-40 GHz Coupled-line NEXT & FEXT
    f_ghz_xt = freqs_xt / 1e9
    ax3.plot(f_ghz_xt, xt_tight["next_db"], color="#dc2626", lw=2.0, label="Tight Pitch NEXT ($k=0.018$)")
    ax3.plot(f_ghz_xt, xt_tight["fext_db"], color="#ea580c", lw=1.8, linestyle="--", label="Tight Pitch FEXT")
    ax3.plot(f_ghz_xt, xt_guard["next_db"], color="#0f766e", lw=2.0, label="Guard-Grounded NEXT ($k=0.006$)")
    ax3.plot(f_ghz_xt, xt_guard["fext_db"], color="#2563eb", lw=1.8, linestyle="--", label="Guard-Grounded FEXT")
    ax3.axvline(35.0, color="#64748b", linestyle=":", lw=1.4)
    ax3.text(34.3, -21.0, "35 GHz", ha="right", va="top", fontsize=8.3, color="#475569", fontweight="bold")
    ax3.set_title("(c) Coupled-Line Crosstalk (DC–40 GHz, $\\ell=6$ mm)")
    ax3.set_xlabel("Frequency [GHz]")
    ax3.set_ylabel("Crosstalk Magnitude [dB]")
    ax3.set_xlim(0.0, 40.0)
    ax3.set_ylim(-75.0, -18.0)
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig_path = args.out_dir / "rf_cpw_biastee_si.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    idx_35g = int(np.argmin(np.abs(f_ghz_xt - 35.0)))
    mask_dc_35g = f_ghz_xt <= 35.0
    elapsed_s = time.perf_counter() - t0
    summary = {
        "model_scope": "Analytical CPW and passive network models (not hardware VNA measurements)",
        "elapsed_seconds": round(elapsed_s, 3),
        "cpw_50ohm_synthesis": {
            "rt5880_cbcpw_w500um": {
                "slot_gap_um": round(cpw_rt_50.slot_gap_um, 2),
                "eps_eff": round(cpw_rt_50.eps_eff, 3),
                "attenuation_25ghz_db_per_cm": round(att_rt_25g, 3),
            },
            "hr_silicon_cpw_w60um": {
                "slot_gap_um": round(cpw_si_50.slot_gap_um, 2),
                "eps_eff": round(cpw_si_50.eps_eff, 3),
                "attenuation_25ghz_db_per_cm": round(att_si_25g, 3),
            },
        },
        "bias_tee_monte_carlo_5mhz_25ghz": {
            "n_trials": args.trials,
            "nominal_max_il_db": round(float(np.max(mc["nominal_il_db"])), 4),
            "global_p95_il_db": round(float(mc["global_p95_il_db"]), 4),
            "global_worst_il_db": round(float(mc["global_worst_il_db"]), 4),
            "worst_return_loss_db": round(float(mc["worst_return_loss_db"]), 2),
            "max_passivity_sum": round(float(mc["max_passivity_sum"]), 6),
            "max_singular_value": round(float(mc["max_singular_value"]), 6),
        },
        "coupled_line_crosstalk_dc_to_35ghz": {
            "tight_pitch_worst_next_dc_35ghz_db": round(
                float(np.max(xt_tight["next_db"][mask_dc_35g])), 2
            ),
            "tight_pitch_fext_35ghz_db": round(float(xt_tight["fext_db"][idx_35g]), 2),
            "guard_grounded_worst_next_dc_35ghz_db": round(
                float(np.max(xt_guard["next_db"][mask_dc_35g])), 2
            ),
            "guard_grounded_fext_35ghz_db": round(float(xt_guard["fext_db"][idx_35g]), 2),
            "tight_max_singular_value_4x4": round(float(xt_tight["max_singular_value"]), 6),
            "guard_max_singular_value_4x4": round(float(xt_guard["max_singular_value"]), 6),
        },
        "figure": str(fig_path.name),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
