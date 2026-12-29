"""Reproducible benchmark: 1550 nm coherent receiver linearity, PAM4/PAM8 EQ,
8-16 channel WDM throughput scaling, closed-loop CDR, and 50 GBd energy trade-off.

All results are analytical and numerical link-level models (not experimental chip
measurements). Default CLI runs complete in <3 seconds locally; pass
``--bits 2000000`` for large-sample Slurm/HPC Monte Carlo campaigns.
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
import numpy as np

# Allow direct invocation via `python examples/run_wdm_pam_scaling_study.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optical_io_modeling import (
    CdrSimulationConfig,
    CoherentReceiverParams,
    DirectDetectionReceiverParams,
    WdmLinkBudgetParams,
    coherent_snr_db,
    compute_wdm_link_budget,
    evaluate_equalized_link,
    fit_heterodyne_linearity_slope,
    optical_energy_per_bit,
    rectangular_pulse_response,
    required_imdd_average_power_w,
    required_pam_snr_linear,
    run_cdr_monte_carlo,
    shot_noise_clearance_db,
    shot_noise_limit_snr_linear,
    sweep_imdd_high_baud_equalization_energy,
    theoretical_pam_ber,
    watts_to_dbm,
)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "legend.fontsize": 8.6,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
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
        description="Run coherent SNR, PAM4/PAM8 EQ, WDM scaling, and CDR benchmark."
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=40_000,
        help="Bits for closed-loop CDR Monte Carlo run (default: 40000; use 2000000 on HPC).",
    )
    parser.add_argument(
        "--eq-bits",
        type=int,
        default=40_000,
        help="Bits per SNR point in the 7-point PAM4 FFE/DFE sweep (default: 40000).",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "figures",
        help="Output directory for generated PNG figures.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    _configure_style()

    # 1. Coherent heterodyne receiver linearity across 5 decades
    rx_low_noise = CoherentReceiverParams(
        wavelength_nm=1550.0,
        quantum_efficiency=0.85,
        lo_power_w=1.03e-6,
        electrical_nep_w_per_sqrt_hz=1.051e-14,
        detection_mode="heterodyne",
    )
    rx_room_tia = CoherentReceiverParams(
        wavelength_nm=1550.0,
        quantum_efficiency=0.85,
        lo_power_w=1.03e-6,
        electrical_nep_w_per_sqrt_hz=1.0e-11,  # ~10 pW/sqrt(Hz) reference electrical floor
        detection_mode="heterodyne",
    )
    bw_if_hz = 100e6
    p_sig_w = np.logspace(-14, -9, 80)  # -110 dBm to -60 dBm (5.0 decades)
    p_sig_dbm = watts_to_dbm(p_sig_w)

    snr_modeled_db = coherent_snr_db(p_sig_w, bw_if_hz, rx_low_noise)
    snr_qlim_db = 10.0 * np.log10(
        shot_noise_limit_snr_linear(p_sig_w, bw_if_hz, 1550.0, 0.85, "heterodyne")
    )
    snr_tia_db = coherent_snr_db(p_sig_w, bw_if_hz, rx_room_tia)
    snc_db = float(shot_noise_clearance_db(rx_low_noise.lo_power_w, rx_low_noise))
    lin_fit = fit_heterodyne_linearity_slope(p_sig_w, snr_modeled_db)

    # 2. PAM4 ISI channel equalization study (4th-order Bessel, f_3dB = 0.22 * R_s)
    h_isi, _, _ = rectangular_pulse_response(bw_ratio=0.22, filter_type="bessel4")
    snr_grid_db = np.array([16.0, 18.0, 20.0, 22.0, 23.0, 24.0, 25.5])
    eq_n_bits = args.eq_bits
    eq_rows = [
        evaluate_equalized_link(
            h_isi,
            snr_db=float(s),
            pam_order=4,
            n_ffe=9,
            n_dfe=3,
            n_bits=eq_n_bits,
            seed=args.seed + idx,
        )
        for idx, s in enumerate(snr_grid_db)
    ]
    snr_dense_db = np.linspace(15.0, 26.5, 120)
    ideal_pam4_ber = theoretical_pam_ber(10.0 ** (snr_dense_db / 10.0), pam_order=4)

    # Figure 1: Coherent SNR linearity + PAM4 equalization BER
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)

    ax1.plot(p_sig_dbm, snr_modeled_db, color="#14b8a6", lw=3.2, label="Modeled Coherent Rx ($P_{\\mathrm{LO}}=1.03\\,\\mu\\mathrm{W}$)", zorder=3)
    ax1.plot(p_sig_dbm, snr_qlim_db, linestyle=(0, (4, 3)), color="#0f172a", lw=1.4, label="Quantum Shot-Noise Limit ($\\eta=0.85$)", zorder=4)
    ax1.plot(p_sig_dbm, snr_tia_db, color="#b45309", lw=2.0, linestyle="-.", label="Thermal-Limited Ref. (10 pW/$\\sqrt{\\mathrm{Hz}}$)", zorder=3)
    ax1.set_title("(a) 1550 nm Heterodyne SNR Linearity (B = 100 MHz)")
    ax1.set_xlabel("Received Optical Signal Power $P_S$ [dBm]")
    ax1.set_ylabel("Electrical Heterodyne SNR [dB]")
    ax1.set_xlim(-111, -59)
    ax1.set_ylim(-52, 22)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.text(
        0.97,
        0.08,
        f"Shot-noise clearance: {snc_db:.1f} dB\n"
        f"Fitted slope: {lin_fit['slope_db_per_decade']:.2f} dB/dec\n"
        f"Span: {lin_fit['decades_spanned']:.1f} decades (R$^2$ = {lin_fit['r_squared']:.6f})",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    un_ber = np.maximum([r["unequalized_ber"] for r in eq_rows], 1e-6)
    ffe_th = np.maximum([r["theoretical_ffe_ber"] for r in eq_rows], 1e-6)
    dfe_th = np.maximum([r["theoretical_dfe_ber"] for r in eq_rows], 1e-6)
    ffe_emp = [r["ffe_ber"] for r in eq_rows]
    dfe_emp = [r["dfe_ber"] for r in eq_rows]

    ax2.semilogy(snr_dense_db, np.maximum(ideal_pam4_ber, 1e-6), linestyle="--", color="#64748b", lw=1.5, label="Ideal AWGN PAM4")
    ax2.semilogy(snr_grid_db, un_ber, "o-", color="#dc2626", lw=1.8, ms=5.0, label="Unequalized ISI ($f_{3\\mathrm{dB}}=0.22 R_s$)")
    ax2.semilogy(snr_grid_db, ffe_th, "-", color="#2563eb", lw=2.0, label="9-Tap MMSE-FFE (analytic)")
    ax2.semilogy(snr_grid_db, dfe_th, "-", color="#0f766e", lw=2.2, label="9-FFE + 3-DFE (analytic)")

    # Plot non-zero empirical MC markers
    ffe_nz = [(s, b) for s, b in zip(snr_grid_db, ffe_emp) if b > 0]
    dfe_nz = [(s, b) for s, b in zip(snr_grid_db, dfe_emp) if b > 0]
    if ffe_nz:
        ax2.semilogy([p[0] for p in ffe_nz], [p[1] for p in ffe_nz], "s", color="#1d4ed8", ms=5.5, label="MMSE-FFE (MC empirical)")
    if dfe_nz:
        ax2.semilogy([p[0] for p in dfe_nz], [p[1] for p in dfe_nz], "^", color="#047857", ms=6.0, label="FFE + DFE (MC empirical)")

    ax2.axhline(2.4e-4, color="#7c3aed", linestyle=":", lw=1.5, label="KP4 Pre-FEC Threshold ($2.4\\times10^{-4}$)")
    ax2.set_title("(b) PAM4 Bandwidth-Limited Channel Equalization")
    ax2.set_xlabel("Channel Input Symbol SNR [dB]")
    ax2.set_ylabel("Bit Error Rate (BER)")
    ax2.set_xlim(15.5, 26.2)
    ax2.set_ylim(3e-5, 1.35)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.0)

    ref_eq = eq_rows[5]  # 24 dB point
    ax2.text(
        0.97,
        0.96,
        f"Normalized Eye @ 24 dB:\n"
        f"Pre-EQ: {ref_eq['pre_eq_eye_opening']:.2f}  |  FFE: {ref_eq['ffe_eye_opening']:.2f}  |  FFE+DFE: {ref_eq['dfe_eye_opening']:.2f}",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    fig1_path = args.out_dir / "coherent_snr_and_eq.png"
    fig1.savefig(fig1_path, dpi=220)
    plt.close(fig1)

    # 3. 8-16 channel WDM scaling (1-5 GBd) & modeled 50 GBd PAM4 energy trade-off
    bauds_1_5 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    configs = [
        ("8-ch PAM4", 8, 4, "#2563eb", "o-"),
        ("8-ch PAM8", 8, 8, "#0284c7", "s--"),
        ("16-ch PAM4", 16, 4, "#0f766e", "^-"),
        ("16-ch PAM8", 16, 8, "#b45309", "D-"),
    ]
    wdm_5gbd_summary: dict[str, dict[str, float]] = {}

    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)

    for label, n_ch, pam_m, color, fmt in configs:
        gross = []
        net = []
        for bd in bauds_1_5:
            res = compute_wdm_link_budget(
                WdmLinkBudgetParams(num_channels=n_ch, baud_rate_gbd=float(bd), pam_order=pam_m)
            )
            gross.append(res.aggregate_gross_gbps)
            net.append(res.aggregate_net_gbps)
            if bd == 5.0:
                wdm_5gbd_summary[label] = {
                    "gross_gbps": res.aggregate_gross_gbps,
                    "net_gbps": round(res.aggregate_net_gbps, 2),
                    "rx_sensitivity_dbm_per_ch": round(res.rx_sensitivity_dbm_per_ch, 2),
                    "rx_energy_aj_per_bit": round(res.rx_optical_energy_aj_per_bit, 2),
                    "req_tx_dbm_per_ch": round(res.required_tx_power_dbm_per_ch, 2),
                }
        ax3.plot(bauds_1_5, gross, fmt, color=color, lw=2.1, ms=5.5, label=label)
        ax3.annotate(
            f"{gross[-1]:.0f} Gb/s",
            xy=(5.0, gross[-1]),
            xytext=(5.12, gross[-1]),
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color=color,
        )

    ax3.set_title("(a) 8–16 Ch C-Band WDM Scaling (1–5 GBd, Modeled)")
    ax3.set_xlabel("Per-Lane Symbol Rate [GBd]")
    ax3.set_ylabel("Aggregate Gross Throughput [Gb/s]")
    ax3.set_xlim(0.8, 5.95)
    ax3.set_ylim(0, 265)
    ax3.set_xticks([1, 2, 3, 4, 5])
    ax3.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax3.text(
        0.97,
        0.05,
        "KP4 RS(544,514) FEC (5.84% OH):\n16-ch 5 GBd PAM4 -> 151.2 Gb/s net\n16-ch 5 GBd PAM8 -> 226.8 Gb/s net",
        transform=ax3.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    # Panel (b): Modeled Zero-LO Unipolar IM/DD 50 GBd PAM4 equalization energy trade-off
    # Strictly separated from LO-assisted coherent detection (P_LO = 0 W)
    bw_ratios_ffe = np.concatenate(([0.23], np.arange(0.24, 0.701, 0.02)))
    bw_ratios_dfe = np.arange(0.20, 0.701, 0.02)
    imdd_rx = DirectDetectionReceiverParams(
        wavelength_nm=1550.0,
        quantum_efficiency=0.85,
        electrical_nep_w_per_sqrt_hz=1.12e-14,
    )
    sweep_ffe = sweep_imdd_high_baud_equalization_energy(
        bw_ratios_ffe,
        baud_rate_gbd=50.0,
        pam_order=4,
        n_ffe=9,
        n_dfe=0,
        receiver=imdd_rx,
        filter_type="bessel4",
    )
    sweep_dfe = sweep_imdd_high_baud_equalization_energy(
        bw_ratios_dfe,
        baud_rate_gbd=50.0,
        pam_order=4,
        n_ffe=9,
        n_dfe=3,
        receiver=imdd_rx,
        filter_type="bessel4",
    )
    bw_ghz_ffe = [float(r["receiver_bw_ghz"]) for r in sweep_ffe]
    bw_ghz_dfe = [float(r["receiver_bw_ghz"]) for r in sweep_dfe]
    eb_ffe = [float(r["rx_energy_aj_per_bit"]) for r in sweep_ffe]
    eb_dfe = [float(r["rx_energy_aj_per_bit"]) for r in sweep_dfe]

    # Zero-LO unipolar IM/DD zero-ISI baseline at 50 GBd PAM4 (KP4 BER 2.4e-4, B_n = 25 GHz)
    p_floor = required_imdd_average_power_w(
        required_pam_snr_linear(2.4e-4, 4), 25e9, pam_order=4, params=imdd_rx
    )
    eb_floor = optical_energy_per_bit(p_floor, 100e9, 1550.0)["energy_aj_per_bit"]

    ax4.axhspan(0.0, 20.0, color="#dcfce7", alpha=0.45, label="<20 aJ/bit Optical Energy Target")
    ax4.axhline(20.0, color="#15803d", linestyle="--", lw=1.4)
    ax4.axhline(eb_floor, color="#64748b", linestyle=":", lw=1.5, label=f"Zero-ISI IM/DD Baseline ({eb_floor:.1f} aJ/bit)")
    ax4.plot(bw_ghz_ffe, eb_ffe, "s-", color="#2563eb", lw=2.0, ms=4.2, label="9-Tap MMSE-FFE (Zero-LO IM/DD)")
    ax4.plot(bw_ghz_dfe, eb_dfe, "o-", color="#0f766e", lw=2.3, ms=4.5, label="9-Tap FFE + 3-Tap DFE (Zero-LO IM/DD)")
    ax4.set_title("(b) Modeled Zero-LO IM/DD 50 GBd PAM4 Energy vs. BW")
    ax4.set_xlabel("Channel 3-dB Bandwidth $f_{3\\mathrm{dB}}$ [GHz] (50 GBd = 100 Gb/s/lane, $P_{\\mathrm{LO}}=0$)")
    ax4.set_ylabel("Modeled Avg. Received Optical Energy [aJ/bit]")
    ax4.set_xlim(9.5, 36.0)
    ax4.set_ylim(0.0, max(56.0, float(np.max(eb_ffe)) * 1.08))
    ax4.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.3)

    idx_12ghz_dfe = int(np.argmin(np.abs(np.array(bw_ghz_dfe) - 12.0)))
    idx_12ghz_ffe = int(np.argmin(np.abs(np.array(bw_ghz_ffe) - 12.0)))
    idx_25ghz_dfe = int(np.argmin(np.abs(np.array(bw_ghz_dfe) - 25.0)))
    idx_25ghz_ffe = int(np.argmin(np.abs(np.array(bw_ghz_ffe) - 25.0)))
    ax4.annotate(
        f"12 GHz ($0.24 R_s$):\nDFE = {eb_dfe[idx_12ghz_dfe]:.1f} vs. FFE = {eb_ffe[idx_12ghz_ffe]:.1f} aJ/bit",
        xy=(bw_ghz_dfe[idx_12ghz_dfe], eb_dfe[idx_12ghz_dfe]),
        xytext=(16.0, 31.5),
        fontsize=8.1,
        color="#0f766e",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.15},
    )
    ax4.annotate(
        f"25 GHz ($0.5 R_s$): {eb_dfe[idx_25ghz_dfe]:.1f} aJ/bit",
        xy=(bw_ghz_dfe[idx_25ghz_dfe], eb_dfe[idx_25ghz_dfe]),
        xytext=(22.5, 15.0),
        fontsize=8.2,
        color="#0f766e",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.15},
    )

    fig2_path = args.out_dir / "wdm_pam_scaling.png"
    fig2.savefig(fig2_path, dpi=220)
    plt.close(fig2)

    # 4. Closed-loop CDR + Monte Carlo PAM4 BER verification
    cdr_res = run_cdr_monte_carlo(
        CdrSimulationConfig(
            n_bits=args.bits,
            pam_order=4,
            snr_db=21.0,
            bw_ratio=0.60,
            ted_type="mueller_muller",
            initial_phase_offset_ui=0.18,
            phase_step_ui=0.10,
            seed=args.seed,
        )
    )

    elapsed_s = time.perf_counter() - t0
    summary = {
        "model_scope": "Analytical and numerical link-level models (not chip measurements)",
        "elapsed_seconds": round(elapsed_s, 3),
        "coherent_receiver_1550nm": {
            "lo_power_uw": 1.03,
            "shot_noise_clearance_db": round(snc_db, 2),
            "linearity_slope_db_per_decade": round(lin_fit["slope_db_per_decade"], 4),
            "linearity_decades": round(lin_fit["decades_spanned"], 2),
        },
        "pam4_equalization_24db_0p22rs": {
            "pre_eq_eye_opening": round(ref_eq["pre_eq_eye_opening"], 3),
            "ffe_eye_opening": round(ref_eq["ffe_eye_opening"], 3),
            "dfe_eye_opening": round(ref_eq["dfe_eye_opening"], 3),
            "unequalized_ber": round(ref_eq["unequalized_ber"], 5),
            "ffe_ber": round(ref_eq["ffe_ber"], 5),
            "dfe_ber": round(ref_eq["dfe_ber"], 5),
        },
        "wdm_5gbd_scaling": wdm_5gbd_summary,
        "modeled_50gbd_imdd_pam4_equalization_tradeoff": {
            "detection_architecture": "imdd_unipolar_zero_lo",
            "lo_power_uw": 0.0,
            "zero_isi_floor_aj_per_bit": round(eb_floor, 2),
            "at_12ghz_0p24rs_ffe_aj_per_bit": round(eb_ffe[idx_12ghz_ffe], 2),
            "at_12ghz_0p24rs_dfe_aj_per_bit": round(eb_dfe[idx_12ghz_dfe], 2),
            "at_25ghz_0p50rs_ffe_aj_per_bit": round(eb_ffe[idx_25ghz_ffe], 2),
            "at_25ghz_0p50rs_dfe_aj_per_bit": round(eb_dfe[idx_25ghz_dfe], 2),
            "at_25ghz_0p50rs_dfe_eq_penalty_db": round(
                float(sweep_dfe[idx_25ghz_dfe]["equalization_penalty_db"]), 2
            ),
        },
        "cdr_monte_carlo_pam4": {
            "n_bits_simulated": args.bits,
            "n_bits_evaluated_post_lock": cdr_res.n_bits_evaluated,
            "n_bit_errors": cdr_res.n_bit_errors,
            "ber": round(cdr_res.ber, 6),
            "clopper_pearson_95_ci": [round(x, 6) for x in cdr_res.clopper_pearson_ci],
            "final_mean_phase_error_ui": round(cdr_res.final_mean_phase_error_ui, 4),
            "final_rms_jitter_ui": round(cdr_res.final_rms_jitter_ui, 4),
        },
        "figures": [str(fig1_path.name), str(fig2_path.name)],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
