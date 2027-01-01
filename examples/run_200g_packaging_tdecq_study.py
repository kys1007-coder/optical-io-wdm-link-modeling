"""Reproducible 106.25 GBd (200G/lane, IEEE P802.3dj) PD-to-TIA RF Packaging ->
PAM4 TDECQ/OMA Sensitivity & FAU/OCS Optical Coupling Margin Study.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from optical_io_modeling.pd_tia_200g_packaging import (
    RoomTempPDTIAParams,
    gaussian_coupling_loss_db,
    packaging_pam4_penalty_db,
    pd_tia_transfer_function,
    sweep_lw_cpd_penalty_grid,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    fig_path = root / "docs" / "figures" / "pd_tia_200g_packaging_tdecq.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=220)

    # Panel (a): |H(f)| and Group Delay vs Frequency
    freqs = np.linspace(0.5, 110.0, 440)
    ax = axes[0]
    ax2 = ax.twinx()
    cases = [
        ("Flip-Chip (0.05 nH)", 0.05, "#1f77b4", "-"),
        ("Target Bound (0.10 nH)", 0.10, "#2ca02c", "--"),
        ("Single Wirebond (0.30 nH)", 0.30, "#d62728", ":"),
    ]
    for label, lw, color, ls in cases:
        tf = pd_tia_transfer_function(freqs, RoomTempPDTIAParams(l_w_nh=lw))
        ax.plot(freqs, tf["h_mag_db"], color=color, ls=ls, lw=1.8, label=label)
        ax2.plot(freqs, tf["tau_g_ps"], color=color, ls=ls, lw=1.0, alpha=0.45)

    ax.axvline(53.125, color="#444444", ls="-.", lw=1.0, alpha=0.8)
    ax.text(54.5, -11.5, "106.25 GBd\nNyquist", fontsize=8, color="#333333")
    ax.set_title("(a) PD-to-TIA |H(f)| & Group Delay")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("|H(f)| (dB)")
    ax2.set_ylabel("Group Delay (ps)", color="#555555")
    ax.set_ylim(-14, 6)
    ax2.set_ylim(0, 14)
    ax.legend(loc="lower left", frameon=True)

    # Panel (b): 2D (L_w, C_pd) Packaging OMA Penalty Contour
    lw_vals = np.linspace(0.03, 0.38, 42)
    cpd_vals = np.linspace(15.0, 45.0, 36)
    grid = sweep_lw_cpd_penalty_grid(lw_vals, cpd_vals, architecture="retimed_dsp")
    ax_b = axes[1]
    cf = ax_b.contourf(
        grid["lw_nh"],
        grid["cpd_ff"],
        grid["pkg_penalty_db"],
        levels=np.linspace(0.2, 1.8, 17),
        cmap="viridis",
        extend="both",
    )
    cs = ax_b.contour(
        grid["lw_nh"],
        grid["cpd_ff"],
        grid["pkg_penalty_db"],
        levels=[0.4, 0.7, 1.0, 1.4],
        colors="white",
        linewidths=0.9,
    )
    ax_b.clabel(cs, fmt="%.1f dB", fontsize=7.8)
    ax_b.axvline(0.10, color="#ffdd57", ls="--", lw=1.6, label=r"$L_w \leq 0.10$ nH target")
    ax_b.set_title("(b) 106.25 GBd Packaging OMA Penalty (DSP)")
    ax_b.set_xlabel(r"Interconnect Inductance $L_w$ (nH)")
    ax_b.set_ylabel(r"Photodiode Capacitance $C_{pd}$ (fF)")
    ax_b.legend(loc="upper right", frameon=True)
    cbar = fig.colorbar(cf, ax=ax_b, pad=0.02)
    cbar.set_label("Packaging Penalty (dB)")

    # Panel (c): FAU Lateral Misalignment + OCS/BiDi In-Band Reflection Penalty
    ax_c = axes[2]
    dx = np.linspace(0.0, 2.0, 120)
    il_smf = gaussian_coupling_loss_db(dx, w1_um=4.6, w2_um=4.6)["il_lateral_db"]

    # Add OI reflection penalty delta vs -45 dB clean reference
    p_ref = packaging_pam4_penalty_db(RoomTempPDTIAParams(l_w_nh=0.08, oi_db=-45.0))
    p_oi32 = packaging_pam4_penalty_db(RoomTempPDTIAParams(l_w_nh=0.08, oi_db=-32.0))
    p_oi28 = packaging_pam4_penalty_db(RoomTempPDTIAParams(l_w_nh=0.08, oi_db=-28.0))
    oi32_pen = p_oi32["oma_sensitivity_dbm"] - p_ref["oma_sensitivity_dbm"]
    oi28_pen = p_oi28["oma_sensitivity_dbm"] - p_ref["oma_sensitivity_dbm"]

    ax_c.plot(dx, il_smf, label=r"SMF-28 FAU ($w_0=4.6\,\mu$m, clean)", lw=1.8, color="#1f77b4")
    ax_c.plot(
        dx,
        il_smf + oi32_pen + 0.45,
        label=f"FAU + PDL (0.45 dB) + OI -32 dB (+{oi32_pen:.2f} dB)",
        lw=1.8,
        ls="--",
        color="#ff7f0e",
    )
    ax_c.plot(
        dx,
        il_smf + oi28_pen + 0.45,
        label=f"FAU + PDL (0.45 dB) + OI -28 dB (+{oi28_pen:.2f} dB)",
        lw=1.8,
        ls=":",
        color="#d62728",
    )
    ax_c.set_title("(c) FAU Alignment + PDL + BiDi/OCS OI Margin")
    ax_c.set_xlabel(r"FAU Lateral Offset $\Delta x$ ($\mu$m)")
    ax_c.set_ylabel("Cumulative Link Penalty (dB)")
    ax_c.set_ylim(0, 8.2)
    ax_c.legend(loc="center left", frameon=True)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    # Print crisp verification summary
    for label, lw in [("Flip-Chip 0.05 nH", 0.05), ("Target 0.10 nH", 0.10), ("Wirebond 0.30 nH", 0.30)]:
        r_dsp = packaging_pam4_penalty_db(RoomTempPDTIAParams(l_w_nh=lw), architecture="retimed_dsp")
        r_lro = packaging_pam4_penalty_db(RoomTempPDTIAParams(l_w_nh=lw), architecture="lro")
        print(
            f"{label:18s} | f3dB={r_dsp['f_3db_ghz']:5.1f} GHz | GD_pp={r_dsp['gd_pp_ps']:4.2f} ps | "
            f"PkgPen(DSP/LRO)={r_dsp['pkg_penalty_db']:.2f}/{r_lro['pkg_penalty_db']:.2f} dB | "
            f"OMA_sens(DSP)={r_dsp['oma_sensitivity_dbm']:.2f} dBm"
        )
    print(f"OI penalty: -32 dB -> +{oi32_pen:.2f} dB | -28 dB -> +{oi28_pen:.2f} dB")
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
