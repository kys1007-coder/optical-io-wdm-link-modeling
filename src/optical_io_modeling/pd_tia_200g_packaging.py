"""106.25 GBd (200G/lane, IEEE P802.3dj) Room-Temperature Ge-Si PD-to-TIA RF Packaging,
PAM4 TDECQ/OMA Sensitivity Penalty, and FAU/OCS Optical Coupling Margin Model.

All calculations are first-principles analytical and frequency-domain network models
distinguished clearly from experimental hardware measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.special import erfc, erfcinv

Q_ELECTRON = 1.602176634e-19  # C


@dataclass(frozen=True)
class RoomTempPDTIAParams:
    """Room-temperature (300 K) Ge-Si PD + interconnect + TIA front-end parameters."""

    c_pd_ff: float = 25.0       # Photodiode junction capacitance (fF)
    r_s_ohm: float = 15.0       # Photodiode series resistance (Ohm)
    c_in_ff: float = 35.0       # TIA input capacitance (fF)
    r_in_ohm: float = 50.0      # TIA effective input resistance (Ohm)
    l_w_nh: float = 0.08        # Wirebond / flip-chip interconnect inductance (nH)
    r_w_ohm: float = 0.5        # Interconnect series resistance (Ohm)
    responsivity_a_w: float = 0.80  # Ge-Si PD responsivity (A/W)
    i_n_th_pa_rthz: float = 18.0    # TIA input-referred thermal noise (pA/sqrt(Hz))
    i_dark_na: float = 50.0         # Photodiode dark current (nA)
    rin_db_hz: float = -142.0       # Laser relative intensity noise (dB/Hz)
    er_db: float = 4.5              # Transmitter extinction ratio (dB)
    oi_db: float = -36.0            # In-band optical interference / MPI power ratio (dB)
    baud_gbd: float = 106.25        # Symbol rate (GBd, 200G/lane PAM4)


def pd_tia_pole_metrics(params: RoomTempPDTIAParams) -> dict[str, float]:
    """Compute baseline RC 3-dB bandwidth, series LC resonance, damping, and optimal L_w."""
    c_pd = params.c_pd_ff * 1e-15
    c_in = params.c_in_ff * 1e-15
    r_tot = params.r_in_ohm
    l_w = params.l_w_nh * 1e-9

    f_rc_ghz = 1.0 / (2.0 * math.pi * r_tot * (c_pd + c_in)) / 1e9
    c_eq = (c_pd * c_in) / (c_pd + c_in)
    l_opt_nh = 0.41 * (r_tot ** 2) * (c_pd + c_in) * 1e9

    if l_w <= 0.0:
        f0_ghz = float("inf")
        zeta = float("inf")
    else:
        f0_ghz = 1.0 / (2.0 * math.pi * math.sqrt(l_w * c_eq)) / 1e9
        zeta = 0.5 * r_tot * math.sqrt(c_eq / l_w)

    return {
        "f_rc_ghz": f_rc_ghz,
        "c_eq_ff": c_eq * 1e15,
        "l_opt_nh": l_opt_nh,
        "f0_ghz": f0_ghz,
        "zeta": zeta,
    }


def pd_tia_transfer_function(
    freqs_ghz: np.ndarray, params: RoomTempPDTIAParams
) -> dict[str, np.ndarray]:
    """Exact small-signal current-to-voltage transfer H(f) normalized to DC,
    plus input return loss S11(f) and group delay tau_g(f) in picoseconds.

    Topology: Current source I_pd || C_pd -> series (R_s + R_w + j*w*L_w) -> (C_in || R_in).
    """
    f_hz = np.asarray(freqs_ghz, dtype=float) * 1e9
    w = 2.0 * np.pi * f_hz
    s = 1j * w

    c_pd = params.c_pd_ff * 1e-15
    c_in = params.c_in_ff * 1e-15
    r_series = params.r_s_ohm + params.r_w_ohm
    r_in = params.r_in_ohm
    l_w = params.l_w_nh * 1e-9

    # Load admittance at TIA input node: Y_in = 1/R_in + s*C_in
    z_in = r_in / (1.0 + s * r_in * c_in)
    z_branch = r_series + s * l_w + z_in

    # Current divider: I_branch / I_pd = (1 / (s*C_pd)) / (1/(s*C_pd) + Z_branch)
    #                                = 1 / (1 + s*C_pd * Z_branch)
    i_ratio = 1.0 / (1.0 + s * c_pd * z_branch)
    # V_out / I_pd = i_ratio * z_in; normalize by DC gain R_in
    h_norm = i_ratio * (z_in / r_in)

    # Effective input impedance seen from PD node for S11 against 50 Ohm reference
    z_ref = 50.0
    y_pd_node = s * c_pd + 1.0 / z_branch
    z_seen = 1.0 / y_pd_node
    s11 = (z_seen - z_ref) / (z_seen + z_ref)

    # Group delay tau_g = -d(angle(H))/dw in ps
    phase = np.unwrap(np.angle(h_norm))
    if len(w) > 1:
        tau_g_ps = -np.gradient(phase, w) * 1e12
    else:
        tau_g_ps = np.zeros_like(w)

    h_mag_db = 20.0 * np.log10(np.maximum(np.abs(h_norm), 1e-12))
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-12))

    return {
        "freqs_ghz": np.asarray(freqs_ghz, dtype=float),
        "h_norm": h_norm,
        "h_mag_db": h_mag_db,
        "s11_db": s11_db,
        "tau_g_ps": tau_g_ps,
    }


def pam4_required_q(target_ser: float = 4.8e-4) -> float:
    """Q-factor required for Gray-coded PAM4 symbol error rate SER = (3/4)*erfc(Q/sqrt(2))."""
    return float(math.sqrt(2.0) * erfcinv((4.0 / 3.0) * target_ser))


def pam4_thermal_noise_oma_baseline_dbm(
    params: RoomTempPDTIAParams, target_ser: float = 4.8e-4
) -> dict[str, float]:
    """Ideal thermal-noise-limited outer OMA sensitivity at Nyquist noise bandwidth B_n = R_s/2."""
    b_n_hz = 0.5 * params.baud_gbd * 1e9
    i_n_th = params.i_n_th_pa_rthz * 1e-12
    sigma_th_a = i_n_th * math.sqrt(b_n_hz)
    q_req = pam4_required_q(target_ser)
    # Q = R * OMA_outer / (6 * sigma_th) => OMA_outer = 6 * Q * sigma_th / R
    oma_w = (6.0 * q_req * sigma_th_a) / params.responsivity_a_w
    oma_dbm = 10.0 * math.log10(oma_w * 1e3)
    return {
        "b_n_ghz": b_n_hz / 1e9,
        "sigma_th_ua": sigma_th_a * 1e6,
        "q_req": q_req,
        "oma_min_dbm": oma_dbm,
    }


def packaging_pam4_penalty_db(
    params: RoomTempPDTIAParams,
    architecture: str = "retimed_dsp",
    target_ser: float = 4.8e-4,
) -> dict[str, float]:
    """Compute 106.25 GBd PAM4 packaging-induced OMA penalty (dB) and total receiver sensitivity.

    Separates:
      - Frequency-response bandwidth/noise-enhancement penalty (FFE noise enhancement)
      - Group-delay ripple / ringing eye-closure penalty inside UI = 1/R_s
      - Shot noise + finite ER + laser RIN + in-band optical interference (OI) penalty
    """
    f_nyq = 0.5 * params.baud_gbd  # 53.125 GHz for 106.25 GBd
    freqs = np.linspace(0.25, 1.5 * params.baud_gbd, 640)
    tf = pd_tia_transfer_function(freqs, params)

    in_band = freqs <= f_nyq
    h_in = np.abs(tf["h_norm"][in_band])
    tau_in = tf["tau_g_ps"][in_band]

    # 1. Equalizer noise enhancement: integral of 1/|H(f)|^2 over [0, f_nyq]
    # Retimed DSP (FFE + DFE) mitigates ~45% of high-frequency inverse-channel noise boost vs LRO FFE-only.
    inv_h2 = 1.0 / np.maximum(h_in ** 2, 1e-4)
    ne_linear_ffe = float(np.mean(inv_h2))
    if architecture == "lro":
        ne_factor = ne_linear_ffe
        gd_weight = 0.22
    elif architecture == "retimed_dsp":
        ne_factor = 1.0 + 0.55 * max(ne_linear_ffe - 1.0, 0.0)
        gd_weight = 0.14
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    noise_enh_db = 5.0 * math.log10(max(ne_factor, 1.0))

    # 2. Group-delay ripple ringing penalty normalized to 1 UI (9.41 ps @ 106.25 GBd)
    ui_ps = 1e3 / params.baud_gbd
    gd_pp_ps = float(np.max(tau_in) - np.min(tau_in))
    peaking_db = float(np.max(tf["h_mag_db"]))
    ringing_ratio = gd_weight * (gd_pp_ps / ui_ps) + 0.04 * max(peaking_db - 1.0, 0.0)
    ringing_ratio = min(ringing_ratio, 0.88)
    ringing_penalty_db = -10.0 * math.log10(max(1.0 - ringing_ratio, 0.12))

    # 3. Full noise-balance sensitivity solve (thermal + shot + RIN + OI) at target SER
    base = pam4_thermal_noise_oma_baseline_dbm(params, target_ser)
    q_req = base["q_req"]
    b_n_hz = base["b_n_ghz"] * 1e9
    r_resp = params.responsivity_a_w
    er_lin = 10.0 ** (params.er_db / 10.0)
    rin_lin = 10.0 ** (params.rin_db_hz / 10.0)
    oi_lin = 10.0 ** (params.oi_db / 10.0)
    i_dark = params.i_dark_na * 1e-9

    # Effective thermal noise scaled by equalizer noise enhancement
    sigma_th_eff2 = ((params.i_n_th_pa_rthz * 1e-12) ** 2) * b_n_hz * ne_factor
    eye_scale = max(1.0 - ringing_ratio, 0.12)

    # Solve Q(OMA) = q_req via bisection over [-15 dBm, +12 dBm], checking feasibility first
    def _eval_q(oma_dbm_val: float) -> float:
        oma_w = 1e-3 * (10.0 ** (oma_dbm_val / 10.0))
        p_avg = 0.5 * oma_w * (er_lin + 1.0) / (er_lin - 1.0)
        sigma_shot2 = 2.0 * Q_ELECTRON * (r_resp * p_avg + i_dark) * b_n_hz * ne_factor
        sigma_rin2 = rin_lin * ((r_resp * p_avg) ** 2) * b_n_hz * ne_factor
        # Polarization- and phase-averaged in-band optical interference RMS variance:
        # E[(2*sqrt(P_sig*P_int)*cos(phi)*cos(theta))^2] = 4 * (1/2) * (1/2) * P_sig * P_int = OI * P_sig^2
        sigma_oi2 = oi_lin * ((r_resp * p_avg) ** 2)
        sigma_tot = math.sqrt(sigma_th_eff2 + sigma_shot2 + sigma_rin2 + sigma_oi2)
        return (r_resp * oma_w * eye_scale) / (6.0 * sigma_tot)

    lo_dbm, hi_dbm = -15.0, 12.0
    if _eval_q(hi_dbm) < q_req:
        link_feasible = False
        oma_sens_dbm = math.inf
        total_penalty_db = math.inf
    else:
        link_feasible = True
        for _ in range(60):
            mid_dbm = 0.5 * (lo_dbm + hi_dbm)
            if _eval_q(mid_dbm) >= q_req:
                hi_dbm = mid_dbm
            else:
                lo_dbm = mid_dbm
        oma_sens_dbm = hi_dbm
        total_penalty_db = oma_sens_dbm - base["oma_min_dbm"]

    pkg_penalty_db = noise_enh_db + ringing_penalty_db

    # 3-dB bandwidth extraction
    below_3db = np.where(tf["h_mag_db"] <= -3.0)[0]
    f_3db_ghz = float(freqs[below_3db[0]]) if len(below_3db) > 0 else float(freqs[-1])

    return {
        "f_3db_ghz": f_3db_ghz,
        "peaking_db": peaking_db,
        "gd_pp_ps": gd_pp_ps,
        "noise_enh_db": noise_enh_db,
        "ringing_penalty_db": ringing_penalty_db,
        "pkg_penalty_db": pkg_penalty_db,
        "oma_baseline_dbm": base["oma_min_dbm"],
        "oma_sensitivity_dbm": oma_sens_dbm,
        "total_penalty_db": total_penalty_db,
        "link_feasible": link_feasible,
    }


def sweep_lw_cpd_penalty_grid(
    lw_nh_vals: np.ndarray,
    cpd_ff_vals: np.ndarray,
    base_params: RoomTempPDTIAParams | None = None,
    architecture: str = "retimed_dsp",
) -> dict[str, np.ndarray]:
    """2D (L_w, C_pd) sweep returning packaging OMA penalty (dB) and 3-dB bandwidth (GHz)."""
    base = base_params or RoomTempPDTIAParams()
    lw_arr = np.asarray(lw_nh_vals, dtype=float)
    cpd_arr = np.asarray(cpd_ff_vals, dtype=float)
    penalty_grid = np.zeros((len(cpd_arr), len(lw_arr)), dtype=float)
    bw_grid = np.zeros((len(cpd_arr), len(lw_arr)), dtype=float)

    for i, c_pd in enumerate(cpd_arr):
        for j, l_w in enumerate(lw_arr):
            p = RoomTempPDTIAParams(
                c_pd_ff=float(c_pd),
                r_s_ohm=base.r_s_ohm,
                c_in_ff=base.c_in_ff,
                r_in_ohm=base.r_in_ohm,
                l_w_nh=float(l_w),
                r_w_ohm=base.r_w_ohm,
                responsivity_a_w=base.responsivity_a_w,
                i_n_th_pa_rthz=base.i_n_th_pa_rthz,
                i_dark_na=base.i_dark_na,
                rin_db_hz=base.rin_db_hz,
                er_db=base.er_db,
                oi_db=base.oi_db,
                baud_gbd=base.baud_gbd,
            )
            res = packaging_pam4_penalty_db(p, architecture=architecture)
            penalty_grid[i, j] = res["pkg_penalty_db"]
            bw_grid[i, j] = res["f_3db_ghz"]

    return {
        "lw_nh": lw_arr,
        "cpd_ff": cpd_arr,
        "pkg_penalty_db": penalty_grid,
        "f_3db_ghz": bw_grid,
    }


def gaussian_coupling_loss_db(
    delta_x_um: np.ndarray | float, w1_um: float = 4.6, w2_um: float = 4.6
) -> dict[str, np.ndarray]:
    """Gaussian mode-field mismatch and lateral misalignment coupling loss (dB)."""
    dx = np.asarray(delta_x_um, dtype=float)
    w_eff = math.sqrt(0.5 * (w1_um ** 2 + w2_um ** 2))
    il_mm_db = -10.0 * math.log10(((2.0 * w1_um * w2_um) / (w1_um ** 2 + w2_um ** 2)) ** 2)
    il_lat_db = (10.0 / math.log(10.0)) * ((dx / w_eff) ** 2)
    return {
        "il_mismatch_db": np.full_like(dx, il_mm_db, dtype=float),
        "il_lateral_db": il_lat_db,
        "il_total_db": il_mm_db + il_lat_db,
    }
