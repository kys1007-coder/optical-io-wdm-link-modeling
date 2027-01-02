"""Physics and numerical regression tests for 106.25 GBd PD-to-TIA packaging & TDECQ model."""

import math
import numpy as np
import pytest

from optical_io_modeling.pd_tia_200g_packaging import (
    RoomTempPDTIAParams,
    gaussian_coupling_loss_db,
    packaging_pam4_penalty_db,
    pam4_thermal_noise_oma_baseline_dbm,
    pd_tia_pole_metrics,
    pd_tia_transfer_function,
    sweep_lw_cpd_penalty_grid,
)


def test_rc_bandwidth_and_butterworth_optimal_inductance():
    params = RoomTempPDTIAParams(c_pd_ff=25.0, c_in_ff=35.0, r_in_ohm=50.0, l_w_nh=0.10)
    m = pd_tia_pole_metrics(params)
    assert math.isclose(m["f_rc_ghz"], 53.05, rel_tol=1e-2)
    assert math.isclose(m["c_eq_ff"], 14.583, rel_tol=1e-2)
    assert math.isclose(m["l_opt_nh"], 0.0615, rel_tol=2e-2)
    assert math.isclose(m["f0_ghz"], 131.8, rel_tol=1e-2)
    assert math.isclose(m["zeta"], 0.302, rel_tol=2e-2)


def test_dc_normalization_and_passivity_bounds():
    params = RoomTempPDTIAParams(l_w_nh=0.05)
    freqs = np.linspace(0.0, 110.0, 221)
    tf = pd_tia_transfer_function(freqs, params)
    assert math.isclose(abs(tf["h_norm"][0]), 1.0, abs_tol=1e-12)
    assert np.all(np.abs(10.0 ** (tf["s11_db"] / 20.0)) <= 1.0 + 1e-9)


def test_kp4_thermal_noise_oma_baseline():
    params = RoomTempPDTIAParams(
        responsivity_a_w=0.80, i_n_th_pa_rthz=18.0, baud_gbd=106.25
    )
    base = pam4_thermal_noise_oma_baseline_dbm(params, target_ser=4.8e-4)
    assert math.isclose(base["b_n_ghz"], 53.125, rel_tol=1e-6)
    assert math.isclose(base["sigma_th_ua"], 4.149, rel_tol=1e-2)
    assert math.isclose(base["q_req"], 3.414, rel_tol=1e-2)
    assert math.isclose(base["oma_min_dbm"], -9.74, abs_tol=0.05)


def test_wirebond_inductance_degrades_106gbd_penalty_and_lro_worse_than_dsp():
    p_fc = RoomTempPDTIAParams(l_w_nh=0.06)
    p_wb = RoomTempPDTIAParams(l_w_nh=0.35)
    res_fc = packaging_pam4_penalty_db(p_fc, architecture="retimed_dsp")
    res_wb = packaging_pam4_penalty_db(p_wb, architecture="retimed_dsp")
    res_wb_lro = packaging_pam4_penalty_db(p_wb, architecture="lro")

    assert res_wb["gd_pp_ps"] > res_fc["gd_pp_ps"]
    assert res_wb["pkg_penalty_db"] > res_fc["pkg_penalty_db"]
    assert res_wb_lro["pkg_penalty_db"] > res_wb["pkg_penalty_db"]


def test_oi_and_rin_increase_sensitivity_penalty():
    p_clean = RoomTempPDTIAParams(rin_db_hz=-150.0, oi_db=-45.0)
    p_noisy = RoomTempPDTIAParams(rin_db_hz=-135.0, oi_db=-26.0)
    r_clean = packaging_pam4_penalty_db(p_clean)
    r_noisy = packaging_pam4_penalty_db(p_noisy)
    assert r_noisy["oma_sensitivity_dbm"] > r_clean["oma_sensitivity_dbm"]


def test_gaussian_mode_mismatch_and_lateral_tolerance():
    # O-band SMF-28 (w=4.6 um) to w=2.0 um waveguide -> 2.72 dB mismatch
    mm = gaussian_coupling_loss_db(0.0, w1_um=4.6, w2_um=2.0)
    assert math.isclose(float(mm["il_mismatch_db"]), 2.72, abs_tol=0.03)
    # Matched w=4.6 um with 1.0 um offset -> 0.21 dB
    lat = gaussian_coupling_loss_db(1.0, w1_um=4.6, w2_um=4.6)
    assert math.isclose(float(lat["il_lateral_db"]), 0.205, abs_tol=0.02)


def test_2d_lw_cpd_grid_shape_and_finite():
    grid = sweep_lw_cpd_penalty_grid(
        np.linspace(0.04, 0.36, 5), np.linspace(15.0, 45.0, 4)
    )
    assert grid["pkg_penalty_db"].shape == (4, 5)
    assert np.all(np.isfinite(grid["pkg_penalty_db"]))


def test_infeasible_oi_floor_returns_inf_instead_of_silent_cap():
    p_unfeasible = RoomTempPDTIAParams(oi_db=-18.0)
    res = packaging_pam4_penalty_db(p_unfeasible)
    assert res["link_feasible"] is False
    assert math.isinf(res["oma_sensitivity_dbm"])
    assert math.isinf(res["total_penalty_db"])

    p_ok = RoomTempPDTIAParams(oi_db=-36.0)
    res_ok = packaging_pam4_penalty_db(p_ok)
    assert res_ok["link_feasible"] is True
    assert math.isfinite(res_ok["oma_sensitivity_dbm"])
