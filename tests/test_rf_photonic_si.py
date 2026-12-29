"""Unit tests for 50 Ohm CPW impedance, bias-tee S21 Monte Carlo, and crosstalk."""

from __future__ import annotations

import math

import numpy as np
import pytest

from optical_io_modeling.rf_photonic_si import (
    HR_SILICON_SUBSTRATE,
    RT5880_SUBSTRATE,
    BiasTeeParams,
    CoupledLineParams,
    SubstrateSpec,
    bias_tee_s_parameters,
    coupled_line_crosstalk,
    cpw_attenuation_db_per_cm,
    cpw_quasi_tem,
    run_bias_tee_monte_carlo,
    solve_cpw_gap_for_z0,
)


def test_cpw_exact_halfspace_analytic_benchmark_and_monotonicity() -> None:
    # Thick substrate (h -> inf) with k0 = w / (w + 2s) = 1/sqrt(2) => K(k0)/K(k0') = 1
    # Exact textbook Z0 = 30*pi / sqrt((eps_r + 1) / 2)
    thick_sub = SubstrateSpec(
        name="Thick test dielectric",
        eps_r=9.0,
        tan_delta=0.0,
        thickness_um=1.0e6,
    )
    k0_target = 1.0 / math.sqrt(2.0)
    w = 100.0
    s = 0.5 * w * (1.0 / k0_target - 1.0)

    res_cpw = cpw_quasi_tem(w, s, thick_sub, conductor_backed=False)
    res_cb = cpw_quasi_tem(w, s, thick_sub, conductor_backed=True)
    expected_eps = 0.5 * (thick_sub.eps_r + 1.0)
    expected_z0 = 30.0 * math.pi / math.sqrt(expected_eps)

    assert math.isclose(res_cpw.eps_eff, expected_eps, rel_tol=1e-4)
    assert math.isclose(res_cpw.z0_ohm, expected_z0, rel_tol=1e-4)
    # CBCPW converges to conventional CPW as h -> infinity
    assert math.isclose(res_cb.z0_ohm, expected_z0, rel_tol=1e-4)

    # Monotonicity: Z0 decreases with signal width w, increases with slot gap s
    widths = [100.0, 200.0, 400.0, 600.0]
    z_vs_w = [cpw_quasi_tem(wi, 60.0, RT5880_SUBSTRATE, conductor_backed=True).z0_ohm for wi in widths]
    assert np.all(np.diff(z_vs_w) < 0.0)

    gaps = [20.0, 40.0, 80.0, 160.0]
    z_vs_s = [cpw_quasi_tem(300.0, si, RT5880_SUBSTRATE, conductor_backed=True).z0_ohm for si in gaps]
    assert np.all(np.diff(z_vs_s) > 0.0)


def test_cpw_50ohm_synthesis_and_attenuation_scaling() -> None:
    cpw_rt = solve_cpw_gap_for_z0(50.0, 500.0, RT5880_SUBSTRATE, conductor_backed=True)
    cpw_si = solve_cpw_gap_for_z0(50.0, 60.0, HR_SILICON_SUBSTRATE, conductor_backed=False)
    assert math.isclose(cpw_rt.z0_ohm, 50.0, abs_tol=1e-4)
    assert math.isclose(cpw_si.z0_ohm, 50.0, abs_tol=1e-4)
    assert 1.0 < cpw_rt.eps_eff < RT5880_SUBSTRATE.eps_r
    assert 1.0 < cpw_si.eps_eff < HR_SILICON_SUBSTRATE.eps_r

    freqs = np.array([1e9, 10e9, 25e9, 40e9])
    att = cpw_attenuation_db_per_cm(freqs, cpw_rt, RT5880_SUBSTRATE)
    assert np.all(att["conductor_db_per_cm"] > 0.0)
    assert np.all(att["dielectric_db_per_cm"] > 0.0)
    assert np.all(np.diff(att["total_db_per_cm"]) > 0.0)


def test_bias_tee_strict_passivity_and_240_trial_mc_passband() -> None:
    freqs = np.logspace(np.log10(5e6), np.log10(25e9), 200)
    nom = bias_tee_s_parameters(freqs, BiasTeeParams())

    # Strict 2-port SVD passivity (I - S^H S >= 0 <=> sigma_max(S) <= 1) and port power sums
    assert np.all(np.abs(nom["s21"]) <= 1.0 + 1e-12)
    assert np.all(nom["passivity_sum_port1"] <= 1.0 + 1e-12)
    assert np.all(nom["passivity_sum_port2"] <= 1.0 + 1e-12)
    assert np.all(nom["passivity_sum"] <= 1.0 + 1e-12)
    assert float(nom["max_singular_value"]) <= 1.0 + 1e-12
    assert np.allclose(nom["s21"], nom["s12"], atol=1e-12)
    assert float(np.max(nom["insertion_loss_db"])) < 0.20

    # Scalar frequency input is also accepted cleanly
    nom_scalar = bias_tee_s_parameters(1.0e9, BiasTeeParams())
    assert float(nom_scalar["max_singular_value"]) <= 1.0 + 1e-12

    # Invalid passive parameters must raise ValueError
    with pytest.raises(ValueError):
        BiasTeeParams(c_block_f=-1e-9)
    with pytest.raises(ValueError):
        BiasTeeParams(z_ref_ohm=0.0)
    with pytest.raises(ValueError):
        BiasTeeParams(launch_length_mm=-1.0)

    # 240-trial seeded Monte Carlo meets <0.25 dB passband target across 5 MHz-25 GHz
    mc = run_bias_tee_monte_carlo(freqs, n_trials=240, seed=2026)
    assert mc["n_trials"] == 240
    assert mc["max_passivity_sum"] <= 1.0 + 1e-12
    assert mc["max_singular_value"] <= 1.0 + 1e-12
    assert mc["global_p95_il_db"] < 0.25
    assert mc["global_worst_il_db"] < 0.25
    # Order-statistic invariant: 95th percentile of trial maxima >= max of pointwise 95th percentiles
    assert mc["global_p95_il_db"] >= mc["max_pointwise_p95_il_db"] - 1e-12
    # Return loss is positive (-20*log10|S11| > 0 dB) and exact negative of reflection S11_dB
    assert mc["worst_return_loss_db"] > 15.0
    assert math.isclose(
        mc["worst_return_loss_db"], -mc["worst_reflection_s11_db"], rel_tol=1e-12
    )


def test_coupled_line_passivity_homogeneous_fext_and_hf_scaling() -> None:
    freqs = np.linspace(0.0, 40e9, 401)
    res = coupled_line_crosstalk(freqs, CoupledLineParams())

    # Strict full 4-port SVD passivity (sigma_max(S_4x4) <= 1) across DC-40 GHz (including 0 Hz)
    assert np.all(res["passivity_sum"] <= 1.0 + 1e-12)
    assert float(res["max_singular_value"]) <= 1.0 + 1e-12
    # First-order logarithmic effective-permittivity dispersion modifies HF phase
    res_nodisp = coupled_line_crosstalk(freqs, CoupledLineParams(logarithmic_dispersion=False))
    assert float(res_nodisp["max_singular_value"]) <= 1.0 + 1e-12
    assert not np.allclose(res["s21"], res_nodisp["s21"])
    # Crosstalk grows monotonically with frequency in the electrically short low-frequency regime
    low_f = np.array([0.1e9, 0.5e9, 1.0e9, 2.0e9])
    res_low = coupled_line_crosstalk(low_f, CoupledLineParams())
    assert np.all(np.diff(res_low["next_db"]) > 0.0)
    assert np.all(np.diff(res_low["fext_db"]) > 0.0)

    # Exact homogeneous-medium identity: eps_eff_even == eps_eff_odd => FEXT == 0 identically
    homog = CoupledLineParams(eps_eff_even=2.0, eps_eff_odd=2.0, coupling_k=0.03)
    res_h = coupled_line_crosstalk(freqs, homog)
    assert np.max(np.abs(res_h["fext"])) < 1e-13

    with pytest.raises(ValueError):
        coupled_line_crosstalk(np.array([-1e9]))
