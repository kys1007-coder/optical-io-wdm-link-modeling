"""Unit tests for PAM4/PAM8 equalization, WDM link budgets, and closed-loop CDR/BER."""

from __future__ import annotations

import math

import numpy as np
import pytest

from scipy import signal

from optical_io_modeling.cdr_monte_carlo import (
    CdrSimulationConfig,
    clopper_pearson_ber_bounds,
    run_cdr_monte_carlo,
    wilson_ber_bounds,
)
from optical_io_modeling.pam_equalization import (
    continuous_step_response,
    design_mmse_equalizer,
    evaluate_equalized_link,
    gray_bit_table,
    pam_constellation,
    pam_gray_demap,
    pam_gray_map,
    rectangular_pulse_response,
    required_pam_snr_linear,
    theoretical_pam_ber,
)
from optical_io_modeling.coherent_receiver import CoherentReceiverParams
from optical_io_modeling.wdm_link_budget import (
    DirectDetectionReceiverParams,
    WdmLinkBudgetParams,
    c_band_wdm_grid_nm,
    compute_wdm_link_budget,
    required_imdd_average_power_w,
    sweep_high_baud_equalization_energy,
    sweep_imdd_high_baud_equalization_energy,
)


@pytest.mark.parametrize("pam_order", [2, 4, 8])
def test_gray_code_exactness_and_unit_energy(pam_order: int) -> None:
    levels = pam_constellation(pam_order)
    assert levels.size == pam_order
    # Unit average symbol energy
    assert math.isclose(float(np.mean(levels**2)), 1.0, rel_tol=1e-12)

    # Adjacent Gray labels differ by exactly 1 bit
    table = gray_bit_table(pam_order)
    for idx in range(pam_order - 1):
        hamming = int(np.sum(table[idx] != table[idx + 1]))
        assert hamming == 1

    # Round-trip map -> demap identity
    rng = np.random.default_rng(123)
    k = int(round(math.log2(pam_order)))
    bits = rng.integers(0, 2, size=k * 500, dtype=np.int8)
    syms = pam_gray_map(bits, pam_order=pam_order)
    decoded_bits, decided_syms = pam_gray_demap(syms, pam_order=pam_order)
    assert np.array_equal(bits, decoded_bits)
    assert np.allclose(syms, decided_syms)


def test_required_pam_snr_inversion_identity() -> None:
    for m in (4, 8):
        for target_ber in (1e-2, 2.4e-4, 1e-6):
            snr_lin = required_pam_snr_linear(target_ber, pam_order=m)
            ber_check = float(theoretical_pam_ber(snr_lin, pam_order=m))
            assert math.isclose(ber_check, target_ber, rel_tol=1e-6)

    # Unreachable BER above the zero-SNR Gray-coded limit must raise ValueError
    with pytest.raises(ValueError):
        required_pam_snr_linear(0.40, pam_order=4)
    with pytest.raises(ValueError):
        required_pam_snr_linear(0.30, pam_order=8)


def test_bessel4_exact_step_and_pulse_response_across_bandwidths() -> None:
    # Regression test: shifted/sparse positive times must match exact continuous step from t=0
    for bwr in (0.12, 0.35, 0.80):
        b, a = signal.bessel(4, 2.0 * math.pi * bwr, btype="low", analog=True, norm="mag")
        lti = signal.lti(b, a)
        t_dense = np.linspace(0.0, 20.0, 20_001)
        _, y_ref = signal.step(lti, T=t_dense)

        t_sparse = np.array([0.45, 1.45, 2.45, 4.45, 8.45])
        y_sparse = continuous_step_response(t_sparse, bwr, filter_type="bessel4")
        y_expected = np.interp(t_sparse, t_dense, y_ref)
        assert np.max(np.abs(y_sparse - y_expected)) < 1e-5

    # Across wide and narrow bandwidths, cursor must remain the pulse maximum with sum(h) ~ 1
    for bwr in (0.10, 0.22, 0.50, 0.80, 2.0):
        h, cursor, _ = rectangular_pulse_response(bwr, filter_type="bessel4")
        assert math.isclose(float(h[cursor]), float(np.max(h)), rel_tol=1e-9)
        assert 0.98 < float(np.sum(h)) < 1.02


def test_ffe_dfe_opens_isi_eye_and_reduces_ber() -> None:
    # Moderate ISI channel (f_3dB = 0.28 * R_s): both FFE and FFE+DFE open the eye strongly
    h_mod, _, _ = rectangular_pulse_response(bw_ratio=0.28, filter_type="bessel4")
    assert math.isclose(float(np.sum(h_mod)), 1.0, abs_tol=1e-3)

    res_mod = evaluate_equalized_link(
        h_mod,
        snr_db=22.0,
        pam_order=4,
        n_ffe=9,
        n_dfe=3,
        n_bits=24_000,
        seed=7,
    )
    assert res_mod["pre_eq_eye_opening"] == 0.0
    assert res_mod["ffe_eye_opening"] > 0.85
    assert res_mod["dfe_eye_opening"] > 0.90
    assert res_mod["unequalized_ber"] > 0.06
    assert res_mod["ffe_ber"] < 0.002
    assert res_mod["dfe_ber"] < 0.001

    # Severe ISI (f_3dB = 0.21 * R_s): DFE avoids FFE Nyquist noise boost
    h_sev, _, _ = rectangular_pulse_response(bw_ratio=0.21, filter_type="bessel4")
    res_sev = evaluate_equalized_link(
        h_sev,
        snr_db=23.0,
        pam_order=4,
        n_ffe=9,
        n_dfe=3,
        n_bits=24_000,
        seed=7,
    )
    assert res_sev["pre_eq_eye_opening"] == 0.0
    assert res_sev["dfe_sinr_db"] > res_sev["ffe_sinr_db"] + 3.0
    assert res_sev["dfe_eye_opening"] > 0.80
    assert res_sev["dfe_ber"] < res_sev["ffe_ber"] * 0.35
    assert res_sev["dfe_ber"] < res_sev["unequalized_ber"] * 0.04


def test_wdm_throughput_and_50gbd_energy_budget_identities() -> None:
    grid = c_band_wdm_grid_nm(num_channels=8, channel_spacing_ghz=100.0)
    assert grid.size == 8
    assert np.all(np.diff(grid) > 0.0)
    assert 1545.0 < grid[0] < 1550.0 < grid[-1] < 1555.0

    # 8 ch x 5 GBd PAM4 = 80 Gb/s gross; 16 ch x 5 GBd PAM4 = 160 Gb/s; 16 ch PAM8 = 240 Gb/s
    r_8_pam4 = compute_wdm_link_budget(WdmLinkBudgetParams(num_channels=8, baud_rate_gbd=5.0, pam_order=4))
    r_16_pam4 = compute_wdm_link_budget(WdmLinkBudgetParams(num_channels=16, baud_rate_gbd=5.0, pam_order=4))
    r_16_pam8 = compute_wdm_link_budget(WdmLinkBudgetParams(num_channels=16, baud_rate_gbd=5.0, pam_order=8))

    assert math.isclose(r_8_pam4.aggregate_gross_gbps, 80.0, rel_tol=1e-12)
    assert math.isclose(r_16_pam4.aggregate_gross_gbps, 160.0, rel_tol=1e-12)
    assert math.isclose(r_16_pam8.aggregate_gross_gbps, 240.0, rel_tol=1e-12)
    assert r_8_pam4.aggregate_net_gbps < r_8_pam4.aggregate_gross_gbps
    assert math.isclose(
        r_8_pam4.rx_optical_energy_aj_per_bit,
        r_8_pam4.rx_optical_energy_fj_per_bit * 1e3,
        rel_tol=1e-12,
    )

    # Modeled 50 GBd PAM4 sweeps: strict separation between zero-LO IM/DD and LO-assisted coherent
    imdd_sweep = sweep_imdd_high_baud_equalization_energy(
        [0.24, 0.35, 0.50], baud_rate_gbd=50.0, pam_order=4
    )
    imdd_penalties = [float(row["equalization_penalty_db"]) for row in imdd_sweep]
    assert imdd_penalties[0] > imdd_penalties[1] > imdd_penalties[2]
    assert all(row["lo_power_uw"] == 0.0 for row in imdd_sweep)
    assert all(row["lo_energy_aj_per_bit"] == 0.0 for row in imdd_sweep)
    assert float(imdd_sweep[2]["rx_energy_aj_per_bit"]) < 20.0

    # Finite extinction ratio increases required IM/DD average optical power monotonically
    p_inf_er = required_imdd_average_power_w(100.0, 25e9, pam_order=4)
    p_6db_er = required_imdd_average_power_w(
        100.0, 25e9, pam_order=4, params=DirectDetectionReceiverParams(extinction_ratio_db=6.0)
    )
    assert p_6db_er > p_inf_er

    # Coherent reference sweep explicitly discloses LO power and LO energy per bit
    sweep = sweep_high_baud_equalization_energy([0.24, 0.35, 0.50], baud_rate_gbd=50.0, pam_order=4)
    penalties = [float(row["equalization_penalty_db"]) for row in sweep]
    assert penalties[0] > penalties[1] > penalties[2]
    assert float(sweep[2]["rx_energy_aj_per_bit"]) < 20.0
    assert float(sweep[2]["lo_energy_aj_per_bit"]) == pytest.approx(500.0, rel=1e-9)
    assert float(sweep[2]["total_optical_energy_aj_per_bit"]) > 500.0


@pytest.mark.parametrize("ted_type", ["mueller_muller", "early_late"])
def test_cdr_phase_step_tracking_and_determinism(ted_type: str) -> None:
    cfg = CdrSimulationConfig(
        n_bits=16_000,
        pam_order=4,
        snr_db=22.0,
        bw_ratio=0.60,
        ted_type=ted_type,
        initial_phase_offset_ui=0.18,
        phase_step_ui=0.12,
        phase_step_fraction=0.45,
        lock_settle_symbols=1200,
        seed=99,
    )
    res1 = run_cdr_monte_carlo(cfg)
    res2 = run_cdr_monte_carlo(cfg)

    # Exact seeded determinism
    assert res1.n_bit_errors == res2.n_bit_errors
    assert np.array_equal(res1.phase_trace_ui, res2.phase_trace_ui)

    # Closed-loop CDR converges tightly to the stepped target phase
    assert abs(res1.final_mean_phase_error_ui) < 0.06
    assert res1.final_rms_jitter_ui < 0.035
    assert res1.ber < 5e-3

    # Confidence intervals bracket the point estimate
    lo_cp, hi_cp = res1.clopper_pearson_ci
    lo_w, hi_w = res1.wilson_ci
    assert 0.0 <= lo_cp <= res1.ber <= hi_cp <= 1.0
    assert 0.0 <= lo_w <= res1.ber <= hi_w <= 1.0


def test_cdr_awgn_noise_calibration_and_pam8_tracking() -> None:
    # Regression test: bandlimited RRC oversampled noise must preserve exact AWGN variance
    # under fractional linear interpolation (empirical BER matches theory within 25%)
    snr_db = 16.0
    th_ber = float(theoretical_pam_ber(10.0 ** (snr_db / 10.0), pam_order=4))
    cfg_cal = CdrSimulationConfig(
        n_bits=60_000,
        pam_order=4,
        snr_db=snr_db,
        bw_ratio=1.5,
        ted_type="early_late",
        initial_phase_offset_ui=0.0,
        kp=0.005,
        ki=1.0e-5,
        seed=1,
    )
    res_cal = run_cdr_monte_carlo(cfg_cal)
    assert 0.75 * th_ber < res_cal.ber < 1.25 * th_ber

    # PAM8 closed-loop tracking with phase step
    res_pam8 = run_cdr_monte_carlo(
        CdrSimulationConfig(
            n_bits=18_000,
            pam_order=8,
            snr_db=28.0,
            bw_ratio=0.60,
            ted_type="early_late",
            initial_phase_offset_ui=0.15,
            phase_step_ui=0.10,
            seed=2026,
        )
    )
    assert abs(res_pam8.final_mean_phase_error_ui) < 0.02
    assert res_pam8.ber < 1e-3


def test_synchronous_heterodyne_vs_homodyne_exact_3db_pam_quantum_limit() -> None:
    # In the strong-LO shot-noise limit (P_LO >> P_S, S_shot >> S_elec), synchronous
    # in-phase heterodyne demodulation rejects the orthogonal sin(omega_IF*t) noise
    # quadrature, incurring the exact 3.0103 dB (2.0x) image-band penalty vs homodyne
    # rather than a 6.02 dB (4.0x) unprojected passband CNR penalty.
    rx_hom = CoherentReceiverParams(
        lo_power_w=0.05, electrical_nep_w_per_sqrt_hz=1e-17, detection_mode="homodyne"
    )
    rx_het = CoherentReceiverParams(
        lo_power_w=0.05, electrical_nep_w_per_sqrt_hz=1e-17, detection_mode="heterodyne"
    )
    b_hom = compute_wdm_link_budget(
        WdmLinkBudgetParams(receiver=rx_hom, heterodyne_demod="synchronous_iq")
    )
    b_het_sync = compute_wdm_link_budget(
        WdmLinkBudgetParams(receiver=rx_het, heterodyne_demod="synchronous_iq")
    )
    b_het_cnr = compute_wdm_link_budget(
        WdmLinkBudgetParams(receiver=rx_het, heterodyne_demod="passband_cnr")
    )
    assert math.isclose(
        b_het_sync.rx_sensitivity_w_per_ch / b_hom.rx_sensitivity_w_per_ch,
        2.0,
        rel_tol=1e-4,
    )
    assert math.isclose(
        b_het_cnr.rx_sensitivity_w_per_ch / b_hom.rx_sensitivity_w_per_ch,
        4.0,
        rel_tol=1e-4,
    )


def test_hard_decision_dfe_error_propagation_vs_ideal_sinr_estimate() -> None:
    # 1. At 14.0 GHz / 50 GBd (bw_ratio = 0.28), the ideal-feedback MMSE-DFE SINR target
    # estimates 18.29 aJ/bit, while hard-decision time-domain DFE exhibits measurable
    # decision-error propagation (>2.4e-4 at the unmargined ideal-feedback SNR).
    h_14g, _, _ = rectangular_pulse_response(bw_ratio=0.28, filter_type="bessel4")
    row_14g = sweep_imdd_high_baud_equalization_energy([0.28], baud_rate_gbd=50.0, pam_order=4)[0]
    req_snr_14g_db = float(row_14g["required_input_snr_db"])
    assert math.isclose(float(row_14g["rx_energy_aj_per_bit"]), 18.29, abs_tol=0.05)
    res_14g_nom = evaluate_equalized_link(
        h_14g, snr_db=req_snr_14g_db, pam_order=4, n_ffe=9, n_dfe=3, n_bits=160_000, seed=2026
    )
    assert res_14g_nom["dfe_ber"] > 2.4e-4

    # 2. At 15.0 GHz / 50 GBd (bw_ratio = 0.30), even with hard-decision DFE feedback
    # (+0.55 dB electrical SNR margin for error propagation), empirical BER closes <2.4e-4
    # while average received optical energy remains strictly <20.0 aJ/bit.
    h_15g, _, _ = rectangular_pulse_response(bw_ratio=0.30, filter_type="bessel4")
    row_15g = sweep_imdd_high_baud_equalization_energy([0.30], baud_rate_gbd=50.0, pam_order=4)[0]
    snr_15g_margined_db = float(row_15g["required_input_snr_db"]) + 0.55
    res_15g = evaluate_equalized_link(
        h_15g, snr_db=snr_15g_margined_db, pam_order=4, n_ffe=9, n_dfe=3, n_bits=160_000, seed=2026
    )
    p_15g_w = required_imdd_average_power_w(
        10.0 ** (snr_15g_margined_db / 10.0), 25e9, pam_order=4, params=DirectDetectionReceiverParams()
    )
    e_15g_aj = (p_15g_w / 100e9) * 1e18
    assert res_15g["dfe_ber"] < 2.4e-4
    assert e_15g_aj < 20.0

    # Channel-matched front-end noise kernel option also runs cleanly and locks
    res_ch_noise = run_cdr_monte_carlo(
        CdrSimulationConfig(
            n_bits=12_000,
            pam_order=4,
            snr_db=22.0,
            bw_ratio=0.60,
            noise_filter="channel_matched",
            initial_phase_offset_ui=0.12,
            seed=2026,
        )
    )
    assert abs(res_ch_noise.final_mean_phase_error_ui) < 0.06

    # Config validation checks
    with pytest.raises(ValueError):
        CdrSimulationConfig(noise_filter="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CdrSimulationConfig(phase_step_fraction=1.2)
    with pytest.raises(ValueError):
        CdrSimulationConfig(lock_settle_symbols=-1)
    with pytest.raises(ValueError):
        CdrSimulationConfig(confidence=1.1)
    with pytest.raises(ValueError):
        CdrSimulationConfig(phase_step_ui=0.8)


def test_ber_confidence_bounds_edge_cases() -> None:
    lo_zero, hi_zero = clopper_pearson_ber_bounds(0, 40_000, confidence=0.95)
    assert lo_zero == 0.0
    expected_hi = 1.0 - (0.025 ** (1.0 / 40_000))
    assert math.isclose(hi_zero, expected_hi, rel_tol=1e-9)

    lo_w, hi_w = wilson_ber_bounds(0, 40_000, confidence=0.95)
    assert lo_w == 0.0 and hi_w > 0.0

    with pytest.raises(ValueError):
        clopper_pearson_ber_bounds(-1, 100)
    with pytest.raises(ValueError):
        design_mmse_equalizer(np.array([0.0, 0.0]), 10.0)
