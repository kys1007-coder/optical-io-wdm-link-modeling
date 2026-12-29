"""Unit tests for shot-noise-limited 1550 nm coherent receiver physics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from optical_io_modeling.coherent_receiver import (
    C_LIGHT,
    H_PLANCK,
    Q_ELECTRON,
    CoherentReceiverParams,
    ElectrothermalBolometerParams,
    bolometer_heterodyne_snr_linear,
    coherent_snr_db,
    coherent_snr_linear,
    dbm_to_watts,
    fit_heterodyne_linearity_slope,
    ideal_responsivity_a_per_w,
    optical_energy_per_bit,
    photon_energy_j,
    required_signal_power_w,
    shot_noise_clearance_db,
    shot_noise_limit_snr_linear,
    watts_to_dbm,
)


def test_photon_energy_and_responsivity_1550nm() -> None:
    e_ph = photon_energy_j(1550.0)
    expected_e = H_PLANCK * C_LIGHT / 1.55e-6
    assert math.isclose(e_ph, expected_e, rel_tol=1e-12)
    assert math.isclose(e_ph * 1e18, 0.128158, rel_tol=1e-4)

    r_ideal = ideal_responsivity_a_per_w(1550.0, quantum_efficiency=1.0)
    assert math.isclose(r_ideal, Q_ELECTRON / e_ph, rel_tol=1e-12)
    assert 1.24 < r_ideal < 1.26

    r_85 = ideal_responsivity_a_per_w(1550.0, quantum_efficiency=0.85)
    assert math.isclose(r_85, 0.85 * r_ideal, rel_tol=1e-12)


def test_shot_noise_clearance_bounds_and_benchmark() -> None:
    params = CoherentReceiverParams(
        wavelength_nm=1550.0,
        quantum_efficiency=0.85,
        lo_power_w=1.03e-6,
        electrical_nep_w_per_sqrt_hz=1.051e-14,
    )
    # Zero LO power yields exactly 0 dB clearance above electrical floor
    assert math.isclose(float(shot_noise_clearance_db(0.0, params)), 0.0, abs_tol=1e-12)

    # Monotonic increase with LO power and ~34.5 dB clearance at 1.03 uW LO
    lo_sweep = np.array([1e-9, 1e-8, 1e-7, 1.03e-6, 1e-5])
    snc = shot_noise_clearance_db(lo_sweep, params)
    assert np.all(np.diff(snc) > 0.0)
    assert 34.0 < float(snc[3]) < 35.0


def test_exact_shot_noise_floor_limit() -> None:
    params_het = CoherentReceiverParams(
        wavelength_nm=1550.0,
        quantum_efficiency=0.90,
        lo_power_w=1e-2,  # Strong LO >> P_S
        electrical_nep_w_per_sqrt_hz=1e-16,
        excess_noise_factor=1.0,
        detection_mode="heterodyne",
    )
    p_sig = 1e-9
    bw_hz = 100e6
    snr_full = float(coherent_snr_linear(p_sig, bw_hz, params_het))
    snr_lim = float(
        shot_noise_limit_snr_linear(
            p_sig, bw_hz, wavelength_nm=1550.0, quantum_efficiency=0.90, detection_mode="heterodyne"
        )
    )
    assert math.isclose(snr_full, snr_lim, rel_tol=1e-5)

    # Homodyne yields exact 2x (+3.01 dB) advantage over heterodyne at equal bandwidth
    params_hom = CoherentReceiverParams(
        wavelength_nm=1550.0,
        quantum_efficiency=0.90,
        lo_power_w=1e-2,
        electrical_nep_w_per_sqrt_hz=1e-16,
        excess_noise_factor=1.0,
        detection_mode="homodyne",
    )
    snr_hom = float(coherent_snr_linear(p_sig, bw_hz, params_hom))
    assert math.isclose(snr_hom, 2.0 * snr_lim, rel_tol=1e-5)


def test_heterodyne_snr_10db_per_decade_across_five_decades() -> None:
    params = CoherentReceiverParams(
        wavelength_nm=1550.0,
        quantum_efficiency=0.85,
        lo_power_w=1.03e-6,
        electrical_nep_w_per_sqrt_hz=1.051e-14,
    )
    # 5 decades of optical signal power well below P_LO = 1.03 uW
    p_sig = np.logspace(-14, -9, 60)
    bw_hz = 100e6
    snr_db = coherent_snr_db(p_sig, bw_hz, params)
    fit = fit_heterodyne_linearity_slope(p_sig, snr_db)

    assert math.isclose(fit["decades_spanned"], 5.0, abs_tol=1e-9)
    assert math.isclose(fit["slope_db_per_decade"], 10.0, abs_tol=0.01)
    assert fit["max_residual_db"] < 0.01
    assert fit["r_squared"] > 0.999999


def test_required_signal_power_exact_inverse_and_energy_identities() -> None:
    params = CoherentReceiverParams(lo_power_w=50e-6)
    bw_hz = 50e9
    target_snr = 60.0
    p_req = required_signal_power_w(target_snr, bw_hz, params)
    snr_check = float(coherent_snr_linear(p_req, bw_hz, params))
    assert math.isclose(snr_check, target_snr, rel_tol=1e-12)

    # Energy per bit dimensional identity
    bit_rate = 100e9  # 50 GBd PAM4
    eb = optical_energy_per_bit(p_req, bit_rate, wavelength_nm=1550.0)
    assert math.isclose(eb["energy_aj_per_bit"], eb["energy_fj_per_bit"] * 1e3, rel_tol=1e-12)
    assert math.isclose(
        eb["photons_per_bit"] * photon_energy_j(1550.0),
        eb["energy_j_per_bit"],
        rel_tol=1e-12,
    )
    assert math.isclose(float(dbm_to_watts(watts_to_dbm(p_req))), p_req, rel_tol=1e-12)


def test_electrothermal_bolometer_voltage_transducer_identities() -> None:
    heb = ElectrothermalBolometerParams()
    assert math.isclose(heb.shot_noise_clearance_db, 34.50, abs_tol=1e-9)
    # Independently calibrated standalone, input-referred voltage noise (113.57 pV/sqrt(Hz));
    # blocked/illuminated amplified readout PSDs determine shot-noise clearance separately.
    assert math.isclose(heb.blocked_voltage_noise_v_per_sqrt_hz * 1e12, 113.57, abs_tol=0.15)
    assert math.isclose(heb.direct_detection_nep_w_per_sqrt_hz * 1e15, 11.24, abs_tol=0.05)
    assert math.isclose(heb.quantum_limit_penalty_db, 1.2436, abs_tol=0.01)

    snr_80m = float(bolometer_heterodyne_snr_linear(1.0e-12, 2.638e6, heb))
    expected_snr = 0.751 * 1.0e-12 / (photon_energy_j(1550.0) * 2.638e6)
    assert math.isclose(snr_80m, expected_snr, rel_tol=1e-12)

    with pytest.raises(ValueError):
        bolometer_heterodyne_snr_linear(1.0e-12, 2.638e6, ElectrothermalBolometerParams(lo_power_w=0.0))


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        photon_energy_j(-1550.0)
    with pytest.raises(ValueError):
        CoherentReceiverParams(quantum_efficiency=1.2)
    with pytest.raises(ValueError):
        CoherentReceiverParams(excess_noise_factor=0.8)
    with pytest.raises(ValueError):
        optical_energy_per_bit(-1e-9, 1e9)
    with pytest.raises(ValueError):
        required_signal_power_w(1e12, 50e9, CoherentReceiverParams(lo_power_w=1e-6))
    with pytest.raises(ValueError):
        fit_heterodyne_linearity_slope(np.array([1e-9, 1e-9, 1e-9]), np.array([10.0, 10.0, 10.0]))
