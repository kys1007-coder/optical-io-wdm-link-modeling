"""Shot-noise-limited 1550 nm coherent/heterodyne optical receiver physics.

All functions implement analytical and numerical device-to-link models in SI units
(unless explicitly suffixed, e.g., ``_nm``, ``_db``, ``_aj``, ``_fj``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Exact SI defining constants (2019 SI redefinition)
H_PLANCK: float = 6.62607015e-34  # J * s
C_LIGHT: float = 299_792_458.0  # m / s
Q_ELECTRON: float = 1.602176634e-19  # C


def photon_energy_j(wavelength_nm: float = 1550.0) -> float:
    """Return single-photon energy h*c/lambda in Joules."""
    if wavelength_nm <= 0.0:
        raise ValueError("wavelength_nm must be strictly positive.")
    wavelength_m = wavelength_nm * 1e-9
    return H_PLANCK * C_LIGHT / wavelength_m


def ideal_responsivity_a_per_w(
    wavelength_nm: float = 1550.0,
    quantum_efficiency: float = 1.0,
) -> float:
    """Return optical-to-electrical responsivity R = eta * q / (h * nu) [A/W]."""
    if not (0.0 < quantum_efficiency <= 1.0):
        raise ValueError("quantum_efficiency must lie in (0, 1].")
    return quantum_efficiency * Q_ELECTRON / photon_energy_j(wavelength_nm)


def watts_to_dbm(power_w: ArrayLike) -> NDArray[np.float64] | float:
    """Convert optical or electrical power in Watts to dBm."""
    arr = np.asarray(power_w, dtype=np.float64)
    if np.any(arr <= 0.0):
        raise ValueError("power_w must be strictly positive for dBm conversion.")
    out = 10.0 * np.log10(arr * 1e3)
    return float(out) if np.ndim(power_w) == 0 else out


def dbm_to_watts(power_dbm: ArrayLike) -> NDArray[np.float64] | float:
    """Convert power in dBm to Watts."""
    arr = np.asarray(power_dbm, dtype=np.float64)
    out = 1e-3 * np.power(10.0, arr / 10.0)
    return float(out) if np.ndim(power_dbm) == 0 else out


@dataclass(frozen=True)
class CoherentReceiverParams:
    """Analytical coherent optical receiver parameter set.

    Attributes:
        wavelength_nm: Optical carrier wavelength in nanometers (default 1550 nm).
        quantum_efficiency: Effective quantum efficiency eta in (0, 1].
        lo_power_w: Local oscillator (LO) optical power per detector in Watts.
        electrical_nep_w_per_sqrt_hz: Equivalent electrical-noise-floor NEP
            referenced to the optical input [W / sqrt(Hz)].
        excess_noise_factor: Multiplicative shot-noise excess factor F >= 1.0
            (F = 1.0 for an ideal shot-noise-limited detector).
        detection_mode: ``"heterodyne"`` (IF beat power 2 * R^2 * P_LO * P_S) or
            ``"homodyne"`` (phase-locked single-quadrature beat 4 * R^2 * P_LO * P_S).
    """

    wavelength_nm: float = 1550.0
    quantum_efficiency: float = 0.85
    lo_power_w: float = 1.03e-6
    electrical_nep_w_per_sqrt_hz: float = 1.051e-14
    excess_noise_factor: float = 1.0
    detection_mode: Literal["heterodyne", "homodyne"] = "heterodyne"

    def __post_init__(self) -> None:
        if self.wavelength_nm <= 0.0:
            raise ValueError("wavelength_nm must be strictly positive.")
        if not (0.0 < self.quantum_efficiency <= 1.0):
            raise ValueError("quantum_efficiency must lie in (0, 1].")
        if self.lo_power_w < 0.0:
            raise ValueError("lo_power_w must be non-negative.")
        if self.electrical_nep_w_per_sqrt_hz <= 0.0:
            raise ValueError("electrical_nep_w_per_sqrt_hz must be strictly positive.")
        if self.excess_noise_factor < 1.0:
            raise ValueError("excess_noise_factor must be >= 1.0.")
        if self.detection_mode not in ("heterodyne", "homodyne"):
            raise ValueError("detection_mode must be 'heterodyne' or 'homodyne'.")

    @property
    def responsivity_a_per_w(self) -> float:
        """Effective responsivity R [A/W]."""
        return ideal_responsivity_a_per_w(self.wavelength_nm, self.quantum_efficiency)

    @property
    def electrical_noise_psd_a2_per_hz(self) -> float:
        """One-sided electrical noise current PSD S_{i,elec} = (R * NEP)^2 [A^2/Hz]."""
        r = self.responsivity_a_per_w
        return (r * self.electrical_nep_w_per_sqrt_hz) ** 2


def shot_noise_psd_a2_per_hz(
    optical_power_w: ArrayLike,
    params: CoherentReceiverParams,
) -> NDArray[np.float64]:
    """Return one-sided shot-noise current PSD 2 * q * F * R * P_opt [A^2/Hz]."""
    p_opt = np.asarray(optical_power_w, dtype=np.float64)
    if np.any(p_opt < 0.0):
        raise ValueError("optical_power_w must be non-negative.")
    r = params.responsivity_a_per_w
    return 2.0 * Q_ELECTRON * params.excess_noise_factor * r * p_opt


def shot_noise_clearance_db(
    lo_power_w: ArrayLike,
    params: CoherentReceiverParams,
) -> NDArray[np.float64]:
    """Return shot-noise clearance above the electrical noise floor in dB.

    Defined as:
        SNC_dB = 10 * log10((S_{i,shot}(P_LO) + S_{i,elec}) / S_{i,elec})

    This definition approaches 0 dB smoothly at P_LO = 0 W and matches
    10 * log10(S_{i,shot} / S_{i,elec}) in the strongly LO-dominated regime.
    """
    s_shot = shot_noise_psd_a2_per_hz(lo_power_w, params)
    s_elec = params.electrical_noise_psd_a2_per_hz
    return 10.0 * np.log10((s_shot + s_elec) / s_elec)


def coherent_snr_linear(
    signal_power_w: ArrayLike,
    bandwidth_hz: float,
    params: CoherentReceiverParams,
    lo_power_w: float | None = None,
) -> NDArray[np.float64]:
    """Compute electrical SNR for heterodyne or homodyne coherent detection.

    For heterodyne detection with one-sided IF bandwidth ``B``:
        <i_sig^2> = 2 * R^2 * P_LO * P_S
        S_n       = 2 * q * F * R * (P_LO + P_S) + S_{i,elec}
        SNR       = <i_sig^2> / (S_n * B)

    In the ideal shot-noise-limited regime (P_LO >> P_S, S_shot >> S_elec, F = 1),
    this reduces identically to:
        SNR_het = eta * P_S / (h * nu * B)
        SNR_hom = 2 * eta * P_S / (h * nu * B)
    """
    if bandwidth_hz <= 0.0:
        raise ValueError("bandwidth_hz must be strictly positive.")
    p_sig = np.asarray(signal_power_w, dtype=np.float64)
    if np.any(p_sig < 0.0):
        raise ValueError("signal_power_w must be non-negative.")

    p_lo = params.lo_power_w if lo_power_w is None else lo_power_w
    if p_lo < 0.0:
        raise ValueError("lo_power_w must be non-negative.")

    r = params.responsivity_a_per_w
    beat_coeff = 2.0 if params.detection_mode == "heterodyne" else 4.0
    i_sig_sq = beat_coeff * (r**2) * p_lo * p_sig
    s_shot = shot_noise_psd_a2_per_hz(p_lo + p_sig, params)
    s_total = s_shot + params.electrical_noise_psd_a2_per_hz
    return i_sig_sq / (s_total * bandwidth_hz)


def coherent_snr_db(
    signal_power_w: ArrayLike,
    bandwidth_hz: float,
    params: CoherentReceiverParams,
    lo_power_w: float | None = None,
) -> NDArray[np.float64]:
    """Compute electrical coherent SNR in dB."""
    snr_lin = coherent_snr_linear(signal_power_w, bandwidth_hz, params, lo_power_w=lo_power_w)
    if np.any(snr_lin <= 0.0):
        raise ValueError("signal_power_w and lo_power_w must be positive for dB SNR.")
    return 10.0 * np.log10(snr_lin)


def shot_noise_limit_snr_linear(
    signal_power_w: ArrayLike,
    bandwidth_hz: float,
    wavelength_nm: float = 1550.0,
    quantum_efficiency: float = 1.0,
    detection_mode: Literal["heterodyne", "homodyne"] = "heterodyne",
) -> NDArray[np.float64]:
    """Return the exact quantum/shot-noise-limited SNR (P_LO -> inf, F = 1)."""
    if bandwidth_hz <= 0.0:
        raise ValueError("bandwidth_hz must be strictly positive.")
    p_sig = np.asarray(signal_power_w, dtype=np.float64)
    if np.any(p_sig < 0.0):
        raise ValueError("signal_power_w must be non-negative.")
    if not (0.0 < quantum_efficiency <= 1.0):
        raise ValueError("quantum_efficiency must lie in (0, 1].")

    h_nu = photon_energy_j(wavelength_nm)
    mode_factor = 1.0 if detection_mode == "heterodyne" else 2.0
    return mode_factor * quantum_efficiency * p_sig / (h_nu * bandwidth_hz)


def required_signal_power_w(
    target_snr_linear: float,
    bandwidth_hz: float,
    params: CoherentReceiverParams,
    lo_power_w: float | None = None,
) -> float:
    """Invert the coherent SNR equation analytically for required signal power P_S [W].

    Solves:
        beat_coeff * R^2 * P_LO * P_S = target_snr * B * (2*q*F*R*(P_LO + P_S) + S_{i,elec})
    """
    if target_snr_linear < 0.0:
        raise ValueError("target_snr_linear must be non-negative.")
    if bandwidth_hz <= 0.0:
        raise ValueError("bandwidth_hz must be strictly positive.")
    p_lo = params.lo_power_w if lo_power_w is None else lo_power_w
    if p_lo <= 0.0:
        raise ValueError("lo_power_w must be strictly positive to invert coherent SNR.")

    r = params.responsivity_a_per_w
    beat_coeff = 2.0 if params.detection_mode == "heterodyne" else 4.0
    s_lo_plus_elec = (
        2.0 * Q_ELECTRON * params.excess_noise_factor * r * p_lo
        + params.electrical_noise_psd_a2_per_hz
    )
    denom = beat_coeff * (r**2) * p_lo - target_snr_linear * bandwidth_hz * (
        2.0 * Q_ELECTRON * params.excess_noise_factor * r
    )
    if denom <= 0.0:
        raise ValueError(
            "Target SNR exceeds the finite-LO saturation ceiling; increase lo_power_w."
        )
    return float(target_snr_linear * bandwidth_hz * s_lo_plus_elec / denom)


def optical_energy_per_bit(
    optical_power_w: float,
    bit_rate_bps: float,
    wavelength_nm: float = 1550.0,
) -> dict[str, float]:
    """Return optical energy per bit in J/bit, aJ/bit, fJ/bit, and photons/bit."""
    if optical_power_w < 0.0:
        raise ValueError("optical_power_w must be non-negative.")
    if bit_rate_bps <= 0.0:
        raise ValueError("bit_rate_bps must be strictly positive.")
    e_j = optical_power_w / bit_rate_bps
    e_ph = photon_energy_j(wavelength_nm)
    return {
        "energy_j_per_bit": e_j,
        "energy_aj_per_bit": e_j * 1e18,
        "energy_fj_per_bit": e_j * 1e15,
        "photons_per_bit": e_j / e_ph,
    }


def fit_heterodyne_linearity_slope(
    signal_powers_w: ArrayLike,
    snr_db_values: ArrayLike,
) -> dict[str, float]:
    """Fit SNR_dB = slope * log10(P_S) + intercept across a power sweep.

    In the linear heterodyne regime, ``slope_db_per_decade`` equals 10.0 dB/decade.
    """
    p = np.asarray(signal_powers_w, dtype=np.float64)
    y = np.asarray(snr_db_values, dtype=np.float64)
    if p.size < 2 or p.size != y.size:
        raise ValueError("signal_powers_w and snr_db_values must have equal length >= 2.")
    if np.any(p <= 0.0):
        raise ValueError("signal_powers_w must be strictly positive.")
    if float(np.max(p)) <= float(np.min(p)):
        raise ValueError("signal_powers_w must span a non-zero power range.")

    x = np.log10(p)
    slope, intercept = np.polyfit(x, y, 1)
    y_fit = slope * x + intercept
    residuals = y - y_fit
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return {
        "slope_db_per_decade": float(slope),
        "intercept_db": float(intercept),
        "max_residual_db": float(np.max(np.abs(residuals))),
        "decades_spanned": float(math.log10(float(np.max(p)) / float(np.min(p)))),
        "r_squared": float(r_squared),
    }


@dataclass(frozen=True)
class ElectrothermalBolometerParams:
    """Voltage-mode waveguide-integrated coherent bolometer parameters into R_L.

    Separates electrothermal voltage transduction (Phi_photon -> dT_e -> dR -> dV_RF)
    from the effective photocurrent photodiode model ``CoherentReceiverParams``.
    Default values correspond to a calibrated 1550 nm balanced waveguide bolometer
    operating point (1.031 uW guided LO/detector, 34.50 dB clearance at 100 MHz,
    eta_het = 0.751 at 80 MHz, 1.01e4 V/W stand-alone loaded responsivity into 50 Ohm).
    """

    wavelength_nm: float = 1550.0
    loaded_responsivity_v_per_w: float = 1.01e4
    heterodyne_quantum_efficiency: float = 0.751
    lo_power_w: float = 1.031e-6
    load_impedance_ohm: float = 50.0
    standalone_voltage_noise_v_per_sqrt_hz: float = 113.57e-12
    blocked_elec_psd_dbm_per_hz: float = -162.28
    illuminated_psd_dbm_per_hz: float = -127.78

    def __post_init__(self) -> None:
        if self.wavelength_nm <= 0.0:
            raise ValueError("wavelength_nm must be strictly positive.")
        if self.loaded_responsivity_v_per_w <= 0.0:
            raise ValueError("loaded_responsivity_v_per_w must be strictly positive.")
        if not (0.0 < self.heterodyne_quantum_efficiency <= 1.0):
            raise ValueError("heterodyne_quantum_efficiency must lie in (0, 1].")
        if self.lo_power_w < 0.0:
            raise ValueError("lo_power_w must be non-negative.")
        if self.load_impedance_ohm <= 0.0:
            raise ValueError("load_impedance_ohm must be strictly positive.")
        if self.standalone_voltage_noise_v_per_sqrt_hz <= 0.0:
            raise ValueError("standalone_voltage_noise_v_per_sqrt_hz must be strictly positive.")

    @property
    def blocked_voltage_noise_v_per_sqrt_hz(self) -> float:
        """Input-referred stand-alone electrical voltage noise density [V/sqrt(Hz)]."""
        return self.standalone_voltage_noise_v_per_sqrt_hz

    @property
    def direct_detection_nep_w_per_sqrt_hz(self) -> float:
        """Blocked-input stand-alone direct-detection NEP [W/sqrt(Hz)].

        Must NOT be conflated with LO-background-referred heterodyne sensitivity.
        """
        return self.blocked_voltage_noise_v_per_sqrt_hz / self.loaded_responsivity_v_per_w

    @property
    def shot_noise_clearance_db(self) -> float:
        """Illuminated-to-blocked noise PSD clearance C = S_on - S_elec [dB]."""
        return float(self.illuminated_psd_dbm_per_hz - self.blocked_elec_psd_dbm_per_hz)

    @property
    def quantum_limit_penalty_db(self) -> float:
        """Input-referred penalty 10*log10(1 / eta_het) relative to ideal SSB heterodyne [dB]."""
        return float(10.0 * math.log10(1.0 / self.heterodyne_quantum_efficiency))


def bolometer_heterodyne_snr_linear(
    signal_power_w: ArrayLike,
    enbw_hz: float,
    params: ElectrothermalBolometerParams = ElectrothermalBolometerParams(),
) -> NDArray[np.float64]:
    """Return calibrated LO-on heterodyne SNR = eta_het * P_sig / (h * nu * B_ENBW)."""
    if params.lo_power_w <= 0.0:
        raise ValueError("Calibrated heterodyne SNR requires a positive lo_power_w.")
    if enbw_hz <= 0.0:
        raise ValueError("enbw_hz must be strictly positive.")
    p_sig = np.asarray(signal_power_w, dtype=np.float64)
    if np.any(p_sig < 0.0):
        raise ValueError("signal_power_w must be non-negative.")
    h_nu = photon_energy_j(params.wavelength_nm)
    return params.heterodyne_quantum_efficiency * p_sig / (h_nu * enbw_hz)
