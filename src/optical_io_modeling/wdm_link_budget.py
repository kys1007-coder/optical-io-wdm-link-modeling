"""Multi-channel C-band WDM optical I/O link budget and throughput scaling models.

Connects 1550 nm coherent receiver sensitivity and PAM4/PAM8 equalization penalties
to end-to-end 8-16 channel WDM link budgets, gross/net throughput scaling (1-5 GBd
and modeled 50 GBd), and optical energy efficiency (aJ/bit, fJ/bit).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

from .coherent_receiver import (
    C_LIGHT,
    CoherentReceiverParams,
    optical_energy_per_bit,
    required_signal_power_w,
    watts_to_dbm,
)
from .pam_equalization import (
    design_mmse_equalizer,
    rectangular_pulse_response,
    required_pam_snr_linear,
)


def c_band_wdm_grid_nm(
    num_channels: int = 8,
    center_wavelength_nm: float = 1550.12,
    channel_spacing_ghz: float = 100.0,
) -> NDArray[np.float64]:
    """Return a symmetric C-band ITU-style frequency-uniform WDM wavelength grid [nm]."""
    if num_channels < 1:
        raise ValueError("num_channels must be >= 1.")
    if center_wavelength_nm <= 0.0 or channel_spacing_ghz <= 0.0:
        raise ValueError("center_wavelength_nm and channel_spacing_ghz must be positive.")

    f_center_hz = C_LIGHT / (center_wavelength_nm * 1e-9)
    offsets = np.arange(num_channels, dtype=np.float64) - 0.5 * (num_channels - 1)
    freqs_hz = f_center_hz + offsets * (channel_spacing_ghz * 1e9)
    if np.any(freqs_hz <= 0.0):
        raise ValueError("WDM grid exceeds physical frequency bounds.")
    wavelengths_nm = (C_LIGHT / freqs_hz) * 1e9
    return np.sort(wavelengths_nm)


@dataclass(frozen=True)
class WdmLinkBudgetParams:
    """System-level optical I/O WDM link budget parameters (all losses in dB >= 0)."""

    num_channels: int = 8
    baud_rate_gbd: float = 5.0
    pam_order: int = 4
    fec_overhead: float = 0.0584  # KP4 RS(544, 514) = 30/514 = 5.84%
    target_pre_fec_ber: float = 2.4e-4
    fiber_to_chip_coupling_loss_db: float = 1.5
    mux_demux_loss_db: float = 2.5
    waveguide_loss_db_per_cm: float = 0.5
    waveguide_length_cm: float = 1.0
    packaging_excess_loss_db: float = 1.0
    wdm_crosstalk_penalty_db: float = 0.3
    equalization_penalty_db: float = 1.0
    implementation_margin_db: float = 2.0
    tx_launch_power_dbm_per_ch: float = -10.0
    receiver: CoherentReceiverParams = CoherentReceiverParams()

    def __post_init__(self) -> None:
        if self.num_channels < 1:
            raise ValueError("num_channels must be >= 1.")
        if self.baud_rate_gbd <= 0.0:
            raise ValueError("baud_rate_gbd must be strictly positive.")
        if self.pam_order < 2 or (self.pam_order & (self.pam_order - 1)) != 0:
            raise ValueError("pam_order must be a power of 2 >= 2.")
        if self.fec_overhead < 0.0:
            raise ValueError("fec_overhead must be non-negative.")
        if not (0.0 < self.target_pre_fec_ber < 0.5):
            raise ValueError("target_pre_fec_ber must lie in (0, 0.5).")
        for name in (
            "fiber_to_chip_coupling_loss_db",
            "mux_demux_loss_db",
            "waveguide_loss_db_per_cm",
            "waveguide_length_cm",
            "packaging_excess_loss_db",
            "wdm_crosstalk_penalty_db",
            "equalization_penalty_db",
            "implementation_margin_db",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative.")

    @property
    def bits_per_symbol(self) -> int:
        return int(round(math.log2(self.pam_order)))

    @property
    def total_passive_optical_loss_db(self) -> float:
        """Sum of passive optical path insertion losses from Tx output to Rx input [dB]."""
        return (
            self.fiber_to_chip_coupling_loss_db
            + self.mux_demux_loss_db
            + self.waveguide_loss_db_per_cm * self.waveguide_length_cm
            + self.packaging_excess_loss_db
        )

    @property
    def total_snr_penalties_db(self) -> float:
        """Sum of link-level SNR penalties and implementation margin [dB]."""
        return (
            self.wdm_crosstalk_penalty_db
            + self.equalization_penalty_db
            + self.implementation_margin_db
        )


@dataclass(frozen=True)
class WdmLinkBudgetResult:
    """Computed throughput, power budget, and energy-efficiency metrics."""

    num_channels: int
    baud_rate_gbd: float
    pam_order: int
    per_lane_gross_gbps: float
    per_lane_net_gbps: float
    aggregate_gross_gbps: float
    aggregate_net_gbps: float
    ideal_required_snr_db: float
    effective_required_snr_db: float
    rx_sensitivity_w_per_ch: float
    rx_sensitivity_dbm_per_ch: float
    total_optical_loss_db: float
    required_tx_power_dbm_per_ch: float
    required_tx_power_mw_total: float
    link_margin_db: float
    rx_optical_energy_aj_per_bit: float
    rx_optical_energy_fj_per_bit: float
    rx_photons_per_bit: float
    tx_optical_energy_fj_per_bit: float


def compute_wdm_link_budget(params: WdmLinkBudgetParams) -> WdmLinkBudgetResult:
    """Evaluate a complete multi-channel WDM coherent optical I/O link budget."""
    bits_per_sym = params.bits_per_symbol
    per_lane_gross_gbps = params.baud_rate_gbd * bits_per_sym
    per_lane_net_gbps = per_lane_gross_gbps / (1.0 + params.fec_overhead)
    aggregate_gross_gbps = params.num_channels * per_lane_gross_gbps
    aggregate_net_gbps = params.num_channels * per_lane_net_gbps

    # Matched receiver detection bandwidth: B = R_s (heterodyne) or R_s / 2 (homodyne)
    symbol_rate_hz = params.baud_rate_gbd * 1e9
    rx_bw_hz = (
        symbol_rate_hz
        if params.receiver.detection_mode == "heterodyne"
        else 0.5 * symbol_rate_hz
    )

    ideal_snr_lin = required_pam_snr_linear(params.target_pre_fec_ber, params.pam_order)
    ideal_snr_db = 10.0 * math.log10(ideal_snr_lin)
    effective_snr_db = ideal_snr_db + params.total_snr_penalties_db
    effective_snr_lin = 10.0 ** (effective_snr_db / 10.0)

    rx_sens_w = required_signal_power_w(effective_snr_lin, rx_bw_hz, params.receiver)
    rx_sens_dbm = float(watts_to_dbm(rx_sens_w))

    total_loss_db = params.total_passive_optical_loss_db
    req_tx_dbm_per_ch = rx_sens_dbm + total_loss_db
    req_tx_w_per_ch = 1e-3 * (10.0 ** (req_tx_dbm_per_ch / 10.0))
    req_tx_mw_total = params.num_channels * req_tx_w_per_ch * 1e3
    link_margin_db = params.tx_launch_power_dbm_per_ch - req_tx_dbm_per_ch

    bit_rate_bps_per_ch = per_lane_gross_gbps * 1e9
    rx_eb = optical_energy_per_bit(
        rx_sens_w, bit_rate_bps_per_ch, wavelength_nm=params.receiver.wavelength_nm
    )
    tx_eb = optical_energy_per_bit(
        req_tx_w_per_ch, bit_rate_bps_per_ch, wavelength_nm=params.receiver.wavelength_nm
    )

    return WdmLinkBudgetResult(
        num_channels=params.num_channels,
        baud_rate_gbd=params.baud_rate_gbd,
        pam_order=params.pam_order,
        per_lane_gross_gbps=per_lane_gross_gbps,
        per_lane_net_gbps=per_lane_net_gbps,
        aggregate_gross_gbps=aggregate_gross_gbps,
        aggregate_net_gbps=aggregate_net_gbps,
        ideal_required_snr_db=ideal_snr_db,
        effective_required_snr_db=effective_snr_db,
        rx_sensitivity_w_per_ch=rx_sens_w,
        rx_sensitivity_dbm_per_ch=rx_sens_dbm,
        total_optical_loss_db=total_loss_db,
        required_tx_power_dbm_per_ch=req_tx_dbm_per_ch,
        required_tx_power_mw_total=req_tx_mw_total,
        link_margin_db=link_margin_db,
        rx_optical_energy_aj_per_bit=rx_eb["energy_aj_per_bit"],
        rx_optical_energy_fj_per_bit=rx_eb["energy_fj_per_bit"],
        rx_photons_per_bit=rx_eb["photons_per_bit"],
        tx_optical_energy_fj_per_bit=tx_eb["energy_fj_per_bit"],
    )


def solve_equalization_penalty_db(
    bw_ratio: float,
    target_ber: float = 2.4e-4,
    pam_order: int = 4,
    n_ffe: int = 9,
    n_dfe: int = 3,
    filter_type: Literal["rc", "bessel4"] = "bessel4",
) -> dict[str, float]:
    """Solve exact required input SNR and equalization penalty vs ideal AWGN channel.

    Finds the channel input SNR such that the unbiased post-equalizer SINR equals
    ``required_pam_snr_linear(target_ber, pam_order)``.
    """
    h, _, _ = rectangular_pulse_response(bw_ratio, filter_type=filter_type)
    target_sinr = required_pam_snr_linear(target_ber, pam_order)
    ideal_snr_db = 10.0 * math.log10(target_sinr)

    def _residual(snr_db: float) -> float:
        snr_lin = 10.0 ** (snr_db / 10.0)
        eq = design_mmse_equalizer(h, snr_lin, n_ffe=n_ffe, n_dfe=n_dfe, pam_order=pam_order)
        return eq.unbiased_sinr_db - ideal_snr_db

    low_db = ideal_snr_db - 2.0
    high_db = ideal_snr_db + 40.0
    if _residual(high_db) < 0.0:
        raise ValueError(
            f"Equalizer ({n_ffe} FFE, {n_dfe} DFE) cannot close channel at bw_ratio={bw_ratio}."
        )
    req_snr_db = float(optimize.brentq(_residual, low_db, high_db, xtol=1e-4))
    eq_final = design_mmse_equalizer(
        h, 10.0 ** (req_snr_db / 10.0), n_ffe=n_ffe, n_dfe=n_dfe, pam_order=pam_order
    )
    return {
        "bw_ratio": float(bw_ratio),
        "ideal_snr_db": ideal_snr_db,
        "required_input_snr_db": req_snr_db,
        "equalization_penalty_db": req_snr_db - ideal_snr_db,
        "pre_eq_eye_opening": eq_final.pre_eq_eye_opening,
        "post_eq_eye_opening": eq_final.post_eq_eye_opening,
    }


def sweep_high_baud_equalization_energy(
    bw_ratios: NDArray[np.float64] | list[float],
    baud_rate_gbd: float = 50.0,
    pam_order: int = 4,
    n_ffe: int = 9,
    n_dfe: int = 3,
    target_ber: float = 2.4e-4,
    receiver: CoherentReceiverParams | None = None,
    filter_type: Literal["rc", "bessel4"] = "bessel4",
) -> list[dict[str, float]]:
    """Sweep normalized receiver bandwidth f_3dB / R_s at high baud (e.g., 50 GBd PAM4).

    Maps equalizer penalty directly to received optical energy per bit [aJ/bit]
    under a coherent shot-noise-limited receiver model.
    """
    rx = (
        receiver
        if receiver is not None
        else CoherentReceiverParams(
            wavelength_nm=1550.0,
            quantum_efficiency=0.85,
            lo_power_w=50e-6,  # 50 uW LO keeps 50 GBd far below finite-LO saturation
            electrical_nep_w_per_sqrt_hz=1.051e-14,
            detection_mode="heterodyne",
        )
    )
    bits_per_sym = int(round(math.log2(pam_order)))
    bit_rate_bps = baud_rate_gbd * 1e9 * bits_per_sym
    bw_hz = baud_rate_gbd * 1e9 if rx.detection_mode == "heterodyne" else 0.5 * baud_rate_gbd * 1e9

    rows: list[dict[str, float]] = []
    for ratio in bw_ratios:
        eq_res = solve_equalization_penalty_db(
            float(ratio),
            target_ber=target_ber,
            pam_order=pam_order,
            n_ffe=n_ffe,
            n_dfe=n_dfe,
            filter_type=filter_type,
        )
        req_snr_lin = 10.0 ** (eq_res["required_input_snr_db"] / 10.0)
        p_rx_w = required_signal_power_w(req_snr_lin, bw_hz, rx)
        eb = optical_energy_per_bit(p_rx_w, bit_rate_bps, wavelength_nm=rx.wavelength_nm)
        rows.append(
            {
                **eq_res,
                "receiver_bw_ghz": float(ratio) * baud_rate_gbd,
                "rx_sensitivity_w": p_rx_w,
                "rx_sensitivity_dbm": float(watts_to_dbm(p_rx_w)),
                "rx_energy_aj_per_bit": eb["energy_aj_per_bit"],
                "rx_photons_per_bit": eb["photons_per_bit"],
            }
        )
    return rows
