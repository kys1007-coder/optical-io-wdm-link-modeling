"""Seeded Monte Carlo PAM4/PAM8 link simulator with closed-loop CDR and BER bounds.

Supports Mueller-Muller (baud-rate) and early-late (Gardner-style 2x) timing error
detectors driving a Type-II proportional-integral loop filter, plus exact
Clopper-Pearson and Wilson statistical BER confidence bounds.

Designed for lightweight default runs (n_bits=40_000 in <0.2 s) and CLI scaling
to n_bits=2_000_000+ on Linux/Slurm HPC clusters.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import signal, stats

from .pam_equalization import (
    continuous_step_response,
    gray_bit_table,
    pam_constellation,
    pam_gray_map,
)


def clopper_pearson_ber_bounds(
    n_errors: int,
    n_bits: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval for BER.

    For zero observed errors (n_errors == 0), lower bound is 0.0 and upper bound
    is 1 - (alpha / 2)^(1 / n_bits).
    """
    if n_bits < 1:
        raise ValueError("n_bits must be >= 1.")
    if not (0 <= n_errors <= n_bits):
        raise ValueError("n_errors must satisfy 0 <= n_errors <= n_bits.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie in (0, 1).")

    alpha = 1.0 - confidence
    lower = 0.0 if n_errors == 0 else float(stats.beta.ppf(alpha / 2.0, n_errors, n_bits - n_errors + 1))
    upper = 1.0 if n_errors == n_bits else float(stats.beta.ppf(1.0 - alpha / 2.0, n_errors + 1, n_bits - n_errors))
    return lower, upper


def wilson_ber_bounds(
    n_errors: int,
    n_bits: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Wilson score binomial confidence interval for BER."""
    if n_bits < 1:
        raise ValueError("n_bits must be >= 1.")
    if not (0 <= n_errors <= n_bits):
        raise ValueError("n_errors must satisfy 0 <= n_errors <= n_bits.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie in (0, 1).")

    z = float(stats.norm.ppf(1.0 - 0.5 * (1.0 - confidence)))
    p_hat = n_errors / float(n_bits)
    denom = 1.0 + (z * z) / n_bits
    center = (p_hat + (z * z) / (2.0 * n_bits)) / denom
    half_width = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * n_bits)) / n_bits)
    return max(0.0, center - half_width), min(1.0, center + half_width)


@dataclass(frozen=True)
class CdrSimulationConfig:
    """Configuration for a seeded closed-loop CDR + PAM-M Monte Carlo link run."""

    n_bits: int = 40_000
    pam_order: int = 4
    snr_db: float = 20.0
    bw_ratio: float = 0.60
    filter_type: Literal["rc", "bessel4"] = "bessel4"
    sps: int = 8
    ted_type: Literal["mueller_muller", "early_late"] = "mueller_muller"
    initial_phase_offset_ui: float = 0.18
    phase_step_ui: float = 0.0
    phase_step_fraction: float = 0.5
    kp: float = 0.015
    ki: float = 2.0e-4
    lock_settle_symbols: int = 1000
    noise_filter: Literal["rrc", "channel_matched"] = "rrc"
    seed: int = 2026
    confidence: float = 0.95

    def __post_init__(self) -> None:
        if self.pam_order < 2 or (self.pam_order & (self.pam_order - 1)) != 0:
            raise ValueError("pam_order must be a power of 2 >= 2.")
        k = int(round(math.log2(self.pam_order)))
        if self.n_bits < 4000 or (self.n_bits % k) != 0:
            raise ValueError(f"n_bits must be >= 4000 and divisible by {k}.")
        if self.sps < 4:
            raise ValueError("sps (samples per symbol) must be >= 4.")
        if self.bw_ratio <= 0.0:
            raise ValueError("bw_ratio must be strictly positive.")
        if self.ted_type not in ("mueller_muller", "early_late"):
            raise ValueError("ted_type must be 'mueller_muller' or 'early_late'.")
        if not (-0.45 <= self.initial_phase_offset_ui <= 0.45):
            raise ValueError("initial_phase_offset_ui must lie in [-0.45, 0.45].")
        if not (-0.45 <= self.phase_step_ui <= 0.45):
            raise ValueError("phase_step_ui must lie in [-0.45, 0.45].")
        if not (0.0 < self.phase_step_fraction < 1.0):
            raise ValueError("phase_step_fraction must lie in (0, 1).")
        if self.lock_settle_symbols < 0:
            raise ValueError("lock_settle_symbols must be non-negative.")
        if not (0.0 < self.confidence < 1.0):
            raise ValueError("confidence must lie in (0, 1).")
        if self.kp <= 0.0 or self.ki < 0.0:
            raise ValueError("kp must be positive and ki must be non-negative.")
        if self.noise_filter not in ("rrc", "channel_matched"):
            raise ValueError("noise_filter must be 'rrc' or 'channel_matched'.")


@dataclass(frozen=True)
class CdrSimulationResult:
    """Outputs of a closed-loop CDR + Monte Carlo BER simulation."""

    n_bits_evaluated: int
    n_bit_errors: int
    ber: float
    ser: float
    clopper_pearson_ci: tuple[float, float]
    wilson_ci: tuple[float, float]
    initial_phase_error_ui: float
    final_mean_phase_error_ui: float
    final_rms_jitter_ui: float
    phase_trace_ui: NDArray[np.float64]
    target_phase_trace_ui: NDArray[np.float64]


def _oversampled_pulse_kernel(
    bw_ratio: float,
    sps: int,
    filter_type: Literal["rc", "bessel4"],
    span_symbols: int = 10,
) -> tuple[NDArray[np.float64], float]:
    """Return oversampled rectangular pulse response and its geometric eye-center index.

    Defines the nominal sampling reference as the midpoint between rising and falling
    50% crossings (which coincides with the peak for symmetric pulses and eliminates
    systematic skew on flat-top causal Bessel/RC pulses).
    """
    t_ui = np.arange(span_symbols * sps, dtype=np.float64) / float(sps)
    p = continuous_step_response(t_ui, bw_ratio, filter_type) - continuous_step_response(
        t_ui - 1.0, bw_ratio, filter_type
    )
    peak_i = int(np.argmax(p))
    peak_val = float(p[peak_i])
    if peak_val <= 1e-12:
        raise RuntimeError("Pulse kernel peak is near zero.")

    p_norm = p / peak_val
    # Interpolate rising and falling 50% crossings around the main lobe
    rise_pos = float(peak_i)
    for i in range(peak_i, 0, -1):
        if p_norm[i - 1] <= 0.5 <= p_norm[i]:
            frac = (0.5 - p_norm[i - 1]) / max(p_norm[i] - p_norm[i - 1], 1e-12)
            rise_pos = (i - 1) + frac
            break

    fall_pos = float(peak_i)
    for i in range(peak_i, p_norm.size - 1):
        if p_norm[i] >= 0.5 >= p_norm[i + 1]:
            frac = (p_norm[i] - 0.5) / max(p_norm[i] - p_norm[i + 1], 1e-12)
            fall_pos = i + frac
            break

    center_idx = 0.5 * (rise_pos + fall_pos)
    center_val = _interp_sample(p, center_idx)
    return p / max(center_val, 1e-12), center_idx


def _rrc_noise_kernel(
    sps: int,
    rolloff: float = 0.35,
    half_span_symbols: int = 4,
) -> NDArray[np.float64]:
    """Return a unit-L2-norm Root-Raised-Cosine noise-shaping kernel.

    Filtering oversampled white Gaussian noise with this kernel satisfies:
      1. Raised-cosine autocorrelation vanishes at nonzero integer symbol spacings
         (k * sps) up to finite-window truncation, keeping integer-tick samples uncorrelated.
      2. Adjacent oversampled ticks have lag-1 correlation rho_1 (~0.9728 at sps=8,
         beta=0.35, half_span_symbols=4), so fractional linear interpolation yields
         phase-dependent variance sigma_n^2 * [1 - 2*u*(1 - u)*(1 - rho_1)]
         (~1.36% maximum variance dip at u = 0.5).
    """
    half = half_span_symbols * sps
    t = np.arange(-half, half + 1, dtype=np.float64) / float(sps)
    beta = rolloff
    g = np.empty_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            g[i] = 1.0 - beta + 4.0 * beta / math.pi
        elif abs(abs(ti) - 1.0 / (4.0 * beta)) < 1e-12:
            g[i] = (beta / math.sqrt(2.0)) * (
                (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * beta))
                + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * beta))
            )
        else:
            num = math.sin(math.pi * ti * (1.0 - beta)) + 4.0 * beta * ti * math.cos(
                math.pi * ti * (1.0 + beta)
            )
            den = math.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            g[i] = num / den
    return g / math.sqrt(float(np.sum(g * g)))


def _interp_sample(wave: NDArray[np.float64], pos: float) -> float:
    """Fast linear interpolation on an oversampled waveform array."""
    n = wave.size
    if pos <= 0.0:
        return float(wave[0])
    if pos >= n - 1:
        return float(wave[n - 1])
    i0 = int(pos)
    frac = pos - i0
    return float(wave[i0] + frac * (wave[i0 + 1] - wave[i0]))


def run_cdr_monte_carlo(config: CdrSimulationConfig) -> CdrSimulationResult:
    """Run a seeded PAM4/PAM8 Monte Carlo link simulation with closed-loop CDR."""
    k_bits = int(round(math.log2(config.pam_order)))
    rng = np.random.default_rng(config.seed)

    tx_bits = rng.integers(0, 2, size=config.n_bits, dtype=np.int8)
    tx_syms = pam_gray_map(tx_bits, pam_order=config.pam_order)
    n_syms = tx_syms.size

    if config.lock_settle_symbols >= n_syms - 200:
        raise ValueError("lock_settle_symbols is too large for n_bits.")

    # Generate oversampled continuous-like waveform via pulse shaping
    kernel, peak_offset = _oversampled_pulse_kernel(
        config.bw_ratio, config.sps, config.filter_type
    )
    up = np.zeros(n_syms * config.sps, dtype=np.float64)
    up[:: config.sps] = tx_syms
    rx_clean = np.convolve(up, kernel, mode="full")[: up.size + int(peak_offset) + config.sps]

    # Add bandlimited AWGN scaled to symbol-spaced variance 1 / snr_linear
    snr_lin = 10.0 ** (config.snr_db / 10.0)
    sigma_n = math.sqrt(1.0 / snr_lin)
    if config.noise_filter == "rrc":
        noise_kernel = _rrc_noise_kernel(config.sps)
    else:
        noise_kernel = kernel / math.sqrt(float(np.sum(kernel * kernel)))
    raw_noise = rng.normal(0.0, sigma_n, size=rx_clean.size + noise_kernel.size - 1)
    rx_noise = signal.oaconvolve(raw_noise, noise_kernel, mode="valid")
    rx_wave = rx_clean + rx_noise

    # Ideal target sampling phase trajectory (initial offset + optional mid-run step)
    step_sym = int(config.phase_step_fraction * n_syms)
    target_phase_ui = np.zeros(n_syms, dtype=np.float64)
    if config.phase_step_ui != 0.0:
        target_phase_ui[step_sym:] = config.phase_step_ui

    levels = pam_constellation(config.pam_order).tolist()
    thresholds = (0.5 * (pam_constellation(config.pam_order)[:-1] + pam_constellation(config.pam_order)[1:])).tolist()
    m_minus_1 = config.pam_order - 1

    # Closed-loop CDR state: tau_est tracks the true channel phase offset
    tau_est = -config.initial_phase_offset_ui  # initial residual error = tau_est - target = -init
    integrator = 0.0
    sps_f = float(config.sps)
    kp = config.kp
    ki = config.ki
    use_mm = config.ted_type == "mueller_muller"

    decided_idx = np.empty(n_syms, dtype=np.int64)
    phase_trace_ui = np.empty(n_syms, dtype=np.float64)

    prev_y = 0.0
    prev_a = 0.0
    wave_len = rx_wave.size

    for sym_i in range(n_syms):
        true_shift_ui = float(target_phase_ui[sym_i])
        phase_err_ui = tau_est - true_shift_ui
        phase_trace_ui[sym_i] = tau_est

        # Physical sample position: nominal eye peak + (true channel shift - recovered clock)
        # Wait: when clock samples at tau_est relative to true_shift_ui, sampling error is (tau_est - true_shift_ui)
        pos = sym_i * sps_f + peak_offset + phase_err_ui * sps_f
        if pos < 0.0:
            pos = 0.0
        elif pos > wave_len - 2.0:
            pos = wave_len - 2.0
        y_k = _interp_sample(rx_wave, pos)

        # Hard PAM slicer
        s_idx = 0
        while s_idx < m_minus_1 and y_k >= thresholds[s_idx]:
            s_idx += 1
        a_k = levels[s_idx]
        decided_idx[sym_i] = s_idx

        if sym_i > 0:
            if use_mm:
                # Mueller-Muller TED: E[a_{k-1} y_k - a_k y_{k-1}] = h(T + err) - h(-T + err)
                # Negative when sampling late (err > 0), so tau_est += loop_out is negative feedback.
                ted_err = prev_a * y_k - a_k * prev_y
                integrator = min(max(integrator + ki * ted_err, -0.25), 0.25)
                u_k = kp * ted_err + integrator
                tau_est += u_k
            else:
                # Decision-directed Early-Late (Gardner-style) TED at midpoint (k - 1/2)
                mid_pos = pos - 0.5 * sps_f
                y_mid = _interp_sample(rx_wave, mid_pos)
                # Positive when sampling late (err > 0) on transitions, so tau_est -= loop_out.
                ted_err = y_mid * (a_k - prev_a)
                integrator = min(max(integrator + ki * ted_err, -0.25), 0.25)
                u_k = kp * ted_err + integrator
                tau_est -= u_k

            # Bound recovered phase within +/- 1.0 UI to prevent runaway cycle slips
            if tau_est > 1.0:
                tau_est = 1.0
            elif tau_est < -1.0:
                tau_est = -1.0

        prev_y = y_k
        prev_a = a_k

    # Evaluate BER & SER strictly after lock settling (and excluding final 8 guard symbols)
    eval_start = config.lock_settle_symbols
    eval_end = n_syms - 8
    bit_table = gray_bit_table(config.pam_order)
    rx_bits = bit_table[decided_idx].ravel()

    tx_bits_eval = tx_bits[eval_start * k_bits : eval_end * k_bits]
    rx_bits_eval = rx_bits[eval_start * k_bits : eval_end * k_bits]
    n_bits_eval = int(tx_bits_eval.size)
    n_bit_errors = int(np.sum(tx_bits_eval != rx_bits_eval))
    ber = n_bit_errors / float(n_bits_eval)

    levels_arr = pam_constellation(config.pam_order)
    decided_syms = levels_arr[decided_idx]
    ser = float(np.mean(np.abs(decided_syms[eval_start:eval_end] - tx_syms[eval_start:eval_end]) > 1e-6))

    # Measure steady-state phase error over final 20% of symbols
    tail_start = int(0.8 * n_syms)
    tail_err = phase_trace_ui[tail_start:] - target_phase_ui[tail_start:]
    final_mean_err = float(np.mean(tail_err))
    final_rms_jitter = float(np.std(tail_err))

    return CdrSimulationResult(
        n_bits_evaluated=n_bits_eval,
        n_bit_errors=n_bit_errors,
        ber=ber,
        ser=ser,
        clopper_pearson_ci=clopper_pearson_ber_bounds(n_bit_errors, n_bits_eval, config.confidence),
        wilson_ci=wilson_ber_bounds(n_bit_errors, n_bits_eval, config.confidence),
        initial_phase_error_ui=-config.initial_phase_offset_ui,
        final_mean_phase_error_ui=final_mean_err,
        final_rms_jitter_ui=final_rms_jitter,
        phase_trace_ui=phase_trace_ui,
        target_phase_trace_ui=target_phase_ui,
    )
