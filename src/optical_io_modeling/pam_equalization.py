"""Gray-coded PAM4/PAM8 modulation, bandwidth-limited ISI channels, and MMSE FFE/DFE.

Implements symbol-spaced discrete pulse responses derived from continuous-time
1st-order RC and 4th-order Bessel-Thomson receiver front-end filters, Wiener-Hopf
MMSE FFE and FFE+DFE tap synthesis, vertical eye-opening metrics, and theoretical
plus empirical Gray-coded SER/BER evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal, special


def _validate_pam_order(pam_order: int) -> int:
    """Validate PAM order M = 2^k (e.g., 2, 4, 8, 16) and return k = log2(M)."""
    if pam_order < 2 or (pam_order & (pam_order - 1)) != 0:
        raise ValueError("pam_order must be a power of 2 >= 2 (e.g., 2, 4, 8).")
    return int(round(math.log2(pam_order)))


def pam_constellation(pam_order: int = 4) -> NDArray[np.float64]:
    """Return unit-average-energy PAM-M constellation levels ordered left to right.

    Levels are (2*m - (M - 1)) / sqrt((M^2 - 1) / 3) for m = 0, ..., M - 1,
    guaranteeing E[a_k^2] = 1 for equiprobable symbols.
    """
    _validate_pam_order(pam_order)
    raw = np.arange(-(pam_order - 1), pam_order, 2, dtype=np.float64)
    norm = math.sqrt((pam_order**2 - 1.0) / 3.0)
    return raw / norm


def gray_bit_table(pam_order: int = 4) -> NDArray[np.int8]:
    """Return Gray-coded bit patterns of shape (M, log2(M)) matching constellation order.

    Adjacent constellation levels differ in exactly one bit.
    """
    k = _validate_pam_order(pam_order)
    indices = np.arange(pam_order, dtype=np.int64)
    gray_codes = indices ^ (indices >> 1)
    bits = ((gray_codes[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.int8)
    return bits


def pam_gray_map(bits: ArrayLike, pam_order: int = 4) -> NDArray[np.float64]:
    """Map a 1-D binary array of length N * log2(M) to unit-energy Gray-coded PAM-M symbols."""
    k = _validate_pam_order(pam_order)
    b = np.asarray(bits, dtype=np.int8).ravel()
    if b.size == 0 or (b.size % k) != 0:
        raise ValueError(f"Number of input bits must be a positive multiple of {k}.")
    if np.any((b != 0) & (b != 1)):
        raise ValueError("Input bits must contain only 0 and 1.")

    b_mat = b.reshape(-1, k)
    powers = (1 << np.arange(k - 1, -1, -1, dtype=np.int64))
    gray_vals = (b_mat.astype(np.int64) @ powers)

    # Inverse Gray code: binary index = prefix XOR of gray_vals
    bin_idx = np.zeros_like(gray_vals)
    shift_val = gray_vals.copy()
    while np.any(shift_val > 0):
        bin_idx ^= shift_val
        shift_val >>= 1

    levels = pam_constellation(pam_order)
    return levels[bin_idx]


def pam_gray_demap(
    symbols: ArrayLike,
    pam_order: int = 4,
) -> tuple[NDArray[np.int8], NDArray[np.float64]]:
    """Hard-decision slice PAM-M symbols and return (decoded_bits, decided_symbols)."""
    _validate_pam_order(pam_order)
    y = np.asarray(symbols, dtype=np.float64).ravel()
    levels = pam_constellation(pam_order)
    thresholds = 0.5 * (levels[:-1] + levels[1:])
    idx = np.searchsorted(thresholds, y)
    decided = levels[idx]
    bit_table = gray_bit_table(pam_order)
    decoded_bits = bit_table[idx].ravel()
    return decoded_bits, decided


def theoretical_pam_ser(snr_linear: ArrayLike, pam_order: int = 4) -> NDArray[np.float64]:
    """Exact AWGN symbol error rate for unit-energy PAM-M at symbol SNR gamma_s."""
    _validate_pam_order(pam_order)
    snr = np.asarray(snr_linear, dtype=np.float64)
    if np.any(snr < 0.0):
        raise ValueError("snr_linear must be non-negative.")
    arg = np.sqrt(3.0 * snr / (2.0 * (pam_order**2 - 1.0)))
    return ((pam_order - 1.0) / pam_order) * special.erfc(arg)


def theoretical_pam_ber(snr_linear: ArrayLike, pam_order: int = 4) -> NDArray[np.float64]:
    """Gray-coded AWGN bit error rate approximation SER / log2(M) for PAM-M."""
    k = _validate_pam_order(pam_order)
    return theoretical_pam_ser(snr_linear, pam_order) / float(k)


def required_pam_snr_linear(
    target_ber: float,
    pam_order: int = 4,
) -> float:
    """Invert Gray-coded PAM-M BER formula analytically for required symbol SNR."""
    k = _validate_pam_order(pam_order)
    max_ber = (pam_order - 1.0) / (pam_order * float(k))
    if not (0.0 < target_ber < max_ber):
        raise ValueError(
            f"target_ber must lie in (0, {max_ber:.6f}) for PAM-{pam_order} Gray-coded BER."
        )
    target_ser = target_ber * k
    erfc_arg = target_ser * pam_order / (pam_order - 1.0)
    x = float(special.erfcinv(erfc_arg))
    return float((2.0 * (pam_order**2 - 1.0) / 3.0) * (x**2))


def continuous_step_response(
    t_ui: ArrayLike,
    bw_ratio: float,
    filter_type: Literal["rc", "bessel4"] = "bessel4",
) -> NDArray[np.float64]:
    """Evaluate unit step response s(t) of a receiver low-pass filter on time grid t_ui [UI].

    Args:
        t_ui: Time normalized to symbol period T_s (UI).
        bw_ratio: Receiver 3-dB bandwidth divided by symbol rate (f_3dB / R_s).
        filter_type: ``"rc"`` (1st-order RC) or ``"bessel4"`` (4th-order Bessel-Thomson).
    """
    if bw_ratio <= 0.0:
        raise ValueError("bw_ratio (f_3dB / R_s) must be strictly positive.")
    t = np.asarray(t_ui, dtype=np.float64)
    out = np.zeros_like(t, dtype=np.float64)
    pos = t > 0.0
    if not np.any(pos):
        return out

    w3db = 2.0 * math.pi * bw_ratio
    if filter_type == "rc":
        out[pos] = 1.0 - np.exp(-w3db * t[pos])
        return out

    if filter_type == "bessel4":
        # Exact closed-form analytical step response via partial-fraction expansion
        # of S(s) = H(s) / s. Evaluates accurately on any scalar, sparse, shifted, or
        # non-uniform time grid without scipy.signal.step's t[0]=0 shift pitfall.
        b, a = signal.bessel(4, w3db, btype="low", analog=True, norm="mag")
        a_step = np.convolve(a, [1.0, 0.0])
        residues, poles, _ = signal.residue(b, a_step)
        t_pos = t[pos]
        step_vals = np.sum(
            residues[:, None] * np.exp(poles[:, None] * t_pos[None, :]),
            axis=0,
        )
        out[pos] = np.real(step_vals)
        return out

    raise ValueError("filter_type must be 'rc' or 'bessel4'.")


def rectangular_pulse_response(
    bw_ratio: float,
    filter_type: Literal["rc", "bessel4"] = "bessel4",
    n_pre: int = 2,
    n_post: int = 10,
    sample_grid_per_ui: int = 64,
) -> tuple[NDArray[np.float64], int, float]:
    """Compute symbol-spaced discrete pulse response h[n] for a rectangular PAM pulse.

    Uses the exact identity h(t) = s(t) - s(t - 1 UI) sampled at the peak cursor phase t_peak,
    conserving DC gain sum(h) ~ 1 across the truncated window.

    Returns:
        Tuple ``(h, cursor_index, t_peak_ui)``.
    """
    if n_pre < 0 or n_post < 1:
        raise ValueError("n_pre must be >= 0 and n_post must be >= 1.")
    if sample_grid_per_ui < 8:
        raise ValueError("sample_grid_per_ui must be >= 8.")

    # Dynamically size search window so low-bandwidth Bessel/RC peaks are never clipped
    t_search_max = min(max(4.0, 1.0 / bw_ratio + 2.0), 64.0)
    n_grid = int(math.ceil(t_search_max * sample_grid_per_ui)) + 1
    t_fine = np.linspace(0.0, t_search_max, n_grid)
    p_fine = continuous_step_response(t_fine, bw_ratio, filter_type) - continuous_step_response(
        t_fine - 1.0, bw_ratio, filter_type
    )
    t_peak = float(t_fine[int(np.argmax(p_fine))])

    offsets = np.arange(-n_pre, n_post + 1, dtype=np.float64)
    t_samp = t_peak + offsets
    h = continuous_step_response(t_samp, bw_ratio, filter_type) - continuous_step_response(
        t_samp - 1.0, bw_ratio, filter_type
    )
    return h, n_pre, t_peak


@dataclass(frozen=True)
class EqualizerDesign:
    """Result of MMSE-FFE or MMSE-FFE+DFE tap synthesis."""

    ffe_taps: NDArray[np.float64]
    dfe_taps: NDArray[np.float64]
    combined_response: NDArray[np.float64]
    cursor_index: int
    unbiased_sinr_linear: float
    unbiased_sinr_db: float
    noise_enhancement_db: float
    pre_eq_eye_opening: float
    post_eq_eye_opening: float


def compute_worst_case_eye_opening(
    pulse_response: ArrayLike,
    cursor_index: int,
    pam_order: int = 4,
    cancelled_post_taps: int = 0,
) -> float:
    """Return worst-case vertical inner-eye opening normalized to ideal PAM spacing [0, 1].

    For PAM-M with normalized cursor c_0 = 1:
        EO = max(0, 1 - (M - 1) * sum_{j != cursor, j not cancelled} |c_j / c_0|)
    """
    _validate_pam_order(pam_order)
    h = np.asarray(pulse_response, dtype=np.float64).ravel()
    if not (0 <= cursor_index < h.size):
        raise ValueError("cursor_index out of bounds for pulse_response.")
    c0 = abs(float(h[cursor_index]))
    if c0 <= 1e-15:
        return 0.0

    isi_sum = 0.0
    for idx, val in enumerate(h):
        if idx == cursor_index:
            continue
        if cursor_index < idx <= cursor_index + cancelled_post_taps:
            continue
        isi_sum += abs(float(val)) / c0
    return float(max(0.0, 1.0 - (pam_order - 1.0) * isi_sum))


def _convolution_matrix(h: NDArray[np.float64], n_ffe: int) -> NDArray[np.float64]:
    """Build Toeplitz channel matrix H of shape (n_ffe, n_ffe + len(h) - 1)."""
    l_h = h.size
    n_cols = n_ffe + l_h - 1
    mat = np.zeros((n_ffe, n_cols), dtype=np.float64)
    for row in range(n_ffe):
        mat[row, row : row + l_h] = h
    return mat


def design_mmse_equalizer(
    channel_h: ArrayLike,
    snr_linear: float,
    n_ffe: int = 7,
    n_dfe: int = 0,
    pam_order: int = 4,
    cursor_delay: int | None = None,
) -> EqualizerDesign:
    """Design unity-cursor-normalized MMSE-FFE or MMSE-FFE+DFE equalizer.

    Args:
        channel_h: Symbol-spaced discrete channel pulse response h[n].
        snr_linear: Channel input symbol SNR = E[a_k^2] / sigma_n^2 (with E[a_k^2] = 1).
        n_ffe: Number of feedforward taps (>= 1).
        n_dfe: Number of post-cursor feedback taps (>= 0). ``0`` yields pure FFE.
        pam_order: PAM constellation order (used for worst-case vertical eye opening).
        cursor_delay: Optional decision delay index Delta. If None, searches over all
            valid delays to maximize unbiased post-EQ SINR.
    """
    _validate_pam_order(pam_order)
    h = np.asarray(channel_h, dtype=np.float64).ravel()
    if h.size == 0 or np.allclose(h, 0.0):
        raise ValueError("channel_h must be non-empty and non-zero.")
    if snr_linear <= 0.0:
        raise ValueError("snr_linear must be strictly positive.")
    if n_ffe < 1 or n_dfe < 0:
        raise ValueError("n_ffe must be >= 1 and n_dfe must be >= 0.")

    sigma_n2 = 1.0 / snr_linear
    h_mat = _convolution_matrix(h, n_ffe)
    n_cols = h_mat.shape[1]

    raw_cursor = int(np.argmax(np.abs(h)))
    pre_eye = compute_worst_case_eye_opening(h, raw_cursor, pam_order=pam_order)

    if cursor_delay is not None:
        if not (0 <= cursor_delay < n_cols):
            raise ValueError(f"cursor_delay must be in [0, {n_cols - 1}].")
        candidate_delays = [cursor_delay]
    else:
        candidate_delays = list(range(n_cols))

    best_design: EqualizerDesign | None = None
    best_sinr = -1.0

    for delay in candidate_delays:
        h_d = h_mat[:, delay]
        fb_start = delay + 1
        fb_end = min(n_cols, fb_start + n_dfe)

        keep_cols = [c for c in range(n_cols) if not (fb_start <= c < fb_end)]
        h_tilde = h_mat[:, keep_cols]

        r_yy = h_tilde @ h_tilde.T + sigma_n2 * np.eye(n_ffe)
        w_mmse = np.linalg.solve(r_yy, h_d)

        combined = h_mat.T @ w_mmse
        c0 = float(combined[delay])
        if abs(c0) <= 1e-12:
            continue

        # Normalize for unity main cursor (unbiased PAM slicer scaling)
        w_unbiased = w_mmse / c0
        combined_unbiased = combined / c0
        b_unbiased = np.zeros(n_dfe, dtype=np.float64)
        n_eff_fb = fb_end - fb_start
        if n_eff_fb > 0:
            b_unbiased[:n_eff_fb] = combined_unbiased[fb_start:fb_end]

        # Exact unbiased residual ISI + amplified noise variance
        residual_isi_power = 0.0
        for idx in range(n_cols):
            if idx == delay:
                continue
            if fb_start <= idx < fb_end:
                continue
            residual_isi_power += float(combined_unbiased[idx] ** 2)

        noise_var_out = sigma_n2 * float(np.dot(w_unbiased, w_unbiased))
        sinr_unbiased = 1.0 / (residual_isi_power + noise_var_out)

        if sinr_unbiased > best_sinr:
            best_sinr = sinr_unbiased
            post_eye = compute_worst_case_eye_opening(
                combined_unbiased,
                delay,
                pam_order=pam_order,
                cancelled_post_taps=n_eff_fb,
            )
            # Noise enhancement relative to matched-gain channel norm
            noise_enh = float(np.dot(w_unbiased, w_unbiased) * np.dot(h, h))
            best_design = EqualizerDesign(
                ffe_taps=w_unbiased,
                dfe_taps=b_unbiased,
                combined_response=combined_unbiased,
                cursor_index=delay,
                unbiased_sinr_linear=float(sinr_unbiased),
                unbiased_sinr_db=float(10.0 * math.log10(sinr_unbiased)),
                noise_enhancement_db=float(10.0 * math.log10(max(noise_enh, 1e-15))),
                pre_eq_eye_opening=pre_eye,
                post_eq_eye_opening=post_eye,
            )

    if best_design is None:
        raise RuntimeError("Failed to find a valid equalizer solution for channel_h.")
    return best_design


def apply_ffe_dfe(
    rx_samples: ArrayLike,
    ffe_taps: ArrayLike,
    dfe_taps: ArrayLike,
    pam_order: int = 4,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int8]]:
    """Run symbol-spaced FFE followed by real decision-feedback DFE slicing.

    Captures genuine DFE error propagation by feeding back hard-decided symbols.
    Returns ``(equalized_samples, decided_symbols, decoded_bits)``.
    """
    _validate_pam_order(pam_order)
    y = np.asarray(rx_samples, dtype=np.float64).ravel()
    w = np.asarray(ffe_taps, dtype=np.float64).ravel()
    b = np.asarray(dfe_taps, dtype=np.float64).ravel()

    # Causal FFE output: z[k] = sum_{m=0}^{N_f-1} w[m] * y[k - m]
    z_ffe = np.convolve(y, w, mode="full")[: y.size]

    levels = pam_constellation(pam_order)
    thresholds = 0.5 * (levels[:-1] + levels[1:])

    if b.size == 0 or np.allclose(b, 0.0):
        idx = np.searchsorted(thresholds, z_ffe)
        decided = levels[idx]
        bit_table = gray_bit_table(pam_order)
        return z_ffe, decided, bit_table[idx].ravel()

    n_samp = z_ffe.size
    n_b = b.size
    eq_out = np.empty(n_samp, dtype=np.float64)
    decided = np.zeros(n_samp, dtype=np.float64)
    dec_idx = np.empty(n_samp, dtype=np.int64)

    # Scalar feedback loop (fast for tens of thousands of symbols; exact DFE dynamics)
    b_list = b.tolist()
    t_list = thresholds.tolist()
    l_list = levels.tolist()
    m_minus_1 = pam_order - 1

    for k in range(n_samp):
        fb = 0.0
        max_j = n_b if k >= n_b else k
        for j in range(max_j):
            fb += b_list[j] * decided[k - 1 - j]
        val = float(z_ffe[k]) - fb
        eq_out[k] = val

        # Threshold slicer
        s_idx = 0
        while s_idx < m_minus_1 and val >= t_list[s_idx]:
            s_idx += 1
        dec_idx[k] = s_idx
        decided[k] = l_list[s_idx]

    bit_table = gray_bit_table(pam_order)
    decoded_bits = bit_table[dec_idx].ravel()
    return eq_out, decided, decoded_bits


def evaluate_equalized_link(
    channel_h: ArrayLike,
    snr_db: float,
    pam_order: int = 4,
    n_ffe: int = 7,
    n_dfe: int = 2,
    n_bits: int = 40_000,
    seed: int = 42,
    discard_edge_symbols: int = 32,
) -> dict[str, float]:
    """Compare unequalized vs FFE vs FFE+DFE on an ISI + AWGN channel.

    Returns empirical BER/SER, theoretical SINR-predicted BER, and eye openings.
    """
    k = _validate_pam_order(pam_order)
    if n_bits % k != 0 or n_bits < 1000:
        raise ValueError(f"n_bits must be >= 1000 and divisible by {k}.")
    if discard_edge_symbols < 0:
        raise ValueError("discard_edge_symbols must be non-negative.")
    h = np.asarray(channel_h, dtype=np.float64).ravel()
    snr_lin = 10.0 ** (snr_db / 10.0)
    sigma_n = math.sqrt(1.0 / snr_lin)

    rng = np.random.default_rng(seed)
    tx_bits = rng.integers(0, 2, size=n_bits, dtype=np.int8)
    tx_syms = pam_gray_map(tx_bits, pam_order=pam_order)
    n_syms = tx_syms.size

    rx_clean = np.convolve(tx_syms, h, mode="full")[:n_syms]
    rx_noisy = rx_clean + rng.normal(0.0, sigma_n, size=n_syms)

    # Unequalized baseline (simple scalar gain normalization at peak cursor)
    raw_cursor = int(np.argmax(np.abs(h)))
    c_raw = float(h[raw_cursor])
    raw_scaled = rx_noisy / c_raw
    raw_bits, raw_dec = pam_gray_demap(raw_scaled, pam_order=pam_order)

    def _aligned_rates(dec_syms: NDArray[np.float64], dec_bits: NDArray[np.int8], delay: int) -> tuple[float, float]:
        start_tx = discard_edge_symbols
        end_tx = n_syms - delay - discard_edge_symbols
        if end_tx <= start_tx:
            raise ValueError("n_bits too small relative to discard_edge_symbols and delay.")
        s_tx = tx_syms[start_tx:end_tx]
        s_rx = dec_syms[start_tx + delay : end_tx + delay]
        ser = float(np.mean(np.abs(s_rx - s_tx) > 1e-6))

        b_tx = tx_bits[start_tx * k : end_tx * k]
        b_rx = dec_bits[(start_tx + delay) * k : (end_tx + delay) * k]
        ber = float(np.mean(b_rx != b_tx))
        return ber, ser

    unequalized_ber, unequalized_ser = _aligned_rates(raw_dec, raw_bits, raw_cursor)

    # Pure MMSE-FFE
    ffe_design = design_mmse_equalizer(h, snr_lin, n_ffe=n_ffe, n_dfe=0, pam_order=pam_order)
    _, ffe_dec, ffe_bits = apply_ffe_dfe(rx_noisy, ffe_design.ffe_taps, np.array([]), pam_order=pam_order)
    ffe_ber, ffe_ser = _aligned_rates(ffe_dec, ffe_bits, ffe_design.cursor_index)

    # MMSE-FFE + DFE
    dfe_design = design_mmse_equalizer(h, snr_lin, n_ffe=n_ffe, n_dfe=n_dfe, pam_order=pam_order)
    _, dfe_dec, dfe_bits = apply_ffe_dfe(
        rx_noisy, dfe_design.ffe_taps, dfe_design.dfe_taps, pam_order=pam_order
    )
    dfe_ber, dfe_ser = _aligned_rates(dfe_dec, dfe_bits, dfe_design.cursor_index)

    return {
        "snr_db": float(snr_db),
        "pre_eq_eye_opening": dfe_design.pre_eq_eye_opening,
        "ffe_eye_opening": ffe_design.post_eq_eye_opening,
        "dfe_eye_opening": dfe_design.post_eq_eye_opening,
        "ffe_sinr_db": ffe_design.unbiased_sinr_db,
        "dfe_sinr_db": dfe_design.unbiased_sinr_db,
        "unequalized_ber": unequalized_ber,
        "unequalized_ser": unequalized_ser,
        "ffe_ber": ffe_ber,
        "ffe_ser": ffe_ser,
        "dfe_ber": dfe_ber,
        "dfe_ser": dfe_ser,
        "theoretical_ffe_ber": float(theoretical_pam_ber(ffe_design.unbiased_sinr_linear, pam_order)),
        "theoretical_dfe_ber": float(theoretical_pam_ber(dfe_design.unbiased_sinr_linear, pam_order)),
    }
