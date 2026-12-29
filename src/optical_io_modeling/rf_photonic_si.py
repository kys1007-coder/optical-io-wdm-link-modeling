"""DC-35+ GHz RF-photonic signal integrity: CPW impedance, bias-tee S21, and crosstalk.

Implements:
1. Analytic 50 Ohm Coplanar Waveguide (CPW & conductor-backed CBCPW) characteristic
   impedance, effective permittivity, and conductor/dielectric attenuation via exact
   complete elliptic integrals (conformal-mapping formulation).
2. Broadband 5 MHz-25 GHz bias-tee 2-port ABCD/S-parameter model with a seeded
   240-trial Monte Carlo component-tolerance sweep (strictly passive).
3. Exact 4-port even/odd-mode coupled transmission-line NEXT and FEXT crosstalk
   across DC-40 GHz (strictly passive).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, special

C_LIGHT: float = 299_792_458.0  # m / s
MU_0: float = 4.0e-7 * math.pi  # H / m
NP_TO_DB: float = 20.0 / math.log(10.0)


@dataclass(frozen=True)
class SubstrateSpec:
    """RF dielectric substrate & metallization properties."""

    name: str
    eps_r: float
    tan_delta: float
    thickness_um: float
    metal_conductivity_s_per_m: float = 5.8e7  # Annealed copper
    metal_thickness_um: float = 18.0

    def __post_init__(self) -> None:
        if self.eps_r < 1.0:
            raise ValueError("eps_r must be >= 1.0.")
        if self.tan_delta < 0.0:
            raise ValueError("tan_delta must be non-negative.")
        if self.thickness_um <= 0.0 or self.metal_thickness_um <= 0.0:
            raise ValueError("thickness_um and metal_thickness_um must be positive.")
        if self.metal_conductivity_s_per_m <= 0.0:
            raise ValueError("metal_conductivity_s_per_m must be positive.")


RT5880_SUBSTRATE = SubstrateSpec(
    name="Rogers RT/duroid 5880 (10 mil)",
    eps_r=2.20,
    tan_delta=0.0009,
    thickness_um=254.0,
    metal_conductivity_s_per_m=5.8e7,
    metal_thickness_um=17.5,
)

HR_SILICON_SUBSTRATE = SubstrateSpec(
    name="High-Resistivity Silicon (525 um)",
    eps_r=11.7,
    tan_delta=0.0010,
    thickness_um=525.0,
    metal_conductivity_s_per_m=4.1e7,  # Evaporated/plated Au
    metal_thickness_um=1.0,
)


@dataclass(frozen=True)
class CpwResult:
    """Analytic CPW quasi-TEM electrical parameters."""

    signal_width_um: float
    slot_gap_um: float
    eps_eff: float
    z0_ohm: float
    phase_velocity_m_per_s: float
    conductor_backed: bool


def _elliptic_ratio(k: float) -> float:
    """Return K(k) / K(k') using scipy.special.ellipk(m = k^2)."""
    k_clamped = min(max(k, 1e-12), 1.0 - 1e-12)
    m = k_clamped * k_clamped
    return float(special.ellipk(m) / special.ellipk(1.0 - m))


def _sinh_ratio(a: float, b: float) -> float:
    """Overflow-safe exact computation of sinh(a) / sinh(b) for 0 < a < b."""
    # sinh(a)/sinh(b) = exp(a - b) * (1 - exp(-2a)) / (1 - exp(-2b))
    num = -math.expm1(-2.0 * a)
    den = -math.expm1(-2.0 * b)
    return math.exp(a - b) * (num / den)


def cpw_quasi_tem(
    signal_width_um: float,
    slot_gap_um: float,
    substrate: SubstrateSpec,
    conductor_backed: bool = False,
) -> CpwResult:
    """Compute quasi-TEM CPW or CBCPW characteristic impedance and eps_eff.

    Uses the standard Ghione-Naldi conformal-mapping complete-elliptic-integral
    formulation for a finite-thickness dielectric substrate.
    """
    if signal_width_um <= 0.0 or slot_gap_um <= 0.0:
        raise ValueError("signal_width_um and slot_gap_um must be strictly positive.")

    w = signal_width_um
    s = slot_gap_um
    h = substrate.thickness_um

    k0 = w / (w + 2.0 * s)
    ratio_k0 = _elliptic_ratio(k0)  # K(k0) / K(k0')

    if not conductor_backed:
        # Conventional ungrounded CPW on finite substrate thickness h
        a_arg = math.pi * w / (4.0 * h)
        b_arg = math.pi * (w + 2.0 * s) / (4.0 * h)
        k1 = _sinh_ratio(a_arg, b_arg)
        ratio_k1 = _elliptic_ratio(k1)
        q_fill = 0.5 * ratio_k1 / ratio_k0
        eps_eff = 1.0 + (substrate.eps_r - 1.0) * q_fill
        z0 = (30.0 * math.pi / math.sqrt(eps_eff)) / ratio_k0
    else:
        # Conductor-backed CPW (CBCPW) with bottom ground plane at distance h
        a_arg = math.pi * w / (4.0 * h)
        b_arg = math.pi * (w + 2.0 * s) / (4.0 * h)
        k3 = math.tanh(a_arg) / math.tanh(b_arg)
        ratio_k3 = _elliptic_ratio(k3)
        # Equivalent parallel capacitances: air upper half + dielectric bottom ground
        eps_eff = (ratio_k0 + substrate.eps_r * ratio_k3) / (ratio_k0 + ratio_k3)
        z0 = (60.0 * math.pi / math.sqrt(eps_eff)) / (ratio_k0 + ratio_k3)

    v_ph = C_LIGHT / math.sqrt(eps_eff)
    return CpwResult(
        signal_width_um=w,
        slot_gap_um=s,
        eps_eff=float(eps_eff),
        z0_ohm=float(z0),
        phase_velocity_m_per_s=float(v_ph),
        conductor_backed=conductor_backed,
    )


def solve_cpw_gap_for_z0(
    target_z0_ohm: float,
    signal_width_um: float,
    substrate: SubstrateSpec,
    conductor_backed: bool = False,
    gap_bounds_um: tuple[float, float] = (1.0, 5000.0),
) -> CpwResult:
    """Solve for slot gap s [um] that achieves ``target_z0_ohm`` at fixed width w."""
    if target_z0_ohm <= 0.0:
        raise ValueError("target_z0_ohm must be strictly positive.")

    lo, hi = gap_bounds_um
    f_lo = cpw_quasi_tem(signal_width_um, lo, substrate, conductor_backed).z0_ohm - target_z0_ohm
    f_hi = cpw_quasi_tem(signal_width_um, hi, substrate, conductor_backed).z0_ohm - target_z0_ohm
    if f_lo * f_hi > 0.0:
        raise ValueError(
            f"Target Z0={target_z0_ohm} Ohm not bracketed within gap_bounds_um={gap_bounds_um}."
        )
    s_opt = float(
        optimize.brentq(
            lambda s: cpw_quasi_tem(signal_width_um, s, substrate, conductor_backed).z0_ohm
            - target_z0_ohm,
            lo,
            hi,
            xtol=1e-6,
        )
    )
    return cpw_quasi_tem(signal_width_um, s_opt, substrate, conductor_backed)


def cpw_attenuation_db_per_cm(
    freqs_hz: ArrayLike,
    cpw: CpwResult,
    substrate: SubstrateSpec,
) -> dict[str, NDArray[np.float64]]:
    """Compute conductor, dielectric, and total CPW attenuation [dB/cm] vs frequency."""
    f = np.atleast_1d(np.asarray(freqs_hz, dtype=np.float64))
    if np.any(f < 0.0):
        raise ValueError("freqs_hz must be non-negative.")

    w_m = cpw.signal_width_um * 1e-6
    s_m = cpw.slot_gap_um * 1e-6
    t_m = substrate.metal_thickness_um * 1e-6
    a_m = 0.5 * w_m
    b_m = 0.5 * w_m + s_m
    k0 = a_m / b_m

    m0 = k0 * k0
    kk0 = float(special.ellipk(m0))
    kk0_p = float(special.ellipk(1.0 - m0))

    # Effective sheet resistance smoothly joining DC resistance and HF skin effect
    r_dc = 1.0 / (substrate.metal_conductivity_s_per_m * t_m)
    r_skin = np.sqrt(math.pi * f * MU_0 / substrate.metal_conductivity_s_per_m)
    r_eff = np.sqrt(r_dc**2 + r_skin**2)

    geom_a = math.pi + math.log(max(1.0, 8.0 * math.pi * a_m * (1.0 - k0) / (t_m * (1.0 + k0))))
    geom_b = math.pi + math.log(max(1.0, 8.0 * math.pi * b_m * (1.0 - k0) / (t_m * (1.0 + k0))))
    geom_factor = (geom_a / a_m + geom_b / b_m) / (480.0 * math.pi * kk0 * kk0_p * (1.0 - m0))
    alpha_c_np_per_m = r_eff * math.sqrt(cpw.eps_eff) * geom_factor

    if substrate.eps_r > 1.0:
        q_diel = (substrate.eps_r * (cpw.eps_eff - 1.0)) / (
            cpw.eps_eff * (substrate.eps_r - 1.0)
        )
    else:
        q_diel = 0.0
    alpha_d_np_per_m = (
        math.pi * f * math.sqrt(cpw.eps_eff) / C_LIGHT * q_diel * substrate.tan_delta
    )

    scale = NP_TO_DB / 100.0  # Np/m -> dB/cm
    alpha_c_db_cm = alpha_c_np_per_m * scale
    alpha_d_db_cm = alpha_d_np_per_m * scale
    return {
        "conductor_db_per_cm": alpha_c_db_cm,
        "dielectric_db_per_cm": alpha_d_db_cm,
        "total_db_per_cm": alpha_c_db_cm + alpha_d_db_cm,
    }


def _abcd_series(z: NDArray[np.complex128]) -> NDArray[np.complex128]:
    n = z.size
    m = np.zeros((n, 2, 2), dtype=np.complex128)
    m[:, 0, 0] = 1.0
    m[:, 0, 1] = z
    m[:, 1, 1] = 1.0
    return m


def _abcd_shunt(y: NDArray[np.complex128]) -> NDArray[np.complex128]:
    n = y.size
    m = np.zeros((n, 2, 2), dtype=np.complex128)
    m[:, 0, 0] = 1.0
    m[:, 1, 0] = y
    m[:, 1, 1] = 1.0
    return m


def _abcd_tline(
    z0: float | NDArray[np.float64],
    gamma: NDArray[np.complex128],
    length_m: float,
) -> NDArray[np.complex128]:
    gl = gamma * length_m
    ch = np.cosh(gl)
    sh = np.sinh(gl)
    n = gamma.size
    m = np.zeros((n, 2, 2), dtype=np.complex128)
    m[:, 0, 0] = ch
    m[:, 0, 1] = z0 * sh
    m[:, 1, 0] = sh / z0
    m[:, 1, 1] = ch
    return m


def _abcd_to_s2p_full(
    abcd: NDArray[np.complex128],
    z_ref: float = 50.0,
) -> tuple[
    NDArray[np.complex128],
    NDArray[np.complex128],
    NDArray[np.complex128],
    NDArray[np.complex128],
]:
    """Convert 2-port ABCD matrix stack (N, 2, 2) to (S11, S21, S12, S22)."""
    a = abcd[:, 0, 0]
    b = abcd[:, 0, 1]
    c = abcd[:, 1, 0]
    d = abcd[:, 1, 1]
    denom = a + b / z_ref + c * z_ref + d
    det = a * d - b * c
    s11 = (a + b / z_ref - c * z_ref - d) / denom
    s21 = 2.0 / denom
    s12 = 2.0 * det / denom
    s22 = (-a + b / z_ref - c * z_ref + d) / denom
    return s11, s21, s12, s22


def _abcd_to_s2p(
    abcd: NDArray[np.complex128],
    z_ref: float = 50.0,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Convert 2-port ABCD matrix stack (N, 2, 2) to (S11, S21) in z_ref Ohm system."""
    s11, s21, _, _ = _abcd_to_s2p_full(abcd, z_ref=z_ref)
    return s11, s21


@dataclass(frozen=True)
class BiasTeeParams:
    """Passive broadband RF-photonic bias-tee network parameters (5 MHz-25 GHz)."""

    z_ref_ohm: float = 50.0
    c_block_f: float = 470e-9
    c_block_esr_ohm: float = 0.06
    c_block_esl_h: float = 18e-12
    l_choke1_h: float = 0.8e-6
    c_choke1_par_f: float = 14e-15
    r_choke1_damp_ohm: float = 4500.0
    l_choke2_h: float = 15e-6
    c_choke2_par_f: float = 220e-15
    r_choke2_damp_ohm: float = 1200.0
    c_pad_f: float = 20e-15
    launch_length_mm: float = 4.0
    cpw_width_um: float = 500.0
    substrate: SubstrateSpec = RT5880_SUBSTRATE

    def __post_init__(self) -> None:
        for name in (
            "z_ref_ohm",
            "c_block_f",
            "l_choke1_h",
            "r_choke1_damp_ohm",
            "l_choke2_h",
            "r_choke2_damp_ohm",
            "cpw_width_um",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be strictly positive.")
        for name in (
            "c_block_esr_ohm",
            "c_block_esl_h",
            "c_choke1_par_f",
            "c_choke2_par_f",
            "c_pad_f",
            "launch_length_mm",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative.")


def bias_tee_s_parameters(
    freqs_hz: ArrayLike,
    params: BiasTeeParams = BiasTeeParams(),
    trace_z0_scale: float = 1.0,
    _precomputed_cpw: CpwResult | None = None,
) -> dict[str, NDArray[np.complex128] | NDArray[np.float64] | float]:
    """Compute strictly passive 2-port S-parameters of the broadband bias-tee network."""
    f = np.atleast_1d(np.asarray(freqs_hz, dtype=np.float64))
    if np.any(f <= 0.0):
        raise ValueError("freqs_hz must be strictly positive.")
    if trace_z0_scale <= 0.0:
        raise ValueError("trace_z0_scale must be strictly positive.")
    w = 2.0 * math.pi * f
    jw = 1j * w

    # Matched 50 Ohm CPW launch sections (split half on input, half on output)
    cpw = (
        _precomputed_cpw
        if _precomputed_cpw is not None
        else solve_cpw_gap_for_z0(
            params.z_ref_ohm, params.cpw_width_um, params.substrate, conductor_backed=True
        )
    )
    att = cpw_attenuation_db_per_cm(f, cpw, params.substrate)["total_db_per_cm"]
    alpha_np_m = att * (100.0 / NP_TO_DB)
    beta_rad_m = w / cpw.phase_velocity_m_per_s
    gamma = alpha_np_m + 1j * beta_rad_m
    z0_line = cpw.z0_ohm * trace_z0_scale
    half_len_m = 0.5 * params.launch_length_mm * 1e-3

    # Series DC-blocking capacitor branch
    z_cap = params.c_block_esr_ohm + jw * params.c_block_esl_h + 1.0 / (jw * params.c_block_f)

    # Shunt 2-stage damped RF choke branch (HF conical stage in series with LF choke)
    y_stage1 = 1.0 / (jw * params.l_choke1_h) + jw * params.c_choke1_par_f + 1.0 / params.r_choke1_damp_ohm
    y_stage2 = 1.0 / (jw * params.l_choke2_h) + jw * params.c_choke2_par_f + 1.0 / params.r_choke2_damp_ohm
    z_choke = (1.0 / y_stage1) + (1.0 / y_stage2)
    y_shunt = (1.0 / z_choke) + jw * params.c_pad_f

    m_in = _abcd_tline(z0_line, gamma, half_len_m)
    m_cap = _abcd_series(z_cap)
    m_choke = _abcd_shunt(y_shunt)
    m_out = _abcd_tline(z0_line, gamma, half_len_m)

    abcd = m_in @ m_cap @ m_choke @ m_out
    s11, s21, s12, s22 = _abcd_to_s2p_full(abcd, z_ref=params.z_ref_ohm)

    s21_mag = np.abs(s21)
    s11_mag = np.abs(s11)
    s12_mag = np.abs(s12)
    s22_mag = np.abs(s22)
    s_mat = np.zeros((f.size, 2, 2), dtype=np.complex128)
    s_mat[:, 0, 0] = s11
    s_mat[:, 0, 1] = s12
    s_mat[:, 1, 0] = s21
    s_mat[:, 1, 1] = s22
    svd_vals = np.linalg.svd(s_mat, compute_uv=False)
    max_sv_per_freq = svd_vals[:, 0]
    return {
        "freqs_hz": f,
        "s11": s11,
        "s21": s21,
        "s12": s12,
        "s22": s22,
        "s_matrix": s_mat,
        "s21_db": 20.0 * np.log10(np.maximum(s21_mag, 1e-15)),
        "s11_db": 20.0 * np.log10(np.maximum(s11_mag, 1e-15)),
        "s22_db": 20.0 * np.log10(np.maximum(s22_mag, 1e-15)),
        "insertion_loss_db": -20.0 * np.log10(np.maximum(s21_mag, 1e-15)),
        "passivity_sum": np.maximum(s11_mag**2 + s21_mag**2, s22_mag**2 + s12_mag**2),
        "passivity_sum_port1": s11_mag**2 + s21_mag**2,
        "passivity_sum_port2": s22_mag**2 + s12_mag**2,
        "singular_values_max": max_sv_per_freq,
        "max_singular_value": float(np.max(max_sv_per_freq)),
    }


def run_bias_tee_monte_carlo(
    freqs_hz: ArrayLike,
    nominal: BiasTeeParams = BiasTeeParams(),
    n_trials: int = 240,
    component_tol_sigma: float = 0.05,
    parasitic_tol_sigma: float = 0.08,
    z0_tol_sigma: float = 0.015,
    seed: int = 2026,
) -> dict[str, NDArray[np.float64] | float | int]:
    """Run a seeded Monte Carlo tolerance sweep across the broadband bias-tee passband."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1.")
    f = np.asarray(freqs_hz, dtype=np.float64)
    rng = np.random.default_rng(seed)

    cpw_nom = solve_cpw_gap_for_z0(
        nominal.z_ref_ohm, nominal.cpw_width_um, nominal.substrate, conductor_backed=True
    )
    nom_res = bias_tee_s_parameters(f, nominal, _precomputed_cpw=cpw_nom)
    il_matrix = np.empty((n_trials, f.size), dtype=np.float64)
    s11_matrix = np.empty((n_trials, f.size), dtype=np.float64)
    max_passivity = float(np.max(nom_res["passivity_sum"]))
    max_sv = float(nom_res["max_singular_value"])

    def _draw(sigma: float) -> float:
        return float(np.clip(1.0 + rng.normal(0.0, sigma), 0.65, 1.35))

    for trial in range(n_trials):
        perturbed = BiasTeeParams(
            z_ref_ohm=nominal.z_ref_ohm,
            c_block_f=nominal.c_block_f * _draw(component_tol_sigma),
            c_block_esr_ohm=nominal.c_block_esr_ohm * _draw(parasitic_tol_sigma),
            c_block_esl_h=nominal.c_block_esl_h * _draw(parasitic_tol_sigma),
            l_choke1_h=nominal.l_choke1_h * _draw(component_tol_sigma),
            c_choke1_par_f=nominal.c_choke1_par_f * _draw(parasitic_tol_sigma),
            r_choke1_damp_ohm=nominal.r_choke1_damp_ohm * _draw(component_tol_sigma),
            l_choke2_h=nominal.l_choke2_h * _draw(component_tol_sigma),
            c_choke2_par_f=nominal.c_choke2_par_f * _draw(parasitic_tol_sigma),
            r_choke2_damp_ohm=nominal.r_choke2_damp_ohm * _draw(component_tol_sigma),
            c_pad_f=nominal.c_pad_f * _draw(parasitic_tol_sigma),
            launch_length_mm=nominal.launch_length_mm,
            cpw_width_um=nominal.cpw_width_um,
            substrate=nominal.substrate,
        )
        z0_scale = _draw(z0_tol_sigma)
        res = bias_tee_s_parameters(
            f, perturbed, trace_z0_scale=z0_scale, _precomputed_cpw=cpw_nom
        )
        il_matrix[trial] = res["insertion_loss_db"]
        s11_matrix[trial] = np.maximum(res["s11_db"], res["s22_db"])
        max_passivity = max(max_passivity, float(np.max(res["passivity_sum"])))
        max_sv = max(max_sv, float(res["max_singular_value"]))

    trial_max_il = np.max(il_matrix, axis=1)
    pointwise_p95_il = np.percentile(il_matrix, 95, axis=0)
    worst_s11_db = float(np.max(s11_matrix))
    return {
        "freqs_hz": f,
        "n_trials": n_trials,
        "nominal_il_db": nom_res["insertion_loss_db"],
        "nominal_s11_db": nom_res["s11_db"],
        "il_trials_db": il_matrix,
        "p05_il_db": np.percentile(il_matrix, 5, axis=0),
        "p50_il_db": np.percentile(il_matrix, 50, axis=0),
        "p95_il_db": pointwise_p95_il,
        "worst_case_il_db": np.max(il_matrix, axis=0),
        "global_worst_il_db": float(np.max(trial_max_il)),
        "global_p95_il_db": float(np.percentile(trial_max_il, 95)),
        "max_pointwise_p95_il_db": float(np.max(pointwise_p95_il)),
        "worst_return_loss_db": -worst_s11_db,
        "worst_reflection_s11_db": worst_s11_db,
        "max_passivity_sum": max_passivity,
        "max_singular_value": max_sv,
    }


@dataclass(frozen=True)
class CoupledLineParams:
    """Symmetric 2-lane coupled transmission-line parameters for DC-40 GHz crosstalk.

    ``coupling_k`` and ``eps_eff_even / eps_eff_odd`` are parametric modal inputs
    (e.g., illustrative tight-pitch vs guard-grounded CPW couplings; physical package
    sign-off requires 2D/3D EM modal extraction). Setting ``logarithmic_dispersion=True``
    applies a first-order logarithmic effective-permittivity dispersion approximation
    anchored at 20 GHz with independently parameterized attenuation.
    """

    z0_ohm: float = 50.0
    coupling_k: float = 0.018  # Parametric (Z_0e - Z_0o) / (Z_0e + Z_0o)
    eps_eff_even: float = 2.02
    eps_eff_odd: float = 1.94
    coupled_length_mm: float = 6.0
    alpha_db_per_cm_at_20ghz: float = 0.25
    logarithmic_dispersion: bool = True
    effective_tan_delta: float = 0.0009

    def __post_init__(self) -> None:
        if self.z0_ohm <= 0.0:
            raise ValueError("z0_ohm must be strictly positive.")
        if not (0.0 <= self.coupling_k < 0.9):
            raise ValueError("coupling_k must lie in [0, 0.9).")
        if self.eps_eff_even < 1.0 or self.eps_eff_odd < 1.0:
            raise ValueError("eps_eff_even and eps_eff_odd must be >= 1.0.")
        if self.coupled_length_mm <= 0.0:
            raise ValueError("coupled_length_mm must be positive.")
        if self.alpha_db_per_cm_at_20ghz < 0.0:
            raise ValueError("alpha_db_per_cm_at_20ghz must be non-negative.")
        if self.effective_tan_delta < 0.0:
            raise ValueError("effective_tan_delta must be non-negative.")

    @property
    def z0_even_ohm(self) -> float:
        return self.z0_ohm * math.sqrt((1.0 + self.coupling_k) / (1.0 - self.coupling_k))

    @property
    def z0_odd_ohm(self) -> float:
        return self.z0_ohm * math.sqrt((1.0 - self.coupling_k) / (1.0 + self.coupling_k))


def coupled_line_crosstalk(
    freqs_hz: ArrayLike,
    params: CoupledLineParams = CoupledLineParams(),
) -> dict[str, NDArray[np.float64] | NDArray[np.complex128] | float]:
    """Compute exact 4-port coupled-line S-parameters (Thru, RL, NEXT, FEXT).

    Uses exact even/odd-mode 2-port ABCD superposition so that passivity
    (|S11|^2 + |S21|^2 + |S31|^2 + |S41|^2 <= 1 and sigma_max(S_4x4) <= 1) holds
    across DC-40+ GHz.
    """
    f = np.atleast_1d(np.asarray(freqs_hz, dtype=np.float64))
    if np.any(f < 0.0):
        raise ValueError("freqs_hz must be non-negative.")

    w = 2.0 * math.pi * f
    length_m = params.coupled_length_mm * 1e-3

    # Skin-effect + dielectric frequency scaling anchored at 20 GHz
    f_ref = 20e9
    alpha_db_cm = params.alpha_db_per_cm_at_20ghz * (
        0.65 * np.sqrt(f / f_ref) + 0.35 * (f / f_ref)
    )
    alpha_np_m = alpha_db_cm * (100.0 / NP_TO_DB)

    if params.logarithmic_dispersion and params.effective_tan_delta > 0.0:
        f_safe = np.maximum(f, 1.0e6)
        disp_scale = np.maximum(
            0.5,
            1.0 - (2.0 / math.pi) * params.effective_tan_delta * np.log(f_safe / f_ref),
        )
        eps_e_f = np.maximum(1.0, params.eps_eff_even * disp_scale)
        eps_o_f = np.maximum(1.0, params.eps_eff_odd * disp_scale)
    else:
        eps_e_f = np.full_like(f, params.eps_eff_even)
        eps_o_f = np.full_like(f, params.eps_eff_odd)

    beta_e = w * np.sqrt(eps_e_f) / C_LIGHT
    beta_o = w * np.sqrt(eps_o_f) / C_LIGHT
    gamma_e = alpha_np_m + 1j * beta_e
    gamma_o = alpha_np_m + 1j * beta_o

    abcd_e = _abcd_tline(params.z0_even_ohm, gamma_e, length_m)
    abcd_o = _abcd_tline(params.z0_odd_ohm, gamma_o, length_m)

    s11_e, s21_e = _abcd_to_s2p(abcd_e, z_ref=params.z0_ohm)
    s11_o, s21_o = _abcd_to_s2p(abcd_o, z_ref=params.z0_ohm)

    s11 = 0.5 * (s11_e + s11_o)
    s21 = 0.5 * (s21_e + s21_o)
    s31_next = 0.5 * (s11_e - s11_o)
    s41_fext = 0.5 * (s21_e - s21_o)

    # Full symmetric 4-port scattering matrix S (Ports 1->2 victim/aggressor, 3->4 coupled lane)
    s_mat = np.zeros((f.size, 4, 4), dtype=np.complex128)
    for p in range(4):
        s_mat[:, p, p] = s11
    s_mat[:, 0, 1] = s_mat[:, 1, 0] = s21
    s_mat[:, 2, 3] = s_mat[:, 3, 2] = s21
    s_mat[:, 0, 2] = s_mat[:, 2, 0] = s31_next
    s_mat[:, 1, 3] = s_mat[:, 3, 1] = s31_next
    s_mat[:, 0, 3] = s_mat[:, 3, 0] = s41_fext
    s_mat[:, 1, 2] = s_mat[:, 2, 1] = s41_fext
    svd_vals = np.linalg.svd(s_mat, compute_uv=False)
    max_sv_per_freq = svd_vals[:, 0]

    passivity_sum = np.abs(s11) ** 2 + np.abs(s21) ** 2 + np.abs(s31_next) ** 2 + np.abs(s41_fext) ** 2
    return {
        "freqs_hz": f,
        "s11": s11,
        "s21": s21,
        "next": s31_next,
        "fext": s41_fext,
        "s_matrix": s_mat,
        "thru_db": 20.0 * np.log10(np.maximum(np.abs(s21), 1e-15)),
        "next_db": 20.0 * np.log10(np.maximum(np.abs(s31_next), 1e-15)),
        "fext_db": 20.0 * np.log10(np.maximum(np.abs(s41_fext), 1e-15)),
        "passivity_sum": passivity_sum,
        "singular_values_max": max_sv_per_freq,
        "max_singular_value": float(np.max(max_sv_per_freq)),
    }
