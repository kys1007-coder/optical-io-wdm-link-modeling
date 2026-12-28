# Physics Formulations, Conservation Checks, and Modeling Scope

This document summarizes the governing analytical equations, symbol conventions, conservation and passivity checks, and explicit modeling boundaries implemented across `optical_io_modeling`.

> **Modeling Scope Note:** All modules in this repository implement analytical and numerical device-to-link models. No unpublished experimental datasets, foundry PDKs, or proprietary hardware deliverables are included.

---

## 1. Symbols and SI Units

| Symbol | Quantity | SI Unit |
| :--- | :--- | :--- |
| $h$ | Planck constant ($6.62607015 \times 10^{-34}$) | $\text{J}\cdot\text{s}$ |
| $c$ | Speed of light in vacuum ($299\,792\,458$) | $\text{m/s}$ |
| $q$ | Elementary charge ($1.602176634 \times 10^{-19}$) | $\text{C}$ |
| $\lambda$ | Optical carrier wavelength (default $1550\text{ nm}$) | $\text{m}$ |
| $\eta$ | Effective optical-to-electrical quantum efficiency | dimensionless |
| $\mathcal{R}$ | Detector responsivity, $\eta q \lambda / (h c)$ | $\text{A/W}$ |
| $P_{\text{LO}}, P_S$ | Local-oscillator and received optical signal powers | $\text{W}$ |
| $S_{i,\text{shot}}, S_{i,\text{elec}}$ | One-sided shot and electrical noise current PSDs | $\text{A}^2/\text{Hz}$ |
| $B$ | Receiver noise-equivalent detection bandwidth | $\text{Hz}$ |
| $R_s, R_b$ | Symbol rate (baud) and gross bit rate | $\text{Bd}, \text{bit/s}$ |
| $E_b$ | Optical energy per bit ($P_S / R_b$) | $\text{J/bit}$ ($\text{aJ/bit}, \text{fJ/bit}$) |
| $w, s, h_{\text{sub}}$ | CPW center-strip width, slot gap, and substrate thickness | $\text{m}$ ($\mu\text{m}$) |
| $\varepsilon_r, \varepsilon_{\text{eff}}, \tan\delta$ | Relative permittivity, quasi-TEM effective permittivity, loss tangent | dimensionless |
| $Z_0, Z_{0e}, Z_{0o}$ | Characteristic, even-mode, and odd-mode impedances | $\Omega$ |

---

## 2. Shot-Noise-Limited 1550 nm Coherent Receiver (`coherent_receiver.py`)

For a coherent receiver with effective quantum efficiency $\eta$, responsivity $\mathcal{R} = \eta q / (h\nu)$, shot-noise excess factor $F \ge 1$, and equivalent optical input electrical noise floor $\mathrm{NEP}_{\text{elec}}$ ($S_{i,\text{elec}} = (\mathcal{R}\,\mathrm{NEP}_{\text{elec}})^2$):

1. **One-sided shot-noise current PSD:**
   $$S_{i,\text{shot}}(P_{\text{opt}}) = 2 q F \mathcal{R} P_{\text{opt}}$$

2. **Shot-noise clearance above the electrical noise floor (dB):**
   $$\mathrm{SNC}_{\text{dB}}(P_{\text{LO}}) = 10 \log_{10}\!\left(\frac{S_{i,\text{shot}}(P_{\text{LO}}) + S_{i,\text{elec}}}{S_{i,\text{elec}}}\right)$$
   This approaches $0\text{ dB}$ smoothly as $P_{\text{LO}} \to 0$ and reduces to $10\log_{10}(S_{i,\text{shot}} / S_{i,\text{elec}})$ when LO shot noise dominates.

3. **Electrical coherent SNR over detection bandwidth $B$:**
   $$\mathrm{SNR} = \frac{\kappa\,\mathcal{R}^2 P_{\text{LO}} P_S}{\left[2 q F \mathcal{R}(P_{\text{LO}} + P_S) + S_{i,\text{elec}}\right] B}$$
   where $\kappa = 2$ for heterodyne IF detection and $\kappa = 4$ for phase-locked single-quadrature homodyne detection.

4. **Exact shot-noise-limited asymptote ($P_{\text{LO}} \gg P_S$, $S_{i,\text{shot}} \gg S_{i,\text{elec}}$, $F = 1$):**
   $$\mathrm{SNR}_{\text{het}} \to \frac{\eta P_S}{h\nu B}, \qquad \mathrm{SNR}_{\text{hom}} \to \frac{2\eta P_S}{h\nu B}$$
   yielding an exact $+10.0\text{ dB/decade}$ linear SNR scaling with optical signal power $P_S$.

5. **Optical energy per bit:**
   $$E_b = \frac{P_S}{R_b} \quad [\text{J/bit}], \qquad N_{\text{ph/bit}} = \frac{E_b}{h\nu}$$

---

## 3. PAM-$M$ Equalization and Bandwidth-Limited Channels (`pam_equalization.py`)

### Constellation & Gray Mapping
Equiprobable PAM-$M$ levels ($M = 2^k$) are normalized to unit average symbol energy $\mathbb{E}[a_k^2] = 1$:
$$a_m = \frac{2m - (M - 1)}{\sqrt{(M^2 - 1)/3}}, \qquad m \in \{0, 1, \dots, M-1\}$$
Gray-coded bit assignments satisfy a Hamming distance of exactly $1$ between every adjacent pair of constellation levels. In AWGN at symbol SNR $\gamma_s$,
$$\mathrm{SER}_M(\gamma_s) = \frac{M - 1}{M}\,\operatorname{erfc}\!\left(\sqrt{\frac{3\gamma_s}{2(M^2 - 1)}}\right), \qquad \mathrm{BER}_M(\gamma_s) \approx \frac{\mathrm{SER}_M(\gamma_s)}{\log_2 M}$$

### Pulse Response & DC Conservation
For a rectangular NRZ/PAM transmit pulse filtered by a continuous-time 1st-order RC or 4th-order Bessel-Thomson low-pass channel with normalized 3-dB bandwidth $\beta = f_{3\text{dB}} / R_s$, the exact analytical unit step response $s(t)$ is evaluated in closed form (exponential for RC; partial-fraction expansion of $H(s)/s$ for 4th-order Bessel) so arbitrary shifted or non-uniform sampling times are exact to machine precision:
$$h[n] = s(t_{\text{peak}} + n T_s) - s(t_{\text{peak}} + (n - 1) T_s)$$
which conserves unity DC gain $\sum_n h[n] = 1$ (up to truncation beyond the window). Additive receiver noise is modeled as symbol-spaced white Gaussian noise (appropriate for transmitter/channel bandwidth limitation prior to the receiver noise reference).

### MMSE-FFE and MMSE-DFE Tap Synthesis
Let $\mathbf{H} \in \mathbb{R}^{N_f \times (N_f + L_h - 1)}$ be the Toeplitz convolution matrix of $\mathbf{h}$, $\Delta$ the cursor decision delay, $\mathbf{h}_\Delta = \mathbf{H}\mathbf{e}_\Delta$, and $\sigma_n^2 = 1 / \gamma_{\text{in}}$ the additive noise variance. For $N_b$ feedback taps cancelling post-cursor columns $\mathbf{H}_{\text{fb}} = \mathbf{H}[:, \Delta+1:\Delta+1+N_b]$, let $\tilde{\mathbf{H}}$ denote $\mathbf{H}$ with those $N_b$ columns removed. Minimizing $\mathbb{E}[(a_{k-\Delta} - (\mathbf{w}^T\mathbf{y}_k - \mathbf{b}^T\mathbf{a}_{\text{fb}}))^2]$ yields:
$$\mathbf{w}^* = \left(\tilde{\mathbf{H}}\tilde{\mathbf{H}}^T + \sigma_n^2 \mathbf{I}_{N_f}\right)^{-1}\mathbf{h}_\Delta, \qquad \mathbf{b}^* = \mathbf{H}_{\text{fb}}^T \mathbf{w}^*$$
Scaling both filters by the main cursor $c_\Delta = (\mathbf{H}^T \mathbf{w}^*)_\Delta$ yields the unbiased PAM slicer filters $(\tilde{\mathbf{w}}, \tilde{\mathbf{b}})$ with unbiased post-equalizer SINR:
$$\mathrm{SINR}_{\text{unbiased}} = \frac{1}{\sum_{j \notin \{\Delta\} \cup \mathcal{F}} \tilde{c}_j^2 + \sigma_n^2 \|\tilde{\mathbf{w}}\|^2}$$
Time-domain evaluation (`apply_ffe_dfe`) feeds back hard-decided symbols $\hat{a}_{k-j}$, capturing realistic DFE error propagation on severely band-limited channels.

---

## 4. Multi-Channel WDM Link Budget (`wdm_link_budget.py`)

For $N_{\text{ch}}$ C-band channels at symbol rate $R_s$, PAM order $M$, and FEC overhead $\mathrm{OH}_{\text{FEC}}$ (e.g., $5.84\%$ for KP4 RS(544, 514)):
$$R_{\text{gross,agg}} = N_{\text{ch}} \cdot R_s \cdot \log_2 M, \qquad R_{\text{net,agg}} = \frac{R_{\text{gross,agg}}}{1 + \mathrm{OH}_{\text{FEC}}}$$
Required transmitter optical launch power per channel is computed from the coherent receiver sensitivity plus passive optical path losses (fiber-to-chip coupling, Mux/Demux, waveguide propagation, and packaging excess loss) and SNR penalties (equalization penalty, WDM crosstalk, and implementation margin).

---

## 5. Closed-Loop CDR and Statistical BER Confidence Bounds (`cdr_monte_carlo.py`)

Two timing-error detectors (TEDs) drive a Type-II proportional-integral (PI) loop filter ($\tau_{k+1} = \tau_k \pm (K_p e_k + v_k)$, $v_{k+1} = v_k + K_i e_k$) with integrator anti-windup:
- **Mueller–Müller (baud-rate):** $e_k = \hat{a}_{k-1} y_k - \hat{a}_k y_{k-1}$, whose expectation $h(T + \Delta\tau) - h(-T + \Delta\tau)$ crosses zero at the balanced pre/post-cursor lock point.
- **Decision-directed Early–Late ($2\times$ oversampled):** $e_k = y_{k - 1/2}(\hat{a}_k - \hat{a}_{k-1})$, locking to the geometric eye center midway between symbol transitions.

To avoid artificial variance reduction when linearly interpolating oversampled noise at fractional phases, the oversampled noise waveform is shaped with a unit-$L_2$-norm Root-Raised-Cosine ($\beta = 0.35$) kernel whose raised-cosine autocorrelation vanishes at all nonzero integer symbol spacings ($k \cdot \text{sps}$), preserving exact symbol-spaced AWGN whiteness and variance $\sigma_n^2 = 1/\gamma_s$. Observed bit errors $k$ over $N$ post-lock bits are bounded via exact two-sided Clopper–Pearson Beta quantiles and Wilson score intervals.

---

## 6. DC–35+ GHz RF-Photonic Signal Integrity (`rf_photonic_si.py`)

1. **Quasi-TEM CPW & Conductor-Backed CPW:** Characteristic impedance $Z_0$ and effective permittivity $\varepsilon_{\text{eff}}$ are computed via complete elliptic integrals $K(k)/K(k')$ (conformal-mapping formulation) on finite-thickness dielectric substrates (RT5880 and high-resistivity Si). Conductor skin-effect attenuation ($\propto \sqrt{f}$ at high frequency) and dielectric loss ($\propto f \tan\delta$) are evaluated analytically.
2. **Broadband Bias-Tee 2-Port ABCD Cascade:** Series DC-blocking capacitor ($C, \text{ESR}, \text{ESL}$), 2-stage damped shunt RF choke, launch pad capacitance, and finite-length lossy 50 $\Omega$ CPW access lines are cascaded via $2\times 2$ ABCD matrices and converted to full 2-port $(S_{11}, S_{21}, S_{12}, S_{22})$. Because every branch has $\operatorname{Re}(Z) \ge 0$ and $\operatorname{Re}(Y) \ge 0$, reciprocity ($S_{12} = S_{21}$) and strict passivity on both ports ($|S_{11}|^2 + |S_{21}|^2 \le 1$ and $|S_{22}|^2 + |S_{12}|^2 \le 1$) are verified at every frequency and Monte Carlo trial.
3. **4-Port Coupled-Line Crosstalk (DC–40 GHz):** Exact even/odd-mode 2-port superposition yields $S_{11} = \frac{1}{2}(S_{11e} + S_{11o})$, $S_{21} = \frac{1}{2}(S_{21e} + S_{21o})$, $\mathrm{NEXT} = S_{31} = \frac{1}{2}(S_{11e} - S_{11o})$, and $\mathrm{FEXT} = S_{41} = \frac{1}{2}(S_{21e} - S_{21o})$, guaranteeing strict 4-port passivity $|S_{11}|^2 + |S_{21}|^2 + |S_{31}|^2 + |S_{41}|^2 \le 1$ and exact zero FEXT in the homogeneous limit ($\varepsilon_{\text{eff},e} = \varepsilon_{\text{eff},o}$).

---

## 7. Explicit Modeling Boundaries & Assumptions

- **Laser Phase Noise & Carrier Recovery:** `coherent_receiver.py` models shot-noise and electrical-noise floors assuming phase-tracked heterodyne/homodyne operation; laser linewidth-induced phase-noise penalties are not included in the baseband PAM link model.
- **Nonlinear Electro-Thermal & Optical Effects:** Fiber Kerr nonlinearity, detector saturation, and dynamic thermal self-heating are outside the scope of this lightweight analytical suite and belong in full-wave/PDE solvers.
- **Quasi-TEM RF Approximation:** Conformal-mapping CPW and lumped/distributed ABCD bias-tee models omit higher-order surface-wave modes, wirebond/flip-chip bump 3D discontinuities, and box resonances, which require 3D full-wave EM solvers (e.g., HFSS / Sonnet) for final package sign-off.
- **Optical Energy Accounting:** Received optical energy per bit ($P_S / R_b$) is reported separately from transmitter launch energy per bit and excludes local-oscillator laser wall-plug power and CMOS DSP electrical energy.
