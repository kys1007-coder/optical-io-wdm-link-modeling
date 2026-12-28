# Optical I/O & WDM Link Modeling Suite

An open-source, physics-first Python package and reproducible benchmark suite for **1550 nm coherent optical receivers**, **PAM4/PAM8 equalization**, **8–16-channel C-band WDM link budgets**, **closed-loop CDR / Monte Carlo BER**, and **DC–35+ GHz RF-photonic signal integrity**.

> **Modeling Scope:** All scripts, equations, and figures in this repository are **analytical and numerical link-level models** built from first-principles physics and standard microwave/communication theory. Simulated benchmark metrics are clearly distinguished from experimental hardware measurements.

---

## Architecture Overview

```text
+---------------------------------------------------------------------------------+
|                         Optical I/O & RF-Photonic Stack                         |
+---------------------------------------------------------------------------------+
|                                                                                 |
|  [1] coherent_receiver.py        [2] pam_equalization.py                        |
|      1550 nm heterodyne/homodyne     Gray PAM4/PAM8 mapper & slicer             |
|      Shot-noise clearance (dB)       RC / 4th-order Bessel pulse response       |
|      Linear SNR & aJ/bit metrics     MMSE-FFE & MMSE-FFE+DFE tap synthesis      |
|                 \                             /                                 |
|                  \                           /                                  |
|                   v                         v                                   |
|            [3] wdm_link_budget.py    [4] cdr_monte_carlo.py                     |
|                8-16 ch C-band grid       Seeded PAM4/PAM8 MC simulator          |
|                1-5 GBd & 50 GBd          Mueller-Muller & Early-Late CDR        |
|                Gross/net Gb/s & E_b      Clopper-Pearson & Wilson BER CIs       |
|                                                                                 |
|  [5] rf_photonic_si.py (Co-Packaged RF Interconnect & Bias Network)             |
|      50 Ohm CPW/CBCPW conformal mapping (RT5880 & HR-Si)                        |
|      5 MHz-25 GHz bias-tee ABCD S21 + 240-trial Monte Carlo                     |
|      DC-40 GHz exact even/odd-mode coupled-line NEXT & FEXT                     |
+---------------------------------------------------------------------------------+
```

---

## Benchmark Visuals

### 1. 1550 nm Heterodyne SNR Linearity & PAM4 Channel Equalization

![1550 nm Coherent Heterodyne SNR Linearity and PAM4 Equalization](docs/figures/coherent_snr_and_eq.png)

- **(a) Coherent SNR Linearity:** With $P_{\text{LO}} = 1.03\,\mu\text{W}$ and $\eta = 0.85$ at $B = 100\text{ MHz}$, the modeled receiver reaches **34.5 dB** shot-noise clearance and tracks the exact quantum limit with a fitted slope of **10.00 dB/decade** across **5.0 decades** of signal power ($R^2 = 1.000000$).
- **(b) Bandwidth-Limited PAM4 Equalization:** On a severely band-limited 4th-order Bessel channel ($f_{3\text{dB}} = 0.22 R_s$, completely closed pre-EQ eye `0.00`), 9-tap MMSE-FFE suffers Nyquist noise enhancement (BER `5.17e-3` at 24 dB) while 9-tap FFE + 3-tap DFE recovers a **0.91** normalized vertical eye opening, clears the KP4 pre-FEC threshold (`1.50e-4 < 2.4e-4`), and captures genuine decision-feedback error propagation at lower SNR in time-domain Monte Carlo.

### 2. 8–16 Channel WDM Throughput Scaling & Modeled 50 GBd PAM4 Energy Trade-Off

![WDM Throughput Scaling and 50 GBd PAM4 Optical Energy Efficiency](docs/figures/wdm_pam_scaling.png)

- **(a) 1–5 GBd WDM Scaling:** 8- to 16-channel C-band architectures scale cleanly to **80–160 Gb/s** gross throughput at 5 GBd PAM4 (**75.6–151.2 Gb/s** net after 5.84% KP4 RS(544,514) FEC) and **240 Gb/s** gross (**226.8 Gb/s** net) at 16-ch 5 GBd PAM8.
- **(b) Modeled 50 GBd PAM4 Trade-Off:** Mapping equalizer SNR penalties directly into coherent receiver sensitivity shows FFE+DFE holding modeled received optical energy below the **<20 aJ/bit** target down to $f_{3\text{dB}} = 11\text{ GHz}$ (**14.8 aJ/bit** vs. **24.8 aJ/bit** for pure FFE at $12\text{ GHz} = 0.24 R_s$, and **4.9 aJ/bit** at $25\text{ GHz} = 0.5 R_s$, only **0.43 dB** above the **4.4 aJ/bit** zero-ISI shot-noise floor).

### 3. 50 Ω CPW Synthesis, 240-Trial Bias-Tee S21, and DC–40 GHz Crosstalk

![50 Ohm CPW Impedance, Bias-Tee Monte Carlo S21, and Coupled-Line Crosstalk](docs/figures/rf_cpw_biastee_si.png)

- **(a) 50 Ω CPW Synthesis:** Exact complete-elliptic-integral conformal mapping synthesizes matched 50 $\Omega$ slots on Rogers RT5880 CBCPW ($w = 500\,\mu\text{m} \Rightarrow s = 48.2\,\mu\text{m}$) and High-Resistivity Si CPW ($w = 60\,\mu\text{m} \Rightarrow s = 34.8\,\mu\text{m}$).
- **(b) Bias-Tee Passband Robustness:** Across **5 MHz – 25 GHz** over **240 seeded Monte Carlo trials**, modeled insertion loss stays strictly passive on both ports ($\max(|S_{11}|^2 + |S_{21}|^2, |S_{22}|^2 + |S_{12}|^2) = 0.9866 \le 1$) with **0.193 dB** 95th-percentile and **0.209 dB** worst-case loss (**<0.25 dB** target).
- **(c) Multi-Lane Crosstalk:** Exact 4-port even/odd-mode coupled-line superposition quantifies DC–40 GHz NEXT and FEXT, showing a **9.6 dB** worst-case DC–35 GHz NEXT reduction (**-35.0 dB** tight pitch vs. **-44.5 dB** guard-grounded) and an **8.5 dB** FEXT reduction at 35 GHz (**-24.3 dB** vs. **-32.8 dB**).

---

## Verified Benchmark Summary

All numbers below are reproducible from the default CLI commands (runtime ~2 seconds locally on a standard laptop CPU):

| Domain | Benchmark Configuration | Key Modeled Metric |
| :--- | :--- | :--- |
| **Coherent Rx (1550 nm)** | $P_{\text{LO}} = 1.03\,\mu\text{W}$, $\eta = 0.85$, $B = 100\text{ MHz}$ | **34.49 dB** shot-noise clearance; **10.00 dB/dec** over 5.0 decades |
| **PAM4 Equalization** | 4th-order Bessel ($f_{3\text{dB}} = 0.22 R_s$), SNR = 24 dB | Eye: **0.00** (pre-EQ) → **0.91** (9-FFE + 3-DFE); BER: **0.173** → **1.50e-4** |
| **WDM Link Budget** | 8–16 ch, 5 GBd PAM4 / PAM8, KP4 FEC (5.84%) | **80 / 160 Gb/s** PAM4 gross (**240 Gb/s** 16-ch PAM8); **10.3 aJ/bit** Rx (PAM4) |
| **50 GBd PAM4 Scaling** | Modeled $f_{3\text{dB}} = 12$–$25\text{ GHz}$, KP4 BER $2.4\times 10^{-4}$ | **14.8 aJ/bit** @ 12 GHz (vs. 24.8 FFE); **4.9 aJ/bit** @ 25 GHz (**<20 aJ/bit** target) |
| **Closed-Loop CDR / BER** | 40,000 bits (default), Mueller–Müller, +0.10 UI step, 21 dB | **0 errors / 37,984 bits** (95% Clopper–Pearson CI: **[0, 9.7e-5]**) |
| **RF Bias-Tee & CPW SI** | 5 MHz–25 GHz, 240 MC trials; DC–40 GHz coupled lines | **0.209 dB** worst-case IL (**<0.25 dB**); **-44.5 dB** worst NEXT / **-32.8 dB** FEXT @ 35 GHz |

---

## Quickstart

### Installation

```bash
git clone https://github.com/kys1007-coder/optical-io-wdm-link-modeling.git
cd optical-io-wdm-link-modeling
pip install -e ".[dev]"
```

### Run Unit Tests (<1 second)

```bash
pytest -v
```

### Reproduce Benchmarks & Figures

```bash
# Fast local verification (default n_bits=40000, completes in ~1.5 s)
python examples/run_wdm_pam_scaling_study.py
python examples/run_rf_cpw_si_budget.py

# High-sample Slurm / HPC Monte Carlo run (2,000,000 bits for low-BER confidence)
python examples/run_wdm_pam_scaling_study.py --bits 2000000 --seed 2026
```

---

## Repository Layout

```text
optical-io-wdm-link-modeling/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── src/optical_io_modeling/
│   ├── coherent_receiver.py      # 1550 nm shot-noise-limited coherent detection physics
│   ├── pam_equalization.py       # Gray PAM4/PAM8, RC/Bessel ISI channels, MMSE FFE/DFE
│   ├── wdm_link_budget.py        # 8-16 ch C-band WDM budgets & 50 GBd energy trade-offs
│   ├── cdr_monte_carlo.py        # Mueller-Muller / Early-Late CDR & BER confidence bounds
│   └── rf_photonic_si.py         # Conformal-mapping CPW, bias-tee MC S21, DC-40 GHz crosstalk
├── examples/
│   ├── run_wdm_pam_scaling_study.py
│   └── run_rf_cpw_si_budget.py
├── docs/
│   ├── physics_and_equations.md  # Derivations, SI units, passivity invariants, scope limits
│   └── figures/                  # Deterministic benchmark PNG plots
└── tests/
    ├── test_coherent_receiver.py
    ├── test_pam_wdm_cdr.py
    └── test_rf_photonic_si.py
```

---

## Honest Modeling Boundaries

- **Analytical / Link-Level Scope:** Receiver sensitivity, PAM4/PAM8 equalization, and WDM budgets are analytical and baseband numerical link models—not hardware measurements or foundry PDK extractions.
- **Excluded Second-Order Effects:** Laser linewidth phase noise, fiber Kerr nonlinearities, detector thermal saturation, 3D flip-chip bump discontinuities, and CMOS SerDes DSP power are outside this compact model and should be co-simulated in full-wave EM / multiphysics tools (e.g., Lumerical, HFSS, COMSOL, ngspice) for physical tape-out sign-off.
- **Optical Energy Definition:** `aJ/bit` figures denote received optical signal energy per bit ($P_S / R_b$), reported separately from transmitter launch energy per bit and excluding LO laser wall-plug power.

See [`docs/physics_and_equations.md`](docs/physics_and_equations.md) for full derivations and conservation checks.

---

## License & Author

Released under the [MIT License](LICENSE).

**Youngseo Koh** — Ph.D. Candidate in Electrical Engineering, Yale University  
[Portfolio](https://kys1007-coder.github.io/) · [CV (PDF)](https://kys1007-coder.github.io/Youngseo_Koh_CV.pdf) · [ORCID](https://orcid.org/0000-0002-5673-421X) · [LinkedIn](https://www.linkedin.com/in/youngseo-koh) · `kys100705@gmail.com`
