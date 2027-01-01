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
|                                                                                 |
|  [6] pd_tia_200g_packaging.py (106.25 GBd / 200G-per-Lane Room-Temp Packaging)  |
|      300 K Ge-Si PD + wirebond/flip-chip L_w + TIA transfer & group delay       |
|      IEEE P802.3dj KP4-FEC OMA sensitivity (LRO vs Retimed DSP, RIN + OI)       |
|      2D (L_w, C_pd) packaging contour + FAU Gaussian coupling & OCS margin      |
+---------------------------------------------------------------------------------+
```

---

## Benchmark Visuals

### 1. 1550 nm Heterodyne SNR Linearity & PAM4 Channel Equalization

![1550 nm Coherent Heterodyne SNR Linearity and PAM4 Equalization](docs/figures/coherent_snr_and_eq.png)

- **(a) Coherent SNR Linearity (Illustrative Photocurrent Benchmark):** With $P_{\text{LO}} = 1.0\,\mu\text{W}$ per detector and $\eta = 0.85$ at $B = 100\text{ MHz}$ ($\mathrm{NEP}_{\text{elec}} = 10.0\text{ fW}/\sqrt{\text{Hz}}$), this illustrative current-mode coherent receiver reaches **34.80 dB** shot-noise clearance and approaches the expected **10.00 dB/decade** shot-noise-limited scaling asymptote across **5.0 decades** of signal power ($R^2 = 1.000000$, with $\eta = 0.85$ introducing a $0.71\text{ dB}$ offset relative to unity quantum efficiency). *(A separate `ElectrothermalBolometerParams` voltage-mode class models an illustrative $1.0\times 10^4\text{ V/W}$ waveguide bolometer benchmark with $\eta_{\text{het}} = 0.75$ and $34.0\text{ dB}$ clearance independently.)*
- **(b) Bandwidth-Limited PAM4 Equalization:** On a severely band-limited 4th-order Bessel channel ($f_{3\text{dB}} = 0.22 R_s$, completely closed pre-EQ eye `0.00`), 9-tap MMSE-FFE suffers Nyquist noise enhancement (seeded empirical BER `5.17e-3` at 24 dB; `5.19e-3` over 2M bits) while 9-tap FFE + 3-tap hard-decision DFE recovers a **0.91** normalized vertical eye opening, reduces simulated 24 dB BER by **~7.8×** (`1.50e-4` / 6 errors in the default 40,000-bit seeded run; `6.64e-4` over `--eq-bits 2000000` due to multi-symbol DFE error-propagation bursts, clearing the `2.4e-4` KP4-FEC reference above ~25 dB SNR), and captures decision-feedback error propagation across the SNR sweep.

### 2. 8–16 Channel WDM Throughput Scaling & Modeled Zero-LO IM/DD 50 GBd PAM4 Energy Trade-Off

![WDM Throughput Scaling and 50 GBd PAM4 Optical Energy Efficiency](docs/figures/wdm_pam_scaling.png)

- **(a) 1–5 GBd WDM Scaling:** 8- to 16-channel C-band architectures scale to **80–160 Gb/s** gross coding-rate capacity at 5 GBd PAM4 (**75.6–151.2 Gb/s** net after 5.84% KP4 RS(544,514) FEC) and **240 Gb/s** gross (**226.8 Gb/s** net) at 16-ch 5 GBd PAM8.
- **(b) Modeled Zero-LO IM/DD 50 GBd PAM4 Trade-Off ($P_{\text{LO}} = 0\text{ W}$):** Strictly separating unipolar direct detection (`sweep_imdd_high_baud_equalization_energy`, $P_{\text{LO}} = 0\text{ W}$, $B_n = 25\text{ GHz}$, mean-shot-noise AWGN-equivalent model with $\eta = 0.85$ and $\mathrm{NEP}_{\text{elec}} = 11.2\text{ fW}/\sqrt{\text{Hz}}$) from LO-assisted coherent links shows the ideal-feedback 9-tap FFE + 3-tap MMSE-DFE SINR model reaching **18.29 aJ/bit** at $f_{3\text{dB}} = 14\text{ GHz}$ (vs. **25.81 aJ/bit** DFE and **42.47 aJ/bit** pure FFE at $12\text{ GHz} = 0.24 R_s$) and closing **<20 aJ/bit** even with hard-decision DFE error-propagation margin from $f_{3\text{dB}} \ge 15\text{ GHz}$, converging to **8.73 aJ/bit** at $25\text{ GHz} = 0.5 R_s$ (**0.43 dB** above the **7.91 aJ/bit** zero-ISI IM/DD baseline). *(When evaluating LO-assisted coherent high-baud benchmarks via `sweep_high_baud_equalization_energy`, unmodulated LO energy $P_{\text{LO}} / R_b$—e.g., $500\text{ aJ/bit}$ at $50\,\mu\text{W}$ LO—is always reported explicitly alongside received signal energy.)*

### 3. 50 Ω CPW Synthesis, 240-Trial Bias-Tee S21, and DC–40 GHz Crosstalk

![50 Ohm CPW Impedance, Bias-Tee Monte Carlo S21, and Coupled-Line Crosstalk](docs/figures/rf_cpw_biastee_si.png)

- **(a) 50 Ω CPW Synthesis:** Complete-elliptic-integral conformal mapping synthesizes quasi-TEM 50 $\Omega$ slots on Rogers RT5880 CBCPW ($w = 500\,\mu\text{m}, h = 254\,\mu\text{m}, \varepsilon_r = 2.20 \Rightarrow s = 48.2\,\mu\text{m}$) and High-Resistivity Si CPW ($w = 60\,\mu\text{m}, h = 525\,\mu\text{m}, \varepsilon_r = 11.7 \Rightarrow s = 34.8\,\mu\text{m}$).
- **(b) Bias-Tee Passband Robustness:** Across **5 MHz – 25 GHz** over **240 seeded Monte Carlo trials**, the analytical ABCD bias-tee model satisfies full 2-port SVD passivity ($\max \sigma_{\max}(\mathbf{S}_{2\times 2}) = 0.9990 \le 1$, port power sum $\le 0.9866$) with **0.193 dB** 95th-percentile trial-worst insertion loss, **0.209 dB** global worst-case insertion loss (**<0.25 dB** target), and **18.2 dB** minimum return loss.
- **(c) Multi-Lane Crosstalk:** Parametric 4-port even/odd-mode coupled-line superposition ($\sigma_{\max}(\mathbf{S}_{4\times 4}) \le 1.0000$ across DC–40 GHz) quantifies NEXT and FEXT across two illustrative modal parameter sets—tight-pitch ($k = 0.018, \varepsilon_{\text{eff},e} = 2.02, \varepsilon_{\text{eff},o} = 1.94$) vs. guard-grounded ($k = 0.006, \varepsilon_{\text{eff},e} = 1.99, \varepsilon_{\text{eff},o} = 1.96$)—showing a **9.5 dB** worst-case DC–35 GHz NEXT reduction (**-34.98 dB** vs. **-44.53 dB**) and an **8.5 dB** FEXT reduction at 35 GHz (**-24.30 dB** vs. **-32.81 dB**).

### 4. 106.25 GBd (200G/lane) Room-Temperature Ge-Si PD-to-TIA RF Packaging & FAU/OCS Margin

![106.25 GBd PD-to-TIA RF Packaging Penalty and FAU/OCS Link Margin](docs/figures/pd_tia_200g_packaging_tdecq.png)

- **(a) PD-to-TIA Frequency Response & Group Delay:** Exact small-signal $\pi$-network transfer of a 300 K Ge-Si PD ($C_{pd}=25\text{ fF}, R_s=15\,\Omega$) coupled to a $50\,\Omega$ TIA ($C_{in}=35\text{ fF}$, $f_{RC}=53.1\text{ GHz}$, $f_{3\text{dB}}(0\text{ nH})=49.8\text{ GHz}$) shows controlled series inductive peaking and `0.41–0.95 ps` group-delay ripple across the bounded optimal window $L_w = 0.10\text{–}0.15\text{ nH}$ (vs. under-peaked $0.05\text{ nH}$ at `1.39 ps`), compared to **4.71 ps** group-delay ripple (~50% of a 9.41 ps UI) for a single $0.30\text{ nH}$ wirebond.
- **(b) 2D $(L_w, C_{pd})$ Packaging Penalty Contour (KP4 FEC, $\text{SER}=4.8\times 10^{-4}, Q_t = 3.414$):** Maps 106.25 GBd PAM4 packaging OMA penalty across $L_w \in [0.03, 0.38]\text{ nH}$ and $C_{pd} \in [15, 45]\text{ fF}$, isolating the bounded optimal window **$L_w = 0.10\text{–}0.15\text{ nH}$** that preserves **<0.4 dB** packaging penalty for both architectures (Retimed DSP: **0.17–0.23 dB** vs. LRO: **0.23–0.39 dB**; under-peaked $0.05\text{ nH}$ LRO rises to **0.64 dB**; over-peaked $0.30\text{ nH}$ wirebond hits **1.03 / 1.25 dB**).
- **(c) FAU Alignment + PDL + BiDi/OCS In-Band Reflection (OI):** Combines Gaussian FAU lateral misalignment ($\Delta x$) and $0.45\text{ dB}$ PDL with polarization-averaged in-band optical interference (**+1.01 dB** OMA penalty at $-32\text{ dB}$ OI, escalating sharply to **+6.08 dB** at $-28\text{ dB}$ OI).

---

## Verified Benchmark Summary

The default benchmark uses `40,000` generated bits per equalization SNR point. Reproduce the reported `7.8x` PAM4 BER improvement (`5.19e-3 -> 6.64e-4` at `24 dB` SNR) with `python examples/run_wdm_pam_scaling_study.py --eq-bits 2000000 --seed 2026`. The closed-loop Mueller–Müller CDR experiment uses an independent bit-count setting.

All baseline tables below are reproducible from the CLI commands (runtime ~3 seconds locally on a standard laptop CPU):

| Domain | Benchmark Configuration | Key Modeled Metric |
| :--- | :--- | :--- |
| **Coherent Rx (1550 nm)** | Illustrative PD ($P_{\text{LO}} = 1.0\,\mu\text{W}$, $\eta = 0.85$, $B = 100\text{ MHz}$) | **34.80 dB** clearance; **10.00 dB/dec** asymptote over 5.0 decades |
| **PAM4 Equalization** | 4th-order Bessel ($f_{3\text{dB}} = 0.22 R_s$), SNR = 24 dB | Eye: **0.00** (pre-EQ) → **0.91** (9-FFE + 3-DFE); **~7.8×** BER reduction (`6.64e-4` @ 2M bits; `1.50e-4` @ 40k seed) |
| **WDM Link Budget** | 8–16 ch, 5 GBd PAM4 / PAM8, sync-IQ heterodyne PD | **80 / 160 Gb/s** PAM4 gross (**240 Gb/s** 16-ch PAM8); **4.92 aJ/bit** PAM4 (**15.5 aJ/bit** PAM8) |
| **Zero-LO IM/DD 50 GBd PAM4** | Unipolar $P_{\text{LO}} = 0\text{ W}$, $f_{3\text{dB}} = 12$–$25\text{ GHz}$, ideal-FB SINR | **25.8 aJ/bit** @ 12 GHz; **18.3 aJ/bit** @ 14 GHz (**<20 aJ/bit** hard-DFE $\ge 15$ GHz); **8.73 aJ/bit** @ 25 GHz |
| **Closed-Loop CDR / BER** | 40,000 bits (default), Mueller–Müller, +0.10 UI step, 21 dB | **0 errors / 37,984 bits** (95% Clopper–Pearson CI: **[0, 9.7e-5]**) |
| **RF Bias-Tee & CPW SI** | 5 MHz–25 GHz, 240 MC trials; DC–40 GHz 4-port SVD | **0.209 dB** max IL (**18.2 dB** min RL, $\sigma_{\max} \le 0.9990$); **-44.5 dB** NEXT / **-32.8 dB** FEXT |
| **200G/lane PD-TIA & FAU/OCS** | 106.25 GBd PAM4, KP4-FEC ($Q_t=3.414$), 300 K Ge-Si PD | **$L_w = 0.10\text{–}0.15\text{ nH}$**: **0.17–0.23 dB** DSP / **0.23–0.39 dB** LRO (**0.41–0.95 ps** GD); $0.30\text{ nH}$: **4.71 ps** GD, **1.03/1.25 dB**; OI **-32 → -28 dB**: **+1.01 → +6.08 dB** |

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
python examples/run_200g_packaging_tdecq_study.py

# High-sample Slurm / HPC Monte Carlo run (2,000,000 bits for CDR & equalizer BER confidence)
python examples/run_wdm_pam_scaling_study.py --bits 2000000 --eq-bits 2000000 --seed 2026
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
│   ├── rf_photonic_si.py         # Conformal-mapping CPW, bias-tee MC S21, DC-40 GHz crosstalk
│   └── pd_tia_200g_packaging.py  # 106.25 GBd 300 K Ge-Si PD-TIA pi-peaking & FAU/OCS OI margin
├── examples/
│   ├── run_wdm_pam_scaling_study.py
│   ├── run_rf_cpw_si_budget.py
│   └── run_200g_packaging_tdecq_study.py
├── docs/
│   ├── physics_and_equations.md  # Derivations, SI units, passivity invariants, scope limits
│   └── figures/                  # Deterministic benchmark PNG plots
└── tests/
    ├── test_coherent_receiver.py
    ├── test_pam_wdm_cdr.py
    ├── test_rf_photonic_si.py
    └── test_pd_tia_200g_packaging.py
```

---

## Honest Modeling Boundaries

- **Analytical / Link-Level Scope:** This public educational and engineering modeling suite illustrates receiver, equalization, WDM, timing-recovery, and passive RF-network methods. It does not contain unpublished experimental datasets, private fabrication deliverables, foundry PDK extractions, or full-wave 3D EM package models.
- **Excluded Second-Order Effects:** Laser linewidth phase noise, fiber Kerr nonlinearities, level-dependent IM/DD photon shot noise beyond the mean-power AWGN-equivalent model, dynamic detector electrothermal saturation, 3D flip-chip bump discontinuities, refrigeration overhead, and CMOS SerDes DSP power remain outside this compact suite and require dedicated multiphysics/full-wave sign-off.
- **Optical Energy Definition:** `aJ/bit` figures denote received optical signal energy per gross bit ($P_{\text{sig}} / R_b$). For zero-LO IM/DD (`sweep_imdd_high_baud_equalization_energy`), $P_{\text{LO}} = 0\text{ W}$; for LO-assisted coherent benchmarks (`sweep_high_baud_equalization_energy`), unmodulated LO optical energy ($P_{\text{LO}} / R_b$) and combined optical energy ($(P_{\text{sig}} + P_{\text{LO}}) / R_b$) are reported explicitly alongside signal energy.

See [`docs/physics_and_equations.md`](docs/physics_and_equations.md) for full derivations and conservation checks.

---

## License & Author

Released under the [MIT License](LICENSE).

**Youngseo Koh** — Ph.D. Candidate in Electrical Engineering, Yale University  
[Portfolio](https://kys1007-coder.github.io/) · [CV (PDF)](https://kys1007-coder.github.io/Youngseo_Koh_CV.pdf) · [ORCID](https://orcid.org/0000-0002-5673-421X) · [LinkedIn](https://www.linkedin.com/in/youngseo-koh) · `kys100705@gmail.com`

