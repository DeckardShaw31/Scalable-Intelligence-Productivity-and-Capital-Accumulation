# Scalable Intelligence, Productivity, and Capital Accumulation

Replication package and simulation code for the paper:

> **Nguyễn, N. T.** *"Scalable Intelligence, Productivity, and Capital Accumulation."*  
> *Accepted for publication in Economics of Innovation and New Technology, December 2026.*

---

## Overview

This repository contains the simulation code, replication scripts, empirical summary tables, and generated figures for the paper. The framework investigates the macroeconomic consequences of artificial intelligence (AI) when machine cognition is produced jointly by non-rival AI capability and reproducible compute capital, separating substitution, accumulation, research feedback, congestion, and distributional channels.

---

## Requirements and Tested Environment

The simulation scripts are written in standard Python 3 and require standard scientific computing packages. The full replication suite was originally tested and verified under:

- **Python**: `3.13.11` (compatible with standard Python 3.10+)
- **NumPy**: `2.2.6`
- **SciPy**: `1.16.3`
- **Matplotlib**: `3.10.8`
- **pandas**: `2.3.3` (used by `build_stylized_facts.py`)

Additional successful validation environment:
- **Python**: `3.13.15`
- **NumPy**: `2.4.1`
- **SciPy**: `1.17.0`
- **Matplotlib**: `3.10.8`
- **pandas**: `2.3.3`

Install dependencies via `pip`:

```bash
pip install numpy scipy matplotlib pandas
```

---

## Replication Instructions

All scripts should be executed from the repository root directory.

### 1. Saving-Feedback and Distribution Experiments

```bash
python scripts/distribution_feedback.py
```

- **Requirements**: NumPy, SciPy, and Matplotlib.
- **Outputs**:
  - Figure 4: `figures/distribution-feedback.png` (and `figures/distribution-feedback.pdf`)
  - Simulation dataset: `data/distribution_feedback_paths.csv` (4 scenarios, 6,404 rows)
- **Methodology & Interpretation**:
  - Replaces fixed saving rates with a distribution-sensitive saving rule and balanced transfer parameter ($\tau$).
  - Simulates four scenarios over an 80-year horizon (1,601 evaluation dates each):
    1. *Different propensities, transfer = 0* ($s_W = 0.15$, $s_O = 0.40$, $\tau = 0.0$)
    2. *Different propensities, transfer = 0.9* ($s_W = 0.15$, $s_O = 0.40$, $\tau = 0.9$)
    3. *Equal propensities, transfer = 0* ($s_W = 0.34$, $s_O = 0.34$, $\tau = 0.0$)
    4. *Equal propensities, transfer = 0.9* ($s_W = 0.34$, $s_O = 0.34$, $\tau = 0.9$)
  - **Important Note on Data Format**: In `data/distribution_feedback_paths.csv`, growth rates (such as `output_growth`) and shares (such as `labor_share` and `saving`) are recorded as **fractions**, not percentages (e.g., $0.02$ represents 2%).
  - **Disclaimer**: These exercises use synthetic, illustrative scenarios designed to isolate analytical mechanisms and comparative dynamics—they are not empirical estimates, econometric forecasts, or policy recommendations.

### 2. Transition Robustness Table (Section 5.2.5, Table 2)

```bash
python scripts/feedback_robustness.py
```

- **Requirements**: NumPy, SciPy, and Matplotlib (via `distribution_feedback.py`).
- **Outputs**:
  - Summary dataset: `data/feedback_robustness_summary.csv` (and identical `data/feedback_robustness_summary.txt`, 16 rows)
- **Methodology & Interpretation**:
  - Reproduces the compact transition robustness analysis in Table 2 (Section 5.2.5).
  - Compares all 16 combinations of four transfer rates ($\tau \in \lbrace 0.0, 0.3, 0.6, 0.9\rbrace$), two saving-propensity pairs ($(s_W, s_O) \in \lbrace (0.15, 0.40), (0.25, 0.30)\rbrace$), and two capability-feedback exponents ($\lambda \in \lbrace 0.15, 0.70\rbrace$ with $\phi = 0.30$).
  - Evaluates terminal outcomes at year 80 (1,601 evaluation dates each) starting from common initial stocks ($K_0 = 4$, $X_0 = A_0 = L_0 = 1$, $\sigma = 2$, $\beta = 9/17$).
  - Uses solver relative tolerance $10^{-9}$, with convergence assessed against a tighter $10^{-11}$ run; verifies interior growth derivative errors ($< 1.1 \times 10^{-7}$), equal-propensity invariance across transfer rates, and the complementary unequal-depreciation capital ratio formula $\frac{\beta}{1-\beta}\frac{n+\delta_X}{n+\delta_K}$.
  - **Disclaimer**: These exercises illustrate finite-horizon feedback mechanisms, not calibrated forecasts or asymptotic regime switches.

### 3. Baseline Regimes Simulation

```bash
python scripts/simulate_regimes.py
```

- **Outputs**: `figures/illustrative-regimes.png` and `figures/illustrative-regimes.pdf` (Figure 2).
- Simulates three illustrative scenarios: labor complementarity, labor substitution, and strong AI-research feedback with congestion over an 80-year horizon. The continuation of these paths to finite-time escape is computed by `scripts/escape_scaling.py` (Section 6 below).

### 4. Sensitivity Analysis

```bash
python scripts/sensitivity_analysis.py
```

- **Outputs**: `figures/sensitivity-map.png` and `figures/sensitivity-map.pdf` (Figure 3).
- Performs robustness sweeps over the elasticity of substitution ($\sigma$) and research-productivity parameters.

### 5. Source-Reported AI Scaling Trends

```bash
python scripts/build_stylized_facts.py
```

- **Inputs**: `data/source_reported_ai_scaling.csv`
- **Outputs**: `figures/ai-scaling-facts.png` and `figures/ai-scaling-facts.pdf` (Figure 1).
- Compiles published headline scaling metrics and citations into summary visualizations.

### 6. Endogenous Scaling and Escape Timing (Section 4.3, Proposition 6, Corollary 1, Proposition 10, Table 3)

```bash
python scripts/escape_scaling.py
```

- **Requirements**: NumPy and SciPy (imports parameters from `simulate_regimes.py` and `distribution_feedback.py`).
- **Outputs**: `data/escape_scaling_summary.csv` (15 rows) and a printed summary.
- **Methodology**:
  - Integrates the full benchmark system, and the distribution-sensitive saving extension with active research, entirely in logarithms. Because capability is strictly increasing, it uses $\log A$ as the independent variable and carries calendar time as a state, so a finite-time escape appears as a finite limit of $t(\log A)$.
  - Escape year: first date with $\log A = 40$; the script asserts that the date at $\log A = 60$ differs by less than $10^{-3}$ years.
  - Tolerances: relative $10^{-10}$, absolute $10^{-12}$.
- **Assertions** (the script fails loudly if any check is violated):
  - Substitution scenarios: $d\log X/d\log A$ within 0.2% of $\mu^* = (2-\alpha-\lambda-\phi+\hat q)/\phi$, $K/X$ within 0.2% of $s_K/s_X$, and $g_A/A^{1-\alpha}$ within 0.5% of $b s_K^\alpha s_X^{1-\alpha}/\mu^*$ (Proposition 6).
  - Bottleneck scenario: $g_A$ and $d\log X/d\log A$ within 2% of $\phi n/(-\eta)$ and $\mu_c = -\eta/\phi$.
  - Distribution-sensitive saving: escape for every transfer rate $\tau \in \lbrace 0, 0.3, 0.6, 0.9, 1\rbrace$, and equal-propensity escape dates identical across transfer rates (Proposition 10, Table 3).
  - Essential input in compute services, $\Phi(X,E) = [X^{-1} + E^{-1}]^{-1}$ with $E_0 = 50$, $n_E = 0$: the strong-feedback path stays finite through year 3,000 with capability growth below $\phi\bar n/(-\eta)$ when $q = 1$, and escapes when $q = 0.2$ (Corollary 1).

### 7. The Cobb–Douglas Case (Section 4.3, Remark 5, Appendices A.3 and B.7)

```bash
python scripts/cobb_douglas_escape.py
```

- **Requirements**: NumPy and SciPy (imports parameters from `simulate_regimes.py`).
- **Outputs**: `data/cobb_douglas_summary.csv` (8 rows) and a printed summary.
- **Methodology**:
  - Sets $\sigma = 1$, so that $N = L_Y^{\omega} M^{1-\omega}$, and integrates the full fixed-saving system in logarithms for the weak and strong research specifications of Figure 2.
  - Congestion exponents: $q \in \lbrace 1, 0\rbrace$ with weak feedback, where the threshold $\lambda + \phi/\omega - 1$ equals $-0.388$; $q \in \lbrace 1, 0.85, 0.80, 0.75, 0.70, 0.50\rbrace$ with strong feedback, where it equals $0.777$. This includes values within 0.03 of the threshold on either side.
  - A path counts as escaping when capability growth exceeds 200% a year; otherwise it is followed to year 8,000.
  - Tolerances: relative $10^{-9}$, absolute $10^{-11}$.
- **Assertions** (the script fails loudly if any check is violated):
  - Paths with $\hat q > \lambda + \phi/\omega - 1$ do not escape, and their capability growth matches $\phi n / (1 + \hat q - \lambda - \phi/\omega)$ to a relative tolerance of $10^{-3}$.
  - Paths with $\hat q < \lambda + \phi/\omega - 1$ escape in finite time.

---

## Data Dictionaries

### 1. `data/distribution_feedback_paths.csv`

The continuous trajectory simulation dataset evaluated at 0.05-year steps over $t \in [0, 80]$ (1,601 rows per scenario, 6,404 data rows total):

| Column | Description | Format / Units |
| :--- | :--- | :--- |
| `scenario` | Scenario identifier specifying saving propensities ($s_W, s_O$) and transfer rate ($\tau$) | Text string |
| `time` | Simulation time step | Model years ($0.00$ to $80.00$) |
| `capital` | Conventional physical capital stock ($K_t$) | Index level ($K_0 = 4.0$) |
| `compute` | Cognitive compute capital stock ($X_t$) | Index level ($X_0 = 1.0$) |
| `capability` | Algorithmic AI capability level ($A_t$) | Index level ($A_0 = 1.0$) |
| `labor` | Human labor supply ($L_t = L_0 e^{nt}$) | Index level ($L_0 = 1.0$) |
| `output` | Aggregate output ($Y_t$) | Model output units |
| `saving` | Aggregate saving rate ($s_t$) | **Fraction** ($0$ to $1$) |
| `labor_share` | Human labor income share ($s_{L,t}$) | **Fraction** ($0$ to $1$) |
| `output_growth` | Instantaneous annual growth rate of output ($\dot{Y}_t / Y_t$) | **Fraction per year** (e.g., $0.0172$ = 1.72%) |
| `consumption_wage` | Aggregate consumption from the wage/transfer income account ($\mathcal{C}_{W,t}$) | Output units |
| `consumption_capital` | Aggregate consumption from the capital-income account ($\mathcal{C}_{O,t}$) | Output units |

*Note: In accordance with the manuscript's income-account framework, `consumption_wage` and `consumption_capital` record consumption flows allocated from the wage/transfer and capital-income accounts rather than distinct household classes.*

### 2. `data/feedback_robustness_summary.csv`

Terminal transition outcomes evaluated at model year $t = 80$ for Table 2 across all 16 robustness cases:

| Column | Description | Format / Units |
| :--- | :--- | :--- |
| `research_case` | Research feedback regime (`baseline` with $\lambda=0.15$ or `higher_capability_feedback` with $\lambda=0.70$) | Text string |
| `lam` | Capability-feedback exponent in research ($\lambda$) | Float (`0.15` or `0.70`) |
| `phi` | Effective-research-input exponent ($\phi$) | Float (`0.30`) |
| `saving_wage` | Saving propensity attached to the wage/transfer income account ($s_W$) | Float (`0.15` or `0.25`) |
| `saving_capital` | Saving propensity attached to the capital-income account ($s_O$) | Float (`0.40` or `0.30`) |
| `transfer` | Nonlabor gross income transfer fraction ($\tau$) | Float (`0.0`, `0.3`, `0.6`, `0.9`) |
| `time` | Evaluation time horizon | Model years (`80.0`) |
| `capital` | Terminal conventional physical capital stock ($K_{80}$) | Model index level |
| `compute` | Terminal cognitive compute capital stock ($X_{80}$) | Model index level |
| `capability` | Terminal algorithmic AI capability level ($A_{80}$) | Model index level |
| `output` | Terminal aggregate output ($Y_{80}$) | Model output units |
| `saving` | Terminal aggregate saving rate ($s_{80}$) | **Fraction** ($0$ to $1$) |
| `labor_share` | Terminal labor income share ($s_{L,80}$) | **Fraction** ($0$ to $1$) |
| `output_growth` | Instantaneous annual output growth rate ($\dot Y_{80}/Y_{80}$) | **Fraction per year** (multiply by 100 for Table 2 %) |

*Note: For environments where CSV downloads are constrained, `data/feedback_robustness_summary.txt` provides an identical comma-separated text representation.*

### 3. `data/escape_scaling_summary.csv`

One row per checked case (Figure 2 scenarios, Table 3 transfer rates, and the Corollary 1 cases). Cells are empty where a column does not apply to a case.

| Column | Description | Format / Units |
| :--- | :--- | :--- |
| `case` | Scenario or research specification | Text string |
| `saving` | Saving rule (`fixed` or `distribution`) | Text string |
| `transfer` | Transfer rate $\tau$ (distribution-sensitive saving only) | Float |
| `mu_predicted` | Analytical exponent: $\mu^*$ (substitution) or $\mu_c$ (bottleneck) | Float |
| `mu_simulated` | Simulated $d\log X/d\log A$ at $\log A = 40$ (or $60$ in the bottleneck case) | Float |
| `escape_year` | First date with $\log A = 40$, or `none` | Model years |
| `year_log_a_12` | First date with $\log A = 12$, used for remaining-time ratios | Model years |
| `growth_coefficient` | Simulated $g_A/A^{1-\alpha}$ at $\log A = 40$ | Float |
| `growth_coefficient_predicted` | Analytical $b s_K^\alpha s_X^{1-\alpha}/\mu^*$ | Float |
| `capability_growth_year_3000` | Capability growth $g_A$ at year 3,000 (essential-input case) | **Fraction per year** |
| `capability_growth_bound` | Corollary 1 bound $\phi\bar n/(-\eta)$ | **Fraction per year** |

### 4. `data/cobb_douglas_summary.csv`

One row per checked case of the Cobb–Douglas remark. Cells are empty where a column does not apply to a case.

| Column | Description | Format / Units |
| :--- | :--- | :--- |
| `research` | Research specification (`weak feedback` or `strong feedback`) | Text string |
| `q` | Congestion exponent $q$ | Float |
| `threshold` | Escape threshold $\lambda + \phi/\omega - 1$ | Float |
| `predicted_escape` | Whether the remark predicts finite-time escape | `True` / `False` |
| `escaped` | Whether the simulated path escaped | `True` / `False` |
| `escape_year` | First date at which capability growth exceeds 200% a year | Model years |
| `g_a_final` | Simulated capability growth at year 8,000 (paths without escape) | **Fraction per year** |
| `g_a_predicted` | Analytical $\phi n / (1 + \hat q - \lambda - \phi/\omega)$ | **Fraction per year** |

### 5. `data/source_reported_ai_scaling.csv`

The four published estimates plotted in Figure 1. This is the only input table; the others are simulation outputs.

| Column | Description | Format / Units |
| :--- | :--- | :--- |
| `metric` | Scaling trend, as labeled in Figure 1 | Text string |
| `annual_multiplier` | Reported growth factor per year | Factor (e.g., `4.4` means 4.4 times per year) |
| `doubling_months` | Doubling time implied by the growth factor | Months |
| `period` | Period that the estimate describes | Text string |
| `source` | Source of the estimate (listed below) | Text string |

- **Rahman and Owen (2024)**: ["The Training Compute of Notable AI Models Has Been Doubling Roughly Every Six Months"](https://epoch.ai/data-insights/compute-trend-post-2010), Epoch AI, accessed October 9, 2026.
- **Epoch AI (2026)**: ["Trends in Artificial Intelligence"](https://epoch.ai/trends), accessed October 9, 2026. The live page has since changed; the [copy archived on October 1, 2026](https://web.archive.org/web/20261001094743/https://epoch.ai/trends) shows the three estimates used here.

---

## Repository Structure

```text
├── data/
│   ├── cobb_douglas_summary.csv            # Cobb–Douglas threshold and growth-rate checks (8 rows)
│   ├── distribution_feedback_paths.csv     # Generated simulation paths (4 scenarios, 6,404 rows)
│   ├── escape_scaling_summary.csv          # Scaling, escape-timing, and Corollary 1 checks (15 rows)
│   ├── feedback_robustness_summary.csv     # Terminal transition outcomes for Table 2 (16 rows)
│   ├── feedback_robustness_summary.txt     # Identical comma-separated alternative
│   └── source_reported_ai_scaling.csv      # Figure 1 input: source-reported AI scaling trends (4 rows)
├── figures/
│   ├── ai-scaling-facts.png (.pdf)          # Figure 1: Selected AI scaling trends
│   ├── illustrative-regimes.png (.pdf)      # Figure 2: Illustrative growth regimes
│   ├── sensitivity-map.png (.pdf)           # Figure 3: Sensitivity across elasticity and research scale
│   └── distribution-feedback.png (.pdf)     # Figure 4: Distribution and saving feedback paths
├── scripts/
│   ├── build_stylized_facts.py              # Generates Figure 1 from reported scaling data
│   ├── cobb_douglas_escape.py               # Checks the Cobb–Douglas case (Remark 5)
│   ├── distribution_feedback.py             # Simulates distribution feedback, verifies tolerances, generates Figure 4 & CSV
│   ├── escape_scaling.py                    # Checks Proposition 6, Corollary 1, Proposition 10; Table 3
│   ├── feedback_robustness.py               # Reproduces Table 2 transition robustness summary & checks
│   ├── sensitivity_analysis.py              # Generates sensitivity map (Figure 3)
│   └── simulate_regimes.py                  # Core regime simulation model (Figure 2)
├── .gitignore                               # Git ignore rules for python cache and local files
└── README.md                                # Replication documentation and guide
```

---

## Validation and Numerical Checks

`scripts/distribution_feedback.py` and `scripts/feedback_robustness.py` perform automated internal validation checks:
1. **Positivity and finite values**: Checked at all evaluation dates in the reported simulations across all simulated stocks ($K, X, A, L, Y$).
2. **Accounting balance**: $\mathcal{C}_W + \mathcal{C}_O + sY = Y$ verified at every evaluation date.
3. **Factor share bounds**: $s_{L,t} \in [0, 1 - \alpha]$ and aggregate saving bounded by the convex combination of saving propensities.
4. **Analytical derivative consistency**: Analytical growth $\dot{Y}/Y$ matches numerical centered differences of $\log(Y)$ within $2 \times 10^{-5}$ along all paths (and $< 1.1 \times 10^{-7}$ in the robustness table).
5. **Tolerance convergence**: Solutions remain invariant to within $< 3 \times 10^{-9}$ for Figure 4 and $< 2 \times 10^{-9}$ for Table 2 when relative tolerance is tightened from $10^{-9}$ to $10^{-11}$ (observed rerun maxima are approximately $2.29 \times 10^{-9}$ and $1.50 \times 10^{-9}$, respectively).
6. **Equal-propensity invariance**: Redistribution across transfer rates produces identical aggregate paths when $s_W = s_O$ (verified to relative error $< 10^{-8}$).
7. **Limiting analytical checks**: Complementary bottleneck steady-state ratios and large-stock policy threshold directions match analytical formulas.
8. **Scaling and escape checks** (`scripts/escape_scaling.py`): derived exponents, capital-ratio limits, capability-growth coefficients, escape-timing ratios, and the Corollary 1 cases match their analytical predictions (see Section 6 of the replication instructions).
9. **Cobb–Douglas checks** (`scripts/cobb_douglas_escape.py`): escape occurs exactly below the threshold $\lambda + \phi/\omega - 1$, and above it capability growth matches the analytical rate (see Section 7 of the replication instructions).
