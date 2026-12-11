# IPD-NewTechnicalAnalysis (DZ-Engine)

> **A 10-Iteration Quantitative Technical Analysis, Purged Meta-ML & Live Trading Desk Platform for NSE-500 Equities.**

DZ-Engine re-engineers classic multi-timeframe Supply & Demand technical analysis into a strictly causal, Numba-accelerated quantitative research and execution platform across **503 NSE stocks**. Every iteration from **Iter 0** to **Iter 10** is built on peer-reviewed market microstructure, behavioral finance, and probabilistic calibration literature—adapted with original twists, validated via **Purged & Embargoed Walk-Forward CV**, stress-tested on untouched 2026 holdout & Q4 live windows, and verified by an independent zero-trust audit.

---

## System Overview

```mermaid
flowchart LR
    DATA["503 NSE Stocks +<br/>20 NIFTY Sector Indices +<br/>India VIX & Global Macro"] --> JIT["Numba JIT Zone Engine<br/>Base3 MTF + RMZ Daily"]
    JIT --> ML["Purged Meta-ML &<br/>Venn-Abers Calibration<br/>(Frozen .joblib Models)"]
    ML --> RISK["Grossman-Zhou 10% DD<br/>Portfolio Compounder<br/>(1x Cash · Sector Capped)"]
    RISK --> API["Flask REST API<br/>(:5055)"]
    API --> UI["React 19 + Lightweight Charts<br/>Landing · Live Desk · Research Lab"]
```

For full component diagrams, sequence flows, causality firewall details, and API schemas, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

---

## 10-Iteration Research Progression

Evaluated across **503 NSE stocks**, net of **0.20% round-trip transaction costs**, on **Rs 3,00,000 pooled 1x cash capital** (zero leverage, max 2 concurrent positions per sector). All model design and gating decisions were made strictly on Purged Walk-Forward CV (`2023–2025`, `< 2026-01-01`).

### Combined True Out-of-Sample (`2023-01-01` to `2026-10-01`)

| Iteration | Trades (`n`) | Win% (Block 95% CI) | Gross Avg R | Net Avg R | Net PnL (Rs) | Sharpe | Max DD | Calmar | Profit Factor | DSR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Iter 0:** Baseline v6 | 164 | 43.3% `[34–52]` | +0.406 | +0.183 | +32,935 | 0.92 | 3.9% | 0.74 | 1.39 | 0.234 |
| **Iter 0b:** Clean Math (No-Lookahead) | 193 | 37.8% `[30–45]` | +0.250 | +0.008 | +18,760 | 0.53 | 3.9% | 0.42 | 1.18 | 0.492 |
| **Iter 1:** Osler Cushion + `cR <= 0.28` | 130 | 43.1% `[36–51]` | +0.424 | +0.283 | +34,358 | 1.03 | 3.3% | 0.90 | 1.47 | 0.723 |
| **Iter 2:** +Corwin-Schultz + Stock RS 63d | 100 | 49.0% `[40–59]` | +0.593 | +0.452 | +41,887 | 1.40 | 2.1% | 1.73 | 1.80 | 0.873 |
| **Iter 3:** +Kaminski-Lo Adaptive R:R | 100 | 49.0% `[40–59]` | +0.616 | +0.474 | +44,032 | 1.44 | 2.1% | 1.81 | 1.84 | 0.861 |
| **Iter 4:** +Barroso Vol + DM Breadth | 100 | 49.0% `[40–59]` | +0.616 | +0.474 | +51,724 | 1.53 | 2.5% | 1.75 | 2.03 | 0.895 |
| **Iter 5:** +Uniqueness Ensemble & Kelly | 89 | 51.7% `[42–62]` | +0.727 | +0.592 | +52,522 | 1.57 | 1.9% | 2.32 | 2.31 | 0.881 |
| **Iter 6:** +Volume Conviction Tilt | 89 | 51.7% `[42–62]` | +0.727 | +0.592 | +57,059 | 1.58 | 2.1% | 2.35 | 2.32 | 0.872 |
| **Iter 7:** +RMZ ResMom + 52W + FIP + BNS | 177 | 48.6% `[41–56]` | +0.573 | +0.468 | +94,018 | 1.88 | 2.1% | 3.56 | 1.92 | 0.958 |
| **Iter 8:** +India VIX VRP + Scale-Out | 178 | 53.9% `[46–61]` | +0.585 | +0.480 | +102,478 | 1.95 | 2.2% | 3.71 | 2.06 | 0.970 |
| **Iter 9:** +Venn-Abers RMZ (Fixed Rs 1k) | 162 | **55.6%** `[48–63]` | +0.658 | +0.551 | +125,755 | **2.08** | **2.3%** | **4.37** | 2.28 | **0.983** |
| **Iter 10:** +Grossman-Zhou 10% DD Compound | 162 | **55.6%** `[48–63]` | +0.658 | +0.551 | **+155,840** | 2.00 | 3.1% | 3.88 | 2.12 | 0.963 |

### Honest Unseen Live Window (`2026-10-02` to `2026-12-11`, Q4 Pullback Regime)
Evaluated once with frozen pre-2026 models on newly fetched Yahoo Finance bars:
- **Frozen Iter 5 (Fixed Rs 1k):** `n=10`, `10.0%` win, `-0.932R`, `-Rs 6,570`, Sharpe `-4.85`
- **Frozen Iter 10 (Fixed Rs 1k):** `n=13`, `23.1%` win, `-0.467R`, `-Rs 3,913`, Sharpe `-1.46`
- **Frozen Iter 10 (GZ Compound Rs 3L):** `n=13`, `23.1%` win, `-0.467R`, `-Rs 4,688`, Sharpe `-1.90`

> **Zero-Trust Independent Audit:** Re-verified zero T-1 feature leakage (`max_diff = 0.0`), zero split-cross artifacts, exact `0.20%` round-trip cost accounting, statistically significant profit lift over Iter 5 across Windows A–C (`p = 0.0004` combined), while transparently flagging win-rate lift as marginal/non-significant (`p = 0.120`) and the short Q4 2026 live pullback window as negative for both models. Full audit outputs live in [`dz-engine/results/iterations_v3/independent_audit.json`](dz-engine/results/iterations_v3/independent_audit.json) and render unmodified inside `/research`.

---

## Research Foundations & Our Twist

| Iteration | Academic Reference | Our Implementation & Twist |
|---|---|---|
| **0b** | Yang & Zhang (2000), Garman & Klass (1980) | Strictly causal pre-breakout ATR, drift-independent YZ volatility, split-jump guard, and 1m intrabar tie-breaking. |
| **1** | Osler (2003, 2005) | Round-number stop-cluster cushions paired with explicit `cost_in_r <= 0.28` friction gating. |
| **2** | Corwin & Schultz (2012), Jegadeesh & Titman (1993) | High-low 20d effective spread cap + 63d directional relative strength vs NIFTY 50. |
| **3** | Kaminski & Lo (2014), Lo & MacKinlay (1988) | Variance Ratio `VR(4)` + TSMOM regime-adaptive R:R targets and stop-to-breakeven transitions. |
| **4** | Barroso & Santa-Clara (2015), Daniel & Moskowitz (2016) | 126d realized volatility scaling combined with NSE-500 breadth crash throttling. |
| **5** | Lopez de Prado (2018, *AFML*) | Purged & embargoed CV with sample-uniqueness weighting, L2+ExtraTrees blend, and fractional Kelly sizing. |
| **6** | Blume, Easley & O'Hara (1994), Gervais et al. (2001) | 10-year Yahoo Finance volume baseline for bounded leg-out RVOL & Parkinson-OBV conviction sizing. |
| **7** | Blitz et al. (2011), George & Hwang (2004), Da et al. (2014), BNS (2004) | New **RMZ** Daily Residual Momentum Leader sleeve combining 126d residual momentum, 52-week high anchor, FIP smoothness, and BNS jump volatility filter. |
| **8** | Bollerslev et al. (2009), Rey (2015) | India VIX Variance Risk Premium (`IV/RV`) + global macro stress tilt + partial scale-out exits. |
| **9** | Vovk & Petej (2014) | Purged Inductive **Venn-Abers** multi-probability calibration (`[p0, p1]`) with epistemic uncertainty-penalized Kelly sizing. |
| **10** | Grossman & Zhou (1993) | Continuous-time drawdown-constrained equity compounding (`10%` max DD surplus cushion, `0.40%` equity base risk, `1x` cash). |

---

## Interactive Web Application

Served cleanly from a single Flask process (`http://127.0.0.1:5055`):

- **`/` — Overview Landing**: Interactive GSAP-animated showcase of the 10-iteration engine metrics and architecture highlights.
- **`/desk` — Live Trading Desk**:
  - Live India Macro & Volatility telemetry strip (`NIFTY 50`, `India VIX`, `IV/RV VRP`, `NSE-500 Breadth`, `Macro Stress`).
  - Interactive TradingView Lightweight Charts candlestick viewer with HTF/LTF Demand & Supply zone overlays across `15m`, `60m`, `2h`, and `1d` (`RMZ`).
  - Live 503-stock Numba JIT scanner ranked by Venn-Abers expected net R (`ALL`, `DIT15`, `WIT`, `MIT`, `RMZ`).
  - Explainable `MLInsights` panel (Venn-Abers `[p0–p1]` bounds, Iter 6–8 factors, and 10 nearest historical trades).
  - Position Sizing `TradeCalculator` (`Iter 10 0.40% Eq` vs `Fixed Rs 1,000`) and filterable `TradesTable`.
- **`/research` — 10-Iteration Research Lab**:
  - Full 12-row `Iter 0 -> Iter 10` progression table (WF `2023–2025`, Holdout `2026`, Combined `2023–2026`, plus Live Q4 2026 callout).
  - Cumulative Equity & Drawdown curve viewer (`EquityChart`).
  - Interactive **Capital & Grossman-Zhou Simulator** (`PortfolioSimulator`)—adjust starting capital (`Rs 1L–10L`), risk scale, sector cap, and equity compounding live.
  - India VIX VRP / Breadth / Macro Stress chart (`MacroRegimeChart`), unmodified Zero-Trust Audit panel (`IndependentAuditPanel`), and Base3 vs RMZ feature weights.

---

## Quick Start

### Prerequisites
- Python `3.10+` (`pandas`, `numpy`, `numba`, `scikit-learn`, `scipy`, `joblib`, `flask`, `pyarrow`, `yfinance`)
- Node.js `20+` and `npm`

### 1. Build the React Frontend
```bash
cd old-webapp/frontend
npm install
npm run build
```

### 2. Fetch Free External Data (Optional — Required Only If Local Cache Is Missing)
Market data caches (`dz-engine/data/cache/`) are excluded from Git due to size (~1.1 GB). Precomputed 10-iteration results (`dz-engine/results/iterations_v3/`) and frozen models (`dz-engine/models/frozen_engine_v2/`) are committed directly so the Research Lab and Portfolio Simulator work immediately. To populate the Yahoo Finance daily & macro cache:
```bash
cd dz-engine
python3 scripts/fetch_external_data.py
```

### 3. Launch the Full-Stack Application
```bash
cd dz-engine
python3 webapp/app.py
```
Open **http://127.0.0.1:5055/** in your browser.

### 4. Run All Verification Test Suites
```bash
cd dz-engine
for t in tests/test_exits_intrabar.py \
         tests/test_base_candles.py \
         tests/test_native_engine.py \
         tests/test_iterations_math.py \
         tests/test_5_iterations.py \
         tests/test_iterations_6_10.py; do
  python3 "$t" || exit 1
done
```

---

## Repository Structure

```text
IPD-NewTechnicalAnalysis/
├── ARCHITECTURE.md                  # Full system diagrams, causality firewall & API specs
├── README.md                        # Project overview, metrics & quick start
├── .gitignore                       # Excludes secrets (.env), 1.1 GB data cache, node_modules
├── dz-engine/
│   ├── config.py                    # Strategy, volatility, macro & Grossman-Zhou parameters
│   ├── data/universe_live.json      # 503 NSE equity universe
│   ├── models/frozen_engine_v2/     # Yearly expanding frozen .joblib artifacts (pre-2023..2026)
│   ├── results/iterations_v3/       # 10-iteration ledgers, dashboard JSON, report & audit JSON
│   ├── scripts/
│   │   ├── fetch_external_data.py   # Free Yahoo Finance OHLCV, India VIX & macro fetcher
│   │   └── run_10_iterations.py     # Reproducible 10-iteration purged walk-forward runner
│   ├── src/                         # 21 quantitative engine modules (Numba JIT, ML, Portfolio)
│   ├── tests/                       # 6 verification suites + golden base-candle fixtures
│   └── webapp/
│       ├── app.py                   # Flask SPA server, live scanner & portfolio simulator
│       └── api_v2.py                # Research, macro, candle, zone & trade ledger REST API
└── old-webapp/frontend/             # React 19 + Vite + Tailwind v4 + Lightweight Charts UI
    ├── src/pages/                   # Landing.tsx, Desk.tsx, Research.tsx, NotFound.tsx
    ├── src/components/              # Charts, LiveSetups, MLInsights, Simulator, Audit Panel
    └── src/lib/                     # Typed API, research data, sizing & motion utilities
```
