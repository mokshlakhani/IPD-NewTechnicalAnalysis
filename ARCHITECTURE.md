# System Architecture — IPD-NewTechnicalAnalysis (DZ-Engine)

This document details the end-to-end architecture, quantitative research pipeline, strict causality firewall, live API contracts, and module boundaries of **IPD-NewTechnicalAnalysis (DZ-Engine)**.

---

## 1. End-to-End System Architecture

```mermaid
flowchart TB
    subgraph Data["1. Market Data & External Feeds (Offline / Zero-Leakage Cache)"]
        U["universe_live.json<br/>503 NSE Stocks"]
        PQ["extended_2026q4 Parquet<br/>15m / 60m / 1d (2018–2026-12-11)"]
        KITE["Kite Index & 1m Cache<br/>20 NIFTY Sector Indices + 1m Tie-Breakers"]
        YF["Yahoo Finance External Cache<br/>10y Daily OHLCV+Vol + India VIX + 8 Macro Series"]
    end

    subgraph Engine["2. Core Quantitative Engine (dz-engine/src/)"]
        Z["Numba JIT Zone Detector<br/>zones.py + fast_kernels.py"]
        M["MTF Matching & Intrabar Exits<br/>matching.py + exits.py"]
        F["Microstructure, Volume & Behavioral Factors<br/>volatility.py + microstructure.py + volume_micro.py + factors.py"]
        R["Breadth & India VIX Macro Regime<br/>breadth.py + macro_regime.py"]
        S2["Dual-Sleeve Strategy Orchestrator<br/>strategies_v2.py (Base3 MTF + RMZ Daily)"]
    end

    subgraph ML["3. Purged Meta-ML, Calibration & Risk Layer"]
        MM1["Base3 Uniqueness Ensemble<br/>meta_model.py (L2 LR + ExtraTrees + Kelly)"]
        MM2["RMZ Venn-Abers Calibrator<br/>meta_model_v2.py (10f L2 + Inductive VA)"]
        PF["Grossman-Zhou 10% DD Compounder<br/>portfolio_v2.py (1x Cash + Sector Cap)"]
        FRZ["Frozen Artifacts<br/>models/frozen_engine_v2/iter{5,10}_pre{2023..2026}.joblib"]
        RES["Versioned Research Outputs<br/>results/iterations_v3/ (CSV + JSON + Audit)"]
    end

    subgraph API["4. Flask Application Server (dz-engine/webapp/)"]
        APP["app.py<br/>SPA Serving + POST /api/scan + POST /api/simulate"]
        V2["api_v2.py Blueprint<br/>/api/health, /api/research, /api/macro,<br/>/api/symbols, /api/candles, /api/trades"]
    end

    subgraph UI["5. React 19 + TypeScript Frontend (old-webapp/frontend/)"]
        L["/ Landing<br/>10-Iteration Overview & KPIs"]
        D["/desk Live Trading Desk<br/>CandleChart + LiveSetups + MLInsights +<br/>TradeCalculator + TradesTable + Macro Strip"]
        RL["/research 10-Iteration Research Lab<br/>EquityChart + PortfolioSimulator + MacroRegimeChart +<br/>IndependentAuditPanel + Model Weights"]
    end

    U --> PQ
    PQ --> Z
    KITE --> M
    KITE --> R
    YF --> F
    YF --> R
    Z --> M --> S2
    F --> S2
    R --> S2
    S2 --> MM1
    S2 --> MM2
    MM1 --> PF
    MM2 --> PF
    MM1 -.-> FRZ
    MM2 -.-> FRZ
    PF --> RES
    FRZ --> APP
    RES --> V2
    RES --> APP
    PQ --> V2
    PQ --> APP
    R --> V2
    APP --> L
    APP --> D
    APP --> RL
    V2 --> D
    V2 --> RL
```

---

## 2. 10-Iteration Quant Pipeline & Dual-Sleeve Flow

The engine combines two complementary institutional sleeves—**Base3 Multi-Timeframe Supply/Demand (`DIT15`, `WIT`, `MIT`)** and **Daily Residual Momentum Leaders (`RMZ`)**—before feeding calibrated probabilities into a unified drawdown-controlled portfolio engine.

```mermaid
flowchart LR
    subgraph Phase1["Iterations 0b–5: Base3 MTF Supply & Demand"]
        I0["Iter 0b: Clean Math<br/>No-Lookahead Trend +<br/>Pre-Breakout ATR + Split Guard"]
        I1["Iter 1: Execution Realism<br/>Osler Round-Number Cushion +<br/>Cost-in-R <= 0.28"]
        I2["Iter 2: Liquidity & Leadership<br/>Corwin-Schultz 20d Spread +<br/>Jegadeesh-Titman 63d Stock RS"]
        I3["Iter 3: Adaptive Targets<br/>Kaminski-Lo VR(4) + TSMOM<br/>Dynamic R:R & Breakeven"]
        I4["Iter 4: Volatility & Breadth<br/>Barroso 126d Vol Scaling +<br/>Daniel-Moskowitz Crash Throttle"]
        I5["Iter 5: Purged Meta-ML<br/>Sample Uniqueness L2 LR + ET<br/>+ Fractional Kelly Sizing"]
        I0 --> I1 --> I2 --> I3 --> I4 --> I5
    end

    subgraph Phase2["Iterations 6–10: External Data, RMZ & Compounding"]
        I6["Iter 6: Volume Conviction<br/>10y YF RVOL (20d/63d) +<br/>Parkinson-OBV Sizing Tilt"]
        I7["Iter 7: RMZ Daily Sleeve<br/>Blitz 126d ResMom + 52W Anchor<br/>+ FIP Smoothness + BNS Jump"]
        I8["Iter 8: Macro & VRP<br/>India VIX IV/RV VRP +<br/>Global Stress + Partial Scale-Out"]
        I9["Iter 9: Venn-Abers RMZ<br/>Inductive VA Intervals [p0, p1]<br/>Uncertainty-Penalized Kelly"]
        I10["Iter 10: GZ Compounding<br/>Grossman-Zhou 10% DD Cushion<br/>0.40% Equity Risk · 1x Cash"]
        I6 --> I7 --> I8 --> I9 --> I10
    end

    I5 --> I6
```

---

## 3. Live Scanner & Interactive Portfolio Simulator Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Browser as React SPA (Browser)
    participant Flask as Flask Server (app.py / api_v2.py)
    participant Cache as Local Parquet & Macro Cache
    participant Model as Frozen iter10_pre2026.joblib
    participant Sim as portfolio_v2.py (Grossman-Zhou)

    Note over Browser,Flask: Live 503-Stock Scan Flow (/desk)
    Browser->>Flask: POST /api/scan { combo: "ALL" | "RMZ", limit: 40 }
    Flask->>Cache: Load extended_2026q4 bars + lagged breadth/factors/macro
    Flask->>Flask: Numba JIT zone detection (Base3 MTF + RMZ Daily)
    Flask->>Model: Score candidates (Base3 24f L2+ET / RMZ 10f Venn-Abers)
    Flask->>Flask: Build LOO nearest-neighbor historical insights (api_v2.py)
    Flask-->>Browser: Ranked setups with p_va, [va_p0, va_p1], exp_net_r, kelly_frac

    Note over Browser,Flask: Interactive Capital & GZ Simulation Flow (/research)
    Browser->>Flask: POST /api/simulate { iter_id: "iter10", capital: 500000, compounding: true }
    Flask->>Cache: Load uncompounded iter9_trades.csv (prevents double-scaling)
    Flask->>Sim: simulate_portfolio_v2(capital=500000, max_dd_budget=0.10, sector_cap=2)
    Sim-->>Flask: Equity curve, Drawdown curve, Net PnL (+Rs 2,59,733), Sharpe, Calmar, DSR
    Flask-->>Browser: JSON metrics + daily MTM curves -> Lightweight Charts update
```

---

## 4. Zero-Leakage Validation & Causality Firewall

Every feature, label, calibration bin, and portfolio decision obeys strict temporal causality:

```mermaid
flowchart TD
    RAW["Raw Market & Macro Bars"] --> LAG["Strict T-1 Lag Enforcement<br/>All daily factors, VIX, breadth, volume & RS shifted by 1 trading day"]
    LAG --> PURGE["Purged & Embargoed Expanding CV<br/>5-day embargo · overlapping exit trades removed from train folds"]

    PURGE --> W1["Window A: Purged Walk-Forward CV<br/>2023-01-01 to 2025-12-31<br/>(All research & gating strictly inside this window)"]
    PURGE --> FREEZE["Freeze Model Weights & Thresholds<br/>Serialize to models/frozen_engine_v2/*.joblib"]

    FREEZE --> W2["Window B: Untouched Holdout<br/>2026-01-01 to 2026-10-01<br/>(Evaluated once post-freeze)"]
    FREEZE --> W3["Window D: Untouched Live Q4 2026<br/>2026-10-02 to 2026-12-11<br/>(Fresh Yahoo Finance extension)"]

    W1 --> AUDIT["Zero-Trust Independent Audit<br/>Re-verifies T-1 diff = 0.0, split hits = 0,<br/>exact 0.20% round-trip cost, MTM Sharpe & paired p-values"]
    W2 --> AUDIT
    W3 --> AUDIT
```

---

## 5. Module Responsibility Matrix

### Backend Quantitative Core (`dz-engine/src/`)
| Module | Role |
|---|---|
| `data.py` | Loads 503-stock universe, Parquet OHLCV cache (`extended_2026q4` with automatic `<= 2026-10-01` historical slicing), 20 NIFTY sector indices, 1m exit windows, and corporate-action split detection. |
| `external_data.py` | Fetches & caches free Yahoo Finance 10-year daily OHLCV+Volume, India VIX (`^INDIAVIX`), 7 global macro series (`USD/INR`, Brent, US10Y, S&P500, DXY, Gold, NIFTY), and builds `extended_2026q4`. |
| `zones.py` & `fast_kernels.py` | Numba JIT-accelerated Supply/Demand base-candle detection, Yang-Zhang impulse scoring, Garman-Klass base compression, and Osler round-number stop cushions. |
| `volatility.py` | Drift-independent Yang-Zhang volatility, Garman-Klass range volatility, and Lo-MacKinlay Variance Ratio `VR(4)`. |
| `microstructure.py` | Corwin-Schultz 20-day high-low effective bid-ask spread estimator. |
| `volume_micro.py` | 10-year volume baseline, `RVOL(20d/63d)`, Parkinson-scaled OBV slope, and leg-out volume conviction multiplier. |
| `factors.py` | Blitz-Huij-Martens 126d Residual Momentum, Da-Gurun-Warachka Frog-in-the-Pan (FIP) smoothness, George-Hwang 52-week high anchor, Barndorff-Nielsen-Shephard (BNS) jump ratio, and Amihud illiquidity. |
| `breadth.py` & `macro_regime.py` | NSE-500 `% > 50 DMA` breadth, Barroso 126d realized volatility scaling, Daniel-Moskowitz crash flag, India VIX Variance Risk Premium (`IV/RV`), and global macro stress composite. |
| `matching.py` & `exits.py` | HTF/LTF zone alignment, strict no-lookahead trend queries, and Numba JIT intrabar exit simulation (with 1m tie-breaking, gap slippage, Kaminski-Lo breakeven, and partial scale-outs). |
| `backtest.py` & `strategies_v2.py` | `EngineSpec` historical backtest runners for Base3 (`DIT15`, `WIT`, `MIT`) and `RMZ` Daily Residual Momentum Leader sleeves. |
| `meta_model.py` & `meta_model_v2.py` | Purged/embargoed CV, Lopez de Prado sample uniqueness weighting, Base3 L2+ExtraTrees ensemble, and RMZ 10-feature Inductive Venn-Abers (`[p0, p1]`) uncertainty-penalized Kelly calibrator. |
| `portfolio.py` & `portfolio_v2.py` | Cash-constrained (`1x` equity, zero leverage), sector-capped (`max 2/sector`) portfolio engines including Grossman-Zhou 10% max-drawdown surplus compounding. |
| `stats.py` | Wilson / monthly-block bootstrap confidence intervals, Deflated Sharpe Ratio (DSR), Sortino, Calmar, Profit Factor, and paired diff significance tests. |
| `trained_engine.py` | Trains, freezes, and verifies yearly expanding `joblib` artifacts (`models/frozen_engine_v2/`). |

### Web Server & Frontend (`dz-engine/webapp/` & `old-webapp/frontend/`)
| Component / Endpoint | Responsibility |
|---|---|
| `webapp/app.py` | Flask entry point on `:5055`: serves React production bundle (`/`), runs live 503-stock scans (`POST /api/scan`), and executes interactive Grossman-Zhou simulations (`POST /api/simulate`). |
| `webapp/api_v2.py` | Blueprint serving `/api/health`, `/api/research`, `/api/macro`, `/api/symbols`, `/api/candles`, and `/api/trades`, plus LOO nearest-neighbor setup explainability (`build_setup_insights`). |
| `frontend/src/pages/Landing.tsx` | Motion-enhanced overview showcasing 10-iteration results, universe scale, and navigation to Desk & Research Lab. |
| `frontend/src/pages/Desk.tsx` | Live Trading Desk combining TradingView Lightweight Charts (`CandleChart`), India macro telemetry strip, `LiveSetups`, `MLInsights`, `TradeCalculator`, `TradesTable`, and `Baselines`. |
| `frontend/src/pages/Research.tsx` | 10-Iteration Research Lab with 12-row progression table, `EquityChart`, live `PortfolioSimulator`, `MacroRegimeChart`, `IndependentAuditPanel`, combo/yearly tables, and dual-sleeve model weights. |

---

## 6. REST API Contract Summary

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Engine readiness, universe count (`503`), frozen model status, and active data cache mode. |
| `GET` | `/api/research` | Complete 10-iteration metrics (`wf_2023_2025`, `holdout_2026`, `combined_2023_2026`, `live_q4_2026`), combo/yearly splits, Base3 & RMZ weights, calibration quintiles, macro timeline, and unmodified `independent_audit`. |
| `GET` | `/api/macro` | Latest India VIX, NIFTY RV20, IV/RV VRP, NSE-500 breadth, and macro stress timeline (`2021–2026-12`). |
| `GET` | `/api/symbols?q=` | Autocomplete search across all 503 NSE tickers and mapped NIFTY sectors. |
| `GET` | `/api/candles?symbol=&interval=&combo=` | Cached OHLCV bars (`15m`, `60m`, `2h`, `1d`) plus visible `ltf_zones` and `htf_zones` (including `RMZ` daily zones). |
| `GET` | `/api/trades?combo=&iter=&limit=` | Filterable OOS trade ledger across `iter0..iter10` and `all/dit15/wit/mit/rmz`. |
| `POST` | `/api/scan` | Live 503-stock Numba JIT scan scored by frozen `iter10_pre2026.joblib` (`ALL`, `DIT15`, `WIT`, `MIT`, `RMZ`). |
| `POST` | `/api/simulate` | Dynamic portfolio replay for any `iter_id`, `capital`, `risk_scale`, `max_sector_concurrent`, and `compounding` toggle. |
