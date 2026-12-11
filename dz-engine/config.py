"""Constants only. Defaults taken from legacy/handoff/handoff/RULES.md; verified against legacy code."""

# Rule flags
RULE_TREND_RECHECK_AT_ENTRY = True
RULE1_LEGOUT_BEYOND_LEGIN_LTF = True
RULE_WICK_FRESHNESS_HTF = True

# Base logic V2 (src/base_candles.py) is the default since 2 Oct 2026 (user decision on chart judgement).
# BASE_LOGIC_V2 = False reproduces Baseline v1 exactly (legacy base logic, LTF cap 3 truncating); runners: --legacy-base.
BASE_LOGIC_V2 = True

# Base caps (V2 rejects a zone whose base run is longer than the cap; legacy truncated)
LTF_BASE_CAP = 5          # V2 default. Legacy code used 3 (truncating). Override per run with --ltf-cap=N (V2 first tested at 8)
HTF_BASE_CAP = 5
BASE_CAP_MODE = "reject"  # V2 behaviour; legacy was "truncate"

# Impulse / leg
IMPULSE_BODY_ATR_MULT = 1.3
IMPULSE_CLOSE_RANGE_PCT = 0.75
LTF_MAX_LEG_CANDLES = 2

# Base / zone geometry
BASE_BODY_ATR_MULT = 0.5
MIN_ZONE_WIDTH_ATR_MULT = 0.5
DISTAL_BUFFER_ATR_MULT = 0.1

# Matching
MIN_LTF_OVERLAP_FRAC = 0.30

# Sizing
REWARD_RISK = 2.0
MAX_LOSS_PER_TRADE = 1000
CAPITAL = 100000

# Train / holdout
SPLIT_DATE = "2026-01-01"

# Base logic V2 details (src/base_candles.py), user corrections 2 Oct 2026.
# Base candle = not impulsive AND (total wick > BASE_WICK_TO_BODY * body  OR  body <= BASE_BODY_ATR_MULT * ATR).
BASE_WICK_TO_BODY = 0.5
BASE_CANDLE_MAX_RANGE_ATR = 2.5      # a base candle's own high-low range cap, in ATR (MRPL 4.5 bad, CGPOWER 2.7 bad, best good 2.3)
HTF_MAX_BASE_TO_LEG_RANGE = 1.25     # legacy HTF value was 1.5 (MRPL 1.31 and IRCTC 1.34 bad; measured good examples below 1.25)
BASE_EXTENSION_ATR = 0.4             # HTF zone lines: each added base candle may grow the base range by <= this many ATR (legacy 0.15; the run COUNT ignores it)
LTF_LINE_CANDLES = 3                 # LTF zone lines come from the nearest N base candles (= the legacy LTF cap; matches ACC/RVNL/CONCORDBIO lines)
LTF_MAX_BASE_TO_LEG_RANGE = 0.6         # legacy LTF value 0.5; CONCORDBIO daily (user: genuinely very good) is 0.57 once its wicky 3rd candle counts as base
HTF_LEGOUT_CLOSE_BEYOND_BASE_WICK = True  # user rule 2 Oct 2026: on the HTF the legout must CLOSE beyond the base's wick (demand: above the base high, supply: below the base low). Runner: --no-legout-wick turns it off

# Strict HTF profile (opt-in with the runner flag --strict-htf; default OFF), set 2 Oct 2026 so that it removes about 20% of trades:
# measured on the 184 DIT15 cap-5 trades (scripts/htf_legout_calibration.py): this profile removes 21.2% of them.
# Legacy/V2 daily HTF: legout body >= 1.3 x ATR, close in the outer 25% of its range, base range <= 1.25 x legout range.
STRICT_HTF_IMPULSE_BODY_ATR = 1.35    # legout candle body at least 1.35 x ATR (was 1.3)
STRICT_HTF_IMPULSE_CLOSE_POS = 0.78   # legout closes in the outer 22% of its own range (was 25%)
STRICT_HTF_MAX_BASE_TO_LEG_RANGE = 1.25  # unchanged from V2

# WIT review fixes, 8 Oct 2026 (user review of the cap-5 WIT list, docs/RULES.md R36-R41). All OFF by default; opt-in runner flags (scripts/_base_flags.py).
WIT_FIX_BASE_DRIFT_ATR = 0.9      # --base-drift: reject an LTF zone whose base drifts toward the legout by >= this many ATR (last base close minus first base close; KFINTECH 1.00, IRFC 0.99)
WIT_FIX_HTF_BASE_TO_LEG = 0.8     # --htf-base-leg: HTF base range may be at most this x the legout range (was 1.25; LALPATHLAB 0.87 bad, every HTF zone the user called good <= 0.71)

# PERMANENT (user decision 8 Oct 2026, docs/RULES.md R42): HTF base range must be <= this x the HTF legout range, per combo. WIT and DIT15 only; MIT deliberately NOT capped (R5 hurt MIT at every cutoff).
# Active in the WIT / DIT15 runners (scripts/_base_flags.py sets DZ_HTF_COMBO_CAP when the script name contains wit or dit15). --no-htf-cap restores the old behaviour (reproduces older baselines).
HTF_BASE_TO_LEG_BY_COMBO = {"wit": 0.6, "dit15": 0.6}

# Reward-to-risk target per combo (user decision 9 Oct 2026, docs/RULES.md R44). Default REWARD_RISK = 2.0; MIT uses 3.0 (MIT 3R beat 2R: 33 trades, avg R +0.895 vs +0.501, sign-flip p 0.04, chosen after looking, tiny sample); DIT15 and WIT stay at 2R (nothing beat 2R).
# Applied in the MIT runner and the exit scoring; --no-combo-rr restores 2R for MIT (reproduces the older MIT baseline).
REWARD_RISK_BY_COMBO = {"mit": 3.0}

# LTF stop buffer per combo (user decision 9 Oct 2026, docs/RULES.md R46): the LTF zone's distal line sits this many ATR beyond the base far wick (default 0.1 for every combo and role). DIT15 uses 0.2.
# Evidence (same entries re-scored, DIT15 195 trades): 0.2 ATR +0.032 R per trade vs 0.1 [-0.06, +0.11], 2024+ slice +0.082, 2026 holdout +0.075; NOT significant (p 0.21), chosen after trying 5 values. WIT and MIT stay at 0.1 (0.2 was worse on MIT).
# Active in the DIT15 runners (scripts/_base_flags.py sets DZ_COMBO_BUFFER); --no-combo-buffer restores 0.1 (reproduces baselines v4).
DISTAL_BUFFER_ATR_BY_COMBO = {"dit15": 0.2}

# --------------------------------------------------------------------------
# Research Iterations 1-3 Constants (Purged Walk-Forward CV < 2026-01-01)
# Legacy/V2 flags above are untouched so historical baselines remain reproducible.
# --------------------------------------------------------------------------
STRICT_NO_LOOKAHEAD = True           # Iteration 1: trend bars only visible after bar close
PRE_BREAKOUT_ATR = True              # Iteration 1: normalize against atr[leg_start - 1]
SPLIT_GUARD = True                   # Iteration 1: drop trades crossing >35% unadjusted split jumps
GAP_SLIPPAGE_PCT = 0.0015            # Iteration 1: realistic slippage on gap-beyond-stop fills

OSLER_CUSHION = True                 # Iteration 2: push stop past nearby round-number stop cluster
OSLER_NEAR_ATR = 0.15
OSLER_MAX_ADD_ATR = 0.25
IT2_MAX_COST_IN_R = 0.28             # Iteration 2: filter ultra-tight zones where 0.20% cost > 0.28R
IT3_MAX_COST_IN_R = 0.35             # Iteration 3: relaxed pre-filter before continuous meta-labeling
MAX_SECTOR_CONCURRENT = 2            # Iteration 2/3: sector concurrency risk cap

META_C_REG = 0.02                    # Iteration 5: L2 logistic regularization (purged WF-CV)
META_SHRINKAGE = 0.25                # Iteration 5: Empirical-Bayes shrinkage toward hierarchical combo priors
META_EDGE_MIN = 0.00                 # Iteration 5: minimum expected net edge in R
META_RANK_MIN = 0.55                 # Iteration 5: rank-stabilized soft gate to prevent post-bear starvation
META_KELLY_MULT = 1.8                # Iteration 5: fractional Kelly multiplier fused with Barroso/DM vol scaling
META_EMBARGO_DAYS = 5                # Iteration 5: purged CV embargo days
META_USE_UNIQUENESS = True           # Iteration 5: Lopez de Prado Ch. 4 average uniqueness sample weights
META_USE_ENSEMBLE = True             # Iteration 5: 70% L2 Logistic + 30% Shallow ExtraTrees

# Iteration 2-4 Microstructure & Regime Constants
IT2_MAX_CS_SPREAD = 0.012            # Corwin-Schultz 20d effective daily spread cap (120 bps)
IT2_MIN_DIR_STOCK_RS = -0.10         # Jegadeesh-Titman 63d excess return floor vs NIFTY 50
IT3_REGIME_ADAPTIVE_RR = True        # Kaminski-Lo VR(4)+TSMOM adaptive target (+0.5R trend / -0.25R chop)
IT4_USE_BARROSO_VOL = True           # Barroso & Santa-Clara 126d realized vol scaling
IT4_USE_DM_BREADTH = True            # Daniel-Moskowitz bear-vol + NSE-500 breadth throttle

# --------------------------------------------------------------------------
# Research Iterations 6-10 Constants (Locked Strictly on 2023-2025 WF-OOS)
# --------------------------------------------------------------------------
IT6_VOL_TILT_ENABLE = True           # Blume (1994) / GKM (2001) legout_rvol bounded multiplier [0.90, 1.18]
IT7_RMZ_RES_MOM_MIN = 1.40           # Blitz, Huij & Martens (2011) 126d Residual Momentum t-stat floor
IT7_RMZ_52W_MIN = 0.90               # George & Hwang (2004) 52-week high proximity anchor
IT7_RMZ_FIP_MAX = 0.05               # Da, Gurun & Warachka (2014) FIP Information Discreteness ceiling
IT7_RMZ_LEGOUT_RVOL_MIN = 1.20       # GKM (2001) legout volume surge floor
IT7_RMZ_BNS_MAX = 0.40               # Barndorff-Nielsen & Shephard (2004) BNS Jump Ratio ceiling
IT7_RMZ_ALLOW_SUPPLY = False         # Tested & rejected short RMZ (25.8% win, -0.189R)
IT8_RMZ_BASE_RR = 2.5                # Kaminski-Lo / VRP-adaptive base target for RMZ
IT8_RMZ_SCALE_OUT_R = 1.40           # Asymmetric 25% partial profit bank @ +1.40R
IT8_RMZ_SCALE_FRAC = 0.25
IT8_RMZ_BE_LOCK_R = 0.10             # Trailing stop ratchet to +0.10R on remaining 75%
IT8_VRP_ADAPTIVE_RR = True           # Bollerslev, Tauchen & Zhou (2009) India VIX VRP target adaptation
IT8_MACRO_TILT_ENABLE = True         # Rey (2015) FX/Crude/GlobalVIX macro stress tilt [0.85, 1.12]
IT9_VA_KEEP_QUANTILE = 0.85          # Purged 10-feature L2-LR + OOF Inductive Venn-Abers selection quantile
IT9_VA_UNCERT_LAMBDA = 0.15          # Conservative probability p_va - lambda * (p1 - p0)
IT9_VA_KELLY_AMP = 1.35              # Fractional Kelly multiplier on Venn-Abers calibrated edge
IT9_VA_C_REG = 0.05
IT10_BASE_RISK_PCT = 0.0040          # Grossman-Zhou compounding equity risk = 0.40% of W_t
IT10_MAX_DD_BUDGET = 0.10            # Grossman & Zhou (1993) 10% drawdown floor (alpha = 0.90)
IT10_MIN_SURPLUS_MULT = 0.45
IT10_MAX_SINGLE_POS_FRAC = 0.65
IT10_USE_SLEEVE_WEIGHTS = False      # Tested & ablated strictly on <=2025 (uniform parity won)
