/** Live 10-Iteration research, macro regime, audit, simulator & scanner data layer. */
import type { IterId } from './api'

export type ComboKey = 'DIT15' | 'WIT' | 'MIT' | 'RMZ'

export interface IterSummaryRow {
  id: IterId
  label: string
  n: number
  taken: number
  win_pct: number
  ci: string
  ci_lo: number | null
  ci_hi: number | null
  gross_r: number
  net_r: number
  net_rs: number
  total_ret_pct: number
  cagr_pct: number
  sharpe: number
  sortino: number
  max_dd: number
  calmar: number
  pf: number
  dsr: number
  runtime_s: number
  dates?: string[]
  equity_curve?: number[]
  drawdown_curve?: number[]
}

export interface ComboStatRow {
  combo: ComboKey | 'ALL'
  n: number
  wins: number
  win_pct: number
  ci_lo: number | null
  ci_hi: number | null
  gross_r: number | null
  net_r: number | null
  net_rs: number
}

export interface PairedDiff {
  vs_iter0_win_ci: [number, number]
  vs_iter0_netr_ci: [number, number]
  vs_iter5_win_ci?: [number, number]
  vs_iter5_netr_ci?: [number, number]
  vs_iter0b_win_ci?: [number, number]
  vs_iter0b_netr_ci?: [number, number]
}

export interface FeatureWeight {
  feature: string
  label?: string
  lr_weight: number
  et_importance?: number
}

export interface CalibrationBin {
  bin: number
  n: number
  pred_win_pct: number
  actual_win_pct: number
  avg_net_r: number
  avg_exp_r: number
}

export interface YearlyMetric {
  n: number
  win_pct: number
  net_r: number
  net_rs: number
}

export interface YearlyRow {
  year: number
  iter0: YearlyMetric
  iter4?: YearlyMetric
  iter5: YearlyMetric
  iter9?: YearlyMetric
  iter10?: YearlyMetric
}

export interface Similar {
  ticker: string
  entry_time: string
  type: string
  win: number
  r: number
  year?: number
  era: string
  distance: number
}

export interface Feature {
  name: string
  label: string
  value: number
  pct: number
  contribution: number
}

export interface Insight {
  available: boolean
  reason?: string
  model_desc?: string
  similar?: Similar[]
  similar_win_rate?: number
  similar_avg_r?: number
  unusual?: boolean
  novelty_pct?: number
  features?: Feature[]
}

export interface Setup {
  ticker: string
  strategy: ComboKey
  status: string
  type: 'demand' | 'supply'
  entry: number
  stop: number
  target: number
  rr_target: number
  price: number
  dist_pct: number
  risk_pct: number
  cost_in_r: number
  sector: string
  trend_state: string
  p_hat: number
  p_va?: number
  va_uncert?: number
  va_p0?: number
  va_p1?: number
  exp_net_r: number
  kelly_frac: number
  yz_impulse_z: number
  overlap_frac: number
  legout_rvol?: number
  vol_conviction?: number
  dir_res_mom_126?: number
  dir_52w_anchor?: number
  bns_jump_ratio_20?: number
  vrp_z?: number
  macro_stress_score?: number
  has_htf?: boolean
  htf_proximal: number | null
  htf_distal: number | null
  ltf_proximal: number
  ltf_distal: number
  htf_formed_at: string | null
  ltf_formed_at: string
  htf_base_start?: string | null
  ltf_base_start?: string | null
  as_of: string
  insight: Insight | null
}

export interface MacroPoint {
  date: string
  nifty: number | null
  india_vix: number | null
  nifty_rv20: number | null
  iv_rv_ratio: number | null
  vrp_z: number | null
  macro_stress_score: number | null
  fx_stress_21d: number | null
  crude_shock_21d: number | null
  breadth_50dma: number | null
  barroso_vol_ratio: number | null
  dm_crash: number
}

export interface LatestMacro {
  as_of?: string
  nifty?: number | null
  india_vix?: number | null
  nifty_rv20?: number | null
  iv_rv_ratio?: number | null
  vrp_z?: number | null
  macro_stress_score?: number | null
  breadth_50dma?: number | null
  barroso_vol_ratio?: number | null
  dm_crash?: number
}

export interface LiveWindowStats {
  version: string
  compounding: boolean
  window: string
  taken: number
  open_trades: number
  win_pct: number
  win_ci: string
  gross_r: number
  net_r: number
  net_pnl: number
  total_return_pct: number
  cagr_pct: number
  sharpe: number
  sortino: number
  max_dd_pct: number
  calmar: number
  profit_factor: number
  dsr_prob: number
}

export interface AuditRunMetrics {
  taken: number
  win_pct: number
  mean_r_gross: number
  mean_r_net: number
  sum_rs_net: number
  cagr_pct: number
  cost_check_max_err: number
  total_cost_rs: number
  max_deployed_pct_eq: number
  cash_violation_count: number
  sector_violation_count: number
  realized_sharpe: number
  realized_max_dd_pct: number
  realized_calmar: number
  realized_dsr: number
  mtm_sharpe: number
  mtm_sortino: number
  mtm_max_dd_pct: number
  mtm_calmar: number
  mtm_dsr: number
  profit_factor: number
  open_trades_engine: number
  t1_and_split_audit: {
    timestamp_order_violations: number
    max_t1_factor_diff: number
    max_t1_macro_diff: number
    max_t1_vol_diff: number
    split_cross_hits: number
  }
  by_combo: Record<string, { n: number; win_pct: number; mean_r_net: number; sum_rs_net: number }>
}

export interface AuditPairedStats {
  n_months: number
  obs_win_diff_pp: number
  win_diff_ci95: [number, number]
  p_win_one_sided: number
  obs_r_net_diff: number
  r_net_diff_ci95: [number, number]
  p_r_net_one_sided: number
  obs_net_pnl_diff_rs: number
  net_pnl_diff_ci95: [number, number]
  p_pnl_one_sided: number
}

export interface IndependentAuditData {
  artifact_audit: {
    embargo_days: number
    folds: Record<string, { cutoff: string; base3_n: number; base3_purged_ok: boolean; rmz_n: number; rmz_purged_ok: boolean }>
  }
  windows: Record<string, {
    iter5: AuditRunMetrics
    iter10_nocomp: AuditRunMetrics
    iter10_comp: AuditRunMetrics
    paired_iter10_nocomp_vs_iter5: AuditPairedStats
    paired_iter10_comp_vs_iter5: AuditPairedStats
  }>
}

export interface ResearchData {
  generated_at: string
  universe_size: number
  initial_capital: number
  cost_round_trip_pct: number
  runtimes: Record<string, number>
  summary: {
    wf_2023_2025: IterSummaryRow[]
    holdout_2026: IterSummaryRow[]
    combined_2023_2026: IterSummaryRow[]
  }
  live_q4_2026?: {
    iter5: LiveWindowStats
    iter10_fixed: LiveWindowStats
    iter10_compound: LiveWindowStats
  }
  paired_diff: PairedDiff
  combo_breakdown: { id: string; label: string; combo: ComboKey; n: number; win_pct: number; net_r: number; net_rs: number }[]
  side_breakdown: { id: string; label: string; side: 'demand' | 'supply'; n: number; win_pct: number; net_r: number; net_rs: number }[]
  yearly_progression: YearlyRow[]
  feature_weights: FeatureWeight[]
  rmz_feature_weights?: FeatureWeight[]
  calibration_bins: CalibrationBin[]
  combo_windows: Record<
    string,
    {
      wf_2023_2025: ComboStatRow[]
      holdout_2026: ComboStatRow[]
      combined_2023_2026: ComboStatRow[]
    }
  >
  pool_accounting: {
    candidates: number
    kept: number
    dropped: number
    iter10_candidates?: number
    iter10_kept?: number
    iter10_dropped?: number
  }
  history_rows: number
  history_by_strategy: Record<string, { n: number; win_rate: number; avg_r: number }>
  independent_audit?: IndependentAuditData | null
  latest_macro?: LatestMacro
  macro_regime_timeline?: MacroPoint[]
}

export interface SimResponse {
  taken: number
  skipped_capital: number
  skipped_sector: number
  net_pnl: number
  total_return_pct: number
  cagr_pct: number
  sharpe: number
  sortino: number
  max_dd_pct: number
  calmar: number
  profit_factor: number
  dsr_prob: number
  dates?: string[]
  equity_curve?: number[]
  drawdown_curve?: number[]
}

let researchCache: Promise<ResearchData | null> | null = null

export const loadResearch = (): Promise<ResearchData | null> =>
  (researchCache ??= fetch('/api/research')
    .then(async (r) => {
      if (!r.ok) return null
      const t = await r.text()
      return !/^\s*<!doctype/i.test(t) ? (JSON.parse(t) as ResearchData) : null
    })
    .catch(() => null))

export async function runSimulation(
  params: { iter_id: IterId; capital: number; risk_scale: number; max_sector_concurrent: number; compounding: boolean },
  signal?: AbortSignal,
): Promise<SimResponse | null> {
  try {
    const res = await fetch('/api/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
      signal,
    })
    if (!res.ok) return null
    return (await res.json()) as SimResponse
  } catch {
    return null
  }
}

interface RawScanSetup {
  combo: ComboKey
  ticker: string
  sector: string
  type: 'demand' | 'supply'
  state: string
  last_close: number
  entry_price: number
  stop: number
  target: number
  rr_target: number
  risk_pct: number
  dist_pct?: number
  cost_in_r: number
  yz_impulse_z: number
  overlap_frac: number
  trend_state: string
  p_hat: number
  p_va?: number
  va_uncert?: number
  va_p0?: number
  va_p1?: number
  exp_net_r: number
  kelly_frac: number
  legout_rvol?: number
  vol_conviction?: number
  dir_res_mom_126?: number
  dir_52w_anchor?: number
  bns_jump_ratio_20?: number
  vrp_z?: number
  macro_stress_score?: number
  formed_at: string
  ltf_formed_at?: string
  htf_formed_at?: string | null
  ltf_base_start?: string | null
  htf_base_start?: string | null
  has_htf?: boolean
  ltf_proximal?: number
  ltf_distal?: number
  htf_proximal?: number | null
  htf_distal?: number | null
  as_of?: string
  insight?: Insight | null
}

function normalizeSetup(raw: RawScanSetup): Setup {
  const ticker = raw.ticker.replace(/\.NS$/i, '')
  const distPct = raw.dist_pct ?? (raw.last_close > 0 ? ((raw.entry_price - raw.last_close) / raw.last_close) * 100 : 0)
  const hasHtf = raw.has_htf ?? (raw.combo !== 'RMZ' && raw.htf_proximal != null && raw.htf_distal != null)
  return {
    ticker,
    strategy: raw.combo,
    status: raw.state,
    type: raw.type,
    entry: raw.entry_price,
    stop: raw.stop,
    target: raw.target,
    rr_target: raw.rr_target,
    price: raw.last_close,
    dist_pct: distPct,
    risk_pct: raw.risk_pct,
    cost_in_r: raw.cost_in_r,
    sector: raw.sector,
    trend_state: raw.trend_state,
    p_hat: raw.p_hat,
    p_va: raw.p_va,
    va_uncert: raw.va_uncert,
    va_p0: raw.va_p0,
    va_p1: raw.va_p1,
    exp_net_r: raw.exp_net_r,
    kelly_frac: raw.kelly_frac,
    yz_impulse_z: raw.yz_impulse_z,
    overlap_frac: raw.overlap_frac,
    legout_rvol: raw.legout_rvol,
    vol_conviction: raw.vol_conviction,
    dir_res_mom_126: raw.dir_res_mom_126,
    dir_52w_anchor: raw.dir_52w_anchor,
    bns_jump_ratio_20: raw.bns_jump_ratio_20,
    vrp_z: raw.vrp_z,
    macro_stress_score: raw.macro_stress_score,
    has_htf: hasHtf,
    htf_proximal: hasHtf ? (raw.htf_proximal ?? null) : null,
    htf_distal: hasHtf ? (raw.htf_distal ?? null) : null,
    ltf_proximal: raw.ltf_proximal ?? raw.entry_price,
    ltf_distal: raw.ltf_distal ?? raw.stop,
    htf_formed_at: hasHtf ? (raw.htf_formed_at ?? null) : null,
    ltf_formed_at: raw.ltf_formed_at ?? raw.formed_at,
    htf_base_start: hasHtf ? (raw.htf_base_start ?? raw.htf_formed_at ?? null) : null,
    ltf_base_start: raw.ltf_base_start ?? raw.ltf_formed_at ?? raw.formed_at,
    as_of: raw.as_of ?? raw.formed_at,
    insight: raw.insight ?? null,
  }
}

export async function scanSetups(
  combo: 'ALL' | ComboKey = 'ALL',
  opts?: { force?: boolean; signal?: AbortSignal },
): Promise<{ scanned: number; count: number; setups: Setup[]; error?: string }> {
  try {
    const res = await fetch('/api/scan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ combo, limit: 40, force: Boolean(opts?.force) }),
      signal: opts?.signal,
    })
    if (!res.ok) {
      return { scanned: 0, count: 0, setups: [], error: `Scanner returned HTTP ${res.status}` }
    }
    const data = (await res.json()) as { scanned: number; count: number; setups: RawScanSetup[] }
    return {
      scanned: data.scanned,
      count: data.count,
      setups: (data.setups ?? []).map(normalizeSetup),
    }
  } catch (e) {
    if (opts?.signal?.aborted) throw e
    return {
      scanned: 0,
      count: 0,
      setups: [],
      error: 'Scanner unavailable. Start the engine API with: python webapp/app.py from dz-engine/',
    }
  }
}

export const COMBO_LABEL: Record<ComboKey, string> = {
  DIT15: 'Daily + 15m',
  WIT: 'Weekly + 2h',
  MIT: 'Monthly + daily',
  RMZ: 'Daily ResMom Leader',
}

/** Naive exchange-time string -> UTC seconds, the same encoding the chart uses for candle times. */
export const toChartTime = (s: string | null | undefined): number | null => {
  if (!s) return null
  const trimmed = s.trim()
  if (!trimmed || trimmed.toLowerCase() === 'nan' || trimmed.toLowerCase() === 'none') return null
  const [d, t = '00:00'] = trimmed.split(/[ T]/)
  const [y, m, dd] = d.split('-').map(Number)
  const [h, mi] = t.split(':').map(Number)
  return Number.isFinite(y) && Number.isFinite(m) && Number.isFinite(dd)
    ? Date.UTC(y, m - 1, dd, Number.isFinite(h) ? h : 0, Number.isFinite(mi) ? mi : 0) / 1000
    : null
}
