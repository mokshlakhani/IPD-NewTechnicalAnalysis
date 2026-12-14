export type Interval = '15m' | '60m' | '2h' | '1d'
export type IterId =
  | 'iter0'
  | 'iter0b'
  | 'iter1'
  | 'iter2'
  | 'iter3'
  | 'iter4'
  | 'iter5'
  | 'iter6'
  | 'iter7'
  | 'iter8'
  | 'iter9'
  | 'iter10'

export interface Candle {
  time: number
  open: number
  high: number
  low: number
  close: number
}

export interface ApiZone {
  role: 'ltf' | 'htf'
  tf?: string
  type: 'demand' | 'supply'
  proximal: number
  distal: number
  formed_at: string
  base_start: string
  tested_at: string | null
  fresh: boolean
  is_entry?: boolean
  strength: number
  yz_impulse_z: number | null
  yz_coil_ratio: number | null
  osler_nudged: boolean
}

export interface CandleResult {
  candles: Candle[]
  source: 'engine'
  as_of?: string
  ltf_zones?: ApiZone[]
  htf_zones?: ApiZone[]
}

export interface SymbolHit {
  symbol: string
  name: string
}

export interface TradeRow {
  ticker?: string
  combo?: string
  sector?: string
  type?: string
  entry_time?: string
  fill_time?: string | null
  exit_time?: string | null
  entry_price?: number
  fill_price?: number | null
  stop?: number
  target?: number
  exit_price?: number | null
  exit_detail?: string | null
  rr_target?: number
  outcome?: string
  r?: number
  r_net?: number
  r_gross?: number
  rs_net?: number
  sim_rs_net?: number | null
  split?: string
  year?: number
  htf_formed_at?: string | null
  ltf_formed_at?: string | null
  p_hat?: number | null
  p_va?: number | null
  va_uncert?: number | null
  exp_net_r?: number | null
  kelly_frac?: number | null
  trend_state?: string | null
  cost_in_r?: number | null
  yz_impulse_z?: number | null
  overlap_frac?: number | null
  legout_rvol?: number | null
  vol_conviction?: number | null
  dir_res_mom_126?: number | null
  dir_52w_anchor?: number | null
  bns_jump_ratio_20?: number | null
  vrp_z?: number | null
  macro_stress_score?: number | null
  gz_surplus_mult?: number | null
  sim_scale?: number | null
}

export interface TradesResult {
  combo: string
  iter: IterId
  source: string | null
  total: number
  rows: TradeRow[]
  error: string | null
}

export class SymbolError extends Error {}

export const FALLBACK_SYMBOLS: SymbolHit[] = [
  'RELIANCE', 'TCS', 'INFY', 'HDFCBANK', 'ICICIBANK', 'SBIN', 'ITC', 'LT', 'BHARTIARTL', 'HINDUNILVR',
].map((symbol) => ({ symbol, name: symbol }))

export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { signal })
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = body.detail ?? body.error ?? detail
    } catch {
      /* body was not JSON */
    }
    throw new ApiError(typeof detail === 'string' ? detail : res.statusText, res.status)
  }
  return res.json() as Promise<T>
}

const DAYS: Record<Interval, number> = { '15m': 25, '60m': 90, '2h': 180, '1d': 500 }

interface CandleApiResponse {
  symbol: string
  ticker: string
  interval: Interval
  combo: string
  as_of: string
  candles: Candle[]
  ltf_zones?: ApiZone[]
  htf_zones?: ApiZone[]
}

export interface CandleFetchOpts {
  combo?: string
  entryTime?: string
  exitTime?: string
  ltfFormedAt?: string
  htfFormedAt?: string
  tradeType?: 'demand' | 'supply'
  entryPrice?: number
  stop?: number
}

export async function fetchCandles(
  symbol: string,
  interval: Interval,
  signal?: AbortSignal,
  opts?: CandleFetchOpts,
): Promise<CandleResult> {
  try {
    const q = new URLSearchParams({ symbol, interval, days: String(DAYS[interval]) })
    if (opts?.combo) q.set('combo', opts.combo)
    if (opts?.entryTime) q.set('entry_time', opts.entryTime)
    if (opts?.exitTime) q.set('exit_time', opts.exitTime)
    if (opts?.ltfFormedAt) q.set('ltf_formed_at', opts.ltfFormedAt)
    if (opts?.htfFormedAt) q.set('htf_formed_at', opts.htfFormedAt)
    if (opts?.tradeType) q.set('trade_type', opts.tradeType)
    if (opts?.entryPrice != null) q.set('entry_price', String(opts.entryPrice))
    if (opts?.stop != null) q.set('stop', String(opts.stop))
    const data = await getJson<CandleApiResponse>(`/api/candles?${q}`, signal)
    if (!data.candles.length) throw new Error('Engine returned no cached bars for this range.')
    return {
      candles: data.candles,
      source: 'engine',
      as_of: data.as_of,
      ltf_zones: data.ltf_zones ?? [],
      htf_zones: data.htf_zones ?? [],
    }
  } catch (e) {
    if (signal?.aborted) throw e
    if (e instanceof ApiError && e.status === 404) {
      throw new SymbolError(`${symbol} is not in the cached NSE universe. Check the spelling.`)
    }
    throw new SymbolError(
      e instanceof Error ? e.message : 'Engine API unreachable. Start Flask (python3 webapp/app.py from dz-engine/).',
    )
  }
}

export async function searchSymbols(q: string, signal?: AbortSignal): Promise<SymbolHit[]> {
  try {
    return await getJson<SymbolHit[]>(`/api/symbols?${new URLSearchParams({ q })}`, signal)
  } catch {
    const needle = q.trim().toUpperCase()
    return FALLBACK_SYMBOLS.filter((s) => s.symbol.includes(needle))
  }
}

export async function fetchTrades(combo: string, iter: IterId = 'iter10', signal?: AbortSignal): Promise<TradesResult> {
  try {
    const q = new URLSearchParams({ combo, iter, limit: '500' })
    return await getJson<TradesResult>(`/api/trades?${q}`, signal)
  } catch (e) {
    if (signal?.aborted) throw e
    return {
      combo,
      iter,
      source: null,
      total: 0,
      rows: [],
      error: 'The engine API is not reachable. Start it with: python3 webapp/app.py from dz-engine/',
    }
  }
}
