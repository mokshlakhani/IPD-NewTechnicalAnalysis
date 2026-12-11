/** Position sizing for Fixed Rs 1,000 base or Iter 10 Grossman-Zhou compounding (0.40% of equity, 1x cash). */
export const MAX_LOSS_PER_TRADE = 1000
export const CAPITAL = 100000
export const REWARD_RISK = 2
export const GZ_BASE_RISK_PCT = 0.004

export type ZoneType = 'demand' | 'supply'
export type SizingMode = 'fixed' | 'gz_compound'

export interface TradePlan {
  valid: boolean
  reason?: string
  risk: number
  target: number
  shares: number
  capitalUsed: number
  maxLoss: number
  maxGain: number
  budgetRisk: number
}

/** Parse what a person types into a price: tolerates thousands separators, spaces and a Rs / rupee prefix. NaN if it is not a number. */
export function parseNum(raw: string): number {
  const t = raw.replace(/rs\.?|\u20b9|,|\s/gi, '')
  return /^-?\d*\.?\d+$/.test(t) ? parseFloat(t) : NaN
}

/** Stops closer than this fraction of the entry cannot be traded after costs and are almost always a typo. */
export const MIN_RISK_FRACTION = 0.0005

export function planTrade(
  type: ZoneType,
  entry: number,
  stop: number,
  rr: number = REWARD_RISK,
  opts?: { mode?: SizingMode; portfolioCapital?: number },
): TradePlan {
  const mode = opts?.mode ?? 'fixed'
  const eq = Math.max(50000, opts?.portfolioCapital ?? 300000)
  const budgetRisk = mode === 'gz_compound' ? eq * GZ_BASE_RISK_PCT : MAX_LOSS_PER_TRADE
  const maxPosCapital = mode === 'gz_compound' ? eq * 0.65 : CAPITAL

  const empty = { risk: 0, target: 0, shares: 0, capitalUsed: 0, maxLoss: 0, maxGain: 0, budgetRisk }
  const bad = (reason: string): TradePlan => ({ valid: false, reason, ...empty })
  if (Number.isNaN(entry) || Number.isNaN(stop)) return bad('Enter an entry and a stop as plain numbers.')
  if (entry <= 0 || stop <= 0) return bad('Entry and stop must both be above zero.')
  const wrongSide = type === 'demand' ? stop >= entry : stop <= entry
  if (wrongSide) return bad(type === 'demand' ? 'A demand trade needs the stop below the entry.' : 'A supply trade needs the stop above the entry.')
  const risk = Math.abs(entry - stop)
  if (risk / entry < MIN_RISK_FRACTION) return bad('The stop is within 0.05% of the entry. That is too tight to trade after costs.')
  const target = type === 'demand' ? entry + rr * risk : entry - rr * risk
  if (target <= 0) return bad(`The stop is so wide that a ${rr}:1 target would fall below zero.`)
  const shares = Math.min(Math.floor(budgetRisk / risk), Math.floor(maxPosCapital / entry))
  if (shares <= 0) return bad(`Risk per share exceeds the Rs ${inr(budgetRisk)} trade risk budget.`)
  return {
    valid: true,
    risk,
    target,
    shares,
    capitalUsed: shares * entry,
    maxLoss: shares * risk,
    maxGain: shares * risk * rr,
    budgetRisk,
  }
}

export const inr = (n: number, digits = 0) =>
  new Intl.NumberFormat('en-IN', { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(n)
