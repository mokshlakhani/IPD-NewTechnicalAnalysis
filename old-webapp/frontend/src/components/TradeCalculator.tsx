import { ArrowCounterClockwise } from '@phosphor-icons/react'
import { useState } from 'react'
import Segmented from './Segmented'
import { GZ_BASE_RISK_PCT, MAX_LOSS_PER_TRADE, REWARD_RISK, inr, parseNum, planTrade, type SizingMode, type ZoneType } from '../lib/sizing'

interface Props {
  type: ZoneType
  entry: string
  stop: string
  rr?: number
  lastPrice: number | null
  onType: (t: ZoneType) => void
  onEntry: (v: string) => void
  onStop: (v: string) => void
  onReset: () => void
}

const field =
  'num w-full rounded-lg border border-line bg-bg px-3 py-2.5 text-fg outline-none transition-colors duration-200 focus:border-accent'

export default function TradeCalculator({ type, entry, stop, rr = REWARD_RISK, lastPrice, onType, onEntry, onStop, onReset }: Props) {
  const [mode, setMode] = useState<SizingMode>('gz_compound')
  const [capStr, setCapStr] = useState('300000')
  const capital = Math.max(50000, Number.isFinite(parseNum(capStr)) ? parseNum(capStr) : 300000)
  const plan = planTrade(type, parseNum(entry), parseNum(stop), rr, { mode, portfolioCapital: capital })

  return (
    <section className="rounded-2xl glass p-5" aria-labelledby="calc-h">
      <div className="mb-3 flex items-center justify-between">
        <h2 id="calc-h" className="font-semibold">
          Trade levels &amp; sizing
        </h2>
        <button
          type="button"
          onClick={onReset}
          disabled={lastPrice === null}
          className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1 text-xs text-dim transition-colors duration-200 hover:text-fg disabled:opacity-40"
        >
          <ArrowCounterClockwise size={14} aria-hidden="true" /> Use last price
        </button>
      </div>

      <Segmented
        label="Sizing rule"
        className="mb-3 [&>button]:flex-1"
        itemClassName="py-1.5 text-xs"
        value={mode}
        onChange={setMode}
        options={[
          { id: 'gz_compound', label: 'Iter 10 (0.40% Eq)' },
          { id: 'fixed', label: 'Fixed Rs 1,000' },
        ]}
      />

      <Segmented
        kind="radio"
        label="Zone type"
        className="mb-3 [&>button]:flex-1"
        itemClassName="py-2"
        value={type}
        onChange={onType}
        options={[
          { id: 'demand', label: 'Demand (buy)' },
          { id: 'supply', label: 'Supply (sell)' },
        ]}
      />

      <div className="grid grid-cols-2 gap-3">
        <label className="block text-sm text-dim">
          Entry
          <input className={`${field} mt-1`} inputMode="decimal" value={entry} onChange={(e) => onEntry(e.target.value)} />
        </label>
        <label className="block text-sm text-dim">
          Stop
          <input className={`${field} mt-1`} inputMode="decimal" value={stop} onChange={(e) => onStop(e.target.value)} />
        </label>
      </div>

      {mode === 'gz_compound' && (
        <label className="mt-3 block text-xs text-dim">
          Account equity (Rs)
          <input className={`${field} mt-1 py-1.5 text-sm`} inputMode="decimal" value={capStr} onChange={(e) => setCapStr(e.target.value)} />
        </label>
      )}

      <div className="mt-4 min-h-[168px]" aria-live="polite">
        {plan.valid ? (
          <dl className="grid grid-cols-2 gap-x-4 gap-y-3 text-sm">
            <Out label={`Target (${rr}:1)`} value={inr(plan.target, 2)} tone="gain" />
            <Out label="Risk per share" value={inr(plan.risk, 2)} />
            <Out label="Shares" value={inr(plan.shares)} />
            <Out label="Capital used" value={`Rs ${inr(plan.capitalUsed)}`} />
            <Out label="Worst case" value={`-Rs ${inr(plan.maxLoss)}`} tone="loss" />
            <Out label="If target hit" value={`+Rs ${inr(plan.maxGain)}`} tone="gain" />
          </dl>
        ) : (
          <p className="text-sm text-loss">{plan.reason}</p>
        )}
      </div>

      <p className="mt-2 text-xs leading-relaxed text-dim">
        {mode === 'gz_compound'
          ? `Iter 10 Grossman-Zhou sizing: base risk ${(GZ_BASE_RISK_PCT * 100).toFixed(2)}% of Rs ${inr(capital)} = Rs ${inr(plan.budgetRisk)} before DD/macro modulation.`
          : `Fixed baseline sizing: max planned loss Rs ${inr(MAX_LOSS_PER_TRADE)} per trade (Rs 1,00,000 per sleeve). Gaps can exceed the stop distance.`}
      </p>
    </section>
  )
}

function Out({ label, value, tone }: { label: string; value: string; tone?: 'gain' | 'loss' }) {
  return (
    <div>
      <dt className="text-xs text-dim">{label}</dt>
      <dd className={`num mt-0.5 text-base ${tone === 'gain' ? 'text-accent' : tone === 'loss' ? 'text-loss' : 'text-fg'}`}>{value}</dd>
    </div>
  )
}
