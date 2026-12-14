import { useEffect, useState } from 'react'
import { fetchTrades, type IterId, type TradeRow, type TradesResult } from '../lib/api'
import { inr } from '../lib/sizing'
import Segmented from './Segmented'

const COMBOS = ['all', 'dit15', 'wit', 'mit', 'rmz'] as const
const ITERS: { id: IterId; label: string }[] = [
  { id: 'iter10', label: 'Iter 10' },
  { id: 'iter9', label: 'Iter 9' },
  { id: 'iter5', label: 'Iter 5' },
  { id: 'iter0', label: 'Iter 0' },
]

export default function TradesTable({
  selectedTrade,
  onPickTrade,
}: {
  selectedTrade?: TradeRow | null
  onPickTrade?: (row: TradeRow) => void
}) {
  const [combo, setCombo] = useState<(typeof COMBOS)[number]>('all')
  const [iter, setIter] = useState<IterId>('iter10')
  const [loaded, setLoaded] = useState<TradesResult | null>(null)
  const data = loaded?.combo === combo && loaded?.iter === iter ? loaded : null

  useEffect(() => {
    const ac = new AbortController()
    fetchTrades(combo, iter, ac.signal)
      .then(setLoaded)
      .catch(() => undefined)
    return () => ac.abort()
  }, [combo, iter])

  return (
    <section className="rounded-2xl glass p-5" aria-labelledby="trades-h">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="trades-h" className="font-semibold">
          Backtest trades
        </h2>
        <div className="flex flex-wrap items-center gap-2">
          <Segmented label="Iteration" value={iter} onChange={setIter} options={ITERS} itemClassName="text-xs px-2.5 py-1" />
          <Segmented
            label="Combo"
            value={combo}
            onChange={setCombo}
            options={COMBOS.map((c) => ({ id: c, label: c === 'all' ? 'ALL' : c.toUpperCase() }))}
            itemClassName="text-xs px-2.5 py-1"
          />
        </div>
      </div>

      <div className="mt-4" aria-live="polite">
        {data === null ? (
          <p className="py-8 text-sm text-dim">Loading…</p>
        ) : data.error ? (
          <p className="py-8 text-sm leading-relaxed text-loss" role="alert">
            {data.error}
          </p>
        ) : data.rows.length === 0 ? (
          <p className="py-8 text-sm leading-relaxed text-dim">
            No {combo.toUpperCase()} trades in {iter.toUpperCase()}.
          </p>
        ) : (
          <>
            <p className="mb-2 text-xs text-dim">
              {data.total} trades ({iter.toUpperCase()}) · net of 0.20% costs{onPickTrade ? ' · click a row to inspect on chart' : ''}
            </p>
            <div tabIndex={0} role="region" aria-label="Backtest trades ledger" className="max-h-[420px] overflow-auto">
              <table className="w-full min-w-[760px] text-sm">
                <thead className="sticky top-0 z-10 bg-card/95 text-left text-xs text-dim backdrop-blur">
                  <tr>
                    {['Ticker', 'Combo', 'Side', 'Entry time', 'Entry', 'Stop', 'Target', 'Outcome', 'Net R', 'Net Rs'].map((h, i) => (
                      <th key={h} className={`py-2 pr-3 font-medium ${i > 3 ? 'text-right' : ''}`}>
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-line/60">
                  {data.rows.map((r, i) => {
                    const isSelected =
                      Boolean(selectedTrade) &&
                      selectedTrade?.ticker === r.ticker &&
                      selectedTrade?.combo === r.combo &&
                      selectedTrade?.entry_time === r.entry_time
                    return (
                    <tr
                      key={`${r.ticker}-${r.combo}-${r.entry_time}-${i}`}
                      tabIndex={onPickTrade ? 0 : undefined}
                      aria-selected={onPickTrade ? isSelected : undefined}
                      onClick={() => onPickTrade?.(r)}
                      onKeyDown={(e) => {
                        if (onPickTrade && (e.key === 'Enter' || e.key === ' ')) {
                          e.preventDefault()
                          onPickTrade(r)
                        }
                      }}
                      className={
                        onPickTrade
                          ? `cursor-pointer transition-colors duration-150 hover:bg-white/[0.04] ${isSelected ? 'bg-accent/10' : ''}`
                          : ''
                      }
                    >
                      <td className="py-2 pr-3 font-medium">{r.ticker?.replace('.NS', '')}</td>
                      <td className="py-2 pr-3 text-xs text-dim">{r.combo}</td>
                      <td className="py-2 pr-3 capitalize">{r.type}</td>
                      <td className="num py-2 pr-3 text-dim">{r.entry_time?.slice(0, 16)}</td>
                      <td className="num py-2 pr-3 text-right">{r.entry_price != null ? inr(r.entry_price, 2) : ''}</td>
                      <td className="num py-2 pr-3 text-right">{r.stop != null ? inr(r.stop, 2) : ''}</td>
                      <td className="num py-2 pr-3 text-right">{r.target != null ? inr(r.target, 2) : ''}</td>
                      <td className={`py-2 pr-3 text-right ${r.outcome?.toUpperCase() === 'WIN' ? 'text-accent' : r.outcome?.toUpperCase() === 'LOSS' ? 'text-loss' : 'text-dim'}`}>
                        {r.outcome}
                      </td>
                      <td className={`num py-2 pr-3 text-right ${(r.r ?? 0) >= 0 ? 'text-accent' : 'text-loss'}`}>
                        {r.r != null ? `${r.r >= 0 ? '+' : ''}${r.r.toFixed(2)}` : ''}
                      </td>
                      <td className={`num py-2 pr-2 text-right ${(r.rs_net ?? 0) >= 0 ? 'text-accent' : 'text-loss'}`}>
                        {r.rs_net != null ? `${r.rs_net >= 0 ? '+' : '-'}${inr(Math.abs(Math.round(r.rs_net)))}` : ''}
                      </td>
                    </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </section>
  )
}
