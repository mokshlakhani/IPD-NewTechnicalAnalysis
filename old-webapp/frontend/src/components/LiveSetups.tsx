import { ArrowsClockwise } from '@phosphor-icons/react'
import { useEffect, useState } from 'react'
import { scanSetups, type Setup } from '../lib/research'
import Segmented from './Segmented'

const COMBOS = ['ALL', 'DIT15', 'WIT', 'MIT', 'RMZ'] as const
type ScanCombo = (typeof COMBOS)[number]

interface ScanState {
  combo: ScanCombo
  rows: Setup[]
  scanned: number
  error: string | null
}

export default function LiveSetups({ selected, onPick }: { selected: Setup | null; onPick: (s: Setup) => void }) {
  const [combo, setCombo] = useState<ScanCombo>('ALL')
  const [rescanSeq, setRescanSeq] = useState(0)
  const [loadedSeq, setLoadedSeq] = useState(-1)
  const [state, setState] = useState<ScanState | null>(null)

  useEffect(() => {
    const ac = new AbortController()
    const force = rescanSeq > 0
    scanSetups(combo, { force, signal: ac.signal })
      .then((res) => {
        if (ac.signal.aborted) return
        setState({
          combo,
          rows: res.setups,
          scanned: res.scanned,
          error: res.error ?? null,
        })
        setLoadedSeq(rescanSeq)
      })
      .catch(() => undefined)
    return () => ac.abort()
  }, [combo, rescanSeq])

  const scanning = state === null || state.combo !== combo || loadedSeq !== rescanSeq
  const rows = state?.rows ?? null
  const scanned = state?.scanned ?? 0
  const error = state?.error ?? null

  return (
    <section className="rounded-2xl glass p-5" aria-labelledby="setups-h">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 id="setups-h" className="font-semibold">
            Live Scanner (Iter 10 Frozen Engine)
          </h2>
          <span className="text-xs text-dim">
            {rows?.[0] ? `Cached NSE Extended · ${rows[0].as_of} · ${scanned} stocks` : scanned > 0 ? `Scanned ${scanned} stocks` : ''}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <Segmented
            label="Scanner combo"
            value={combo}
            onChange={setCombo}
            options={COMBOS.map((c) => ({ id: c, label: c === 'ALL' ? 'All' : c }))}
          />
          <button
            type="button"
            disabled={scanning}
            onClick={() => setRescanSeq((n) => n + 1)}
            className="inline-flex items-center gap-1 rounded-lg border border-line bg-bg px-2.5 py-1.5 text-xs text-dim transition-colors duration-200 hover:text-fg disabled:opacity-40"
            title="Re-run live MTF & RMZ scan over cached universe"
          >
            <ArrowsClockwise size={14} className={scanning ? 'animate-spin' : ''} aria-hidden="true" />
            Rescan
          </button>
        </div>
      </div>
      <p className="mt-1 text-xs leading-relaxed text-dim">
        Approaching means price is nearing a fresh matched or RMZ zone; reacting means the latest bar tapped it. Scored by frozen pre-2026 models.
      </p>

      {scanning && rows === null ? (
        <p className="mt-3 text-sm text-dim" aria-busy="true">
          Scanning cached NSE universe ({combo})…
        </p>
      ) : error ? (
        <p className="mt-3 text-sm text-loss" role="alert">
          {error}
        </p>
      ) : !rows || rows.length === 0 ? (
        <p className="mt-3 text-sm text-dim">
          No qualifying live {combo === 'ALL' ? 'MTF/RMZ' : combo} setups on the latest cached bar ({scanned || 503} stocks scanned).
        </p>
      ) : (
        <div tabIndex={0} role="region" aria-label="Live scanner setups" className={`mt-3 overflow-x-auto transition-opacity duration-200 ${scanning ? 'opacity-60' : ''}`}>
          <table className="w-full min-w-[580px] text-sm">
            <caption className="sr-only">Live scanner setups</caption>
            <thead className="text-left text-xs text-dim">
              <tr>
                <th className="py-2 pr-3 font-medium">Ticker</th>
                <th className="py-2 pr-3 font-medium">Sleeve</th>
                <th className="py-2 pr-3 font-medium">Zone</th>
                <th className="py-2 pr-3 text-right font-medium">Entry</th>
                <th className="py-2 pr-3 text-right font-medium">Distance</th>
                <th className="py-2 pr-3 text-right font-medium">Win prob</th>
                <th className="py-2 pr-2 text-right font-medium">Exp R</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line/60">
              {rows.map((s) => {
                const on = selected?.ticker === s.ticker && selected?.strategy === s.strategy && selected?.entry === s.entry
                const unc = s.va_uncert ? Math.round(s.va_uncert * 50) : 0
                return (
                  <tr
                    key={`${s.ticker}-${s.strategy}-${s.entry}`}
                    tabIndex={0}
                    aria-selected={on}
                    onClick={() => onPick(s)}
                    onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), onPick(s))}
                    className={`cursor-pointer transition-colors duration-150 hover:bg-white/[0.04] focus-visible:bg-white/[0.06] ${on ? 'bg-accent/10' : ''}`}
                  >
                    <td className="py-2.5 pl-1 pr-3 font-medium">{s.ticker}</td>
                    <td className="py-2.5 pr-3">
                      <span className={s.strategy === 'RMZ' ? 'rounded bg-accent/15 px-1.5 py-0.5 text-xs text-accent' : 'text-dim'}>{s.strategy}</span>
                    </td>
                    <td className="py-2.5 pr-3">
                      <span className={s.type === 'demand' ? 'text-accent' : 'text-loss'}>{s.type}</span>
                      <span className="ml-1.5 rounded-full bg-muted px-1.5 py-0.5 text-[11px] text-dim">{s.status}</span>
                    </td>
                    <td className="num py-2.5 pr-3 text-right">{s.entry.toLocaleString('en-IN', { maximumFractionDigits: 2 })}</td>
                    <td className="num py-2.5 pr-3 text-right text-dim">
                      {s.dist_pct > 0 ? '+' : ''}
                      {s.dist_pct.toFixed(1)}%
                    </td>
                    <td className="num py-2.5 pr-3 text-right">
                      {Math.round(s.p_hat * 100)}%
                      {unc > 0 && <span className="ml-1 text-[10px] text-dim">±{unc}%</span>}
                    </td>
                    <td className={`num py-2.5 pr-2 text-right ${s.exp_net_r >= 0 ? 'text-accent' : 'text-loss'}`}>
                      {s.exp_net_r >= 0 ? '+' : ''}
                      {s.exp_net_r.toFixed(2)}R
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
