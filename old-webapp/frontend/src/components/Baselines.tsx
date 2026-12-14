import { useEffect, useState } from 'react'
import { COMBO_LABEL, loadResearch, type ComboKey, type IterSummaryRow, type ResearchData } from '../lib/research'
import { inr } from '../lib/sizing'
import Segmented from './Segmented'

type BaseWindow = 'wf_2023_2025' | 'holdout_2026' | 'combined_2023_2026'
type IterView = 'iter10' | 'iter9' | 'iter5'

const WIN_OPTS: { id: BaseWindow; label: string }[] = [
  { id: 'wf_2023_2025', label: 'WF 23–25' },
  { id: 'holdout_2026', label: '2026 HO' },
  { id: 'combined_2023_2026', label: 'Combined' },
]

export default function Baselines() {
  const [research, setResearch] = useState<ResearchData | null | undefined>(undefined)
  const [winId, setWinId] = useState<BaseWindow>('wf_2023_2025')
  const [iterId, setIterId] = useState<IterView>('iter10')

  useEffect(() => {
    loadResearch().then(setResearch)
  }, [])

  if (research === undefined) {
    return (
      <section className="rounded-2xl glass p-5" aria-labelledby="base-h">
        <h2 id="base-h" className="font-semibold">
          Backtest performance
        </h2>
        <p className="mt-3 text-sm text-dim">Loading engine summary…</p>
      </section>
    )
  }

  if (research === null) {
    return (
      <section className="rounded-2xl glass p-5" aria-labelledby="base-h">
        <h2 id="base-h" className="font-semibold">
          Backtest performance
        </h2>
        <p className="mt-3 text-sm text-dim">Start the engine API (python webapp/app.py from dz-engine/) to load live backtest figures.</p>
      </section>
    )
  }

  const wfSummary = research.summary.wf_2023_2025.find((r) => r.id === iterId)
  const hoSummary = research.summary.holdout_2026.find((r) => r.id === iterId)
  const winMap = research.combo_windows[iterId] ?? research.combo_windows.iter5
  const comboRows = (winMap?.[winId] ?? []).filter((r) => r.combo !== 'ALL' && (r.n > 0 || r.combo !== 'RMZ'))
  const q4 = research.live_q4_2026

  return (
    <section className="rounded-2xl glass p-5" aria-labelledby="base-h">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 id="base-h" className="font-semibold">
          Backtest performance
        </h2>
        <Segmented
          label="Model generation"
          value={iterId}
          onChange={setIterId}
          itemClassName="py-1 px-2 text-xs"
          options={[
            { id: 'iter10', label: 'Iter 10' },
            { id: 'iter9', label: 'Iter 9 (1k)' },
            { id: 'iter5', label: 'Iter 5' },
          ]}
        />
      </div>

      <div className="mt-3 grid grid-cols-2 gap-2">
        <WindowTile title="WF 2023–25" row={wfSummary} />
        <WindowTile title="2026 Holdout" row={hoSummary} />
      </div>

      <Segmented
        label="Combo window"
        className="mt-3 [&>button]:flex-1"
        itemClassName="py-1 text-xs"
        value={winId}
        onChange={setWinId}
        options={WIN_OPTS}
      />

      <div tabIndex={0} role="region" aria-label="Performance by strategy combo" className="mt-3 overflow-x-auto">
        <table className="w-full text-xs">
          <caption className="sr-only">Backtest results by strategy combo</caption>
          <thead className="text-left text-[11px] text-dim">
            <tr>
              <th className="py-1.5 pr-1.5 font-medium">Sleeve</th>
              <th className="py-1.5 pr-1.5 text-right font-medium">n</th>
              <th className="py-1.5 pr-1.5 text-right font-medium">Win%</th>
              <th className="py-1.5 pr-1.5 text-right font-medium">Net R</th>
              <th className="py-1.5 text-right font-medium">Net P&amp;L</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line/60">
            {comboRows.map((r) => {
              const avgR = r.net_r ?? 0
              return (
                <tr key={r.combo}>
                  <td className="py-2 pr-1.5">
                    <div className="font-medium text-fg">{r.combo}</div>
                    <div className="max-w-[92px] truncate text-[10px] text-dim" title={COMBO_LABEL[r.combo as ComboKey]}>
                      {COMBO_LABEL[r.combo as ComboKey]}
                    </div>
                  </td>
                  <td className="num whitespace-nowrap py-2 pr-1.5 text-right">
                    <span className="inline-flex items-center justify-end gap-1">
                      {r.n < 30 && (
                        <span className="rounded-full bg-muted px-1 py-0.5 text-[9px] text-dim" title="Sample under 30 trades">
                          &lt;30
                        </span>
                      )}
                      <span>{r.n}</span>
                    </span>
                  </td>
                  <td className="num whitespace-nowrap py-2 pr-1.5 text-right">
                    {r.win_pct.toFixed(1)}%
                    {r.ci_lo != null && r.ci_hi != null && (
                      <div className="text-[10px] text-dim">
                        [{r.ci_lo}–{r.ci_hi}]
                      </div>
                    )}
                  </td>
                  <td className={`num whitespace-nowrap py-2 pr-1.5 text-right ${avgR >= 0 ? 'text-accent' : 'text-loss'}`}>
                    {avgR >= 0 ? '+' : ''}
                    {avgR.toFixed(2)}
                  </td>
                  <td className={`num whitespace-nowrap py-2 text-right font-medium ${r.net_rs >= 0 ? 'text-accent' : 'text-loss'}`}>
                    {r.net_rs >= 0 ? '+' : '-'}
                    {inr(Math.abs(Math.round(r.net_rs)))}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      {q4 && (
        <div className="mt-3 rounded-lg border border-line bg-bg/70 px-3 py-2 text-xs text-dim">
          <div className="flex items-center justify-between font-medium text-fg">
            <span>Unseen Q4 2026 (Oct–Dec 11)</span>
            <span className="num text-loss">Iter 10 Fixed -Rs {inr(Math.abs(Math.round(q4.iter10_fixed.net_pnl)))} vs Iter 5 -Rs {inr(Math.abs(Math.round(q4.iter5.net_pnl)))}</span>
          </div>
          <div className="mt-0.5 text-[11px] text-dim">
            Choppy NSE Q4 pullback ({q4.iter10_fixed.win_pct.toFixed(1)}% vs {q4.iter5.win_pct.toFixed(1)}% win; RMZ sleeve alone +Rs 3,628).
          </div>
        </div>
      )}

      <p className="mt-3 text-xs leading-relaxed text-dim">
        Net of {research.cost_round_trip_pct.toFixed(2)}% round-trip costs on Rs {inr(research.initial_capital)} pooled equity (max 2/sector).
      </p>
    </section>
  )
}

function WindowTile({ title, row }: { title: string; row?: IterSummaryRow }) {
  if (!row) return null
  return (
    <div className="rounded-lg border border-line bg-bg px-3 py-2.5">
      <div className="flex items-center justify-between gap-1 text-[11px] text-dim">
        <span>{title}</span>
        <span className="num inline-flex items-center gap-1">
          {row.n < 30 && <span className="rounded bg-muted px-1 text-[10px]">&lt;30</span>}
          <span>n={row.n}</span>
        </span>
      </div>
      <div className="num mt-1 flex items-baseline justify-between text-sm">
        <span className="font-medium">{row.win_pct.toFixed(1)}%</span>
        <span className={row.net_r >= 0 ? 'text-accent' : 'text-loss'}>
          {row.net_r >= 0 ? '+' : ''}
          {row.net_r.toFixed(3)}R
        </span>
      </div>
      <div className="num mt-0.5 flex items-baseline justify-between text-[11px] text-dim">
        <span>SR {row.sharpe.toFixed(2)}</span>
        <span>
          {row.net_rs >= 0 ? '+' : '-'}Rs {inr(Math.abs(Math.round(row.net_rs)))}
        </span>
      </div>
    </div>
  )
}
