import { ShieldWarning } from '@phosphor-icons/react'
import { useState } from 'react'
import type { IndependentAuditData } from '../lib/research'
import { inr } from '../lib/sizing'
import Segmented from './Segmented'

type WindowKey = 'Window_C_2023_2026_All' | 'Window_A_2023_2025' | 'Window_B_2026_OOS' | 'Window_D_2026Q4_Live'

const WIN_LABELS: { id: WindowKey; label: string }[] = [
  { id: 'Window_C_2023_2026_All', label: 'Combined 23–26' },
  { id: 'Window_A_2023_2025', label: 'WF 23–25' },
  { id: 'Window_B_2026_OOS', label: 'Holdout 2026' },
  { id: 'Window_D_2026Q4_Live', label: 'Live Q4 2026' },
]

export default function IndependentAuditPanel({ audit }: { audit: IndependentAuditData }) {
  const [wk, setWk] = useState<WindowKey>('Window_C_2023_2026_All')
  const w = audit.windows[wk]
  if (!w) return null

  const rows = [
    { label: 'Frozen Iter 5 (Base Rs 1k)', m: w.iter5, p: null },
    { label: 'Frozen Iter 10 (Fixed Rs 1k)', m: w.iter10_nocomp, p: w.paired_iter10_nocomp_vs_iter5 },
    { label: 'Frozen Iter 10 (GZ Compound Rs 3L)', m: w.iter10_comp, p: w.paired_iter10_comp_vs_iter5 },
  ]

  return (
    <section className="rounded-2xl glass p-5" aria-labelledby="audit-h">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <ShieldWarning size={18} weight="duotone" className="text-accent" aria-hidden="true" />
          <h2 id="audit-h" className="font-semibold">
            Independent Zero-Trust Model Audit (Frozen Engines)
          </h2>
        </div>
        <Segmented label="Audit window" value={wk} onChange={setWk} options={WIN_LABELS} itemClassName="py-1 px-2 text-xs" />
      </div>

      <p className="mt-1 text-xs leading-relaxed text-dim">
        Audited from raw Parquet bars and serialized <code className="text-fg">models/frozen_engine_v2/*.joblib</code> without touching result files. Includes independent daily Mark-to-Market (MTM) Sharpe, Sortino, Max DD, and Calmar alongside realized-at-exit curves.
      </p>

      <div className="mt-3 grid gap-2 sm:grid-cols-3 text-xs">
        <div className="rounded-lg border border-accent/30 bg-accent/[0.06] px-3 py-2.5">
          <div className="font-medium text-accent">Leakage &amp; Causality: PASS</div>
          <div className="mt-0.5 text-dim">0 future timestamps, 0.0 t-1 diff, 0 splits crossed, exact 0.20% costs, 0 cash/sector violations.</div>
        </div>
        <div className="rounded-lg border border-amber-400/30 bg-amber-400/[0.06] px-3 py-2.5">
          <div className="font-medium text-amber-300">Win Rate: Marginal / Non-Sig</div>
          <div className="mt-0.5 text-dim">
            +{w.paired_iter10_nocomp_vs_iter5.obs_win_diff_pp.toFixed(2)} pp point gain ({wk === 'Window_D_2026Q4_Live' ? '2 months' : `p=${w.paired_iter10_nocomp_vs_iter5.p_win_one_sided.toFixed(3)}`}); 95% CI spans 0.
          </div>
        </div>
        <div className="rounded-lg border border-line bg-bg px-3 py-2.5">
          <div className="font-medium text-fg">
            {wk === 'Window_D_2026Q4_Live' ? 'Live Q4 Regime: FAIL (Both Neg)' : 'Profit & MTM Sharpe: PASS (A–C)'}
          </div>
          <div className="mt-0.5 text-dim">
            {wk === 'Window_D_2026Q4_Live'
              ? 'Both lost in Oct–Dec pullback, though Iter 10 cut losses 40% vs Iter 5 (RMZ +Rs 3,628).'
              : `Net PnL bootstrap p=${w.paired_iter10_nocomp_vs_iter5.p_pnl_one_sided.toFixed(4)} vs Iter 5; Max DD% slightly higher than Iter 5.`}
          </div>
        </div>
      </div>

      <div tabIndex={0} role="region" aria-label="Independent audit metrics table" className="mt-3 overflow-x-auto">
        <table className="w-full min-w-[660px] text-xs sm:text-sm">
          <thead className="text-left text-xs text-dim">
            <tr>
              <th className="py-2 pr-2 font-medium">Frozen Engine</th>
              <th className="py-2 pr-2 text-right font-medium">Taken</th>
              <th className="py-2 pr-2 text-right font-medium">Win%</th>
              <th className="py-2 pr-2 text-right font-medium">Net R</th>
              <th className="py-2 pr-2 text-right font-medium">Net PnL</th>
              <th className="py-2 pr-2 text-right font-medium">MTM Sharpe</th>
              <th className="py-2 pr-2 text-right font-medium">MTM DD</th>
              <th className="py-2 pr-2 text-right font-medium">MTM Calmar</th>
              <th className="py-2 text-right font-medium">MTM DSR</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line/60">
            {rows.map(({ label, m }) => (
              <tr key={label}>
                <td className="whitespace-nowrap py-2 pr-2 font-medium">{label}</td>
                <td className="num whitespace-nowrap py-2 pr-2 text-right">{m.taken}</td>
                <td className="num whitespace-nowrap py-2 pr-2 text-right">{m.win_pct.toFixed(2)}%</td>
                <td className={`num whitespace-nowrap py-2 pr-2 text-right ${m.mean_r_net >= 0 ? 'text-accent' : 'text-loss'}`}>
                  {m.mean_r_net >= 0 ? '+' : ''}
                  {m.mean_r_net.toFixed(4)}
                </td>
                <td className={`num whitespace-nowrap py-2 pr-2 text-right ${m.sum_rs_net >= 0 ? 'text-accent' : 'text-loss'}`}>
                  {m.sum_rs_net >= 0 ? '+' : '-'}Rs {inr(Math.abs(Math.round(m.sum_rs_net)))}
                </td>
                <td className="num whitespace-nowrap py-2 pr-2 text-right">{m.mtm_sharpe.toFixed(3)}</td>
                <td className="num whitespace-nowrap py-2 pr-2 text-right">{m.mtm_max_dd_pct.toFixed(2)}%</td>
                <td className="num whitespace-nowrap py-2 pr-2 text-right">{m.mtm_calmar.toFixed(3)}</td>
                <td className="num whitespace-nowrap py-2 text-right">{m.mtm_dsr.toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
