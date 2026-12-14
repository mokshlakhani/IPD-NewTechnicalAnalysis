import { useGSAP } from '@gsap/react'
import { Brain, ChartLineUp, Flask, Gauge, Pulse, ShieldCheck, Sliders } from '@phosphor-icons/react'
import gsap from 'gsap'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import EquityChart from '../components/EquityChart'
import IndependentAuditPanel from '../components/IndependentAuditPanel'
import MacroRegimeChart from '../components/MacroRegimeChart'
import Nav from '../components/Nav'
import PortfolioSimulator from '../components/PortfolioSimulator'
import Segmented from '../components/Segmented'
import { COMBO_LABEL, loadResearch, type ComboStatRow, type IterSummaryRow, type ResearchData } from '../lib/research'
import { inr } from '../lib/sizing'

const sg = (v: number | null | undefined, d = 2) =>
  v === null || v === undefined || Number.isNaN(v) ? '–' : `${v > 0 ? '+' : ''}${v.toFixed(d)}`

const COMBO_KEYS = ['DIT15', 'WIT', 'MIT', 'RMZ', 'ALL'] as const

const FEATURE_LABELS: Record<string, string> = {
  log_cost_r: 'Transaction cost (log R)',
  cs_spread_20d: 'Corwin-Schultz spread',
  eff_cost_in_r: 'Effective cost (R)',
  yz_impulse_z: 'YZ impulse Z',
  yz_coil_ratio: 'YZ coil ratio',
  gk_compression: 'GK base compression',
  htf_yz_impulse_z: 'HTF YZ impulse Z',
  htf_base_to_leg: 'HTF base / leg',
  ltf_base_to_leg: 'LTF base / leg',
  ltf_base_count: 'LTF base candles',
  overlap_frac: 'HTF / LTF overlap',
  ltf_strength: 'LTF leg-out strength',
  log_zone_age: 'Zone age (log bars)',
  trend_aligned: 'Trend aligned',
  trend_vr4: 'Trend VR(4)',
  mkt_yz_vol_ratio: 'Market YZ vol ratio',
  barroso_vol_ratio: 'Barroso 126d vol ratio',
  dir_mkt_tsmom: 'Market TSMOM (dir)',
  dir_sector_rel_63: 'Sector RS 63d (dir)',
  dir_stock_rs_63: 'Stock RS 63d (dir)',
  dir_breadth_50: 'NSE-500 breadth (dir)',
  dm_crash_flag: 'DM crash flag',
  is_demand: 'Demand side',
  rr_target: 'Target R:R',
  // RMZ Venn-Abers behavioral features
  dir_res_mom_126: 'Blitz Residual Mom 126d',
  dir_52w_anchor: 'George-Hwang 52w High Anchor',
  bns_jump_ratio_20: 'BNS Jump Vol Ratio 20d',
  amihud_illiq_20: 'Amihud Illiquidity 20d',
  vrp_z: 'India VIX VRP Z-Score',
  macro_stress_score: 'Macro Stress Composite',
  legout_rvol: 'Leg-out RVOL (20d)',
  vol_conviction: 'Volume Conviction Score',
}

type ComboIterTab = 'iter10' | 'iter9' | 'iter5' | 'iter0'
type WeightTab = 'base3' | 'rmz'

export default function Research() {
  const root = useRef<HTMLDivElement>(null)
  const [d, setD] = useState<ResearchData | null | undefined>(undefined)
  const [comboIter, setComboIter] = useState<ComboIterTab>('iter10')
  const [weightTab, setWeightTab] = useState<WeightTab>('base3')

  useEffect(() => {
    loadResearch().then(setD)
  }, [])

  useGSAP(
    () => {
      if (!d) return
      gsap.matchMedia().add('(prefers-reduced-motion: no-preference)', () => {
        gsap.from('.panel', { opacity: 0, y: 20, duration: 0.55, stagger: 0.06, ease: 'power3.out' })
      })
    },
    { scope: root, dependencies: [d] },
  )

  const wfMap = new Map<string, IterSummaryRow>()
  const hoMap = new Map<string, IterSummaryRow>()
  const combMap = new Map<string, IterSummaryRow>()
  if (d) {
    d.summary.wf_2023_2025.forEach((r) => wfMap.set(r.id, r))
    d.summary.holdout_2026.forEach((r) => hoMap.set(r.id, r))
    d.summary.combined_2023_2026.forEach((r) => combMap.set(r.id, r))
  }

  const iter5Ho = hoMap.get('iter5')
  const iter10Ho = hoMap.get('iter10')
  const iter10Comb = combMap.get('iter10')
  const iter9Comb = combMap.get('iter9')

  const activeWeights =
    weightTab === 'rmz' && d?.rmz_feature_weights?.length
      ? d.rmz_feature_weights
      : d?.feature_weights ?? []
  const maxAbsWeight = activeWeights.length
    ? Math.max(...activeWeights.slice(0, 10).map((f) => Math.abs(f.lr_weight)), 0.01)
    : 1

  const comboSource = d
    ? d.combo_windows[comboIter] ?? d.combo_windows.iter10 ?? d.combo_windows.iter5 ?? d.combo_windows.iter0
    : undefined

  return (
    <div ref={root} className="min-h-dvh">
      <div className="ambient" aria-hidden="true" />
      <Nav />
      <main className="mx-auto max-w-[1200px] space-y-4 px-4 py-8 sm:px-6">
        <header className="panel">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="text-xs uppercase tracking-[0.18em] text-accent">Research · 10-Iteration Quant Engine</p>
              <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">
                Rules decide. Quant rigor, Venn-Abers &amp; GZ size the edge.
              </h1>
            </div>
            {iter10Comb && (
              <div className="flex flex-wrap gap-2 text-right">
                <div className="rounded-xl border border-accent/30 bg-accent/10 px-3.5 py-2">
                  <div className="text-[11px] uppercase tracking-wider text-accent">Iter 10 Net PnL</div>
                  <div className="num text-lg font-semibold text-accent">+Rs {inr(iter10Comb.net_rs)}</div>
                </div>
                <div className="rounded-xl border border-line bg-bg px-3.5 py-2">
                  <div className="text-[11px] uppercase tracking-wider text-dim">Win% · Sharpe</div>
                  <div className="num text-lg font-semibold">
                    {iter10Comb.win_pct.toFixed(1)}% · {iter10Comb.sharpe.toFixed(2)}
                  </div>
                </div>
              </div>
            )}
          </div>
          <p className="mt-3 max-w-[82ch] text-sm leading-relaxed text-dim">
            {d
              ? `Evaluated across ${d.universe_size} cached NSE stocks + Yahoo Finance external daily/macro history through 2026-12-11 (${d.cost_round_trip_pct.toFixed(2)}% round-trip friction, Rs ${inr(d.initial_capital)} pooled equity). Expanding purged/embargoed CV runs strictly before each yearly cutoff; Holdout 2026 covers Jan–Oct 2026 and Live Q4 2026 evaluates frozen artifacts on Oct–Dec 2026 out-of-sample.`
              : 'Evaluated across the cached NSE universe with purged walk-forward CV, untouched 2026 holdout, and frozen Q4 2026 live out-of-sample evaluation.'}
          </p>
        </header>

        {d === undefined ? (
          <p className="text-sm text-dim">Loading research engine telemetry…</p>
        ) : d === null ? (
          <p className="text-sm text-dim">
            Research data unavailable. Start the engine API (<code>python3 webapp/app.py</code> from <code>dz-engine/</code>).
          </p>
        ) : (
          <>
            <section className="panel scroll-mt-20 grid gap-3 sm:grid-cols-2 lg:grid-cols-4" aria-label="Engine iterations overview">
              <Use icon={<ShieldCheck size={20} weight="duotone" />} title="Iter 0b–5 · Base3 & Meta-ML">
                No-lookahead ATR, Osler cluster cushion, Corwin-Schultz spread, Kaminski-Lo R:R, Barroso vol scaling &amp; purged L2+ET Kelly ({d.pool_accounting.kept}/{d.pool_accounting.candidates} kept).
              </Use>
              <Use icon={<Gauge size={20} weight="duotone" />} title="Iter 6 · Volume Conviction">
                10y Yahoo Finance volume baseline for RVOL (20d/63d), Parkinson-scaled OBV slope, and zero-leakage T-1 leg-out conviction sizing.
              </Use>
              <Use icon={<Pulse size={20} weight="duotone" />} title="Iter 7–8 · RMZ & India VIX">
                Daily Residual Momentum Leader (RMZ) sleeve (Blitz 126d ResMom + George-Hwang 52w anchor + BNS Jump) paired with India VIX VRP &amp; macro stress scale-outs.
              </Use>
              <Use icon={<Brain size={20} weight="duotone" />} title="Iter 9–10 · Venn-Abers & GZ">
                Isotonic Venn-Abers uncertainty intervals filter Base3+RMZ ({d.pool_accounting.iter10_kept ?? iter10Comb?.n}/{d.pool_accounting.iter10_candidates ?? '–'}) while Grossman-Zhou 10% DD compounding scales to {iter10Comb ? `+Rs ${inr(iter10Comb.net_rs)}` : '–'}.
              </Use>
            </section>

            <section className="panel rounded-2xl glass p-5" aria-labelledby="prog-h">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <Flask size={18} className="text-accent" weight="duotone" aria-hidden="true" />
                  <h2 id="prog-h" className="font-semibold">
                    10-Iteration Walk-Forward Progression (Iter 0 → Iter 10)
                  </h2>
                </div>
                <span className="num text-xs text-dim">
                  95% Wilson CIs · pooled equity Rs {inr(d.initial_capital)} · DSR={iter10Comb?.dsr.toFixed(3) ?? '–'}
                </span>
              </div>

              <div className="mt-4 overflow-x-auto">
                <table className="w-full text-sm">
                  <caption className="sr-only">
                    Iteration 0 through Iteration 10 performance across 2023–2025 walk-forward CV, 2026 holdout, and combined Rs Net PnL
                  </caption>
                  <thead>
                    <tr className="border-b border-line text-left text-xs uppercase tracking-wider text-dim">
                      <th scope="col" className="pb-2 pr-3 font-medium">Iteration</th>
                      <th scope="col" className="pb-2 px-2 text-right font-medium" colSpan={4}>Walk-Forward 2023–2025</th>
                      <th scope="col" className="pb-2 px-2 text-right font-medium" colSpan={4}>Holdout 2026</th>
                      <th scope="col" className="pb-2 pl-2 text-right font-medium">Comb Net</th>
                    </tr>
                    <tr className="border-b border-line text-[11px] uppercase tracking-wider text-dim">
                      <th scope="col" className="py-1.5 pr-3 font-normal" />
                      <th scope="col" className="py-1.5 pr-2 text-right font-normal">n</th>
                      <th scope="col" className="py-1.5 pr-2 text-right font-normal">Win%</th>
                      <th scope="col" className="py-1.5 pr-2 text-right font-normal">Net R</th>
                      <th scope="col" className="py-1.5 pr-3 text-right font-normal">Sharpe</th>
                      <th scope="col" className="py-1.5 pr-2 text-right font-normal">n</th>
                      <th scope="col" className="py-1.5 pr-2 text-right font-normal">Win%</th>
                      <th scope="col" className="py-1.5 pr-2 text-right font-normal">Net R</th>
                      <th scope="col" className="py-1.5 pr-3 text-right font-normal">Sharpe</th>
                      <th scope="col" className="py-1.5 pl-2 text-right font-normal">Rs (23–26)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {d.summary.wf_2023_2025.map((wf) => {
                      const ho = hoMap.get(wf.id)
                      const comb = combMap.get(wf.id)
                      const isPeak = wf.id === 'iter10' || wf.id === 'iter9' || wf.id === 'iter5'
                      return (
                        <tr key={wf.id} className={wf.id === 'iter10' ? 'bg-accent/[0.06]' : undefined}>
                          <td className={`py-2.5 pr-3 font-medium ${wf.id === 'iter10' ? 'text-accent' : isPeak ? 'text-fg' : ''}`}>
                            {wf.label}
                          </td>
                          <IterCells row={wf} />
                          {ho ? (
                            <IterCells row={ho} />
                          ) : (
                            <td colSpan={4} className="num py-2.5 pr-3 text-right text-dim">
                              –
                            </td>
                          )}
                          <td className={`num py-2.5 pl-2 text-right font-medium ${(comb?.net_rs ?? 0) >= 0 ? 'text-accent' : 'text-loss'}`}>
                            {comb ? `${comb.net_rs >= 0 ? '+' : ''}Rs ${inr(comb.net_rs)}` : '–'}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>

              {d.live_q4_2026 && (
                <div className="mt-4 grid gap-2 rounded-xl border border-line bg-bg/70 p-3.5 text-xs sm:grid-cols-3">
                  <div>
                    <span className="uppercase tracking-wider text-dim">Untouched Live Q4 2026 (Oct–Dec 11)</span>
                    <p className="mt-1 text-dim">
                      Honest frozen OOS forward stress test on fetched Q4 2026 candles (small sample, negative beta correction regime).
                    </p>
                  </div>
                  <div className="rounded-lg border border-line bg-panel/60 px-3 py-2">
                    <div className="text-dim">Iter 5 Baseline (n={d.live_q4_2026.iter5.taken})</div>
                    <div className="num mt-1 text-loss">
                      {d.live_q4_2026.iter5.win_pct.toFixed(1)}% · Net R {sg(d.live_q4_2026.iter5.net_r, 3)} · Rs {inr(d.live_q4_2026.iter5.net_pnl)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-accent/25 bg-accent/5 px-3 py-2">
                    <div className="text-dim">Iter 10 Compound / Fixed (n={d.live_q4_2026.iter10_compound.taken})</div>
                    <div className="num mt-1 text-fg">
                      {d.live_q4_2026.iter10_compound.win_pct.toFixed(1)}% · Net R {sg(d.live_q4_2026.iter10_compound.net_r, 3)} ·{' '}
                      <span className="text-loss">Rs {inr(d.live_q4_2026.iter10_compound.net_pnl)}</span> (Fixed: Rs{' '}
                      {inr(d.live_q4_2026.iter10_fixed.net_pnl)})
                    </div>
                  </div>
                </div>
              )}
            </section>

            <div className="panel">
              <EquityChart rows={d.summary.combined_2023_2026} />
            </div>

            <div className="panel">
              <PortfolioSimulator />
            </div>

            <section className="panel grid gap-4 lg:grid-cols-12">
              <div className="rounded-2xl glass p-5 lg:col-span-7">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <ChartLineUp size={18} className="text-accent" weight="duotone" aria-hidden="true" />
                    <div>
                      <h2 className="font-semibold">Per-Combo Breakdown (Executed Trades)</h2>
                      <p className="text-[11px] text-dim">Reflects trades executed under 1x cash &amp; max-2/sector constraints (Iter 10: 125 of 126 WF signals taken).</p>
                    </div>
                  </div>
                  <Segmented
                    value={comboIter}
                    onChange={setComboIter}
                    label="Combo iteration"
                    options={[
                      { id: 'iter10', label: 'Iter 10' },
                      { id: 'iter9', label: 'Iter 9' },
                      { id: 'iter5', label: 'Iter 5' },
                      { id: 'iter0', label: 'Iter 0' },
                    ]}
                  />
                </div>
                <div className="mt-4 overflow-x-auto">
                  <table className="w-full text-sm">
                    <caption className="sr-only">Per-combo trade performance across walk-forward 2023–2025 and holdout 2026</caption>
                    <thead>
                      <tr className="border-b border-line text-left text-xs uppercase tracking-wider text-dim">
                        <th scope="col" className="pb-2 pr-3 font-medium">Combo</th>
                        <th scope="col" className="pb-2 px-2 text-right font-medium" colSpan={3}>WF 2023–2025</th>
                        <th scope="col" className="pb-2 pl-2 text-right font-medium" colSpan={3}>Holdout 2026</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line">
                      {COMBO_KEYS.map((c) => {
                        const wf = comboSource?.wf_2023_2025.find((r) => r.combo === c)
                        const ho = comboSource?.holdout_2026.find((r) => r.combo === c)
                        if (!wf && !ho) return null
                        return (
                          <tr key={c} className={c === 'ALL' ? 'font-medium text-fg' : c === 'RMZ' ? 'bg-accent/[0.04]' : undefined}>
                            <td className="py-2.5 pr-3">
                              {c === 'ALL' ? 'All sleeves pooled' : `${c} · ${COMBO_LABEL[c]}`}
                            </td>
                            {wf ? <ComboCells s={wf} /> : <td colSpan={3} className="num py-2.5 pr-3 text-right text-dim">–</td>}
                            {ho ? <ComboCells s={ho} last /> : <td colSpan={3} className="num py-2.5 text-right text-dim">–</td>}
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="rounded-2xl glass p-5 lg:col-span-5">
                <h2 className="font-semibold">Year-by-Year Net PnL Progression</h2>
                <div className="mt-4 overflow-x-auto">
                  <table className="w-full text-sm">
                    <caption className="sr-only">Annual Net PnL and Win% comparison across Iter 0, Iter 5, Iter 9, and Iter 10</caption>
                    <thead>
                      <tr className="border-b border-line text-left text-xs uppercase tracking-wider text-dim">
                        <th scope="col" className="pb-2 pr-2 font-medium">Year</th>
                        <th scope="col" className="pb-2 px-2 text-right font-medium">Iter 0</th>
                        <th scope="col" className="pb-2 px-2 text-right font-medium">Iter 5</th>
                        <th scope="col" className="pb-2 px-2 text-right font-medium">Iter 9</th>
                        <th scope="col" className="pb-2 pl-2 text-right font-medium">Iter 10</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line">
                      {d.yearly_progression.map((y) => (
                        <tr key={y.year}>
                          <td className="num py-2.5 pr-2 font-medium">
                            {y.year}
                            {y.year === 2026 && <span className="ml-1 text-[11px] font-normal text-dim">ho</span>}
                          </td>
                          <td className="num py-2.5 px-2 text-right text-dim">
                            {y.iter0.win_pct.toFixed(0)}%
                            <div className={`text-[11px] ${y.iter0.net_rs >= 0 ? 'text-dim' : 'text-loss'}`}>
                              {y.iter0.net_rs >= 0 ? '+' : ''}
                              {inr(y.iter0.net_rs)}
                            </div>
                          </td>
                          <td className="num py-2.5 px-2 text-right">
                            {y.iter5.win_pct.toFixed(0)}%
                            <div className={`text-[11px] ${y.iter5.net_rs >= 0 ? 'text-fg' : 'text-loss'}`}>
                              {y.iter5.net_rs >= 0 ? '+' : ''}
                              {inr(y.iter5.net_rs)}
                            </div>
                          </td>
                          <td className="num py-2.5 px-2 text-right">
                            {y.iter9 ? (
                              <>
                                {y.iter9.win_pct.toFixed(0)}%
                                <div className={`text-[11px] ${y.iter9.net_rs >= 0 ? 'text-fg' : 'text-loss'}`}>
                                  {y.iter9.net_rs >= 0 ? '+' : ''}
                                  {inr(y.iter9.net_rs)}
                                </div>
                              </>
                            ) : (
                              '–'
                            )}
                          </td>
                          <td className="num py-2.5 pl-2 text-right">
                            {y.iter10 ? (
                              <>
                                <span className="text-accent">{y.iter10.win_pct.toFixed(0)}%</span>
                                <div className={`text-[11px] font-medium ${y.iter10.net_rs >= 0 ? 'text-accent' : 'text-loss'}`}>
                                  {y.iter10.net_rs >= 0 ? '+' : ''}
                                  {inr(y.iter10.net_rs)}
                                </div>
                              </>
                            ) : (
                              '–'
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>

            {d.macro_regime_timeline && d.macro_regime_timeline.length > 0 && (
              <div className="panel">
                <MacroRegimeChart timeline={d.macro_regime_timeline} latest={d.latest_macro} />
              </div>
            )}

            {d.independent_audit && (
              <div className="panel">
                <IndependentAuditPanel audit={d.independent_audit} />
              </div>
            )}

            <section className="panel grid gap-4 lg:grid-cols-12">
              <div className="rounded-2xl glass p-5 lg:col-span-6">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="font-semibold">Purged Meta-Model Weights</h2>
                    <p className="mt-0.5 text-xs text-dim">
                      {weightTab === 'rmz'
                        ? '10 standardized factors inside the RMZ Venn-Abers + L2/ET ensemble.'
                        : 'Top 10 of 24 standardized features in the Base3 purged L2 logistic + ET ensemble.'}
                    </p>
                  </div>
                  {d.rmz_feature_weights && d.rmz_feature_weights.length > 0 && (
                    <Segmented
                      value={weightTab}
                      onChange={setWeightTab}
                      label="Model sleeve"
                      options={[
                        { id: 'base3', label: 'Base3 (24f)' },
                        { id: 'rmz', label: 'RMZ VA (10f)' },
                      ]}
                    />
                  )}
                </div>
                <ul className="mt-4 space-y-2.5">
                  {activeWeights.slice(0, 10).map((f) => {
                    const pos = f.lr_weight >= 0
                    const width = Math.min(100, (Math.abs(f.lr_weight) / maxAbsWeight) * 100)
                    return (
                      <li key={f.feature} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span>{f.label ?? FEATURE_LABELS[f.feature] ?? f.feature}</span>
                          <span className={`num ${pos ? 'text-accent' : 'text-loss'}`}>
                            {sg(f.lr_weight, 3)}
                            {f.et_importance !== undefined && (
                              <span className="ml-2 text-[11px] text-dim">ET {(f.et_importance * 100).toFixed(1)}%</span>
                            )}
                          </span>
                        </div>
                        <div className="h-1.5 overflow-hidden rounded-full bg-bg">
                          <div
                            className={`h-full rounded-full ${pos ? 'bg-accent' : 'bg-loss'}`}
                            style={{ width: `${width.toFixed(1)}%` }}
                          />
                        </div>
                      </li>
                    )
                  })}
                </ul>
              </div>

              <div className="flex flex-col justify-between rounded-2xl glass p-5 lg:col-span-6">
                <div>
                  <h2 className="font-semibold">Calibration Quintiles (OOS p̂)</h2>
                  <p className="mt-1 text-xs text-dim">Out-of-sample predicted win probability (p̂) vs realized win rate and average Net R across quintiles.</p>
                  <div className="mt-3 overflow-x-auto">
                    <table className="w-full text-sm">
                      <caption className="sr-only">Predicted vs actual win rate and Net R across calibration quintiles</caption>
                      <thead>
                        <tr className="border-b border-line text-left text-xs uppercase tracking-wider text-dim">
                          <th scope="col" className="pb-2 pr-2 font-medium">Bin</th>
                          <th scope="col" className="pb-2 pr-2 text-right font-medium">n</th>
                          <th scope="col" className="pb-2 pr-2 text-right font-medium">Pred</th>
                          <th scope="col" className="pb-2 pr-2 text-right font-medium">Actual</th>
                          <th scope="col" className="pb-2 text-right font-medium">Net R</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-line">
                        {d.calibration_bins.map((b) => (
                          <tr key={b.bin}>
                            <td className="num py-2 pr-2">Q{b.bin}</td>
                            <td className="num py-2 pr-2 text-right">{b.n}</td>
                            <td className="num py-2 pr-2 text-right">{b.pred_win_pct.toFixed(1)}%</td>
                            <td className="num py-2 pr-2 text-right">{b.actual_win_pct.toFixed(1)}%</td>
                            <td className={`num py-2 text-right ${b.avg_net_r >= 0 ? 'text-accent' : 'text-loss'}`}>
                              {sg(b.avg_net_r, 3)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="mt-6 border-t border-line pt-4">
                  <h2 className="font-semibold">Pool Accounting &amp; Paired Significance</h2>
                  <ul className="mt-2 space-y-1.5 text-sm leading-relaxed text-dim">
                    <li>
                      · Iter 5 Base3 pool: <span className="num text-fg">{d.pool_accounting.candidates}</span> candidates →{' '}
                      <span className="num text-accent">{d.pool_accounting.kept}</span> kept +{' '}
                      <span className="num text-fg">{d.pool_accounting.dropped}</span> dropped
                    </li>
                    {d.pool_accounting.iter10_candidates !== undefined && (
                      <li>
                        · Iter 10 Base3+RMZ pool: <span className="num text-fg">{d.pool_accounting.iter10_candidates}</span> candidates →{' '}
                        <span className="num text-accent">{d.pool_accounting.iter10_kept}</span> kept +{' '}
                        <span className="num text-fg">{d.pool_accounting.iter10_dropped}</span> dropped
                      </li>
                    )}
                    <li>
                      · Holdout caution: Iter 5 holds <span className="num text-fg">{iter5Ho?.n ?? 0}</span> trades in Jan–Oct 2026; Iter 10 holds{' '}
                      <span className="num text-fg">{iter10Ho?.n ?? 0}</span> trades (Base3 + RMZ). Live Q4 2026 adds an independent 2.5-month out-of-sample window.
                    </li>
                  </ul>

                  <h3 className="mt-4 text-xs font-medium uppercase tracking-wider text-dim">
                    Paired monthly-block 95% diff CIs (2023–2026)
                  </h3>
                  <div className="mt-2 grid gap-2 sm:grid-cols-2">
                    <div className="rounded-lg border border-line bg-bg px-3 py-2.5">
                      <div className="text-[11px] text-dim">Iter 10 vs Iter 5 (Win% / Net R)</div>
                      <div className="num mt-1 text-sm text-accent">
                        {d.paired_diff.vs_iter5_win_ci
                          ? `${sg(d.paired_diff.vs_iter5_win_ci[0], 1)} to ${sg(d.paired_diff.vs_iter5_win_ci[1], 1)} pts`
                          : '–'}
                      </div>
                      <div className="num mt-0.5 text-[11px] text-dim">
                        Net R{' '}
                        {d.paired_diff.vs_iter5_netr_ci
                          ? `${sg(d.paired_diff.vs_iter5_netr_ci[0], 3)} to ${sg(d.paired_diff.vs_iter5_netr_ci[1], 3)}`
                          : '–'}
                        {iter9Comb && ` · Fixed +Rs ${inr(iter9Comb.net_rs)}`}
                      </div>
                    </div>
                    <div className="rounded-lg border border-line bg-bg px-3 py-2.5">
                      <div className="text-[11px] text-dim">Iter 5 vs Iter 0 (v6)</div>
                      <div className="num mt-1 text-sm text-accent">
                        {sg(d.paired_diff.vs_iter0_win_ci[0], 1)} to {sg(d.paired_diff.vs_iter0_win_ci[1], 1)} pts
                      </div>
                      <div className="num mt-0.5 text-[11px] text-dim">
                        Net R {sg(d.paired_diff.vs_iter0_netr_ci[0], 3)} to {sg(d.paired_diff.vs_iter0_netr_ci[1], 3)}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="mt-5 flex flex-wrap gap-3">
                  <Link
                    to="/desk"
                    className="inline-flex items-center rounded-lg bg-accent px-4 py-2 text-sm font-medium text-on-accent transition-opacity duration-200 hover:opacity-90"
                  >
                    Open Live Desk
                  </Link>
                  <Sliders size={18} className="hidden" aria-hidden="true" />
                </div>
              </div>
            </section>
          </>
        )}
      </main>
    </div>
  )
}

function Use({ icon, title, children }: { icon: ReactNode; title: string; children: ReactNode }) {
  return (
    <div className="rounded-2xl glass p-5">
      <div className="text-accent" aria-hidden="true">
        {icon}
      </div>
      <h2 className="mt-3 font-semibold">{title}</h2>
      <p className="mt-1 text-sm leading-relaxed text-dim">{children}</p>
    </div>
  )
}

function IterCells({ row, last = false }: { row: IterSummaryRow; last?: boolean }) {
  return (
    <>
      <td className="num py-2.5 pr-2 text-right">
        <span className="inline-flex items-center justify-end gap-1.5">
          {row.n < 30 && <span className="rounded-full bg-muted px-1.5 py-0.5 text-[10px] text-dim">&lt;30</span>}
          <span>{row.n}</span>
        </span>
      </td>
      <td className="num py-2.5 pr-2 text-right">
        {row.win_pct.toFixed(1)}%
        <div className="text-xs text-dim">{row.ci}</div>
      </td>
      <td className={`num py-2.5 pr-2 text-right ${row.net_r >= 0 ? 'text-accent' : 'text-loss'}`}>{sg(row.net_r, 3)}</td>
      <td className={`num py-2.5 ${last ? '' : 'pr-3'} text-right`}>{row.sharpe.toFixed(2)}</td>
    </>
  )
}

function ComboCells({ s, last = false }: { s: ComboStatRow; last?: boolean }) {
  return (
    <>
      <td className="num py-2.5 pr-2 text-right">
        <span className="inline-flex items-center justify-end gap-1.5">
          {s.n < 30 && <span className="rounded-full bg-muted px-1.5 py-0.5 text-[10px] text-dim">&lt;30</span>}
          <span>{s.n}</span>
        </span>
      </td>
      <td className="num py-2.5 pr-2 text-right">
        {s.win_pct.toFixed(1)}%
        {s.ci_lo != null && s.ci_hi != null && (
          <div className="text-xs text-dim">
            [{s.ci_lo}–{s.ci_hi}]
          </div>
        )}
      </td>
      <td className={`num py-2.5 ${last ? '' : 'pr-3'} text-right ${(s.net_r ?? 0) >= 0 ? 'text-accent' : 'text-loss'}`}>
        {sg(s.net_r, 3)}
      </td>
    </>
  )
}
