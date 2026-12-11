import { Brain } from '@phosphor-icons/react'
import { useEffect, useState } from 'react'
import { loadResearch, type ResearchData, type Setup } from '../lib/research'

const pc = (v: number) => `${Math.round(v * 100)}%`
const sg = (v: number) => `${v > 0 ? '+' : ''}${v.toFixed(2)}`

function ordinal(val: number): string {
  const n = Math.round(val)
  const mod100 = n % 100
  if (mod100 >= 11 && mod100 <= 13) return `${n}th`
  const mod10 = n % 10
  if (mod10 === 1) return `${n}st`
  if (mod10 === 2) return `${n}nd`
  if (mod10 === 3) return `${n}rd`
  return `${n}th`
}

export default function MLInsights({ setup }: { setup: Setup | null }) {
  const [research, setResearch] = useState<ResearchData | null>(null)
  useEffect(() => {
    loadResearch().then(setResearch)
  }, [])
  const ins = setup?.insight
  const base = setup ? research?.history_by_strategy[setup.strategy] : undefined

  return (
    <section className="rounded-2xl glass p-5" aria-labelledby="ml-h">
      <div className="flex items-center gap-2">
        <Brain size={18} weight="duotone" className="text-accent" aria-hidden="true" />
        <h2 id="ml-h" className="font-semibold">
          ML &amp; Venn-Abers insights
        </h2>
        <span className="ml-auto rounded-full bg-muted px-2 py-0.5 text-xs text-dim">
          {setup?.strategy === 'RMZ' ? 'Venn-Abers 10f' : 'Ensemble 24f'}
        </span>
      </div>

      {!setup ? (
        <p className="mt-3 text-sm leading-relaxed text-dim">
          Select a live scanner setup to inspect calibrated probability, Venn-Abers intervals, Iter 6–8 factors, similar past trades, and feature leans.
        </p>
      ) : !ins?.available ? (
        <p className="mt-3 text-sm text-dim">{ins?.reason ?? 'No insights for this setup.'}</p>
      ) : (
        <>
          <p className="mt-1 text-xs text-dim">
            {setup.ticker} · {setup.strategy} {setup.type}
            {base ? ` · ${setup.strategy} history: ${pc(base.win_rate)} of ${base.n}` : ''}
          </p>
          <div className="mt-3 grid grid-cols-2 gap-2">
            <Tile
              k={setup.va_p0 != null && setup.va_p1 != null && setup.va_uncert ? `Calibrated [${pc(setup.va_p0)}–${pc(setup.va_p1)}]` : 'Win probability'}
              v={pc(setup.p_hat)}
            />
            <Tile
              k="Expected net R"
              v={`${sg(setup.exp_net_r)}R`}
              tone={setup.exp_net_r >= 0 ? 'text-accent' : 'text-loss'}
            />
            <Tile k="Kelly fraction" v={`${(setup.kelly_frac * 100).toFixed(1)}%`} />
            <Tile
              k={ins.unusual ? 'Novelty' : 'Similar won'}
              v={ins.unusual ? 'Unusual' : pc(ins.similar_win_rate!)}
              tone={ins.unusual ? 'text-amber-300' : ''}
            />
          </div>

          <h3 className="mt-4 text-xs font-medium uppercase tracking-wider text-dim">Iter 6–8 Factors (strict t-1)</h3>
          <div className="mt-1.5 grid grid-cols-3 gap-1.5">
            <MiniStat k="ResMom 126" v={setup.dir_res_mom_126 != null ? sg(setup.dir_res_mom_126) : '–'} />
            <MiniStat k="52W Anchor" v={setup.dir_52w_anchor != null ? `${(setup.dir_52w_anchor * 100).toFixed(0)}%` : '–'} />
            <MiniStat k="Leg RVOL" v={setup.legout_rvol != null ? `${setup.legout_rvol.toFixed(2)}x` : '–'} />
            <MiniStat k="BNS Jump" v={setup.bns_jump_ratio_20 != null ? setup.bns_jump_ratio_20.toFixed(2) : '–'} />
            <MiniStat k="India VRP z" v={setup.vrp_z != null ? sg(setup.vrp_z) : '–'} />
            <MiniStat k="Macro Stress" v={setup.macro_stress_score != null ? sg(setup.macro_stress_score) : '–'} />
          </div>

          {ins.unusual && (
            <p className="mt-2 text-xs leading-relaxed text-amber-300">
              Unlike 95% of past {setup.strategy} trades ({ordinal(ins.novelty_pct!)} pct distance): little history for setups like this.
            </p>
          )}

          <h3 className="mt-5 text-sm font-semibold">10 most similar past trades</h3>
          <div tabIndex={0} role="region" aria-label="Similar historical trades" className="mt-2 overflow-x-auto">
            <table className="w-full min-w-[300px] text-xs">
              <caption className="sr-only">Nearest historical trades of the same strategy</caption>
              <thead className="text-left text-dim">
                <tr>
                  <th className="py-1.5 pr-2 font-medium">Ticker</th>
                  <th className="py-1.5 pr-2 font-medium">Entry</th>
                  <th className="py-1.5 pr-2 text-right font-medium">Result</th>
                  <th className="py-1.5 text-right font-medium">Net R</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line/60">
                {ins.similar!.map((s) => (
                  <tr key={s.ticker + s.entry_time}>
                    <td className="py-1.5 pr-2">{s.ticker.replace('.NS', '')}</td>
                    <td className="num py-1.5 pr-2 text-dim">{s.entry_time.slice(0, 10)}</td>
                    <td className={`py-1.5 pr-2 text-right ${s.win ? 'text-accent' : 'text-loss'}`}>{s.win ? 'win' : 'loss'}</td>
                    <td className="num py-1.5 text-right">{sg(s.r)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <h3 className="mt-5 text-sm font-semibold">What the model sees</h3>
          <p className="mt-1 text-xs text-dim">Percentile vs {setup.strategy} history; bar = standardized logistic lean.</p>
          <ul className="mt-2 space-y-1.5">
            {ins.features!.map((f) => {
              const w = Math.min(Math.abs(f.contribution) * 70, 48)
              return (
                <li key={f.name} className="flex items-center gap-2 text-xs">
                  <span className="min-w-0 flex-1 truncate" title={f.label}>
                    {f.label}
                  </span>
                  <span className="num w-9 text-right text-dim">{ordinal(f.pct)}</span>
                  <span className="flex w-24 shrink-0" aria-label={`lean ${f.contribution > 0 ? 'positive' : 'negative'} ${Math.abs(f.contribution).toFixed(2)}`}>
                    <span className="flex w-12 justify-end">{f.contribution < 0 && <i className="h-1.5 rounded-full bg-loss" style={{ width: w }} />}</span>
                    <span className="flex w-12 border-l border-line">{f.contribution > 0 && <i className="h-1.5 rounded-full bg-accent" style={{ width: w }} />}</span>
                  </span>
                </li>
              )
            })}
          </ul>
          <p className="mt-4 text-xs leading-relaxed text-dim">
            {ins.model_desc ?? 'Frozen pre-2026 model'} ({research ? `${research.history_rows} historical setups` : 'historical setups'}).
          </p>
        </>
      )}
    </section>
  )
}

function Tile({ k, v, tone = '' }: { k: string; v: string; tone?: string }) {
  return (
    <div className="rounded-lg border border-line bg-bg px-3 py-2">
      <div className="text-[11px] text-dim">{k}</div>
      <div className={`num mt-0.5 text-sm ${tone}`}>{v}</div>
    </div>
  )
}

function MiniStat({ k, v }: { k: string; v: string }) {
  return (
    <div className="rounded-md border border-line/80 bg-bg/70 px-2 py-1.5">
      <div className="text-[10px] text-dim">{k}</div>
      <div className="num text-xs text-fg">{v}</div>
    </div>
  )
}
