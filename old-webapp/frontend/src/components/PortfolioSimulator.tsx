import { AreaSeries, ColorType, createChart } from 'lightweight-charts'
import { Sliders } from '@phosphor-icons/react'
import { useEffect, useId, useRef, useState } from 'react'
import type { IterId } from '../lib/api'
import { runSimulation, type SimResponse } from '../lib/research'
import { inr } from '../lib/sizing'

const ITER_OPTIONS: { id: IterId; label: string }[] = [
  { id: 'iter10', label: 'Iter 10 (GZ 10% DD Compound)' },
  { id: 'iter9', label: 'Iter 9 (Venn-Abers RMZ, Rs 1k Base)' },
  { id: 'iter8', label: 'Iter 8 (India VIX VRP + ScaleOut)' },
  { id: 'iter7', label: 'Iter 7 (RMZ Behavioral Factors)' },
  { id: 'iter6', label: 'Iter 6 (Volume Conviction Tilt)' },
  { id: 'iter5', label: 'Iter 5 (Base3 Ensemble & Kelly)' },
  { id: 'iter0', label: 'Iter 0 (Baseline v6)' },
]

export default function PortfolioSimulator() {
  const capId = useId()
  const scaleId = useId()
  const compId = useId()
  const secId = useId()
  const iterSelectId = useId()

  const [iterId, setIterId] = useState<IterId>('iter10')
  const [capital, setCapital] = useState(300000)
  const [riskScale, setRiskScale] = useState(1.0)
  const [secCap, setSecCap] = useState(2)
  const [compounding, setCompounding] = useState(true)
  const [sim, setSim] = useState<SimResponse | null>(null)
  const [settledKey, setSettledKey] = useState('')
  const reqKey = `${iterId}|${capital}|${riskScale}|${secCap}|${compounding}`
  const loading = settledKey !== reqKey

  const chartHost = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const ac = new AbortController()
    runSimulation({ iter_id: iterId, capital, risk_scale: riskScale, max_sector_concurrent: secCap, compounding }, ac.signal)
      .then((res) => {
        if (ac.signal.aborted) return
        setSim(res)
        setSettledKey(reqKey)
      })
      .catch(() => {
        if (!ac.signal.aborted) setSettledKey(reqKey)
      })
    return () => ac.abort()
  }, [iterId, capital, riskScale, secCap, compounding, reqKey])

  useEffect(() => {
    if (!chartHost.current || !sim?.dates?.length || !sim?.equity_curve?.length) return
    const chart = createChart(chartHost.current, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: 'transparent' },
        textColor: '#94a3b8',
        fontFamily: 'Geist Mono Variable, ui-monospace, monospace',
        fontSize: 11,
      },
      grid: { vertLines: { color: 'rgba(148,163,184,0.06)' }, horzLines: { color: 'rgba(148,163,184,0.06)' } },
      rightPriceScale: { borderColor: 'rgba(148,163,184,0.16)', scaleMargins: { top: 0.14, bottom: 0.12 } },
      timeScale: { borderColor: 'rgba(148,163,184,0.16)', rightOffset: 4 },
    })
    const area = chart.addSeries(AreaSeries, {
      lineColor: '#34d399',
      topColor: 'rgba(52, 211, 153, 0.28)',
      bottomColor: 'rgba(52, 211, 153, 0.02)',
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: false,
    })
    area.setData(sim.dates.map((d, i) => ({ time: d, value: sim.equity_curve![i] })))
    chart.timeScale().fitContent()
    return () => chart.remove()
  }, [sim])

  const capProgressStyle = {
    '--attr-min': 100000,
    '--attr-max': 1000000,
    '--control-value': capital,
  } as React.CSSProperties

  const scaleProgressStyle = {
    '--attr-min': 0.5,
    '--attr-max': 2.0,
    '--control-value': riskScale,
  } as React.CSSProperties

  return (
    <section className="rounded-2xl glass p-5" aria-labelledby="sim-h">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Sliders size={18} weight="duotone" className="text-accent" aria-hidden="true" />
          <h2 id="sim-h" className="font-semibold">
            Interactive Capital &amp; Grossman-Zhou Simulator
          </h2>
        </div>
        <span className="rounded-full bg-muted px-2.5 py-0.5 text-xs text-dim">{loading ? 'Simulating…' : '1x Cash Constraint'}</span>
      </div>
      <p className="mt-1 text-xs leading-relaxed text-dim">
        With Grossman-Zhou compounding active, trade risk dynamically scales with running equity (0.40% base) while capping drawdowns via surplus throttling. Turn compounding off for Fixed Rs 1,000 base mode.
      </p>

      <div className="mt-4 grid gap-5 lg:grid-cols-[320px_minmax(0,1fr)]">
        <div className="space-y-4">
          <div>
            <label htmlFor={iterSelectId} className="block text-xs text-dim">
              Engine Version
            </label>
            <select
              id={iterSelectId}
              value={iterId}
              onChange={(e) => {
                const next = e.target.value as IterId
                setIterId(next)
                if (next === 'iter10') setCompounding(true)
              }}
              className="mt-1 w-full rounded-lg border border-line bg-bg px-3 py-2 text-sm text-fg outline-none focus:border-accent"
            >
              {ITER_OPTIONS.map((o) => (
                <option key={o.id} value={o.id}>
                  {o.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <div className="flex items-center justify-between text-xs">
              <label htmlFor={capId} className="text-dim">
                Initial Capital
              </label>
              <span className="num text-fg">Rs {inr(capital)}</span>
            </div>
            <input
              id={capId}
              type="range"
              min={100000}
              max={1000000}
              step={50000}
              value={capital}
              aria-valuetext={`Rs ${inr(capital)}`}
              style={capProgressStyle}
              onChange={(e) => setCapital(Number(e.target.value))}
              className="range-slider mt-1"
            />
          </div>

          <div>
            <div className="flex items-center justify-between text-xs">
              <label htmlFor={scaleId} className="text-dim">
                Risk Scale Multiplier
              </label>
              <span className="num text-fg">{riskScale.toFixed(2)}x</span>
            </div>
            <input
              id={scaleId}
              type="range"
              min={0.5}
              max={2.0}
              step={0.1}
              value={riskScale}
              aria-valuetext={`${riskScale.toFixed(2)} times`}
              style={scaleProgressStyle}
              onChange={(e) => setRiskScale(Number(e.target.value))}
              className="range-slider mt-1"
            />
          </div>

          <div className="flex items-center justify-between gap-2 rounded-lg border border-line bg-bg px-3 py-2.5">
            <label htmlFor={compId} className="text-xs text-fg">
              Grossman-Zhou Equity Compounding
            </label>
            <input
              id={compId}
              type="checkbox"
              {...({ switch: '' } as Record<string, string>)}
              checked={compounding}
              onChange={(e) => setCompounding(e.target.checked)}
              className="switch-input"
            />
          </div>

          <div>
            <label htmlFor={secId} className="block text-xs text-dim">
              Max Sector Concurrency
            </label>
            <select
              id={secId}
              value={secCap}
              onChange={(e) => setSecCap(Number(e.target.value))}
              className="mt-1 w-full rounded-lg border border-line bg-bg px-3 py-2 text-sm text-fg outline-none focus:border-accent"
            >
              <option value={2}>2 positions / sector</option>
              <option value={1}>1 position / sector</option>
              <option value={3}>3 positions / sector</option>
              <option value={0}>Unlimited</option>
            </select>
          </div>
        </div>

        <div className="min-w-0">
          {sim && (
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              <SimKpi k="Net PnL" v={`${sim.net_pnl >= 0 ? '+' : '-'}Rs ${inr(Math.abs(Math.round(sim.net_pnl)))}`} tone={sim.net_pnl >= 0 ? 'text-accent' : 'text-loss'} />
              <SimKpi k="Return / CAGR" v={`${sim.total_return_pct.toFixed(1)}% / ${sim.cagr_pct.toFixed(1)}%`} />
              <SimKpi k="Sharpe / Sortino" v={`${sim.sharpe.toFixed(2)} / ${sim.sortino.toFixed(2)}`} />
              <SimKpi k="Max DD / Calmar" v={`${sim.max_dd_pct.toFixed(2)}% / ${sim.calmar.toFixed(2)}`} />
              <SimKpi k="Profit Factor" v={sim.profit_factor.toFixed(2)} />
              <SimKpi k="Deflated Sharpe" v={sim.dsr_prob.toFixed(3)} />
              <SimKpi k="Taken Trades" v={`${sim.taken}`} />
              <SimKpi k="Skipped (Cap/Sec)" v={`${sim.skipped_capital} / ${sim.skipped_sector}`} />
            </div>
          )}
          <div ref={chartHost} className="mt-3 h-[260px] w-full" aria-label="Simulated equity curve" />
        </div>
      </div>
    </section>
  )
}

function SimKpi({ k, v, tone = 'text-fg' }: { k: string; v: string; tone?: string }) {
  return (
    <div className="rounded-lg border border-line bg-bg px-3 py-2">
      <div className="text-[11px] text-dim">{k}</div>
      <div className={`num mt-0.5 text-sm font-medium ${tone}`}>{v}</div>
    </div>
  )
}
