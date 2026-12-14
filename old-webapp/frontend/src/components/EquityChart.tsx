import { ColorType, LineSeries, LineStyle, createChart, type IChartApi } from 'lightweight-charts'
import { useEffect, useRef, useState } from 'react'
import type { IterSummaryRow } from '../lib/research'
import Segmented from './Segmented'

type Mode = 'equity' | 'drawdown'

const SERIES_SPEC = [
  { id: 'iter10', label: 'Iter 10 (GZ Compound)', color: '#34d399', width: 3 },
  { id: 'iter9', label: 'Iter 9 (Fixed Rs 1k)', color: '#38bdf8', width: 2 },
  { id: 'iter5', label: 'Iter 5 (Base3 Ensemble)', color: '#fbbf24', width: 2 },
  { id: 'iter0', label: 'Iter 0 (Baseline v6)', color: '#fb7185', width: 1 },
] as const

export default function EquityChart({ rows }: { rows: IterSummaryRow[] }) {
  const host = useRef<HTMLDivElement>(null)
  const [mode, setMode] = useState<Mode>('equity')

  useEffect(() => {
    if (!host.current) return
    const chart: IChartApi = createChart(host.current, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: 'transparent' },
        textColor: '#94a3b8',
        fontFamily: 'Geist Mono Variable, ui-monospace, monospace',
        fontSize: 11,
      },
      grid: { vertLines: { color: 'rgba(148,163,184,0.07)' }, horzLines: { color: 'rgba(148,163,184,0.07)' } },
      rightPriceScale: { borderColor: 'rgba(148,163,184,0.18)', scaleMargins: { top: 0.14, bottom: 0.14 } },
      timeScale: { borderColor: 'rgba(148,163,184,0.18)', rightOffset: 4 },
    })

    for (const sp of SERIES_SPEC) {
      const r = rows.find((x) => x.id === sp.id)
      if (!r || !r.dates?.length) continue
      const vals = mode === 'equity' ? r.equity_curve : r.drawdown_curve
      if (!vals?.length) continue
      const line = chart.addSeries(LineSeries, {
        color: sp.color,
        lineWidth: sp.width as 1 | 2 | 3 | 4,
        lineStyle: sp.id === 'iter0' ? LineStyle.Dashed : LineStyle.Solid,
        priceLineVisible: false,
        lastValueVisible: sp.id === 'iter10',
        title: sp.id === 'iter10' ? 'Iter 10' : '',
      })
      line.setData(r.dates.map((t, idx) => ({ time: t, value: vals[idx] })))
    }
    chart.timeScale().fitContent()

    return () => chart.remove()
  }, [rows, mode])

  return (
    <section className="rounded-2xl glass p-5" aria-labelledby="eq-chart-h">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 id="eq-chart-h" className="font-semibold">
            Cumulative Out-of-Sample Curve (2023–2026-10-01)
          </h2>
          <p className="mt-1 text-xs text-dim">
            Pooled Rs 3,00,000 capital after 0.20% round-trip costs across all OOS iterations.
          </p>
        </div>
        <Segmented
          label="Curve display mode"
          value={mode}
          onChange={setMode}
          itemClassName="py-1 px-2.5 text-xs"
          options={[
            { id: 'equity', label: 'Equity (Rs)' },
            { id: 'drawdown', label: 'Drawdown (%)' },
          ]}
        />
      </div>

      <div className="mt-3 flex flex-wrap gap-4 text-xs text-dim">
        {SERIES_SPEC.map((sp) => (
          <span key={sp.id} className="inline-flex items-center gap-1.5">
            <i className="h-2 w-2 rounded-full" style={{ backgroundColor: sp.color }} aria-hidden="true" />
            <span>{sp.label}</span>
          </span>
        ))}
      </div>

      <div ref={host} className="mt-3 h-[340px] w-full" aria-label={`Portfolio ${mode} chart`} />
    </section>
  )
}
