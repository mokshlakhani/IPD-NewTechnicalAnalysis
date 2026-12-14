import { AreaSeries, ColorType, LineSeries, createChart } from 'lightweight-charts'
import { Pulse } from '@phosphor-icons/react'
import { useEffect, useRef, useState } from 'react'
import type { LatestMacro, MacroPoint } from '../lib/research'
import Segmented from './Segmented'

type ViewMode = 'vix_vrp' | 'breadth' | 'stress'

export default function MacroRegimeChart({
  timeline,
  latest,
}: {
  timeline: MacroPoint[]
  latest?: LatestMacro
}) {
  const host = useRef<HTMLDivElement>(null)
  const [view, setView] = useState<ViewMode>('vix_vrp')

  useEffect(() => {
    if (!host.current || !timeline.length) return
    const chart = createChart(host.current, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: 'transparent' },
        textColor: '#94a3b8',
        fontFamily: 'Geist Mono Variable, ui-monospace, monospace',
        fontSize: 11,
      },
      grid: { vertLines: { color: 'rgba(148,163,184,0.07)' }, horzLines: { color: 'rgba(148,163,184,0.07)' } },
      rightPriceScale: { borderColor: 'rgba(148,163,184,0.16)', scaleMargins: { top: 0.14, bottom: 0.14 } },
      timeScale: { borderColor: 'rgba(148,163,184,0.16)', rightOffset: 6 },
    })

    if (view === 'vix_vrp') {
      const s1 = chart.addSeries(LineSeries, { color: '#34d399', lineWidth: 2, priceLineVisible: false, lastValueVisible: false })
      const s2 = chart.addSeries(LineSeries, { color: '#38bdf8', lineWidth: 2, priceLineVisible: false, lastValueVisible: false })
      s1.setData(timeline.filter((p) => p.india_vix != null).map((p) => ({ time: p.date, value: p.india_vix! })))
      s2.setData(timeline.filter((p) => p.nifty_rv20 != null).map((p) => ({ time: p.date, value: p.nifty_rv20! })))
    } else if (view === 'breadth') {
      const s = chart.addSeries(AreaSeries, {
        lineColor: '#34d399',
        topColor: 'rgba(52,211,153,0.28)',
        bottomColor: 'rgba(52,211,153,0.02)',
        lineWidth: 2,
        priceLineVisible: false,
        lastValueVisible: false,
      })
      s.setData(timeline.filter((p) => p.breadth_50dma != null).map((p) => ({ time: p.date, value: p.breadth_50dma! })))
    } else {
      const s = chart.addSeries(LineSeries, { color: '#fb7185', lineWidth: 2, priceLineVisible: false, lastValueVisible: false })
      s.setData(timeline.filter((p) => p.macro_stress_score != null).map((p) => ({ time: p.date, value: p.macro_stress_score! })))
    }
    chart.timeScale().fitContent()
    return () => chart.remove()
  }, [timeline, view])

  return (
    <section className="rounded-2xl glass p-5" aria-labelledby="macro-h">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Pulse size={18} weight="duotone" className="text-accent" aria-hidden="true" />
          <h2 id="macro-h" className="font-semibold">
            India VIX VRP, NSE-500 Breadth &amp; Global Macro Stress (2021–2026-12)
          </h2>
        </div>
        <Segmented
          label="Macro indicator"
          value={view}
          onChange={setView}
          itemClassName="py-1 px-2.5 text-xs"
          options={[
            { id: 'vix_vrp', label: 'India VIX vs RV20' },
            { id: 'breadth', label: 'NSE-500 Breadth' },
            { id: 'stress', label: 'Macro Stress Z' },
          ]}
        />
      </div>

      {latest?.as_of && (
        <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-5 text-xs">
          <div className="rounded-lg border border-line bg-bg px-3 py-2">
            <div className="text-dim">As of</div>
            <div className="num text-fg">{latest.as_of}</div>
          </div>
          <div className="rounded-lg border border-line bg-bg px-3 py-2">
            <div className="text-dim">India VIX</div>
            <div className="num text-fg">{latest.india_vix?.toFixed(2) ?? '–'}%</div>
          </div>
          <div className="rounded-lg border border-line bg-bg px-3 py-2">
            <div className="text-dim">IV / RV Ratio</div>
            <div className="num text-accent">{latest.iv_rv_ratio?.toFixed(2) ?? '–'}x</div>
          </div>
          <div className="rounded-lg border border-line bg-bg px-3 py-2">
            <div className="text-dim">NSE-500 Breadth</div>
            <div className="num text-fg">{latest.breadth_50dma?.toFixed(1) ?? '–'}%</div>
          </div>
          <div className="rounded-lg border border-line bg-bg px-3 py-2">
            <div className="text-dim">Macro Stress</div>
            <div className={`num ${(latest.macro_stress_score ?? 0) > 1.25 ? 'text-loss' : 'text-accent'}`}>
              {latest.macro_stress_score != null ? `${latest.macro_stress_score >= 0 ? '+' : ''}${latest.macro_stress_score.toFixed(2)}` : '–'}
            </div>
          </div>
        </div>
      )}

      <div className="mt-3 flex flex-wrap gap-4 text-xs text-dim">
        {view === 'vix_vrp' ? (
          <>
            <span className="inline-flex items-center gap-1.5">
              <i className="h-2 w-2 rounded-full bg-[#34d399]" aria-hidden="true" />
              <span>India VIX (%)</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <i className="h-2 w-2 rounded-full bg-[#38bdf8]" aria-hidden="true" />
              <span>NIFTY 20d Realized Vol (%)</span>
            </span>
          </>
        ) : view === 'breadth' ? (
          <span className="inline-flex items-center gap-1.5">
            <i className="h-2 w-2 rounded-full bg-[#34d399]" aria-hidden="true" />
            <span>NSE-500 Stocks Above 50 DMA (%)</span>
          </span>
        ) : (
          <span className="inline-flex items-center gap-1.5">
            <i className="h-2 w-2 rounded-full bg-[#fb7185]" aria-hidden="true" />
            <span>Global &amp; India Macro Stress Composite (z-score)</span>
          </span>
        )}
      </div>

      <div ref={host} className="mt-2 h-[260px] w-full" aria-label="Macro and volatility regime chart" />
    </section>
  )
}
