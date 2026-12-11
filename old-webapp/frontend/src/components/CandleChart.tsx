import {
  type AutoscaleInfo,
  type Logical,
  CandlestickSeries,
  ColorType,
  LineStyle,
  createChart,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type UTCTimestamp,
} from 'lightweight-charts'
import { MagnifyingGlassMinus, MagnifyingGlassPlus, ArrowsOutLineHorizontal } from '@phosphor-icons/react'
import { useEffect, useRef } from 'react'
import type { Candle } from '../lib/api'

export interface Level {
  price: number
  title: string
  color: string
}

/** A supply/demand zone drawn as a box from its base candles to the right edge. `from` = UTC seconds in the same naive-IST encoding as candles. */
export interface Zone {
  label: string
  top: number
  bottom: number
  from: number | null
  kind: 'demand' | 'supply'
  strong: boolean
}

const GAIN = '#34d399'
const LOSS = '#fb7185'

/** Candlestick chart. Candle times are naive IST wall-clock encoded as UTC seconds, so the axis shows exchange time. */
export default function CandleChart({
  candles,
  levels,
  zones = [],
  fitZones = false,
}: {
  candles: Candle[]
  levels: Level[]
  zones?: Zone[]
  fitZones?: boolean
}) {
  const host = useRef<HTMLDivElement>(null)
  const layer = useRef<HTMLDivElement>(null)
  const chart = useRef<IChartApi | null>(null)
  const series = useRef<ISeriesApi<'Candlestick'> | null>(null)
  const lines = useRef<IPriceLine[]>([])
  const barCount = useRef(0)

  const fitChart = () => {
    const ts = chart.current?.timeScale()
    if (!ts) return
    if (barCount.current > 4) {
      ts.setVisibleLogicalRange({ from: -2.5, to: barCount.current + 3.5 })
    } else {
      ts.fitContent()
    }
  }

  /** Scale the visible bar range by `factor` (>1 zooms out) around a logical index (default: the right edge), keeping at least 10 bars on screen. */
  const zoomBy = (factor: number, anchor?: number | null) => {
    const ts = chart.current?.timeScale()
    const r = ts?.getVisibleLogicalRange()
    if (!ts || !r) return
    const a = anchor ?? r.to
    const from = a - (a - r.from) * factor
    const to = a + (r.to - a) * factor
    if (to - from < 10) return
    ts.setVisibleLogicalRange({ from, to })
  }

  useEffect(() => {
    if (!host.current) return
    const c = createChart(host.current, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: 'transparent' },
        textColor: '#94a3b8',
        fontFamily: 'Geist Mono Variable, ui-monospace, monospace',
        fontSize: 11,
      },
      grid: { vertLines: { color: 'rgba(148,163,184,0.06)' }, horzLines: { color: 'rgba(148,163,184,0.06)' } },
      rightPriceScale: { borderColor: 'rgba(148,163,184,0.15)', scaleMargins: { top: 0.12, bottom: 0.12 } },
      timeScale: { borderColor: 'rgba(148,163,184,0.15)', timeVisible: true, secondsVisible: false, rightOffset: 4 },
      crosshair: { vertLine: { color: 'rgba(148,163,184,0.4)' }, horzLine: { color: 'rgba(148,163,184,0.4)' } },
      handleScroll: { mouseWheel: false, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
      handleScale: { mouseWheel: false, pinch: true, axisPressedMouseMove: { time: true, price: true }, axisDoubleClickReset: true },
    })
    chart.current = c
    series.current = c.addSeries(CandlestickSeries, {
      upColor: GAIN,
      downColor: LOSS,
      borderUpColor: GAIN,
      borderDownColor: LOSS,
      wickUpColor: GAIN,
      wickDownColor: LOSS,
    })
    const el = host.current
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return
      e.preventDefault()
      const x = e.clientX - el.getBoundingClientRect().left
      zoomBy(Math.exp(e.deltaY * (e.ctrlKey && !e.metaKey ? 0.01 : 0.002)), c.timeScale().coordinateToLogical(x))
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => {
      el.removeEventListener('wheel', onWheel)
      c.remove()
      chart.current = null
      series.current = null
      lines.current = []
    }
  }, [])

  useEffect(() => {
    if (!series.current) return
    barCount.current = candles.length
    series.current.setData(candles.map((k) => ({ ...k, time: k.time as UTCTimestamp })))
    fitChart()
  }, [candles])

  useEffect(() => {
    const s = series.current
    if (!s) return
    lines.current.forEach((l) => s.removePriceLine(l))
    lines.current = levels
      .filter((l) => l.price > 0)
      .map((l) =>
        s.createPriceLine({ price: l.price, color: l.color, lineWidth: 1, lineStyle: LineStyle.Dashed, axisLabelVisible: true, title: l.title }),
      )
  }, [levels, candles])

  useEffect(() => {
    const c = chart.current
    const s = series.current
    const ov = layer.current
    const el = host.current
    if (!c || !s || !ov || !el) return

    const extra = [
      ...(fitZones ? zones.flatMap((z) => [z.top, z.bottom]) : []),
      ...levels.map((l) => l.price),
    ].filter((v) => v > 0)

    s.applyOptions({
      autoscaleInfoProvider: (base: () => AutoscaleInfo | null) => {
        const r = base()
        if (!r || !r.priceRange || !extra.length) return r
        const lo = r.priceRange.minValue
        const hi = r.priceRange.maxValue
        const bounded = fitZones ? extra : extra.filter((v) => v >= lo * 0.75 && v <= hi * 1.25)
        if (!bounded.length) return r
        return {
          ...r,
          priceRange: { minValue: Math.min(lo, ...bounded), maxValue: Math.max(hi, ...bounded) },
        }
      },
    })

    const times = candles.map((k) => k.time)
    const boxes = zones.map((z) => {
      const d = document.createElement('div')
      const rgb = z.kind === 'demand' ? '52,211,153' : '251,113,133'
      d.style.cssText = `position:absolute;border:1px ${z.strong ? 'solid' : 'dashed'} rgba(${rgb},${z.strong ? 0.85 : 0.5});background:rgba(${rgb},${z.strong ? 0.22 : 0.08});border-radius:3px`
      const early = z.from !== null && times.length > 0 && z.from < times[0]
      const span = document.createElement('span')
      const vPos = z.strong ? 'top:3px' : 'bottom:3px'
      span.style.cssText = `position:absolute;left:6px;${vPos};background:rgba(4,5,8,0.8);padding:1px 5px;border-radius:3px;font-size:10px;line-height:1.3;color:#e6ebf2;white-space:nowrap`
      span.textContent = `${z.label}${early ? ' · earlier' : ''}`
      d.appendChild(span)
      ov.appendChild(d)
      const i = z.from === null ? 0 : Math.max(0, times.findIndex((t) => t >= z.from!))
      return { z, d, span, i: i < 0 ? times.length - 1 : i }
    })

    let dead = false
    let pending = 0
    const draw = () => {
      if (dead) return
      const w = el.clientWidth - (c.priceScale('right').width() || 0)
      const h = el.clientHeight
      const placedLabels: { x: number; y: number }[] = []

      for (const { z, d, span, i } of boxes) {
        const x = c.timeScale().logicalToCoordinate(i as Logical)
        const y1 = s.priceToCoordinate(z.top)
        const y2 = s.priceToCoordinate(z.bottom)
        if (x === null || y1 === null || y2 === null) {
          d.style.display = 'none'
          continue
        }
        const top = Math.min(y1, y2)
        const boxH = Math.max(Math.abs(y2 - y1), 2)
        if (top + boxH < 0 || top > h) {
          d.style.display = 'none'
          continue
        }
        const left = Math.max(0, x - 3)
        const boxW = Math.max(w - left, 0)
        d.style.display = left < w ? 'block' : 'none'
        d.style.left = `${left}px`
        d.style.width = `${boxW}px`
        d.style.top = `${top}px`
        d.style.height = `${boxH}px`

        // Prevent zone label collisions
        let labelLeft = 6
        const labelY = z.strong ? top + 10 : top + boxH - 10
        let labelX = left + labelLeft
        const collides = (lx: number, ly: number) =>
          placedLabels.some((p) => Math.abs(ly - p.y) < 16 && Math.abs(lx - p.x) < 92)
        if (collides(labelX, labelY)) {
          if (boxW > 190) {
            labelLeft = 98
            labelX = left + labelLeft
          }
        }
        if (collides(labelX, labelY) || boxW < 64) {
          span.style.display = 'none'
        } else {
          span.style.display = 'inline-block'
          span.style.left = `${labelLeft}px`
          placedLabels.push({ x: labelX, y: labelY })
        }
      }
    }
    const raf = () => {
      cancelAnimationFrame(pending)
      pending = requestAnimationFrame(draw)
    }
    c.timeScale().subscribeVisibleLogicalRangeChange(raf)
    c.subscribeCrosshairMove(raf)
    const ro = new ResizeObserver(raf)
    ro.observe(el)
    raf()
    return () => {
      dead = true
      cancelAnimationFrame(pending)
      ro.disconnect()
      c.timeScale().unsubscribeVisibleLogicalRangeChange(raf)
      c.unsubscribeCrosshairMove(raf)
      boxes.forEach((b) => b.d.remove())
    }
  }, [zones, candles, levels, fitZones])

  const btn =
    'flex h-8 w-8 items-center justify-center rounded-lg border border-line bg-bg/80 text-dim backdrop-blur transition-colors duration-200 hover:text-fg'
  return (
    <div className="relative h-full w-full">
      <div ref={host} className="h-full w-full" role="img" aria-label="Candlestick price chart" />
      <div ref={layer} className="pointer-events-none absolute inset-0 z-[5] overflow-hidden" aria-hidden="true" />
      <div className="absolute left-2 top-2 z-10 flex items-center gap-1">
        <button type="button" className={btn} aria-label="Zoom in" onClick={() => zoomBy(0.7)}>
          <MagnifyingGlassPlus size={16} aria-hidden="true" />
        </button>
        <button type="button" className={btn} aria-label="Zoom out" onClick={() => zoomBy(1 / 0.7)}>
          <MagnifyingGlassMinus size={16} aria-hidden="true" />
        </button>
        <button type="button" className={btn} aria-label="Fit all bars" onClick={fitChart}>
          <ArrowsOutLineHorizontal size={16} aria-hidden="true" />
        </button>
        <span className="ml-1 hidden text-xs text-dim sm:inline">Ctrl/⌘ + scroll to zoom</span>
      </div>
    </div>
  )
}
