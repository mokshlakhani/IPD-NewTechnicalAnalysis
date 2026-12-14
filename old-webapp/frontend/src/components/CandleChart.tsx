import {
  type AutoscaleInfo,
  type Logical,
  CandlestickSeries,
  ColorType,
  LineStyle,
  createChart,
  createSeriesMarkers,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from 'lightweight-charts'
import { MagnifyingGlassMinus, MagnifyingGlassPlus, ArrowsOutLineHorizontal } from '@phosphor-icons/react'
import { useEffect, useRef } from 'react'
import type { Candle } from '../lib/api'

export interface Level {
  price: number
  title: string
  color: string
  lineStyle?: 'dashed' | 'dotted' | 'solid'
  lineWidth?: 1 | 2
}

/** A supply/demand/entry zone drawn as a box from its base candles to the right edge (or optional `to`). */
export interface Zone {
  label: string
  top: number
  bottom: number
  from: number | null
  to?: number | null
  kind: 'demand' | 'supply'
  strong: boolean
  isEntry?: boolean
  fresh?: boolean
}

/** An Entry or Exit point marker anchored to a chart candle. */
export interface ChartMarker {
  time: number
  position: 'aboveBar' | 'belowBar' | 'inBar'
  shape: 'arrowUp' | 'arrowDown' | 'circle' | 'square'
  color: string
  text: string
  size?: number
}

const GAIN = '#34d399'
const LOSS = '#fb7185'

function snapToCandleTime(targetSec: number, times: number[]): number | null {
  if (!times.length) return null
  if (targetSec <= times[0]) return times[0]
  if (targetSec >= times[times.length - 1]) return times[times.length - 1]
  // Binary search for largest candle time <= targetSec (so intraday fill_time on a daily chart snaps to that trading day!)
  let lo = 0
  let hi = times.length - 1
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    if (times[mid] === targetSec) return times[mid]
    if (times[mid] < targetSec) lo = mid + 1
    else hi = mid - 1
  }
  return times[Math.max(0, hi)]
}

/** Candlestick chart. Candle times are naive IST wall-clock encoded as UTC seconds, so the axis shows exchange time. */
export default function CandleChart({
  candles,
  levels,
  zones = [],
  markers = [],
  fitZones = false,
}: {
  candles: Candle[]
  levels: Level[]
  zones?: Zone[]
  markers?: ChartMarker[]
  fitZones?: boolean
}) {
  const host = useRef<HTMLDivElement>(null)
  const layer = useRef<HTMLDivElement>(null)
  const chart = useRef<IChartApi | null>(null)
  const series = useRef<ISeriesApi<'Candlestick'> | null>(null)
  const markersPlugin = useRef<ISeriesMarkersPluginApi<Time> | null>(null)
  const lines = useRef<IPriceLine[]>([])
  const barCount = useRef(0)

  const fitChart = () => {
    const ts = chart.current?.timeScale()
    if (!ts) return
    if (barCount.current > 4) {
      ts.setVisibleLogicalRange({ from: -2.5, to: barCount.current + 5.5 })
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
      rightPriceScale: { borderColor: 'rgba(148,163,184,0.15)', scaleMargins: { top: 0.14, bottom: 0.14 } },
      timeScale: { borderColor: 'rgba(148,163,184,0.15)', timeVisible: true, secondsVisible: false, rightOffset: 6 },
      crosshair: { vertLine: { color: 'rgba(148,163,184,0.4)' }, horzLine: { color: 'rgba(148,163,184,0.4)' } },
      handleScroll: { mouseWheel: false, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
      handleScale: { mouseWheel: false, pinch: true, axisPressedMouseMove: { time: true, price: true }, axisDoubleClickReset: true },
    })
    chart.current = c
    const s = c.addSeries(CandlestickSeries, {
      upColor: GAIN,
      downColor: LOSS,
      borderUpColor: GAIN,
      borderDownColor: LOSS,
      wickUpColor: GAIN,
      wickDownColor: LOSS,
    })
    series.current = s
    markersPlugin.current = createSeriesMarkers(s, [])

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
      markersPlugin.current?.detach()
      markersPlugin.current = null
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
    series.current.priceScale().applyOptions({ autoScale: true })
    fitChart()
  }, [candles])

  useEffect(() => {
    const s = series.current
    if (!s) return
    lines.current.forEach((l) => s.removePriceLine(l))
    lines.current = levels
      .filter((l) => Number.isFinite(l.price) && l.price > 0)
      .map((l) => {
        const lineStyle =
          l.lineStyle === 'solid'
            ? LineStyle.Solid
            : l.lineStyle === 'dotted'
              ? LineStyle.Dotted
              : LineStyle.Dashed
        return s.createPriceLine({
          price: l.price,
          color: l.color,
          lineWidth: l.lineWidth ?? 1,
          lineStyle,
          axisLabelVisible: true,
          title: l.title,
        })
      })
  }, [levels, candles])

  useEffect(() => {
    const mp = markersPlugin.current
    if (!mp) return
    if (!candles.length || !markers.length) {
      mp.setMarkers([])
      return
    }
    const times = candles.map((k) => k.time)
    const snapped: SeriesMarker<Time>[] = []
    for (const m of markers) {
      const t = snapToCandleTime(m.time, times)
      if (t === null) continue
      snapped.push({
        time: t as UTCTimestamp,
        position: m.position,
        shape: m.shape,
        color: m.color,
        text: m.text,
        size: m.size ?? 1.25,
      })
    }
    snapped.sort((a, b) => Number(a.time) - Number(b.time))
    mp.setMarkers(snapped)
  }, [markers, candles])

  useEffect(() => {
    const c = chart.current
    const s = series.current
    const ov = layer.current
    const el = host.current
    if (!c || !s || !ov || !el) return

    const extra = [
      ...(fitZones ? zones.flatMap((z) => [z.top, z.bottom]) : []),
      ...levels.map((l) => l.price),
    ].filter((v) => Number.isFinite(v) && v > 0)

    s.applyOptions({
      autoscaleInfoProvider: (base: () => AutoscaleInfo | null) => {
        const r = base()
        if (!r || !r.priceRange || !extra.length) return r
        const lo = r.priceRange.minValue
        const hi = r.priceRange.maxValue
        const bounded = fitZones ? extra : extra.filter((v) => v >= lo * 0.78 && v <= hi * 1.22)
        if (!bounded.length) return r
        return {
          ...r,
          priceRange: { minValue: Math.min(lo, ...bounded), maxValue: Math.max(hi, ...bounded) },
        }
      },
    })
    s.priceScale().applyOptions({ autoScale: true })

    const times = candles.map((k) => k.time)

    // Render order: HTF background boxes first, regular LTF next, Entry Zone on top so Entry is always crisp.
    const ordered = [...zones].sort((a, b) => {
      const rank = (z: Zone) => (z.isEntry ? 2 : z.strong ? 1 : 0)
      return rank(a) - rank(b)
    })

    const items = ordered
      .map((z) => {
        let startIdx = 0
        let early = false
        if (z.from !== null && times.length > 0) {
          if (z.from < times[0]) {
            startIdx = 0
            early = true
          } else {
            const found = times.findIndex((t) => t >= z.from!)
            if (found === -1) return null // Zone formed strictly after the visible candle range
            startIdx = found
          }
        }
        let endIdx: number | null = null
        if (z.to != null && times.length > 0) {
          const foundEnd = times.findIndex((t) => t >= z.to!)
          endIdx = foundEnd === -1 ? times.length - 1 : Math.max(startIdx + 1, foundEnd)
        }

        const isDem = z.kind === 'demand'
        const rgb = isDem ? '52,211,153' : '251,113,133'
        const accentHex = isDem ? '#34d399' : '#fb7185'
        const d = document.createElement('div')
        if (z.isEntry) {
          d.style.cssText = `position:absolute;border:1.5px solid rgba(${rgb},0.92);border-left:3px solid ${accentHex};background:rgba(${rgb},0.22);border-radius:3px;box-sizing:border-box`
        } else if (z.strong) {
          d.style.cssText = `position:absolute;border:1px solid rgba(${rgb},0.72);background:rgba(${rgb},0.13);border-radius:3px;box-sizing:border-box`
        } else {
          d.style.cssText = `position:absolute;border:1px dashed rgba(${rgb},0.55);background:rgba(${rgb},0.07);border-radius:3px;box-sizing:border-box`
        }
        ov.appendChild(d)

        // Create label pill as a sibling in `ov` so narrow boxes near the right edge NEVER clip or hide their labels.
        const pill = document.createElement('span')
        const borderCol = z.isEntry ? `rgba(${rgb},0.95)` : `rgba(${rgb},0.5)`
        const bgCol = z.isEntry ? 'rgba(6,10,16,0.92)' : 'rgba(6,10,16,0.82)'
        const textCol = z.isEntry ? (isDem ? '#6ee7b7' : '#fda4af') : '#e2e8f0'
        const weight = z.isEntry ? '600' : '500'
        pill.style.cssText = `position:absolute;background:${bgCol};border:1px solid ${borderCol};padding:1px 6px;border-radius:4px;font-size:10px;font-weight:${weight};line-height:1.35;color:${textCol};white-space:nowrap;font-family:Geist Mono Variable,ui-monospace,monospace;letter-spacing:0.01em`
        pill.textContent = `${z.label}${early ? ' · earlier' : ''}`
        ov.appendChild(pill)

        return { z, d, pill, startIdx, endIdx }
      })
      .filter((x): x is NonNullable<typeof x> => x !== null)

    let dead = false
    let pending = 0
    const draw = () => {
      if (dead) return
      const w = el.clientWidth - (c.priceScale('right').width() || 0)
      const h = el.clientHeight
      if (w <= 0 || h <= 0) return
      const placed: { x: number; y: number; w: number }[] = []

      for (const { z, d, pill, startIdx, endIdx } of items) {
        const xStart = c.timeScale().logicalToCoordinate(startIdx as Logical)
        const y1 = s.priceToCoordinate(z.top)
        const y2 = s.priceToCoordinate(z.bottom)
        if (xStart === null || y1 === null || y2 === null) {
          d.style.display = 'none'
          pill.style.display = 'none'
          continue
        }
        const top = Math.min(y1, y2)
        const boxH = Math.max(Math.abs(y2 - y1), 5)
        if (top + boxH < 0 || top > h) {
          d.style.display = 'none'
          pill.style.display = 'none'
          continue
        }

        let rightEdge = w
        if (endIdx !== null) {
          const xEnd = c.timeScale().logicalToCoordinate(endIdx as Logical)
          if (xEnd !== null) rightEdge = Math.min(w, Math.max(xStart + 16, xEnd + 8))
        }

        const left = Math.max(0, Math.min(w - 14, xStart - 3))
        const boxW = Math.max(14, rightEdge - left)
        if (left >= w || rightEdge <= 0) {
          d.style.display = 'none'
          pill.style.display = 'none'
          continue
        }

        d.style.display = 'block'
        d.style.left = `${left}px`
        d.style.width = `${Math.min(boxW, w - left)}px`
        d.style.top = `${top}px`
        d.style.height = `${boxH}px`

        // Always show label pill — place inside/beside box, clamped inside chart width, nudged on collision.
        pill.style.display = 'inline-block'
        const pw = pill.offsetWidth || Math.min(180, pill.textContent!.length * 6.5 + 14)
        const ph = 18

        // Preferred X: inside left of box; if box is too narrow near the right edge, align pill right edge to chart edge - 6
        let lx = left + 6
        if (lx + pw > w - 6) {
          lx = Math.max(6, Math.min(left - pw - 6, w - pw - 6))
          if (lx < 6) lx = Math.max(6, w - pw - 6)
        }
        // Preferred Y: Entry / strong inside top (or just above if thin box); HTF at bottom edge
        let ly = z.strong || z.isEntry ? (boxH >= 24 ? top + 3 : top - ph - 3) : top + boxH - ph - 3
        ly = Math.max(36, Math.min(h - ph - 6, ly))

        const overlaps = (cx: number, cy: number) =>
          placed.some((p) => Math.abs(cy - p.y) < ph + 2 && cx < p.x + p.w + 6 && cx + pw + 6 > p.x)

        if (overlaps(lx, ly)) {
          // Try shifting right inside the box first
          const shiftX = lx + pw + 10
          if (shiftX + pw < w - 6 && !overlaps(shiftX, ly)) {
            lx = shiftX
          } else {
            // Try placing above or below the box
            const aboveY = Math.max(36, top - ph - 3)
            const belowY = Math.min(h - ph - 6, top + boxH + 3)
            if (!overlaps(lx, aboveY)) ly = aboveY
            else if (!overlaps(lx, belowY)) ly = belowY
            else ly = Math.min(h - ph - 6, ly + ph + 3)
          }
        }

        pill.style.left = `${lx}px`
        pill.style.top = `${ly}px`
        placed.push({ x: lx, y: ly, w: pw })
      }
    }

    const raf = () => {
      cancelAnimationFrame(pending)
      pending = requestAnimationFrame(draw)
    }
    const onPointerDrag = (e: PointerEvent) => {
      if (e.buttons !== 0) raf()
    }
    c.timeScale().subscribeVisibleLogicalRangeChange(raf)
    c.subscribeCrosshairMove(raf)
    el.addEventListener('pointermove', onPointerDrag)
    el.addEventListener('dblclick', raf)
    const ro = new ResizeObserver(raf)
    ro.observe(el)
    // Run two frames so autoscale priceRange settles before initial box placement
    raf()
    const settleTimer = window.setTimeout(raf, 60)

    return () => {
      dead = true
      cancelAnimationFrame(pending)
      window.clearTimeout(settleTimer)
      ro.disconnect()
      c.timeScale().unsubscribeVisibleLogicalRangeChange(raf)
      c.unsubscribeCrosshairMove(raf)
      el.removeEventListener('pointermove', onPointerDrag)
      el.removeEventListener('dblclick', raf)
      items.forEach((b) => {
        b.d.remove()
        b.pill.remove()
      })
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
