import { useGSAP } from '@gsap/react'
import { MagnifyingGlass, WarningCircle } from '@phosphor-icons/react'
import gsap from 'gsap'
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import Baselines from '../components/Baselines'
import CandleChart, { type ChartMarker, type Level, type Zone } from '../components/CandleChart'
import LiveSetups from '../components/LiveSetups'
import MLInsights from '../components/MLInsights'
import Nav from '../components/Nav'
import Segmented from '../components/Segmented'
import TradeCalculator from '../components/TradeCalculator'
import TradesTable from '../components/TradesTable'
import {
  FALLBACK_SYMBOLS,
  SymbolError,
  fetchCandles,
  searchSymbols,
  type ApiZone,
  type CandleFetchOpts,
  type CandleResult,
  type Interval,
  type SymbolHit,
  type TradeRow,
} from '../lib/api'
import { loadResearch, toChartTime, type LatestMacro, type Setup } from '../lib/research'
import { inr, parseNum, type ZoneType } from '../lib/sizing'

const INTERVALS: { id: Interval; label: string }[] = [
  { id: '15m', label: '15m' },
  { id: '60m', label: '60m' },
  { id: '2h', label: '2h' },
  { id: '1d', label: 'Daily' },
]

const COMBO_TO_INTERVAL: Record<string, Interval> = {
  DIT15: '15m',
  DIT60: '60m',
  WIT: '2h',
  MIT: '1d',
  RMZ: '1d',
}

const COMBO_TF: Record<string, { ltf: string; htf: string | null }> = {
  DIT15: { ltf: '15m', htf: 'Daily' },
  DIT60: { ltf: '60m', htf: 'Daily' },
  WIT: { ltf: '2h', htf: 'Weekly' },
  MIT: { ltf: 'Daily', htf: 'Monthly' },
  RMZ: { ltf: 'Daily', htf: null },
}

const round2 = (n: number) => (Math.round(n * 100) / 100).toString()
const fmtPrice = (n: number) => n.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })

function nearestZoneToPrice(zones: ApiZone[], price: number): ApiZone | null {
  if (!zones.length || !(price > 0)) return null
  const fresh = zones.filter((z) => z.fresh)
  const pool = fresh.length ? fresh : zones
  let best = pool[0]
  let bestDist = Math.abs(best.proximal - price) / price
  for (const z of pool) {
    const d = Math.abs(z.proximal - price) / price
    if (d < bestDist) {
      best = z
      bestDist = d
    }
  }
  return best
}

export default function Desk() {
  const root = useRef<HTMLDivElement>(null)
  const chartSectionRef = useRef<HTMLElement>(null)
  const [symbol, setSymbol] = useState('RELIANCE')
  const [query, setQuery] = useState('RELIANCE')
  const [hits, setHits] = useState<SymbolHit[]>(FALLBACK_SYMBOLS)
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(-1)
  const [interval, setIntervalId] = useState<Interval>('15m')
  const [selectedTrade, setSelectedTrade] = useState<TradeRow | null>(null)
  const [result, setResult] = useState<CandleResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const needsLevels = useRef(true)
  const pinned = useRef(false)
  const [setup, setSetup] = useState<Setup | null>(null)
  const [type, setType] = useState<ZoneType>('demand')
  const [entry, setEntry] = useState('')
  const [stop, setStop] = useState('')
  const [rr, setRr] = useState(2)
  const [activeCombo, setActiveCombo] = useState<string | undefined>(undefined)
  const [macro, setMacro] = useState<LatestMacro | null>(null)

  useEffect(() => {
    loadResearch().then((d) => {
      if (d?.latest_macro) setMacro(d.latest_macro)
    })
  }, [])

  useGSAP(
    () => {
      gsap.matchMedia().add('(prefers-reduced-motion: no-preference)', () => {
        gsap.from('.panel', { opacity: 0, y: 24, duration: 0.6, stagger: 0.08, ease: 'power3.out' })
      })
    },
    { scope: root },
  )

  const scrollToChart = () => {
    const el = chartSectionRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    if (rect.top < 0 || rect.top > window.innerHeight * 0.45) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
  }

  // Candles: reload on symbol, interval, activeCombo, or inspected trade change.
  useEffect(() => {
    const ac = new AbortController()
    setLoading(true)
    setError(null)
    let opts: CandleFetchOpts | undefined
    if (selectedTrade || activeCombo) {
      opts = {
        combo: activeCombo,
        entryTime: selectedTrade?.entry_time ?? undefined,
        exitTime: selectedTrade?.exit_time ?? undefined,
        ltfFormedAt: selectedTrade?.ltf_formed_at ?? undefined,
        htfFormedAt: selectedTrade?.htf_formed_at ?? undefined,
        tradeType: selectedTrade?.type === 'supply' ? 'supply' : selectedTrade?.type === 'demand' ? 'demand' : undefined,
        entryPrice: selectedTrade?.entry_price ?? undefined,
        stop: selectedTrade?.stop ?? undefined,
      }
    }
    fetchCandles(symbol, interval, ac.signal, opts)
      .then((r) => {
        setResult(r)
        setLoading(false)
      })
      .catch((e) => {
        if (ac.signal.aborted) return
        setLoading(false)
        if (e instanceof SymbolError) {
          setResult(null)
          setError(e.message)
        }
      })
    return () => ac.abort()
  }, [symbol, interval, selectedTrade, activeCombo])

  // A different symbol means different prices: levels restart unless pinned to a setup/trade.
  useEffect(() => {
    needsLevels.current = !pinned.current
    pinned.current = false
  }, [symbol])

  // Symbol suggestions (debounced).
  useEffect(() => {
    const ac = new AbortController()
    const t = setTimeout(
      () =>
        searchSymbols(query, ac.signal)
          .then((h) => {
            setHits(h)
            setActive(-1)
          })
          .catch(() => undefined),
      200,
    )
    return () => {
      clearTimeout(t)
      ac.abort()
    }
  }, [query])

  const last = result?.candles.at(-1)?.close ?? null

  const resetLevels = useCallback(
    (t: ZoneType, anchorZones?: ApiZone[]) => {
      if (last === null) return
      const matching = (anchorZones ?? []).filter((z) => z.type === t)
      const picked = nearestZoneToPrice(matching, last)
      if (picked && Math.abs(picked.proximal - picked.distal) > 0) {
        setEntry(round2(picked.proximal))
        setStop(round2(picked.distal))
        return
      }
      setEntry(round2(last))
      setStop(round2(t === 'demand' ? last * 0.99 : last * 1.01))
    },
    [last],
  )

  useEffect(() => {
    if (!result || last === null || !needsLevels.current) return
    needsLevels.current = false
    const nearest = nearestZoneToPrice(result.ltf_zones ?? [], last)
    if (nearest && Math.abs(nearest.proximal - nearest.distal) > 0) {
      setType(nearest.type)
      setEntry(round2(nearest.proximal))
      setStop(round2(nearest.distal))
    } else {
      resetLevels(type)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result])

  const activeTrade = selectedTrade && selectedTrade.ticker?.replace(/\.NS$/i, '') === symbol ? selectedTrade : null
  const activeSetup = setup && setup.ticker === symbol ? setup : null

  const levels: Level[] = useMemo(() => {
    const e = parseNum(entry)
    const s = parseNum(stop)
    if (!(e > 0) || !(s > 0)) return []
    const risk = Math.abs(e - s)
    const valid = type === 'demand' ? s < e : s > e
    if (!valid) return []

    // Use exact target from trade/setup when values haven't been manually altered (eliminates 0.01 rounding mismatch)
    let target = e + (type === 'demand' ? rr : -rr) * risk
    if (
      activeTrade &&
      activeTrade.target != null &&
      activeTrade.entry_price != null &&
      activeTrade.stop != null &&
      Math.abs(e - activeTrade.entry_price) < 0.02 &&
      Math.abs(s - activeTrade.stop) < 0.02
    ) {
      target = activeTrade.target
    } else if (
      activeSetup &&
      activeSetup.target > 0 &&
      Math.abs(e - activeSetup.entry) < 0.02 &&
      Math.abs(s - activeSetup.stop) < 0.02
    ) {
      target = activeSetup.target
    }
    if (!(target > 0)) return []

    const out: Level[] = [
      { price: target, title: 'Target', color: '#34d399', lineStyle: 'dashed', lineWidth: 1 },
      { price: e, title: 'Entry', color: '#f1f5f9', lineStyle: 'solid', lineWidth: 1 },
      { price: s, title: 'Stop', color: '#fb7185', lineStyle: 'dashed', lineWidth: 1 },
    ]

    // When a historical trade exited at a scale-out/BE price distinct from Target & Stop, show an explicit Exit line
    if (activeTrade?.exit_price != null && activeTrade.exit_price > 0) {
      const ep = activeTrade.exit_price
      const nearTarget = Math.abs(ep - target) / Math.max(1e-6, target) < 0.0015
      const nearStop = Math.abs(ep - s) / Math.max(1e-6, s) < 0.0015
      if (!nearTarget && !nearStop) {
        const isWin = activeTrade.outcome?.toLowerCase() === 'win'
        out.push({
          price: ep,
          title: isWin ? 'Exit (Win)' : 'Exit (Loss)',
          color: isWin ? '#38bdf8' : '#fbbf24',
          lineStyle: 'dotted',
          lineWidth: 2,
        })
      }
    }
    return out
  }, [entry, stop, type, rr, activeTrade, activeSetup])

  const markers: ChartMarker[] = useMemo(() => {
    if (!activeTrade) return []
    const isDem = activeTrade.type !== 'supply'
    const entryTs = toChartTime(activeTrade.fill_time ?? activeTrade.entry_time)
    const exitTs = toChartTime(activeTrade.exit_time)
    const entryPx = activeTrade.fill_price ?? activeTrade.entry_price
    const exitPx = activeTrade.exit_price
    const isWin = activeTrade.outcome?.toLowerCase() === 'win'
    const rText =
      activeTrade.r_net != null
        ? `${activeTrade.r_net >= 0 ? '+' : ''}${activeTrade.r_net.toFixed(2)}R`
        : ''

    const out: ChartMarker[] = []
    if (entryTs !== null) {
      out.push({
        time: entryTs,
        position: isDem ? 'belowBar' : 'aboveBar',
        shape: isDem ? 'arrowUp' : 'arrowDown',
        color: isDem ? '#34d399' : '#fb7185',
        text: `ENTRY${entryPx != null ? ` ₹${fmtPrice(entryPx)}` : ''}`,
        size: 1.4,
      })
    }
    if (exitTs !== null) {
      // Place Exit opposite to Entry when on the same bar or for visual clarity
      const exitPos = isDem ? 'aboveBar' : 'belowBar'
      const labelPrefix = isWin ? 'EXIT WIN' : 'EXIT STOP'
      const pxSuffix = exitPx != null ? ` · ₹${fmtPrice(exitPx)}` : ''
      out.push({
        time: exitTs,
        position: exitPos,
        shape: 'circle',
        color: isWin ? '#34d399' : '#fb7185',
        text: `${labelPrefix}${rText ? ` ${rText}` : ''}${pxSuffix}`,
        size: 1.35,
      })
    }
    return out
  }, [activeTrade])

  const pickSetup = (s: Setup) => {
    setSetup(s)
    setSelectedTrade(null)
    setActiveCombo(s.strategy)
    pinned.current = s.ticker !== symbol
    needsLevels.current = false
    setIntervalId(COMBO_TO_INTERVAL[s.strategy] ?? '2h')
    setSymbol(s.ticker)
    setQuery(s.ticker)
    setType(s.type)
    setEntry(round2(s.entry))
    setStop(round2(s.stop))
    setRr(s.rr_target || 2)
    scrollToChart()
  }

  const pickTrade = (row: TradeRow) => {
    if (!row.ticker) return
    const sym = row.ticker.replace(/\.NS$/i, '')
    setSetup(null)
    setSelectedTrade(row)
    pinned.current = sym !== symbol
    needsLevels.current = false
    const comboKey = (row.combo ?? '').toUpperCase()
    setActiveCombo(comboKey || undefined)
    if (COMBO_TO_INTERVAL[comboKey]) setIntervalId(COMBO_TO_INTERVAL[comboKey])
    setSymbol(sym)
    setQuery(sym)
    setType(row.type === 'supply' ? 'supply' : 'demand')
    if (row.entry_price != null) setEntry(round2(row.entry_price))
    if (row.stop != null) setStop(round2(row.stop))
    setRr(row.rr_target ?? 2)
    scrollToChart()
  }

  const zones: Zone[] = useMemo(() => {
    if (activeSetup) {
      const tfInfo = COMBO_TF[activeSetup.strategy] ?? { ltf: interval, htf: null }
      const sideLabel = activeSetup.type === 'demand' ? 'Demand' : 'Supply'
      const out: Zone[] = []
      if (activeSetup.has_htf && activeSetup.htf_proximal != null && activeSetup.htf_distal != null) {
        out.push({
          label: `HTF ${sideLabel}${tfInfo.htf ? ` (${tfInfo.htf})` : ''}`,
          top: Math.max(activeSetup.htf_proximal, activeSetup.htf_distal),
          bottom: Math.min(activeSetup.htf_proximal, activeSetup.htf_distal),
          from: toChartTime(activeSetup.htf_base_start ?? activeSetup.htf_formed_at),
          kind: activeSetup.type,
          strong: false,
          isEntry: false,
          fresh: true,
        })
      }
      out.push({
        label: `Entry · ${sideLabel} (${tfInfo.ltf})`,
        top: Math.max(activeSetup.ltf_proximal, activeSetup.ltf_distal),
        bottom: Math.min(activeSetup.ltf_proximal, activeSetup.ltf_distal),
        from: toChartTime(activeSetup.ltf_base_start ?? activeSetup.ltf_formed_at),
        kind: activeSetup.type,
        strong: true,
        isEntry: true,
        fresh: true,
      })
      return out
    }
    if (!result) return []

    const calcEntry = parseNum(entry)
    const calcStop = parseNum(stop)

    const htf: Zone[] = (result.htf_zones ?? []).map((z) => {
      const sideLabel = z.type === 'demand' ? 'Demand' : 'Supply'
      const tfPart = z.tf ? ` (${z.tf})` : ''
      return {
        label: `HTF ${sideLabel}${tfPart}`,
        top: Math.max(z.proximal, z.distal),
        bottom: Math.min(z.proximal, z.distal),
        from: toChartTime(z.base_start || z.formed_at),
        kind: z.type,
        strong: false,
        isEntry: false,
        fresh: z.fresh,
      }
    })

    const ltf: Zone[] = (result.ltf_zones ?? []).map((z) => {
      const sideLabel = z.type === 'demand' ? 'Demand' : 'Supply'
      const tfPart = z.tf ? ` (${z.tf})` : ''
      const matchesCalc =
        !activeTrade &&
        calcEntry > 0 &&
        calcStop > 0 &&
        Math.abs(z.proximal - calcEntry) / calcEntry < 0.002 &&
        Math.abs(z.distal - calcStop) / calcStop < 0.002
      const isEntry = Boolean(z.is_entry) || matchesCalc
      const testedTag = !z.fresh && !isEntry ? ' · tested' : ''
      return {
        label: isEntry ? `Entry · ${sideLabel}${tfPart}` : `${sideLabel} Zone${tfPart}${testedTag}`,
        top: Math.max(z.proximal, z.distal),
        bottom: Math.min(z.proximal, z.distal),
        from: toChartTime(z.base_start || z.formed_at),
        kind: z.type,
        strong: true,
        isEntry,
        fresh: z.fresh,
      }
    })
    return [...htf, ...ltf]
  }, [activeSetup, activeTrade, result, interval, entry, stop])

  const choose = (s: string) => {
    setSetup(null)
    setSelectedTrade(null)
    setActiveCombo(undefined)
    setRr(2)
    needsLevels.current = true
    setSymbol(s)
    setQuery(s)
    setOpen(false)
    setActive(-1)
  }

  const onSymbolKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (!hits.length) return
      e.preventDefault()
      setOpen(true)
      setActive((a) => (e.key === 'ArrowDown' ? (a + 1) % hits.length : a <= 0 ? hits.length - 1 : a - 1))
    } else if (e.key === 'Enter' && open && active >= 0 && hits[active]) {
      e.preventDefault()
      choose(hits[active].symbol)
    } else if (e.key === 'Escape') {
      setOpen(false)
      setActive(-1)
    }
  }

  const listOpen = open && query.trim().length >= 0 && (hits.length > 0 || query.trim().length > 0)
  const fitZones = Boolean(activeSetup || activeTrade)

  return (
    <div ref={root} className="min-h-dvh">
      <div className="ambient" aria-hidden="true" />
      <Nav />
      <main className="mx-auto grid max-w-[1400px] grid-cols-[minmax(0,1fr)] gap-4 px-4 py-6 sm:px-6 lg:grid-cols-[minmax(0,1fr)_390px]">
        {macro && macro.as_of && (
          <div className="panel glass col-span-full flex flex-wrap items-center justify-between gap-3 rounded-2xl px-4 py-2.5 text-xs">
            <span className="font-medium text-accent">India Macro &amp; Volatility Telemetry ({macro.as_of})</span>
            <div className="flex flex-wrap items-center gap-4 text-dim">
              <span>NIFTY 50: <strong className="num text-fg">{macro.nifty?.toLocaleString('en-IN') ?? '–'}</strong></span>
              <span>India VIX: <strong className="num text-fg">{macro.india_vix?.toFixed(2) ?? '–'}%</strong></span>
              <span>IV/RV VRP: <strong className={`num ${(macro.iv_rv_ratio ?? 1) >= 1.1 ? 'text-accent' : 'text-fg'}`}>{macro.iv_rv_ratio?.toFixed(2) ?? '–'}x</strong></span>
              <span>NSE-500 Breadth: <strong className="num text-fg">{macro.breadth_50dma?.toFixed(1) ?? '–'}%</strong></span>
              <span>Macro Stress: <strong className={`num ${(macro.macro_stress_score ?? 0) > 1.25 ? 'text-loss' : 'text-accent'}`}>{macro.macro_stress_score != null ? (macro.macro_stress_score >= 0 ? `+${macro.macro_stress_score.toFixed(2)}` : macro.macro_stress_score.toFixed(2)) : '–'}</strong></span>
            </div>
          </div>
        )}
        <div className="min-w-0 space-y-4">
          <section ref={chartSectionRef} className="panel glass scroll-mt-20 rounded-2xl p-4 sm:p-5" aria-label="Price chart">
            <div className="mb-3 flex flex-wrap items-center gap-3">
              <div className="relative">
                <form
                  onSubmit={(e) => {
                    e.preventDefault()
                    if (query.trim()) choose(query.trim().toUpperCase())
                  }}
                  role="search"
                >
                  <label htmlFor="sym" className="sr-only">
                    NSE symbol
                  </label>
                  <MagnifyingGlass size={16} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-dim" aria-hidden="true" />
                  <input
                    id="sym"
                    role="combobox"
                    aria-expanded={listOpen}
                    aria-controls="sym-list"
                    aria-autocomplete="list"
                    aria-activedescendant={active >= 0 ? `sym-opt-${active}` : undefined}
                    value={query}
                    onChange={(e) => {
                      setQuery(e.target.value.toUpperCase())
                      setOpen(true)
                    }}
                    onKeyDown={onSymbolKey}
                    onFocus={() => setOpen(true)}
                    onBlur={() => setTimeout(() => setOpen(false), 120)}
                    autoComplete="off"
                    spellCheck={false}
                    className="num w-44 rounded-lg border border-line bg-bg py-2 pl-9 pr-3 uppercase text-fg outline-none transition-colors duration-200 focus:border-accent"
                  />
                </form>
                {listOpen && (
                  <ul id="sym-list" role="listbox" aria-label="Matching symbols" className="absolute z-20 mt-1 max-h-64 w-64 overflow-auto rounded-xl p-1 glass shadow-2xl">
                    {hits.length === 0 && (
                      <li role="presentation" className="px-3 py-2 text-xs leading-relaxed text-dim">
                        No match for “{query.trim()}”. Press Enter to try it anyway.
                      </li>
                    )}
                    {hits.map((h, i) => (
                      <li
                        key={h.symbol}
                        id={`sym-opt-${i}`}
                        role="option"
                        aria-selected={i === active}
                        onMouseDown={(e) => e.preventDefault()}
                        onMouseEnter={() => setActive(i)}
                        onClick={() => choose(h.symbol)}
                        className={`flex cursor-pointer items-baseline justify-between gap-3 rounded-md px-3 py-2 text-sm transition-colors duration-150 ${i === active ? 'bg-white/[0.09]' : ''}`}
                      >
                        <span className="num">{h.symbol}</span>
                        {h.name !== h.symbol && (
                          <>
                            <span className="sr-only"> — </span>
                            <span className="truncate text-xs text-dim">{h.name}</span>
                          </>
                        )}
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              <Segmented
                label="Interval"
                value={interval}
                onChange={(next) => {
                  setSelectedTrade(null)
                  setSetup(null)
                  setActiveCombo(undefined)
                  needsLevels.current = true
                  setIntervalId(next)
                }}
                options={INTERVALS}
              />

              <div className="ml-auto flex items-center gap-3 text-sm">
                {last !== null && (
                  <div className="text-right">
                    <span className="num text-lg">{fmtPrice(last)}</span>
                    {activeTrade && <span className="ml-1.5 text-[11px] text-dim">window close</span>}
                  </div>
                )}
                {result && (
                  <span
                    className="rounded-full bg-accent/15 px-2.5 py-1 text-xs text-accent"
                    title={result.as_of ? `Cached up to ${result.as_of}` : undefined}
                  >
                    Cached NSE{result.as_of ? ` · ${result.as_of.slice(0, 10)}` : ''}
                  </span>
                )}
              </div>
            </div>

            {activeTrade && (
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line bg-bg px-3 py-2 text-xs">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-dim">
                  <span
                    className={`rounded-full px-2 py-0.5 font-semibold uppercase ${
                      activeTrade.outcome?.toLowerCase() === 'win'
                        ? 'bg-accent/15 text-accent'
                        : 'bg-loss/15 text-loss'
                    }`}
                  >
                    {activeTrade.outcome ?? 'TRADE'}
                  </span>
                  <span className="font-medium text-fg">
                    {symbol} · {activeTrade.combo} · <span className="capitalize">{activeTrade.type}</span>
                  </span>
                  <span className="num">
                    Entry <strong className="text-fg">₹{activeTrade.entry_price != null ? fmtPrice(activeTrade.entry_price) : '–'}</strong> ({activeTrade.fill_time?.slice(0, 16) ?? activeTrade.entry_time?.slice(0, 16)})
                  </span>
                  {activeTrade.exit_time && (
                    <span className="num">
                      Exit <strong className={activeTrade.outcome?.toLowerCase() === 'win' ? 'text-accent' : 'text-loss'}>
                        {activeTrade.exit_price != null ? `₹${fmtPrice(activeTrade.exit_price)}` : '–'}
                      </strong> ({activeTrade.exit_time.slice(0, 16)})
                    </span>
                  )}
                  {activeTrade.r_net != null && (
                    <span className={`num font-medium ${activeTrade.r_net >= 0 ? 'text-accent' : 'text-loss'}`}>
                      {activeTrade.r_net >= 0 ? '+' : ''}{activeTrade.r_net.toFixed(2)}R
                      {activeTrade.rs_net != null && ` (${activeTrade.rs_net >= 0 ? '+' : '-'}Rs ${inr(Math.abs(Math.round(activeTrade.rs_net)))})`}
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedTrade(null)
                    setActiveCombo(undefined)
                    setRr(2)
                    needsLevels.current = true
                  }}
                  className="rounded-md bg-white/[0.07] px-2.5 py-1 text-fg transition-colors duration-150 hover:bg-white/[0.12]"
                >
                  Return to latest
                </button>
              </div>
            )}

            <div className="mb-2.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-dim">
              <span className="inline-flex items-center gap-1.5">
                <i className="inline-block h-2.5 w-3 rounded-[2px] border border-accent bg-accent/25 border-l-2" aria-hidden="true" />
                <span>Entry / Demand Zone</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <i className="inline-block h-2.5 w-3 rounded-[2px] border border-loss bg-loss/20 border-l-2" aria-hidden="true" />
                <span>Supply Zone</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <i className="inline-block h-2.5 w-3 rounded-[2px] border border-dashed border-dim/70 bg-white/[0.04]" aria-hidden="true" />
                <span>HTF Zone</span>
              </span>
              {activeTrade && (
                <>
                  <span className="inline-flex items-center gap-1 text-fg">
                    <span aria-hidden="true">▲/▼</span>
                    <span>Entry Point</span>
                  </span>
                  <span className="inline-flex items-center gap-1 text-fg">
                    <span aria-hidden="true">●</span>
                    <span>Exit Point</span>
                  </span>
                </>
              )}
              <span className="ml-auto num">
                {zones.length > 0 ? `${zones.length} zone${zones.length > 1 ? 's' : ''} marked` : 'No zones in range'}
              </span>
            </div>

            <div className={`h-[420px] transition-opacity duration-300 sm:h-[480px] ${loading && result ? 'opacity-50' : ''}`} aria-busy={loading}>
              {error ? (
                <div className="flex h-full flex-col items-center justify-center gap-3 px-6 text-center" role="alert">
                  <WarningCircle size={36} weight="duotone" className="text-loss" aria-hidden="true" />
                  <p className="max-w-[46ch] text-sm leading-relaxed text-dim">{error}</p>
                </div>
              ) : result ? (
                <CandleChart candles={result.candles} levels={levels} zones={zones} markers={markers} fitZones={fitZones} />
              ) : (
                <div className="flex h-full items-center justify-center text-sm text-dim">Loading…</div>
              )}
            </div>
          </section>

          <div className="panel">
            <LiveSetups selected={setup} onPick={pickSetup} />
          </div>

          <div className="panel">
            <TradesTable selectedTrade={selectedTrade} onPickTrade={pickTrade} />
          </div>
        </div>

        <aside className="min-w-0 space-y-4">
          <div className="panel">
            <TradeCalculator
              type={type}
              entry={entry}
              stop={stop}
              rr={rr}
              lastPrice={last}
              onType={(t) => {
                setType(t)
                resetLevels(t, result?.ltf_zones)
              }}
              onEntry={setEntry}
              onStop={setStop}
              onReset={() => {
                setRr(2)
                resetLevels(type, result?.ltf_zones)
              }}
            />
          </div>
          <div className="panel">
            <MLInsights setup={setup} />
          </div>
          <div className="panel">
            <Baselines />
          </div>
        </aside>
      </main>
    </div>
  )
}
