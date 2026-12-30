import { useEffect, useRef, useState } from 'react'
import { api } from '../lib/api'
import type { Extractor } from '../lib/types'

/** Poll an endpoint. Keeps the last good answer when one request fails. */
export function usePoll<T>(path: string | null, ms: number): [T | null, () => void] {
  const [data, setData] = useState<T | null>(null)
  const again = useRef(() => {})
  useEffect(() => {
    if (!path) return setData(null)
    let stop = false, timer = 0
    const go = async () => {
      clearTimeout(timer)
      try { const d = await api<T>(path); if (!stop) setData(d) } catch { /* keep the old one */ }
      if (!stop) timer = window.setTimeout(go, ms)
    }
    again.current = go
    go()
    return () => { stop = true; clearTimeout(timer) }
  }, [path, ms])
  return [data, () => again.current()]
}

export const FEATURES: Record<Extractor, { name: string; color: string }> = {
  diffusion: { name: 'Diffusion (SD 2.1)', color: '#338ced' },
  dinov2: { name: 'DINOv2', color: '#e76624' },
  clip: { name: 'CLIP', color: '#00a888' },
  sam3: { name: 'SAM 3', color: '#d28e05' },
  color_hist: { name: 'Color histogram', color: '#e24d8b' },
}

/** What decides about identity: one feature or a mix. */
export const DECIDE = [['combined', 'Several features combined'], ...Object.entries(FEATURES).map(([k, v]) => [k, v.name] as const)] as const
export const names = (ids: string) => ids.split('+').map((k) => FEATURES[k as Extractor]?.name ?? k).join(' + ')

export const ago = (t: number): string => {
  const s = Date.now() / 1000 - t
  if (s < 5) return 'now'
  if (s < 60) return `${s.toFixed(0)} s ago`
  if (s < 3600) return `${(s / 60).toFixed(0)} min ago`
  if (s < 86400) return `${(s / 3600).toFixed(0)} h ago`
  return new Date(t * 1000).toLocaleDateString()
}
export const gb = (b?: number | null) => (b == null ? 'not available' : `${(b / 1e9).toFixed(1)} GB`)
export const ms = (v?: number | null) => (v == null ? '–' : `${v < 10 ? v.toFixed(1) : v.toFixed(0)} ms`)

export function Head({ title, children }: { title: string; children?: React.ReactNode }) {
  return <header className="head"><h1>{title}</h1><div className="row">{children}</div></header>
}

export function Num({ label, value, set, min, max, step = 1, help }: { label: string; value: number; set: (v: number) => void; min: number; max: number; step?: number; help?: string }) {
  const [v, setV] = useState(value)
  useEffect(() => setV(value), [value])
  const commit = () => v !== value && set(v)
  return (
    <label className="num-field" title={help}>
      <span>{label}</span><output>{Number.isInteger(step) ? v : v.toFixed(step < 0.01 ? 3 : 2)}</output>
      <input type="range" min={min} max={max} step={step} value={v} onChange={(e) => setV(+e.target.value)} onPointerUp={commit} onKeyUp={commit} onBlur={commit} />
    </label>
  )
}

export function Pick<T extends string>({ label, value, set, options }: { label: string; value: T; set: (v: T) => void; options: readonly (readonly [T, string])[] }) {
  return <label className="pick"><span>{label}</span><select value={value} onChange={(e) => set(e.target.value as T)}>{options.map(([v, n]) => <option key={v} value={v}>{n}</option>)}</select></label>
}

export function Check({ label, on, set }: { label: string; on: boolean; set: (v: boolean) => void }) {
  return <label className="check"><input type="checkbox" checked={on} onChange={(e) => set(e.target.checked)} />{label}</label>
}

/** Single-series line over time, with a crosshair. One measure, one axis. */
export function Trend({ title, unit, values, color = '#338ced', max }: { title: string; unit: string; values: (number | null)[]; color?: string; max?: number }) {
  const [at, setAt] = useState<number | null>(null)
  const W = 300, H = 84, known = values.filter((v): v is number => v != null)
  const top = max ?? Math.max(1, ...known) * 1.15
  const x = (i: number) => (values.length < 2 ? W : (i / (values.length - 1)) * W), y = (v: number) => H - (Math.min(v, top) / top) * (H - 6)
  let d = '', pen = false
  values.forEach((v, i) => { if (v == null) pen = false; else { d += `${pen ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`; pen = true } })
  const shown = at != null ? values[at] : values[values.length - 1]
  return (
    <figure className="trend">
      <figcaption><span>{title}</span><strong>{shown == null ? 'not available' : `${shown < 10 ? shown.toFixed(1) : shown.toFixed(0)} ${unit}`}</strong></figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}, latest ${shown ?? 'not available'} ${unit}`} preserveAspectRatio="none"
        onPointerMove={(e) => { const b = e.currentTarget.getBoundingClientRect(); setAt(Math.round(((e.clientX - b.left) / b.width) * (values.length - 1))) }} onPointerLeave={() => setAt(null)}>
        <line x1="0" x2={W} y1={H - 0.5} y2={H - 0.5} className="grid" /><line x1="0" x2={W} y1={y(top / 2)} y2={y(top / 2)} className="grid" />
        {d && <path d={d} fill="none" stroke={color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke" />}
        {at != null && <line x1={x(at)} x2={x(at)} y1="0" y2={H} className="cross" />}
      </svg>
      <div className="axis"><span>{at != null ? `${values.length - 1 - at} s ago` : `last ${values.length} s`}</span><span>0 to {top < 10 ? top.toFixed(1) : top.toFixed(0)} {unit}</span></div>
    </figure>
  )
}
