import type { Box, Hidden, Result, Seen, State } from './types'

/** Overlay colors: the validated dark categorical palette, assigned per identity, never by rank. */
export const PALETTE = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263']

export const STATE_TEXT: Record<State, string> = {
  new: 'new, not remembered yet',
  visible: 'visible',
  partially_occluded: 'partly covered',
  potentially_occluded: 'just disappeared',
  fully_occluded: 'hidden',
  out_of_view: 'out of view',
  reappearance_candidate: 'checking who this is',
  recovered: 'recognised again',
  lost: 'lost',
  identity_uncertain: 'not sure who this is',
}

const slots = new Map<string, number>()
let next = 0
export function colorOf(o: { id: string | null; track_id?: number | null }): string {
  const key = o.id ?? `t${o.track_id}`, before = `t${o.track_id}`
  if (o.id && !slots.has(key) && slots.has(before)) { // just got its identity: keep its color
    slots.set(key, slots.get(before)!)
    slots.delete(before)
  }
  if (!slots.has(key)) slots.set(key, next++)
  return PALETTE[slots.get(key)! % PALETTE.length]
}

export interface Layers {
  masks?: boolean
  outlines?: boolean
  refined?: boolean
  boxes?: boolean
  labels?: boolean
  hidden?: boolean
  states?: boolean
}

/** Maps 0..1 frame coordinates to the canvas. */
export interface View { x: number; y: number; w: number; h: number }

export const fit = (cw: number, ch: number, fw: number, fh: number, cover: boolean): View => {
  const k = cover ? Math.max(cw / fw, ch / fh) : Math.min(cw / fw, ch / fh)
  return { x: (cw - fw * k) / 2, y: (ch - fh * k) / 2, w: fw * k, h: fh * k }
}

export function tracePolygons(g: CanvasRenderingContext2D | Path2D, polys: number[][], v: View) {
  const sx = v.w / 10000, sy = v.h / 10000
  for (const p of polys) {
    g.moveTo(v.x + p[0] * sx, v.y + p[1] * sy)
    for (let i = 2; i < p.length; i += 2) g.lineTo(v.x + p[i] * sx, v.y + p[i + 1] * sy)
    g.closePath()
  }
}

const rect = (b: Box, v: View): [number, number, number, number] => [v.x + b[0] * v.w, v.y + b[1] * v.h, (b[2] - b[0]) * v.w, (b[3] - b[1]) * v.h]

function tag(g: CanvasRenderingContext2D, lines: string[], x: number, y: number, color: string, s: number, v: View) {
  // Stay on the visible part of the picture: on the phone it is larger than the screen.
  const L = Math.max(v.x, 0) + 2, T = Math.max(v.y, 0) + 2, R = Math.min(v.x + v.w, g.canvas.width) - 2
  g.font = `600 ${12 * s}px -apple-system, "SF Pro Text", "Segoe UI", system-ui, sans-serif`
  const w = Math.max(...lines.map((t) => g.measureText(t).width)) + 20 * s
  const h = (lines.length * 16 + 6) * s
  const X = Math.max(L, Math.min(x, R - w)), Y = Math.max(T + top, y - h - 4 * s)
  g.fillStyle = 'rgba(16,18,20,.82)'
  g.beginPath()
  g.roundRect(X, Y, w, h, 5 * s)
  g.fill()
  g.fillStyle = color
  g.beginPath()
  g.roundRect(X + 6 * s, Y + 6 * s, 4 * s, h - 12 * s, 2 * s)
  g.fill()
  lines.forEach((t, i) => {
    g.fillStyle = i ? '#b4b8bc' : '#fff'
    g.fillText(t, X + 15 * s, Y + (15 + i * 16) * s)
  })
}

/**
 * Observed and predicted things never look alike: what the camera sees is a solid shape,
 * what the system only expects is an empty dashed frame with the word "expected".
 */
export function drawResult(g: CanvasRenderingContext2D, r: Result, v: View, layers: Layers, scale: number,
                           shift: (o: Seen) => [number, number] = () => [0, 0], selected?: number | null) {
  g.lineJoin = 'round'
  for (const o of r.objects) {
    const [dx, dy] = shift(o)
    const at = { ...v, x: v.x + dx * v.w, y: v.y + dy * v.h }
    const color = colorOf(o)
    const unsure = o.state === 'identity_uncertain' || o.state === 'reappearance_candidate'
    if (layers.masks) {
      g.beginPath()
      tracePolygons(g, o.mask, at)
      g.fillStyle = color
      g.globalAlpha = o.track_id === selected ? 0.55 : 0.38
      g.fill('evenodd')
      g.globalAlpha = 1
    }
    if (layers.outlines) {
      g.beginPath()
      tracePolygons(g, o.mask, at)
      g.strokeStyle = color
      g.lineWidth = 2 * scale
      if (o.source === 'flow') g.setLineDash([2 * scale, 3 * scale])
      g.stroke()
      g.setLineDash([])
    }
    if (layers.refined && o.refined) {
      g.beginPath()
      tracePolygons(g, o.refined, at)
      g.strokeStyle = '#fff'
      g.lineWidth = 2 * scale
      g.stroke()
    }
    if (layers.boxes) {
      g.strokeStyle = color
      g.lineWidth = 1.5 * scale
      g.strokeRect(...rect(o.box, at))
    }
    if (layers.labels) {
      const [x, y] = rect(o.box, at)
      const second = layers.states && (o.state !== 'visible' || unsure) ? STATE_TEXT[o.state] : null
      tag(g, [o.name ?? o.label, ...(second ? [second] : [])], x, y, color, scale, v)
    }
  }
  if (layers.hidden) for (const o of r.hidden) if (o.predicted_box) drawHidden(g, o, v, scale)
}

function drawHidden(g: CanvasRenderingContext2D, o: Hidden, v: View, s: number) {
  const color = colorOf(o), [x, y, w, h] = rect(o.predicted_box!, v)
  g.strokeStyle = color
  g.lineWidth = 2 * s
  g.setLineDash([7 * s, 6 * s])
  g.beginPath()
  g.roundRect(x, y, w, h, 6 * s)
  g.stroke()
  g.setLineDash([])
  tag(g, [o.name, `expected here, ${STATE_TEXT[o.state]} ${o.missing_s.toFixed(0)} s`], x, y, color, s, v)
}

/** Room at the top of the canvas that labels leave free (the phone's status line). */
let top = 0
export const keepClear = (px: number) => { top = px }

/** Even-odd hit test in frame coordinates (0..1). */
export function hit(r: Result, x: number, y: number): Seen | null {
  const X = x * 10000, Y = y * 10000
  let best: Seen | null = null, size = Infinity
  for (const o of r.objects) {
    let inside = false
    for (const p of o.mask)
      for (let i = 0, j = p.length - 2; i < p.length; j = i, i += 2)
        if (p[i + 1] > Y !== p[j + 1] > Y && X < ((p[j] - p[i]) * (Y - p[i + 1])) / (p[j + 1] - p[i + 1]) + p[i]) inside = !inside
    const a = (o.box[2] - o.box[0]) * (o.box[3] - o.box[1])
    if (inside && a < size) { best = o; size = a }
  }
  return best
}

/**
 * A virtual cube that real objects can cover: the reason this project needs exact masks.
 * This is 2D ordering ("segmented things are in front"), not depth. Real depth needs the
 * phone's LiDAR through a native ARKit app.
 */
export function drawVirtual(g: CanvasRenderingContext2D, r: Result | null, v: View, at: [number, number], t: number, behind: boolean, shift: (o: Seen) => [number, number]) {
  const layer = document.createElement('canvas')
  layer.width = g.canvas.width
  layer.height = g.canvas.height
  const c = layer.getContext('2d')!
  const size = Math.min(v.w, v.h, g.canvas.width, g.canvas.height) * 0.17, cx = v.x + at[0] * v.w, cy = v.y + at[1] * v.h
  const a = t / 1400, tilt = 0.5
  const pts = [-1, 1].flatMap((x) => [-1, 1].flatMap((y) => [-1, 1].map((z) => {
    const X = x * Math.cos(a) - z * Math.sin(a), Z = x * Math.sin(a) + z * Math.cos(a)
    const Y = y * Math.cos(tilt) - Z * Math.sin(tilt), D = y * Math.sin(tilt) + Z * Math.cos(tilt)
    const k = 1 / (1 + D * 0.13)
    return [cx + X * size * k, cy + Y * size * k, D] as const
  })))
  const faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
  const shade = ['#6d5bd0', '#8f7ff0', '#5747b0', '#a89bf5', '#7b6be0', '#6353c4']
  faces.map((f, i) => ({ f, i, d: f.reduce((s, p) => s + pts[p][2], 0) })).sort((p, q) => q.d - p.d).slice(3).forEach(({ f, i }) => {
    c.beginPath()
    f.forEach((p, n) => (n ? c.lineTo(pts[p][0], pts[p][1]) : c.moveTo(pts[p][0], pts[p][1])))
    c.closePath()
    c.fillStyle = shade[i]
    c.fill()
    c.strokeStyle = 'rgba(255,255,255,.5)'
    c.lineWidth = 1.5
    c.stroke()
  })
  if (behind && r) {
    c.globalCompositeOperation = 'destination-out'
    for (const o of r.objects) {
      const [dx, dy] = shift(o)
      c.beginPath()
      tracePolygons(c, o.refined ?? o.mask, { ...v, x: v.x + dx * v.w, y: v.y + dy * v.h })
      c.fill('evenodd')
    }
  }
  g.drawImage(layer, 0, 0)
}
