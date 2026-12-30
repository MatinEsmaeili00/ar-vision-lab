import { packFrame, socketUrl } from './api'
import { THUMB_W, toThumb, type Thumb } from './follow'
import type { Config, Result } from './types'

export type Link = 'connecting' | 'live' | 'reconnecting' | 'ended' | 'denied'

export interface StreamStats { rtt: number; latency: number; camera_fps: number; sent_fps: number; results_fps: number; skipped: number }

interface Handlers {
  onLink: (s: Link) => void
  onResult: (r: Result) => void
  onConfig: (c: Config) => void
  onNote: (text: string) => void
  onRecording?: (on: boolean) => void
}

/** Sends camera frames without ever waiting for the AI. The local picture is a plain <video>. */
export class FrameSender {
  fps = 12
  width = 960
  quality = 0.72
  paused = false
  thumbs = new Map<number, Thumb>()
  private ws: WebSocket | null = null
  private id = 0
  private acked = 0
  private ackAt = 0
  private stopped = false
  private retry = 0
  private canvas = document.createElement('canvas')
  private small = document.createElement('canvas')
  private busy = false
  private timers: number[] = []
  private marks = { camera: [] as number[], sent: [] as number[], got: [] as number[] }
  private rtt = 0
  private latency = 0
  private skipped = 0

  constructor(private video: HTMLVideoElement, private sid: string, private h: Handlers) {
    this.connect()
    this.loop()
    this.timers.push(window.setInterval(() => this.send({ type: 'ping', t: performance.now(), stats: this.stats() }), 1000))
    const count = () => {
      if (this.stopped) return
      this.marks.camera.push(performance.now())
      video.requestVideoFrameCallback?.(count)
    }
    video.requestVideoFrameCallback?.(count)
  }

  private connect() {
    this.h.onLink(this.retry ? 'reconnecting' : 'connecting')
    const ws = (this.ws = new WebSocket(socketUrl(`/ws/camera/${this.sid}`)))
    ws.binaryType = 'arraybuffer'
    ws.onmessage = (e) => {
      const m = JSON.parse(e.data)
      if (m.type === 'ready') {
        this.retry = 0
        this.acked = this.id
        this.h.onLink('live')
        this.h.onConfig(m.config)
        this.h.onRecording?.(m.recording)
        if (!m.loaded) this.h.onNote('The AI model is still loading.')
      } else if (m.type === 'result') {
        const now = performance.now()
        this.acked = Math.max(this.acked, m.frame_id)
        this.ackAt = now
        this.latency = this.latency ? this.latency * 0.8 + (now - m.capture_ts) * 0.2 : now - m.capture_ts
        this.marks.got.push(now)
        this.h.onResult(m)
      } else if (m.type === 'pong') this.rtt = performance.now() - m.t
      else if (m.type === 'config') this.h.onConfig(m.config)
      else if (m.type === 'recording') this.h.onRecording?.(m.on)
      else if (m.type === 'error') this.h.onNote(m.message)
      else if (m.type === 'tap' && !m.ok) this.h.onNote(m.why ?? 'Nothing found there.')
      else if (m.type === 'ended') this.finish('ended')
    }
    ws.onclose = (e) => {
      if (this.stopped) return
      if (e.code === 4401) return this.finish('denied')
      if (e.code === 4404) return this.finish('ended')
      this.h.onLink('reconnecting')
      const wait = Math.min(500 * 2 ** this.retry++, 8000)
      this.timers.push(window.setTimeout(() => !this.stopped && this.connect(), wait))
    }
  }

  private finish(s: Link) {
    this.stop()
    this.h.onLink(s)
  }

  private loop() {
    if (this.stopped) return
    const start = performance.now()
    this.grab().finally(() => {
      const wait = Math.max(1000 / this.fps - (performance.now() - start), 4)
      this.timers = this.timers.slice(-20)
      this.timers.push(window.setTimeout(() => this.loop(), wait))
    })
  }

  /** Two frames may be on the way at once: one in the GPU, one ready to go. More only adds delay. */
  private async grab() {
    const { video: v, ws } = this
    if (this.paused || this.busy || !ws || ws.readyState !== 1 || v.readyState < 2 || !v.videoWidth) return
    const waiting = this.id - this.acked >= 2 && performance.now() - this.ackAt < 3000
    if (waiting || ws.bufferedAmount > 150_000) {
      this.skipped++
      return
    }
    this.busy = true
    try {
      const k = Math.min(1, this.width / Math.max(v.videoWidth, v.videoHeight))
      const w = Math.round(v.videoWidth * k), h = Math.round(v.videoHeight * k)
      if (this.canvas.width !== w || this.canvas.height !== h) Object.assign(this.canvas, { width: w, height: h })
      const ts = performance.now()
      this.canvas.getContext('2d', { alpha: false })!.drawImage(v, 0, 0, w, h)
      const id = ++this.id
      this.thumbs.set(id, this.thumb(this.canvas))
      for (const old of this.thumbs.keys()) if (old < id - 12) this.thumbs.delete(old)
      const blob = await new Promise<Blob | null>((ok) => this.canvas.toBlob(ok, 'image/jpeg', this.quality))
      if (!blob || ws.readyState !== 1) return
      ws.send(packFrame(id, ts, await blob.arrayBuffer()))
      this.marks.sent.push(performance.now())
    } finally {
      this.busy = false
    }
  }

  thumb(src: HTMLCanvasElement | HTMLVideoElement): Thumb {
    const sw = 'videoWidth' in src ? src.videoWidth : src.width, sh = 'videoHeight' in src ? src.videoHeight : src.height
    const w = sw >= sh ? THUMB_W : Math.round((THUMB_W * sw) / sh), h = sw >= sh ? Math.round((THUMB_W * sh) / sw) : THUMB_W
    if (this.small.width !== w || this.small.height !== h) Object.assign(this.small, { width: w, height: h })
    const g = this.small.getContext('2d', { willReadFrequently: true, alpha: false })!
    g.drawImage(src, 0, 0, w, h)
    return toThumb(g.getImageData(0, 0, w, h).data, w, h)
  }

  send(msg: unknown) {
    if (this.ws?.readyState === 1) this.ws.send(JSON.stringify(msg))
  }
  configure(patch: object) { this.send({ type: 'config', patch }) }
  tap(x: number, y: number) { this.send({ type: 'tap', x, y }) }

  stats(): StreamStats {
    const now = performance.now()
    const rate = (a: number[]) => {
      while (a.length && a[0] < now - 3000) a.shift()
      return Math.round((a.length / 3) * 10) / 10
    }
    return { rtt: Math.round(this.rtt), latency: Math.round(this.latency), camera_fps: rate(this.marks.camera), sent_fps: rate(this.marks.sent), results_fps: rate(this.marks.got), skipped: this.skipped }
  }

  stop() {
    this.stopped = true
    this.timers.forEach((t) => (clearTimeout(t), clearInterval(t)))
    this.ws?.close()
  }
}
