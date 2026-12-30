import { useCallback, useEffect, useRef, useState } from 'react'
import { api, signInFromLink } from '../lib/api'
import { drawResult, drawVirtual, fit, hit, keepClear, STATE_TEXT, type Layers } from '../lib/draw'
import { estimateShift, type Thumb } from '../lib/follow'
import { FrameSender, type Link, type StreamStats } from '../lib/stream'
import type { Config, Result, Seen } from '../lib/types'

type Facing = 'environment' | 'user'
const SIZES = [640, 960, 1280]
const RATES = [4, 8, 12, 20]
const STALE_MS = 2500 // an older mask is not shown on a new picture

export function CameraPage() {
  const [session, setSession] = useState<string | null | undefined>(undefined)
  const [problem, setProblem] = useState('')

  const redeem = useCallback(async (code: string) => {
    try {
      const r = await api('/redeem', 'POST', { code })
      setProblem('')
      setSession(r.session)
    } catch (e: any) {
      setProblem(e.message)
      setSession(null)
    }
  }, [])

  useEffect(() => {
    // The code sits behind "#", so it never reaches a server log.
    const code = location.hash.slice(1)
    if (code && !code.startsWith('key=')) {
      history.replaceState(null, '', '/camera')
      redeem(code)
      return
    }
    const open = async () => {
      await signInFromLink()
      const me = await api('/me')
      if (me.role === 'admin') {
        const mine = await api('/camera', 'POST', { session: sessionStorage.getItem('session') ?? '' })
        sessionStorage.setItem('session', mine.session)
        return mine.session
      }
      return me.role === 'camera' && me.alive ? me.session : null
    }
    open().then(setSession, (e) => { setProblem(e.message); setSession(null) })
  }, [redeem])

  if (session === undefined) return <main className="phone center"><p className="dim">Connecting</p></main>
  if (session === null) return <PairForm problem={problem} onCode={redeem} />
  return <LiveCamera sid={session} onGone={(why) => { setProblem(why); setSession(null) }} />
}

function PairForm({ problem, onCode }: { problem: string; onCode: (c: string) => void }) {
  const [code, setCode] = useState('')
  return (
    <main className="phone center">
      <form className="pair" onSubmit={(e) => { e.preventDefault(); onCode(code) }}>
        <h1>Connect this phone</h1>
        <p>Open the dashboard on your computer, choose “Connect phone”, then scan the code or type it here.</p>
        <input autoFocus autoCapitalize="characters" autoCorrect="off" autoComplete="off" spellCheck={false} placeholder="8 characters"
          aria-label="Pairing code" value={code} onChange={(e) => setCode(e.target.value.toUpperCase())} maxLength={9} />
        {problem && <p className="problem" role="alert">{problem}</p>}
        <button className="primary" disabled={code.replace(/\W/g, '').length < 8}>Connect</button>
      </form>
    </main>
  )
}

function cameraProblem(e: any): string {
  if (!window.isSecureContext) return 'Safari only allows the camera on a secure (https) address. Open the https link from the dashboard.'
  if (e?.name === 'NotAllowedError') return 'Camera access is off. In Safari tap the page menu next to the address, then Website Settings, and allow Camera.'
  if (e?.name === 'NotFoundError' || e?.name === 'OverconstrainedError') return 'No camera found on this device.'
  if (e?.name === 'NotReadableError') return 'Another app is using the camera. Close it and try again.'
  return e?.message ?? 'The camera did not start.'
}

function LiveCamera({ sid, onGone }: { sid: string; onGone: (why: string) => void }) {
  const video = useRef<HTMLVideoElement>(null), canvas = useRef<HTMLCanvasElement>(null)
  const sender = useRef<FrameSender | null>(null), stream = useRef<MediaStream | null>(null)
  const last = useRef<{ r: Result; at: number; thumb?: Thumb } | null>(null)
  const drift = useRef(new Map<number, [number, number] | null>()) // null: covered since the last result
  const [on, setOn] = useState(false)
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState('')
  const [facing, setFacing] = useState<Facing>('environment')
  const [link, setLink] = useState<Link>('connecting')
  const [stats, setStats] = useState<StreamStats | null>(null)
  const [config, setConfig] = useState<Config | null>(null)
  const [recording, setRecording] = useState(false)
  const [note, setNote] = useState('')
  const [mock, setMock] = useState(false)
  const [text, setText] = useState('')
  const [sheet, setSheet] = useState(false)
  const [picked, setPicked] = useState<Seen | null>(null)
  const [found, setFound] = useState<number | null>(null)
  const [width, setWidth] = useState(960)
  const [fps, setFps] = useState(12)
  const [layers, setLayers] = useState<Layers>({ masks: true, outlines: true, refined: true, boxes: false, labels: true, hidden: true, states: true })
  const [follow, setFollow] = useState(true)
  const [virtual, setVirtual] = useState(false)
  const [behind, setBehind] = useState(true)
  const place = useRef<[number, number]>([0.5, 0.5]), moved = useRef(false)
  const opts = useRef({ layers, follow, virtual, behind, picked })
  opts.current = { layers, follow, virtual, behind, picked }

  const say = useCallback((t: string) => {
    setNote(t)
    window.setTimeout(() => setNote((n) => (n === t ? '' : n)), 4000)
  }, [])

  const stopTracks = () => {
    stream.current?.getTracks().forEach((t) => t.stop())
    stream.current = null
  }

  const start = useCallback(async (which: Facing) => {
    setStarting(true)
    setError('')
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error()
      stopTracks()
      const s = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: which }, width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } },
      })
      stream.current = s
      s.getVideoTracks()[0].onended = () => { setOn(false); setError('The camera was stopped by the phone.') }
      const v = video.current!
      v.srcObject = s
      await v.play()
      setFacing(which)
      setOn(true)
      sender.current ??= new FrameSender(v, sid, {
        onLink: (l) => {
          setLink(l)
          if (l === 'ended' || l === 'denied') {
            stopTracks()
            onGone(l === 'ended' ? 'The session was ended on the dashboard.' : 'This phone has to be connected again.')
          }
        },
        onConfig: (c) => { setConfig(c); setText((t) => t || c.prompts.join(', ')) },
        onNote: say,
        onRecording: setRecording,
        onResult: (r) => {
          last.current = { r, at: performance.now(), thumb: sender.current?.thumbs.get(r.frame_id) }
          drift.current = new Map([...drift.current].filter(([k]) => r.objects.some((o) => o.track_id === k)))
          setMock(r.mock)
          setFound(r.objects.length)
          setPicked((p) => (p ? r.objects.find((o) => o.track_id === p.track_id) ?? null : null))
        },
      })
    } catch (e) {
      setError(cameraProblem(e))
      setOn(false)
    } finally {
      setStarting(false)
    }
  }, [sid, onGone, say])

  useEffect(() => () => { sender.current?.stop(); stopTracks() }, [])
  useEffect(() => { if (sender.current) Object.assign(sender.current, { fps, width }) }, [fps, width, on])

  // Keep the screen awake, and bring the camera back after the phone was locked.
  useEffect(() => {
    if (!on) return
    let lock: any
    const wake = async () => { try { lock = await (navigator as any).wakeLock?.request('screen') } catch { /* optional */ } }
    const visible = () => {
      if (document.visibilityState !== 'visible') return
      wake()
      if (stream.current?.getVideoTracks()[0]?.readyState !== 'live') start(facing)
      else video.current?.play()
    }
    wake()
    document.addEventListener('visibilitychange', visible)
    return () => { document.removeEventListener('visibilitychange', visible); lock?.release?.() }
  }, [on, facing, start])

  // Drawing runs on its own clock; the video element underneath never waits for it.
  useEffect(() => {
    if (!on) return
    let raf = 0, ticks = 0
    const timer = window.setInterval(() => sender.current && setStats(sender.current.stats()), 1000)
    const frame = (t: number) => {
      raf = requestAnimationFrame(frame)
      const c = canvas.current, v = video.current, s = sender.current
      if (!c || !v || !v.videoWidth) return
      const dpr = Math.min(devicePixelRatio, 2), W = Math.round(c.clientWidth * dpr), H = Math.round(c.clientHeight * dpr)
      if (c.width !== W || c.height !== H) Object.assign(c, { width: W, height: H })
      const g = c.getContext('2d')!
      g.clearRect(0, 0, W, H)
      keepClear((document.querySelector('.status')?.getBoundingClientRect().bottom ?? 0) * dpr)
      const view = fit(W, H, v.videoWidth, v.videoHeight, true)
      const now = last.current, o = opts.current
      const sameShape = now && Math.abs(now.r.size[0] / now.r.size[1] - v.videoWidth / v.videoHeight) < 0.05
      const age = now ? performance.now() - now.at : Infinity
      const shift = (x: Seen): [number, number] => (o.follow ? drift.current.get(x.track_id) ?? [0, 0] : [0, 0])
      const fresh = now && sameShape && age < STALE_MS
      if (fresh && o.follow && now.thumb && s && ticks++ % 2 === 0) {
        const cur = s.thumb(v)
        for (const x of now.r.objects.slice(0, 6)) {
          const m = estimateShift(now.thumb, cur, x.box, drift.current.get(x.track_id) ?? undefined)
          drift.current.set(x.track_id, m)
        }
      }
      if (o.virtual) drawVirtual(g, fresh ? now.r : null, view, place.current, t, o.behind, shift)
      if (fresh) {
        g.globalAlpha = age > 1200 ? Math.max(0, 1 - (age - 1200) / (STALE_MS - 1200)) : 1
        const shown = o.follow ? { ...now.r, objects: now.r.objects.filter((x) => drift.current.get(x.track_id) !== null) } : now.r
        drawResult(g, shown, view, o.layers, dpr, shift, o.picked?.track_id)
        g.globalAlpha = 1
      }
    }
    raf = requestAnimationFrame(frame)
    return () => { cancelAnimationFrame(raf); clearInterval(timer) }
  }, [on])

  const toFrame = (e: { clientX: number; clientY: number }): [number, number] => {
    const c = canvas.current!, b = c.getBoundingClientRect(), v = video.current!
    const view = fit(b.width, b.height, v.videoWidth, v.videoHeight, true)
    return [(e.clientX - b.left - view.x) / view.w, (e.clientY - b.top - view.y) / view.h]
  }
  const tap = (e: React.PointerEvent) => {
    if (moved.current) return void (moved.current = false)
    ;(document.activeElement as HTMLElement)?.blur?.()
    if (sheet) return setSheet(false)
    const [x, y] = toFrame(e), r = last.current?.r
    const o = r && performance.now() - last.current!.at < STALE_MS ? hit(r, x, y) : null
    if (o && picked?.track_id !== o.track_id) return setPicked(o)
    if (o) return setPicked(null)
    if (picked) return setPicked(null)
    sender.current?.tap(x, y)
    say('Looking at what you tapped')
  }
  const drag = (e: React.PointerEvent) => {
    if (!virtual || !e.buttons) return
    const [x, y] = toFrame(e)
    if (Math.hypot(x - place.current[0], y - place.current[1]) < 0.2) {
      moved.current = moved.current || Math.hypot(e.movementX, e.movementY) > 2
      place.current = [x, y]
    }
  }

  const search = (e: React.FormEvent) => {
    e.preventDefault()
    ;(document.activeElement as HTMLElement)?.blur?.()
    sender.current?.configure({ prompts: text.split(',').map((t) => t.trim()).filter(Boolean) })
    setFound(null)
  }

  const end = () => {
    sender.current?.stop()
    sender.current = null
    stopTracks()
    last.current = null
    setOn(false)
    setStats(null)
  }

  const searching = config?.prompts.length ? config.prompts.join(', ') : ''
  return (
    <main className="phone">
      <video ref={video} playsInline muted autoPlay />
      <canvas ref={canvas} onPointerUp={tap} onPointerMove={drag} hidden={!on} />

      {!on && (
        <section className="intro">
          <h1>AR Vision Lab</h1>
          <p>The camera picture goes to your DGX Spark and nowhere else. No video is saved unless you start a recording. The object memory keeps small pictures of the objects it learns, until you press Forget on the dashboard.</p>
          {error && <p className="problem" role="alert">{error}</p>}
          <button className="primary" disabled={starting} onClick={() => start(facing)}>{starting ? 'Starting' : 'Start camera'}</button>
        </section>
      )}

      {on && (
        <>
          <header className="status">
            <span className={`chip ${link}`}><i />{link === 'live' ? 'Connected' : link === 'reconnecting' ? 'Reconnecting' : 'Connecting'}</span>
            {stats && link === 'live' && <span className="chip num">{stats.results_fps} fps, {stats.latency} ms</span>}
            {recording && <span className="chip rec"><i />Recording</span>}
            {mock && <span className="chip rec">MOCK, not real AI</span>}
          </header>

          {note && <p className="toast" role="status">{note}</p>}

          <footer className="controls">
            {picked ? (
              <div className="picked">
                <div>
                  <strong>{picked.name ?? picked.label}</strong>
                  <span>{STATE_TEXT[picked.state]}{picked.similarity ? `, match ${picked.similarity.toFixed(2)}` : ''}{picked.recoveries ? `, recognised ${picked.recoveries}×` : ''}</span>
                </div>
                {!picked.id && <button className="primary" onClick={() => { const b = picked.box; sender.current?.tap((b[0] + b[2]) / 2, (b[1] + b[3]) / 2); say('Remembering it') }}>Remember</button>}
                <button onClick={() => setPicked(null)}>Done</button>
              </div>
            ) : (
              <p className="hint">{!searching ? 'Type what to find, or tap an object.' : found === 0 ? `No ${searching} in view.` : found === null ? `Looking for ${searching}` : ''}</p>
            )}
            <form onSubmit={search}>
              <input value={text} onChange={(e) => setText(e.target.value)} placeholder="cup, bottle, chair" aria-label="What to find" enterKeyHint="search" autoCapitalize="none" autoComplete="off" />
              <button className="primary">Find</button>
            </form>
            <nav>
              <button onClick={() => start(facing === 'user' ? 'environment' : 'user')}>Flip camera</button>
              <button aria-expanded={sheet} onClick={() => setSheet(!sheet)}>Options</button>
              <button onClick={end}>Stop</button>
            </nav>
          </footer>

          {sheet && (
            <section className="sheet" aria-label="Options">
              <fieldset><legend>Show</legend>
                {([['masks', 'Color fill'], ['outlines', 'Outline'], ['refined', 'Refined edge'], ['boxes', 'Box'], ['labels', 'Name'], ['hidden', 'Hidden objects']] as const).map(([k, name]) => (
                  <Toggle key={k} on={!!layers[k]} set={(v) => setLayers({ ...layers, [k]: v })}>{name}</Toggle>
                ))}
                <Toggle on={follow} set={setFollow}>Follow motion</Toggle>
              </fieldset>
              <fieldset><legend>Virtual object</legend>
                <Toggle on={virtual} set={setVirtual}>Show a cube</Toggle>
                {virtual && <Toggle on={behind} set={setBehind}>Real things cover it</Toggle>}
              </fieldset>
              <fieldset><legend>Edge refinement</legend>
                <Choice value={config?.contour.method ?? 'none'} set={(method) => sender.current?.configure({ contour: { method } })}
                  options={[['none', 'Off'], ['kass', 'Kass'], ['gac', 'GAC'], ['morph_gac', 'Morph. GAC'], ['chan_vese', 'Chan-Vese']]} />
              </fieldset>
              <fieldset><legend>Picture size sent</legend>
                <Choice value={width} set={setWidth} options={SIZES.map((s) => [s, `${s} px`])} />
              </fieldset>
              <fieldset><legend>Frames per second sent, at most</legend>
                <Choice value={fps} set={setFps} options={RATES.map((s) => [s, `${s}`])} />
              </fieldset>
              {stats && <p className="dim num">Camera {stats.camera_fps} fps, sent {stats.sent_fps} fps, answers {stats.results_fps} fps. Network {stats.rtt} ms, picture to mask {stats.latency} ms.</p>}
            </section>
          )}
        </>
      )}
    </main>
  )
}

export function Toggle({ on, set, children }: { on: boolean; set: (v: boolean) => void; children: React.ReactNode }) {
  return <button type="button" className="toggle" role="switch" aria-checked={on} onClick={() => set(!on)}>{children}</button>
}

export function Choice<T extends string | number>({ value, set, options }: { value: T; set: (v: T) => void; options: (readonly [T, string])[] }) {
  return (
    <div className="choice" role="radiogroup">
      {options.map(([v, name]) => <button type="button" key={v} role="radio" aria-checked={v === value} onClick={() => set(v)}>{name}</button>)}
    </div>
  )
}
