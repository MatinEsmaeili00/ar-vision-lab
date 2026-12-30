import { useCallback, useEffect, useRef, useState } from 'react'
import QRCode from 'qrcode'
import { api, socketUrl, unpackFrame } from '../lib/api'
import { colorOf, drawResult, drawVirtual, fit, hit, STATE_TEXT, type Layers } from '../lib/draw'
import { FrameSender } from '../lib/stream'
import type { Clip, Config, Result, SessionInfo } from '../lib/types'
import { Check, DECIDE, Head, ms, names, Num, Pick, usePoll } from './ui'

const VIEWS: Record<string, { name: string; layers: Layers; virtual?: boolean }> = {
  original: { name: 'Camera', layers: {} },
  segmentation: { name: 'SAM 3 mask', layers: { masks: true, outlines: true } },
  refined: { name: 'Refined edge (white) on SAM 3 (color)', layers: { outlines: true, refined: true } },
  identity: { name: 'Identity', layers: { boxes: true, labels: true, states: true, hidden: true } },
  occlusion: { name: 'Seen and expected', layers: { masks: true, labels: true, states: true, hidden: true } },
  virtual: { name: 'Virtual cube behind real things', layers: {}, virtual: true },
}

export function Live() {
  const [sessions, refresh] = usePoll<SessionInfo[]>('/sessions', 1000)
  const [clips] = usePoll<Clip[]>('/clips', 10000)
  const [sid, setSid] = useState<string | null>(null)
  const [pair, setPair] = useState<{ code: string; session: string; expires: number } | null>(null)
  const [problem, setProblem] = useState('')
  const [webcam, setWebcam] = useState<string | null>(null)
  const now = sessions?.find((s) => s.id === sid) ?? null

  useEffect(() => {
    if (!sessions) return
    if (sid && !sessions.some((s) => s.id === sid)) setSid(null)
    if (!sid && sessions.length) setSid((sessions.find((s) => s.camera_connected) ?? sessions[0]).id)
  }, [sessions, sid])
  useEffect(() => { if (pair && sessions?.find((s) => s.id === pair.session)?.camera_connected) setPair(null) }, [sessions, pair])

  const act = async (fn: () => Promise<any>) => {
    setProblem('')
    try { await fn() } catch (e: any) { setProblem(e.message) }
    refresh()
  }
  const connect = () => act(async () => { const p = await api('/pair', 'POST', { name: 'iPhone' }); setPair(p); setSid(p.session) })
  const useWebcam = () => act(async () => { const r = await api('/sessions', 'POST', { name: 'This computer', source: 'webcam' }); setWebcam(r.session); setSid(r.session) })
  const upload = (f: File) => act(async () => {
    const form = new FormData()
    form.append('file', f)
    const clip = await api<Clip>('/clips', 'POST', form)
    const r = await api(`/clips/${clip.id}/play`, 'POST', { prompts: now?.config.prompts ?? [], loop: clip.kind === 'video' })
    setSid(r.session)
  })

  return (
    <>
      <Head title="Live">
        <button className="primary" onClick={connect}>Connect phone</button>
        <button onClick={useWebcam} disabled={!!webcam}>Use this webcam</button>
        <label className="button">Upload image or video<input type="file" accept="image/*,video/*" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) upload(f); e.target.value = '' }} /></label>
        {!!clips?.length && (
          <select aria-label="Replay a clip" value="" onChange={(e) => { const id = e.target.value; act(async () => setSid((await api(`/clips/${id}/play`, 'POST', { loop: true })).session)) }}>
            <option value="" disabled>Replay a clip</option>
            {clips.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
          </select>
        )}
      </Head>
      {problem && <p className="problem" role="alert">{problem}</p>}
      {pair && <PairCard pair={pair} onClose={() => setPair(null)} />}
      {webcam && <Webcam sid={webcam} onGone={(why) => { setWebcam(null); if (why) setProblem(why) }} />}
      {!!sessions?.length && (
        <div className="tabs" role="tablist">
          {sessions.map((s) => (
            <button key={s.id} role="tab" aria-selected={s.id === sid} onClick={() => setSid(s.id)}>
              <i className={s.camera_connected || s.source === 'replay' ? 'on' : ''} />{s.name}
            </button>
          ))}
        </div>
      )}
      {now ? <Watch key={now.id} info={now} act={act} /> : !pair && (
        <section className="empty">
          <h2>No camera yet</h2>
          <p>Connect your iPhone, use this computer’s webcam, or upload a video. Then type what SAM 3 should find.</p>
        </section>
      )}
    </>
  )
}

function PairCard({ pair, onClose }: { pair: { code: string; expires: number }; onClose: () => void }) {
  const [qr, setQr] = useState(''), [left, setLeft] = useState(300)
  const url = `${location.origin}/camera#${pair.code}`
  const local = ['localhost', '127.0.0.1'].includes(location.hostname)
  useEffect(() => { QRCode.toDataURL(url, { margin: 1, width: 360, color: { dark: '#101214', light: '#ffffff' } }).then(setQr) }, [url])
  useEffect(() => { const t = setInterval(() => setLeft(Math.max(0, Math.round(pair.expires - Date.now() / 1000))), 500); return () => clearInterval(t) }, [pair])
  return (
    <section className="card pairing">
      {qr && <img src={qr} alt={`QR code for ${url}`} width="180" height="180" />}
      <div>
        <h2>Scan with the iPhone camera</h2>
        {local
          ? <p className="problem">You opened the dashboard as “{location.hostname}”. The phone cannot reach that address. Open the dashboard through its https address first, see docs/DEPLOYMENT.md.</p>
          : <p>Or open <code>{location.host}/camera</code> on the phone and type the code.</p>}
        <p className="code">{pair.code.slice(0, 4)} {pair.code.slice(4)}</p>
        <p className="dim">{left > 0 ? `Works once, for ${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')} more.` : 'Expired. Make a new one.'}</p>
        <button onClick={onClose}>Close</button>
      </div>
    </section>
  )
}

/** Sends this computer's webcam. The picture comes back through the normal session view. */
function Webcam({ sid, onGone }: { sid: string; onGone: (why?: string) => void }) {
  const video = useRef<HTMLVideoElement>(null)
  const gone = useRef(onGone)
  gone.current = onGone
  useEffect(() => {
    let sender: FrameSender | null = null, stream: MediaStream | null = null, off = false
    const stop = () => { off = true; sender?.stop(); stream?.getTracks().forEach((t) => t.stop()) }
    ;(async () => {
      try {
        if (!navigator.mediaDevices) throw new Error('Browsers only allow the webcam on https or localhost.')
        stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false })
        if (off) return stop()
        video.current!.srcObject = stream
        await video.current!.play()
        sender = new FrameSender(video.current!, sid, {
          onLink: (l) => { if (l === 'ended' || l === 'denied') { stop(); gone.current() } },
          onResult: () => {}, onConfig: () => {}, onNote: () => {},
        })
      } catch (e: any) {
        api(`/sessions/${sid}`, 'DELETE').catch(() => {})
        gone.current(e.name === 'NotAllowedError' ? 'The browser was not allowed to use the webcam.' : e.message)
      }
    })()
    return stop
  }, [sid])
  return <p className="flag bad inline"><video ref={video} muted playsInline className="tiny" />This computer’s webcam is on and streaming. End the session to stop it.</p>
}

function Watch({ info, act }: { info: SessionInfo; act: (f: () => Promise<any>) => Promise<void> }) {
  const [shown, setShown] = useState<string[]>(['segmentation', 'identity'])
  const [result, setResult] = useState<Result | null>(null)
  const [frame, setFrame] = useState<ImageBitmap | null>(null)
  const [config, setConfig] = useState<Config>(info.config)
  const [selected, setSelected] = useState<number | null>(null)
  const [text, setText] = useState(info.config.prompts.join(', '))
  const [note, setNote] = useState('')
  const base = `/sessions/${info.id}`

  useEffect(() => {
    let ws: WebSocket | null = null, stop = false, retry = 0, pending: Promise<ImageBitmap> | null = null
    const open = () => {
      ws = new WebSocket(socketUrl(`/ws/view/${info.id}`))
      ws.binaryType = 'arraybuffer'
      ws.onmessage = async (e) => {
        if (e.data instanceof ArrayBuffer) { pending = createImageBitmap(unpackFrame(e.data).jpeg); return }
        const m = JSON.parse(e.data)
        if (m.type === 'result') {
          // Show the mask only together with the very frame it was made from.
          const bmp = await pending?.catch(() => null)
          if (!stop && bmp) { setFrame((old) => { old?.close(); return bmp }); setResult(m) }
        } else if (m.type === 'config' || m.type === 'ready') { setConfig(m.config); retry = 0 }
        else if (m.type === 'error') setNote(m.message)
        else if (m.type === 'replay_done') setNote('The clip has ended.')
      }
      ws.onclose = (e) => { if (!stop && e.code !== 4404) setTimeout(open, Math.min(500 * 2 ** retry++, 5000)) }
    }
    open()
    return () => { stop = true; ws?.close() }
  }, [info.id])

  // Words typed on the phone appear here too, unless someone is typing here.
  const words = config.prompts.join(', '), field = useRef<HTMLInputElement>(null)
  useEffect(() => { if (document.activeElement !== field.current) setText(words) }, [words])

  const patch = useCallback((p: any) => act(() => api(`${base}/config`, 'PATCH', p)), [act, base])
  const tap = (x: number, y: number) => {
    const o = result && hit(result, x, y)
    if (o) setSelected(o.track_id === selected ? null : o.track_id)
    else act(() => api(`${base}/tap`, 'POST', { x, y }))
  }

  return (
    <div className="watch">
      <section>
        <form className="search" onSubmit={(e) => { e.preventDefault(); patch({ prompts: text.split(',').map((t) => t.trim()).filter(Boolean) }) }}>
          <input ref={field} value={text} onChange={(e) => setText(e.target.value)} placeholder="What to find: cup, bottle, chair" aria-label="What to find" />
          <button className="primary">Find</button>
          <button type="button" className={info.recording ? 'recording' : ''} onClick={() => act(() => api(`${base}/record?on=${!info.recording}&name=${encodeURIComponent(info.name)}`, 'POST'))}>{info.recording ? 'Stop recording' : 'Record'}</button>
          <button type="button" onClick={() => act(() => api(base, 'DELETE'))}>End session</button>
        </form>
        <div className="view-picks" role="group" aria-label="Views">
          {Object.entries(VIEWS).map(([k, v]) => <button key={k} aria-pressed={shown.includes(k)} onClick={() => setShown(shown.includes(k) ? shown.filter((x) => x !== k) : [...shown, k])}>{v.name.split(' (')[0]}</button>)}
        </div>
        {(note || info.error) && <p className="problem">{info.error ?? note}</p>}
        <div className={`views n${Math.min(shown.length, 4)}`}>
          {shown.map((k) => <Canvas key={k} title={VIEWS[k].name} frame={frame} result={result} view={VIEWS[k]} selected={selected} onTap={tap} />)}
        </div>
        {!frame && <p className="dim">{info.camera_connected || info.source === 'replay' ? 'Waiting for the first result.' : 'Waiting for the camera.'}</p>}
        <dl className="strip">
          <div><dt>Results</dt><dd>{info.inference_fps} fps</dd></div>
          <div><dt>SAM 3</dt><dd>{ms(info.ms.segmentation)}</dd></div>
          <div><dt>Identity</dt><dd>{ms(info.ms.identity)}</dd></div>
          <div><dt>Contour</dt><dd>{config.contour.method === 'none' ? 'off' : ms(info.ms.contour)}</dd></div>
          <div><dt>Server total</dt><dd>{ms(info.ms.server)}</dd></div>
          <div><dt>Network round trip</dt><dd>{ms(info.client.rtt)}</dd></div>
          <div><dt>Camera to mask</dt><dd>{ms(info.client.latency)}</dd></div>
          <div><dt>Frames skipped</dt><dd>{info.dropped}</dd></div>
        </dl>
      </section>
      <aside className="side">
        <Objects result={result} selected={selected} onSelect={setSelected} remember={(id) => act(() => api(`${base}/remember`, 'POST', { track_id: id }))} />
        <Tune config={config} patch={patch} />
      </aside>
    </div>
  )
}

function Canvas({ title, frame, result, view, selected, onTap }: { title: string; frame: ImageBitmap | null; result: Result | null; view: (typeof VIEWS)[string]; selected: number | null; onTap: (x: number, y: number) => void }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const c = ref.current
    if (!c || !frame) return
    const W = Math.round(c.clientWidth * Math.min(devicePixelRatio, 2)), H = Math.round((W * frame.height) / frame.width)
    if (c.width !== W || c.height !== H) Object.assign(c, { width: W, height: H })
    const g = c.getContext('2d')!, v = fit(W, H, frame.width, frame.height, false), scale = W / c.clientWidth
    try { g.drawImage(frame, v.x, v.y, v.w, v.h) } catch { return }
    if (!result) return
    if (view.virtual) drawVirtual(g, result, v, [0.5, 0.5], performance.now(), true, () => [0, 0])
    drawResult(g, result, v, view.layers, scale, undefined, selected)
  }, [frame, result, view, selected])
  return (
    <figure className="view">
      <canvas ref={ref} style={frame ? { maxWidth: `calc(68vh * ${(frame.width / frame.height).toFixed(4)})` } : { aspectRatio: '16 / 9' }} onClick={(e) => { const b = e.currentTarget.getBoundingClientRect(); onTap((e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height) }} />
      <figcaption>{title}</figcaption>
    </figure>
  )
}

function Objects({ result, selected, onSelect, remember }: { result: Result | null; selected: number | null; onSelect: (t: number | null) => void; remember: (t: number) => void }) {
  const rows = result?.objects ?? [], hidden = result?.hidden ?? []
  return (
    <section className="card">
      <h2>Objects</h2>
      {!rows.length && !hidden.length && <p className="dim">Nothing found yet. Type a name above, or click an object in the picture.</p>}
      <ul className="objects">
        {rows.map((o) => (
          <li key={o.track_id} aria-current={o.track_id === selected} onClick={() => onSelect(o.track_id === selected ? null : o.track_id)}>
            <i style={{ background: colorOf(o) }} />
            <div>
              <strong>{o.name ?? o.label}</strong>
              <span>{STATE_TEXT[o.state]}{o.reason ? `, ${o.reason}` : ''}</span>
              <span className="num">track {o.track_id}, confidence {o.score.toFixed(2)}{o.similarity != null && `, match ${o.similarity.toFixed(2)}`}</span>
              {o.contour?.changed && <span className="num">edge moved, overlap with SAM 3 {o.contour.iou_with_raw?.toFixed(2)}</span>}
            </div>
            {!o.id && <button onClick={(e) => { e.stopPropagation(); remember(o.track_id) }}>Remember</button>}
          </li>
        ))}
        {hidden.map((o) => (
          <li key={o.id} className="gone"><i style={{ borderColor: colorOf(o) }} /><div><strong>{o.name}</strong><span>{STATE_TEXT[o.state]} for {o.missing_s.toFixed(0)} s{o.reason ? `, ${o.reason}` : ''}</span></div></li>
        ))}
      </ul>
    </section>
  )
}

function Tune({ config: c, patch }: { config: Config; patch: (p: any) => void }) {
  const m = c.contour.method
  return (
    <>
      <section className="card">
        <h2>Identity</h2>
        <Check label="Recognise objects that come back" on={c.recovery.enabled} set={(enabled) => patch({ recovery: { enabled } })} />
        <Check label="Remember new objects by itself" on={c.memory.auto_remember} set={(auto_remember) => patch({ memory: { auto_remember } })} />
        <Check label="Freeze memory" on={c.memory.frozen} set={(frozen) => patch({ memory: { frozen } })} />
        <Pick label="Decide with" value={c.features.primary} set={(primary) => patch({ features: { primary } })} options={DECIDE as any} />
        {c.features.primary === 'combined' && <p className="dim">{names(c.features.combine.join('+'))}</p>}
        <Num label="Frames that must agree" value={c.recovery.votes} set={(votes) => patch({ recovery: { votes } })} min={1} max={10} />
        <Num label="Lead over the second best" value={c.recovery.margin} set={(margin) => patch({ recovery: { margin } })} min={0} max={2} step={0.1} />
      </section>
      <section className="card">
        <h2>Edge refinement</h2>
        <Pick label="Method" value={m} set={(method) => patch({ contour: { method } })} options={[['none', 'Off'], ['kass', 'Kass snake'], ['gac', 'Geodesic (GAC)'], ['morph_gac', 'Morphological GAC'], ['chan_vese', 'Chan-Vese']]} />
        {m !== 'none' && <>
          <Num label="Iterations" value={c.contour.iterations} set={(iterations) => patch({ contour: { iterations } })} min={1} max={200} />
          <Num label="Furthest it may move" value={c.contour.max_shift} set={(max_shift) => patch({ contour: { max_shift } })} min={0.01} max={0.3} step={0.01} />
          {m === 'kass' && <><Num label="Elasticity" value={c.contour.elasticity} set={(elasticity) => patch({ contour: { elasticity } })} min={0} max={1} step={0.005} /><Num label="Rigidity" value={c.contour.rigidity} set={(rigidity) => patch({ contour: { rigidity } })} min={0} max={20} step={0.5} /></>}
          {(m === 'kass' || m === 'gac') && <Num label="Pull of edges" value={c.contour.edge_attraction} set={(edge_attraction) => patch({ contour: { edge_attraction } })} min={0} max={5} step={0.1} />}
          {(m === 'gac' || m === 'morph_gac') && <Num label="Grow or shrink" value={c.contour.balloon} set={(balloon) => patch({ contour: { balloon } })} min={-2} max={2} step={0.1} />}
          {(m === 'morph_gac' || m === 'chan_vese') && <Num label="Smoothing" value={c.contour.smoothing} set={(smoothing) => patch({ contour: { smoothing } })} min={0} max={6} />}
          <Check label="Start from the previous outline" on={c.contour.temporal} set={(temporal) => patch({ contour: { temporal } })} />
        </>}
      </section>
      <section className="card">
        <h2>Speed</h2>
        <Num label="Run SAM 3 on every n-th frame" value={c.sam_every_n} set={(sam_every_n) => patch({ sam_every_n })} min={1} max={10} help="Optical flow carries the masks in between" />
        <Num label="Confidence needed" value={c.detect_threshold} set={(detect_threshold) => patch({ detect_threshold })} min={0.1} max={0.95} step={0.05} />
      </section>
    </>
  )
}
