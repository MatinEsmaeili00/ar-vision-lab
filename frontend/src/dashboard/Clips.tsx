import { useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../lib/api'
import { PALETTE } from '../lib/draw'
import type { Box, Clip } from '../lib/types'
import { Head, usePoll } from './ui'

type Mark = 'visible' | 'partial' | 'occluded' | 'out_of_view'
interface Notes { objects: { id: string; label: string; name: string }[]; intervals: { object: string; state: Mark; from: number; to: number }[]; boxes: Record<string, Record<string, Box>> }
const MARKS: [Mark, string][] = [['partial', 'Partly covered'], ['occluded', 'Hidden'], ['out_of_view', 'Out of view']]
const MARK_COLOR: Record<Mark, string> = { visible: 'transparent', partial: '#d28e05', occluded: '#eb6263', out_of_view: '#7d8287' }

export function Clips() {
  const [clips, refresh] = usePoll<Clip[]>('/clips', 4000)
  const [open, setOpen] = useState<Clip | null>(null)
  const [problem, setProblem] = useState('')
  const [busy, setBusy] = useState(false)
  const act = async (f: () => Promise<any>) => { setProblem(''); setBusy(true); try { await f() } catch (e: any) { setProblem(e.message) } setBusy(false); refresh() }
  if (open) return <Annotate clip={open} onClose={() => { setOpen(null); refresh() }} />
  return (
    <>
      <Head title="Clips">
        <label className="button primary">{busy ? 'Working' : 'Upload'}<input type="file" accept="image/*,video/*" hidden disabled={busy} onChange={(e) => { const f = e.target.files?.[0]; if (f) { const d = new FormData(); d.append('file', f); act(() => api('/clips', 'POST', d)) } e.target.value = '' }} /></label>
      </Head>
      <p className="lead">Every recording and upload is kept as single frames, so each method you compare gets exactly the same pictures.</p>
      {problem && <p className="problem" role="alert">{problem}</p>}
      {clips && !clips.length && <section className="empty"><h2>No clips yet</h2><p>Press “Record” in the live view while your phone is connected, or upload a video.</p></section>}
      <ul className="clips">
        {clips?.map((c) => (
          <li key={c.id} className="card">
            <img src={`/api/clips/${c.id}/frames/${Math.floor(c.frames / 3)}`} alt="" loading="lazy" />
            <div><strong>{c.name}</strong><span className="dim num">{c.frames} frames, {new Date(c.created * 1000).toLocaleDateString()}{c.prompts?.length ? `, ${c.prompts.join(', ')}` : ''}</span><span className="dim">{c.annotated ? 'Has ground truth' : 'No ground truth yet'}</span></div>
            <div className="row"><button onClick={() => setOpen(c)}>Mark ground truth</button><button className="quiet" onClick={() => confirm(`Delete “${c.name}” with all ${c.frames} frames?`) && act(() => api(`/clips/${c.id}`, 'DELETE'))}>Delete</button></div>
          </li>
        ))}
      </ul>
    </>
  )
}

function Annotate({ clip, onClose }: { clip: Clip; onClose: () => void }) {
  const [notes, setNotes] = useState<Notes | null>(null)
  const [i, setI] = useState(0)
  const [who, setWho] = useState('')
  const [from, setFrom] = useState<number | null>(null)
  const [draft, setDraft] = useState<Box | null>(null)
  const [label, setLabel] = useState(clip.prompts?.[0] ?? '')
  const [saved, setSaved] = useState('')
  const img = useRef<HTMLDivElement>(null)
  const start = useRef<[number, number] | null>(null)
  useEffect(() => { api(`/clips/${clip.id}/annotations`).then((n) => { setNotes(n); setWho(n.objects[0]?.id ?? '') }) }, [clip.id])
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === 'INPUT' && (e.target as HTMLInputElement).type !== 'range') return
      const d = { ArrowRight: 1, ArrowLeft: -1, ArrowUp: 10, ArrowDown: -10 }[e.key]
      if (d) { e.preventDefault(); setI((v) => Math.max(0, Math.min(clip.frames - 1, v + d))) }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [clip.frames])
  const color = useMemo(() => Object.fromEntries((notes?.objects ?? []).map((o, n) => [o.id, PALETTE[n % PALETTE.length]])), [notes])
  if (!notes) return null

  const save = async (n: Notes) => {
    setNotes(n)
    try { await api(`/clips/${clip.id}/annotations`, 'PUT', n); setSaved('Saved') } catch (e: any) { setSaved(e.message) }
  }
  const addObject = () => {
    const id = String.fromCharCode(65 + notes.objects.length)
    save({ ...notes, objects: [...notes.objects, { id, label: label.trim() || 'object', name: '' }] })
    setWho(id)
  }
  const mark = (state: Mark) => {
    if (from === null) return
    const [a, b] = [Math.min(from, i), Math.max(from, i)]
    save({ ...notes, intervals: [...notes.intervals.filter((v) => v.object !== who || v.to < a || v.from > b), { object: who, state, from: a, to: b }] })
    setFrom(null)
  }
  const at = (e: React.PointerEvent): [number, number] => { const b = img.current!.getBoundingClientRect(); return [(e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height] }
  const boxes = notes.boxes[i] ?? {}

  return (
    <>
      <Head title={clip.name}><span className="dim" role="status">{saved}</span><button onClick={onClose}>Back to clips</button></Head>
      <p className="lead">Drag a box around the selected object on a few frames. Then mark the times when it is covered or gone. Arrow keys step through the frames.</p>
      <div className="annotate">
        <div>
          <div ref={img} className="stage" onPointerDown={(e) => { if (!who) return; e.currentTarget.setPointerCapture(e.pointerId); start.current = at(e) }}
            onPointerMove={(e) => { if (start.current) { const [x, y] = at(e), [a, b] = start.current; setDraft([Math.min(a, x), Math.min(b, y), Math.max(a, x), Math.max(b, y)]) } }}
            onPointerUp={() => { start.current = null; if (draft && draft[2] - draft[0] > 0.01 && draft[3] - draft[1] > 0.01) save({ ...notes, boxes: { ...notes.boxes, [i]: { ...boxes, [who]: draft } } }); setDraft(null) }}>
            <img src={`/api/clips/${clip.id}/frames/${i}`} alt={`Frame ${i}`} draggable={false} />
            {[...Object.entries(boxes), ...(draft ? [[who, draft] as [string, Box]] : [])].map(([o, b], n) => <span key={o + n} className="bbox" style={{ left: `${b[0] * 100}%`, top: `${b[1] * 100}%`, width: `${(b[2] - b[0]) * 100}%`, height: `${(b[3] - b[1]) * 100}%`, borderColor: color[o] }}>{o}</span>)}
          </div>
          <label className="scrub"><span className="num">Frame {i} of {clip.frames - 1}</span><input type="range" min={0} max={clip.frames - 1} value={i} onChange={(e) => setI(+e.target.value)} /></label>
          {notes.objects.map((o) => (
            <div key={o.id} className="track" onClick={() => setWho(o.id)}>
              <span>{o.id} {o.label}</span>
              <div>{notes.intervals.filter((v) => v.object === o.id).map((v, n) => <i key={n} title={`${v.state}, frames ${v.from} to ${v.to}`} style={{ left: `${(v.from / clip.frames) * 100}%`, width: `${((v.to - v.from + 1) / clip.frames) * 100}%`, background: MARK_COLOR[v.state] }} />)}<b style={{ left: `${(i / clip.frames) * 100}%` }} /></div>
            </div>
          ))}
        </div>
        <aside className="side">
          <section className="card">
            <h2>Objects</h2>
            <ul className="objects">{notes.objects.map((o) => (
              <li key={o.id} aria-current={o.id === who} onClick={() => setWho(o.id)}><i style={{ background: color[o.id] }} /><div><strong>{o.id}, {o.label}</strong><span>{Object.values(notes.boxes).filter((b) => b[o.id]).length} boxes</span></div>
                <button onClick={(e) => { e.stopPropagation(); save({ objects: notes.objects.filter((x) => x.id !== o.id), intervals: notes.intervals.filter((v) => v.object !== o.id), boxes: Object.fromEntries(Object.entries(notes.boxes).map(([f, b]) => [f, Object.fromEntries(Object.entries(b).filter(([k]) => k !== o.id))])) }) }}>Remove</button></li>))}
            </ul>
            <div className="row"><input value={label} onChange={(e) => setLabel(e.target.value)} placeholder="Kind, for example cup" aria-label="Kind of object" /><button onClick={addObject}>Add</button></div>
          </section>
          <section className="card">
            <h2>Covered or gone</h2>
            {!who ? <p className="dim">Add an object first.</p> : from === null
              ? <><p className="dim">Go to the first frame where {who} is covered or gone.</p><button onClick={() => setFrom(i)}>Start at frame {i}</button></>
              : <><p className="dim">Started at frame {from}. Go to the last frame, then say what happened.</p><div className="row wrap">{MARKS.map(([m, n]) => <button key={m} onClick={() => mark(m)}><i className="dot" style={{ background: MARK_COLOR[m] }} />{n}</button>)}<button className="quiet" onClick={() => setFrom(null)}>Cancel</button></div></>}
            <ul className="plain">{notes.intervals.filter((v) => v.object === who).sort((a, b) => a.from - b.from).map((v, n) => <li key={n}><i className="dot" style={{ background: MARK_COLOR[v.state] }} /><button className="quiet" onClick={() => setI(v.from)}>{MARKS.find((m) => m[0] === v.state)?.[1]}, {v.from} to {v.to}</button><button className="quiet" onClick={() => save({ ...notes, intervals: notes.intervals.filter((x) => x !== v) })}>Remove</button></li>)}</ul>
          </section>
        </aside>
      </div>
    </>
  )
}
