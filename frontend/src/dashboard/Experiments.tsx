import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import type { Clip, Extractor } from '../lib/types'
import { FEATURES, Head, names as featureNames, usePoll } from './ui'

interface Run { id: string; kind: string; title: string; created: number; status: string; dataset: string; seconds: number; error?: string }
interface Overview { runs: Run[]; now: { id: string; progress: number; step: string } | null; methods: { id: string; title: string }[] }
type Bar = { key: string; name: string; color: string; value: number | null; low?: number; high?: number; n?: number }

const MIX = '#9887ef', PLAIN = '#7d8287'
const colorFor = (id: string) => (id.startsWith('combined') || id.includes('+dino') ? MIX : FEATURES[id.split('+')[0] as Extractor]?.color ?? PLAIN)
const pct = (v?: number | null) => (v == null ? '–' : `${(v * 100).toFixed(0)}%`)

export function Experiments() {
  const [all, refresh] = usePoll<Overview>('/experiments', 2000)
  const [open, setOpen] = useState<string | null>(null)
  const [making, setMaking] = useState(false)
  const id = open ?? all?.runs.find((r) => r.status === 'done')?.id ?? null
  return (
    <>
      <Head title="Experiments"><button className="primary" onClick={() => setMaking(!making)} disabled={!!all?.now}>New comparison</button></Head>
      {making && all && <NewRun methods={all.methods} onStarted={(r) => { setMaking(false); setOpen(r); refresh() }} />}
      {all?.now && <section className="card"><h2>Running</h2><progress value={all.now.progress} /><p className="dim">{pct(all.now.progress)}, {all.now.step}</p></section>}
      {all && !all.runs.length && <section className="empty"><h2>No results yet</h2><p>Record a clip, mark the ground truth in “Clips”, then compare the methods here.</p></section>}
      <div className="memory">
        <ul className="memory-list">
          {all?.runs.map((r) => (
            <li key={r.id} aria-current={r.id === id} onClick={() => setOpen(r.id)}>
              <strong>{r.title}</strong>
              <span className="dim">{r.dataset}</span>
              <span className="dim num">{new Date(r.created * 1000).toLocaleString()}{r.status !== 'done' ? `, ${r.status}` : ''}</span>
            </li>
          ))}
        </ul>
        {id && <Detail key={id + (all?.now?.id === id)} id={id} />}
      </div>
    </>
  )
}

function NewRun({ methods, onStarted }: { methods: Overview['methods']; onStarted: (id: string) => void }) {
  const [clips] = usePoll<Clip[]>('/clips', 5000)
  const [chosen, setChosen] = useState<string[]>([])
  const [use, setUse] = useState<string[]>(methods.map((m) => m.id))
  const [title, setTitle] = useState('')
  const [problem, setProblem] = useState('')
  const flip = (list: string[], x: string) => (list.includes(x) ? list.filter((y) => y !== x) : [...list, x])
  return (
    <section className="card">
      <h2>Compare methods on your clips</h2>
      <div className="settings">
        <fieldset><legend>Clips</legend>
          {!clips?.length && <p className="dim">No clips yet.</p>}
          {clips?.map((c) => <label key={c.id} className="check"><input type="checkbox" checked={chosen.includes(c.id)} onChange={() => setChosen(flip(chosen, c.id))} />{c.name}{!c.annotated && <span className="dim">no ground truth: speed only</span>}</label>)}
        </fieldset>
        <fieldset><legend>Methods</legend>{methods.map((m) => <label key={m.id} className="check"><input type="checkbox" checked={use.includes(m.id)} onChange={() => setUse(flip(use, m.id))} />{m.title}</label>)}</fieldset>
        <fieldset><legend>Title</legend><input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Two mugs, hand in front" aria-label="Title" /></fieldset>
      </div>
      <p className="dim">All methods get the same stored SAM 3 output and the current default settings.</p>
      {problem && <p className="problem">{problem}</p>}
      <div><button className="primary" disabled={!chosen.length || !use.length} onClick={() => api('/experiments', 'POST', { clips: chosen, methods: use, title }).then((r) => onStarted(r.id), (e) => setProblem(e.message))}>Run</button></div>
    </section>
  )
}

function Detail({ id }: { id: string }) {
  const [d, setD] = useState<{ manifest: any; result: any; files: string[] } | null>(null)
  useEffect(() => { api(`/experiments/${id}`).then(setD, () => {}) }, [id])
  if (!d) return null
  const m = d.manifest
  return (
    <section className="results">
      <div className="card">
        <h2>{m.title}</h2>
        {m.error && <p className="problem">{m.error}</p>}
        <p className="dim">{m.dataset}{m.split ? `, ${m.split}` : ''}. Code {m.environment.git_commit}, {m.environment.gpu}. {m.seconds ? `Took ${(m.seconds / 60).toFixed(1)} min.` : ''}</p>
        <div className="row wrap">{d.files.map((f) => <a key={f} className="button" href={`/api/experiments/${id}/${f}`} download>{f}</a>)}</div>
      </div>
      {d.result && (d.result.extractors ? <Reid r={d.result} /> : d.result.methods ? <Methods r={d.result} /> : d.result.rows ? <Ablation rows={d.result.rows} /> : null)}
    </section>
  )
}

function Reid({ r }: { r: any }) {
  const names = Object.keys(r.extractors)
  const title = (n: string) => FEATURES[n as Extractor]?.name ?? (r.extractors[n].features ? featureNames(r.extractors[n].features.join('+')) : n)
  const bars = (level: string, key: string): Bar[] => names.map((n) => {
    const v = r.extractors[n].val[level][key]
    return { key: n, name: title(n), color: colorFor(n), value: v?.mean ?? v, low: v?.ci95?.[0], high: v?.ci95?.[1], n: v?.n }
  })
  return (
    <>
      <div className="card">
        <h2>Right object ranked first</h2>
        <p className="dim">Among all objects of the same category. Thin lines are 95% intervals over videos.</p>
        <div className="multiples">{[['0.0', 'Fully visible'], ['0.3', '30% covered'], ['0.6', '60% covered'], ['light', 'Other light']].filter(([l]) => r.extractors[names[0]].val[l]).map(([l, t]) => <Bars key={l} title={t} bars={bars(l, 'top1')} />)}</div>
      </div>
      <div className="card"><h2>All numbers</h2><div className="scroll"><table>
        <thead><tr><th>Feature</th><th>First</th><th>In first 5</th><th>First, look-alikes in the same video</th><th>AUROC known or new</th><th>Known accepted</th><th>New rejected</th><th>Threshold</th><th>Per view</th></tr></thead>
        <tbody>{names.map((n) => { const e = r.extractors[n], v = e.val.all; return <tr key={n}><td>{title(n)}</td><td>{pct(v.top1.mean)}</td><td>{pct(v.top5.mean)}</td><td>{pct(v.top1_same_video?.mean)}</td><td>{v.auroc_known_unknown.toFixed(3)}</td><td>{pct(v.accepted_when_known.mean)}</td><td>{pct(v.rejected_when_unknown.mean)}</td><td>{e.threshold}</td><td>{e.ms_per_view} ms</td></tr> })}</tbody>
      </table></div></div>
    </>
  )
}

function Methods({ r }: { r: any }) {
  const names = Object.keys(r.methods)
  const bars = (key: string): Bar[] => names.map((n) => { const v = r.methods[n][key]; return { key: n, name: r.methods[n].title, color: n.startsWith('sam3') ? PLAIN : colorFor(n), value: v?.mean ?? v ?? null, low: v?.ci95?.[0], high: v?.ci95?.[1], n: v?.n } })
  const any = (key: string) => names.some((n) => r.methods[n][key] != null)
  return (
    <>
      {(any('recovered') || !any('idf1')) && <div className="card">
        <div className="multiples two">
          {any('recovered') && <Bars title="Identity kept after the occlusion (higher is better)" bars={bars('recovered')} />}
          {any('false_recovery_of_new_objects') && <Bars title="New object mistaken for an old one (lower is better)" bars={bars('false_recovery_of_new_objects')} />}
          {any('recovered_late') && <Bars title="Recognised 10 minutes later, tracker restarted (higher is better)" bars={bars('recovered_late')} />}
          {any('false_recovery_late') && <Bars title="New object mistaken for an old one, 10 minutes later (lower is better)" bars={bars('false_recovery_late')} />}
          {!any('recovered') && !any('idf1') && <p className="dim">These clips have no ground truth, so only the speed is reported.</p>}
        </div>
      </div>}
      <div className="card"><h2>All numbers</h2><div className="scroll"><table>
        <thead><tr><th>Method</th><th>Kept</th><th>Wrong identity</th><th>Undecided</th><th>New taken for old</th><th>Kept, later</th><th>New for old, later</th><th>Delay</th><th>Frames named</th><th>IDF1</th><th>ID switches</th><th>IoU</th><th>Dice</th><th>Boundary F</th><th>Extra jitter</th><th>Features</th><th>Contour</th></tr></thead>
        <tbody>{names.map((n) => { const v = r.methods[n]; return <tr key={n}><td>{v.title}</td><td>{pct(v.recovered?.mean)}</td><td>{pct(v.wrong_identity?.mean)}</td><td>{pct(v.undecided?.mean)}</td><td>{pct(v.false_recovery_of_new_objects?.mean)}</td><td>{pct(v.recovered_late?.mean)}</td><td>{pct(v.false_recovery_late?.mean)}</td><td>{v.recovery_delay_s == null ? '–' : `${v.recovery_delay_s.toFixed(2)} s`}</td><td>{pct(v.frames_with_identity)}</td><td>{v.idf1?.toFixed(3) ?? '–'}</td><td>{v.idf1 == null ? '–' : v.id_switches}</td><td>{v.iou?.mean.toFixed(3) ?? '–'}</td><td>{v.dice?.mean.toFixed(3) ?? '–'}</td><td>{v.boundary_f?.mean.toFixed(3) ?? '–'}</td><td>{v.jitter?.mean.toFixed(3) ?? '–'}</td><td>{v.ms_features_when_used ? `${v.ms_features_when_used} ms` : '–'}</td><td>{v.ms_contour_median ? `${v.ms_contour_median} ms` : '–'}</td></tr> })}</tbody>
      </table></div><p className="dim">SAM 3 itself: {r.sam3_ms_median} ms per frame. Mask scores count only objects that SAM 3 found. IDF1 counts a frame as wrong while the app has not decided yet; “Frames named” shows how many have an identity.</p></div>
    </>
  )
}

function Ablation({ rows }: { rows: { model: string; readout: string; covered: number | string; top1: number }[] }) {
  const levels = [...new Set(rows.map((r) => r.covered))], keys = [...new Set(rows.map((r) => `${r.model}|${r.readout}`))]
  const name = (l: number | string) => (l === 'light' ? 'Other light' : l ? `${+l * 100}% covered` : 'Fully visible')
  return (
    <div className="card"><h2>Right object ranked first, on the training videos</h2><div className="scroll"><table>
      <thead><tr><th>Model</th><th>Compared by</th>{levels.map((l) => <th key={l}>{name(l)}</th>)}</tr></thead>
      <tbody>{keys.map((k) => { const [m, o] = k.split('|'); return <tr key={k}><td>{m}</td><td>{{ mean: 'one average', centered: 'one average, centered', parts: 'parts' }[o] ?? o}</td>{levels.map((l) => <td key={l}>{pct(rows.find((r) => r.model === m && r.readout === o && r.covered === l)?.top1)}</td>)}</tr> })}</tbody>
    </table></div></div>
  )
}

/** Horizontal bars from 0 to 100%, with the value at the end and the interval as a thin line. */
function Bars({ title, bars }: { title: string; bars: Bar[] }) {
  const [at, setAt] = useState<string | null>(null)
  return (
    <figure className="bars">
      <figcaption>{title}</figcaption>
      {bars.map((b) => (
        <div key={b.key} className="bar" onPointerEnter={() => setAt(b.key)} onPointerLeave={() => setAt(null)} aria-label={`${b.name}: ${pct(b.value)}`}>
          <span>{b.name}</span>
          <div className="lane">
            {b.value != null && <i style={{ width: `${b.value * 100}%`, background: b.color }} />}
            {b.low != null && <u style={{ left: `${b.low * 100}%`, width: `${(b.high! - b.low) * 100}%` }} />}
          </div>
          <strong>{pct(b.value)}</strong>
          {at === b.key && b.low != null && <em>95% between {pct(b.low)} and {pct(b.high)}, {b.n} cases</em>}
        </div>
      ))}
    </figure>
  )
}
