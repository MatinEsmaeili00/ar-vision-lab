import { useState } from 'react'
import { api } from '../lib/api'
import { STATE_TEXT } from '../lib/draw'
import type { MemoryDetail, MemoryObject } from '../lib/types'
import { ago, FEATURES, Head, names as featureNames, usePoll } from './ui'

const EVENT: Record<string, string> = { remembered: 'Remembered', disappeared: 'Disappeared', recovered: 'Recognised again', identity_uncertain: 'Not sure', track_rejected: 'Tracker was on the wrong object' }

export function Memory() {
  const [objects, refresh] = usePoll<MemoryObject[]>('/memory', 1500)
  const [open, setOpen] = useState<string | null>(null)
  const [problem, setProblem] = useState('')
  const act = async (f: () => Promise<any>) => { setProblem(''); try { await f() } catch (e: any) { setProblem(e.message) } refresh() }
  return (
    <>
      <Head title="Object memory">
        <a className="button" href="/api/memory-export" download>Export</a>
        <label className="button">Import<input type="file" accept=".zip" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) { const d = new FormData(); d.append('file', f); act(() => api('/memory-import', 'POST', d)) } e.target.value = '' }} /></label>
        <button disabled={!objects?.length} onClick={() => confirm(`Forget all ${objects!.length} objects? This cannot be undone. Export first if you need them.`) && act(() => api('/memory', 'DELETE')).then(() => setOpen(null))}>Forget everything</button>
      </Head>
      {problem && <p className="problem" role="alert">{problem}</p>}
      {objects && !objects.length && <section className="empty"><h2>Nothing remembered yet</h2><p>Objects appear here once SAM 3 has followed them for a few frames, or when you choose “Remember” in the live view.</p></section>}
      <div className="memory">
        <ul className="memory-list">
          {objects?.map((o) => (
            <li key={o.id} aria-current={open === o.id} onClick={() => setOpen(o.id)}>
              <div><strong>{o.name}</strong><span>{o.now ? STATE_TEXT[o.now.state] : 'not in a running session'}</span></div>
              <span className="dim num">{o.n_refs} {o.n_refs === 1 ? 'view' : 'views'}, seen {ago(o.last_seen)}</span>
            </li>
          ))}
        </ul>
        {open && objects?.some((o) => o.id === open) && <Detail key={open} id={open} names={Object.fromEntries(objects.map((o) => [o.id, o.name]))} act={act} onGone={() => setOpen(null)} />}
      </div>
    </>
  )
}

function Detail({ id, names, act, onGone }: { id: string; names: Record<string, string>; act: (f: () => Promise<any>) => Promise<void>; onGone: () => void }) {
  const [o, refresh] = usePoll<MemoryDetail>(`/memory/${id}`, 2000)
  const [name, setName] = useState<string | null>(null)
  if (!o) return null
  return (
    <section className="card detail">
      <form className="row" onSubmit={(e) => { e.preventDefault(); if (name) act(() => api(`/memory/${id}`, 'PATCH', { name })).then(() => { setName(null); refresh() }) }}>
        <input className="title" aria-label="Name" value={name ?? o.name} onChange={(e) => setName(e.target.value)} />
        {name !== null && name !== o.name && <button className="primary">Save name</button>}
        <button type="button" onClick={() => confirm(`Forget “${o.name}” and its ${o.references.length} views?`) && act(() => api(`/memory/${id}`, 'DELETE')).then(onGone)}>Forget</button>
      </form>
      <dl className="facts">
        <div><dt>Identity</dt><dd>{o.id}</dd></div><div><dt>Kind</dt><dd>{o.label}</dd></div>
        <div><dt>First seen</dt><dd>{new Date(o.created * 1000).toLocaleString()}</dd></div><div><dt>Last seen</dt><dd>{ago(o.last_seen)}</dd></div>
        <div><dt>Frames seen</dt><dd>{o.observations}</dd></div><div><dt>SAM 3 track now</dt><dd>{o.now?.track_id ?? 'none'}</dd></div>
      </dl>
      <h3>Stored views</h3>
      <div className="refs">{o.references.map((r) => <figure key={r.id}><img src={`/api/memory/ref/${r.id}`} alt={`View from ${new Date(r.ts * 1000).toLocaleTimeString()}`} loading="lazy" /><figcaption>quality {r.quality.toFixed(2)}</figcaption></figure>)}</div>
      <p className="dim">Representations: {o.representations.map((k) => { const [n, v] = k.split('@'); return `${FEATURES[n as keyof typeof FEATURES]?.name ?? n} (version ${v})` }).join(', ') || 'none'}</p>
      {!!o.relations.length && <p className="dim">Often seen with {o.relations.slice(0, 5).map((r) => names[r.with] ?? r.with).join(', ')}.</p>}
      <h3>History</h3>
      <ol className="history">
        {o.events.map((e) => (
          <li key={e.id}>
            <time>{new Date(e.ts * 1000).toLocaleTimeString()}</time>
            <div>
              <strong>{EVENT[e.type] ?? e.type}</strong>
              {e.type === 'recovered' && <span>{e.data.by === 'sam3' ? 'SAM 3 kept the track' : `by ${featureNames(e.data.by)}`}, after {e.data.gap_s} s{e.data.score != null && `, match ${e.data.score.toFixed(2)}`}</span>}
              {e.type === 'disappeared' && <span>{e.data.reason}</span>}
              {e.type === 'track_rejected' && <span>match only {e.data.score}</span>}
              {e.data.by_feature && <Compare rows={e.data.by_feature} id={id} names={names} />}
            </div>
          </li>
        ))}
      </ol>
    </section>
  )
}

/** What each feature would have answered at the moment of recovery. */
function Compare({ rows, id, names }: { rows: Record<string, { id: string; score: number }[]>; id: string; names: Record<string, string> }) {
  return (
    <table className="compare">
      <thead><tr><th>Feature</th><th>First choice</th><th>Match</th><th>Second best</th></tr></thead>
      <tbody>{Object.entries(rows).map(([k, r]) => (
        <tr key={k}>
          <td><i style={{ background: FEATURES[k as keyof typeof FEATURES]?.color }} />{FEATURES[k as keyof typeof FEATURES]?.name ?? k}</td>
          <td>{r[0] ? `${names[r[0].id] ?? r[0].id}${r[0].id === id ? '' : ', a different one'}` : 'none'}</td><td className="num">{r[0]?.score.toFixed(2) ?? '–'}</td><td className="num">{r[1]?.score.toFixed(2) ?? '–'}</td>
        </tr>
      ))}</tbody>
    </table>
  )
}
