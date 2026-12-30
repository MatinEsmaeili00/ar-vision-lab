import { useState } from 'react'
import { api } from '../lib/api'
import type { Config, Extractor } from '../lib/types'
import { Check, DECIDE, FEATURES, Head, Num, Pick, usePoll } from './ui'

export function Settings() {
  const [c, refresh] = usePoll<Config>('/config/default', 30000)
  const [sys] = usePoll<any>('/system', 5000)
  const [problem, setProblem] = useState('')
  if (!c) return <Head title="Settings" />
  const patch = (p: any) => api('/config/default', 'PATCH', p).then(() => { setProblem(''); refresh() }, (e) => setProblem(e.message))
  const f = c.features, m = c.memory, r = c.recovery
  return (
    <>
      <Head title="Settings" />
      <p className="lead">New sessions start with these values. A running session keeps its own; change it in the live view.</p>
      {problem && <p className="problem" role="alert">{problem}</p>}
      <div className="settings">
        <section className="card"><h2>Finding objects</h2>
          <Num label="Confidence needed" value={c.detect_threshold} set={(v) => patch({ detect_threshold: v })} min={0.1} max={0.95} step={0.05} />
          <Num label="Confidence for a new object" value={c.new_object_threshold} set={(v) => patch({ new_object_threshold: v })} min={0.1} max={0.95} step={0.05} />
          <Num label="Most objects at once" value={c.max_objects} set={(v) => patch({ max_objects: v })} min={1} max={40} />
          <Num label="Run SAM 3 on every n-th frame" value={c.sam_every_n} set={(v) => patch({ sam_every_n: v })} min={1} max={10} />
        </section>
        <section className="card"><h2>Features</h2>
          <Pick label="Decide with" value={f.primary} set={(primary) => patch({ features: { primary } })} options={DECIDE as any} />
          {f.primary === 'combined' && <fieldset><legend>Combine</legend>{(Object.keys(FEATURES) as Extractor[]).map((k) => <Check key={k} label={FEATURES[k].name} on={f.combine.includes(k)} set={(on) => { const combine = on ? [...f.combine, k] : f.combine.filter((x) => x !== k); if (combine.length) patch({ features: { combine } }) }} />)}</fieldset>}
          <fieldset><legend>Also compute, for comparison</legend>{(Object.keys(FEATURES) as Extractor[]).map((k) => <Check key={k} label={FEATURES[k].name} on={f.compare.includes(k)} set={(on) => patch({ features: { compare: on ? [...f.compare, k] : f.compare.filter((x) => x !== k) } })} />)}</fieldset>
          <Num label="Border around the object" value={f.context} set={(v) => patch({ features: { context: v } })} min={0} max={1} step={0.05} />
          <Check label="Blank out the background" on={f.mask_background} set={(v) => patch({ features: { mask_background: v } })} />
          <Pick label="Compare" value={f.readout} set={(readout) => patch({ features: { readout } })} options={[['parts', 'Part by part'], ['mean', 'One average']]} />
          <Num label="Diffusion timestep" value={f.diffusion_timestep} set={(v) => patch({ features: { diffusion_timestep: v } })} min={1} max={900} />
          <Num label="Diffusion noise samples" value={f.diffusion_ensemble} set={(v) => patch({ features: { diffusion_ensemble: v } })} min={1} max={8} />
          <p className="dim">Changing these makes a new feature version. Old views stay stored but are only compared with the same version.</p>
        </section>
        <section className="card"><h2>Memory</h2>
          <Check label="Remember new objects by itself" on={m.auto_remember} set={(v) => patch({ memory: { auto_remember: v } })} />
          <Num label="Most objects" value={m.max_objects} set={(v) => patch({ memory: { max_objects: v } })} min={5} max={500} step={5} />
          <Num label="Views per object" value={m.max_references} set={(v) => patch({ memory: { max_references: v } })} min={1} max={40} />
          <Num label="Quality needed" value={m.min_quality} set={(v) => patch({ memory: { min_quality: v } })} min={0} max={1} step={0.05} />
          <Num label="Seconds between new views" value={m.refresh_s} set={(v) => patch({ memory: { refresh_s: v } })} min={0.5} max={30} step={0.5} />
        </section>
        <section className="card"><h2>Recognising again</h2>
          <Num label="Match needed" value={r.threshold} set={(v) => patch({ recovery: { threshold: v } })} min={0.05} max={0.95} step={0.05} />
          <p className="dim">0.50 is the measured border between the same and another object, for every feature.</p>
          <Num label="Lead over the second best" value={r.margin} set={(v) => patch({ recovery: { margin: v } })} min={0} max={2} step={0.1} />
          <Num label="Trust in tracks that SAM 3 kept" value={r.doubt} set={(v) => patch({ recovery: { doubt: v } })} min={0} max={5} step={0.25} />
          <Num label="Frames that must agree" value={r.votes} set={(v) => patch({ recovery: { votes: v } })} min={1} max={10} />
          <Num label="Weight of the last position" value={r.spatial_weight} set={(v) => patch({ recovery: { spatial_weight: v } })} min={0} max={2} step={0.1} />
          <Num label="Seconds until an object counts as lost" value={r.lost_after_s} set={(v) => patch({ recovery: { lost_after_s: v } })} min={5} max={600} step={5} />
        </section>
        <section className="card"><h2>Fixed at start</h2>
          <p className="dim">Set in <code>.env</code> on the Spark, then restart.</p>
          <dl className="facts"><div><dt>SAM 3 checkpoint</dt><dd>{sys?.model.checkpoint ?? '–'}</dd></div><div><dt>SAM 3 input</dt><dd>{sys?.model.input_size ?? '–'} px</dd></div><div><dt>Data folder</dt><dd>{sys?.storage.data ?? '–'}</dd></div></dl>
        </section>
      </div>
    </>
  )
}
