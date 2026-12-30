import { useEffect, useState } from 'react'
import type { SessionInfo } from '../lib/types'
import { FEATURES, gb, Head, ms, Trend, usePoll } from './ui'

interface Sys {
  cpu_percent: number; cpu_count: number; memory_total: number; memory_used: number; process_memory: number; disk_free: number
  gpu: { name: string; util_percent: number | null; temperature_c: number | null; power_w: number | null; unified_memory: boolean } | null
  torch_allocated?: number; torch_reserved?: number
  model: { name: string; input_size?: number; dtype?: string; parameters?: number; mock: boolean }
  storage: { data: string; nas: string | null; clips: number }
}
const KEEP = 90

export function Performance() {
  const [sys] = usePoll<Sys>('/system', 1000)
  const [sessions] = usePoll<SessionInfo[]>('/sessions', 1000)
  const [past, setPast] = useState<{ gpu: number | null; cpu: number; temp: number | null; fps: number | null }[]>([])
  useEffect(() => {
    if (sys) setPast((p) => [...p, { gpu: sys.gpu?.util_percent ?? null, cpu: sys.cpu_percent, temp: sys.gpu?.temperature_c ?? null, fps: sessions?.length ? sessions.reduce((a, s) => a + s.inference_fps, 0) : null }].slice(-KEEP))
  }, [sys]) // eslint-disable-line
  if (!sys) return <Head title="Performance" />
  const other = sys.memory_used - (sys.torch_reserved ?? 0)
  return (
    <>
      <Head title="Performance" />
      <div className="trends">
        <Trend title="GPU use" unit="%" values={past.map((p) => p.gpu)} max={100} />
        <Trend title="CPU use, all cores" unit="%" values={past.map((p) => p.cpu)} max={100} />
        <Trend title="GPU temperature" unit="°C" values={past.map((p) => p.temp)} max={100} />
        <Trend title="Results per second, all sessions" unit="fps" values={past.map((p) => p.fps)} />
      </div>
      <section className="card">
        <h2>Memory</h2>
        <p className="dim">The {sys.gpu?.name ?? 'GPU'} shares one {gb(sys.memory_total)} memory with the CPU. The parts below add up; there is no separate GPU memory.</p>
        <div className="stack" role="img" aria-label={`${gb(sys.torch_reserved)} for this lab's AI models, ${gb(other)} for everything else, ${gb(sys.memory_total - sys.memory_used)} free`}>
          <i style={{ flex: sys.torch_reserved ?? 0, background: '#338ced' }} /><i style={{ flex: other, background: '#7d8287' }} /><i style={{ flex: sys.memory_total - sys.memory_used, background: '#2a2e32' }} />
        </div>
        <ul className="key"><li><i style={{ background: '#338ced' }} />AI models of this lab, {gb(sys.torch_reserved)}</li><li><i style={{ background: '#7d8287' }} />Everything else on the Spark, {gb(other)}</li><li><i style={{ background: '#2a2e32' }} />Free, {gb(sys.memory_total - sys.memory_used)}</li></ul>
      </section>
      <section className="card">
        <h2>Sessions</h2>
        {!sessions?.length ? <p className="dim">No session is running.</p> : (
          <div className="scroll"><table>
            <thead><tr><th>Session</th><th>Camera</th><th>Sent</th><th>Results</th><th>On screen</th><th>Skipped</th><th>Waiting</th><th>SAM 3</th><th>Contour</th><th>Identity</th><th>Server</th><th>Network</th><th>Camera to mask</th></tr></thead>
            <tbody>{sessions.map((s) => <tr key={s.id}><td>{s.name}</td><td>{s.client.camera_fps ?? '–'} fps</td><td>{s.received_fps} fps</td><td>{s.inference_fps} fps</td><td>{s.client.display_fps ?? s.client.camera_fps ?? '–'} fps</td><td>{s.dropped}</td><td>{ms(s.ms.queue)}</td><td>{ms(s.ms.segmentation)}</td><td>{ms(s.ms.contour)}</td><td>{ms(s.ms.identity)}</td><td>{ms(s.ms.server)}</td><td>{ms(s.client.rtt)}</td><td>{ms(s.client.latency)}</td></tr>)}</tbody>
          </table></div>
        )}
        {sessions?.some((s) => Object.keys(s.feature_ms).length) && <><h3>Feature extraction, when it runs</h3><ul className="key">{Object.entries(sessions.find((s) => Object.keys(s.feature_ms).length)!.feature_ms).map(([k, v]) => <li key={k}><i style={{ background: FEATURES[k as keyof typeof FEATURES]?.color }} />{FEATURES[k as keyof typeof FEATURES]?.name ?? k}, {ms(v)}</li>)}</ul></>}
      </section>
      <section className="card">
        <h2>Machine</h2>
        <dl className="facts">
          <div><dt>Model</dt><dd>{sys.model.name}</dd></div><div><dt>Input size</dt><dd>{sys.model.input_size ? `${sys.model.input_size} px, ${sys.model.dtype}` : '–'}</dd></div>
          <div><dt>GPU power</dt><dd>{sys.gpu?.power_w != null ? `${sys.gpu.power_w} W` : 'not available'}</dd></div><div><dt>Disk free</dt><dd>{gb(sys.disk_free)}</dd></div>
          <div><dt>Clips</dt><dd>{gb(sys.storage.clips)}</dd></div><div><dt>NAS</dt><dd>{sys.storage.nas ?? 'not set up'}</dd></div>
        </dl>
      </section>
    </>
  )
}
