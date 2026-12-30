import { useEffect, useState } from 'react'
import { api, signInFromLink } from '../lib/api'
import { Clips } from './Clips'
import { Experiments } from './Experiments'
import { Live } from './Live'
import { Memory } from './Memory'
import { Performance } from './Performance'
import { Settings } from './Settings'

const PAGES = { live: ['Live', Live], memory: ['Object memory', Memory], clips: ['Clips', Clips], experiments: ['Experiments', Experiments], performance: ['Performance', Performance], settings: ['Settings', Settings] } as const
type Page = keyof typeof PAGES

export function Dashboard() {
  const [role, setRole] = useState<string | null | undefined>(undefined)
  const [page, setPage] = useState<Page>(() => (location.hash.slice(1) in PAGES ? (location.hash.slice(1) as Page) : 'live'))
  const [health, setHealth] = useState<{ ready: boolean; error: string | null; mock: boolean } | null>(null)

  useEffect(() => {
    signInFromLink().catch(() => {}).then(() => api('/me')).then((m) => setRole(m.role), () => setRole(null))
    const out = () => setRole(null)
    const nav = () => location.hash.slice(1) in PAGES && setPage(location.hash.slice(1) as Page)
    window.addEventListener('signed-out', out)
    window.addEventListener('hashchange', nav)
    return () => { window.removeEventListener('signed-out', out); window.removeEventListener('hashchange', nav) }
  }, [])
  useEffect(() => {
    let stop = false
    const poll = () => api('/health').then((h) => { if (!stop) { setHealth(h); if (!h.ready) setTimeout(poll, 1500) } }, () => !stop && setTimeout(poll, 3000))
    poll()
    return () => { stop = true }
  }, [])

  if (role === undefined) return null
  if (role !== 'admin') return <Login onIn={() => setRole('admin')} />
  const View = PAGES[page][1]
  return (
    <div className="shell">
      <aside>
        <a className="brand" href="#live"><img src="/icon.svg" alt="" width="26" height="26" />AR Vision Lab</a>
        <nav>{(Object.keys(PAGES) as Page[]).map((p) => <a key={p} href={'#' + p} aria-current={p === page ? 'page' : undefined}>{PAGES[p][0]}</a>)}</nav>
        <div className="foot">
          {health?.mock && <p className="flag bad">MOCK mode: results are not real AI</p>}
          {health?.error ? <p className="flag bad">SAM 3 did not load: {health.error}</p> : !health?.ready ? <p className="flag">SAM 3 is loading</p> : !health.mock && <p className="flag good">SAM 3 ready</p>}
          <button className="quiet" onClick={() => api('/logout', 'POST').then(() => setRole(null))}>Sign out</button>
        </div>
      </aside>
      <div className="page"><View /></div>
    </div>
  )
}

function Login({ onIn }: { onIn: () => void }) {
  const [token, setToken] = useState(''), [problem, setProblem] = useState('')
  return (
    <main className="login">
      <form onSubmit={(e) => { e.preventDefault(); api('/login', 'POST', { token }).then(onIn, (x) => setProblem(x.message)) }}>
        <h1>AR Vision Lab</h1>
        <label>Access token<input type="password" autoFocus value={token} onChange={(e) => setToken(e.target.value)} autoComplete="current-password" /></label>
        <p className="dim">Or open the key link once. On the DGX Spark: <code>scripts/lab.sh link</code></p>
        {problem && <p className="problem" role="alert">{problem}</p>}
        <button className="primary" disabled={!token}>Sign in</button>
        <p className="dim">Connecting a phone? Open <a href="/camera">the camera page</a> instead.</p>
      </form>
    </main>
  )
}
