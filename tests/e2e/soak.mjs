// A long session: do speed and memory stay the same? SCRIPT=soak.mjs MINUTES=5 tests/e2e/run.sh
import { chromium, devices } from 'playwright'

const base = process.env.BASE, minutes = +(process.env.MINUTES ?? 5)
const mac = await chromium.launch(), desk = await mac.newPage()
await desk.goto(base)
await desk.getByLabel('Access token').fill(process.env.TOKEN)
await desk.getByRole('button', { name: 'Sign in' }).click()
await desk.getByRole('button', { name: 'Connect phone' }).click()
const code = (await desk.locator('.code').innerText()).replace(/\s/g, '')
const b = await chromium.launch({ args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', '--use-file-for-fake-video-capture=/w/cup.mjpeg'] })
const phone = await (await b.newContext({ ...devices['iPhone 15 Pro'], permissions: ['camera'] })).newPage()
let ms = [], ids = new Set(), total = 0, wrong = 0
phone.on('websocket', (ws) => ws.on('framereceived', (f) => { try { const m = JSON.parse(f.payload); if (m.type === 'result') { total++; ms.push(m.timing.server); for (const o of m.objects) if (o.id) ids.add(o.id) } if (m.type === 'error') wrong++ } catch {} }))
await phone.goto(`${base}/camera#${code}`)
await phone.getByRole('button', { name: 'Start camera' }).click()
await phone.getByText('Connected', { exact: true }).waitFor()
await phone.getByLabel('What to find').fill('cup')
await phone.getByRole('button', { name: 'Find' }).click()
const rows = []
for (let k = 0; k <= minutes * 3; k++) {
  await phone.waitForTimeout(k ? 20000 : 5000)
  const s = await desk.evaluate(() => fetch('/api/system').then((r) => r.json()))
  const sorted = ms.sort((x, y) => x - y), heap = await phone.evaluate(() => Math.round((performance.memory?.usedJSHeapSize ?? 0) / 1e6))
  rows.push({ s: k * 20, results: total, median_ms: sorted[sorted.length >> 1], p95_ms: sorted[Math.floor(sorted.length * 0.95)], model_mb: Math.round(s.torch_allocated / 1e6), server_mb: Math.round(s.process_memory / 1e6), page_mb: heap, identities: ids.size })
  console.log(JSON.stringify(rows.at(-1)))
  ms = []
}
const [first, last] = [rows[1], rows.at(-1)]
const ok = last.median_ms < first.median_ms * 1.3 && last.identities <= 2 && !wrong && last.model_mb < first.model_mb * 1.1 + 100 && last.server_mb < first.server_mb * 1.1 + 100
console.log(ok ? 'PASS' : 'FAIL', `long session: ${total} frames, ${wrong} errors, ${ids.size} identities for one cup`)
await Promise.all([mac.close(), b.close()])
process.exit(ok ? 0 : 1)
