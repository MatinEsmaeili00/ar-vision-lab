// End-to-end test in a real browser against a running lab: dashboard login, pairing, phone page
// with a fake camera, real SAM 3, hide and reveal. Usage: see run.sh
import { chromium, devices } from 'playwright'
import { mkdirSync, writeFileSync } from 'node:fs'

const base = process.env.BASE ?? 'http://127.0.0.1:8090', token = process.env.TOKEN, out = process.env.OUT ?? '/out'
mkdirSync(out, { recursive: true })
const log = [], errors = []
const step = (name, ok, extra = '') => { log.push({ name, ok, extra }); console.log(ok ? 'PASS' : 'FAIL', name, extra) }
const watch = (page, who) => {
  page.on('pageerror', (e) => errors.push(`${who}: ${e.message}`))
  page.on('console', (m) => m.type() === 'error' && errors.push(`${who}: ${m.text()}`))
}
const camera = (file) => chromium.launch({ args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${file}`] })

const mac = await chromium.launch()
const desk = await (await mac.newContext({ viewport: { width: 1440, height: 1000 } })).newPage()
watch(desk, 'dashboard')
await desk.goto(base)
await desk.getByLabel('Access token').fill('wrong-token')
await desk.getByRole('button', { name: 'Sign in' }).click()
await desk.getByRole('alert').waitFor()
step('a wrong token is refused', true)
errors.length = 0 // the 401s above are expected
await desk.getByLabel('Access token').fill(token)
await desk.getByRole('button', { name: 'Sign in' }).click()
await desk.getByRole('button', { name: 'Connect phone' }).click()
const code = (await desk.locator('.code').innerText()).replace(/\s/g, '')
step('pairing code shown', code.length === 8)
await desk.screenshot({ path: `${out}/1-pairing.png` })

const phoneBrowser = await camera(process.env.CLIP ?? '/w/cup.mjpeg')
const phoneCtx = await phoneBrowser.newContext({ ...devices['iPhone 15 Pro'], permissions: ['camera'] })
const phone = await phoneCtx.newPage()
watch(phone, 'phone')
const sock = []
phone.on('websocket', (ws) => ws.on('framereceived', (f) => { try { const m = JSON.parse(f.payload); if (m.type === 'result') sock.push({ t: Date.now(), m }) } catch { /* binary */ } }))
await phone.goto(`${base}/camera#${code}`)
await phone.getByRole('button', { name: 'Start camera' }).click()
await phone.getByText('Connected', { exact: true }).waitFor({ timeout: 15000 })
step('phone paired and connected', true)
await phone.getByLabel('What to find').fill('cup')
await phone.getByRole('button', { name: 'Find' }).click()
const until = async (what, test, ms) => {
  const end = Date.now() + ms, from = Date.now()
  while (Date.now() < end) { const hit = sock.filter((s) => s.t >= from).find((s) => test(s.m)); if (hit) return hit; await phone.waitForTimeout(100) }
  return null
}
const seen = await until('cup', (m) => m.objects.some((o) => o.label === 'cup' && o.score > 0.5), 40000)
step('SAM 3 finds the cup', !!seen && !seen.m.mock, seen ? `score ${seen.m.objects[0].score}` : '')
const known = await until('identity', (m) => m.objects.some((o) => o.id), 15000)
const id = known?.m.objects.find((o) => o.id)?.id
step('the cup gets a lasting identity', !!id, id ?? '')
await phone.screenshot({ path: `${out}/2-phone.png` })
await desk.waitForTimeout(1200)
await desk.screenshot({ path: `${out}/3-dashboard.png` })
step('the Mac sees the same session live', (await desk.locator('.objects li').count()) > 0)

const hidden = await until('hidden', (m) => m.hidden.some((o) => o.id === id && o.state !== 'potentially_occluded'), 20000)
step('covering the cup is noticed', !!hidden, hidden ? hidden.m.hidden.find((o) => o.id === id).state : '')
if (hidden) { await phone.waitForTimeout(1200); await phone.screenshot({ path: `${out}/4-hidden.png` }); await desk.screenshot({ path: `${out}/5-dashboard-hidden.png` }) }
const back = await until('back', (m) => m.objects.some((o) => o.id === id && ['recovered', 'visible'].includes(o.state)), 20000)
step('the same cup is recognised again', !!back, back ? `state ${back.m.objects.find((o) => o.id === id).state}, SAM 3 track ${known.m.objects[0].track_id} -> ${back.m.objects.find((o) => o.id === id).track_id}` : '')
if (back) { await phone.waitForTimeout(600); await phone.screenshot({ path: `${out}/6-back.png` }) }

await phone.getByRole('button', { name: 'Options' }).click()
await phone.waitForTimeout(400)
await phone.screenshot({ path: `${out}/7-options.png` })
for (const p of ['memory', 'performance', 'settings', 'clips']) {
  await desk.goto(`${base}/#${p}`)
  await desk.waitForTimeout(1600)
  if (p === 'memory') { await desk.locator('.memory-list li').first().click({ timeout: 3000 }).catch(() => {}); await desk.waitForTimeout(900) }
  await desk.screenshot({ path: `${out}/8-${p}.png`, fullPage: true })
}
const stats = await phone.evaluate(async () => document.querySelector('.sheet .dim')?.textContent)
step('phone statistics', !!stats, stats ?? '')

// record -> ground truth -> comparison, all through the pages
await desk.goto(`${base}/#live`)
await desk.getByRole('button', { name: 'Record', exact: true }).click()
step('the phone says that it is being recorded', await phone.getByText('Recording', { exact: true }).waitFor({ timeout: 5000 }).then(() => true, () => false))
await phone.screenshot({ path: `${out}/9-recording.png` })
await desk.waitForTimeout(9000) // more than one round of the test clip: seen, covered, seen
await desk.getByRole('button', { name: 'Stop recording' }).click()
await phone.getByText('Recording', { exact: true }).waitFor({ state: 'hidden', timeout: 5000 })
await desk.goto(`${base}/#clips`)
const [clip] = await desk.evaluate(() => fetch('/api/clips').then((r) => r.json()))
step('the recording is kept as frames', clip?.frames > 30, `${clip?.frames} frames`)
await desk.getByRole('button', { name: 'Mark ground truth' }).click()
await desk.getByRole('button', { name: 'Add', exact: true }).click()
const area = await desk.locator('.stage').boundingBox() // only checks the drawing, the box itself is not used as truth
await desk.mouse.move(area.x + 0.2 * area.width, area.y + 0.3 * area.height)
await desk.mouse.down()
await desk.mouse.move(area.x + 0.8 * area.width, area.y + 0.7 * area.height, { steps: 5 })
await desk.mouse.up()
await desk.getByText('Saved', { exact: true }).waitFor({ timeout: 5000 })
step('a box can be drawn', (await desk.locator('.bbox').count()) === 1)
await desk.screenshot({ path: `${out}/10-ground-truth.png` })
await desk.goto(`${base}/#experiments`)
await desk.waitForTimeout(1500)
await desk.screenshot({ path: `${out}/11-experiments.png`, fullPage: true })
await desk.getByRole('button', { name: 'New comparison' }).click()
await desk.locator('.settings fieldset').first().locator('input[type=checkbox]').first().check()
for (const box of await desk.locator('.settings fieldset').nth(1).locator('label').all()) {
  const name = (await box.innerText()).trim()
  await box.locator('input').setChecked(/^SAM 3$|^SAM 3 alone$|combined/i.test(name) && !/contour/i.test(name))
}
await desk.screenshot({ path: `${out}/12-new-comparison.png` })
await desk.getByRole('button', { name: 'Run', exact: true }).click()
let run = null
for (let k = 0; k < 90 && run?.status !== 'done' && run?.status !== 'failed'; k++) {
  await desk.waitForTimeout(1000)
  run = await desk.evaluate(() => fetch('/api/experiments').then((r) => r.json()).then((x) => x.runs.find((r) => r.id.endsWith('clips'))))
}
step('a comparison on the recorded clip runs to the end', run?.status === 'done', `${run?.status} ${run?.error ?? ''}`)
await desk.reload()
await desk.waitForTimeout(1500)
await desk.locator('.memory-list li').filter({ hasText: run?.title ?? '' }).first().click({ timeout: 3000 }).catch(() => {})
await desk.waitForTimeout(800)
await desk.screenshot({ path: `${out}/13-comparison.png`, fullPage: true })

// the phone loses the network for a moment
await phoneCtx.setOffline(true)
await phone.waitForTimeout(300)
await phoneCtx.setOffline(false)
await phone.getByRole('button', { name: 'Options' }).click()
await phone.getByRole('button', { name: 'Stop' }).click()
await phone.getByRole('button', { name: 'Start camera' }).waitFor()
const live = await phone.evaluate(() => document.querySelector('video')?.srcObject?.getTracks().some((t) => t.readyState === 'live'))
step('Stop turns the camera off', !live)
step('no errors in the browser', !errors.length, errors.slice(0, 5).join(' | '))
const lat = sock.map((s) => s.m.timing.server).sort((a, b) => a - b)
const span = (sock.at(-1).t - sock[0].t) / 1000
writeFileSync(`${out}/result.json`, JSON.stringify({ log, results: sock.length, results_per_s: sock.length / span, server_ms_median: lat[lat.length >> 1] }, null, 1))
console.log(`${sock.length} results, ${(sock.length / span).toFixed(1)} per second, server median ${lat[lat.length >> 1]} ms`)
await Promise.all([mac.close(), phoneBrowser.close()])
process.exit(log.every((l) => l.ok) ? 0 : 1)
