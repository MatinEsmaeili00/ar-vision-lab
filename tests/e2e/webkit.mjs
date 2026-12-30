// The phone page in Safari's engine. WebKit on Linux has no fake camera, so a canvas plays the
// camera. The server runs in MOCK mode: this checks the page, not the AI.
import { devices, webkit } from 'playwright'

const base = process.env.BASE, out = process.env.OUT ?? '/out', errors = []
let failed = false
const step = (name, ok, extra = '') => { failed ||= !ok; console.log(ok ? 'PASS' : 'FAIL', name, extra) }
const browser = await webkit.launch()
const desk = await (await browser.newContext({ viewport: { width: 1280, height: 900 } })).newPage()
desk.on('pageerror', (e) => errors.push('dashboard: ' + e.message))
await desk.goto(base)
await desk.getByLabel('Access token').fill(process.env.TOKEN)
await desk.getByRole('button', { name: 'Sign in' }).click()
await desk.getByRole('button', { name: 'Connect phone' }).click()
const code = (await desk.locator('.code').innerText()).replace(/\s/g, '')

{
  const ctx = await browser.newContext({ ...devices['iPhone 15 Pro'] })
  await ctx.addInitScript(() => {
    const c = Object.assign(document.createElement('canvas'), { width: 720, height: 1280 }), g = c.getContext('2d')
    const draw = (t) => { g.fillStyle = '#345'; g.fillRect(0, 0, c.width, c.height); g.fillStyle = '#c84'; g.fillRect(200 + 80 * Math.sin(t / 700), 500, 240, 260); requestAnimationFrame(draw) }
    requestAnimationFrame(draw)
    if (!navigator.mediaDevices) Object.defineProperty(navigator, 'mediaDevices', { value: {} })
    navigator.mediaDevices.getUserMedia = async () => c.captureStream(30)
    Object.defineProperty(window, 'isSecureContext', { value: true })
  })
  const phone = await ctx.newPage()
  phone.on('pageerror', (e) => errors.push('phone: ' + e.message))
  phone.on('console', (m) => m.type() === 'error' && errors.push('phone: ' + m.text()))
  let results = 0
  phone.on('websocket', (ws) => ws.on('framereceived', (f) => { if (String(f.payload).includes('"result"')) results++ }))
  await phone.goto(`${base}/camera#${code}`)
  await phone.getByRole('button', { name: 'Start camera' }).click()
  await phone.getByText('Connected', { exact: true }).waitFor({ timeout: 10000 })
  step('WebKit: paired and connected', true)
  await phone.getByLabel('What to find').fill('cup')
  await phone.getByRole('button', { name: 'Find' }).click()
  await phone.waitForTimeout(3000)
  step('WebKit: frames are sent and results drawn', results > 5, `${results} results`)
  step('WebKit: mock output is labelled', await phone.getByText('MOCK, not real AI').isVisible())
  const painted = await phone.evaluate(() => { const c = document.querySelector('canvas'); return c.getContext('2d').getImageData(0, 0, c.width, c.height).data.some((v, i) => i % 4 === 3 && v) })
  step('WebKit: overlay is painted', painted)
  await phone.screenshot({ path: `${out}/webkit-portrait.png` })
  await phone.setViewportSize({ width: 852, height: 393 })
  await phone.getByRole('button', { name: 'Options' }).click()
  await phone.getByRole('switch', { name: 'Show a cube' }).click()
  await phone.waitForTimeout(500)
  await phone.screenshot({ path: `${out}/webkit-landscape.png` })
  const boxes = await phone.evaluate(() => [...document.querySelectorAll('.controls button, .controls input')].every((e) => { const b = e.getBoundingClientRect(); return b.left >= 0 && b.right <= innerWidth && b.bottom <= innerHeight && b.height >= 40 }))
  step('WebKit: every control is on the screen after turning', boxes)
}
{
  // The key link: a new phone opens one address and is in, without a code or a password.
  const ctx = await browser.newContext({ ...devices['iPhone 15 Pro'] }), phone = await ctx.newPage()
  phone.on('pageerror', (e) => errors.push('key link: ' + e.message))
  await phone.goto(`${base}/#key=${encodeURIComponent(process.env.TOKEN)}`)
  await phone.getByRole('button', { name: 'Start camera' }).waitFor({ timeout: 10000 })
  step('WebKit: the key link opens the camera page', phone.url().endsWith('/camera'), new URL(phone.url()).pathname)
  await phone.goto(base)
  await phone.getByRole('button', { name: 'Start camera' }).waitFor({ timeout: 10000 })
  step('WebKit: the plain address is enough from then on', true)
  const stranger = await (await browser.newContext({ ...devices['iPhone 15 Pro'] })).newPage()
  await stranger.goto(`${base}/#key=wrong`)
  step('WebKit: a wrong key does not get in', await stranger.getByLabel('Pairing code').waitFor({ timeout: 10000 }).then(() => true, () => false))
  await ctx.close()
}
await desk.waitForTimeout(500)
step('WebKit: dashboard shows the phone', (await desk.locator('.view canvas').count()) > 0)
await desk.screenshot({ path: `${out}/webkit-dashboard.png` })
step('WebKit: no errors', !errors.length, [...new Set(errors)].slice(0, 5).join(' | '))
await browser.close()
process.exit(failed ? 1 : 0)
