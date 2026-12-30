export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message)
  }
}

export async function api<T = any>(path: string, method = 'GET', body?: unknown): Promise<T> {
  const form = body instanceof FormData
  const r = await fetch('/api' + path, {
    method,
    headers: body && !form ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? (form ? body : JSON.stringify(body)) : undefined,
  })
  if (!r.ok) {
    let text = `The server answered ${r.status}.`
    try {
      const d = (await r.json()).detail
      text = typeof d === 'string' ? d : (d?.[0]?.msg ?? text)
    } catch { /* not JSON */ }
    if (r.status === 401 && path !== '/login' && path !== '/redeem') window.dispatchEvent(new Event('signed-out'))
    throw new ApiError(r.status, text)
  }
  return r.json()
}

/** The key link: `https://.../#key=<access token>` signs this device in, then the key leaves the address bar.
 *  It sits behind "#", so it never reaches a server log. */
export async function signInFromLink(): Promise<void> {
  const key = /^#key=(.+)$/.exec(location.hash)?.[1]
  if (!key) return
  history.replaceState(null, '', location.pathname)
  await api('/login', 'POST', { token: decodeURIComponent(key) })
}

export const socketUrl = (path: string) => `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${path}`

const HEADER = 16

/** 4 bytes "ARV1", uint32 frame id, float64 capture time in ms, then the JPEG. */
export function packFrame(id: number, ts: number, jpeg: ArrayBuffer): ArrayBuffer {
  const out = new Uint8Array(HEADER + jpeg.byteLength)
  const v = new DataView(out.buffer)
  out.set([0x41, 0x52, 0x56, 0x31])
  v.setUint32(4, id, true)
  v.setFloat64(8, ts, true)
  out.set(new Uint8Array(jpeg), HEADER)
  return out.buffer
}

export function unpackFrame(data: ArrayBuffer): { id: number; ts: number; jpeg: Blob } {
  const v = new DataView(data)
  return { id: v.getUint32(4, true), ts: v.getFloat64(8, true), jpeg: new Blob([new Uint8Array(data, HEADER)], { type: 'image/jpeg' }) }
}
