/**
 * Keeps masks attached to moving things between two AI results.
 *
 * A result is always a little old: the camera has moved on since its frame was taken. The phone
 * keeps a tiny gray copy of each frame it sent. When a result arrives, each object's patch from
 * that copy is searched for in the current picture, and the mask is shifted by the difference.
 * Only a shift: size, rotation and shape are corrected by the next real result.
 */
export interface Thumb { w: number; h: number; data: Uint8Array }

export const THUMB_W = 96

export function toThumb(rgba: Uint8ClampedArray, w: number, h: number): Thumb {
  const data = new Uint8Array(w * h)
  for (let i = 0, j = 0; i < data.length; i++, j += 4) data[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8
  return { w, h, data }
}

/** Shift of the patch `box` (0..1) from `ref` to `cur`, in 0..1 units. Null when nothing matches. */
export function estimateShift(ref: Thumb, cur: Thumb, box: readonly number[], guess: [number, number] = [0, 0], radius = 7): [number, number] | null {
  if (ref.w !== cur.w || ref.h !== cur.h) return null
  const { w, h } = ref
  const x0 = Math.max(Math.floor(box[0] * w) - 1, 0), x1 = Math.min(Math.ceil(box[2] * w) + 1, w)
  const y0 = Math.max(Math.floor(box[1] * h) - 1, 0), y1 = Math.min(Math.ceil(box[3] * h) + 1, h)
  if (x1 - x0 < 3 || y1 - y0 < 3) return null
  const step = (x1 - x0) * (y1 - y0) > 900 ? 2 : 1
  const gx = Math.round(guess[0] * w), gy = Math.round(guess[1] * h)

  const cost = (dx: number, dy: number): number => {
    let sum = 0, n = 0
    for (let y = y0; y < y1; y += step) {
      const yy = y + dy
      if (yy < 0 || yy >= h) continue
      for (let x = x0; x < x1; x += step) {
        const xx = x + dx
        if (xx < 0 || xx >= w) continue
        sum += Math.abs(ref.data[y * w + x] - cur.data[yy * w + xx])
        n++
      }
    }
    const total = Math.ceil((x1 - x0) / step) * Math.ceil((y1 - y0) / step)
    return n < total * 0.35 ? Infinity : sum / n
  }

  let best = Infinity, bx = 0, by = 0
  for (let dy = gy - radius; dy <= gy + radius; dy++)
    for (let dx = gx - radius; dx <= gx + radius; dx++) {
      const c = cost(dx, dy) + 0.02 * (Math.abs(dx - gx) + Math.abs(dy - gy)) // calm on flat surfaces
      if (c < best) { best = c; bx = dx; by = dy }
    }
  if (best > 40) return null // the object is covered or gone: do not drag its mask along

  // Parabola through the neighbours: finer than one thumbnail pixel (about 13 camera pixels).
  const fine = (a: number, b: number, c: number) => {
    const d = a - 2 * b + c
    return isFinite(d) && d > 1e-6 ? Math.max(-0.5, Math.min(0.5, (a - c) / (2 * d))) : 0
  }
  const mid = cost(bx, by)
  return [(bx + fine(cost(bx - 1, by), mid, cost(bx + 1, by))) / w, (by + fine(cost(bx, by - 1), mid, cost(bx, by + 1))) / h]
}
