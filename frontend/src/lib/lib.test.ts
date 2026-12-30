import { describe, expect, it } from 'vitest'
import { packFrame, unpackFrame } from './api'
import { fit, hit } from './draw'
import { estimateShift, type Thumb } from './follow'
import type { Result } from './types'

const picture = (dx: number, dy: number): Thumb => {
  const w = 96, h = 54, data = new Uint8Array(w * h).fill(90)
  for (let y = 0; y < 16; y++) for (let x = 0; x < 20; x++) data[(18 + y + dy) * w + 30 + x + dx] = 40 + ((x * 37 + y * 91) % 180)
  return { w, h, data }
}

describe('follow', () => {
  const box = [30 / 96, 18 / 54, 50 / 96, 34 / 54]
  it('finds how far an object moved', () => {
    const s = estimateShift(picture(0, 0), picture(5, -3), box)!
    expect(s[0] * 96).toBeCloseTo(5, 0)
    expect(s[1] * 54).toBeCloseTo(-3, 0)
  })
  it('stays still on a still picture', () => {
    const s = estimateShift(picture(0, 0), picture(0, 0), box)!
    expect(Math.abs(s[0] * 96)).toBeLessThan(0.51)
  })
  it('lets go when the object is covered', () => {
    const covered = picture(0, 0)
    covered.data.fill(255)
    expect(estimateShift(picture(0, 0), covered, box)).toBeNull()
  })
})

describe('frames', () => {
  it('round-trips id and time', () => {
    const { id, ts, jpeg } = unpackFrame(packFrame(4000000000, 1234.5, new Uint8Array([255, 216, 1]).buffer))
    expect([id, ts, jpeg.size]).toEqual([4000000000, 1234.5, 3])
  })
})

describe('drawing', () => {
  it('covers a portrait screen with a landscape frame', () => {
    const v = fit(400, 800, 1600, 900, true)
    expect(v.h).toBeCloseTo(800)
    expect(v.x).toBeLessThan(0)
  })
  it('does not hit the hole of a ring', () => {
    const square = (a: number, b: number) => [a, a, b, a, b, b, a, b]
    const o = { box: [0.1, 0.1, 0.9, 0.9], mask: [square(1000, 9000), square(4000, 6000)] }
    const r = { objects: [o] } as unknown as Result
    expect(hit(r, 0.2, 0.2)).toBe(o)
    expect(hit(r, 0.5, 0.5)).toBeNull()
  })
})
