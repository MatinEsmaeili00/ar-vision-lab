export type Box = [number, number, number, number]

export type State =
  | 'new'
  | 'visible' | 'partially_occluded' | 'potentially_occluded' | 'fully_occluded' | 'out_of_view'
  | 'reappearance_candidate' | 'recovered' | 'lost' | 'identity_uncertain'

export interface Seen {
  track_id: number
  color: number
  label: string
  score: number
  source: 'sam3' | 'flow' | 'mock'
  box: Box
  mask: number[][]
  refined: number[][] | null
  contour: { method: string; changed: boolean; ms?: number; iou_with_raw?: number; area_change?: number; edge_before?: number; edge_after?: number; error?: string; rejected?: boolean } | null
  id: string | null
  name: string | null
  state: State
  reason?: string
  similarity?: number | null
  recoveries?: number
  candidates?: { id: string; score: number }[]
}

export interface Hidden {
  id: string
  color: number
  name: string
  state: State
  reason?: string
  missing_s: number
  recoveries: number
  predicted_box: Box | null
}

export interface Timing {
  total: number
  server: number
  queue: number
  decode: number
  segmentation?: number
  contour?: number
  identity?: number
  flow?: number
  features?: Record<string, number>
}

export interface Result {
  type: 'result'
  frame_id: number
  capture_ts: number
  session: string
  mock: boolean
  source: 'sam3' | 'flow'
  size: [number, number]
  objects: Seen[]
  hidden: Hidden[]
  timing: Timing
}

export type Extractor = 'diffusion' | 'dinov2' | 'clip' | 'sam3' | 'color_hist'
export type ContourMethod = 'none' | 'kass' | 'gac' | 'morph_gac' | 'chan_vese'

export interface Config {
  prompts: string[]
  detect_threshold: number
  new_object_threshold: number
  max_objects: number
  sam_every_n: number
  occlusion_mode: boolean
  contour: {
    method: ContourMethod; iterations: number; elasticity: number; rigidity: number; smoothing: number
    edge_attraction: number; balloon: number; region_inside: number; region_outside: number
    convergence: number; max_shift: number; temporal: boolean
  }
  features: {
    primary: Extractor | 'combined'; combine: Extractor[]; compare: Extractor[]; crop_size: number; context: number; mask_background: boolean
    readout: 'parts' | 'mean'; diffusion_timestep: number; diffusion_layers: number[]; diffusion_ensemble: number; seed: number
  }
  memory: { auto_remember: boolean; frozen: boolean; max_objects: number; max_references: number; min_quality: number; refresh_s: number; min_novelty: number }
  recovery: {
    enabled: boolean; threshold: number; margin: number; doubt: number; votes: number; vote_window: number
    spatial_weight: number; confirm_frames: number; lost_after_s: number; partial_ratio: number
  }
}

export interface SessionInfo {
  id: string
  name: string
  source: 'phone' | 'webcam' | 'replay'
  camera_connected: boolean
  viewers: number
  frames: number
  dropped: number
  queue: number
  received_fps: number
  inference_fps: number
  ms: Record<string, number | null>
  feature_ms: Record<string, number>
  client: { rtt?: number; latency?: number; camera_fps?: number; sent_fps?: number; display_fps?: number }
  recording: boolean
  error: string | null
  config: Config
}

export interface MemoryObject {
  id: string
  name: string
  label: string
  created: number
  last_seen: number
  observations: number
  n_refs: number
  last_box: Box | null
  representations: string[]
  now: { state: State; reason: string; track_id: number | null; similarity: number | null; switches: number; session: string } | null
}

export interface MemoryDetail extends MemoryObject {
  references: { id: string; ts: number; quality: number; source: string }[]
  events: { id: number; ts: number; type: string; session: string; data: Record<string, any> }[]
  relations: { with: string; seen: number }[]
}

export interface Clip {
  id: string
  name: string
  created: number
  source: string
  kind: 'image' | 'video' | 'recording'
  frames: number
  prompts?: string[]
  annotated: boolean
}
