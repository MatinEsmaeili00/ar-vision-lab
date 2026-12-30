# How it works

```mermaid
flowchart LR
  subgraph iPhone
    cam[Camera] --> video[Video on screen]
    cam -->|small JPEGs| send[Sender]
    follow[Mask follows the object] --> video
  end
  subgraph Spark["DGX Spark"]
    slot[Newest frame only] --> sam[SAM 3]
    sam --> edge[Active contour, optional]
    edge --> id[Identity]
    id <--> mem[(Object memory)]
    feat[Diffusion, DINOv2, CLIP] --> id
  end
  subgraph Mac
    dash[Dashboard]
  end
  send -->|WebSocket| slot
  id -->|outlines, names, states| follow
  id -->|same frame and result| dash
  dash -->|words, settings| sam
```

## The camera never waits

The picture on the phone is a normal video element. The AI runs beside it:

- At most two frames are on the way: one being computed, one ready. More would only add delay.
- The server keeps one waiting frame. A newer one replaces it, so it never works on old pictures.
- Every frame carries an ID and its capture time. A result is matched to the frame it came from.
- Results are outlines (points), not images: a few kilobytes, sharp at any screen size.
- Between two results the phone shifts each outline to where the object is now. It compares a
  96-pixel gray copy of the analysed frame with the current picture. If the object is covered, the
  outline disappears instead of floating.
- Results older than 2.5 s are not drawn.

The Mac shows the analysed frame with its own result, so mask and picture always belong together.

## One frame on the Spark

| Step | File | Notes |
|---|---|---|
| Decode | `live.py` | JPEG to RGB |
| Segment and track | `segmentation/sam3.py` | Image encoder compiled, input 672 px, bfloat16 |
| Or carry on | `tracking/motion.py` | Only when SAM 3 runs on every n-th frame |
| Refine edges | `contours/refine.py` | Off by default; one thread per object |
| Identity | `reidentification/identity.py` | Features are computed only when needed: for new things and for new views |
| Send | `pipeline.py` | Outlines, states, timing |

`VisionPipeline` in `pipeline.py` is used by the live view, by replay and by the experiments. What is
measured is what runs.

## Two kinds of identity

| | Track number | Object ID (`OBJ-…`) |
|---|---|---|
| Comes from | SAM 3 | object memory |
| Lives | while the tracker follows it | until you forget it, also after a restart |
| After an occlusion | may change or be wrong | given back only when the looks match |

```mermaid
stateDiagram-v2
  new --> visible: remembered
  visible --> partially_occluded: part is covered
  partially_occluded --> visible
  visible --> potentially_occluded: no detection
  potentially_occluded --> visible
  potentially_occluded --> fully_occluded: 3 frames without it
  potentially_occluded --> out_of_view: left through the edge
  fully_occluded --> recovered: looks match
  out_of_view --> recovered: looks match
  fully_occluded --> lost: 2 minutes
  recovered --> visible
  new --> identity_uncertain: two stored objects fit
  identity_uncertain --> recovered: one leads
```

## Object memory

SQLite with one file for everything. Per object: name, kind, times, up to 12 views (small picture,
mask, quality) and, per view and feature, 64 cells of the object. Two views are compared cell by cell:
every cell looks for its best partner, and the similarity is the mean. Each set of cells has a version made from the model,
its revision and all settings that change the numbers; only equal versions are compared. When there
are too many views, the most redundant one goes.

Similarities of different features are not comparable, so each one is turned into standard deviations
from its own border between "same" and "other object". Border and spread are measured on the DAVIS
training videos and stored in `features/calibration.json`. By default color, CLIP and DINOv2 are
averaged on that scale. After a change of a model or a readout, run `scripts/evaluate.sh reid --apply`.

Export and import (dashboard) use a zip file with JSON, pictures and features.

## Processes

One container, one Python process. All GPU work of live sessions runs in one thread, in order, so
two phones share the GPU fairly. Contours use CPU threads. Experiments run in their own thread and
slow live sessions down while they run.

## Mock mode

`ARVL_SEGMENTER=mock` replaces SAM 3 by moving shapes, for work on the web pages without a GPU. Every
result is flagged, both pages show "MOCK", and experiments refuse to start.

## The messages

Camera to server, binary: `"ARV1"`, frame number (uint32), capture time in ms (float64), JPEG.
Everything else is JSON. The full list of addresses is in the server's code, `api/app.py`; the shape
of a result is `Result` in `frontend/src/lib/types.ts`.
