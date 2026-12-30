# TODO

What is being worked on, in order. Updated with every push.
Legend: `[x]` done and checked on the DGX Spark · `[~]` in progress · `[ ]` not started

## Now
- [x] Key link: a phone or Mac opens one address and is in, no password
- [x] Spark side of the website, and the steps for the Mac: [docs/CLOUDFLARE_SETUP.md](docs/CLOUDFLARE_SETUP.md)
- [ ] **Claude on the Mac:** create the Cloudflare tunnel for vision.matin.cc and switch it on
- [ ] Try it on the real iPhone 18

## Phase 0 - Look before building
- [x] Read the whole research board (28 papers, 13 groups)
- [x] Inspect the DGX Spark: OS, GPU, CUDA, memory, disk, ports, containers
- [x] Inspect existing repos: sam3-claude, sam3-unity, active-contour-snakes-claude2, temporal-tracking-claude
- [x] Inspect external code and licences: facebookresearch/sam3, diff-feats-pose, SAM3_Tracking_Zoo
- [x] Choose the live tracking approach (streaming SAM 3 video session)

## Phase 1 - Phone camera + SAM 3
- [x] Docker image (ARM64, CUDA 13)
- [x] Convert the local `sam3.pt` for the streaming tracker, verify with real inference
- [x] SAM 3 streaming adapter with bounded memory, tap to select
- [x] Backend: sessions, pairing, auth, WebSocket frames, latest-frame queue
- [x] iPhone page: camera, overlay, prompt box, tap to select (checked in a phone-sized Chromium; not yet on a real iPhone)
- [x] Mac dashboard: live view of the phone session, webcam, video upload
- [x] Performance panel
- [x] End-to-end test with a real browser and a real model (`tests/e2e/run.sh`)

## Phase 2 - Persistent identity (the research question)
- [x] Feature extractors: diffusion, DINOv2, CLIP, SAM 3, color histogram
- [x] Object memory: short-term, long-term, contextual (SQLite + vectors)
- [x] Object state machine and identity recovery
- [x] Memory page
- [x] Compare objects part by part; one calibrated scale for all features
- [x] Benchmark 1: which feature recognises an object again
- [x] Benchmark 2: the whole pipeline around an occlusion, also 10 minutes later with a restarted tracker

## Phase 3 - Refinement and evaluation
- [x] Active contours: Kass, GAC, morphological GAC, Chan-Vese
- [x] Temporal: optical flow, Kalman, mask propagation
- [x] Recording, annotation, replay
- [x] Experiment runner, metrics, CSV/JSON export, results page
- [x] Contour settings measured: none improves SAM 3 on DAVIS
- [x] Browser test from recording to finished comparison; phone page in Safari's engine
- [x] Tests run on GitHub with every push
- [x] Long session: five minutes, constant speed and memory
- [ ] Record and annotate real clips with the phone: hands, shelves, two identical mugs

## Phase 4 - Later
- [ ] Give a recovered identity back to SAM 3's own memory
- [ ] Train a small projection on top of diffusion features ([diff-feats-pose](https://arxiv.org/abs/2403.18791) does this; untrained features are the weakest here)
- [ ] Amodal completion
- [ ] OCR + small product database
- [ ] Native iPhone app (ARKit, LiDAR depth) for real depth ordering

## Needs a decision from Matin
- [ ] Repo is private for now. Make it public?
