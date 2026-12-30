# AR Vision Lab

Point an iPhone at something, say what it is, and see it outlined live. Hide it, bring it back, and
the system tells you whether it is **the same object**. A Mac watches the same camera, and every
method can be measured on the same recorded pictures.

![Left to right: found, hidden, recognised again](docs/media/phone.jpg)

*Real output: SAM 3 on a DGX Spark, in a phone-sized browser with a test video as camera. Dashed
means expected, not seen.*

- **iPhone**: a web page in Safari. No app, no Unity.
- **DGX Spark**: runs all models locally. No picture goes to any other service.
- **Mac**: dashboard for live view, object memory, clips, experiments and performance.

This is a research prototype. What works and what is untested is listed honestly in
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md). **It has not been tried on a real iPhone yet.**

## The question

SAM 3 finds and tracks objects very well while it can see them. After something covered them, it can
return with a new number or on the wrong object. Can a separate long-term memory of how an object
*looks* repair that, and are features from a **diffusion model** the right thing to remember?

## What we measured

On 30 test videos (DAVIS 2017) with an inserted cover, all methods on the same SAM 3 masks:

![Identity after an occlusion, by method](docs/media/pipeline.svg)

- **The long-term memory works when the tracker has nothing left.** Ten minutes later, after a
  restart, it recognises **65 %** of the objects and gave none of 23 new objects an old identity.
- **After a short gap SAM 3 alone is already good** (87 % kept, 82 % with memory). There, memory
  repairs the opposite mistake: SAM 3 put an old identity on a *new* object in 39 % of the cases, with
  memory in 13 %.
- **Diffusion features were not the best memory.** Used as they come from the model, they are the
  weakest of the learned features and about 14 times slower than DINOv2. They may still add something
  to other features, or need a small trained layer. That stays an open question.
- **Best memory: color + CLIP + DINOv2 together**, compared part by part.
- **Active contours did not improve the masks of SAM 3**, with any of the settings we tried.

These are benchmark videos with an artificial cover, not your rooms. Tables, intervals and limits:
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

![Dashboard on the Mac](docs/media/dashboard.jpg)

## Start

On the DGX Spark:

```bash
scripts/setup.sh          # once: build, convert SAM 3, download models (7 GB)
scripts/lab.sh start
scripts/lab.sh link       # open this once on each device, then it stays signed in
```

Dashboard: <http://127.0.0.1:8090> on the Spark. The iPhone needs an https address, because Safari
only gives the camera to secure pages. For that the lab goes on `vision.matin.cc`:
[docs/CLOUDFLARE_SETUP.md](docs/CLOUDFLARE_SETUP.md) (not switched on yet).

Then open the link on the iPhone, press **Start camera**, type `cup`.

## How it works

```mermaid
flowchart LR
  A[iPhone camera] -->|newest frame| B[SAM 3<br>words to masks and tracks]
  B --> C[Active contour<br>optional]
  C --> D{Known object?}
  M[(Long-term memory<br>parts of each object:<br>color, CLIP, DINOv2,<br>diffusion)] <--> D
  D -->|outline, name, state| A
  D --> E[Mac dashboard]
```

- The phone's own picture never waits for the AI. Outlines follow the object between two results.
- Memory learns only from clear views and never while something is covering the object.
- After an occlusion the object has to match in several frames and lead clearly over the second
  best. Otherwise the answer is "not sure".

More: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Documentation

| Page | What is in it |
|---|---|
| [TODO.md](TODO.md) | what is being worked on, updated with every push |
| [RESEARCH_NOTES.md](RESEARCH_NOTES.md) | the idea, all 28 papers of the board, every technique and where it is in the code |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | benchmarks, results, how to repeat them, own clips |
| [docs/RESOURCES.md](docs/RESOURCES.md) | models, data, code and their licences |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the parts work together |
| [docs/CLOUDFLARE_SETUP.md](docs/CLOUDFLARE_SETUP.md) | put the lab on vision.matin.cc, step by step |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | install, iPhone connection, security, problems |
| [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) | tested, built, planned |
| [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) | order, choices and next steps |

## Tests

```bash
scripts/lab.sh test                    # backend
cd frontend && npx vitest run          # web pages
tests/e2e/run.sh                       # real browser, fake camera, real SAM 3
SEGMENTER=mock SCRIPT=webkit.mjs tests/e2e/run.sh    # Safari's engine, no GPU
SCRIPT=soak.mjs tests/e2e/run.sh       # five minutes: speed and memory stay the same?
```

## Folders

```
backend/arvl/     segmentation, contours, tracking, features, memory, reidentification,
                  evaluation, api, monitoring
frontend/src/     camera (phone), dashboard (Mac), lib (drawing, streaming, following)
research/results/ every published number, with its manifest
scripts/          setup, start and stop, model conversion, benchmarks
infrastructure/   Docker image
data/, models/    yours, never committed
```

## Licence

No licence has been chosen for this repository yet. The models and data have their own terms, some
for research only: [docs/RESOURCES.md](docs/RESOURCES.md).
