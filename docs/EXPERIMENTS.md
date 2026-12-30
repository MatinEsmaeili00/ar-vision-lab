# Experiments

Which feature should a long-term object memory use, and does the memory help? Two benchmarks on public
videos with exact masks, one ablation, two settings chosen by measurement, and a tool to repeat the
comparison on your own clips.

**In short**

| Question | Answer |
|---|---|
| Does long-term memory help? | Yes, when the tracker has lost everything: 65 % recognised after ten minutes and a restart, no new object mistaken (0 of 23). After a short gap it does not keep more identities than SAM 3, but it makes far fewer false ones (13 % instead of 39 %) |
| Are diffusion features the right memory? | Not as they are. They were the weakest learned feature in both benchmarks |
| What works best? | Color + CLIP + DINOv2, compared part by part |
| Do active contours improve SAM 3 masks? | No |

All of this is on DAVIS videos with an artificial cover. Whether it holds for real hands, shelves and
rooms has to be tested with clips from the phone.

## How to run them

Get DAVIS 2017 (trainval, 480p, 800 MB) from
[davischallenge.org](https://davischallenge.org/davis2017/code.html), together with the semantics
file, and unpack it to `data/datasets/DAVIS`. Then:

```bash
scripts/evaluate.sh reid                    # benchmark 1, about 7 minutes
scripts/evaluate.sh reid --apply            # and use its calibration in the app
scripts/evaluate.sh ablation                # how to read the features out
scripts/evaluate.sh sequences               # benchmark 2; the first time SAM 3 runs on all videos
scripts/evaluate.sh sequences --methods contours    # only the mask edges
```

Figures and tables come from the newest finished runs:

```bash
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/repo -w /repo \
  ar-vision-lab:latest python scripts/plot_results.py
```

Every run makes a folder in `research/results/` with `manifest.json` (settings, model revisions,
code version, package versions, hardware, sequences, seeds), `result.json` and CSV tables. The
dashboard shows them under **Experiments**.

### With your own clips

1. **Live**: connect the phone, press **Record**, do the experiment, stop.
2. **Clips**: choose **Mark ground truth**. Add each object, draw its box on a few frames before and
   after the occlusion, and mark when it is hidden.
3. **Experiments**: **New comparison**, choose clips and methods.

Boxes give identity scores. Mask scores (IoU, Dice, boundary) need exact masks, so they are only
reported for DAVIS. Without ground truth only the speed is reported.

## Benchmark 1: recognising an object again

No tracker, only features, with the exact DAVIS masks.

- **Stored views**: 2 from the first 40 % of each video.
- **Questions**: 2 later views (last 40 %), each fully visible, 30 % covered, 60 % covered, and in
  another light (brightness curve and light color changed).
- **Choices**: all objects of the same category in the split. 356 questions, 188 of them about people, who
  each have 24 others to be confused with. The smallest choice is between 2 objects.
- **Right first**: the right object has the highest similarity.
- **AUROC, known or new**: how well the similarity separates an object that is in memory from one
  that is not. 0.5 is guessing. The "new" case is the same view with its own object removed, so its
  score is the best *look-alike*. That is a hard version of the question.

Everything that is tuned (centers, thresholds, which features to combine) comes from the 60 training
videos. The 30 validation videos are only used for the numbers below.

## Benchmark 2: the whole pipeline

40 short sequences from the validation videos, made of *before* (15 frames), *gap* (24 frames,
completely covered) and *after* (up to 14 frames), at 8 frames per second.

- **Return** (30): the video keeps running behind the cover, so objects have moved.
- **Replaced** (10): after the gap a different video of the same category starts. Every object is
  new. Giving out an old identity is a *false recovery*.

Both kinds exist a second time as **10 minutes later**: the same pictures, but ten minutes pass in
the gap and the tracker has restarted, so every track number is new. This is what happens when you
come back to an object, or open a new session. Only the long-term memory can know the object then. A
tracker alone keeps nothing here by definition; the row is shown as a reminder, not as a result. Only
the time and the track numbers change: the masks are those of the run without a restart, so a real
restart could find a few objects less.

SAM 3 runs once per sequence with the category names as words. Its output is stored, and all methods
work on the same masks through the same code as the phone.

| Number | Meaning |
|---|---|
| Kept | the object has the same identity after the gap as before |
| Wrong identity | it got the identity of another object |
| New taken for old | a new object got an old identity ("replaced" sequences) |
| Undecided | the system says it is not sure |
| Delay | time from the first mask after the gap to the right identity |
| Frames named | share of frames in which the object has a decided identity. The app shows "new" until it is sure |
| IDF1, ID switches | identity over the whole sequence. IDF1 counts a frame without a decided identity as wrong |
| IoU, Dice, boundary F | mask against the exact mask, for objects that were found |
| Extra jitter | how much the outline changes from frame to frame, minus the change of the true outline |

Intervals are 95 % bootstrap intervals over whole videos.

## Results

### 1. Which feature recognises an object again?

![Right object ranked first, by feature and condition](media/features.svg)

<!-- table: features -->
| Feature | All | Visible | 30 % covered | 60 % covered | Other light | AUROC known/new | ms per view | minus diffusion |
|---|---|---|---|---|---|---|---|---|
| CLIP | 0.91 (0.84–0.99) | 0.92 | 0.91 | 0.91 | 0.91 | 0.78 | 8 | +0.19 (+0.11 to +0.27) |
| Color + CLIP + DINOv2 | 0.91 (0.86–0.97) | 0.92 | 0.94 | 0.92 | 0.87 | 0.82 | 15 | +0.19 (+0.11 to +0.27) |
| All four | 0.88 (0.82–0.95) | 0.89 | 0.91 | 0.84 | 0.88 | 0.81 | 117 | +0.15 (+0.10 to +0.21) |
| SAM 3 | 0.85 (0.77–0.93) | 0.88 | 0.84 | 0.81 | 0.87 | 0.79 | 85 | +0.12 (+0.04 to +0.21) |
| DINOv2 | 0.83 (0.74–0.92) | 0.85 | 0.82 | 0.80 | 0.85 | 0.74 | 7 | +0.11 (+0.03 to +0.19) |
| Diffusion + DINOv2 | 0.81 (0.73–0.90) | 0.84 | 0.81 | 0.74 | 0.85 | 0.74 | 108 | +0.09 (+0.04 to +0.12) |
| Color | 0.73 (0.65–0.80) | 0.89 | 0.89 | 0.80 | 0.34 | 0.69 | 0.3 | +0.00 (-0.12 to +0.11) |
| Diffusion | 0.72 (0.63–0.82) | 0.82 | 0.72 | 0.60 | 0.76 | 0.66 | 101 | – |

Run: [`20261230-071954-reid`](../research/results/20261230-071954-reid/)
<!-- end -->

- **CLIP is the best single feature**, and the most even one: 91 % under every condition.
- **Diffusion is the weakest learned feature.** Every other learned feature beats it by 11 to 19
  points, and those intervals do not contain 0. It loses most when the object is 60 % covered, the very
  case it was meant for. It costs about 13 times as much time as CLIP and 14 times as DINOv2.
- **Color is surprisingly strong and breaks completely in another light** (34 %).
- **The combination is as good as CLIP at ranking, and better at the harder question** of whether the
  object is known at all (AUROC 0.82 instead of 0.78). It was chosen on the training videos. Adding diffusion as a fourth feature made it slower, not better.
- Every object of the same category is a possible answer here; people are the largest group. Two mugs on a desk are
  an easier or a harder question, depending on the mugs.

These are features *without training*. Paper 1 of the research board trains a small layer on top of
diffusion features. So the result says: straight from the model they are not a good identity memory.
It does not say that diffusion models lack the information.

A first version of this benchmark averaged each feature over the object and used the usual diffusion
settings. Its validation result (diffusion 50 %, others 79 to 84 %) was the reason to look at the readout,
which was then done on the training videos only (next section).

### 2. How the features are read out

<!-- table: readout -->
| Feature | Visible: average | Visible: parts | 60 % covered: average | 60 % covered: parts | Other light: average | Other light: parts |
|---|---|---|---|---|---|---|
| diffusion t=1 block=0 | 0.43 | 0.44 | 0.20 | 0.22 | 0.40 | 0.42 |
| diffusion t=1 block=1 | 0.70 | 0.76 | 0.38 | 0.47 | 0.68 | 0.76 |
| diffusion t=1 block=2 | 0.77 | 0.87 | 0.46 | 0.57 | 0.60 | 0.78 |
| diffusion t=101 block=0 | 0.45 | 0.48 | 0.22 | 0.22 | 0.48 | 0.51 |
| diffusion t=101 block=1 | 0.71 | 0.74 | 0.38 | 0.51 | 0.65 | 0.74 |
| diffusion t=101 block=2 | 0.76 | 0.85 | 0.47 | 0.54 | 0.60 | 0.79 |
| diffusion t=261 block=0 | 0.47 | 0.53 | 0.22 | 0.23 | 0.47 | 0.49 |
| diffusion t=261 block=1 | 0.60 | 0.70 | 0.39 | 0.51 | 0.59 | 0.70 |
| diffusion t=261 block=2 | 0.74 | 0.80 | 0.44 | 0.56 | 0.59 | 0.75 |
| dinov2 | 0.85 | 0.90 | 0.67 | 0.78 | 0.84 | 0.89 |
| clip | 0.89 | 0.92 | 0.59 | 0.77 | 0.86 | 0.91 |

Run: [`20261230-073512-ablation-settings`](../research/results/20261230-073512-ablation-settings/)
<!-- end -->

Share of questions with the right object first, on the 60 training videos.

- **"Parts" beats "average" for every feature.** Averaging a feature map over the object hides much of
  what it knows. With parts, every cell of the object looks for its best partner in the stored view, so
  a covered half does not spoil the rest.
- **Diffusion depends most on the settings.** The usual ones (t = 261, block 1, average) reach 60 %;
  almost no noise, a later block and parts reach 87 %. The app uses the best ones, so the comparison
  above shows diffusion at its best among these settings.
- **Combinations** ([`ablation-combined`](../research/results/20261230-073813-ablation-combined/)): color +
  DINOv2 + CLIP is the most even one (95 / 89 / 92 %). Color + diffusion falls to 60 % in other light,
  color + CLIP only to 88 %.
- **The background is a trap** ([`ablation-background`](../research/results/20261230-074041-ablation-background/)).
  Leaving it in the picture lifts CLIP from 92 to 97 %. But in a video the background stays the same, so
  this recognises the place and not the object. The app blanks the background out, because objects get
  carried around.

### 3. The whole pipeline

![Identity after an occlusion, by method](media/pipeline.svg)

<!-- table: pipeline -->
| Method | Kept | Wrong identity | New identity | Undecided | New taken for old | Kept, 10 min + restart | New taken for old, 10 min | Frames named | IDF1 | ID switches |
|---|---|---|---|---|---|---|---|---|---|---|
| SAM 3 | 0.87 (0.76–0.98) | 0.04 | 0.09 | 0.00 | 0.39 (0.20–0.60) | by definition 0 | by definition 0 | 0.93 | 0.93 | 11 |
| Color | 0.78 (0.66–0.92) | 0.04 | 0.18 | 0.00 | 0.13 (0.00–0.26) | 0.49 (0.33–0.68) | 0 of 23 | 0.83 | 0.87 | 18 |
| CLIP | 0.76 (0.66–0.88) | 0.04 | 0.20 | 0.00 | 0.13 (0.00–0.25) | 0.49 (0.36–0.64) | 0 of 23 | 0.82 | 0.85 | 19 |
| DINOv2 | 0.75 (0.62–0.87) | 0.02 | 0.24 | 0.00 | 0.13 (0.00–0.25) | 0.44 (0.32–0.58) | 0 of 23 | 0.82 | 0.83 | 21 |
| Diffusion | 0.60 (0.44–0.75) | 0.02 | 0.38 | 0.00 | 0.17 (0.05–0.32) | 0.38 (0.27–0.51) | 0.09 (0.00–0.23) | 0.81 | 0.77 | 29 |
| Diffusion + DINOv2 | 0.71 (0.56–0.85) | 0.02 | 0.25 | 0.02 | 0.17 (0.05–0.32) | 0.51 (0.38–0.64) | 0.09 (0.00–0.23) | 0.82 | 0.83 | 21 |
| Color + CLIP + DINOv2 | 0.82 (0.71–0.93) | 0.04 | 0.15 | 0.00 | 0.13 (0.00–0.26) | 0.65 (0.53–0.78) | 0 of 23 | 0.83 | 0.87 | 16 |

Run: [`20261230-065453-sequences`](../research/results/20261230-065453-sequences/)
<!-- end -->

<!-- table: paired -->
| Difference | Kept, 3 s | New taken for old, 3 s | Kept, 10 min + restart | New taken for old, 10 min |
|---|---|---|---|---|
| Color + CLIP + DINOv2 minus SAM 3 | -0.05 (-0.12 to +0.00) | -0.26 (-0.48 to -0.09) | +0.65 (+0.53 to +0.78) | the same |
| Color + CLIP + DINOv2 minus Diffusion | +0.22 (+0.08 to +0.38) | -0.04 (-0.20 to +0.10) | +0.27 (+0.16 to +0.39) | -0.09 (-0.23 to +0.00) |
| Color + CLIP + DINOv2 minus CLIP | +0.05 (+0.00 to +0.11) | +0.00 (-0.12 to +0.14) | +0.16 (+0.08 to +0.26) | the same |
| Color + CLIP + DINOv2 minus Color | +0.04 (-0.06 to +0.11) | the same | +0.16 (-0.02 to +0.32) | the same |
| Diffusion + DINOv2 minus DINOv2 | -0.04 (-0.11 to +0.04) | +0.04 (+0.00 to +0.15) | +0.07 (-0.04 to +0.18) | +0.09 (+0.00 to +0.23) |
| Diffusion minus DINOv2 | -0.15 (-0.27 to -0.04) | +0.04 (+0.00 to +0.15) | -0.05 (-0.18 to +0.06) | +0.09 (+0.00 to +0.23) |

Run: [`20261230-065453-sequences`](../research/results/20261230-065453-sequences/)
<!-- end -->

The first table row is SAM 3 alone. In the second table a difference is only clear when its interval
does not contain 0.

**Short gap, same session.** The tracker of SAM 3 is strong: it keeps 87 % of the identities by
itself. Memory does not improve that number. It costs a few correct tracks (82 % with the combined
memory; the difference is within the uncertainty). What memory repairs is the opposite mistake: after
the scene changed behind the cover, SAM 3 continued an old track on a *new* object in 39 % of the
cases, with memory in 13 %.

**Ten minutes later, new session.** Here only memory can help. The combined memory recognises 65 % of
the objects, and gave none of 23 new objects an old identity. (0 of 23 still allows a true rate of up
to about 13 %.) Single features recognise 38 to 49 %.

**Diffusion.** As the only feature it is the weakest memory after a short gap, clearly behind DINOv2,
and it needs about 14 times as long. Added to DINOv2 it recognises more objects later (51 % instead of
44 %), which fits "A Tale of Two Features", but it also takes 2 of 23 new objects for old ones, and
neither difference is certain with this amount of data.

**IDF1** is lower with memory, for two reasons. Memory rejects a few tracks that were right (16 ID
switches instead of 11). And IDF1 counts frames in which the app still says "new" as wrong, while
memory names an object only after several agreeing frames: 83 % of the frames have a name, with SAM 3
alone 93 %.

**One thing to know about these numbers.** An earlier version of this benchmark, with trust = 1.0, had
been looked at on the validation videos before the trust value was tuned on the training videos. The
tuning did not use the validation videos, but the wish to tune came from them.

### 4. Trust in the tracker

SAM 3 often continues a track after the gap by itself, sometimes on the wrong object. Memory checks
such a track. "Trust" is how far below the border (in standard deviations) the looks must fall before
the track is rejected. Measured on the training videos only:

<!-- table: doubt -->
| Trust | Kept | Wrong identity | New taken for old | IDF1 |
|---|---|---|---|---|
| SAM 3 alone | 0.87 (0.79–0.94) | 0.02 | 0.39 (0.26–0.54) | 0.928 |
| 0.0 | 0.73 (0.62–0.82) | 0.02 | 0.11 (0.04–0.19) | 0.805 |
| 0.5 | 0.79 (0.69–0.88) | 0.02 | 0.12 (0.05–0.22) | 0.842 |
| 1.0 | 0.82 (0.73–0.90) | 0.02 | 0.18 (0.08–0.29) | 0.852 |
| 1.5 | 0.83 (0.74–0.91) | 0.02 | 0.23 (0.12–0.36) | 0.856 |
| 2.0 | 0.85 (0.76–0.92) | 0.02 | 0.28 (0.17–0.42) | 0.860 |
| 2.5 | 0.85 (0.76–0.92) | 0.02 | 0.37 (0.25–0.53) | 0.864 |
| 3.0 | 0.87 (0.79–0.94) | 0.02 | 0.39 (0.26–0.55) | 0.872 |
| 4.0 | 0.87 (0.79–0.94) | 0.02 | 0.39 (0.26–0.54) | 0.872 |
<!-- end -->

The value was chosen by a rule fixed before these numbers existed: the highest average of "kept" and
"new object not taken for an old one". That is 0.5. The curve is flat between 0.5 and 1.0. Set it
higher in **Settings** when wrong rejections bother you more than wrong matches.

### 5. Do active contours improve the masks of SAM 3?

No. First, the settings were searched on 59 training videos (242 masks,
[`contour-settings`](../research/results/20261230-063515-contour-settings/)): working size, number of
steps, how far the edge may move, stiffness and smoothing. Gentle settings were best everywhere. With
those (3 steps, working size 512, the edge moves at most 1 % of the object size), on the validation
videos:

<!-- table: contours -->
| Method | IoU | Dice | Boundary F | Extra jitter | ms per frame |
|---|---|---|---|---|---|
| SAM 3 alone | 0.891 (0.868–0.910) | 0.940 | 0.937 | -0.005 | 0.0 |
| Kass | 0.868 (0.844–0.888) | 0.926 | 0.928 | -0.009 | 6.8 |
| Geodesic | 0.891 (0.868–0.911) | 0.940 | 0.937 | -0.005 | 7.0 |
| Morphological geodesic | 0.885 (0.862–0.904) | 0.936 | 0.937 | 0.000 | 8.1 |
| Chan-Vese | 0.862 (0.840–0.882) | 0.923 | 0.935 | 0.000 | 7.0 |

Run: [`20261230-063710-contours`](../research/results/20261230-063710-contours/)
<!-- end -->

- Three gentle steps of the geodesic contour tie with SAM 3. All others lose a little.
- More steps make every method worse. In its worst setting, 40 steps, Kass loses 0.16 IoU on the
  training videos.
- A likely reason: the masks of SAM 3 already follow the edges, while a contour only sees brightness
  and stops at edges inside or beside the object too.

Contours stay in the lab as an option, switched off. They can still help on other pictures, for
example when SAM 3 runs at a small input size. That has not been measured.
