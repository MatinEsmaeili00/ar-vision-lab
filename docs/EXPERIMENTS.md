# Experiments

TODO-SUMMARY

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
- **Choices**: all objects of the same category in the split. 40 % of the objects are people.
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
tracker alone keeps nothing here by definition; the row is shown as a reminder, not as a result.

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
<!-- end -->

TODO-1

### 2. How the features are read out

<!-- table: readout -->
<!-- end -->

TODO-2

### 3. The whole pipeline

![Identity after an occlusion, by method](media/pipeline.svg)

<!-- table: pipeline -->
<!-- end -->

<!-- table: paired -->
<!-- end -->

TODO-3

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
