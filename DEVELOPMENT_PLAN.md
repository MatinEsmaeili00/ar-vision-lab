# Development plan

The checklist with the current state is [TODO.md](TODO.md). What works and how it was checked is in
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md). This page explains the order and the choices.

## Order

1. **Phone camera and SAM 3.** Without a live picture and real masks nothing else can be judged.
2. **Identity that survives an occlusion.** The research question.
3. **Measuring.** The same recorded pictures through every method, with ground truth.
4. **Later.** Completing hidden parts, reading text on products, a native iPhone app with depth.

## Choices

| Choice | Why | What it costs |
|---|---|---|
| Web page in Safari instead of Unity or a native app | Works on the iPhone at once, no Mac, no app store, easy to change | No LiDAR depth and no ARKit tracking. That is phase 4 |
| SAM 3 in one-frame-at-a-time mode | Tracks persist, words and taps work together, history can be limited | The filter for short false tracks needs future frames and is off |
| Input 672 px instead of 1008 | 2.4 times faster; overlap with the full-size masks was 0.98 on a test video | Very small or thin things suffer. Set `ARVL_SAM3_INPUT=1008` for them |
| Outlines instead of mask images | Small, sharp, easy to move with the object on the phone | Very fine structure is simplified |
| Identity outside the tracker | Can be tested alone, with any feature, on stored SAM 3 output | Cannot repair a mask |
| Several features combined | They fail on different objects: color fails when the light changes, and after a restart color and CLIP disagreed on 21 of 55 objects | Three small models instead of one |
| Scores calibrated on training videos | One threshold for all features, and no tuning on the test videos | Calibration is from DAVIS, not from your rooms yet |
| SQLite and exact search | One file, no server, enough for hundreds of objects | Not meant for millions |
| One container on the Spark | Simple to start and stop, touches nothing else | One GPU queue for everybody |

## Next steps

1. Record 10 to 20 clips with the iPhone: two similar mugs, a hand in front, leaving and coming back,
   lamps on and off. Mark the ground truth in **Clips**. This is the data the paper needs.
2. Run the comparison on them (**Experiments**) and check whether the order of the methods is the
   same as on DAVIS.
3. Give recovered identities back to SAM 3 as a new anchor frame, so its own memory is repaired too.
   At the moment the identity is corrected next to the tracker, not inside it.
4. Try a small trained layer on top of diffusion features, as paper 1 does. Without training they were
   the weakest learned feature in our test.
5. Read text on packages for objects that look the same (papers 19 to 23).
6. Native app with ARKit: LiDAR depth for real in-front/behind, the same server and messages.
