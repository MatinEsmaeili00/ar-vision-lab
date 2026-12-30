# Implementation status

**Tested** = checked by running it on the DGX Spark, with the check named.
**Built** = the code is there, but the check on the right is still missing.
**Planned** = not started.

## Phone and dashboard

| Part | Status | Check, or what is missing |
|---|---|---|
| Pairing by QR or code, one-time, 5 minutes | Tested | API tests, browser test |
| Camera page, words, outlines, names, states | Tested | browser tests: Chromium with real SAM 3, and Safari's engine (WebKit) with the mock server |
| **The same on a real iPhone 18 in Safari** | **Built** | needs the https address, see [CLOUDFLARE_SETUP](docs/CLOUDFLARE_SETUP.md) |
| Key link: one address signs a device in, no code or password | Tested | Safari's engine, wrong key refused (`tests/e2e/webkit.mjs`) |
| Cloudflare tunnel for vision.matin.cc | Built | Spark side tested with the same headers; the tunnel itself does not exist yet |
| Outline follows the object between results | Tested | unit tests, browser test pictures |
| Reconnect, screen stays on, camera back after lock | Built | needs the real phone |
| Tap to select | Tested | on real SAM 3 with a photo. A tap selects a *part* sometimes, for example the inside of a cup |
| Virtual cube covered by real objects | Built | 2D order only, no depth |
| Live view on the Mac, several views | Tested | browser test |
| Webcam of the Mac as camera | Built | same sender as the phone; not tried with a real webcam |
| Upload of images and videos, replay | Tested | API tests |
| Object memory page | Tested | browser test, API tests |
| Recording, marking ground truth, comparing methods on the clip | Tested | browser test, from the Record button to the finished comparison |
| Experiments page | Tested | browser test; shows the results in this repository |
| Performance page | Tested | browser test |

## Vision

| Part | Status | Check, or what is missing |
|---|---|---|
| SAM 3, one frame at a time, words | Tested | real photos and videos |
| History limited, memory use constant | Tested | five minutes live, 2,098 frames, dozens of coverings: 220 to 229 ms per frame (medians), memory constant, one identity for the cup (`tests/e2e/soak.mjs`). Not yet for hours |
| Optical flow on skipped frames | Tested | unit tests |
| Active contours: Kass, geodesic, morphological, Chan-Vese | Tested | unit tests and measured on DAVIS |
| Diffusion, DINOv2, CLIP, SAM 3, color features | Tested | measured on DAVIS |
| Object memory, export, import | Tested | unit tests |
| States around an occlusion, recovery | Tested | unit tests, browser test, measured on DAVIS |
| Expected position of hidden objects | Tested | unit tests, browser test pictures |
| Contextual memory (which objects appear together) | Built | stored and shown, does not influence decisions yet |

## Measuring

| Part | Status | Check, or what is missing |
|---|---|---|
| Metrics | Tested | unit tests with answers worked out by hand |
| Feature benchmark, ablation, pipeline benchmark | Tested | results in `research/results/` |
| Comparison on own clips | Tested | browser test and unit test; no clips from a real phone exist yet |

## Planned

Completing hidden parts, text on products, depth from LiDAR with a native app, giving a recovered
identity back to SAM 3's own memory. See [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md).

## Security

| Part | Status |
|---|---|
| Access token, signed cookies, roles, rate limits, origin check | Tested (API tests) |
| No recording without a button, indicator on the phone | Tested (API tests, browser test) |
| Listens on this machine only | Tested (`docker compose` binds 127.0.0.1) |
| Independent security review | Not done. On vision.matin.cc the key link is the only lock; Cloudflare Access in front would be a second one |
