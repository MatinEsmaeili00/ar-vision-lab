# Research notes

What this project asks, which papers and techniques it uses, and where each one is in the code.

## The question

SAM 3 segments and tracks very well while an object is visible. After an occlusion it can lose the
object, give it a new track number, or continue on a look-alike. Its memory holds recent frames.

**Idea.** Keep a second, long-term memory next to it. While an object is clearly visible, store
descriptors of how it looks. When something appears after an occlusion, compare it with that memory
and give the old identity back, or say "not sure".

**Hypothesis.** Features from a diffusion model are a good descriptor for this memory, because they
encode appearance and structure and are reported to be robust to partial covering (papers 1 and 2).

**Test.** The same memory with diffusion, DINOv2, CLIP, SAM 3 and plain color features, on the same
masks. The measured answer is in [EXPERIMENTS.md](docs/EXPERIMENTS.md), whatever it is.

### What is different from the closest papers

| Work | Purpose of the features | Difference here |
|---|---|---|
| Wang et al. 2024 (1) | object pose | identity over time |
| Mallick et al. 2025 (2) | classifying one covered image | the same individual object before and after |
| ReMeDI-SAM3 (6) | cleaner memory inside SAM 3, surgical video | separate memory outside the tracker, everyday objects, phone camera |
| Rethinking Memory Design (7) | short and long memory with SAM features | long memory with other features, compared side by side |

This is a working prototype and a first comparison, not a claim of being first or best. A full
literature search is still needed before publication.

## Papers on the research board

| # | Paper | Status | What it is used for |
|---|---|---|---|
| 1 | [Object Pose Estimation via the Aggregation of Diffusion Features](https://doi.org/10.1109/cvpr52733.2024.00975)<br>Wang et al., CVPR 2024 | Used | Several UNet decoder layers can be combined into one descriptor (`features/diffusion.py`). They train an aggregation network for pose; here the layers are normalised and joined, without training, and the goal is identity instead of pose. |
| 2 | [D-Feat Occlusions: Diffusion Features for Robustness to Partial Visual Occlusions in Object Recognition](https://doi.org/10.1109/cvprw67362.2025.00160)<br>Mallick et al., CVPR 2025 | Used | The reason to expect diffusion features to survive partial covering. Our 0/30/60 % covering test asks the same question for identity. |
| 3 | [pix2gestalt: Amodal Segmentation by Synthesizing Wholes](https://gestalt.cs.columbia.edu/)<br>Ozguroglu et al., arXiv 2024 | Later (phase 4) | Completing the hidden part of an object. Would be shown as a prediction, never as something the camera saw. |
| 4 | [O²-Recon: Completing 3D Reconstruction of Occluded Objects in the Scene with a Pre-trained 2D Diffusion Model](https://doi.org/10.1609/aaai.v38i3.28002)<br>Hu et al., AAAI 2024 | Later (phase 4) | Completing hidden object parts in 3D. |
| 5 | [SAM 3: Segment Anything with Concepts](https://arxiv.org/abs/2511.16719)<br>Carion et al. (Meta), arXiv 2025 | Used, core model | Finds objects from words, tracks them, gives masks (`segmentation/sam3.py`). |
| 6 | [ReMeDI: Refined Memory for Disambiguation of Identities with SAM3 in Surgical Segmentation](https://arxiv.org/abs/2512.16880)<br>Bundele et al., arXiv 2025 | Used as an idea | Keep memory clean around an occlusion, and recover identity by comparing features afterwards. The same rule is in `reidentification/identity.py`: nothing is learned from partly covered views. Their work is on surgical video and stays inside SAM 3. |
| 7 | [Rethinking Memory Design in SAM-Based Visual Object Tracking](https://arxiv.org/abs/2512.22624)<br>Alansari et al., arXiv 2025 | Used as an idea | Separate short-term memory (recent frames) from long-term memory for hard cases. Here the short-term part is SAM 3's own, the long-term part is ours (`memory/store.py`). |
| 8 | [Generalization vs. Specialization: Evaluating Segment Anything Model (SAM3) Zero-Shot Segmentation Against Fine-Tuned YOLO Detectors](https://arxiv.org/abs/2512.11884)<br>Sapkota et al., arXiv 2025 | Background | How SAM 3 without training compares with trained detectors: good masks, but not always the best detection. |
| 9 | [Amodal Ground Truth and Completion in the Wild](https://arxiv.org/abs/2312.17247)<br>Zhan et al., CVPR 2024 | Later (phase 4) | Ground truth for hidden object parts. |
| 10 | [Using Diffusion Priors for Video Amodal Segmentation](https://doi.org/10.1109/cvpr52734.2025.02131)<br>Chen et al., CVPR 2025 | Later (phase 4) | Video diffusion for hidden object parts. |
| 11 | [REVEAL: Reconstructing Video Amodal Content via Language and Flow Guidance](https://uark-aicv.github.io/REVEAL/)<br>Tran et al., TMLR 2026 | Later (phase 4) | Hidden object parts in video, guided by language and optical flow. |
| 12 | [Occlusion-Aware Temporally Consistent Amodal Completion for 3D Human-Object Interaction Reconstruction](https://doi.org/10.1145/3746027.3754769)<br>Doh et al., arXiv 2025 | Later (phase 4) | Hidden parts that stay stable over time. |
| 13 | [See-Through Vision With Unsupervised Scene Occlusion Reconstruction](https://doi.org/10.1109/tpami.2021.3058410)<br>Tukra et al., TPAMI 2022 | Background | Showing what is behind an occluder. |
| 14 | [Diminished Reality Based on Image Inpainting Considering Background Geometry](https://doi.org/10.1109/tvcg.2015.2462368)<br>Kawai et al., IEEE TVCG 2016 | Background | Removing a real object from the view (diminished reality). |
| 15 | [Customer Context Analysis in Shopping Malls: A Method Combining Semantic Behavior and Indoor Positioning Using a Smartphone](https://doi.org/10.3390/s25030649)<br>Tian et al., Sensors 2025 | Later (shopping) | Where people stop in a mall, from phone sensors. |
| 16 | [A Hybrid Mobile System for Indoor Navigation and Product Localization in Supermarkets](https://doi.org/10.1109/iotsms68530.2025.11408579)<br>Picinin et al., IOTSMS 2025 | Later (shopping) | Indoor navigation and product search in a supermarket. |
| 17 | [ShopAssist: A Unified Location-Aware System for Shopping](https://doi.org/10.1109/giis.2016.7814947)<br>Lopes & Pereira, GIIS 2016 | Later (shopping) | Location-aware shopping help. |
| 18 | [Design of the PromoPad: An Automated Augmented-Reality Shopping Assistant](https://doi.org/10.4018/joeuc.2008070103)<br>Zhu & Owen, JOEUC 2008 | Later (shopping) | Early AR shopping assistant. |
| 19 | [Enabling Product Recognition and Tracking Based on Text Detection for Mobile Augmented Reality](https://doi.org/10.1109/access.2022.3205344)<br>Hwang et al., IEEE Access 2022 | Later (OCR) | Text on the package tells products apart that look alike. The natural next step for our "two identical objects" case. |
| 20 | [OCR Enhanced Augmented Reality Indoor Navigation](https://doi.org/10.1109/aivr56993.2022.00037)<br>Pivavaruk & Cacho, IEEE AIVR 2022 | Later (OCR) | Text signs as anchors for indoor AR. |
| 21 | [SOCRAR: Semantic OCR through Augmented Reality](https://doi.org/10.1145/3567445.3567453)<br>Strecker et al., IoT 2022 | Later (OCR) | Meaning of text in AR. |
| 22 | [On-device Supermarket Product Recognition](https://research.google/blog/on-device-supermarket-product-recognition/)<br>Google Research, blog | Later (shopping) | Product recognition that runs on the phone. |
| 23 | [Multimodal fine-grained grocery product recognition using image and OCR text](https://doi.org/10.1007/s00138-024-01549-9)<br>Pettersson et al., Machine Vision and Applications 2024 | Later (OCR) | Image and package text together. |
| 24 | [Mobile Camera as a Human Vision in Augmented Reality](https://doi.org/10.11591/telkomnika.v11i7.2798)<br>Weng et al., TELKOMNIKA 2012 | Background | The phone camera as the eye of an AR system. |
| 25 | [A Mobile Outdoor Augmented Reality Method Combining Deep Learning Object Detection and Spatial Relationships for Geovisualization](https://doi.org/10.3390/s17091951)<br>Rao et al., Sensors 2017 | Background | Detection plus spatial relations between objects. Our contextual memory (`relations` table) stores which objects are seen together. |
| 26 | [GS2Physics: Semantic-Region-Aware Gaussian Splatting for Physical Property Prediction](https://doi.org/10.1109/tip.2026.3721350)<br>Yang et al., IEEE Transactions on Image Processing 2026 | Background | Meaning per region in 3D scenes. |
| 27 | [Dissectible Anatomy: Embodied Exploration for Education](https://doi.org/10.1145/3799821.3820908)<br>McGraw & Myers, SIGGRAPH 2026 | Background | AR/VR for teaching. |
| 28 | [Markerless Vision-Based Augmented Reality for Urban Planning](https://doi.org/10.1111/j.1467-8667.2012.00798.x)<br>Carozza et al., CACAIE 2014 | Background | Markerless AR for urban planning, where the project started. |

The board also describes a first plan with Grounding DINO or Florence-2 plus SAM 2. SAM 3 does both
steps in one model (words in, masks and tracks out), so that chain is not needed any more.

## Techniques and where they are

| Technique | Source | Where | How it is used here |
|---|---|---|---|
| Finding objects by words, video tracking | [SAM 3](https://arxiv.org/abs/2511.16719), [SAM 2](https://arxiv.org/abs/2408.00714) (tracker design) | `segmentation/sam3.py` | Hugging Face `Sam3VideoModel`, one frame at a time. Old history is removed because the tracker only reads the last 16 frames and up to 4 anchor frames |
| Select by tapping | SAM 2 and 3 point prompts | `segmentation/sam3.py` | A tap becomes a point prompt for the tracker part, with or without words |
| Diffusion features | [DIFT, Tang et al. 2023](https://arxiv.org/abs/2306.03881); [Stable Diffusion, Rombach et al. 2022](https://arxiv.org/abs/2112.10752) | `features/diffusion.py` | One small noising step (t = 1), one UNet pass, stop after decoder block 2. No image is generated. The usual setting (t = 261, block 1) was clearly worse here, see [EXPERIMENTS](docs/EXPERIMENTS.md) |
| DINOv2 with registers | [Oquab et al. 2023](https://arxiv.org/abs/2304.07193), [Darcet et al. 2023](https://arxiv.org/abs/2309.16588) | `features/vit.py` | Baseline |
| CLIP | [Radford et al. 2021](https://arxiv.org/abs/2103.00020) | `features/vit.py` | Baseline |
| Diffusion + DINOv2 | [A Tale of Two Features, Zhang et al. 2023](https://arxiv.org/abs/2305.15347) | `features/calibration.py` | Average of the calibrated scores. The same code combines any features |
| Comparing part by part | MaxSim, [ColBERT, Khattab and Zaharia 2020](https://arxiv.org/abs/2004.12832), there for text | `features/base.py`, `memory/store.py` | An object is up to 256 visible cells of a 16 × 16 grid. Every cell looks for its best partner in a stored view; the similarity is the mean of these. Works better than one average when part of the object is covered |
| Removing the common direction | [All-but-the-Top, Mu, Bhat, Viswanath 2018](https://arxiv.org/abs/1702.01417), there for words | `features/calibration.py` | The mean feature of the training videos is subtracted before comparing |
| One scale for all features | standardising: (similarity − border) / spread | `features/calibration.py` | Border and spread are measured on training videos. 0.5 on the screen is the border between "same" and "other object" |
| Hue/saturation histogram | classic; square root gives the Bhattacharyya coefficient | `features/color_hist.py` | The cheap baseline a learned feature has to beat |
| Memory search | exact comparison with NumPy | `memory/store.py` | 64 cells per view are kept. An approximate index such as Faiss is not needed for hundreds of objects. Features of different versions are never compared |
| Assigning candidates to identities | [Kuhn 1955](https://doi.org/10.1002/nav.3800020109) (Hungarian method, SciPy) | `reidentification/identity.py` | One stored object can only be one of the things that appear |
| Snakes | [Kass, Witkin, Terzopoulos 1988](https://doi.org/10.1007/BF00133570) | `contours/refine.py` | Elastic curve pulled to edges |
| Geodesic active contours | [Caselles, Kimmel, Sapiro 1997](https://doi.org/10.1023/A:1007979827043) | `contours/refine.py` | Level set |
| Active contours without edges | [Chan, Vese 2001](https://doi.org/10.1109/83.902291) | `contours/refine.py` | Inside and outside differ in color |
| Morphological snakes | [Marquez-Neila, Baumela, Alvarez 2014](https://doi.org/10.1109/TPAMI.2013.106) (scikit-image) | `contours/refine.py` | Fast versions of the last two |
| Optical flow | [DIS, Kroeger et al. 2016](https://arxiv.org/abs/1603.03590) (OpenCV) | `tracking/motion.py` | Carries masks over frames that SAM 3 skips |
| Kalman filter | [Kalman 1960](https://doi.org/10.1115/1.3662552) | `tracking/motion.py` | Where a hidden object should be. Always drawn as "expected" |
| Following between results | block matching, sum of absolute differences | `frontend/src/lib/follow.ts` | On the phone: shifts each mask to where the object is now |
| Region and boundary score | [DAVIS, Perazzi et al. 2016](https://doi.org/10.1109/CVPR.2016.85) | `evaluation/metrics.py` | IoU and boundary F |
| IDF1 | [Ristani et al. 2016](https://arxiv.org/abs/1609.01775) | `evaluation/metrics.py` | Identity over a whole video |
| Bootstrap intervals | [Efron 1979](https://doi.org/10.1214/aos/1176344552) | `evaluation/metrics.py` | Whole videos are resampled, because objects of one video are not independent |
| Test videos | [DAVIS 2017, Pont-Tuset et al.](https://arxiv.org/abs/1704.00675) | `evaluation/davis.py` | 90 videos with exact masks |

## Rules of the identity memory

1. **Learn only from good views.** At least 88 % of the usual area visible, sharp enough, not cut by
   the frame edge, and different from what is stored.
2. **Never learn while something slides over the object.** Neither looks nor motion.
3. **Compare several times.** Three of five looks must agree before an identity is given back.
4. **A lead is needed.** If two stored objects fit about equally, the answer is "not sure".
5. **Check the tracker too.** When SAM 3 itself continues an old track after a gap, the object is
   compared with memory before it is believed.
6. **Say what is known.** Hidden, out of view and "not detected, cause unknown" are different states.
   Expected positions are never reported as observations.

## Known limits

- The view is 2D. "Behind" means behind the mask of a segmented object, not real depth. True depth
  needs LiDAR through a native ARKit app (phase 4).
- SAM 3's own start-up filter for short false tracks needs future frames, so it is off in live use.
- Two identical objects cannot be told apart by looks. The system then answers "not sure" unless
  their positions settle it.
- The covering in the benchmarks is artificial. Real hands and real shelves still have to be
  recorded and annotated with the phone.
