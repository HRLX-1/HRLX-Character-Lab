# HRLX Motion Engine — v0.2 experimental / HOLD
Standalone motion extraction, not a character generator. No API key, AI chat or GPU required. Run on CPU. Existing Character Lab bodies and workflows stay untouched.

## Pipeline
1. Track all 33 landmarks at source cadence in four deterministic passes: forward, reverse, mirrored forward and mirrored reverse. Normalize mirrored labels; select temporally coherent hypotheses and repair probable bilateral flips. Report disagreement instead of inventing confidence.
2. Estimate frame-to-frame background-only similarity transforms (SIFT/RANSAC), excluding the tracked subject. Stabilize image coordinates and image-plane roll, with per-frame reliability. No calibrated camera pose or multiview triangulation.
3. Confidence-weighted hybrid of stabilized image-plane XY and model-inferred depth; interpolate low-confidence observations from both directions, preserve source time, independently estimate pelvis/chest and limb rotations.
4. Detect candidate foot, hand and knee supports from observed image position, motion, visibility and local ground envelope. Solve arms/legs at target bone lengths, infer root motion from supports, adapt foot contact height to actual skin geometry. A second re-anchor candidate is retained only if both average and worst support group residual improve. This is heuristic, not a physics simulation.
5. Exact sampled linear-blend skinning floor check over every source key and every midpoint; apply only required root-height clearance. Optional 2x/4x interpolation bakes intermediate keys using quaternion interpolation then rechecks skin. Original mesh/node/skin/buffer bytes unchanged; no new rig or character.
6. Export GLB, BVH and JSON; quality gate contains cross-pass disagreement, source tracking, detected support counts/residuals and floor checks. Visual QA remains required. Baseline v0.1 is available via `--profile baseline` for comparisons.

## Run locally/cloud
Python 3.12, use a free CPU. Set up dependencies once:
```sh
python -m venv venv
. venv/bin/activate
pip install -r requirements.txt
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task -o pose.task
python run.py --video reference.mp4 --model pose.task --rig target.glb --out output
python verify.py target.glb output
python preview.py reference.mp4 output/motion.json output/compare.html
```
Repeat retarget without running detector:
```sh
python run.py --observations output/observations.json --rig another.glb --out another
# Optional baked subframes (2x source fps, no new capture information)
python run.py --observations output/observations.json --rig another.glb --out dense --subframes 2
# Unchanged v0.1 path for comparison
python run.py --profile baseline --video reference.mp4 --model pose.task --rig target.glb --out baseline
```
Open compare.html in a browser, play, pause, scrub, change speed and rotate around the skeleton. Use `--no-embed` when the source must remain local; select the original video locally in the viewer. `preview_mp4.py` renders a synchronized reference/front/side triptych; re-encode its MP4 with FFmpeg to H.264 for broad device support. `render_qa.py` is an optional Blender script for sampled visual checks.

A rig must have the 19 required HRLX humanoid roles (pelvis/spine/chest/neck/head plus seven each side), semantic bone hierarchy, glTF binary with embedded buffer. For another supported humanoid with different names, provide `--mapping rig_map.json` keyed by HRLX role to its actual node name. Does not automatically infer an arbitrary skeleton/hierarchy; reject mismatches rather than corrupt the mesh. Auxiliary Run 13 soft bones follow parents. No weight or mesh modification.

Optional `--corrections corrections.json`: array of `{"frame": 42, "joint": 27, "world":[0.1,-0.6,0.02], "pixel":[0.55,0.91]}` (world is converted Y-up camera-relative before correction; pixel is normalized screen x,y; 0-based frame/index). Corrections are optional; world corrections can override the hybrid inference. v0.2 uses stabilized 2D coordinates for its pixel corrections. No private corrections are required for the automatic tests. Do not publish a private reference, corrections or raw observations.

## GitHub Actions
Manual dispatch only. Standard ubuntu-24.04 public repository runner, read-only token, no GPU/large runner, no automatic runs or release. Specify an authorized **public** HTTPS video URL, select existing Run 13 rig, explicitly confirm public derived artifacts. The raw video stays in runner temp; no video embedded in compare.html, no raw observations file uploaded. Open compare.html and select the reference on your own device. Artifact retention one day. Public Actions artifacts are accessible publicly; do not enter private or tokenized URLs or confidential character files. Public standard compute is free; artifact storage quotas still apply: https://docs.github.com/en/billing/concepts/product-billing/github-actions. No billing activation. Verified on GitHub Actions standard Ubuntu runner: run 52221713193 (208 frames at 24 fps, male-stylized Run 13; numerical verification and artifact upload succeeded). The one-time smoke trigger was removed; future runs are manual only. Visual review remains HOLD.

## Limits and quality gate
- Single subject, full body visible, stationary camera recommended. Moving cameras with parallax/cuts, perspective change, occlusion, crossed limbs, jumping flight, floor slopes and absolute longitudinal/root translation remain difficult. Similarity stabilization is not camera calibration; support detection is not contact truth; recorded depth is estimated. Long missing segments and high disagreement require visual review. No calibrated multiview, loop detection, finger/face/cloth solver or general mesh self-collision. Floor QA covers supported skinned vertices at sampled times; unskinned accessories and continuous collision are not guaranteed. Unsupported sparse skin accessors fail clearly; `--skip-skin-floor` deliberately disables this check and must not be treated as verified floor safety.
- v0.2 was exercised locally on two independent licensed exercise clips and one private complex regression, with no clip-specific corrections. On the complex clip, automatic hand support and occluded kick/recovery are still imperfect; the manual trial is not claimed to be reproduced automatically. Do not use for gameplay without visual review. The original v0.1 public run remains preserved.
- Run 13 original skin and eyes exhibit visible deformation in Blender. Exact preservation means this engine cannot silently fix character weights. Evaluate the standalone FK separately. 
- Claude reference used manually annotated 12 side-view frames, fixed video crop/period/height, Fourier regression and soft least-squares ground/slip constraints, synthetic estimates of pelvis/shoulder twist, one custom rig built around its own geometry. It was not automatic/general; we use the principle of contact-aware constrained motion, not the fixed reference numbers or Claude body meshes.

## License and sample
MediaPipe SDK Apache 2.0 (https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE), BlazePose GHUM Full model card Apache 2.0 (https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf), NumPy/SciPy BSD, OpenCV Apache 2.0, Blender GPL (rendered output not GPL), FFmpeg used as a local utility. No dependency/model redistributed. New sample: Jill Burrow, "Active Woman Doing Squats", Pexels, https://www.pexels.com/video/active-woman-doing-squats-8893515/ under https://www.pexels.com/license/ (commercial use allowed; separate rights can apply). Sample is for technical QA; no endorsement intended. Private original Claude ZIP and prior walking reference not included.

Additional v0.2 QA references: olia danilevich, [Woman Doing Jumping Jacks](https://www.pexels.com/video/woman-doing-jumping-jacks-5025960/) (first 6s); Tima Miroshnichenko, [A Woman Doing Jump Rope](https://www.pexels.com/video/a-woman-doing-jump-rope-5751971/) (first 5s). Both used muted for technical comparison under the Pexels License. No original video redistributed in the source repository.
