# HRLX Motion Engine — v0.1 experimental / HOLD
Standalone motion extraction, not a character generator. No API key, AI chat or GPU required. Run on CPU. Existing Character Lab bodies and workflows stay untouched.

## Pipeline
1. MediaPipe Pose Landmarker Full reads 33 landmarks per frame, normalized 2D and camera-space world coordinates, with visibility. Keeps source frame cadence. No per-video manual skeleton or fixed pose phase.
2. Convert coordinates to glTF Y-up. Interpolate low-confidence gaps, suppress isolated low-confidence spikes, smooth with a short time-based filter. Optional human correction JSON for observations (not compulsory).
3. Estimate source/target scale from actual thigh/shin lengths. Derive pelvis and torso rotation from observed bilateral axes and torso direction. Estimate camera-relative root path using the image and plantar support; detect low-velocity near-ground foot contacts, anchor ankles during contact, solve fixed-length legs with analytic two-bone IK. Full frame-by-frame nonperiodic solve; do not impose a gait template.
4. Retarget rotations to existing glTF rest hierarchy. Copy original vertex/skin/node/material/buffer data without alteration and append a new single animation in a separate GLB. Independent BVH (Y-up centimetres) and JSON (Y-up metres, quaternion XYZW). 
5. Compare reference with the actual solved target FK (not a new hand-animated model); optional Blender sample review. Numerical verification decodes GLB and BVH and compares their FK to the JSON.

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
```
Open compare.html in a browser, play, pause, scrub, change speed and rotate around the skeleton. Use `--no-embed` when the source must remain local; select the original video locally in the viewer. `preview_mp4.py` renders a synchronized reference/front/side triptych; re-encode its MP4 with FFmpeg to H.264 for broad device support. `render_qa.py` is an optional Blender script for sampled visual checks.

A rig must have the 19 required HRLX humanoid roles (pelvis/spine/chest/neck/head plus seven each side), semantic bone hierarchy, glTF binary with embedded buffer. For another supported humanoid with different names, provide `--mapping rig_map.json` keyed by HRLX role to its actual node name. Does not automatically infer an arbitrary skeleton/hierarchy; reject mismatches rather than corrupt the mesh. Auxiliary Run 13 soft bones follow parents. No weight or mesh modification.

Optional `--corrections corrections.json`: array of `{"frame": 42, "joint": 27, "world":[0.1,-0.6,0.02], "pixel":[0.55,0.91]}` (world is converted Y-up camera-relative before correction; pixel is normalized screen x,y; 0-based frame/index). A correction is then smoothed with other observations. Do not publish a private reference, corrections or raw observations.

## GitHub Actions
Manual dispatch only. Standard ubuntu-24.04 public repository runner, read-only token, no GPU/large runner, no automatic runs or release. Specify an authorized **public** HTTPS video URL, select existing Run 13 rig, explicitly confirm public derived artifacts. The raw video stays in runner temp; no video embedded in compare.html, no raw observations file uploaded. Open compare.html and select the reference on your own device. Artifact retention one day. Public Actions artifacts are accessible publicly; do not enter private or tokenized URLs or confidential character files. Public standard compute is free; artifact storage quotas still apply: https://docs.github.com/en/billing/concepts/product-billing/github-actions. No billing activation. Verified on GitHub Actions standard Ubuntu runner: run 52221713193 (208 frames at 24 fps, male-stylized Run 13; numerical verification and artifact upload succeeded). The one-time smoke trigger was removed; future runs are manual only. Visual review remains HOLD.

## Limits and quality gate
- Single subject, full body visible, stationary camera recommended. Moving cameras, perspective change, occlusion, crossed limbs, jumping flight, floor slopes and absolute longitudinal/root translation are difficult; depth and contacts are estimates (not calibrated motion capture). Long missing segments should be reviewed; human correction optional. No automatic camera calibration, multiview registration, loop detection, fingers, face or cloth solver in this release.
- The experimental squat test verifies timing, knee flexion and foot anchors on fixed view; subtle wrist placement, upper-body proportions, exact weight transfer and head tilt still differ. Not approved for gameplay. Need more diverse real video validation, confidence gates and optional calibrated multiview before claiming robust general motion.
- Run 13 original skin and eyes exhibit visible deformation in Blender. Exact preservation means this engine cannot silently fix character weights. Evaluate the standalone FK separately. 
- Claude reference used manually annotated 12 side-view frames, fixed video crop/period/height, Fourier regression and soft least-squares ground/slip constraints, synthetic estimates of pelvis/shoulder twist, one custom rig built around its own geometry. It was not automatic/general; we use the principle of contact-aware constrained motion, not the fixed reference numbers or Claude body meshes.

## License and sample
MediaPipe SDK Apache 2.0 (https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE), BlazePose GHUM Full model card Apache 2.0 (https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf), NumPy/SciPy BSD, OpenCV Apache 2.0, Blender GPL (rendered output not GPL), FFmpeg used as a local utility. No dependency/model redistributed. New sample: Jill Burrow, "Active Woman Doing Squats", Pexels, https://www.pexels.com/video/active-woman-doing-squats-8893515/ under https://www.pexels.com/license/ (commercial use allowed; separate rights can apply). Sample is for technical QA; no endorsement intended. Private original Claude ZIP and prior walking reference not included.
