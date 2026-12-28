# HRLX original garment pipeline — worker shirt V2

Status: research baseline; no visual approval.

Preserve approved V6 source and V1 artifact. No external code, model weights, garment assets or runtime dependencies. Blender is an offline production tool only.

## Construction
Measure torso circumference, shoulder span, neck, upper arm circumference and arm axis from V6 in rest pose. Draft original front/back bodice and independent left/right sleeve patterns. Match seam lengths and sample counts by arc length; retain neck, hem and cuff openings. Place each panel near its intended body region with outward clearance; verify initial collision and seam distances before simulation. Use a near-uniform mesh and preserve flat rest lengths. Close seams gradually with bounded forces, then settle under gravity. Do not weld distant seam endpoints to conceal failure. Record seam residuals and penetration before and after settling.

## Validation
Render front, back, sides and three-quarter view on unchanged V6; also render isolated shirt and flat patterns. Verify topology, skin weights, morph compatibility and movement at shoulder/elbow. Record mesh size, penetration, seam residual and simulation settings. HOLD until user approves visual direction and technical checks pass. Do not proceed to other garments before approval.

## Research references (concepts only)
- https://arxiv.org/abs/2306.03642 — modular parametric pattern construction.
- https://style3d.github.io/design2garmentcode/ — structured pattern representation.
- https://docs.blender.org/manual/en/5.0/physics/cloth/settings/shape.html — sewing springs and force stability.

No third-party implementation or assets imported by this document.
