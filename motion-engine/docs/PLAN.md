# HRLX Motion Engine implementation plan
Goal: reusable, evidence-based CPU motion extraction and retargeting.
1. Inspect Claude inputs and document what is hand-estimated, fitted, or measured.
2. Validate generic landmark ingestion, confidence-aware smoothing and correction schema via tests.
3. Implement target rig resolution and per-frame constraints; export JSON/BVH/GLB while preserving geometry.
4. Execute with different video; verify source/target timing, contacts, reconstruction, skeletal preview and actual body.
5. Deliver private test report, interactive preview and patch for opt-in GitHub Actions; no public publication until approved.
