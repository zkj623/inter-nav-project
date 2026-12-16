# Multi-object 1.20× benchmark with adjusted layouts

This revision follows the pure-scaling candidate documented in
[SCALING_S120.md](SCALING_S120.md). Pure scaling retained the required class for
only 16 of 80 interaction tasks under the original optimistic model. This
revision changes object XY/yaw and resamples task endpoints to restore the
original benchmark requirements. It does not weaken the connectivity criterion
or add objects.

## Preserved properties

- S01–S10; 8 interaction-required and 2 no-interaction-optimal tasks per scene.
- The original 15 asset types and 30 instances, including their IDs, geometry,
  mass, friction and Z coordinates. Robot geometry remains unchanged.
- Environment scale 0.012 in all four visual/physics initial/parked stages.
- Optimistic radius 0.25 m, nominal radius 0.36 m, goal tolerance 0.5 m,
  reference route length at least 5 m and no diagonal corner cutting.
- Required tasks span at least three initial component pairs and use at least
  two distinct objects in minimum-relocation witnesses. Each scene has 3 short,
  3 medium and 2 long required tasks; endpoint reuse is at most 2 and route
  corridor IoU is at most 0.65. Corridors use physical 0.25 m cells, independently
  of the evaluation grid's 0.03 m resolution.

Endpoint selection uses clearance greater than 0.46 m from static obstacles and
initial object footprints. The independent audit enforces the requested 0.44 m
threshold for both starts and goals. This is a planar screening model, not a
full-body collision or robot stability proof.

## Build and validation

Use the Isaac Sim Python environment for these commands. Keep the copied runtime
at the same parent depth as its source so relative USD references remain valid.
`SCALE_CANDIDATE` is the existing pure-scaled multi-object runtime; `LAYOUTS` and
`ADJUSTED_RUNTIME` must be separate new directories.

```bash
python adjust_scaled_layouts.py --source "$SCALE_CANDIDATE" \
  --out "$LAYOUTS" --objects "$OBJECT_ASSETS"
python build_adjusted_runtime.py --source "$SCALE_CANDIDATE" \
  --layouts "$LAYOUTS" --out "$ADJUSTED_RUNTIME" --objects "$OBJECT_ASSETS"
python freeze_adjusted_revision.py --out "$ADJUSTED_RUNTIME" \
  --evaluator "$OFFICIAL_EVALUATOR" --audit-only
python validate_adjusted_physics.py --out "$ADJUSTED_RUNTIME" --gpu 4 --workers 2
```

The validator explicitly rejects GPUs 5, 6 and 7, masks CUDA to physical GPUs
0–4, disables multi-GPU simulation and selects GPU 4 for physics/rendering.
Two workers can run independent simulator processes on that selected GPU; the
larger S10 scene always runs alone after the other nine scenes. Initial
and parked scenes each receive 240 passive steps at 120 Hz. No robot is spawned
by this check.

If a parking pose fails, repair only that scene and instance, preserving the
initial object layout. Do not modify a scene while a simulator is using it:

```bash
python repair_scaled_parking.py --runtime "$ADJUSTED_RUNTIME" \
  --layouts "$LAYOUTS" --objects "$OBJECT_ASSETS" --scene S01 --instance O01
python build_adjusted_runtime.py --source "$SCALE_CANDIDATE" \
  --layouts "$LAYOUTS" --out "$ADJUSTED_RUNTIME" --objects "$OBJECT_ASSETS" \
  --only S01 --replace-unfrozen
python validate_adjusted_physics.py --out "$ADJUSTED_RUNTIME" --gpu 4 --workers 2
```

The materializer archives changed stages, previous episodes and obsolete physical
reports under `validation_history`. It invalidates the affected state's report;
unchanged initial-state reports remain valid. It refuses to replace layouts after
`manifest.json` exists. Failed trials are retained as diagnostic history and are
not counted in the final checks. The checked-in review records the exact repairs
used for the final revision.

Once all checks pass:

```bash
python build_viewer.py --out "$ADJUSTED_RUNTIME"
python freeze_adjusted_revision.py --out "$ADJUSTED_RUNTIME" \
  --evaluator "$OFFICIAL_EVALUATOR"
python -m unittest test_adjusted_revision -v
```

## Frozen evidence and scope

The materializer independently reconstructs navigation maps and shortest path
costs, checks goal-tolerance reachability, all eight initial/parked object subsets,
object fits and task diversity. The freezer compares all authored USD properties
against the original 1.0× source after reversing only Environment scale and
object XY/yaw. Referenced physics assets must remain byte-identical. Both original
and pure-scaled runtime snapshots must still match their hashes. Cached USD audits
are bound to both stage hashes and episode object poses.

`manifest.json` is generated and validated by the official evaluator; an altered
manifest must be rejected. `runtime_files_sha256.json` additionally binds scene,
grid, viewer and evidence files. `protocol.json` identifies the new dataset and
states the validation scope. `release_ready` concerns dataset geometry and passive
objects only; it is not a successful Genie2 navigation/manipulation rollout claim.
Missing checks block freezing; completed but failing checks produce a candidate
manifest instead. Physical reports are bound to their input stage hashes.

Task IDs retain the scene/task numbering, but endpoints and reference paths are
new. Do not combine old and new trial metrics under one manifest. For required
tasks, references are shortest nominal paths with all objects parked; controls
use the initial state's objects-absent-equivalent optimum. These are not joint
navigation/manipulation optima.

## Genie2 endpoint physics validation (2026-12-16)

The frozen dataset was subsequently tested with the actual standby Genie2 model.
100 tasks completed 300 primary endpoint checks, 20 goal-region follow-ups and
8 independent full-reset confirmations. Static initialization met posture/drift/
velocity requirements at 96/100 starts; 93/100 also passed the contact checks.
The combined start-and-turn check passed at 85/100 tasks. Local stops within the
official goal radius were observed for 95/100 tasks; 89/100 additionally passed
posture, joint-hold and contact checks. These are endpoint diagnostics, not full
navigation/manipulation success rates. Known initialization and goal-region
issues remain; geometry/passive-object release readiness must not be treated as
robot physical readiness. The frozen runtime was not changed.

See [results](genie2_endpoint_review/RESULTS_README.md),
[full report](genie2_endpoint_review/REPORT.md), and
[reproduction instructions](GENIE2_ENDPOINT_VALIDATION.md).
