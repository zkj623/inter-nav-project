# Multi-object environment-only 1.20× revision

This is separate from the box-white diagnostic. Preserve every original object
asset, dimension, mass, friction, yaw, instance ID and count. Never resize Genie2.
The original runtime must remain byte-for-byte unchanged.

`scale_multiobject.py` creates a new sibling runtime. It changes the composed
Environment scale from 0.01 to 0.012 in all four initial/parked visual/physics
stages. Object initial/parking XY and task start/goal XY are multiplied by 1.2;
their Z coordinates and task yaw are preserved. It rejects an existing output
unless explicitly resuming completed scene builds.

Unlike a grid-coordinate-only rescale, this builder reprojects the scaled static
USD mesh triangles into 0.03 m grids, at unchanged physical obstacle height bands.
It adds existing near-horizontal architectural Base support within 0.04 m of z=0,
including the S08 floor correction. Object footprints and robot radii are rebuilt
in metres and are not scaled. It recalculates shortest reference routes and their
lengths instead of multiplying the old SPL denominators by 1.2.

The original optimistic 0.25 m model and nominal 0.36 m model are both retained.
Required tasks must fail optimistic connectivity even within the 0.5 m goal
tolerance. Reference paths forbid diagonal corner cutting. Controls must retain
an initial-state path with the same shortest cost as the objects-absent state.
The requested 0.44 m rotation-clearance check is a geometric screen, not a claim
of full-body collision freedom, dynamic stability or successful departure.

## Commands

Run offline USD preparation separately from Isaac Sim. These commands assume the
same parent directory depth for original and copied runtimes, preserving relative
asset references; use authorized original assets.

```bash
python scale_multiobject.py --source "$SOURCE_RUNTIME" --out "$NEW_RUNTIME" \
  --home "$HOME_ASSETS" --objects "$OBJECT_ASSETS"
python build_viewer.py --out "$NEW_RUNTIME"
# Use the Isaac Sim Python environment. This wrapper rejects GPUs 5/6/7,
# masks CUDA to 0..4 and uses one explicitly selected physical GPU.
python validate_scaled_physics.py --out "$NEW_RUNTIME" --gpu 4
python freeze_scaled_revision.py --out "$NEW_RUNTIME" --evaluator "$OFFICIAL_EVALUATOR"
```

No existing dataset or study protocol is overwritten. The physics check is the
original 240-step, 120 Hz passive object-settling check, not a robot rollout.
Failed/incomplete validation produces `candidate_manifest.json` with
`release_ready=false` in `protocol.json`; a failed geometric check must never be
silently reclassified as a passed interaction task. The manifest is generated and
validated with the supplied official evaluator; a tampering negative check is
also executed. Scene/file hashes are separately frozen because the official task
manifest binds episode JSON but does not itself bind every USD/grid file.

The original source snapshot, per-scene scaling checks, physical reports and
transformation audit are retained for review. Original classes remain declared
classes even when validation fails. Changing layouts or endpoints to recover
qualification is a separate design revision, not part of pure scaling.

## Adjusted-layout follow-up

The pure-scaled candidate failed 64 of 80 strict interaction-required checks.
The separately authorized layout revision preserves all original object types
and physical properties while changing object XY/yaw and task endpoints. See
[SCALING_S120_ADJUSTED.md](SCALING_S120_ADJUSTED.md) for its build, validation
and freezing workflow. The pure-scaled candidate is retained unchanged.
