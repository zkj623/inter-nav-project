# Multi-object 1.20x pure-scaling candidate

Environment XYZ is scaled by 1.20. All 15 object types, 30 instances, physical sizes,
masses, friction values, yaw angles and IDs are unchanged. Task and object XY is
scaled by 1.20; Z is unchanged. There are 10 scenes and 100 original task IDs.

**Not a qualified release under the original 0.25 m optimistic interaction criterion.**
The data retain their original declared classes, with explicit failed validation.
No task has been silently relabelled and no layout/endpoint has been redesigned.

| Scene | Required tasks passing original 0.25m criterion | Required tasks blocked at nominal 0.36m | Controls preserved | Starts clear for 0.44m proxy |
|---|---:|---:|---:|---:|
| S01 | 0/8 | 8/8 | 2/2 | 10/10 |
| S02 | 0/8 | 8/8 | 2/2 | 10/10 |
| S03 | 0/8 | 8/8 | 2/2 | 10/10 |
| S04 | 0/8 | 8/8 | 2/2 | 10/10 |
| S05 | 0/8 | 8/8 | 2/2 | 10/10 |
| S06 | 5/8 | 8/8 | 2/2 | 10/10 |
| S07 | 4/8 | 8/8 | 2/2 | 10/10 |
| S08 | 0/8 | 8/8 | 2/2 | 10/10 |
| S09 | 0/8 | 8/8 | 2/2 | 10/10 |
| S10 | 7/8 | 8/8 | 2/2 | 10/10 |

All 100 all-parked reference routes exist. The shortest reference is 5.6716 m;
start clearance ranges from 0.45793 to 0.74216 m. These values are recalculated,
not obtained by multiplying old routes/grid object footprints by 1.20.

S02 O01 (bin_round_pedal) at its scaled parking location overlaps the static
projection: 48 cells without a fitting margin, 82 cells with the 5cm fitting margin.
This is a projected-geometry check; see the separate parked passive check for
physical settling. It does not establish a collision-free transfer trajectory.

The same new rasterizer at 1.00x reproduced S01's original 8 blocked interaction
pairs and 2 connected controls. At 1.20x all 8 become connected in the optimistic
model, while all remain blocked in the nominal model.

- `scaling_validation.json`: task-class, reference-route, start-clearance and fitting checks.
- `transformation_audit.json`: all 40 USD overlays differ only in the permitted
  Environment scale and object translation; original runtime hashes unchanged.
- `physics_validation.json`: newly executed initial passive checks, not robot rollouts.
- `S02/physics_parked_smoke.json`: additional parked-state diagnostic when present.
- `candidate_manifest.json`: official evaluator-compatible task freeze for this
  unqualified candidate. `protocol.json` records validation status and provenance.
- `runtime_files_sha256.json`: whole-runtime artifact hash list (logs excluded).
- `index.html`: local viewer with a visible candidate-status banner.

Robot initial dynamics, departure, navigation and manipulation have not been
validated by the passive object checks. The 0.44m circle is only a clearance proxy.

Next design decision: either authorize a distinct layout/endpoint revision that
restores the original strict interaction criterion, or retain this pure-scaling
candidate with its recorded failures. Do not silently change radii or task labels.

## New passive validation results

All 10 initial layouts passed 240 steps at 120 Hz on GPU 4. All 30 objects also
passed the comparison against authored positions (maximum final planar drift
approximately 0.0000495 m). GPUs 5, 6 and 7 were excluded from CUDA visibility.

S02 parked-state passive settling: False. This does not override the failed projected fitting condition or validate a transfer path.
