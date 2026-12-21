from pathlib import Path
p=Path('/data20t/embodied/zkj/inter-nav-benchmark-s120-20261210/research/benchmarks/interactive_nav_v02/GRSCENES_INTERACTION_BENCHMARK_V1.md')
p.write_text('''# GRScenes Interaction Benchmark v1

This branch contains the Genie02 endpoint-repair implementation and its validation artifacts.

## Release runtime

The assembled multi-object 1.20x runtime is available on the server at

`/data20t/embodied/zkj/grscenes-benchmark-multiobject-s120-genie2-free-release-20261220`

It contains 10 scenes, 100 tasks, `manifest.json`, `protocol.json`, `index.html`, and `FINAL_VALIDATION.json`.

## Scope

- Static environments use 1.20x scale.
- Genie02 and interactive objects retain 1:1 geometry.
- S02 and S07 use the dispersed obstacle layout.
- S07-T02, S07-T03, S07-T04, and S07-T06 use repaired endpoints.
- Starts are oriented along the free reference corridor.

The final S07-T04 relocation has static clearance screening. Its last PhysX rerun was held by the server-wide shared PhysX cache session limit, which is recorded in `FINAL_VALIDATION.json`.
''',encoding='utf-8')
