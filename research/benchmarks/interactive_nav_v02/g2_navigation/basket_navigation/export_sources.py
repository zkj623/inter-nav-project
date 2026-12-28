"""Restore the tested source layout in a NEW directory. Never modify an existing run."""
import argparse
import json
import shutil
from pathlib import Path

from verify_results import HERE, verify


def export(destination):
    verify()
    source = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    paths = {entry["runtime"]: HERE / name for name, entry in source.items()}
    if len(paths) != len(source):
        raise ValueError("Two files have the same destination")
    # nav10 overrides only four modules. Keep the other ones from this exact checkout.
    inherited = """
        audit_forward_motion.py audit_g2_navigation.py audit_standby_pose.py
        check_forward_planning.py check_voronoi_guidance.py g2_collision_footprint.json
        g2_holonomic_navigation.py g2_kinematics.py g2_online_map.py g2_preview_materials.py
        g2_standby_pose.py g2_start_recovery.py g2_task_recording.py restore_g2_visuals.py
        run_v1_test.py standby_preparation_config.json v1-test-inputs.json
        voronoi-source-provenance.json
    """
    for name in inherited.split():
        paths["nav10/g2_navigation/" + name] = HERE.parent / name
    paths["nav10/basket_test/layout.json"] = HERE.parents[1] / "basket_test/layout.json"
    for target in paths:
        if Path(target).is_absolute() or ".." in Path(target).parts:
            raise ValueError(target)
    destination.mkdir(parents=True, exist_ok=False)
    for target, file in paths.items():
        out = destination / target
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, out)
    print(f"Exported {len(paths)} files to {destination}. External runtime inputs are still required.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    export(parser.parse_args().destination)
