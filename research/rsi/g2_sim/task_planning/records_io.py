"""Select published fields from the December 21 archive. No simulator or model imports."""
import csv
import hashlib
import io
import json
from pathlib import Path

RECORDS = Path(__file__).resolve().parent / "records"
ROOMS = tuple(f"S{i:02d}" for i in range(1, 8))
CASES = ("s01t8u1", "s01t8i1", "s01t8i2", "s01t8i3", "s01t6i3")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_bytes(rows, columns):
    # A field allowlist keeps runtime paths, raw detections and credentials out of Git.
    fields = columns.split()
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row[key] for key in fields})
    return output.getvalue().encode("utf-8")


def collect(workspace):
    """Rebuild the exact portable evidence in memory from the server's frozen results."""
    results = workspace / "results"
    handoff = workspace / "handoff-20261221"
    batches = [results / key for key in ("bkevala01", "bkevala04")]

    def combined(name):
        return [row for folder in batches for row in read_rows(folder / name)]

    def selected(file, fields):
        return csv_bytes(read_rows(file), fields)

    evidence = {}
    evidence["coverage.csv"] = selected(
        handoff / "coverage.csv",
        "room views_rgb views_depth capture_complete primary_evaluation in_primary_statistics",
    )
    evidence["prefixes.csv"] = csv_bytes(
        combined("prefixes.csv"),
        "scene policy frames selected complete tracks mapped miss extra conflicts rgb",
    )
    evidence["instances.csv"] = csv_bytes(
        (x for x in combined("tracks.csv") if x["selected"] == "1"),
        "scene policy frames track views evidence rgb points fit_mm heads status xy_mm axis_deg yaw5",
    )
    evidence["plans.csv"] = csv_bytes(
        combined("tasks.csv"),
        "scene task policy mode frames reference_n match_complete status issued moved_n "
        "local same_set optimistic_exact actual_ok band_ok band_flags",
    )
    evidence["postures.csv"] = csv_bytes(
        (row for room in ROOMS for row in read_rows(results / f"bkbays{room}d" / "tasks.csv")),
        "task frames try_one direct_found bays_found bays_key gain loss",
    )
    evidence["cpu.csv"] = selected(
        results / "bcpt07/all/tasks.csv",
        "task views state projected order guard_min posture_checked candidate stance_item "
        "physical_execution_authorized",
    )
    evidence["local_pose.csv"] = selected(
        results / "bklcheck02/metrics.csv",
        "scan method accepted error_mm axis_error_deg fit_mm",
    )
    evidence["pose_cases.csv"] = csv_bytes(
        (dict(row, version=version)
         for version in ("01", "02")
         for row in read_rows(results / f"bklcheck{version}/tests.csv")),
        "version scan test desired accepted correct status",
    )
    evidence["torque.csv"] = selected(
        results / "bktorque01/limits.csv",
        "height_tolerance_mm payload_kg difference_lower_Nm peak_lower_Nm "
        "conservative_peak_Nm torque_ceiling_Nm necessary_condition_violated",
    )
    evidence["phase2.csv"] = selected(
        handoff / "phase2.csv",
        "task exit_code status goal_m path_10Hz_m reference_SPL nav_pass nav_checks nav_total "
        "non_support_points sim_s hold_min_m travel_m pad base_basket arm_environment "
        "other nonpad_points self_events",
    )
    evidence["basket_physics.csv"] = selected(
        handoff / "basket-physics.csv",
        "run task track actor_audit drive passed urdf_success n_ok n_total last_phase stop "
        "sim_s base_path_m base_goal_at_end_m basket_net_m peak_lift_m hold_min_m carry_min_m "
        "planned_landing_error_at_end_m assigned_marker_error_at_end_m max_tilt_deg pad_points "
        "other_points strict_wheel_extra peak_static_torso_Nm post_status post_spread_mm "
        "post_axis_spread_deg post_xy_mm post_axis_deg failed",
    )
    checks = []
    for tag in CASES:
        audit = read_json(results / f"bkgrade_{tag}/summary.json")
        for key, passed in sorted(audit["checks"].items()):
            checks.append({"run": f"bkexp_{tag}", "check": key, "passed": int(passed)})
    evidence["physical_checks.csv"] = csv_bytes(checks, "run check passed")
    return evidence
