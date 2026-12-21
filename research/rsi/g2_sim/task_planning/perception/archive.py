"""Read frozen observations and export the reviewed basket-local/1 interface."""
import re
from pathlib import Path

from .storage import check, read, sha, verified

RELEASE = "208f92aa432907ab32cd76f78c6e613d5dbe96f4"
PREFIXES = (6, 12, 24, 36)
ASSET = "basket_woven"


def cpu_packet(record):
    """Only anonymous measured tracks cross the planner boundary."""
    check(record["physical_execution_authorized"] is False, "Unexpected execution flag")
    check(record["complete"] and len(record["tracks"]) == 3, "Incomplete inventory, rescan required")
    check(not record["unknown_accepted"] and not record["uncertain_associations"],
          "Conflicting observations, rescan required")
    tracks = []
    for key, target in sorted(record["tracks"].items()):
        check(
            re.fullmatch(r"B[0-9]{2}", key) and target["track"] == key, "Expected a local basket track")
        check(target["asset"] == ASSET and target["physical_execution_authorized"] is False,
              "Unexpected asset or execution flag")
        check(target["status"] in ("ordered_review", "swap_only"), "Unresolved pose")
        value = target["measurement"]
        tracks.append(
            dict(track=key,
                 asset=target["asset"],
                 xyz_m=target["xyz_m"],
                 headings_deg=target["headings"],
                 used_views=target["refined"]["used_views"],
                 observed_views=value["views"],
                 evidence=value["sources"],
                 support_points=value["points"],
                 fit_mm=value["fit_mm"],
                 model_margin_mm=value.get("margin_mm"),
                 validation_mm=target.get("validation_mm")))
    return dict(schema="basket-local/1",
                scene=record["scene"],
                frame="world_xyz_m_zup_yaw_deg",
                frames=record["frames"],
                tracks=tracks,
                physical_execution_authorized=False)


def read_meta(root, scene, policy):
    check(re.fullmatch(r"S(0[1-9]|10)", scene) and policy in ("b", "d"), "Unknown scene or policy")
    results = Path(root) / "results"
    cfg = read(results / "bkinput01/summary.json")
    check(cfg["commit"] == RELEASE, "Unexpected v1-test revision")
    return results, cfg


def export(root, scene, policy="d", frames=None):
    """Export one recorded prefix with no model or image processing dependencies."""
    results, cfg = read_meta(root, scene, policy)
    folder = results / f"bkid{scene}{policy}"
    meta = read(folder / "summary.json")
    check(meta["release"] == RELEASE and meta["scene"] == scene, "Mismatched archive")
    check(meta["request"] == cfg["requests"][scene] and meta["seed"] == cfg["seed"],
          "Mismatched task or grasp seed")
    prefix = f"{scene}_{frames:02d}" if frames else meta["first"]
    check(prefix in {f"{scene}_{x:02d}" for x in PREFIXES}, "No accepted observation prefix")
    record = verified(folder / (prefix + ".json"), meta["measured"][prefix])
    check(record["scene"] == scene and record["frames"] == int(prefix[-2:]), "Wrong track prefix")
    return cpu_packet(record)


def refine(root, scene, policy="d", frames=None):
    """Re-estimate poses from the frozen upstream measurements and calibrated depth."""
    import numpy as np
    from .bk_track import bind, candidate, pose, supported

    results, cfg = read_meta(root, scene, policy)
    source = results / f"bkfit{scene}b"
    meta = read(source / "complete.json")
    check(meta["scene"] == scene and meta["physical_execution_authorized"] is False, "Invalid stream")
    check(meta["camera"] == f"bkrgb{scene}b", "Unexpected camera set")
    cap = results / meta["camera"] / scene
    check(read(cap / "complete.json")["release"] == RELEASE[:8], "Camera source mismatch")
    check(sha(cap / "survey.json") == cfg["sealed"][scene], "Camera layout mismatch")
    seed = Path(
        root) / "src/basket_v1/research/benchmarks/interactive_nav_v02/basket_test/grasp_seed.json"
    demo = verified(seed, cfg["seed"])["plan"]
    anchors = np.stack([np.asarray(demo["candidate"][k]["pose"])[:3, 3] for k in ("left", "right")])
    mesh = read(results / "symmetry01/summary.json")["geometry"][ASSET]
    check(mesh["sha256"] == cfg["mesh"], "Unexpected symmetry mesh")
    gallery, cameras = {}, {}
    # Earlier prefixes determine identity. Never become dependent on later views.
    for count in PREFIXES:
        stream = f"{scene}_{count:02d}"
        rows = verified(source / "observed" / (stream + ".json"), meta["streams"][stream])
        data = verified(source / "frames" / stream / "complete.json", rows["inputs"])
        check(data["survey"] == cfg["sealed"][scene] and len(data["selected"]) == count,
              "Survey/prefix mismatch")
        base = rows["measurements"]
        obs = [
            candidate(m, j) for j, m in enumerate(base)
            if supported(m) and (policy == "d" or m["accepted"])
        ]
        extra = [j for j, m in enumerate(base) if m["accepted"] and m["multi"]["asset"] != ASSET]
        ids, _, conflict = bind(gallery, obs)
        tracks = {}
        if not conflict:
            for j, measurement in enumerate(obs):
                for name in measurement["views"]:
                    check(
                        re.fullmatch(r"v[0-9]{2}", name) and name in data["selected"],
                        "Unexpected camera frame")
                    img = cap / (name + ".npz")
                    check(sha(img) == data["inputs"][img.name], "Depth frame mismatch")
                    if name not in cameras:
                        with np.load(img, allow_pickle=False) as raw:
                            cameras[name] = {k: raw[k] for k in raw}
                key = ids[j]
                result = pose(key, measurement, cameras, mesh, anchors)
                if policy == "b":
                    # Keep the historical optical-only protocol's optional fields absent.
                    result.pop("validation_mm")
                    measurement.pop("margin_mm")
                tracks[key] = gallery[key] = result
        complete = (len(tracks) == len(gallery) == 3 and not conflict and not extra
                    and all(t["status"] != "rescan" for t in tracks.values()))
        if count == frames or (frames is None and complete):
            return cpu_packet(
                dict(scene=scene,
                     frames=count,
                     tracks=tracks,
                     complete=complete,
                     unknown_accepted=extra,
                     uncertain_associations=conflict,
                     physical_execution_authorized=False))
    raise ValueError("No accepted observation prefix, rescan required")


def local(trial, phase):
    """Reread two local depth heads using the controller's frozen prior."""
    from .bk_local2 import estimate
    check(phase in ("pre_scan", "post_scan"), "Unknown phase")
    trial = Path(trial)
    plan = read(trial / "plan.json")
    check(plan["physical_execution_authorized"] is False, "Unexpected execution flag")
    before = phase == "pre_scan"
    files = [trial / phase / ("v%02d.npz" % i) for i in range(2)]
    result = estimate(files, plan["expected_xy" if before else "landing"], plan["asset"],
                      plan["object_yaw_deg"], "verify" if before else "released")
    result.update(physical_execution_authorized=False)
    return result
