"""Audit-only renderer. Called *after* actor.predict. Never feeds segmentation to the policy.
Record resized instance membership and actual image-plane depth as an independent check.
"""

import hashlib
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def init(v):
    v.add_instance_id_segmentation_to_frame()
    v.add_distance_to_image_plane_to_frame()


def optical_meta(actor):
    robot = actor.robot
    pos, quat = robot.get_world_pose()
    base = np.eye(4)
    base[:3, 3] = pos
    base[:3, :3] = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
    fk = actor.kin.fk(dict(zip(robot.dof_names, robot.get_joint_positions())), base)
    meta = {}
    saved = {}
    for name, v in actor.views.items():
        a = v.get_current_frame()
        tr, rot = v.get_world_pose(camera_axes="usd")
        H = np.eye(4)
        H[:3, 3] = tr
        H[:3, :3] = Rotation.from_quat(np.roll(rot, -1)).as_matrix()
        spec = actor.specs[name]
        mt = np.eye(4)
        mt[:3, :3] = Rotation.from_quat(np.roll(spec["wxyz"], -1)).as_matrix()
        mt[:3, 3] = spec["xyz"]
        err = np.linalg.inv(fk[spec["parent"]] @ mt) @ H
        row = dict(
            transform=H.tolist(),
            fk_error_mm=1000 * float(np.linalg.norm(err[:3, 3])),
            fk_degrees=float(np.degrees(np.linalg.norm(Rotation.from_matrix(err[:3, :3]).as_rotvec()))),
        )
        meta[name] = row

        def square(x, name=name):
            z = np.asarray(x).squeeze()
            if name in actor.maps:
                z = cv2.remap(z, *actor.maps[name], cv2.INTER_NEAREST)
            h, w = z.shape
            size = 224 / max(h, w)
            W = round(w * size)
            H = round(h * size)
            dy, dx = (224 - H) // 2, (224 - W) // 2
            r = np.zeros((224, 224), z.dtype)
            r[dy : dy + H, dx : dx + W] = cv2.resize(z, (W, H), interpolation=cv2.INTER_NEAREST)
            return r

        de = a.get("distance_to_image_plane")
        if de is not None:
            mm = square(np.asarray(de, "f"))
            saved[name + "_depth"] = mm
            row["good_depth"] = int(((mm > 0.05) & (mm < 2.5)).sum())
        part = a.get("instance_id_segmentation")
        if isinstance(part, dict):
            info = part.get("info", {})
            img = np.asarray(part["data"]).squeeze()
            ids = info.get("idToLabels", {})
            row["info_keys"] = list(info)
            row["instances"] = len(ids)
            row["sample"] = [str(x)[:165] for x in list(ids.values())[:4]]
            row["labels"] = {str(k): str(z) for k, z in ids.items()}
            saved[name + "_allids"] = square(img.astype("f")).astype("i8")
            out = np.zeros(img.shape, "u1")
            target = {}
            for key, p in ids.items():
                s = str(p)
                if "/World/Objects/" in s:
                    which = s.split("/World/Objects/", 1)[1].split("/")[0][:3]
                    val = 1 + int(which[1:]) if which in ("O01", "O02", "O03") else 1
                    out[img == int(key)] = val
                    target[str(key)] = s[:138]
            crop = square(out)
            saved[name + "_object"] = crop
            visible = int(np.count_nonzero(crop))
            row.update(
                visible=visible,
                pixels={name: int(np.sum(crop == t)) for name, t in [("O01", 2), ("O02", 3), ("O03", 4)]},
                geometry=target,
            )
        else:
            row["format"] = str(type(part))
    return meta, saved


def proof(actor, images, request):
    location = actor.out / "evidence"
    location.mkdir(exist_ok=True)
    try:
        meta, extra = optical_meta(actor)
        np.savez_compressed(location / ("%03d.npz" % actor.i), **extra)
        row = dict(
            query=actor.i,
            rgb=hashlib.sha256(images.tobytes()).hexdigest(),
            request=hashlib.sha256(request.tobytes()).hexdigest(),
            views=meta,
        )
    except Exception:
        import traceback

        row = dict(query=actor.i, error=traceback.format_exc())
    with (location / "coverage.jsonl").open("a") as f:
        f.write(json.dumps(row) + chr(10))
    if actor.i in (0, 1, 20, 30):
        print(
            "OBS audit",
            actor.i,
            [
                (n, v.get("visible"), v.get("good_depth"), round(v.get("fk_error_mm", -1), 3))
                for n, v in row.get("views", {}).items()
            ],
            row.get("error", "")[-110:],
            flush=True,
        )
