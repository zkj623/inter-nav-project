"""Re-render the measured pose at each ACT query. No target handle or episode identity."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def letter(im):
    import cv2

    h, w = im.shape[:2]
    s = 224.0 / max(h, w)
    nw, nh = round(w * s), round(h * s)
    small = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    tile = np.zeros((224, 224, 3), "u1")
    y = (224 - nh) // 2
    x = (224 - nw) // 2
    tile[y : y + nh, x : x + nw] = small
    return tile


def default(o):
    if isinstance(o, (np.ndarray, np.generic)):
        return o.tolist()
    raise ValueError(str(type(o)))


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


class Eyes:
    def __init__(self, kin, world, robot, out, variant, method="rgba"):
        from .actor import load_actor

        deploy = Path(os.environ["W"]) / "deploy"
        self.actor = load_actor(deploy, variant)
        self.ik = self.actor.offset.ik
        self.spec = json.loads((deploy / "joint_names.json").read_text())
        self.ids = np.array([robot.dof_names.index(k) for k in self.spec])
        self.limits = np.array([[kin.by_name[n][key] for key in ["lower", "upper", "velocity"]] for n in self.spec])
        self.kin = kin
        self.robot = robot
        self.world = world
        self.out = out / "vision"
        self.out.mkdir()
        self.i = 0
        self.clipped = 0
        self.previous = None
        self.bind()
        (self.out / "calibration.json").write_text(
            json.dumps(
                dict(
                    specs=self.specs, model=hashlib.sha256((deploy / "actor.pt").read_bytes()).hexdigest(), mode=variant
                ),
                default=default,
            )
        )

    def bind(self):
        import cv2
        import omni.usd
        from omni.isaac.sensor import Camera
        from pxr import UsdGeom

        self.cv2 = cv2
        self.views = {}
        self.maps = {}
        R = Path(os.environ["TR"])
        self.calibration = json.loads((R / "official_wrist_config.json").read_text())
        specs = {
            "head_front": dict(
                parent="head_link3",
                xyz=[0.10237, 0.02375, 0.10256],
                wxyz=[-0.5945104121873723, -0.3868316461705513, 0.37872914728340207, 0.5945442627086478],
                fx=305.6425170898,
                fy=305.6007080078,
                cx=318.7979431152,
                cy=202.4943847656,
                width=640,
                height=400,
            )
        }
        for side, name in [("l", "wrist_left"), ("r", "wrist_right")]:
            c = self.calibration["cameras"][side]
            specs[name] = dict(
                parent=c["parent"],
                xyz=c["xyz"],
                wxyz=c["wxyz"],
                **{n: c[n][0] / 2 for n in ["fx", "fy", "cx", "cy"]},
                width=1280,
                height=1056,
            )
            K = np.array([[c["fx"][0] / 2, 0, c["cx"][0] / 2], [0, c["fy"][0] / 2, c["cy"][0] / 2], [0, 0, 1.0]])
            yy, xx = np.mgrid[:528, :640]
            points = np.stack([xx, yy], -1).astype(np.float32)
            dist = np.array([c[n][0] for n in ["k1", "k2", "p1", "p2", "k3"]])
            uv = cv2.undistortPoints(points.reshape(-1, 1, 2), K, dist, P=K).reshape(528, 640, 2)
            mx = (uv[:, :, 0] + 320).astype(np.float32)
            my = (uv[:, :, 1] + 264).astype(np.float32)
            assert mx.min() >= 0 and mx.max() < 1279 and my.min() >= 0 and my.max() < 1055
            self.maps[name] = (mx, my)
        self.specs = specs
        for name, c in specs.items():
            path = "/World/ACT_" + name if name.startswith("wrist") else "/robot/" + c["parent"] + "/ACT_" + name
            v = Camera(path, resolution=(c["width"], c["height"]))
            v.initialize()
            v._frequency = -1
            v.set_local_pose(translation=np.array(c["xyz"]), orientation=np.array(c["wxyz"]), camera_axes="usd")
            v.set_focal_length(20.0)
            v.set_horizontal_aperture(20 * c["width"] / c["fx"])
            v.set_vertical_aperture(20 * c["height"] / c["fy"])
            v.set_clipping_range(0.01, 100.0)
            usd = UsdGeom.Camera(omni.usd.get_context().get_stage().GetPrimAtPath(path))
            padx, pady = (320, 264) if name.startswith("wrist") else (0, 0)
            usd.GetHorizontalApertureOffsetAttr().Set((c["width"] / 2 - c["cx"] - padx) * 20 / c["fx"])
            usd.GetVerticalApertureOffsetAttr().Set((c["cy"] + pady - c["height"] / 2) * 20 / c["fy"])
            self.views[name] = v
            from .all_ids import init

            init(v)

    def observe(self):
        robot = self.robot
        world = self.world
        start_t = float(world.current_time)
        idx = world.current_time_step_index
        pos, quat = robot.get_world_pose()
        q = robot.get_joint_positions().copy()
        base = np.eye(4)
        base[:3, 3] = pos
        base[:3, :3] = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
        fk = self.kin.fk(dict(zip(robot.dof_names, q)), base)
        for name in ("wrist_left", "wrist_right"):
            c = self.specs[name]
            mount = np.eye(4)
            mount[:3, 3] = c["xyz"]
            mount[:3, :3] = Rotation.from_quat(np.roll(c["wxyz"], -1)).as_matrix()
            pose = fk[c["parent"]] @ mount
            self.views[name].set_world_pose(
                position=pose[:3, 3],
                orientation=np.roll(Rotation.from_matrix(pose[:3, :3]).as_quat(), 1),
                camera_axes="usd",
            )
        valid = 0
        for j in range(36 if self.i == 0 else 9):
            world.render()
            if j < 2:
                continue
            rgb = []
            stats = []
            for name, v in self.views.items():
                a = v.get_rgba()
                if a is None or not a.size:
                    break
                if a.shape[:2] != (self.specs[name]["height"], self.specs[name]["width"]):
                    break
                t = float(v.get_current_frame().get("rendering_time", -5))
                im = a[:, :, :3].astype("u1").copy()
                if name in self.maps:
                    im = self.cv2.remap(im, *self.maps[name], self.cv2.INTER_LINEAR)
                stats.append([t, float(im.mean()), float(im.std())])
                if stats[-1][-1] <= 1.0 or abs(t - start_t) > 1 / 120.0 + 0.0001:
                    break
                rgb.append(letter(im))
            valid = valid + 1 if len(rgb) == 3 else 0
            if valid >= 1 + int(self.i == 0):
                break
        else:
            raise ValueError(("missing, black or stale view", self.i, start_t, stats))
        assert world.current_time_step_index == idx and abs(float(world.current_time) - start_t) < 1e-8
        assert np.max(abs(robot.get_joint_positions() - q)) < 1.0e-6
        return (
            np.stack(rgb),
            q[self.ids].astype(float),
            dict(t=start_t, index=int(idx), time_mean_std=stats, renders=j + 1),
        )

    def actions(self):
        images, q, meta = self.observe()
        self.last_images = images.copy()
        self.last_measured = q.copy()
        x, diag = self.actor.predict(images, q)
        from .all_ids import proof

        proof(self, images, x)
        assert x.shape == (50, 16) and np.isfinite(x).all()
        block = []
        last = q if self.previous is None else self.previous
        for y in x[:10]:
            a = np.clip(y, self.limits[:, 0], self.limits[:, 1])
            a = np.clip(a, last - self.limits[:, 2] / 20, last + self.limits[:, 2] / 20)
            self.clipped += int(np.count_nonzero(abs(a - y) > 1.0e-6))
            block.append(a)
            last = a
        self.previous = last
        np.savez_compressed(self.out / ("%03d.npz" % self.i), rgb=images, qpos=q, requested=x, sent=block)
        row = dict(
            call=self.i,
            meta=meta,
            diagnostic=diag,
            rgb=digest(images),
            q=digest(q),
            prediction=digest(x),
            clip_count=self.clipped,
        )
        with (self.out / "calls.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False, default=default) + chr(10))
        self.i += 1
        return np.stack(block)

    def summarize(self, q):
        h = self.ik.forward(q[:14].reshape(1, 2, 7))[0][0, :, :3, 3]
        return float(h[:, 2].mean() + 0.0404), float(h[0, 1] - h[1, 1])

    def lift(self, v):
        q = v[self.ids]
        dz = np.arange(9, dtype=float) * 0.025
        target, err, a = self.ik.solve(np.tile(q, [len(dz), 1]), np.c_[np.zeros((len(dz), 2)), dz])
        record = dict(error_mm=err * 1000.0, angle=a, dz_m=dz, dofs=self.spec, solution=target)
        (self.out / "lift.json").write_text(json.dumps(record, default=default))
        if err.max() > 0.001 or a.max() > 0.005:
            return None
        m = np.tile(v, [len(dz), 1])
        m[:, self.ids] = target
        return list(m)
