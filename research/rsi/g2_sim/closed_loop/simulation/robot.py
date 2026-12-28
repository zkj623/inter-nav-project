"""One articulated base, its contact stream and the 120 Hz motion loop."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from .config import Settings
from .motion import (
    DT,
    Stop,
    bilateral,
    d7,
    rot,
    s7,
    tilt,
    vec,
    wheel_command,
    wrap,
    yawof,
)


class Robot:
    """Mutable episode state, initialized by scene.prepare after starting Kit."""

    def __init__(self, settings: Settings, app) -> None:
        self.settings = settings
        self.data_root = settings.workspace
        self.output = settings.output
        self.runtime = settings.runtime
        self.app = app
        self.profile_mode = "supported"
        self.profile = Path(os.environ["ROOT"]) / "results/grasp_white01"
        self.strategy = settings.strategy
        self.world_mode = settings.layout
        self.task = json.loads((self.runtime / "task.json").read_text())
        if self.task["id"] != settings.task:
            raise ValueError("Task and runtime layer differ")
        with (self.output / "controller.started").open("x") as token:
            token.write(str(os.getpid()))
        location = self.data_root / settings.bank / self.task["id"]
        for part in ("plan.json", "motion.json", "layers.npz"):
            shutil.copyfile(location / part, self.output / part)

        self.plan = json.loads((self.output / "plan.json").read_text())
        self.layerfile = self.output / "layers.npz"
        assert (
            self.plan["task"] == self.task["id"]
            and self.plan["key"].startswith("B")
            and self.plan["asset"] == "basket_woven"
        )
        assert self.plan["scene"] == self.task["id"][:3] and self.plan["spread_mm"] <= 20.0
        assert self.plan["motion"] == hashlib.sha256((self.output / "motion.json").read_bytes()).hexdigest()
        self.motion = json.loads((self.output / "motion.json").read_text())
        assert not self.plan["physical_execution_authorized"] and self.plan["release"].startswith("208f92aa")
        assert self.plan["grid"] == hashlib.sha256(self.layerfile.read_bytes()).hexdigest()
        assert np.allclose(self.plan["start"], self.task["start_position_m"][:2]) and np.allclose(
            self.plan["goal"], self.task["goal_position_m"][:2]
        )
        self.step = 0
        self.phase = "init"
        self.frames = []
        self.events = []
        self.impulses = {}
        self.fingers = {}
        self.violations = []
        self.times = []
        self.joint_samples = []
        self.command_samples = []
        self.base_poses = []
        self.object_poses = []
        self.started = time.time()
        self.result = dict(
            task=self.task["id"],
            scene=self.plan["scene"],
            track=self.plan["key"],
            complete=False,
            profile=self.profile_mode,
            source_plan=self.plan["estimate"],
            strategy=self.strategy,
            layout=self.world_mode,
            overlay=hashlib.sha256((self.runtime / "visual03.usdc").read_bytes()).hexdigest(),
            geometry_bank=settings.bank.removeprefix("act_"),
            scope=(
                "Known room map with estimated basket poses, simulated odometry, contact and stop signals. "
                "This run is for simulation research only."
            ),
            physical_execution_authorized=False,
        )
        self.save("task.json", self.task)
        self.per_pad = {}
        self.result["deployment_seconds"] = 22.0
        self.result["gain_experiment"] = {
            "arm": [1000, 100],
            "jaw": [40, 4],
            "lift_duration_s": 16.2,
            "basis": "same caps and guard as baseline",
        }
        self.result["pad_guard"] = dict(
            threshold_Ns=1.0, metric="Sum of per-link impulse magnitudes per 120 Hz step, sim anomaly stop"
        )

        self.result.update(implementation="modular", lateral_mode=settings.lateral)

    def save(self, file: str, x: object) -> None:
        (self.output / file).write_text(json.dumps(x, indent=2, allow_nan=False))

    def on_contact(self, headers, data) -> None:
        """Classify PhysX contacts for the current tick and accumulate pad impulses."""
        for h in headers:
            a = str(self.schema_tools.intToSdfPath(h.actor0))
            b = str(self.schema_tools.intToSdfPath(h.actor1))
            if b.startswith("/robot"):
                a, b = b, a
            if not a.startswith("/robot"):
                if a.startswith(self.target_path) or b.startswith(self.target_path):
                    for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                        pt = data[j]
                        ns = math.sqrt(sum(float(v) ** 2 for v in pt.impulse))
                        if ns > 0.0001:
                            self.floor_events.append((self.step, self.phase, a, b, float(pt.position[2]), ns))
                continue
            vals = [data[i] for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data)]
            wheel = a.startswith("/robot/chassis_") and "wheel" in a and a.endswith("_link2")
            grasp = (
                self.plan is not None and "gripper_" in a and a.endswith("_link4") and b.startswith(self.target_path)
            )
            for pt in vals:
                xyz = vec(pt.position)
                normal = vec(pt.normal)
                imp = vec(pt.impulse)
                hit = math.sqrt(sum(d * d for d in imp))
                if grasp and hit > 1.0 / 120000.0:
                    self.step_hits.append((a.rsplit("/", 1)[-1], xyz, hit))
                if hit <= 0.001:
                    continue
                support = wheel and b.startswith("/World/Environment/") and abs(normal[2]) > 0.70 and xyz[2] < 0.08
                kind = (
                    "support"
                    if support
                    else "finger"
                    if grasp
                    else "self"
                    if b.startswith("/robot")
                    else "non_hand_object"
                    if b.startswith(self.target_path)
                    else "environment"
                )
                self.stream.write(
                    json.dumps([self.step, self.phase, a, b, xyz, normal, imp], separators=(",", ":")) + "\n"
                )
                key = self.phase + "/" + kind
                rec = self.impulses.setdefault(key, dict(n=0, max_Ns=0.0))
                rec["n"] += 1
                if hit > rec["max_Ns"]:
                    rec.update(max_Ns=hit, step=self.step, a=a, b=b, normal=normal, xyz=xyz)
                if "gripper_" in a and a.endswith("_link4") and not b.startswith("/robot"):
                    sd = "l" if "gripper_l_" in a else "r"
                    # Net contact-impulse proxy resolved on the object-facing surface.
                    sign = 1 if str(self.schema_tools.intToSdfPath(h.actor1)) == b else -1
                    self.net_force[sd] = self.net_force.get(sd, np.zeros(3)) + sign * np.asarray(imp) * 120.0
                    short = a.split("/")[-1]
                    pad = "_".join(short.split("_")[:3])
                    self.per_pad[pad] = self.per_pad.get(pad, 0.0) + hit
                    self.fingers[short] = max(self.fingers.get(short, 0.0), hit)
                if not (support or grasp) and len(self.violations) < 500:
                    self.violations.append(
                        dict(
                            step=self.step,
                            phase=self.phase,
                            kind=kind,
                            a=a,
                            b=b,
                            impulse_Ns=hit,
                            first_point_m=xyz,
                            normal=normal,
                        )
                    )

    def vector(self, q) -> np.ndarray:
        """Expand mimic joints in simulator DOF order."""
        values = []
        for n in self.names:
            m = self.kinematics.by_name[n]["mimic"]
            values.append(
                q.get(m["joint"], 0) * float(m.get("multiplier", 1)) + float(m.get("offset", 0)) if m else q.get(n, 0)
            )
        return np.array(values, float)

    def measure(self):
        pos, oq = self.robot.get_world_pose()
        return np.asarray(pos), rot(oq), np.asarray(oq)

    def boundary(self, label: str) -> None:
        """Flush a transition with its simulated clock and both poses."""
        self.phase = label
        bp, br, bq = self.measure()
        op, oq = self.target.get_world_pose()
        self.events.append(
            dict(
                phase=self.phase,
                t=self.step * DT,
                xy=vec(bp[:2]),
                yaw=yawof(br),
                object=vec(op),
                wall=round(time.time() - self.started, 2),
                bad_contacts=len(self.violations),
            )
        )
        print(
            "PHASE",
            self.phase,
            round(self.step * DT, 2),
            np.round(bp, 5),
            round(yawof(br), 5),
            np.round(op, 5),
            "bad",
            len(self.violations),
            flush=True,
        )
        self.save("events.json", self.events)
        self.save("contacts.json", self.impulses)
        self.save("violations.json", self.violations)

    def tip_report(self):
        if self.audit_errors:
            return
        try:
            transforms = self.robot._articulation_view._physics_view.get_link_transforms()[0]
            for name in sorted(set(q[0] for q in self.step_hits)):
                w = transforms[self.tip_ids[name]]
                if not (abs(float(np.linalg.norm(w[3:])) - 1.0) < 0.0002):
                    raise ValueError("non-unit")
                hits = [list(x[1]) + [x[2]] for x in self.step_hits if x[0] == name]
                self.tip_audit.append((self.step, self.phase, name, [float(x) for x in w], hits))
        except Exception as exc:
            self.audit_errors.append(str(exc))

    def tick(self, q, drive=(0.0, 0.0, 0.0), qd=None):
        """Apply gravity compensation and one wheel/arm command, then advance physics once."""

        bp, br, bq = self.measure()
        meas = self.robot.get_joint_positions()
        base = np.eye(4)
        base[:3, :3] = br
        base[:3, 3] = bp
        tau = self.gravity.torques(dict(zip(self.names, meas)), base)
        rawtau = np.array([tau.get(n, 0.0) for n in self.names])
        self.peak_torque = max(self.peak_torque, float(np.max(np.abs(rawtau[self.body]))))
        comp = np.clip(rawtau, -self.effort_limits, self.effort_limits)
        self.robot._articulation_view.set_max_efforts((self.effort_limits - np.abs(comp))[None, :])
        self.robot._articulation_view.set_joint_efforts(comp[None, :])
        vals = q.copy()
        vel = []
        for idx, j in zip(self.wheels, self.steer):
            n = self.names[idx]
            x = 0.23 if "front" in n else -0.23
            y = 0.218 if "lwheel" in n else -0.218
            joint = self.kinematics.by_name[self.names[j]]
            steering, rolling = wheel_command(drive, (x, y), meas[j], joint["lower"], joint["upper"])
            vals[j] = steering
            vel.append(rolling)
        self.robot.apply_action(
            self.action_type(
                joint_positions=vals[self.active],
                joint_velocities=(np.zeros_like(vals) if qd is None else qd)[self.active],
                joint_indices=self.active,
            )
        )
        self.robot.apply_action(self.action_type(joint_velocities=np.array(vel), joint_indices=np.array(self.wheels)))
        self.per_pad.clear()
        self.net_force.clear()
        self.step_hits.clear()
        audit_contact = self.phase in (
            "confirm_slide",
            "act_reach",
            "lower",
            "pinch",
            "active_weigh",
            "test_slide",
            "push",
            "lift",
            "hold",
            "carry",
            "lower_load",
            "release",
            "raise_hands",
            "decline",
        )
        if audit_contact:
            opre, oqpre = self.target.get_world_pose()
        self.world.step(render=False)
        if self.step_hits:
            self.tip_report()
        if audit_contact:
            oafter, oqafter = self.target.get_world_pose()
            self.contact_poses.append(np.r_[self.step, opre, oqpre, oafter, oqafter])
        self.step += 1
        if self.per_pad and max(self.per_pad.values()) > 1.0:
            self.result["pad_guard"]["event"] = dict(
                contact_step=self.step - 1, pad_Ns=self.per_pad.copy(), stop_step=self.step
            )
            raise Stop("single-pad impulse alarm during probe")
        if self.step % 6 == 0:
            bp, br, bq = self.measure()
            op, oq = self.target.get_world_pose()
            m = self.robot.get_joint_positions()
            bt = tilt(br)
            if not np.isfinite(np.r_[m, bp, op, bq, oq]).all():
                raise Stop("nonfinite dynamics")
            if (
                abs(self.world.current_time - self.clock0 - self.step * DT) > 0.0001
                or self.world.current_time_step_index - self.start_index != self.step
            ):
                raise Stop("timebase mismatch")
            r = dict(
                grav_torso_nm=vec(rawtau[self.body]),
                max_body_angle_deg=math.degrees(float(np.max(abs(m[self.body])))),
                t=self.step * DT,
                step=self.step,
                phase=self.phase,
                base=vec(bp),
                yaw=yawof(br),
                base_tilt=bt,
                speed=float(np.linalg.norm(self.robot.get_linear_velocity()[:2])),
                angular=float(np.linalg.norm(self.robot.get_angular_velocity())),
                object=vec(op),
                object_tilt=tilt(rot(oq)),
                object_yaw=yawof(rot(oq)),
                arm_error_rad=float(np.max(np.abs(m[self.arms] - q[self.arms]))),
                body_error_rad=float(np.max(np.abs(m[self.body] - q[self.body]))),
                fingers=dict(self.fingers),
                drive=vec(drive),
                others=[vec(z.get_world_pose()[0]) for z in self.rest],
            )
            self.frames.append(r)
            self.fingers.clear()
            self.times.append(r["t"])
            self.base_poses.append(np.r_[bp, bq])
            self.object_poses.append(np.r_[op, oq])
            self.joint_samples.append(m)
            self.command_samples.append(vals)
            if self.step % 600 == 0:
                print(
                    "SAMPLE",
                    round(r["t"], 1),
                    self.phase,
                    bp.round(4),
                    np.round(op, 4),
                    round(r["arm_error_rad"], 4),
                    round(r["body_error_rad"], 4),
                    "bad",
                    len(self.violations),
                    flush=True,
                )
            if r["object_tilt"] > 27.0:
                raise Stop("excessive object tilt")
            if bt > 5 or r["body_error_rad"] > 0.15 or r["arm_error_rad"] > 0.35:
                raise Stop("excessive tilt or tracking error")
            if (
                any(
                    v["impulse_Ns"] > 0.1
                    and v["kind"] != "self"
                    and not ("wheel" in v["a"] and abs(v["first_point_m"][2]) < 0.002)
                    for v in self.violations
                )
                or len(self.violations) > 20
            ):
                raise Stop("unwanted force contact")
            if (self.output / "STOP").exists():
                raise Stop("requested stop")

    def pause(self, q, sec):
        for _ in range(round(sec / DT)):
            self.tick(q)

    def drive_to(self, q, xy, yaw, maxv=0.15, tol=0.0007, maxsec=32.0) -> bool:
        """Drive to a planar waypoint with capped acceleration and a load interlock."""
        xy = np.asarray(xy)
        stable = 0
        last = np.zeros(3)
        from ..control.pressure_stop import Squeeze

        restraint = Squeeze() if self.phase in ("test_slide", "confirm_slide", "push") else None
        best_dist = float("inf")
        last_good = 0
        for j in range(round(maxsec / DT)):
            pos, r, quat = self.measure()
            e = xy - pos[:2]
            ea = wrap(yaw - yawof(r))
            d = np.linalg.norm(e)
            if self.phase == "push" and j > 144 and not any(bilateral(v) for v in self.frames[-16:]):
                raise Stop("lost hand contact during planar guidance")
            if self.phase in ("carry", "push"):
                if d < best_dist - 0.004:
                    best_dist = d
                    last_good = j
                if (j - last_good) * DT > 18.0:
                    raise Stop("less than 4 mm of loaded driving progress in 18 seconds")
            v = min(maxv, max(0.0035, 1.65 * d), math.sqrt(max(0.0, 0.28 * d)))
            vw = v * e / max(1e-9, d)
            vbody = r[:2, :2].T @ vw
            desired = np.r_[vbody, np.clip(1.8 * ea, -0.25, 0.25)]
            cmd = last + np.clip(desired - last, [-0.17 * DT, -0.17 * DT, -0.4 * DT], [0.17 * DT, 0.17 * DT, 0.4 * DT])
            if d < tol + (0.0007 if stable else 0.0) and abs(ea) < max(tol, 0.0006) + (0.0004 if stable else 0.0):
                cmd[:] = 0
                stable += 1
            else:
                stable = 0
            last = cmd
            self.tick(q, cmd)
            if restraint is not None:
                warning = restraint.add(self.per_pad)
                if warning is not None:
                    first = self.step
                    # Decelerate at the same finite acceleration limit as the approach.
                    vmax = np.array([0.17, 0.17, 0.4]) * DT
                    max_steps = max(18, 1 + int(np.ceil(np.max(np.abs(cmd) / vmax))))
                    for _ in range(max_steps):
                        cmd = cmd - np.clip(cmd, -vmax, vmax)
                        self.tick(q, cmd)
                        if np.max(np.abs(cmd)) < 1.0e-8:
                            break
                    if np.linalg.norm(cmd) > 1.0e-7:
                        raise Stop("test braking time exceeded")
                    warning.update(
                        first=int(first), stopped=int(self.step), remaining_m=float(d), yaw_error_rad=float(ea)
                    )
                    self.result["trial_load_veto"] = warning
                    self.save("trial_load_veto.json", warning)
                    print("OBS planar early braking", warning, flush=True)
                    if self.phase == "push":
                        raise Stop("unbalanced opposing pad loads during transfer")
                    return False
            if stable > 12:
                return True
        raise Stop("precision docking timeout " + str([d, ea]))

    def change(self, joints, T):
        """Interpolate a joint path with zero endpoint velocity."""
        spline = PchipInterpolator(np.linspace(0.0, 1.0, len(joints)), np.stack(joints), axis=0)
        steps = round(T / DT)
        for i in range(steps):
            u = (i + 1.0) / steps
            y = s7(u)
            rate = d7(u) / T
            self.tick(spline(y), qd=spline(y, nu=1) * rate)

    def follow(self, q, path, yaw, speed=0.12):
        for target in path["waypoints"][1:]:
            self.drive_to(q, target, yaw, speed, 0.005, 15.0 + 2.0 * math.dist(self.measure()[0][:2], target) / speed)

    def write_results(self) -> None:
        """Write the available diagnostics even on a controlled stop."""
        if hasattr(self, "tip_audit"):
            self.result["contact_audit"] = dict(
                errors=self.audit_errors, rows=len(self.tip_audit), threshold_Ns=1.0 / 120000.0, body_quaternion="xyzw"
            )
            with gzip.open(self.output / "tips.jsonl.gz", "wt", compresslevel=1) as f:
                for rec in self.tip_audit:
                    f.write(json.dumps(rec) + chr(10))
        if hasattr(self, "floor_events"):
            with gzip.open(self.output / "passive.jsonl.gz", "wt", compresslevel=1) as f:
                for event in self.floor_events:
                    f.write(json.dumps(event) + chr(10))
        self.result.update(
            step=self.step,
            last_phase=self.phase,
            physics_seconds=self.step * DT,
            wall_seconds=time.time() - self.started,
            n_bad_contacts=len(self.violations),
            max_static_torso_demand_nm=getattr(self, "peak_torque", None),
        )
        self.save("events.json", self.events)
        self.save("contacts.json", self.impulses)
        self.save("violations.json", self.violations)
        self.save("samples.json", self.frames)
        if getattr(self, "contact_poses", None):
            np.savez_compressed(self.output / "surface_poses.npz", pair=self.contact_poses)
        if self.times:
            np.savez_compressed(
                self.output / "joint_history.npz",
                time_s=self.times,
                base_xyz_wxyz=self.base_poses,
                object_xyz_wxyz=self.object_poses,
                joint=self.joint_samples,
                command=self.command_samples,
                dof_names=self.names,
            )
        self.result["phase_version"] = "modular"
        self.save("result.json", self.result)
        print("LIFT_END", self.result["complete"], self.phase, self.result.get("stop_reason"), flush=True)
