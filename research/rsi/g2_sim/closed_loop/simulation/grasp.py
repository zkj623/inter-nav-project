"""ACT handoff, guarded probe and load-aware release. No scene is loaded at import."""

from __future__ import annotations

import json
import math
import time

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..policy.probe_live import Weigh
from ..sensing.terminal_eyes import Eyes
from .motion import DT, Stop, bilateral, d7, s7
from .robot import Robot


def constrained_probe(ctx: Robot, current, raised, t):
    r = Weigh(ctx.kinematics, ctx.raycaster, current, ctx.dock_yaw, ctx.plan["distance_m"], ctx.output)

    def one(cmd):
        bp, br, _ = ctx.measure()
        r.sample(
            ctx.step * DT,
            bp,
            br,
            dict(zip(ctx.names, ctx.robot.get_joint_positions())),
            dict(zip(ctx.names, cmd)),
            ctx.net_force,
        )

    for j in range(60):
        ctx.tick(ctx.closed)
        if j % 6 == 5:
            one(ctx.closed)
    from ..control.follow_test import Following

    observer = Following(r.frames)
    limited = False
    hold_cmd = ctx.closed.copy()
    for j in range(240):
        if not limited:
            u = min((j + 1.0) / 180.0, 1.0)
            cmd = ctx.closed + (raised - ctx.closed) * s7(u)
            ctx.tick(cmd, qd=(raised - ctx.closed) * d7(u) / 1.5)
        else:
            cmd = hold_cmd.copy()
            ctx.tick(cmd)
        if j % 6 == 5:
            one(cmd)
            if not limited and observer.step(r.frames[-1]):
                hold_cmd = cmd.copy()
                raised[:] = hold_cmd
                limited = True
                print("OBS early vertical limit", observer.history[-1], flush=True)
    ctx.result["limited_vertical_probe"] = limited
    ctx.save("following.json", dict(limited=limited, values=observer.history))
    ctx.save("weigh_trace.json", r.frames)
    choice = r.decide(ctx.checked_release, t)
    ctx.save("inference.json", choice)
    print("ACTIVE_PROBE", choice.get("estimated_rise_mm"), choice.get("carry_score"), choice["action"], flush=True)
    ctx.result["probe"] = choice["action"]
    ctx.result["probe_min_bilateral_fraction"] = sum(bilateral(s) for s in ctx.frames[-14:]) / 14.0
    from ..policy.lift import guarded

    action, reason = guarded(choice["action"], ctx.result["probe_min_bilateral_fraction"], limited)
    if reason:
        choice.update(action=action, reason=reason)
    ctx.save("guarded_probe.json", choice)
    return choice


def live_reach(ctx: Robot, detection):
    from pxr import UsdGeom, UsdLux

    ctx.boundary("camera_warmup")
    # Virtual diffuse work light, positioned from the parked base only. No object pose.
    from pxr import Gf

    xyz, M, _ = ctx.measure()
    position = xyz + M @ np.array([0.72, -0.25, 1.54])
    lamp = UsdLux.SphereLight.Define(ctx.stage, "/World/WorkLight")
    lamp.CreateIntensityAttr(1100.0)
    lamp.CreateRadiusAttr(0.16)
    UsdGeom.Xformable(lamp).AddTranslateOp().Set(Gf.Vec3d(*position.tolist()))
    ctx.result["worklight"] = dict(
        offset_from_dock_m=[0.72, -0.25, 1.54], world_position=position.tolist(), power=1100.0, radius_m=0.16
    )
    ctx.save("worklight.json", ctx.result["worklight"])
    # Live ACT is used until both tools hover above the handles. At the transfer
    # point, fuse consistency-checked wrist observations and measured depth, then
    # solve the terminal hand poses with a common center and equal depth targets.
    from ..control.terminal import center_from_pose, terminal
    from ..control.terminal import fingers as set_jaws

    eyes = Eyes(ctx.kinematics, ctx.world, ctx.robot, ctx.output, "guard")
    ctx.boundary("act_reach")
    sequence = [ctx.ready_pose.copy()]
    rays = []
    lateral = []
    ready = False
    ctx.result["vision"] = dict(policy="ACT guard to the last approach, then binocular and depth-guided IK", queries=0)
    z, width = 0.74, 0.28
    for j in range(65):
        targets = eyes.actions()
        ctx.result["vision"]["queries"] = eyes.i
        a = eyes.last_measured
        h, w = eyes.summarize(a)
        if 0.439 <= h <= 0.518 and 0.365 <= w <= 0.588 and max(a[14:]) < -0.72:
            pos, br, _ = ctx.measure()
            geometry, theta = center_from_pose(detection["xy"], detection["yaw"], pos, br)
            anchor = 1000.0 * (geometry - np.r_[0.6224805, 0.0])
            obs = eyes.actor.offset.rig.register(eyes.last_images[1:], a, anchor)
            quality = eyes.actor.offset.quality(obs)
            raw = json.loads(json.dumps(obs, default=lambda q: q.tolist())) if obs else None
            rays.append(dict(call=j, anchor=anchor.tolist(), observation=raw, status=quality))
            if quality == "accepted":
                lateral.append(np.asarray(obs["estimate"], float))
        for y in targets:
            z_tip, spacing = eyes.summarize(y)
            if z_tip < 0.468 or max(y[14:]) > -0.72:
                ready = True
                break
            v = ctx.ready_pose.copy()
            v[eyes.ids] = y
            for _ in range(6):
                ctx.tick(v)
            sequence.append(v)
            if ctx.frames[-1]["fingers"]:
                raise Stop("ACT contact before IK switch")
            now = ctx.robot.get_joint_positions()[eyes.ids]
            z, width = eyes.summarize(now)
            if 0.468 <= z <= 0.482 and width > 0.42:
                ready = True
                break
        if eyes.i % 5 == 0 or ready:
            print("REACH", eyes.i, round(z, 5), round(width, 5), len(lateral), flush=True)
        if ready:
            break
    np.savez_compressed(ctx.output / "approach.npz", joint=sequence, ids=eyes.ids)
    if not ready or not (0.455 < z < 0.518 and width > 0.4):
        raise Stop("no ACT-to-contact approach")
    ctx.pause(sequence[-1], 0.48)
    bp, br, _ = ctx.measure()
    center, yaw = center_from_pose(detection["xy"], detection["yaw"], bp, br)
    origin = np.r_[0.6224805, 0.0]
    from ..policy.alignment import handoff

    delta, note = handoff(lateral, center - origin, rays, detection, ctx.settings.lateral)
    ctx.save("wrist_fusion.json", dict(**note, estimates=rays, correction_m=delta.tolist()))
    if abs(delta[0]) > 0.014 or abs(delta[1]) > 0.014 or abs(yaw) > math.radians(4.0):
        raise Stop("measured target outside refinement bounds")
    ctx.boundary("align_handles")
    ts = time.monotonic()
    seed = dict(ctx.arm_home["ready"])
    seed.update(dict(zip(eyes.spec, sequence[-1][eyes.ids])))
    raw, stats2 = terminal(ctx.kinematics, seed, ctx.motion["close"], origin + delta, yaw, -20.0, 0.400, 0.429)
    stats2.update(wall_seconds=time.monotonic() - ts)
    ctx.save("contact_ik.json", stats2)
    if stats2["max_ik_mm"] > 0.65 or stats2["max_ik_rad"] > 0.007 or stats2["approach_jump"] > 0.91:
        raise Stop("unreachable centered contact pair")
    ctx.guide = [ctx.vector(set_jaws(v, -0.785)) for v in raw[:3]]
    ctx.touch = ctx.guide[-1].copy()
    ctx.lifted = [ctx.vector(set_jaws(v, 0.0)) for v in raw[2:]]
    ctx.closed = ctx.lifted[0]
    ctx.held = ctx.lifted[-1]
    ctx.result["vision"].update(
        terminal_height=z,
        span=width,
        clip_count=eyes.clipped,
        method=note["method"],
        accepted_wrists=len(lateral),
        calls_used_for_action=len(sequence) - 1,
    )
    np.savez_compressed(ctx.output / "contact_plan.npz", approach=ctx.guide, lift=ctx.lifted, joints=ctx.names)
    print("OBS handoff", note["method"], len(lateral), stats2["max_ik_mm"], flush=True)
    ctx.change([sequence[-1], ctx.guide[0]], 3.6)
    ctx.pause(ctx.guide[0], 0.65)
    # Increase arm damping for a quasistatic press. Reduce finger setpoint gains;
    # keep the original absolute torque limits and gravity budget accounting.
    ckp = ctx.kp.copy()
    ckd = ctx.kd.copy()
    ckp[ctx.arms] = 12000.0
    ckd[ctx.arms] = 480.0
    ckp[eyes.ids[14:]] = 10.0
    ctx.robot.get_articulation_controller().set_gains(kps=ckp, kds=ckd)
    ctx.save(
        "closed_drives.json",
        {n: [float(ckp[i]), float(ckd[i]), float(ctx.effort_limits[i])] for i, n in enumerate(ctx.names)},
    )
    ctx.pause(ctx.guide[0], 0.6)
    ctx.boundary("lower")
    ctx.change(ctx.guide, 5.6)
    ctx.pause(ctx.touch, 0.4)
    ctx.boundary("pinch")
    ctx.change([ctx.touch, ctx.closed], 3.5)
    ctx.pause(ctx.closed, 1.15)
    return sequence, eyes.ids


def compliant_putdown(ctx: Robot):
    path = ctx.lifted[::-1]
    T = 16.2
    spline = PchipInterpolator(np.linspace(0.0, 1.0, len(path)), np.stack(path), axis=0)
    from ..control.contact_signal import Landing

    detector = Landing()
    trace = []
    cause = "nominal_target"
    for j in range(round(T / DT)):
        u = (j + 1.0) / round(T / DT)
        f = s7(u)
        rate = d7(u) / T
        q = spline(f)
        ctx.tick(q, qd=spline(f, nu=1) * rate)
        if j % 6 == 5:
            low = float((1.0 - f) * 200.0)
            if low > 80.0:
                continue
            m = ctx.kinematics.fk(dict(zip(ctx.names, ctx.robot.get_joint_positions())))
            y = ctx.kinematics.fk(dict(zip(ctx.names, q)))
            tip = np.array([0.0, 0.0, 0.13, 1.0])
            measured = [float((m["arm_" + side + "_end_link"] @ tip)[2]) * 1000.0 for side in "lr"]
            command = [float((y["arm_" + side + "_end_link"] @ tip)[2]) * 1000.0 for side in "lr"]
            record = detector.add(command, measured, low)
            dz = record["rise_error_mm"]
            trace.append(dict(t=ctx.step * DT, **record))
            if record["stop"]:
                cause = "rising compliance with loss of commanded descent speed"
                break
    # At the nominal setpoint a compliant dual grip may leave the bottom rim
    # a millimetre above support. Seek a rise in vertical servo load with a slow,
    # bounded descent. There is no floor or object truth in this controller.
    if cause == "nominal_target":
        tip = np.array([0.0, 0.0, 0.13, 1.0])

        def press_err(ref):
            actual = ctx.kinematics.fk(dict(zip(ctx.names, ctx.robot.get_joint_positions())))
            setpt = ctx.kinematics.fk(dict(zip(ctx.names, ref)))
            return np.array(
                [
                    float(((actual["arm_" + s + "_end_link"] - setpt["arm_" + s + "_end_link"]) @ tip)[2]) * 1000.0
                    for s in "lr"
                ]
            )

        tare = []
        for n in range(30):
            ctx.tick(q)
            if n % 6 == 5:
                tare.append(press_err(q))
        bias = np.median(tare, axis=0)
        dz = press_err(q)
        peak = 0.0
        votes = 0
        previous = q.copy()
        if max(abs(bias)) < 0.50:
            # Extrapolate only the first 25 mm vertical differential. Limit to 2.1 mm.
            step = (ctx.lifted[0] - ctx.lifted[1]) * (2.1 / 25.0)
            for n in range(300):
                u = (n + 1.0) / 300.0
                q = previous + step * s7(u)
                ctx.tick(q, qd=step * d7(u) / 2.5)
                peak = max(peak, max(ctx.per_pad.values(), default=0.0) * 120.0)
                if n % 6 == 5:
                    dz = press_err(q)
                    rise = dz - bias
                    trace.append(
                        dict(
                            t=ctx.step * DT,
                            extra_descent_mm=2.1 * s7(u),
                            vertical_error_mm=dz.tolist(),
                            change_mm=rise.tolist(),
                            peak_n=peak,
                        )
                    )
                    votes = votes + 1 if np.mean(rise) > 0.11 or max(rise) > 0.27 else 0
                    if votes >= 2 or peak > 32.0:
                        cause = "additional compression" if votes >= 2 else "localized pad warning"
                        break
            if cause == "nominal_target":
                cause = "descent budget"
            ctx.result["seat_search"] = dict(
                travel_mm=2.1 * s7(u), bias_mm=bias.tolist(), end_mm=dz.tolist(), peak_n=peak, cause=cause
            )
        else:
            ctx.result["seat_search"] = dict(skipped="residual preload", bias_mm=bias.tolist())
    readout = dict(reason=cause, remaining_mm=low, trace=trace)
    ctx.result["touchdown"] = dict(reason=cause, remaining_mm=low)
    print("PLACE", cause, round(low, 3), dz, flush=True)
    ctx.save("touchdown.json", readout)
    grip = ctx.touch - ctx.closed
    clearance = q - ctx.closed
    ctx.closed = q.copy()
    ctx.touch = ctx.closed + grip
    ctx.pause(ctx.closed, 0.24)
    return clearance


def undo_reach(ctx: Robot, path, ids, clearance=0.0):
    ctx.change([ctx.touch, ctx.guide[1] + 0.5 * clearance, ctx.guide[0]], 5.6)
    ctx.pause(ctx.guide[0], 0.5)
    ctx.robot.get_articulation_controller().set_gains(kps=ctx.kp, kds=ctx.kd)
    ctx.change([ctx.guide[0], path[-1]], 3.6)
    ctx.pause(path[-1], 0.5)
    clearance = 0.0
    for j, v in enumerate(path[-2::-1]):
        q = v.copy() + clearance * (1.0 - s7(min(j / 80.0, 1.0)))
        q[ids[14:]] = ctx.ready_pose[ids[14:]]
        for _ in range(6):
            ctx.tick(q)
