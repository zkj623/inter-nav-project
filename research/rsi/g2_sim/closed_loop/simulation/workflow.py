"""Drive, check for a path, make contact only if necessary, verify release and replan."""

from __future__ import annotations

import json
import math

import numpy as np

from ..planning.nav_world import initial_path
from ..planning.stage_adapter import replan
from ..planning.sweep_route import straighten_end
from ..policy.decision import allow_confirmation, decide
from ..policy.follow_plane import compare as progress_check
from ..policy.probe_order import choose
from ..sensing.slope_scan import Compare
from .grasp import compliant_putdown, constrained_probe, live_reach, undo_reach
from .motion import Stop, bilateral, toward, vec
from .observation import check, observe
from .robot import Robot


def approach(ctx: Robot):
    """Return a verified close-up measurement, or complete an available bypass."""
    ctx.boundary("initial_route")
    ctx.follow(ctx.standby, ctx.plan["entry"], ctx.heading)
    ctx.boundary("turn")
    ctx.drive_to(ctx.standby, ctx.plan["turn"], ctx.dock_yaw, 0.028, 0.0018, 38.0)
    ctx.pause(ctx.standby, 0.4)
    xy = np.array(ctx.plan["expected_xy"])
    candidate = initial_path(ctx.plan, ctx.layerfile, xy, ctx.plan["object_yaw_deg"], ctx.plan["turn"])
    ctx.save("detour_initial.json", candidate)
    ctx.result["initial_detour"] = candidate["free"]
    if candidate["free"]:
        ctx.result["decision"] = "detour"
        finish_drive(ctx, candidate["route"], ctx.standby)
        return
    # Verification before the old mapped object can enter the base envelope.
    from ..planning.route_check import straighten
    from ..sensing.near_view import approach_scan, station

    point0, lead, remainder = station(ctx.plan, ctx.layerfile)
    lead = straighten(lead, ctx.layerfile)
    ctx.save("preview_route.json", dict(lead=lead, post=remainder))
    ctx.boundary("advance_to_observe")
    ctx.follow(ctx.standby, lead, ctx.dock_yaw)
    ctx.drive_to(ctx.standby, point0, ctx.dock_yaw, 0.052, 0.002, 12.0)
    ctx.pause(ctx.standby, 0.45)
    ctx.boundary("early_identification")
    bp, br, _ = ctx.measure()
    early = approach_scan(
        ctx.raycaster, ctx.output / "early", bp, br, xy, ctx.plan["asset"], ctx.plan["object_yaw_deg"]
    )
    ctx.save("early.json", early)
    ctx.result["approach_observation"] = early["status"]
    print("DEPTH early", early["accepted"], early["status"], flush=True)
    if not early["accepted"]:
        # A second resolution for an unknown scene, still at rest, no motion on a miss.

        early = approach_scan(
            ctx.raycaster,
            ctx.output / "early_again",
            bp,
            br,
            xy,
            ctx.plan["asset"],
            ctx.plan["object_yaw_deg"],
            retry=True,
        )
        ctx.save("early_again.json", early)
        print("DEPTH early again", early["accepted"], early["status"], flush=True)
        if not early["accepted"]:
            raise Stop("approach is unknown; target not confirmed")
    loc = early["estimate"]
    ctx.result["identified"] = loc["asset"]
    prior_shift = math.dist(loc["xy"], xy)
    ctx.result["obstacle_change_m"] = prior_shift
    preview = initial_path(ctx.plan, ctx.layerfile, loc["xy"], loc["yaw"], bp[:2])
    ctx.save("detour_fresh.json", preview)
    if preview["free"]:
        ctx.result["decision"] = "detour"
        ctx.result["bypass_observation"] = loc["xy"]
        print("DECIDE detour visible bypass", flush=True)
        finish_drive(ctx, preview["route"], ctx.standby)
        return
    if ctx.strategy == "detour":
        ctx.result["decision"] = "stop_no_bypass"
        raise Stop("no bypass in guarded static map")
    if prior_shift > 0.035:
        raise Stop("stale docking pose and no bypass")
    ctx.boundary("navigate_to_bay")
    ctx.follow(ctx.standby, remainder, ctx.dock_yaw)
    ctx.drive_to(ctx.standby, ctx.plan["unfold_xy"], ctx.dock_yaw, 0.045, 0.0012, 12.0)
    ctx.pause(ctx.standby, 0.6)
    ctx.boundary("identify")
    first = observe(ctx, "bay_scan", xy)
    found = None
    if first["accepted"]:
        loc = first["estimate"]
        xy = np.array(loc["xy"])
        ctx.result["identified"] = loc["asset"]
        detour = initial_path(ctx.plan, ctx.layerfile, xy, loc["yaw"], ctx.measure()[0][:2])
        ctx.save("detour_live.json", detour)
        if detour["free"]:
            ctx.result["decision"] = "detour"
            finish_drive(ctx, detour["route"], ctx.standby)
            return
    else:
        # Never use a miss as free space. Search the local window for a raised pair independently of the planned bay.
        bp, br, _ = ctx.measure()
        from ..sensing.nearby import recover

        found = recover(
            ctx.raycaster, ctx.output / "reacquire", bp, br, xy, ctx.plan["asset"], ctx.plan["object_yaw_deg"]
        )
        print("DEPTH recovered", found.get("status"), found.get("accepted"), flush=True)
        ctx.save("reacquired.json", found)
        if found["accepted"]:
            loc = found["estimate"]
            ctx.result["identified"] = loc["asset"]
            detour = initial_path(ctx.plan, ctx.layerfile, loc["xy"], loc["yaw"], bp[:2])
            ctx.save("detour_shifted.json", detour)
            if detour["free"]:
                ctx.result["decision"] = "detour"
                ctx.result["bypass_observation"] = loc["xy"]
                finish_drive(ctx, detour["route"], ctx.standby)
                return
    if ctx.strategy == "detour":
        ctx.result["decision"] = "stop_no_bypass"
        raise Stop("no bypass in guarded static map")
    if found and found.get("accepted") and math.dist(found["estimate"]["xy"], ctx.plan["expected_xy"]) > 0.035:
        raise Stop("obstacle outside service envelope and no bypass")
    ctx.boundary("unfold")
    ctx.change([ctx.standby, ctx.open_pose], 22.0)
    ctx.pause(ctx.open_pose, 0.8)
    ctx.boundary("approach")
    ctx.follow(ctx.open_pose, ctx.plan["open_path"], ctx.dock_yaw, 0.083)
    ctx.drive_to(ctx.open_pose, ctx.plan["stand"], ctx.dock_yaw, 0.045, 0.001, 12.0)
    ctx.pause(ctx.open_pose, 0.6)
    ctx.boundary("dock")
    ctx.drive_to(ctx.open_pose, ctx.plan["pick"], ctx.dock_yaw, 0.042, 0.0006, 15.0)
    ctx.pause(ctx.open_pose, 1.15)
    ctx.boundary("verify_target")
    before = check(ctx, "pre_scan", ctx.plan["expected_xy"])
    ctx.result["identified"] = before["estimate"]["asset"]
    if ctx.frames[-1]["fingers"]:
        raise Stop("early finger contact")
    if not ctx.checked_release:
        raise Stop("no exit after relocation")
    return before


def test_slide(ctx: Robot, before, surface, trial_first):
    ctx.boundary("test_slide")
    ray = Compare(ctx.raycaster, before["estimate"]["xy"], ctx.dock_yaw)
    snap = ray.scan(ray.center)
    x0 = ctx.measure()[0][:2]
    goal = toward(x0, ctx.plan["drop"], 0.012)
    at_goal = True
    try:
        at_goal = bool(ctx.drive_to(surface, goal, ctx.dock_yaw, 0.012, 0.0008, 7.0))
    except Stop as ex:
        if not str(ex).startswith("precision docking timeout"):
            raise
        at_goal = False
        print("OBS planar command stalled", ex, flush=True)
    ctx.pause(surface, 0.6)
    y = ray.scan(ray.center)
    contact = sum(bilateral(t) for t in ctx.frames[-10:]) / 10.0
    check = ray.assess(snap, y, goal - x0, contact)
    check.update(before=snap, after=y, probe_base_m=vec(ctx.measure()[0][:2] - x0), actually_reached=at_goal)
    if not at_goal:
        check["optical_pass_before_veto"] = bool(check["success"])
        check["success"] = False
        check["reason"] = "planar test failed to reach target"

    tracking = progress_check(check, check["probe_base_m"], goal - x0)
    check.update(following=tracking, success=tracking["proceed"])
    print("OBS follows", tracking, flush=True)
    # A lag on the first action prompts a lift test. If a lift has already
    # been ruled out, one guarded, newly observed horizontal stroke may
    # instead establish consistent motion at the revised orientation.
    if allow_confirmation(
        tracking,
        lifted_first=not trial_first,
        limited=bool(ctx.result.get("limited_vertical_probe")),
        reached=at_goal,
        contact=contact,
    ):
        ctx.boundary("confirm_slide")
        shifted = np.asarray(before["estimate"]["xy"]) + np.asarray(check["edge_motion"]["delta_xy"])
        second_sensor = Compare(ctx.raycaster, shifted, ctx.dock_yaw)
        opening = second_sensor.scan(shifted)
        base2 = ctx.measure()[0][:2]
        aim2 = toward(base2, ctx.plan["drop"], 0.012)
        try:
            ok2 = bool(ctx.drive_to(surface, aim2, ctx.dock_yaw, 0.012, 0.0008, 7.0))
        except Stop as ex:
            if not str(ex).startswith("precision docking timeout"):
                raise
            ok2 = False
        ctx.pause(surface, 0.6)
        final = second_sensor.scan(shifted)
        tips2 = sum(bilateral(x) for x in ctx.frames[-10:]) / 10.0
        proof = second_sensor.assess(opening, final, aim2 - base2, tips2)
        motion2 = vec(ctx.measure()[0][:2] - base2)
        final_gate = progress_check(proof, motion2, aim2 - base2)
        check["second_trial"] = dict(
            edge=proof,
            base_move=motion2,
            command=vec(aim2 - base2),
            at_goal=ok2,
            initial=opening,
            final=final,
            following=final_gate,
        )
        check["success"] = bool(ok2 and final_gate["proceed"] and tips2 >= 0.80)
        print("OBS second ground stroke", ok2, final_gate, check["success"], flush=True)
    ctx.save("slide_feedback.json", check)
    print("ACTIVE_PROBE planar", check.get("forward_m"), check.get("lateral_m"), contact, check["success"], flush=True)
    return check


def test_lift(ctx: Robot, before, pin):
    ctx.boundary("active_weigh")
    xy_test = np.array(before["estimate"]["xy"])
    if (ctx.output / "slide_feedback.json").is_file():
        sensed = json.loads((ctx.output / "slide_feedback.json").read_text())["edge_motion"]
        if sensed.get("accepted") and np.linalg.norm(sensed["delta_xy"]) <= 0.022:
            xy_test = xy_test + np.array(sensed["delta_xy"])
    return constrained_probe(ctx, xy_test, pin, ctx.strategy)


def prepare_alternative(ctx: Robot, pin, surface):
    if ctx.result.get("limited_vertical_probe"):
        from ..planning.switch_target import adapt

        revised, proposal = adapt(ctx.plan, ctx.layerfile)
        ctx.save("alternative.json", proposal)
        if proposal["changed"]:
            ctx.save("before_alternative.json", dict(ctx.plan))
            ctx.plan.update(revised)
            ctx.save("execution_plan.json", ctx.plan)
            print(
                "OBS change of ground stroke",
                proposal["initial_ratio"],
                proposal["ratio"],
                ctx.plan["landing"],
                flush=True,
            )
    ctx.boundary("test_slide")
    ctx.change([pin, surface], 2.0)
    ctx.pause(surface, 0.6)


def choose_transfer(ctx: Robot, before, pin):
    """Commit only after the selected probes have produced acceptable feedback."""
    if ctx.strategy in ("direct", "direct_slide"):
        choice = dict(measured=False, action="carry" if ctx.strategy == "direct" else "push", reason="fixed action")
        return choice, None
    order = choose(ctx.plan["landing"], before["estimate"]["xy"], before["estimate"]["yaw"])
    trial_first = order["first"] == "lateral" if ctx.strategy == "auto" else ctx.strategy == "economy"
    order["applied"] = "lateral" if trial_first else "lift"
    order["free_choice"] = ctx.strategy == "auto"
    ctx.save("probe_order.json", order)
    print("OBS probe selection", order["applied"], round(order["angle_to_handle_axis_deg"], 3), flush=True)
    surface = ctx.closed.copy()
    choice, trial, at_surface = decide(
        order["applied"],
        slide=lambda: test_slide(ctx, before, surface, trial_first),
        lift=lambda: test_lift(ctx, before, pin),
        prepare_slide=lambda: prepare_alternative(ctx, pin, surface),
    )
    ctx.result["probe"] = trial
    return choice, surface if at_surface else None


def clear_and_resume(ctx: Robot, before):
    ctx.boundary("lean")
    ctx.change([ctx.open_pose, ctx.ready_pose], 13.0)
    ctx.pause(ctx.ready_pose, 1.1)
    if ctx.frames[-1]["fingers"]:
        raise Stop("pre-grasp contact")
    seq, idx = live_reach(ctx, before["estimate"])
    ctx.result["pinch_frames"] = sum(bilateral(t) for t in ctx.frames[-20:])
    if ctx.result["pinch_frames"] < 5:
        raise Stop("no bilateral contact before lift")
    pin = ctx.closed + 0.6 * (ctx.lifted[1] - ctx.closed)
    choice, extra = choose_transfer(ctx, before, pin)
    release_clearance = 0.0
    ctx.result["decision"] = choice["action"]
    ctx.save("decision.json", choice)
    print("DECIDE", choice["action"], choice["reason"], flush=True)
    if choice["action"] == "defer":
        ctx.boundary("decline")
        ctx.change([extra if extra is not None else pin, ctx.closed], 2.0)
        ctx.change([ctx.closed, ctx.touch], 3.5)
        ctx.pause(ctx.touch, 0.5)
        undo_reach(ctx, seq, idx)
        ctx.pause(ctx.ready_pose, 0.5)
        raise Stop("no verified motion and no detour")
    if choice["action"] == "carry":
        ctx.boundary("lift")
        ctx.change(([pin] + ctx.lifted[1:]) if ctx.strategy != "direct" else ctx.lifted, 16.2)
        ctx.boundary("hold")
        ctx.pause(ctx.held, 3.1)
        ctx.result["hold_min_m"] = min(t["object"][2] - ctx.reference_z for t in ctx.frames[-60:])
        ctx.result["hold_both_frames"] = sum(bilateral(t) for t in ctx.frames[-60:])
        if ctx.result["hold_min_m"] < 0.15 or ctx.result["hold_both_frames"] < 30:
            raise Stop("unstable three-second hold")
        ctx.boundary("carry")
        ctx.drive_to(ctx.held, ctx.plan["drop"], ctx.dock_yaw, 0.045, 0.0012, 15.0 + 2 * ctx.plan["distance_m"] / 0.045)
        ctx.pause(ctx.held, 1.2)
        if min(x["object"][2] - ctx.reference_z for x in ctx.frames[-18:]) < 0.13:
            raise Stop("dropped during transport")
        ctx.boundary("lower_load")
        release_clearance = compliant_putdown(ctx)
    else:
        small = ctx.closed.copy()
        if extra is None:
            ctx.change([ctx.closed, small], 1.8)
        ctx.boundary("push")
        ctx.drive_to(small, ctx.plan["drop"], ctx.dock_yaw, 0.034, 0.0012, 15.0 + 2 * ctx.plan["distance_m"] / 0.034)
        ctx.pause(small, 0.7)
    ctx.boundary("release")
    ctx.change([ctx.closed, ctx.touch], 3.5)
    ctx.pause(ctx.touch, 1.0)
    ctx.boundary("raise_hands")
    undo_reach(ctx, seq, idx, release_clearance)
    ctx.pause(ctx.ready_pose, 0.6)
    if ctx.frames[-1]["fingers"]:
        raise Stop("finger contact after lift-off")
    ctx.boundary("stand_upright")
    ctx.change([ctx.ready_pose, ctx.open_pose], 13.0)
    ctx.pause(ctx.open_pose, 1.4)
    ctx.boundary("verify_release")
    after = check(ctx, "post_scan", ctx.plan["landing"])
    ctx.save("accepted_pose.json", after)
    back = replan(ctx.plan, ctx.layerfile, after, ctx.measure()[0])
    ctx.save("replan.json", back)
    if not back["found"]:
        raise Stop("no feasible retreat after measurement")
    ctx.boundary("withdraw")
    ctx.drive_to(ctx.open_pose, back["retreat"], ctx.dock_yaw, 0.042, 0.0014, 14.0)
    ctx.pause(ctx.open_pose, 0.6)
    ctx.boundary("to_fold_bay")
    ctx.follow(ctx.open_pose, back["to_fold"], ctx.dock_yaw, 0.085)
    ctx.drive_to(ctx.open_pose, back["fold_xy"], ctx.dock_yaw, 0.035, 0.001, 12.0)
    ctx.pause(ctx.open_pose, 0.55)
    ctx.boundary("fold")
    ctx.change([ctx.open_pose, ctx.standby], 22.0)
    ctx.pause(ctx.standby, 1.0)
    finish_drive(ctx, back["exit"], ctx.standby)


def finish_drive(ctx: Robot, route, q):
    if (ctx.output / "accepted_pose.json").is_file():
        from ..planning.bridge import connect
        from ..planning.corner import turn
        from ..planning.track_spread import amend
        from ..planning.wheel_tracks import guided

        pose = json.loads((ctx.output / "accepted_pose.json").read_text())["estimate"]
        shifted = guided(route, ctx.layerfile, pose, ctx.plan)
        route = shifted if "edge_plan" in shifted else turn(route, ctx.layerfile, pose)
        route = straighten_end(route, ctx.layerfile, pose)
        route = amend(route, ctx.layerfile, pose, ctx.plan)
        route = connect(route, ctx.layerfile, pose, ctx.plan)
        ctx.save("navigated.json", route)
    elif ctx.result.get("decision") == "detour":
        ctx.result["policy_observation"] = "verified range-only detour before arm deployment"
        from ..planning.track_spread import amend
        from ..planning.wheel_tracks import guided

        for name in ("early_again", "early", "bay_scan", "reacquired"):
            f = ctx.output / (name + ".json")
            if f.exists():
                rec = json.loads(f.read_text())
                if rec.get("accepted"):
                    detected = rec["estimate"]
                    route = guided(route, ctx.layerfile, detected, ctx.plan)
                    route = straighten_end(route, ctx.layerfile, detected)
                    route = amend(route, ctx.layerfile, detected, ctx.plan)
                    ctx.save("navigated.json", route)
                    break
    ctx.boundary("exit")
    ctx.follow(q, route, ctx.dock_yaw, 0.118)
    ctx.drive_to(q, ctx.plan["goal"], ctx.dock_yaw, 0.05, 0.006, 12.0)
    ctx.boundary("rest")
    ctx.pause(q, 2.2)
    ctx.result["goal_error_m"] = math.dist(ctx.frames[-1]["base"][:2], ctx.task["goal_position_m"][:2])
    ctx.result["landing_error_m"] = math.dist(ctx.frames[-1]["object"][:2], ctx.plan["landing"])
    ctx.result["lift_m"] = max(t["object"][2] for t in ctx.frames) - ctx.reference_z
    if len(ctx.frames) < 20 or max(f["speed"] for f in ctx.frames[-20:]) >= 0.012:
        raise Stop("base did not settle")
    if ctx.result["goal_error_m"] > 0.055:
        raise Stop("missed the navigation goal")
    ctx.boundary("done")
    ctx.result["complete"] = True


def execute(ctx: Robot) -> None:
    """Keep navigation, interaction, release and departure on the same physics clock."""
    observation = approach(ctx)
    if observation is not None:
        clear_and_resume(ctx, observation)
