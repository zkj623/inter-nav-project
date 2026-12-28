"""Construct a physical counterfactual before initialization. This module is not available to the policy."""

import math


def preset(prim, world_mode, plan, result, stage):
    from pxr import Gf, UsdGeom, UsdPhysics

    pos = prim.GetAttribute("xformOp:translate:benchmark")
    assert pos.IsValid()
    x, y, z = map(float, pos.Get())
    result["scenario_request"] = world_mode
    # Simulated low-headroom fixture. No drive, no actuator and no constraint on
    # horizontal motion. All DOFs other than world-axis Z are free, including yaw.
    # The repository spawns the dynamic basket 15 mm above the floor.
    # Use the same 0.1 mm initialization as the bolted fixture for BOTH experimental arms,
    # so the height ceiling never starts in a violated state.
    if world_mode in ("level", "retained"):
        assert pos.Set(Gf.Vec3d(x, y, 0.0001))
        result["preset_m"] = [x, y, 0.0001]
        if world_mode == "level":
            return
        v = UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation()
        joint = UsdPhysics.Joint.Define(stage, "/World/Retainer")
        joint.CreateBody1Rel().SetTargets([prim.GetPath()])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(float(v[0]), float(v[1]), 0.0))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))
        joint.CreateCollisionEnabledAttr().Set(True)
        joint.CreateExcludeFromArticulationAttr().Set(True)
        joint.CreateJointEnabledAttr().Set(True)
        stop = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), UsdPhysics.Tokens.transZ)
        stop.CreateLowAttr().Set(-0.020)
        stop.CreateHighAttr().Set(0.002)
        result["fixture"] = dict(
            type="passive world z travel limit",
            body=str(prim.GetPath()),
            z_lo=float(stop.GetLowAttr().Get()),
            z_hi=float(stop.GetHighAttr().Get()),
            enabled=bool(joint.GetJointEnabledAttr().Get()),
            applied=list(joint.GetPrim().GetAppliedSchemas()),
            label="experimental fixture, not an official environment or an original configuration",
        )
        print("CHECK_FIXTURE", result["fixture"], flush=True)
        return
    if world_mode not in ("clear", "fixed", "drift", "drift_neg"):
        return
    # Change only the target's initial transform here, before spawning any PhysX body.
    if world_mode == "clear":
        x, y = plan["landing"]
    elif world_mode in ("drift", "drift_neg"):
        r = math.radians(plan["base_yaw_deg"])
        offset = 0.008 if world_mode == "drift" else -0.008
        x -= offset * math.sin(r)
        y += offset * math.cos(r)
        result["applied_lateral_m"] = offset
    elif world_mode == "fixed":
        z = 0.0001
        UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Set(True)
    ok = pos.Set(Gf.Vec3d(x, y, z))
    assert ok
    placed = UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation()
    assert math.dist(list(placed), [x, y, z]) < 0.00001
    result["preset_m"] = [float(x), float(y), float(z)]


def check_preset(home, mode, result):
    if "preset_m" not in result:
        return
    gap = float(math.dist(result["preset_m"][:2], home["object"][:2]))
    result["setup_error_m"] = gap
    if gap > 0.01:
        raise ValueError("scenario initialization mismatch")
