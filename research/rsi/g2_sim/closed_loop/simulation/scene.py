"""Load and validate a single continuous simulated world.

Fixture setup and ground-truth contact monitoring live here. Neither is passed
as a movability label to the policy. All Isaac imports must follow app startup.
"""

from __future__ import annotations

import json
import math

import numpy as np

from .motion import DT, Stop, wrap
from .robot import Robot

TORSO_LIMITS_NM = (120.0, 300.0, 120.0, 50.0, 50.0)


def _stage(ctx: Robot):
    import omni.usd
    from omni.isaac.core.utils.types import ArticulationAction
    from pxr import PhysicsSchemaTools, UsdGeom, UsdPhysics

    ctx.schema_tools = PhysicsSchemaTools
    ctx.action_type = ArticulationAction
    omni.usd.get_context().open_stage(str(ctx.runtime / "visual03.usdc"))
    ctx.stage = omni.usd.get_context().get_stage()
    from ..sensing.visible_room import classify

    visibility = classify(ctx.stage)
    target_json = json.loads((ctx.runtime / "visual03.json").read_text())
    assert ctx.result["overlay"] == target_json["sha"]
    assert (
        visibility.get("baskets_visible", 0) == 9
        and visibility["environment_visible"] == target_json["after"]["environment_visible"]
    )
    ctx.result["visibility"] = visibility
    ctx.result["visual_proof"] = "Segmentation and depth recorded after inference, never used for the action"
    ctx.save("render_check.json", visibility)
    print("OBS visible", visibility, flush=True)
    # The mobile overlay imports /robot, not the sibling /World/Light prim.
    # Restore the same dome as the ACT training asset, without any local target lights.
    from pxr import UsdLux

    assert not any(p.HasAPI(UsdLux.LightAPI) for p in ctx.stage.Traverse())
    dome = UsdLux.DomeLight.Define(ctx.stage, "/World/Light")
    dome.CreateIntensityAttr(1000.0)
    ctx.result["inspection_lamp"] = dict(
        kind="DomeLight", intensity=1000.0, derived_from="g2_contact_inertia_fixed.usdc /World/Light"
    )

    # Associate the monitored body by proximity.
    cache = UsdGeom.XformCache()
    actors = ["/World/Objects/O0" + i for i in "123"]

    def assigned_distance(key):
        measured = cache.GetLocalToWorldTransform(ctx.stage.GetPrimAtPath(key)).ExtractTranslation()
        return math.dist([float(measured[0]), float(measured[1])], ctx.plan["expected_xy"])

    order = sorted(actors, key=assigned_distance)
    ctx.target_path = order[0]
    assert assigned_distance(ctx.target_path) < 0.035 and assigned_distance(order[1]) > 0.25
    ctx.result["instrumented_actor"] = ctx.target_path.split("/")[-1]
    ctx.result["other_actors"] = [p.split("/")[-1] for p in order[1:]]
    assert all(
        UsdPhysics.RigidBodyAPI(ctx.stage.GetPrimAtPath("/World/Objects/O0" + n)).GetRigidBodyEnabledAttr().Get()
        for n in "123"
    )
    objprim = ctx.stage.GetPrimAtPath(ctx.target_path)
    assert UsdPhysics.RigidBodyAPI(objprim).GetRigidBodyEnabledAttr().Get()
    assert not UsdPhysics.RigidBodyAPI(objprim).GetKinematicEnabledAttr().Get()
    assert float(UsdPhysics.MassAPI(objprim).GetMassAttr().Get()) == 1.0
    ctx.result["mass_kg"] = 1.0
    if ctx.world_mode == "heavy":
        mapi = UsdPhysics.MassAPI(objprim)
        mapi.GetMassAttr().Set(4.0)
        diagonal = mapi.GetDiagonalInertiaAttr().Get()
        if diagonal is not None and min(diagonal) > 0:
            mapi.GetDiagonalInertiaAttr().Set(4.0 * diagonal)
        ctx.result["mass_kg"] = 4.0
    from .environment_case import preset

    ctx.fixture_source = ctx.plan
    if ctx.world_mode == "clear":
        from ..planning.sweep_route import lateral as initial_lateral

        ctx.fixture_source = initial_lateral(ctx.plan, ctx.layerfile)
        ctx.save("fixture_plan.json", ctx.fixture_source)
    preset(objprim, ctx.world_mode, ctx.fixture_source, ctx.result, ctx.stage)
    ctx.result["support_profile"] = dict(
        name=ctx.profile_mode,
        extra=(ctx.profile_mode != "urdf"),
        torso_caps=list(TORSO_LIMITS_NM),
    )

    return objprim, order


def _physics(ctx: Robot, objprim, order):
    import omni.physx
    from omni.isaac.core import World
    from omni.isaac.core.articulations import Articulation
    from omni.isaac.core.prims import RigidPrim
    from pxr import PhysxSchema, UsdGeom, UsdPhysics

    ctx.net_force = {}
    ctx.result["touchdown_algorithm"] = "rate_and_deflection"
    ctx.result["convention"] = (
        "ACT approach, registered wrist edges and depth, symmetric inclined grip, Cartesian lift and feedback placement"
    )
    ctx.result["solver_position_velocity_iterations"] = [32, 8]
    bodyapi = PhysxSchema.PhysxRigidBodyAPI.Apply(objprim)
    bodyapi.CreateSolverPositionIterationCountAttr(32)
    bodyapi.CreateSolverVelocityIterationCountAttr(8)
    for prim in ctx.stage.Traverse():
        if str(prim.GetPath()).startswith("/robot/") and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
    PhysxSchema.PhysxContactReportAPI.Apply(objprim).CreateThresholdAttr(0.0)
    ctx.floor_events = []
    ctx.step_hits = []
    ctx.tip_audit = []
    ctx.audit_errors = []
    ctx.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(ctx.on_contact)
    for _ in range(4):
        ctx.app.update()
    ctx.world = World(physics_dt=DT, rendering_dt=1 / 30, stage_units_in_meters=1.0)
    ctx_physics = ctx.world.get_physics_context()
    initial_stabilization = bool(ctx_physics.is_stablization_enabled())
    ctx_physics.enable_stablization(False)
    ctx.robot = ctx.world.scene.add(Articulation("/robot", name="g2"))
    ctx.target = ctx.world.scene.add(RigidPrim(ctx.target_path, name="target"))
    ctx.rest = [ctx.world.scene.add(RigidPrim(n, name=n.split("/")[-1])) for n in order[1:]]
    ctx.initial = np.r_[ctx.task["start_position_m"][:2], 0.04]
    ctx.heading = ctx.task["start_yaw_rad"]
    ctx.robot.set_default_state(
        position=ctx.initial, orientation=np.array([math.cos(ctx.heading / 2), 0, 0, math.sin(ctx.heading / 2)])
    )
    ctx.world.reset()
    scene_info = dict(
        default_extra_pass=initial_stabilization,
        stabilization=bool(ctx_physics.is_stablization_enabled()),
        solver=ctx_physics.get_solver_type(),
        gravity=[float(x) for x in ctx_physics.get_gravity()[0]],
        g=float(ctx_physics.get_gravity()[1]),
        meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(ctx.stage)),
        resolved_dt=float(ctx.world.get_physics_dt()),
    )
    ctx.result["physics_scene"] = scene_info
    ctx.save("scene_option.json", scene_info)
    print("CHECK_SCENE", scene_info, flush=True)
    assert (
        not scene_info["stabilization"]
        and abs(scene_info["g"] - 9.81) < 1.0e-4
        and np.allclose(scene_info["gravity"], [0.0, 0.0, -1.0])
    )
    assert abs(scene_info["meters_per_unit"] - 1.0) < 1.0e-5 and abs(scene_info["resolved_dt"] - DT) < 1.0e-6
    assert abs(float(ctx.target.get_mass()) - ctx.result["mass_kg"]) < 0.00001


def gains(name: str, joint: dict, wheel: bool, body: bool) -> tuple[float, float, float]:
    """Use the actuator effort limit except for the declared simulated torso support."""
    if joint["mimic"]:
        return 0.0, 0.0, 0.0
    if body:
        return 100000.0, 5000.0, TORSO_LIMITS_NM[int(name[-1]) - 1]
    if wheel:
        return 0.0, 100.0, joint["effort"]
    if "gripper" in name:
        return 40.0, 4.0, min(2.0, joint["effort"])
    return 1000.0, 100.0, joint["effort"]


def _drives(ctx: Robot) -> None:
    from fast_gravity_compensation import GravityCompensation
    from g2_kinematics import Kinematics

    ctx.names = ctx.robot.dof_names
    ctx.kinematics = Kinematics(ctx.profile / "generated/g2_crs_omnipicker.urdf")
    ctx.gravity = GravityCompensation()
    ctx.standby = ctx.vector(json.loads((ctx.runtime / "pose.json").read_text()))
    ctx.robot.set_joint_positions(ctx.standby)
    ctx.robot.set_joint_velocities(np.zeros(len(ctx.names)))
    ctx.wheels = [i for i, n in enumerate(ctx.names) if "wheel" in n and n.endswith("joint2")]
    ctx.steer = [
        next(
            j
            for j, m in enumerate(ctx.names)
            if m.split("_", 1)[1] == ctx.names[i].split("_", 1)[1].replace("joint2", "joint1")
        )
        for i in ctx.wheels
    ]
    assert len(ctx.wheels) == len(ctx.steer) == 4
    ctx.active = np.array(
        [i for i, n in enumerate(ctx.names) if not ctx.kinematics.by_name[n]["mimic"] and i not in ctx.wheels]
    )
    ctx.arms = [i for i, n in enumerate(ctx.names) if not ctx.kinematics.by_name[n]["mimic"] and "arm_" in n]
    ctx.body = [i for i, n in enumerate(ctx.names) if "body_joint" in n]

    weights = [gains(n, ctx.kinematics.by_name[n], i in ctx.wheels, i in ctx.body) for i, n in enumerate(ctx.names)]
    ctx.kp, ctx.kd, ctx.effort_limits = np.array(weights).T
    ctx.robot.get_articulation_controller().set_gains(kps=ctx.kp, kds=ctx.kd)
    ctx.robot._articulation_view.set_max_efforts(ctx.effort_limits[None, :])
    ctx.save("drives.json", {n: list(map(float, w)) for n, w in zip(ctx.names, weights)})
    ctx.clock0 = ctx.world.current_time
    ctx.start_index = ctx.world.current_time_step_index
    ctx.peak_torque = 0.0
    ctx.contact_poses = []
    ctx.tip_ids = {
        n: i for i, n in enumerate(ctx.robot._articulation_view.body_names) if "gripper_" in n and n.endswith("_link4")
    }
    ctx.result["contact_link_ids"] = ctx.tip_ids
    if len(ctx.tip_ids) != 4:
        ctx.audit_errors.append("unexpected fingertip list")


def _settle(ctx: Robot) -> None:
    import omni.physx

    from .environment_case import check_preset

    ctx.result["step_origin"] = {"index": int(ctx.start_index), "time": float(ctx.clock0)}
    ctx.boundary("settle")
    ctx.pause(ctx.standby, 1.4)
    if (
        np.linalg.norm(np.asarray(ctx.frames[-1]["base"][:2]) - ctx.initial[:2]) > 0.015
        or abs(wrap(ctx.frames[-1]["yaw"] - ctx.heading)) > 0.02
    ):
        raise Stop("incorrect original pose")
    settled = ctx.frames[-1]
    check_preset(settled, ctx.world_mode, ctx.result)
    ctx.reference_z = settled["object"][2]
    ctx.result["initial_rest"] = settled["object"]
    ctx.result["initial_association_residual_m"] = math.dist(settled["object"][:2], ctx.plan["expected_xy"])
    if ctx.world_mode in ("original", "retained", "level") and ctx.result["initial_association_residual_m"] > 0.035:
        raise Stop("association check after initial settling")
    ctx.result["local_confirmation"] = (
        "basket-local-v2 with independent two-handle resolution of broad orientation only"
    )
    ctx.raycaster = omni.physx.get_physx_scene_query_interface()
    ctx.dock_yaw = wrap(math.radians(ctx.plan["base_yaw_deg"]))


def _prepare_motion(ctx: Robot) -> None:
    from ..planning.nav_world import fixed_plan

    ctx.open_pose, ctx.ready_pose, ctx.touch, ctx.closed = [
        ctx.vector(ctx.motion[k]) for k in ("open", "pre", "touch", "close")
    ]
    ctx.lifted = [ctx.closed] + [ctx.vector(z) for z in ctx.motion["lift"]]
    ctx.held = ctx.lifted[-1]
    assert np.allclose(ctx.standby, ctx.vector(ctx.motion["standby"])) and len(ctx.lifted) == 9
    ctx.arm_home = json.loads((ctx.data_root / "assets/act_home.json").read_text())
    ctx.open_pose = ctx.vector(ctx.arm_home["upright"])
    ctx.ready_pose = ctx.vector(ctx.arm_home["ready"])
    assert np.allclose(ctx.standby, ctx.vector(ctx.arm_home["standby"]))
    assert abs(math.dist(ctx.plan["pick"], ctx.plan["expected_xy"]) - 0.62248) < 0.001
    from ..planning.sweep_route import lateral

    ctx.plan = lateral(ctx.plan, ctx.layerfile)
    if "former_target" in ctx.plan:
        ctx.result["lateral_transfer"] = True
    ctx.save("execution_plan.json", ctx.plan)
    if ctx.world_mode == "clear":
        assert math.dist(ctx.fixture_source["landing"], ctx.plan["landing"]) < 1.0e-7
    ctx.checked_release = fixed_plan(ctx.plan, ctx.layerfile)


def prepare(ctx: Robot) -> None:
    """Set up physics, validate feedback and plan a retreat before deploying either arm."""
    if hasattr(ctx, "world"):
        raise RuntimeError("Episode already initialized")
    prim, order = _stage(ctx)
    _physics(ctx, prim, order)
    _drives(ctx)
    _settle(ctx)
    _prepare_motion(ctx)
