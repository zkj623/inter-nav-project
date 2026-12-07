"""Placement, clearance and handoff on the recorded T02 turning maps."""
import math
from pathlib import Path

import numpy as np

from grutopia_extension.interactive_navigation.go2_turn_response import stepping_arc_clear
from grutopia_extension.interactive_navigation.go2_voronoi_navigation import body_translation_recovery_clear
from grutopia_extension.interactive_navigation.local_staging_control import LocalStagingControl
from grutopia_extension.interactive_navigation.local_turn_maneuver import LocalTurnManeuver, turn_placement_clear
from grutopia_extension.interactive_navigation.side_push_navigation import SidePushPlanner
from grutopia_extension.interactive_navigation.smooth_go2_navigation import VelocitySlewLimiter


def recorded_turn(scene):
    path = Path(__file__).parent / 'fixtures' / f'go2_qualified_t02_{scene}.npz'
    with np.load(path) as recorded:
        data = dict(recorded)
    planner = SidePushPlanner(data['free'].copy(), data['limits'], resolution=.05)
    planner.box_free = data['box_free'].copy()
    planner.planning_observed = data['observed'].copy()
    planner.planning_scope = 'local'
    planner.navigation_route_radius = .30
    planner.navigation_half_width = .22
    planner.full_navigation_footprint = True
    planner.layered_local_control = True
    return data, planner, data['position'], float(data['heading']), float(data['goal_heading'])


def test_grid_boundary_cannot_hide_unclear_neighbor_cells():
    a,p,pos,heading,goal=recorded_turn('placement_boundary')
    for perturb in [-1e-12,0.,1e-12]:
        assert not turn_placement_clear(p,[],a['old_target']+perturb,heading,goal,.05)
    assert turn_placement_clear(p,[],pos,heading,goal,.025)

def test_recorded_near_target_pose_turns_after_measured_stop_instead_of_micro_chasing():
    a,p,pos,heading,goal=recorded_turn('placement_boundary');control=LocalStagingControl(pos,heading,goal,p,[],0.)
    assert not control.failed
    limiter=VelocitySlewLimiter();limiter.policy_command=np.zeros(3)
    for now in [.01,.02,.3,.31]:command,state=control.update(pos,heading,p,[],limiter,now)
    assert state['staging_phase']=='staging_turn' and state['turn_placement_latched']
    assert state['turn_clearance_margin_m']>=.025 and abs(command[2])==1. and np.linalg.norm(command[:2])<1e-9
    assert np.array_equal(p.free,a['free']) and np.array_equal(p.planning_observed,a['observed'])


def test_actual_t02_small_turning_pocket_is_found_without_relaxing_geometry():
    a,p,position,heading,goal=recorded_turn('turn_pocket')
    selector=LocalTurnManeuver(goal)
    target=selector._select_stage(p,[],position,heading,require_stepping_arc=True,require_stable_placement=True)
    assert target is not None, 'Recorded T02 has a reachable 10cm turning pocket'
    assert np.linalg.norm(target-position)<=.8 and selector.stage_margin>=.025
    assert turn_placement_clear(p,[],target,heading,goal,selector.stage_margin)
    assert body_translation_recovery_clear(p,[],position,heading,target)
    assert stepping_arc_clear(p,[],target,heading,1.)
    assert np.array_equal(p.free,a['free']) and np.array_equal(p.planning_observed,a['observed'])


def test_actual_t02_can_prepare_heading_before_translation_without_map_changes():
    a,p,pos,heading,goal=recorded_turn('prepare_turn');stage=LocalStagingControl(pos,heading,goal,p,[],10.)
    assert not stage.failed, 'A safe preparation turn unlocks the recorded narrow-space maneuver'
    plan=stage.escape_plan;assert plan is not None
    assert np.allclose(stage.target,pos) and np.linalg.norm(plan['target']-pos)<=.8 and plan['margin']>=.025
    assert turn_placement_clear(p,[],pos,heading,stage.goal_heading,plan['margin'])
    assert stepping_arc_clear(p,[],pos,heading,math.copysign(1.,stage.goal_heading-heading))
    for offset in [-.12,0.,.12]:
        actual=stage.goal_heading+offset;end=actual+(goal-actual+math.pi)%(2*math.pi)-math.pi
        assert body_translation_recovery_clear(p,[],pos,actual,plan['target'])
        assert turn_placement_clear(p,[],plan['target'],actual,end,plan['margin'])
    assert np.array_equal(p.free,a['free']) and np.array_equal(p.planning_observed,a['observed'])

def test_preparation_handoff_waits_for_stop_and_keeps_original_deadline():
    a,p,pos,heading,goal=recorded_turn('prepare_turn');stage=LocalStagingControl(pos,heading,goal,p,[],10.)
    assert not stage.failed
    prepared=stage.goal_heading;stage.phase='staging_turn_brake'
    limiter=VelocitySlewLimiter();limiter.policy_command=np.zeros(3);limiter.measured=np.array([.10,0.,0.])
    stage.update(pos,prepared,p,[],limiter,11.);assert stage.escape_plan is not None
    limiter.measured[:]=0.;stage.update(pos,prepared,p,[],limiter,11.1)
    command,state=stage.update(pos,prepared,p,[],limiter,11.31)
    assert state['preparatory_turn_completed'] and stage.escape_plan is None and stage.phase=='staging_move'
    assert abs((stage.goal_heading-goal+math.pi)%(2*math.pi)-math.pi)<1e-9
    assert stage.started==10. and np.array_equal(stage.origin,pos)
    assert body_translation_recovery_clear(p,[],pos,prepared,stage.target)
    command,state=stage.update(pos,prepared,p,[],limiter,30.01)
    assert stage.failed and state['staging_failure_reason']=='stage_deadline' and not command.any()
