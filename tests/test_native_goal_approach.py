import numpy as np
import pytest
from grutopia_extension.interactive_navigation.go2_interaction_motion import (
    GO2_GOAL_TOLERANCE_M, MeasuredStopGate, goal_braking_entry_ready, goal_within_tolerance)
from grutopia_extension.interactive_navigation.side_push_navigation import SidePushPlanner
from grutopia_extension.interactive_navigation.smooth_go2_navigation import SmoothExplorationTracker,VelocitySlewLimiter


def setup(goal=(.26,0.),marked=True,native=True):
    p=SidePushPlanner(np.ones((120,120),bool),[[-3,3],[-3,3]],resolution=.05)
    p.navigation_half_width=.22;p.full_navigation_footprint=True;p.layered_local_control=True
    l=VelocitySlewLimiter();l.accept([0,0,0],0.)
    if native:l.policy_command=np.zeros(3)
    t=SmoothExplorationTracker([0,0],[goal],l,final_task_goal=goal if marked else None)
    return p,l,t


@pytest.mark.parametrize('distance,inside', [
    (0., True), (.249999, True), (.25, False), (.251, False),
    (-.01, False), (float('nan'), False), (float('inf'), False),
])
def test_requested_goal_range_has_one_strict_boundary(distance,inside):
    assert GO2_GOAL_TOLERANCE_M==.25
    assert goal_within_tolerance(distance) is inside


def test_inside_goal_range_still_requires_actual_stopping_and_stability():
    goal=np.array([3.3,1.4]);position=np.array([3.3,1.18,.334])
    assert goal_within_tolerance(np.linalg.norm(position[:2]-goal))
    stop=MeasuredStopGate()
    assert not stop.update(position,[.15,0.,0.],[0.,0.,0.],1.,0.)
    assert not stop.update(position,[0.,0.,0.],[0.,0.,0.],1.,.1)
    assert stop.update(position,[0.,0.,0.],[0.,0.,0.],1.,.51)
    # A settled pose outside the requested bound cannot be counted after drift.
    drifted=np.array([3.3,1.14,.334])
    assert not stop.update(drifted,[0.,0.,0.],[0.,0.,0.],1.,.52)
    assert stop.update(drifted,[0.,0.,0.],[0.,0.,0.],1.,.93)
    assert not goal_within_tolerance(np.linalg.norm(drifted[:2]-goal))


def test_native_stop_starts_inside_the_unchanged_acceptance_boundary():
    assert not goal_braking_entry_ready(.249,native=True)
    assert goal_braking_entry_ready(.199,native=True)
    assert goal_braking_entry_ready(.249,native=False)


def test_final_native_approach_reaches_effective_input_with_original_slew():
    p,l,t=setup()
    for i in range(1,81):
        before=l.command.copy();p.control_time=i*.01
        action,state=t.action(np.array([0.,0.]),0.,p,[])
        assert np.linalg.norm(np.asarray(action['move_by_speed'])[:2]-before[:2])<=.0065+1e-8
        l.policy_command=np.asarray(action['move_by_speed'])
    assert state['native_final_goal_approach']
    assert action['move_by_speed'][0]>=.35-1e-8


def test_unmarked_waypoints_and_legacy_policy_keep_their_speed_law():
    for marked,native in [(False,True),(True,False)]:
        p,l,t=setup(marked=marked,native=native)
        for i in range(1,81):p.control_time=i*.01;action,state=t.action(np.array([0.,0.]),0.,p,[])
        assert not state.get('native_final_goal_approach')
        assert action['move_by_speed'][0]<.3


def test_final_approach_does_not_raise_velocity_after_collision_checks():
    p,l,t=setup()
    p.free[:,p.cell([.60,0])[1]:]=False;before=p.free.copy()
    p.control_time=.01;action,state=t.action(np.array([0.,0.]),0.,p,[])
    assert np.linalg.norm(action['move_by_speed'][:2])<.35
    np.testing.assert_array_equal(p.free,before)
