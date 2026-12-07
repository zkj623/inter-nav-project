import math

import numpy as np
import pytest

import grutopia_extension.interactive_navigation.push_aside_skill as skill_module
from grutopia_extension.interactive_navigation.box_push_navigation import BoxState
from grutopia_extension.interactive_navigation.go2_contact_control import observed_contact_retreat, safe_contact_retreat
from grutopia_extension.interactive_navigation.go2_voronoi_navigation import body_translation_recovery_clear
from grutopia_extension.interactive_navigation.side_push_navigation import SidePushPlanner
from grutopia_extension.interactive_navigation.smooth_go2_navigation import VelocitySlewLimiter
from test_push_aside_skill import alignment_context


def retreat_scene(boundary=.55):
    _, column = np.indices((120, 120))
    free = -3 + (column + .5) * .05 < boundary
    planner = SidePushPlanner(free, [[-3, 3], [-3, 3]], resolution=.05)
    planner.navigation_half_width = .22
    box = BoxState('contact', (-.7, 0), (.8, .6, .6))
    limiter = VelocitySlewLimiter()
    limiter.accept([0, 0, 0], 0.)
    return planner, box, limiter


def test_observed_prefix_can_be_used_without_revealing_the_unknown_remainder():
    p,box,limiter=retreat_scene();before=p.free.copy()
    assert safe_contact_retreat(p,[],[0,0],math.pi,[-1,0],.4) is None
    answer=observed_contact_retreat(p,[box],[0,0],math.pi,[-1,0],limiter,.02)
    assert answer is not None
    command, target = answer
    assert command[0] < 0.
    assert body_translation_recovery_clear(p,[box],[0,0],math.pi,target,require_clear_end=False)
    # A faster stride needs more observed floor than this prefix provides.
    assert observed_contact_retreat(p, [box], [0, 0], math.pi, [-1, 0], limiter, .02, speed=.35) is None
    np.testing.assert_array_equal(p.free,before)


def test_no_short_observed_corridor_means_no_motion():
    p,box,limiter=retreat_scene(boundary=.40)
    assert observed_contact_retreat(p,[box],[0,0],math.pi,[-1,0],limiter,.02) is None


def test_existing_forward_momentum_must_settle_before_retreat():
    p,box,limiter=retreat_scene();limiter.measured=np.array([.2,0,0])
    assert observed_contact_retreat(p,[box],[0,0],math.pi,[-1,0],limiter,.02) is None


def test_smoothed_previous_fast_command_is_checked_too():
    p,box,limiter=retreat_scene();limiter.accept([-.5,0,0],0.)
    assert observed_contact_retreat(p,[box],[0,0],math.pi,[-1,0],limiter,.02) is None


def test_configured_reverse_speed_retains_overlap_and_acceleration_checks():
    planner,box,limiter=retreat_scene(boundary=.90)
    original=planner.free.copy();limiter.accept([-.20,0.,0.],0.)
    command,target=observed_contact_retreat(planner,[box],[0.,0.],math.pi,[-1.,0.],limiter,.1,speed=.35)
    assert -.35<command[0]<-.20
    assert np.linalg.norm(target)==pytest.approx(.35*.9)
    assert body_translation_recovery_clear(planner,[box],[0.,0.],math.pi,target,require_clear_end=False)
    np.testing.assert_array_equal(planner.free,original)


@pytest.mark.parametrize('speed',[0.,-.20,float('nan'),float('inf')])
def test_invalid_retreat_speed_is_rejected(speed):
    planner,box,limiter=retreat_scene(boundary=.9)
    with pytest.raises(ValueError,match='finite and positive'):
        observed_contact_retreat(planner,[box],[0.,0.],math.pi,[-1.,0.],limiter,.02,speed=speed)


@pytest.mark.parametrize('feedback,expected',[(None,.20),(np.zeros(3),.35)])
def test_skill_uses_configured_speed_only_with_validated_profile_feedback(monkeypatch,feedback,expected):
    skill,ctx=alignment_context('retreat',gap=.01,lateral=.01,heading=0.)
    skill.release_origin=ctx.position[:2].copy();skill.release_reason='side_parked';ctx.policy_command=feedback
    chosen=[]
    def checked(*args,**kwargs):
        speed=kwargs.get('speed',.20);chosen.append(speed)
        return np.array([-speed,0.,0.]),ctx.position[:2]-np.array([.2,0.])
    monkeypatch.setattr(skill_module,'observed_contact_retreat',checked)
    command=skill.step(ctx)
    assert chosen==[expected] and command.velocity==(-expected,0.,0.)
