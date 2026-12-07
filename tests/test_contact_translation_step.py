import math
import numpy as np
import pytest

from grutopia_extension.interactive_navigation.go2_contact_translation_step import ContactTranslationStep
from test_push_aside_skill import alignment_context


def test_acknowledgement_uses_actual_world_direction_after_body_rotation():
    step=ContactTranslationStep([0.,0.],[0.,1.],0.)
    command,detail=step.update([0.,.02],math.pi/2,[.15,0.,0.],.2)
    np.testing.assert_allclose(command,[0.,.35]);assert not detail['input_complete']
    assert not step.update([0.,.03],math.pi/2,[.35,0.,0.],.4)[1]['input_complete']
    assert not step.update([0.,.03],math.pi/2,[.35,0.,0.],.439)[1]['input_complete']
    command,detail=step.update([0.,.03],math.pi/2,[.35,0.,0.],.441)
    assert detail['input_complete'];np.testing.assert_array_equal(command,[0.,0.])


def test_wrong_sign_or_interrupted_input_does_not_accumulate_hold():
    step=ContactTranslationStep([0.,0.],[0.,1.],0.)
    assert not step.update([0.,0.],0.,[0.,-.35,0.],.1)[1]['input_complete']
    step.update([0.,0.],0.,[0.,.35,0.],.2)
    step.update([0.,0.],0.,[0.,.20,0.],.23)
    assert not step.update([0.,0.],0.,[0.,.35,0.],.25)[1]['input_complete']
    assert not step.update([0.,0.],0.,[0.,.35,0.],.289)[1]['input_complete']
    assert step.update([0.,0.],0.,[0.,.35,0.],.291)[1]['input_complete']


@pytest.mark.parametrize('axis,direction,position,feedback,now,minimum_progress,failure', [
    ('lateral', [0, 1], [0, 0], None, .1, 0., 'feedback_unavailable'),
    ('lateral', [0, 1], [0, 0], [0, float('nan'), 0], .1, 0., 'feedback_unavailable'),
    ('lateral', [0, 1], [0, 0], [0, 0, 0], 3.01, 0., 'input_timeout'),
    ('lateral', [0, 1], [.251, 0], [0, .35, 0], .1, 0., 'translation_limit'),
    ('longitudinal', [-1, 0], [0, 0], [0, 0, 0], 3.01, .08, 'input_timeout'),
    ('longitudinal', [-1, 0], [-.26, 0], [-.35, 0, 0], .1, 0., 'translation_limit'),
])
def test_failed_step_emits_no_motion(axis, direction, position, feedback, now, minimum_progress, failure):
    step = ContactTranslationStep([0, 0], direction, 0., axis_name=axis, minimum_progress_m=minimum_progress)
    command, detail = step.update(position, 0., feedback, now)
    assert step.failed == detail['failure'] == f'{axis}_step_{failure}'
    assert not detail['input_complete']
    np.testing.assert_array_equal(command, [0, 0])


def test_acknowledgment_is_not_directional_motion_and_progress_is_signed():
    step=ContactTranslationStep([0,0],[0,1],0.,minimum_progress_m=.06)
    step.update([0,.01],0.,[0,.35,0],.1)
    _,d=step.update([0,.01],0.,[0,.35,0],.15)
    assert d['input_acknowledged'] and not d['step_complete']
    assert not step.update([0,-.06],0.,[0,.35,0],.2)[1]['step_complete']
    command,d=step.update([0,.06],0.,[0,0,0],.25)
    assert d['step_complete'] and d['directional_progress_m']==pytest.approx(.06)
    np.testing.assert_array_equal(command,[0,0])


@pytest.mark.parametrize('required',[-.01,float('nan'),float('inf'),.251])
def test_required_progress_cannot_exceed_the_existing_bound(required):
    with pytest.raises(ValueError,match='progress'):
        ContactTranslationStep([0,0],[0,1],0.,minimum_progress_m=required)


def test_received_input_without_motion_still_uses_original_three_second_limit():
    step=ContactTranslationStep([0,0],[0,1],0.,minimum_progress_m=.08)
    step.update([0,0],0.,[0,.35,0],.1);step.update([0,0],0.,[0,.35,0],.15)
    command,d=step.update([0,.01],0.,[0,.35,0],3.01)
    assert d['failure']=='lateral_step_progress_timeout' and not d['step_complete']
    np.testing.assert_array_equal(command,[0,0])


def corrective_context(profile=True):
    skill,ctx=alignment_context('settle_contact',gap=.35,lateral=.12,heading=0.)
    if profile:ctx.policy_command=np.zeros(3)
    assert skill.step(ctx).state=='settle_contact'
    ctx.now+=.41
    assert skill.step(ctx).state=='align_lateral'
    return skill,ctx


def test_transient_outer_face_band_does_not_cancel_corrective_input():
    skill,ctx=corrective_context();assert skill.lateral_step is not None
    ctx.position[1]+=.03;ctx.now+=.01;ctx.limiter.last_time=ctx.now-.01
    assert skill._contact_ready(ctx)
    command=skill.step(ctx)
    assert command.state=='align_lateral' and command.velocity[1]>0
    assert skill.lateral_step is not None and command.certificate is None


def test_inner_position_can_brake_but_cannot_skip_measured_settling():
    skill,ctx=corrective_context();ctx.position[1]+=.10;ctx.now+=.01
    command=skill.step(ctx)
    assert command.state=='settle_contact' and command.velocity==(0.,0.,0.)
    assert skill.lateral_step is None
    ctx.now+=.1;ctx.body_velocity[1]=.20
    assert skill.step(ctx).state=='settle_contact'
    ctx.now+=.1;ctx.body_velocity[:]=0;ctx.limiter.command[:]=0
    assert skill.step(ctx).state=='settle_contact'
    ctx.now+=.41
    assert skill.step(ctx).state=='engage'


def test_delivered_input_alone_does_not_finish_a_measured_contact_step():
    skill,ctx=corrective_context();ctx.policy_command=np.array([0.,.35,0.])
    ctx.now+=.1;assert skill.step(ctx).state=='align_lateral'
    ctx.now+=.041;command=skill.step(ctx)
    assert command.state=='align_lateral' and command.certificate is None
    assert skill.lateral_step.input_acknowledged and not skill.lateral_step.complete
    ctx.position[1]+=.08;ctx.now+=.1;command=skill.step(ctx)
    assert command.state=='settle_contact' and command.certificate is None
    ctx.body_velocity[1]=.20;ctx.now+=.1
    assert skill.step(ctx).state=='settle_contact'


def test_legacy_profile_retains_previous_contact_handoff():
    skill,ctx=corrective_context(profile=False);assert skill.lateral_step is None
    ctx.position[1]+=.03;ctx.now+=.01
    assert skill.step(ctx).state=='settle_contact'


def test_blocked_geometry_cannot_fake_delivered_input():
    skill,ctx=corrective_context();ctx.planner.free[:]=False;ctx.planner.box_free[:]=False
    ctx.now+=.1;command=skill.step(ctx)
    assert command.velocity==(0.,0.,0.) and skill.lateral_step is not None
    ctx.now+=3.;command=skill.step(ctx)
    assert command.status!='succeeded' and skill.lateral_step is None
    assert skill.retries==1


def test_short_corrective_step_requests_translation_and_retains_heading_gate():
    skill,ctx=corrective_context();ctx.heading=.04;ctx.now+=.1
    ctx.limiter.command=np.array([0,.35,0]);ctx.limiter.last_time=ctx.now-.01
    command=skill.step(ctx)
    assert command.state=='align_lateral' and command.velocity[2]==0.
    assert skill.lateral_step.minimum_progress_m==pytest.approx(.08)
    ctx.heading=.181;ctx.now+=.1
    assert skill.step(ctx).state=='brake_for_recovery'


def stalled_context(policy_feedback=True):
    skill,ctx=alignment_context('align_longitudinal',gap=.205,lateral=.795)
    ctx.now=2.;ctx.policy_command=np.zeros(3) if policy_feedback else None
    skill.progress_mark=ctx.position[:2].copy();skill.progress_since=0.;skill.translation_braking=True
    skill.settled_since=1.5;skill.settled_position=ctx.position.copy();skill.settled_tilt=ctx.tilt_degrees
    return skill,ctx


def test_settled_reverse_plateau_arms_bounded_input_without_resetting_alignment_deadline():
    skill,ctx=stalled_context();deadline_start=skill.state_since
    command=skill.step(ctx)
    assert command.state=='align_longitudinal' and command.velocity==(0.,0.,0.)
    assert skill.longitudinal_step is not None and skill.longitudinal_step.minimum_progress_m==.08
    assert skill.state_since==deadline_start and command.events[-1]['reason']=='settled_longitudinal_plateau'
    other,unknown=stalled_context(False);other.step(unknown)
    assert other.longitudinal_step is None


def test_transient_safe_standoff_does_not_cancel_acknowledged_input_requirement():
    skill,ctx=alignment_context('align_longitudinal',gap=.245,lateral=.795)
    ctx.now=2.;ctx.policy_command=np.array([-.35,0.,0.])
    origin=ctx.position[:2]+[.045,0.]
    step=ContactTranslationStep(origin,[-1.,0.],1.9,minimum_progress_m=.08,axis_name='longitudinal')
    skill.longitudinal_step=step
    command=skill.step(ctx)
    assert skill.longitudinal_step is step and not step.complete and command.state=='align_longitudinal'
    assert command.velocity[0]<0. and command.velocity[2]==0.


def test_longitudinal_input_completion_waits_for_actual_stop_before_lateral_work():
    skill,ctx=alignment_context('align_longitudinal',gap=.28,lateral=.795)
    origin=ctx.position[:2]+[.09,0.];step=ContactTranslationStep(origin,[-1.,0.],1.8,minimum_progress_m=.08,axis_name='longitudinal')
    step.update(origin,0.,[-.35,0.,0.],1.8);step.update(ctx.position,0.,[-.35,0.,0.],1.85)
    assert step.complete
    skill.longitudinal_step=step;ctx.now=2.;ctx.policy_command=np.zeros(3);ctx.body_velocity=np.array([-.10,0.,0.])
    assert skill.step(ctx).state=='align_longitudinal' and skill.longitudinal_step is step
    ctx.body_velocity[:]=0.;ctx.now=2.1;skill.step(ctx)
    ctx.now=2.41;command=skill.step(ctx)
    assert command.state=='align_longitudinal' and skill.longitudinal_step is None
    assert command.events[-1]['reason']=='longitudinal_step_measured_stop'
    # Production adds the physical step when forwarding each skill event.
    # The diagnostic detail must not shadow that keyword and abort recording.
    def emit(name,step,**payload):return name,step,payload
    name,tick,payload=emit('skill_transition',step=42,**command.events[-1])
    assert tick==42 and payload['longitudinal_step']['input_acknowledged']
    ctx.now=2.42;assert skill.step(ctx).state=='align_lateral'
