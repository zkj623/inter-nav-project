"""Pure motion guards; no SDK or ROS dependencies."""
import math
import numpy as np
from .contact_guard import ContactGuard
from deploy.interaction.execution import FIELD_SIDESTEP_SECONDS, is_lateral_stride


def checked_velocity(command, config):
    velocity = np.array(command, dtype=float, copy=True)
    if velocity.shape != (3,) or not np.isfinite(velocity).all():
        raise ValueError('Velocity must be three finite values')
    # The holonomic planner projects a checked map segment into body XY.
    # Preserve that translation direction when either linear axis saturates;
    # yaw saturation must not additionally shrink an otherwise valid stride.
    limits = np.array([config['max_vx'], config['max_vy']])
    velocity[:2] /= max(1., float(np.max(np.abs(velocity[:2])/limits)))
    velocity[2] = np.clip(velocity[2], -config['max_wz'], config['max_wz'])
    return velocity


def check_observation(snapshot, now, robot, control, mapping, camera=False, *, mapped_route=False):
    snapshot.require_fresh(now, robot['max_data_age_s'], camera, mapped_route=mapped_route)
    p = snapshot.observation['position']
    w, x, y, z = snapshot.observation['orientation']
    if 1-2*(x*x+y*y) < math.cos(math.radians(control['max_tilt_degrees'])):
        raise ValueError('Excessive body tilt')
    if not np.isfinite(p).all():
        raise ValueError('Invalid robot position')
    if mapping is None or ('x_limits' not in mapping and 'y_limits' not in mapping):
        return
    xlim, ylim = mapping['x_limits'], mapping['y_limits']
    margin = mapping['robot_radius']
    if not (xlim[0]+margin < p[0] < xlim[1]-margin and ylim[0]+margin < p[1] < ylim[1]-margin):
        raise ValueError('Robot outside configured map operating boundary')


class CommandGuard:
    """Timeout latches off: later packets cannot silently restart motion."""
    def __init__(self, config):
        self.config = config
        self.armed = False
        self.expires = 0.
        self.velocity = np.zeros(3)
        self.output = np.zeros(3)
        self.reason = 'manual'
        self.last_time = None
        self.deadline = None
        self.contact = ContactGuard(config)
        self.launched_segment = None
        self.forward_started_at = None
        self.sidestep_until = None

    def arm(self, now, duration_s=None):
        self.contact.arm()
        self.launched_segment = None
        self.forward_started_at = None
        self.sidestep_until = None
        self.armed = True
        self.reason = 'active'
        self.expires = now + self.config['command_ttl_s']
        self.deadline = None if duration_s is None else now + duration_s
        self.velocity.fill(0)
        self.output.fill(0)
        self.last_time = now

    def stop(self, reason):
        self.armed = False
        self.reason = reason
        self.output.fill(0)

    def check_deadlines(self, now):
        """Latch expired budgets before packets, planning holds or output."""
        if not self.armed:
            return False
        if self.deadline is not None and now >= self.deadline:
            self.stop('test_duration_elapsed')
        elif self.contact.expiry_reason(now):
            self.stop(self.contact.expiry_reason(now))
        elif now >= self.expires:
            self.stop('command_timeout')
        return self.armed

    def submit(self, command, generated_at, expires_at, now, interaction=None, *, field_sidestep=False,
               obstacle_expires_at=None, sidestep_lease_s=None):
        if not self.armed:
            return False
        if not all(math.isfinite(v) for v in (generated_at, expires_at, now)):
            self.stop('invalid_timestamp')
            return False
        # The worker receives packets before its next tick. A delayed tick or
        # SDK call must not let a fresh packet renew an already expired lease.
        # Keep the same deadline precedence as tick(), including trial limits.
        if not self.check_deadlines(now):
            return False
        if generated_at > now+.01 or expires_at <= now or expires_at > generated_at+self.config['command_ttl_s']+.001:
            self.stop('expired_command')
            return False
        try:
            self.contact.accept(interaction, now)
        except ValueError as error:
            self.stop(str(error))
            return False
        effective = self.contact.effective_config()
        try:
            self.velocity = checked_velocity(command, effective)
        except ValueError:
            self.stop('invalid_command')
            return False
        if field_sidestep:
            cap = self.config.get('field_sidestep_max_mps')
            if (cap is None or interaction is not None or not is_lateral_stride(self.velocity)
                    or (obstacle_expires_at is not None and not math.isfinite(obstacle_expires_at))
                    or (sidestep_lease_s is not None and (isinstance(sidestep_lease_s, bool)
                        or not isinstance(sidestep_lease_s, (int, float)) or not math.isfinite(sidestep_lease_s)
                        or sidestep_lease_s <= 0.))):
                self.stop('invalid_field_sidestep')
                return False
            self.velocity = checked_velocity(self.velocity, dict(self.config['contact_limits'], max_vy=cap))
            # A planner-checked stride keeps the short legacy lease; a direct
            # (unchecked) stride may ask for one control period more, never
            # beyond the command TTL.
            lease = (FIELD_SIDESTEP_SECONDS if sidestep_lease_s is None
                     else min(float(sidestep_lease_s), self.config['command_ttl_s']))
            self.sidestep_until = generated_at + lease
            if obstacle_expires_at is not None:
                self.sidestep_until = min(self.sidestep_until, obstacle_expires_at)
        elif self.sidestep_until is not None:
            self.output.fill(0.)
            self.sidestep_until = None
        if self.contact.active is not None and self.contact.active['phase'] == 'timed_push':
            if self.launched_segment == self.contact.active['id'] and self.forward_started_at is None:
                self.stop('timed_push_after_forward_motion')
                return False
            if self.velocity[0] < 0. or np.any(self.velocity[1:]):
                self.stop('invalid_timed_push_velocity')
                return False
        # Entering contact or reducing its bounds cannot leave the previous,
        # faster navigation output alive for a deceleration ramp.
        self.output = checked_velocity(self.output, effective)
        self.expires = (expires_at if self.contact.active is None else
                        min(expires_at, self.contact.active['source_expires_at'],
                            self.contact.active['deadline']))
        return True

    def tick(self, now):
        if not self.armed:
            return None
        if not self.check_deadlines(now):
            return None
        dt = min(max(now-self.last_time, 0), .1)
        effective = self.contact.effective_config()
        delta = np.array([effective['acceleration']]*2+[effective['angular_acceleration']])*dt
        if self.sidestep_until is not None:
            # Release this short stride before the following SDK tick would
            # cross its deadline. A fresh checked direction can renew it.
            if now + 1 / self.config['poll_hz'] >= self.sidestep_until:
                self.output.fill(0.)
            else:
                # The planner chose and swept this exact stride.
                # Re-ramping every short stride can keep the gait below lift-off.
                self.output[:] = self.velocity
            self.last_time = now
            return self.output.copy()
        contact = self.contact.active
        if contact is not None and contact.get('forward_duration_s') is not None:
            if contact['phase'] == 'push_settle' or (contact['phase'] == 'timed_push'
                    and self.forward_started_at is not None and now - self.forward_started_at >= contact['forward_duration_s']):
                self.output.fill(0.)
                self.last_time = now
                return self.output.copy()
        if (contact is not None and contact['phase'] in ('engage', 'push', 'timed_push')
                and contact['id'] != self.launched_segment and self.velocity[0] > 0.):
            # Only the first positive SDK tick of this segment may step up from rest.
            # Use the locally authorized box speed and the already bounded command.
            cap = self.config.get('field_push_launch_speeds', {}).get(contact['object_id'], 0.)
            if contact['phase'] == 'timed_push':
                cap = self.config.get('timed_push_speeds', {}).get(contact['object_id'], cap)
            if cap > 0. and np.linalg.norm(self.output[:2]) < self.config['stop_speed']:
                delta[0] = max(delta[0], min(cap, self.velocity[0]) - self.output[0])
            self.launched_segment = contact['id']
        self.output += np.clip(self.velocity-self.output, -delta, delta)
        self.output = checked_velocity(self.output, effective)
        self.last_time = now
        return self.output.copy()
