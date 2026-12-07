"""Validate the optional interaction configuration without starting workers."""
from copy import deepcopy
from pathlib import Path
import math
import yaml

from deploy.interaction.execution import FIELD_CONTACT_LAUNCH_MAX_MPS
from deploy.interaction.profile import ContactProfile
from deploy.robot.world_boundary import WorldBoundary


DEFAULTS = dict(source='registered_box_lidar', tracking_enabled=False, geometry_verified=False,
                boxes=[], tracking={}, contact_profile=None, max_skill_seconds=180.,
                registry_reference='', window_max_age_s=None, first_push=False, first_push_face=None, timed_push_speed_mps=None,
                direct_push=None)

# "Align, then push": after the in-place turn (and at most a few lateral
# corrections) start the timed push at once. No stopped-scan face review,
# no landing re-checks, no map/boundary braking while pushing.
DIRECT_PUSH_DEFAULTS = dict(
    enabled=False,
    distance_mode='fixed',        # older profiles set a fixed displacement in metres
    extra_push_m=0.,              # added to the registered depth in box_depth mode
    push_distance_m=.80,          # planned box travel; the sweep check uses this, without a braking reserve
    min_push_distance_m=.30,      # shortest stroke the face planner may fall back to
    min_push_seconds=2.,          # the forward command lasts at least this long after the face is reached
    approach_budget_mps=.10,      # time allowed to close the nose gap: gap / this speed
    yaw_tolerance_deg=8.,         # turn until within this band, then brake
    settled_yaw_tolerance_deg=12.,  # accept the settled heading inside this band
    min_yaw_rps=.55,              # Go2 barely turns in place below ~0.5 rad/s
    turn_timeout_s=15.,
    lateral_speed_mps=.30,        # sidestep command; slower requests make Go2 sway without stepping
    landing_margin_m=.03,         # the nose ray must hit the face at least this far inside its edge
    max_lateral_corrections=2,
    stage_arrival_m=.15,          # walking tolerance at the approach point
    max_standoff_m=1.20,          # largest nose gap a push may start from
    ignore_collision=True,        # no map/boundary checks during turn, sidestep and push
)


def direct_push_settings(payload, first_push_face):
    """Validate the direct-push block; None when it is absent or disabled."""
    if payload is None:
        return None
    if not isinstance(payload, dict) or set(payload) - set(DIRECT_PUSH_DEFAULTS):
        raise ValueError('Unknown interaction.direct_push fields')
    settings = {**DIRECT_PUSH_DEFAULTS, **payload}
    for name in ('enabled', 'ignore_collision'):
        if type(settings[name]) is not bool:
            raise ValueError(f'interaction.direct_push.{name} must be boolean')
    if not settings['enabled']:
        return None
    if first_push_face not in ('auto', 'upper_short_end'):
        raise ValueError('interaction.direct_push requires first_push_face auto or upper_short_end')
    if settings['distance_mode'] not in ('fixed', 'box_depth'):
        raise ValueError('interaction.direct_push.distance_mode must be fixed or box_depth')
    bounds = dict(extra_push_m=(0., 2.), push_distance_m=(.15, 2.), min_push_distance_m=(.05, 2.), min_push_seconds=(0., 10.),
                  approach_budget_mps=(.02, 1.), yaw_tolerance_deg=(1., 25.), settled_yaw_tolerance_deg=(1., 30.),
                  min_yaw_rps=(.1, .9), turn_timeout_s=(2., 60.), lateral_speed_mps=(.1, .55),
                  landing_margin_m=(0., .15), max_lateral_corrections=(0, 5), stage_arrival_m=(.05, .40),
                  max_standoff_m=(.3, 2.))
    for name, (low, high) in bounds.items():
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'interaction.direct_push.{name} must be in [{low}, {high}]')
        settings[name] = int(value) if name == 'max_lateral_corrections' else float(value)
    if settings['min_push_distance_m'] > settings['push_distance_m']:
        raise ValueError('interaction.direct_push.min_push_distance_m exceeds push_distance_m')
    if settings['settled_yaw_tolerance_deg'] < settings['yaw_tolerance_deg']:
        raise ValueError('interaction.direct_push.settled_yaw_tolerance_deg must contain yaw_tolerance_deg')
    return settings


def configure(config, payload, directory, *, registry_path=None):
    """Keep measurement/acceptance separate from choosing an observation source."""
    if payload is None:
        payload = {}
    if not isinstance(payload, dict) or set(payload)-set(DEFAULTS):
        raise ValueError('Unknown interaction configuration fields')
    result = {**deepcopy(DEFAULTS), **deepcopy(payload)}
    if result['source'] != 'registered_box_lidar':
        raise ValueError('interaction.source must be registered_box_lidar (MID-360S)')
    for name in ('tracking_enabled', 'geometry_verified', 'first_push'):
        if type(result[name]) is not bool:
            raise ValueError(f'interaction.{name} must be boolean')
    if result['first_push_face'] is not None and (
            not result['first_push'] or result['first_push_face'] not in ('upper_short_end', 'auto')):
        raise ValueError('first_push_face requires first_push mode and either auto or upper_short_end')
    if result['first_push_face'] is None:
        result['timed_push_speed_mps'] = None
    result['direct_push'] = direct_push_settings(result['direct_push'], result['first_push_face'])
    window_age = result['window_max_age_s']
    if window_age is not None and (type(window_age) not in (int, float) or not .02 <= window_age <= .75):
        raise ValueError('interaction.window_max_age_s must be between .02 and .75 seconds')
    duration = result['max_skill_seconds']
    if type(duration) not in (int, float) or not math.isfinite(duration) or not 1 <= duration <= 300:
        raise ValueError('interaction.max_skill_seconds must be in [1, 300]')
    if not isinstance(result['boxes'], list) or not isinstance(result['tracking'], dict):
        raise ValueError('interaction boxes/tracking must be a list/mapping')
    if not isinstance(result['registry_reference'], str):
        raise ValueError('interaction.registry_reference must be a string')
    if not result['registry_reference']:
        path = registry_path if registry_path is not None else Path(directory)/'interaction.yaml'
        result['registry_reference'] = str(path.resolve())+'#boxes'
    nav, control = config['navigation'], config['runtime']['control']
    if result['first_push']:
        if (not result['tracking_enabled']
                or not any(row.get('push_allowed') is True for row in result['boxes'] if isinstance(row, dict))):
            raise ValueError('First push requires a registered, pushable LiDAR box')
        nav['interaction_enabled'] = True
    if result['tracking_enabled'] or nav['interaction_enabled'] or result['boxes']:
        from deploy.perception.registered_boxes import validate_tracking_config
        validated = validate_tracking_config(tracking_config(result))
        # Preserve only tracker knobs here; registration remains explicit.
        result['tracking'] = {k: v for k, v in validated.items()
                              if k not in ('boxes', 'geometry_verified', 'registry_reference')
                              and (k not in ('use_box_top', 'any_face_top') or k in result['tracking'])}
        for row in validated['boxes']:
            if isinstance(row['search_region'], str) or nav.get('expand_map'):
                continue
            xlim, ylim = nav['mapping']['x_limits'], nav['mapping']['y_limits']
            x0, x1, y0, y1 = row['search_region']
            if nav.get('world_boundary'):
                x0, x1 = max(x0, xlim[0]), min(x1, xlim[1])
                y0, y1 = max(y0, ylim[0]), min(y1, ylim[1])
                row['search_region'] = [x0, x1, y0, y1]
            if not (xlim[0] <= x0 < x1 <= xlim[1] and ylim[0] <= y0 < y1 <= ylim[1]):
                raise ValueError('Registered search_region must lie inside the navigation map')
        result['boxes'] = validated['boxes']
    # A tracking-only registry has no contact action to offer the navigator.
    if (result['tracking_enabled'] and result['boxes'] and result['contact_profile'] is None
            and not any(row['push_allowed'] for row in result['boxes'])):
        nav['interaction_enabled'] = False
    requested = nav['interaction_enabled']
    if requested and not result['geometry_verified']:
        raise ValueError('Registered interaction requires verified measured box geometry and tracking')
    profile = result['contact_profile']
    if isinstance(profile, str):
        path = Path(profile)
        if not path.is_absolute():
            path = Path(directory)/path
        profile = yaml.safe_load(path.read_text())
    if profile is not None:
        profile = ContactProfile.from_dict(profile)
        if result['first_push'] != (profile.mode == 'first_push'):
            raise ValueError('First-push limits can only be used in first_push mode')
        bounds = {'max_vx': max(profile.max_forward_mps, profile.max_reverse_mps),
                  'max_vy': profile.max_lateral_mps, 'max_wz': profile.max_yaw_rps,
                  'acceleration': profile.linear_acceleration_mps2,
                  'angular_acceleration': profile.yaw_acceleration_rps2}
        planner_limits = dict(max_vx=nav['max_forward_speed'], max_vy=nav['max_lateral_speed'],
                              max_wz=nav['max_yaw_speed'], acceleration=nav['linear_acceleration'],
                              angular_acceleration=nav['yaw_acceleration'])
        if profile.mode == 'first_push':
            # The field sidestep has its own profile. Ordinary path tracking
            # retains the navigation cap, and the SDK writer bounds both.
            planner_limits['max_vy'] = control['max_vy']
        if any(value > min(control[key], planner_limits[key]) for key, value in bounds.items()):
            raise ValueError('Contact profile limits exceed navigation or SDK limits')
        if profile.max_tilt_degrees > control['max_tilt_degrees']:
            raise ValueError('Contact profile tilt limit exceeds the SDK guard')
        if profile.max_contact_seconds > duration:
            raise ValueError('Contact duration exceeds the whole skill budget')
        result['contact_profile'] = profile.to_dict()
        control['contact_limits'] = bounds
        control['contact_max_duration_s'] = float(duration)
        if result['first_push_face'] is not None:
            speed = result['timed_push_speed_mps']
            if speed is None:
                speed = profile.push_max_mps
            # A timed push is the only motion allowed above the contact profile:
            # Go2 pushes harder with a larger forward request. Navigation and
            # SDK writer limits still bound it.
            if type(speed) not in (float, int) or not 0. < speed <= min(planner_limits['max_vx'], control['max_vx']):
                raise ValueError('timed_push_speed_mps exceeds the fixed-face or navigation speed limits')
            result['timed_push_speed_mps'] = speed
            ids = [row['id'] for row in result['boxes'] if row['push_allowed']]
            if ids:
                control['field_sidestep_max_mps'] = profile.lateral_mps
            control['field_push_launch_speeds'] = dict.fromkeys(ids, min(speed, FIELD_CONTACT_LAUNCH_MAX_MPS))
            control['timed_push_speeds'] = dict.fromkeys(ids, speed)
    elif requested:
        raise ValueError('Interaction requires a measured SDK contact_profile in interaction.yaml')
    return result


def tracking_config(settings):
    return {'use_box_top': settings.get('first_push_face') in ('auto', 'upper_short_end'),
            'any_face_top': settings.get('first_push_face') == 'auto',
            **settings['tracking'], 'boxes': settings['boxes'],
            'geometry_verified': settings['geometry_verified'],
            'registry_reference': settings['registry_reference']}


def box_window_height_limits(config):
    limits = config['navigation']['mapping'].get('point_height')
    settings = config['interaction']
    if not settings['boxes'] or not limits or limits[1] is None:
        return limits
    # Keep the box top and an equally wide band above its allowed height
    # so the shape check can reject a taller surface.
    ceiling = max(row['dimensions_m'][2] for row in settings['boxes']) + 2*settings['tracking']['height_tolerance_m']
    return [limits[0], ceiling] if ceiling > limits[1] else limits


def box_window_config(config):
    settings = config['interaction']
    if not settings['tracking_enabled']:
        raise ValueError('Window observation requires registered_box_lidar and tracking_enabled')
    tracking = tracking_config(settings)
    if settings['window_max_age_s'] is not None:
        tracking['max_age_s'] = settings['window_max_age_s']
    return tracking


def box_observation_boundary(config):
    nav = config['navigation']
    boundary = WorldBoundary.from_navigation(nav)
    if boundary is None and not nav.get('expand_map') and any(isinstance(row['search_region'], str) for row in config['interaction']['boxes']):
        boundary = WorldBoundary(tuple(nav['mapping']['x_limits']), tuple(nav['mapping']['y_limits']))
    return boundary


def create_perception(config, *, synchronous=False, box_memory=None):
    settings = config['interaction']
    if not (settings['tracking_enabled'] or config['navigation']['interaction_enabled']):
        return None
    from deploy.perception.registered_boxes import RegisteredBoxPerception
    return RegisteredBoxPerception(tracking_config(settings), synchronous=synchronous, box_memory=box_memory,
                                   world_boundary=box_observation_boundary(config))
