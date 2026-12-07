"""Load deployment settings and the box registration."""
from pathlib import Path
import math
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
BOX_FIELDS = {'boxes', 'geometry_verified', 'registry_reference'}


def _profile_path(directory, category, selection):
    path = Path(selection).expanduser()
    if path.name == str(selection) and not path.suffix:
        return directory / category / (path.name + '.yaml')
    return path


def _interaction_config(directory, selection):
    task_path = directory / 'interaction.yaml'
    path = task_path if selection is None else _profile_path(directory, 'boxes', selection)
    payload = yaml.safe_load(path.read_text())
    if isinstance(payload, dict) and 'box_config' in payload:
        reference = payload['box_config']
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f'{path}: box_config must name a box YAML file')
        task_path, settings = path, payload
        path = task_path.parent / reference
        registry = yaml.safe_load(path.read_text())
    elif selection is not None and isinstance(payload, dict) and 'boxes' in payload and payload.keys() <= BOX_FIELDS:
        registry = payload
        settings = yaml.safe_load(task_path.read_text())
    else:
        # Older deployments and saved scenes keep the whole task in one file.
        return payload, path.parent, path
    if not isinstance(settings, dict):
        raise ValueError(f'{task_path} must contain an interaction configuration')
    if not isinstance(registry, dict) or 'boxes' not in registry or registry.keys() - BOX_FIELDS:
        raise ValueError(f'{path} must contain box registration fields')
    task = {k: v for k, v in settings.items() if k != 'box_config' and k not in BOX_FIELDS}
    return {**task, **registry}, task_path.parent, path


def load(directory=None, *, robot_config=None, interaction_path=None):
    directory = Path(directory) if directory else ROOT / 'configs'
    robot_path = directory / 'robot.yaml'
    if robot_config is not None:
        robot_path = _profile_path(directory, 'robots', robot_config)
    result = {}
    for name in ('robot', 'navigation', 'runtime'):
        path = robot_path if name == 'robot' else directory / f'{name}.yaml'
        with path.open() as stream:
            result[name] = yaml.safe_load(stream)
        if not isinstance(result[name], dict):
            raise ValueError(f'{path} must contain a mapping')
    payload, task_dir, registry_path = _interaction_config(directory, interaction_path)
    def validate(value, path='config'):
        if isinstance(value, dict):
            for key, item in value.items():
                validate(item, f'{path}.{key}')
        elif isinstance(value, list):
            for item in value:
                validate(item, path)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{path}: non-finite number')
    validate(result)
    from dataclasses import fields
    from grutopia_extension.interactive_navigation.mapping import MappingConfig
    unknown = set(result['navigation']['mapping']) - {f.name for f in fields(MappingConfig)}
    retired = set(result['navigation']) & {'direct_path_tracking_margin', 'visual_observation_budget_s',
        'frontier_selection_s', 'frontier_progress_timeout_s', 'frontier_goal_timeout_s',
        'frontier_scan_timeout_s', 'fresh_target_observations', 'topology_interval_s'}
    if unknown or retired or 'topology_scorer' in result['runtime']:
        raise ValueError('Retired deploy configuration; migrate from deploy/configs: ' +
                         ', '.join(sorted(unknown | retired | ({'topology_scorer'} if 'topology_scorer' in result['runtime'] else set()))))
    positive = {
        'robot': ('max_data_age_s', 'lidar_max_range',
                  'max_position_jump_m', 'max_orientation_jump_rad', 'pose_cloud_tolerance_s'),
        'navigation': ('tick_hz', 'task_timeout_s', 'max_forward_speed', 'max_lateral_speed',
                       'success_distance', 'final_goal_slow_radius', 'safe_base_height', 'fall_height',
                       'max_yaw_speed', 'route_clearance', 'navigation_half_width', 'local_map_hz', 'global_map_hz',
                       'local_map_radius', 'object_max_age_s', 'push_start_speed',
                       'push_max_speed', 'subnavigation_timeout_s',
                       'linear_acceleration', 'yaw_acceleration'),
    }
    for group, keys in positive.items():
        for key in keys:
            if key not in result[group]:
                raise ValueError(f'Missing {group}.{key}; migrate from deploy/configs')
            if type(result[group][key]) not in (int, float) or float(result[group][key]) <= 0:
                raise ValueError(f'{group}.{key} must be positive')
    control = result['runtime']['control']
    # Only the validated interaction preset can authorize contact or a field push start.
    for key in ('contact_limits', 'contact_max_duration_s', 'field_sidestep_max_mps', 'field_push_launch_speeds', 'timed_push_speeds'):
        control.pop(key, None)
    for key, value in control.items():
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f'control.{key} must be positive')
    if not 0 < control['max_tilt_degrees'] < 90 or control['stop_settle_s'] >= control['stop_timeout_s']:
        raise ValueError('Invalid tilt limit or stopping time configuration')
    if type(result['navigation']['interaction_enabled']) is not bool:
        raise ValueError('navigation.interaction_enabled must be boolean')
    from deploy.robot.world_boundary import WorldBoundary
    WorldBoundary.from_navigation(result['navigation'])
    expand = result['navigation'].get('expand_map', False)
    if type(expand) is not bool or (expand and result['navigation'].get('world_boundary')):
        raise ValueError('expand_map requires a boolean and an unfenced map')
    if result['robot']['map_frame'] == result['robot']['base_frame']:
        raise ValueError('map_frame and base_frame must differ')
    robot = result['robot']
    for key in ('stop_vertical_speed_mps', 'stop_yaw_speed_rps'):
        if key in robot and (type(robot[key]) not in (int, float) or robot[key] <= 0):
            raise ValueError(f'robot.{key} must be positive')
    if robot.get('sensor_profile') != 'mid360s_lio':
        raise ValueError('robot.sensor_profile must be mid360s_lio for registered MID-360S scans')
    if robot.get('camera_mode', 'unavailable') != 'unavailable':
        raise ValueError('RGB-D input was retired. Use MID-360S point clouds and --camera for RGB preview.')
    offset = robot['lidar_origin_offset_base_m']
    if offset is not None and (not isinstance(offset, list) or len(offset) != 3
                              or not all(type(v) in (int, float) and math.isfinite(v) for v in offset)):
        raise ValueError('lidar_origin_offset_base_m must be null or three finite metres')
    if robot['ground_z'] is not None and type(robot['ground_z']) not in (int, float):
        raise ValueError('ground_z must be null or a finite measured height')
    if 'sport_state_motion_codes' in robot:
        codes = robot['sport_state_motion_codes']
        if (not isinstance(codes, list) or not codes
                or not all(type(code) is int and 0 <= code <= 0xffffffff for code in codes)):
            raise ValueError('sport_state_motion_codes must be a nonempty list of reviewed uint32 state values')
    nav, control = result['navigation'], result['runtime']['control']
    nav['command_ttl_s'] = control['command_ttl_s']
    if nav['max_forward_speed'] > control['max_vx'] or nav['max_lateral_speed'] > control['max_vy'] or nav['max_yaw_speed'] > control['max_wz']:
        raise ValueError('Navigation velocity limits exceed SDK control limits')
    if nav['linear_acceleration'] > control['acceleration'] or nav['yaw_acceleration'] > control['angular_acceleration']:
        raise ValueError('Navigation acceleration limits exceed SDK control limits')
    if nav['global_map_hz'] > nav['local_map_hz'] or nav['local_map_hz'] > nav['tick_hz']:
        raise ValueError('Map rates must satisfy global_map_hz <= local_map_hz <= tick_hz')
    if nav['success_distance'] > .25 or nav['push_start_speed'] > nav['push_max_speed']:
        raise ValueError('Invalid goal tolerance or push speed range')
    from deploy.interaction.config import configure
    result['interaction'] = configure(result, payload, task_dir, registry_path=registry_path)
    return result


def check_control_configuration(config, *, require_takeover=True):
    """Validate the settings used by the SDK motion worker."""
    robot = config['robot']
    if not robot['network_interface'].strip():
        raise ValueError('Fill robot.yaml network_interface before enabling motion')
    mask = robot['takeover_button_mask']
    if type(mask) is not int or not 0 <= mask <= 65535:
        raise ValueError('takeover_button_mask must be an integer from 0 to 65535')
    if require_takeover and mask == 0:
        raise ValueError('Configure a nonzero takeover_button_mask for remote takeover')
    if not robot.get('sport_state_motion_codes'):
        raise ValueError('Configure sport_state_motion_codes for this robot before enabling motion')


check_motion_configuration = check_control_configuration


def check_task_inputs(robot, snapshot):
    if not snapshot.geometry_calibrated:
        raise ValueError('尚未测量 ground_z / lidar_origin_offset_base_m：当前仅记录原始观测，不建导航地图')
