"""Robot console. Start observing; task keys enable motion. Replay never connects to the robot."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    # Resolve from this file, never from a developer's absolute path or shell cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    import argparse
    from deploy.app.config import load
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-dir', type=Path)
    parser.add_argument('--robot-config', metavar='NAME_OR_PATH',
                        help='robot calibration name in configs/robots (e.g. fastlio) or path to a robot YAML file')
    parser.add_argument('--box-config', metavar='NAME_OR_PATH',
                        help='box profile name in configs/boxes (e.g. 37x47x45) or path to a box YAML file')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='offline dependency/config check; no network or motion')
    mode.add_argument('--diagnose', action='store_true', help='read-only ROS receipt/interface diagnostic; no SDK')
    parser.add_argument('--duration', type=float, default=10., help='diagnostic subscription duration, 1..60 seconds')
    mode.add_argument('--allow-motion', action='store_true', help=argparse.SUPPRESS)
    mode.add_argument('--observe-only', dest='allow_motion', action='store_false',
                      help='observe and map without enabling motion through task keys')
    mode.add_argument('--replay', type=Path, help='recorded run directory; hardware is never initialized')
    parser.add_argument('--realtime', action='store_true',
                        help='pace a box-window replay at the recorded arrival times and count fitting time')
    mode.add_argument('--motion-test', action='store_true', help='bounded SDK acceptance trials; no ROS, map or autonomous tasks')
    parser.add_argument('--task', choices=('observe', 'navigate'), default='observe', help='replay task only')
    parser.add_argument('--goal', nargs=2, type=float, metavar=('X', 'Y'))
    parser.add_argument('--output', type=Path, help='diagnostic/replay output only; live recording uses record.py')
    parser.add_argument('--session-port', type=int, default=8765, help='read-only data feed for view.py and record.py')
    parser.add_argument('--camera', choices=('sdk', 'ros', 'none'), default='sdk', help='front RGB preview source')
    parser.add_argument('--rgb-topic', help='sensor_msgs/Image topic for --camera ros')
    mode.add_argument('--demo', action='store_true', help='synthetic inputs through the real mapper; no robot connection')
    parser.add_argument('--demo-seconds', type=float, default=0., help='optional demo time limit; 0 runs until Ctrl+C')
    parser.set_defaults(allow_motion=True)
    args = parser.parse_args(argv)
    if args.realtime and args.replay is None:
        parser.error('--realtime requires --replay')
    args.allow_motion = args.allow_motion and not (
        args.check or args.diagnose or args.demo or args.replay is not None or args.motion_test)
    if not 1 <= args.session_port <= 65535 or not 0 <= args.demo_seconds <= 86400:
        parser.error('invalid session port or demo duration')
    if args.output and not (args.diagnose or args.replay):
        parser.error('live output is managed by python record.py --output PATH')
    if args.diagnose and not 1 <= args.duration <= 60:
        parser.error('--duration must be between 1 and 60 seconds')
    if args.task == 'navigate' and (not args.replay or args.goal is None):
        parser.error('--task navigate requires --replay and --goal X Y')
    if args.goal is not None and not (args.replay and args.task == 'navigate'):
        parser.error('--goal is only used with --replay --task navigate')
    if args.demo_seconds and not args.demo:
        parser.error('--demo-seconds requires --demo')
    try:
        config = load(args.config_dir, robot_config=args.robot_config, interaction_path=args.box_config)
        args.box_window = config['interaction']['tracking_enabled'] and not (
            args.check or args.diagnose or args.demo or args.motion_test)
        if args.realtime and not args.box_window:
            parser.error('--realtime requires registered box tracking')
        if args.motion_test:
            from deploy.app.motion_test import run
            return run(args, config)
        if args.camera == 'ros' and not args.demo and not (args.check or args.diagnose or args.replay):
            if not (args.rgb_topic or config['robot']['rgb_topic']):
                parser.error('--camera ros requires --rgb-topic or robot.yaml rgb_topic')
        if args.diagnose:
            from deploy.robot.diagnostics import run
            return run(config, args.duration, args.output or Path('ros_diagnostic.json'))
        from deploy.app.runtime import check, run_live, run_replay
        if args.check:
            return check(config)
        if args.replay:
            return run_replay(args, config)
        return run_live(args, config)
    except (ValueError, ImportError, OSError, RuntimeError) as error:
        print(f'部署程序未就绪：{error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    # Navigation, sensor acquisition and visualization already have their own
    # processes. Eight BLAS/OpenCV threads per process delay incoming scans on Orin.
    import os
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OPENCV_FOR_THREADS_NUM', '1')
    raise SystemExit(main())
