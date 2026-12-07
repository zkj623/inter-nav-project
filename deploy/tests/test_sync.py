"""Exercise the real rsync file selection against a disposable local device."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from deploy.app.config import REPO


@pytest.fixture
def sync_workspace(tmp_path):
    if shutil.which('rsync') is None:
        pytest.skip('rsync is required to exercise deployment sync')
    source, target = tmp_path/'source', tmp_path/'robot'
    (source/'deploy/configs').mkdir(parents=True)
    (source/'deploy/scripts').mkdir()
    shutil.copyfile(REPO/'deploy/scripts/sync.sh', source/'deploy/scripts/sync.sh')
    (source/'deploy/run.py').write_text('version = "new"\n')
    (source/'deploy/configs/robot.yaml').write_text('ground_z: 0\n')
    (source/'deploy/configs/interaction.yaml').write_text('tracking_enabled: false\n')
    (source/'deploy/configs/navigation.yaml').write_text('expand_map: true\n')
    subprocess.run(['git', 'init', '-q', str(source)], check=True)
    subprocess.run(['git', '-C', str(source), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(source), '-c', 'user.name=Sync Test', '-c', 'user.email=test@example.invalid',
                    'commit', '-qm', 'fixture'], check=True)
    # Start rsync's real receiver locally, replacing only the SSH transport.
    transport = tmp_path/'local-rsh'
    transport.write_text('#!/bin/sh\n[ "$1" = fake ] || exit 1\nshift\nexec "$@"\n')
    transport.chmod(0o755)

    def sync(*options, check=True):
        return subprocess.run(['bash', 'scripts/sync.sh', 'fake', str(target), *options], cwd=source/'deploy',
                              env={**os.environ, 'RSYNC_RSH': str(transport)}, check=check,
                              capture_output=True, text=True)

    return source, target, sync


def test_code_sync_updates_device_calibration_and_seeds_missing_files(sync_workspace):
    source, target, sync = sync_workspace
    (target/'deploy/configs').mkdir(parents=True)
    (target/'deploy/run.py').write_text('version = "old"\n')
    # Same size and mtime as the new code, e.g. after restoring a checkout.
    for root in (source, target):
        os.utime(root/'deploy/run.py', (1000, 1000))
    def imported_version():
        return subprocess.check_output([sys.executable, '-c', 'import run; print(run.version)'],
                                       cwd=target/'deploy', text=True).strip()

    assert imported_version() == 'old'  # Leave an ordinary timestamp-based .pyc.
    measured = 'ground_z: -0.012\ntakeover_button_mask: 4096\n'
    (target/'deploy/configs/robot.yaml').write_text(measured)
    preview = sync()
    assert 'deploy/run.py' in preview.stdout and 'deploy/configs/robot.yaml' in preview.stdout
    assert (target/'deploy/configs/robot.yaml').read_text() == measured
    assert (target/'deploy/run.py').read_text() == 'version = "old"\n'
    assert not (target/'deploy/configs/interaction.yaml').exists()
    sync('--apply')
    assert imported_version() == 'new'
    assert (target/'deploy/configs/robot.yaml').read_bytes() == (source/'deploy/configs/robot.yaml').read_bytes()
    assert (target/'deploy/configs/interaction.yaml').read_text() == 'tracking_enabled: false\n'
    assert json.loads((target/'.deploy-source.json').read_text())['dirty_worktree'] is False
    (source/'deploy/run.py').unlink()
    sync('--apply')
    assert json.loads((target/'.deploy-source.json').read_text())['dirty_worktree'] is True
    assert (target/'deploy/run.py').read_text() == 'version = "new"\n'


def test_sync_updates_local_profiles_and_preserves_device_selection(sync_workspace):
    source, target, sync = sync_workspace
    name = 'navigation.yaml'
    preset = target/'deploy/configs'/name
    profiles = source/'deploy/configs/robots'
    profiles.mkdir()
    (source/'deploy/configs/robot.yaml').rename(profiles/'swarm-lio.yaml')
    (source/'deploy/configs/robot.yaml').symlink_to('robots/swarm-lio.yaml')
    (profiles/'fastlio.yaml').write_text('ground_z: 0.0\n')
    field = source/'deploy/configs-field/robot.yaml'
    field.parent.mkdir()
    field.write_text('ground_z: 0.0\n')
    assert name in sync().stdout
    assert not target.exists()
    sync('--apply')
    preset.write_text('old: true\n')
    calibration = target/'deploy/configs/robot.yaml'
    assert os.readlink(calibration) == 'robots/swarm-lio.yaml'
    calibration.unlink()
    calibration.symlink_to('robots/fastlio.yaml')
    # Change existing profiles on the developer machine, including a legacy config directory.
    (profiles/'fastlio.yaml').write_text('ground_z: 0.2\n')
    field.write_text('ground_z: 0.3\n')
    device_only = target/'deploy/configs/robots/third.yaml'
    device_only.write_text('ground_z: -0.3\n')
    (source/'deploy/configs/new_scene.yaml').write_text('first_push: true\n')
    preview = sync()
    for filename in (name, 'robots/fastlio.yaml', 'new_scene.yaml'):
        assert 'deploy/configs/'+filename in preview.stdout
    assert 'deploy/configs-field/robot.yaml' in preview.stdout
    assert preset.read_text() == 'old: true\n'
    assert calibration.read_text() == 'ground_z: 0.0\n'
    sync('--apply')
    assert preset.read_bytes() == (source/'deploy/configs'/name).read_bytes()
    assert os.readlink(calibration) == 'robots/fastlio.yaml'
    assert calibration.read_text() == 'ground_z: 0.2\n'
    assert (target/'deploy/configs-field/robot.yaml').read_bytes() == field.read_bytes()
    assert device_only.read_text() == 'ground_z: -0.3\n'
    assert (target/'deploy/configs/robots/swarm-lio.yaml').read_bytes() == (profiles/'swarm-lio.yaml').read_bytes()
    assert (target/'deploy/configs/new_scene.yaml').read_text() == 'first_push: true\n'
    assert 'deploy/configs/robots/fastlio.yaml' not in sync().stdout


def test_invalid_config_stops_before_transfer(sync_workspace):
    _, target, sync = sync_workspace
    for name in ('missing.yaml', '../configs/robot.yaml'):
        assert sync('--apply', '--config', name, check=False).returncode == 2
        assert not target.exists()


def test_receiver_content_mismatch_fails_before_publishing_provenance(sync_workspace, tmp_path, monkeypatch):
    _, target, sync = sync_workspace
    transport = tmp_path/'local-rsh'
    transport.write_text('''#!/bin/sh
[ "$1" = fake ] || exit 1
shift
"$@" || exit $?
if [ -f "$TEST_RECEIVED_FILE" ]; then
    echo "unexpected content" > "$TEST_RECEIVED_FILE"
fi
''')
    monkeypatch.setenv('TEST_RECEIVED_FILE', str(target/'deploy/configs/robot.yaml'))
    result = sync('--apply', check=False)
    assert result.returncode != 0
    assert '内容复核失败' in result.stderr and 'deploy/configs/robot.yaml' in result.stderr
    assert not (target/'.deploy-source.json').exists()
