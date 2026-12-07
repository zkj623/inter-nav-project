"""Bounded test geometry for regressions recorded in the original surveyed room."""
import tempfile
from pathlib import Path

import yaml

from deploy.app.config import ROOT, load

SURVEYED_ROOM = ROOT / 'tests/fixtures/surveyed_room'

# Timed-push request the legacy verified pipeline scenarios were recorded with.
LEGACY_TIMED_PUSH_SPEED_MPS = .50
_LEGACY_DIR = tempfile.TemporaryDirectory(prefix='legacy_interaction_')


def fixed_box_config():
    return load(SURVEYED_ROOM, interaction_path=SURVEYED_ROOM/'box_30x80x30.yaml')


def legacy_config(directory=None, *, interaction_path=None):
    """Release config on the verified first-push pipeline.

    Same as setting ``direct_push.enabled: false`` and the recorded 0.5 m/s
    push request in configs/interaction.yaml. Keeps the legacy face review,
    landing re-checks and boundary vetoes covered with the room geometry
    they were recorded in (a faster legacy stroke is stretched to 2 s and no
    longer fits those rooms).
    """
    source = Path(interaction_path) if interaction_path is not None else ROOT/'configs/interaction.yaml'
    payload = yaml.safe_load(source.read_text())
    if 'box_config' in payload:
        # These recorded rooms contain the original long carton.
        payload['box_config'] = str(ROOT/'configs/boxes/30x80x30.yaml')
    payload['direct_push'] = dict(payload.get('direct_push') or {}, enabled=False)
    payload['timed_push_speed_mps'] = LEGACY_TIMED_PUSH_SPEED_MPS
    if isinstance(payload.get('contact_profile'), str):
        payload['contact_profile'] = str((source.parent/payload['contact_profile']).resolve())
    path = Path(_LEGACY_DIR.name)/f'{source.stem}_legacy.yaml'
    path.write_text(yaml.safe_dump(payload))
    cfg = load(directory, interaction_path=path)
    assert cfg['interaction']['direct_push'] is None
    return cfg
