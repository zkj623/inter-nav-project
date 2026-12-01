"""Bounded test geometry for regressions recorded in the original surveyed room."""
from deploy.app.config import ROOT, load

SURVEYED_ROOM = ROOT / 'tests/fixtures/surveyed_room'


def fixed_box_config():
    return load(SURVEYED_ROOM, interaction_path=SURVEYED_ROOM/'box_30x80x30.yaml')
