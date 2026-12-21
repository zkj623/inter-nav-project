"""Transform an isolated grasp seed to a basket frame. No actuation or IK."""
import argparse
import json
import math
from pathlib import Path

SEED=Path(__file__).with_name('basket_test')/'grasp_seed.json'

def base_pose(x,y,yaw_rad,opposite=False):
    """Given observed basket origin (meters, radians), return base x,y,yaw.
    Opposite is an untested 180-degree alternative, not a verified grasp.
    """
    p=json.loads(SEED.read_text())['plan']
    yaw=yaw_rad-math.radians(p['object_yaw_deg'])+(math.pi if opposite else 0.)
    dx,dy=p['object_position'][:2]
    c,s=math.cos(yaw),math.sin(yaw)
    return [x-c*dx+s*dy,y-s*dx-c*dy,math.atan2(s,c)]

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('x',type=float)
    cli.add_argument('y',type=float)
    cli.add_argument('yaw_rad',type=float)
    args=cli.parse_args()
    print(json.dumps(dict(base_xy_yaw=base_pose(args.x,args.y,args.yaw_rad),
                          scope='initial guess only; check footprint, approach and arm clearance')))
