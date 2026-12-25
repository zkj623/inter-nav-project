"""Reject out-of-domain single-camera requests. This monitor never changes the logged policy."""
import numpy as np,cv2
from dataset import read,apply
from robust_camera import feature
def observation(image,cal,reference):
    if image is None or image.shape!=(400,640,3):
        return dict(valid=False,reason='camera_profile',decision='request_calibrated_rgbd',physical_execution_authorized=False)
    value=float(image.mean())
    sd=float(image.std())
    rank=apply(cal,feature(image,'rank'))
    z=dict(image_mean=value,image_sd=sd,physical_execution_authorized=False)
    if not (reference['lo']<=value<=reference['hi']):
        return dict(z,valid=False,reason='exposure_shift',decision='request_calibrated_rgbd')
    if sd<reference['min_contrast']:
        return dict(z,valid=False,reason='no_contrast',decision='request_calibrated_rgbd')
    if not np.isfinite(rank).all() or abs(rank[1])>4.5 or not -5.3<=rank[0]<=9.5:
        return dict(z,valid=False,reason='unsupported_region',decision='request_calibrated_rgbd')
    return dict(z,valid=True,rank_xy_cm=rank.tolist(),decision='review_fixed_camera_estimate',reason='screen_passed')
