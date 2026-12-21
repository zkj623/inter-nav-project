"""Synthetic 2-D example and test fixtures. No model files or scene data are used."""
import numpy as np
from scipy import ndimage as ndi
import bk_core


def cuboid():
    """An original closed rectangular box, with a 36 x 28 cm footprint."""
    vertices = np.array([(x, y, z)
                         for z in (0., .32)
                         for y in (-.14, .14)
                         for x in (-.18, .18)])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 5, 7], [4, 7, 6],
                      [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                      [0, 2, 6], [0, 6, 4], [1, 3, 7], [1, 7, 5]])
    return vertices, faces


def sample():
    """Make a two-room scene. The three boxes and all detector fields are invented."""
    pitch = .03
    walls = np.zeros((151, 211), dtype=bool)
    walls[[0, -1], :] = True
    walls[:, [0, -1]] = True
    walls[:, 105] = True
    walls[49:102, 105] = False
    clearance = ndi.distance_transform_edt(~walls) * pitch
    fields = dict(origin=np.zeros(2), blocked=walls, resolution=pitch,
                  nominal=clearance > .36, optimistic=clearance > .25)
    centers = [[3.15, 2.25, 0.], [1.05, .96, 0.], [5.19, 3.54, 0.]]
    records = [dict(track=f'B{j:02}', asset='basket_woven', xyz_m=p,
                    headings_deg=[0.], used_views=['v00', 'v01'],
                    observed_views=['v00', 'v01'], evidence=['clip'],
                    support_points=500, fit_mm=1., model_margin_mm=None,
                    validation_mm=None)
               for j, p in enumerate(centers, 1)]
    # S01 is only a schema fixture for the validator, not a release room.
    obs = dict(schema='basket-local/1', scene='S01', frame='world_xyz_m_zup_yaw_deg',
               frames=2, tracks=records, physical_execution_authorized=False)
    seed = dict(anchors_local_m=[[0., -.14, .2], [0., .14, .2]])
    return obs, fields, seed


def example(validate_tracks):
    """Run the input validation, subset selection and full planar search without disk I/O."""
    observations, fields, seed = sample()
    tracks = validate_tracks(observations, 'S01', fields, seed)
    request = dict(scene='S01', instances=3, category='basket_woven')
    scene = bk_core.scene(request, tracks, fields, None)
    solver = bk_core.Strategy(scene, fields['blocked'], None)
    task = dict(id='demo', start_position_m=[.90, 2.25], goal_position_m=[5.40, 2.25],
                start_yaw_rad=0., goal_tolerance_m=.5)
    result = solver.solve_request(task)
    plan = result['plan']
    return dict(case='synthetic two-room example, box meshes and invented tracks',
                decision=result['next_step'], removal_options=result['sets']['guard'],
                order=[s['key'] for s in plan['stages']] if plan else [],
                projected_path_m=plan['whole_base_m'] if plan else None,
                physical_execution_authorized=False)
