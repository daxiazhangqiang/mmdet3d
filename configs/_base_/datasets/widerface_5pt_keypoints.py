dataset_info = dict(
    dataset_name='widerface_5pt',
    keypoint_info={
        0: dict(name='left_eye', id=0, color=[255, 0, 255], type='upper', swap='right_eye'),
        1: dict(name='right_eye', id=1, color=[0, 255, 0], type='upper', swap='left_eye'),
        2: dict(name='nose', id=2, color=[0, 0, 255], type='upper', swap=''),
        3: dict(name='left_mouth_corner', id=3, color=[255, 255, 255], type='lower', swap='right_mouth_corner'),
        4: dict(name='right_mouth_corner', id=4, color=[0, 255, 255], type='lower', swap='left_mouth_corner'),
    },
    skeleton_info={},
    joint_weights=[1.0, 1.0, 1.0, 1.0, 1.0],
    # Per-keypoint annotation standard deviation (normalized by bbox sqrt area)
    sigmas=[0.025, 0.025, 0.026, 0.035, 0.035],
)
