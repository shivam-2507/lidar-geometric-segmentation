"""Real-frame SDK alignment checks; no installation or downloads."""

def validate_frame(frame):
    from pathlib import Path
    import numpy as np
    from waymo_open_dataset import v2
    from waymo_open_dataset.v2.perception.utils import lidar_utils
    from geometric.data_parser import convert_waymo_frame, FRAME_KEYS
    lidar_frame, calibration_row = frame.lidar_frame, frame.calibration_row
    lidar_pose_row, vehicle_pose_row = frame.lidar_pose_row, frame.vehicle_pose_row
    label_frame = frame.label_frame
    # Validate both returns on the selected real frame; no additional downloads.
    import hashlib
    import geometric.data_parser as parser
    print('Remote parser SHA256:', hashlib.sha256(Path(parser.__file__).read_bytes()).hexdigest())
    for return_index in (1, 2):
        checked = convert_waymo_frame(lidar_frame, calibration_row,
            lidar_pose_row=lidar_pose_row, vehicle_pose_row=vehicle_pose_row,
            label_row=label_frame, return_index=return_index)
        ri = getattr(v2.LiDARComponent.from_dict(lidar_frame), f'range_image_return{return_index}')
        raw = ri.tensor.numpy()
        labels = getattr(v2.LiDARSegmentationLabelComponent.from_dict(label_frame), f'range_image_return{return_index}').tensor.numpy()
        mask = raw[..., 0] > 0
        pixels = np.argwhere(mask)
        np.testing.assert_array_equal(checked['pixel_indices'], pixels)
        np.testing.assert_array_equal(checked['valid_mask'], mask)
        np.testing.assert_array_equal(checked['semantic_labels'], labels[pixels[:, 0], pixels[:, 1], 1])
        np.testing.assert_array_equal(checked['instance_labels'], labels[pixels[:, 0], pixels[:, 1], 0])
        np.testing.assert_array_equal(checked['intensity'], raw[..., 1][mask])
        np.testing.assert_array_equal(checked['elongation'], raw[..., 2][mask])
        np.testing.assert_array_equal(checked['labeled_mask'], checked['semantic_labels'] != 0)
        cartesian = lidar_utils.convert_range_image_to_cartesian(ri,
            v2.LiDARCalibrationComponent.from_dict(calibration_row),
            pixel_pose=v2.LiDARPoseComponent.from_dict(lidar_pose_row).range_image_return1,
            frame_pose=v2.VehiclePoseComponent.from_dict(vehicle_pose_row)).numpy()
        np.testing.assert_allclose(checked['points'], cartesian[mask])
        assert checked['motion_compensated'] and np.isfinite(checked['points']).all()
        assert checked['points'].shape == (int(mask.sum()), 3)
        assert checked['points'][checked['labeled_mask']].shape[0] == np.count_nonzero(labels[..., 1][mask])
        print('PASS return', return_index, 'points', len(checked['points']), 'labeled', int(checked['labeled_mask'].sum()))

    def expect_rejected(name, **overrides):
        kwargs = dict(lidar_row=lidar_frame, calibration_row=calibration_row,
                      lidar_pose_row=lidar_pose_row, vehicle_pose_row=vehicle_pose_row, label_row=label_frame)
        kwargs.update(overrides)
        try:
            convert_waymo_frame(**kwargs)
        except ValueError as exc:
            print('PASS rejected', name, ':', exc)
        else:
            raise AssertionError('Accepted ' + name)
    for name, row, keys in (
        ('calibration_row', calibration_row, (FRAME_KEYS[0], FRAME_KEYS[2])),
        ('lidar_pose_row', lidar_pose_row, FRAME_KEYS),
        ('vehicle_pose_row', vehicle_pose_row, FRAME_KEYS[:2]),
        ('label_row', label_frame, FRAME_KEYS)):
        for key in keys:
            bad = dict(row)
            bad[key] = str(row[key]) + '_wrong' if key == FRAME_KEYS[0] else row[key] + 1
            expect_rejected(name + '/' + key, **{name: bad})
    expect_rejected('missing vehicle pose', vehicle_pose_row=None)
    expect_rejected('missing pixel pose', lidar_pose_row=None)
    expect_rejected('invalid return', return_index=3)
    bad_labels = dict(label_frame)
    bad_labels['[LiDARSegmentationLabelComponent].range_image_return1.shape'] = [1, 1, 2]
    bad_labels['[LiDARSegmentationLabelComponent].range_image_return1.values'] = [0, 0]
    expect_rejected('label dimensions', label_row=bad_labels)
    uncorrected = convert_waymo_frame(lidar_frame, calibration_row)
    assert not uncorrected['motion_compensated'] and uncorrected['semantic_labels'] is None
    print('PASS optional poses/labels; all real-frame validation checks passed')
