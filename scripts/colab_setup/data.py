"""Official Waymo component access with the existing bounded-cache workflow."""

def connect_data(runtime):
    from pathlib import Path
    import os
    from types import SimpleNamespace
    DATA, CACHE = runtime.data, runtime.cache
    # 2. Official Waymo Perception v2.0.1: metadata listing + on-demand local cache.
    import google.auth, shutil, threading
    from google.cloud import storage
    import pyarrow.parquet as pq
    credentials, _ = google.auth.default()
    gcs = storage.Client(project='waymo-open-dataset', credentials=credentials)
    BUCKET = 'waymo_open_dataset_v_2_0_1'
    bucket = gcs.bucket(BUCKET)
    COMPONENTS = ('lidar','lidar_segmentation','lidar_calibration','lidar_pose','vehicle_pose')
    CACHE_LIMIT_BYTES = 4_000_000_000
    _cache_lock = threading.Lock()
    def list_segments(split='training'):
        if split not in ('training','validation','testing'): raise ValueError(split)
        return sorted(Path(b.name).stem for b in gcs.list_blobs(BUCKET,prefix=f'{split}/lidar/') if b.name.endswith('.parquet'))
    def component_path(split, component, segment):
        if split not in ('training','validation','testing') or component not in COMPONENTS:
            raise ValueError('Unknown split/component')
        if not segment or any(c not in '0123456789_' for c in segment): raise ValueError('Invalid segment ID')
        name=f'{split}/{component}/{segment}.parquet'
        blob=bucket.get_blob(name)
        if blob is None: raise FileNotFoundError(name)
        with _cache_lock:
            for p in (DATA/f'{split}_{component}_{segment}.parquet', DATA/'waymo_v2_0_1'/name, CACHE/name):
                if p.exists() and p.stat().st_size==blob.size: return p
            target=CACHE/name
            used=sum(p.stat().st_size for p in CACHE.rglob('*') if p.is_file())
            if used+blob.size>CACHE_LIMIT_BYTES: raise RuntimeError('4 GB temporary cache full. Remove unneeded files under /content/waymo_gcp_cache first.')
            if shutil.disk_usage('/content').free<blob.size+1_000_000_000: raise RuntimeError('Insufficient runtime disk')
            target.parent.mkdir(parents=True,exist_ok=True)
            partial=target.with_suffix('.partial')
            blob.download_to_filename(str(partial),checksum='crc32c',if_generation_match=int(blob.generation),timeout=300)
            os.replace(partial,target)
            return target
    def read_component(split, component, segment, columns=None, batch_size=1):
        # Iterate bounded batches instead of expanding a whole LiDAR segment in RAM.
        return pq.ParquetFile(component_path(split,component,segment)).iter_batches(batch_size=batch_size,columns=columns)
    training_segments=list_segments('training')
    validation_segments=list_segments('validation')
    print('Official bucket:',BUCKET)
    print(len(training_segments),'training segments;',len(validation_segments),'validation segments')
    print('Use component_path(...) for a file, or read_component(...) for Arrow batches in this kernel.')

    return SimpleNamespace(training_segments=training_segments, validation_segments=validation_segments, component_path=component_path, read_component=read_component, cache=CACHE)

def load_labeled_frame(data, selected_segment='10017090168044687777_6380_000_6400_000'):
    import pyarrow.parquet as pq
    from types import SimpleNamespace
    training_segments = data.training_segments
    component_path, read_component, CACHE = data.component_path, data.read_component, data.cache
    # Fetch one labeled training example; reuse Drive files/cache before downloading.
    import numpy as np
    cols=['[LiDARComponent].range_image_return1.values','[LiDARComponent].range_image_return1.shape']
    # Set to None to search the first 20 training segments for labels.
    SELECTED_SEGMENT = selected_segment
    if SELECTED_SEGMENT is not None and SELECTED_SEGMENT not in training_segments:
        raise ValueError('Selected segment is not in the training split')
    TRAIN_SEGMENT=None
    for candidate in ([SELECTED_SEGMENT] if SELECTED_SEGMENT else training_segments[:20]):
        candidate_labels=component_path('training','lidar_segmentation',candidate)
        if pq.ParquetFile(candidate_labels).metadata.num_rows:
            TRAIN_SEGMENT=candidate
            label_frame=next(pq.ParquetFile(candidate_labels).iter_batches(batch_size=1)).to_pylist()[0]
            break
    assert TRAIN_SEGMENT is not None, 'No labels in the selected candidates; choose a labeled training segment.'
    KEYS=['key.segment_context_name','key.frame_timestamp_micros','key.laser_name']
    assert all(k in label_frame for k in KEYS), label_frame.keys()
    lidar_frame=None
    for batch in read_component('training','lidar',TRAIN_SEGMENT,batch_size=1):
        row=batch.to_pylist()[0]
        if all(row[k]==label_frame[k] for k in KEYS):
            lidar_frame=row
            break
    assert lidar_frame is not None, 'Matching LiDAR frame not found'
    range_image=np.asarray(lidar_frame[cols[0]],dtype=np.float32).reshape(lidar_frame[cols[1]])
    # Fetch only the calibration/poses for this selected segment into temporary cache.
    from geometric.data_parser import matching_component_row, convert_waymo_frame, FRAME_KEYS
    calibration_row = matching_component_row(
        component_path('training', 'lidar_calibration', TRAIN_SEGMENT),
        lidar_frame, (FRAME_KEYS[0], FRAME_KEYS[2]))
    lidar_pose_row = matching_component_row(
        component_path('training', 'lidar_pose', TRAIN_SEGMENT), lidar_frame, FRAME_KEYS)
    vehicle_pose_row = matching_component_row(
        component_path('training', 'vehicle_pose', TRAIN_SEGMENT), lidar_frame, FRAME_KEYS[:2])
    sample = convert_waymo_frame(
        lidar_frame, calibration_row, lidar_pose_row=lidar_pose_row,
        vehicle_pose_row=vehicle_pose_row, label_row=label_frame)
    points = sample['points']
    semantic_labels = sample['semantic_labels']
    labeled_mask = sample['labeled_mask']
    assert len(points) == len(semantic_labels) == int(sample['valid_mask'].sum())
    print('TRAIN_SEGMENT:', TRAIN_SEGMENT)
    print('Calibrated, motion-compensated XYZ:', points.shape)
    print('Aligned semantic labels:', semantic_labels.shape)
    print('Labeled points:', int(labeled_mask.sum()))
    print('Ready: calibrated frame and aligned labels')
    print('Runtime cache MB:', round(sum(p.stat().st_size for p in CACHE.rglob('*') if p.is_file())/1e6, 1))

    return SimpleNamespace(segment=TRAIN_SEGMENT, lidar_frame=lidar_frame, calibration_row=calibration_row, lidar_pose_row=lidar_pose_row, vehicle_pose_row=vehicle_pose_row, label_frame=label_frame, sample=sample)
