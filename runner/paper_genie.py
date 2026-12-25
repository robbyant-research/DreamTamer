"""Native four-observation Genie rollout on the shared AgiBot panels."""
import json

CAMERAS = ("head", "hand_left", "hand_right")
HISTORY, CHUNK = 4, 25

def chunk_indices(index):
    """Exactly the np.linspace(...).astype(int16) memory used upstream."""
    import numpy as np
    stop = HISTORY + index * CHUNK
    memory = list(range(HISTORY)) if index == 0 else np.linspace(0, stop-1, HISTORY).astype('int16').tolist()
    return memory, list(range(stop, stop+CHUNK))


def generate(runtime, observation, full_condition, seed, chunks):
    import torch
    videos = observation.clone().cpu()
    generator = torch.Generator(device=runtime.device).manual_seed(seed)
    with torch.inference_mode():
        for index in range(chunks):
            memory, future = chunk_indices(index)
            assert videos.shape[2] == future[0]
            obs = videos[:, :, memory].clone()
            cond = full_condition[:, :, memory + future].permute(1, 0, 2, 3, 4)
            pred = runtime.pipe.infer(video=obs.permute(0, 2, 1, 3, 4).to(runtime.device),
                cond_to_concat=cond.to(runtime.device), prompt=['best quality, consistent and smooth motion, realistic, clear and distinct.'],
                negative_prompt=None, height=obs.shape[-2], width=obs.shape[-1], n_view=3,
                num_frames=CHUNK, num_inference_steps=15, n_prev=HISTORY, guidance_scale=1.0,
                merge_view_into_width=False, generator=generator, output_type='pt', postprocess_video=False)['frames']
            assert pred.shape == (3, 3, CHUNK, obs.shape[-2], obs.shape[-1])
            videos = torch.cat((videos, pred.detach().cpu()), dim=2).clamp(-1, 1)
    return videos

def raw_timestamp_audit(timestamps, start, length):
    """The raw export aligns frames by row, not wall-clock / 30 Hz resampling."""
    import numpy as np
    timestamps = np.asarray(timestamps)
    window = timestamps[start:start+length]
    if len(window) != length:
        raise ValueError(f'short timestamp window: {len(window)} != {length}')
    # Subtract before float conversion: epoch nanoseconds exceed float precision.
    elapsed = (window-window[0]).astype(np.float64)/1e9
    gaps = np.diff(elapsed)
    if not np.isfinite(elapsed).all() or not np.all(gaps > 0):
        raise ValueError('non-finite or non-increasing raw timestamps')
    return dict(alignment='exported_row_index', max_gap_seconds=float(gaps.max()),
        max_nominal_30hz_drift_seconds=float(np.abs(elapsed-np.arange(length)/30).max()))


def load_case(cid, root, prep_root, sample_size, chunks):
    """Read the requested native window and check it against the original conditioning."""
    total = HISTORY + CHUNK * chunks
    import cv2
    import numpy as np
    import torch
    from data.agibot import RawTaskWindowReader, shard_records
    prep = prep_root / 'prep' / cid
    source = json.loads((prep/'source.json').read_text())
    start, task, ep = source['start'], source['task_id'], source['raw_episode_id']
    timestamp_audit = None
    if source['source_repo'].startswith('raw_'):
        import h5py
        h5path = f'proprio_stats/{task}/{ep}/proprio_stats.h5'
        with h5py.File(root/h5path) as f:
            ts = np.asarray(f['timestamp'])
        timestamp_audit = raw_timestamp_audit(ts,start,total)
        obs_dir = 'observations' if (root/'observations'/str(task)/str(ep)/'videos').is_dir() else 'observations_rgb'
        record = dict(task_id=task, raw_episode_id=ep, length=len(ts), proprio_path=h5path,
            cameras={c:dict(video_path=f'{obs_dir}/{task}/{ep}/videos/{c}_color.mp4',from_timestamp=0.) for c in CAMERAS},
            calibration={c:dict(intrinsic_path=f'parameters/{task}/{ep}/camera/{c}_intrinsic_params.json',
                extrinsic_path=f'parameters/{task}/{ep}/camera/{c}_extrinsic_params_aligned.json') for c in CAMERAS})
    else:
        record = shard_records(root)[task, ep]
        assert start+total <= record['length']
    reader = RawTaskWindowReader(root)
    positions, orientations, effectors, _ = reader.states(record)
    sl = slice(start,start+total)
    actions = np.concatenate((positions[sl,0], orientations[sl,0], effectors[sl,0:1],
        positions[sl,1], orientations[sl,1], effectors[sl,1:2]),axis=1).astype(np.float32)
    assert actions.shape == (total,16) and np.isfinite(actions).all()
    np.testing.assert_allclose(actions[:29],np.load(prep/'actions.npy'),rtol=1e-5,atol=1e-6)
    frames, extrinsics, intrinsics = {}, [], []
    for camera in CAMERAS:
        if timestamp_audit is not None:
            import av
            with av.open(str(root/record['cameras'][camera]['video_path'])) as container:
                stream = container.streams.video[0]
                if stream.frames != len(ts) or abs(float(stream.average_rate)-30) > 1e-3:
                    raise ValueError(f'{cid} {camera}: video rows/fps disagree with raw export')
            rows = reader._json(str(root/record['calibration'][camera]['extrinsic_path']))
            if len(rows) != len(ts):
                raise ValueError(f'{cid} {camera}: extrinsics/raw row counts disagree')
        k, e = reader.camera_arrays(record,camera,start,total)
        np.testing.assert_allclose(k,np.load(prep/f'intrinsic_{camera}.npy'),rtol=1e-5,atol=1e-5)
        np.testing.assert_allclose(e[:29],np.load(prep/f'extrinsic_{camera}.npy'),rtol=1e-5,atol=1e-5)
        native = reader.video_frames(record,camera,start,total)
        frames[camera] = [cv2.resize(f,(sample_size[1],sample_size[0]),interpolation=cv2.INTER_LINEAR) for f in native]
        # Use exactly the saved historical conditioning PNGs, independently of GT decoding.
        observation = [cv2.imread(str(prep/f'{camera}_color/{i}.png'))[:,:,::-1] for i in range(4)]
        for i,image in enumerate(observation):
            decoded = cv2.resize(native[i],(image.shape[1],image.shape[0]))
            assert np.max(np.abs(decoded.astype('int16')-image.astype('int16'))) <= 1
        h,w = native[0].shape[:2]
        k = k.copy();k[0] *= sample_size[1]/w;k[1] *= sample_size[0]/h
        intrinsics.append(k);extrinsics.append(e)
    return dict(cid=cid, prep=prep, source=source, gt=frames, actions=torch.from_numpy(actions),
        extrinsics=torch.from_numpy(np.stack(extrinsics)),intrinsics=torch.from_numpy(np.stack(intrinsics)),
        frame_ids=list(range(start,start+total)),timestamp_audit=timestamp_audit)


def prepare(runtime, data):
    import torch
    from models.genie.infer_gesim import load_images
    from utils.get_traj_maps import get_traj_maps, simple_radius_gen_func
    from utils.get_ray_maps import get_ray_maps
    total = len(data["actions"])
    size = runtime.args.data['train']['sample_size']
    observation, _ = load_images(runtime.args,data['prep'],[c+'_color' for c in CAMERAS],size=(size[1],size[0]))
    e,k = data['extrinsics'],data['intrinsics']
    trajectory = get_traj_maps(data['actions'],torch.linalg.inv(e),e,k,size,radius_gen_func=simple_radius_gen_func)*2-1
    ro,rd = get_ray_maps(k.unsqueeze(1).repeat(1,total,1,1).reshape(-1,3,3),e.reshape(-1,4,4),*size)
    rays = torch.cat((ro,rd),dim=-1).reshape(3,total,ro.shape[1],ro.shape[2],-1).permute(4,0,1,2,3)
    return observation,torch.cat((trajectory,rays),dim=0)
