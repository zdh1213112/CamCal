"""EGOViewer recording I/O. Adapted from ego-apriltag, see licenses/ego-apriltag.txt."""

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import yaml

from .camera import STREAMS, load_cameras


def load_recording(directory):
    directory = Path(directory)
    if directory.is_file() and directory.suffix.lower() == ".mcap":
        from .mcap_reader import inspect_standalone_mcap, read_mcap_cameras

        calibration, metadata, topics = inspect_standalone_mcap(directory, STREAMS)
        cameras = load_cameras(calibration)
        metadata, timestamps = read_mcap_cameras([directory], metadata, STREAMS, topics)
        return metadata, cameras, timestamps
    if not directory.is_dir():
        raise ValueError(
            f"Recording path does not exist or is not a directory or supported MCAP: {directory}"
        )
    metadata_paths = sorted(directory.glob("meta_*.json"))
    if not metadata_paths:
        raise ValueError(
            f"No meta_*.json found in {directory}. "
            "Pass the original EGOViewer recording directory (usually under recordings/); "
            "--out specifies where to save the calibration."
        )
    if len(metadata_paths) > 1:
        raise ValueError(
            f"Multiple meta_*.json files found in {directory}; pass one recording directory"
        )
    metadata = json.loads(metadata_paths[0].read_text())
    calibration_path = directory / metadata["files"]["calibration_camera"]
    cameras = load_cameras(yaml.safe_load(calibration_path.read_text()))
    if metadata.get("device", {}).get("name") == "EGO-4B":
        streams = metadata.get("streams", {})
        for camera_id, stream in STREAMS.items():
            camera = cameras[camera_id]
            profile = streams.get(f"color_{stream}", {})
            video_size = (profile.get("width"), profile.get("height"))
            # The EGO-4B 1600x1200 profile removes 160 columns from each side of the factory image.
            if (camera.width, camera.height) == (1920, 1200) and video_size == (1600, 1200):
                intrinsics = camera.K.copy()
                intrinsics[0, 2] -= (camera.width - video_size[0]) / 2
                cameras[camera_id] = replace(camera, K=intrinsics, width=video_size[0])
    files = metadata["files"]
    missing_pts = [
        f"video_{stream}_pts" for stream in STREAMS.values() if f"video_{stream}_pts" not in files
    ]
    if missing_pts:
        if Path(files.get("recording", "")).suffix.lower() != ".mcap":
            raise ValueError(
                f"Recording metadata lacks timestamp files ({', '.join(missing_pts)}) "
                "and declares no MCAP recording"
            )
        from .mcap_reader import read_mcap_recording

        metadata, timestamps = read_mcap_recording(directory, metadata, STREAMS)
        return metadata, cameras, timestamps
    # EGOViewer PTS CSVs may include optional gap/sequence columns (including blanks).
    # Only the first column, timestamp_us, is needed for frame association.
    timestamps = {
        camera_id: np.loadtxt(
            directory / files[f"video_{stream}_pts"],
            delimiter=",",
            usecols=0,
            dtype=np.int64,
            skiprows=1,
            ndmin=1,
        )
        for camera_id, stream in STREAMS.items()
    }
    return metadata, cameras, timestamps


def matched_frame_indices(reference_times, camera_times, max_sync_us):
    """Map each reference timestamp to a camera frame index, or -1 if missing."""
    if not len(camera_times):
        return np.full(len(reference_times), -1, dtype=int)
    insertion = np.searchsorted(camera_times, reference_times)
    before = np.clip(insertion - 1, 0, len(camera_times) - 1)
    after = np.clip(insertion, 0, len(camera_times) - 1)
    delta_before = np.abs(camera_times[before] - reference_times)
    delta_after = np.abs(camera_times[after] - reference_times)
    nearest = np.where(delta_before <= delta_after, before, after)
    return np.where(np.minimum(delta_before, delta_after) <= max_sync_us, nearest, -1)


def read_matched_frames(capture, indices, camera_id):
    """Read frames in reference order, preserving holes and avoiding redundant seeks."""
    last, image = None, None
    for frame in indices:
        if frame < 0:
            yield None
            continue
        if frame != last:
            if (last is None or frame != last + 1) and not capture.set(
                cv2.CAP_PROP_POS_FRAMES, int(frame)
            ):
                raise RuntimeError(f"Cannot seek {camera_id} to frame {frame}")
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot decode {camera_id}/{frame}")
            last = frame
        yield image
