"""Regression tests for the calibration-only EGO reader and the public simulation rig."""

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from ego_calibration.camera import STREAMS, load_cameras
from ego_calibration.demo import demo_cameras
from ego_calibration.recording import load_recording, matched_frame_indices
from ego_calibration.solve import camera_file
from gazebo import scene


def camera_config(source):
    factory = demo_cameras()
    return camera_file(
        {"source": source, "factory": factory},
        np.array([c["kb"] for c in factory]),
        np.array([c["T"] for c in factory]),
    )


class RecordingTests(unittest.TestCase):
    def test_time_association(self):
        reference = np.array([0, 100, 200, 300, 400])
        actual = np.array([5, 95, 105, 206, 400])
        # Equal distances prefer the earlier frame. Out-of-tolerance samples stay missing.
        np.testing.assert_array_equal(
            matched_frame_indices(reference, actual, 5), [0, 1, -1, -1, 4]
        )
        np.testing.assert_array_equal(matched_frame_indices(reference, actual[:0], 5), [-1] * 5)

    def test_crop_and_pts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = camera_config("recording")
            self.assertNotIn("simulation_only", cfg)
            for camera in cfg["cameras"]:
                camera["image_width"] = 1920
                camera["intrinsics"]["cx"] = 960.0
            (folder / "cameras.yaml").write_text(yaml.safe_dump(cfg))
            files = {"calibration_camera": "cameras.yaml"}
            streams = {}
            for stream in STREAMS.values():
                name = stream + ".csv"
                files["video_" + stream + "_pts"] = name
                (folder / name).write_text("timestamp_us,seq\n123,\n456,1\n")
                streams["color_" + stream] = {"width": 1600, "height": 1200}
            (folder / "meta_test.json").write_text(
                json.dumps({"files": files, "streams": streams, "device": {"name": "EGO-4B"}})
            )
            _, cameras, pts = load_recording(folder)
            for key in STREAMS:
                self.assertEqual((cameras[key].width, cameras[key].K[0, 2]), (1600, 800.0))
                np.testing.assert_array_equal(pts[key], [123, 456])

    def test_simulated_yaml_and_projection(self):
        cfg = camera_config("gazebo://demo")
        self.assertTrue(cfg["simulation_only"])
        for camera in load_cameras(cfg).values():
            pixels = np.array([[800, 600], [1, 1], [1598, 1198], [112, 599]])
            np.testing.assert_allclose(camera.project(camera.unproject(pixels)), pixels, atol=1e-6)

    def test_paired_hardware_inputs(self):
        with (
            self.assertRaisesRegex(ValueError, "both"),
            tempfile.TemporaryDirectory() as tmp,
            patch.object(scene, "ASSET", Path(tmp)),
        ):
            scene.build(urdf_path=Path("missing.urdf"))

    @unittest.skipUnless(
        Path("/usr/share/ignition/ignition-gazebo6/worlds/minimal_scene.sdf").is_file(),
        "Gazebo Fortress is optional",
    )
    def test_demo_assets(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(scene, "GZ", Path(tmp)),
            patch.object(scene, "ASSET", Path(tmp) / "assets"),
        ):
            scene.build()
            world = ET.parse(Path(tmp) / "ego_charuco.sdf").find("world")
            self.assertEqual(len(world.findall("include")), 5)
            self.assertEqual(len(world.findall("model/link/sensor")), 4)
            rig = json.loads((Path(tmp) / "assets/rig.json").read_text())
            self.assertIsNone(rig["urdf"])
            self.assertEqual(rig["truth"], demo_cameras())
