import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from ego_calibration.aprilgrid_design import demo_board, simulate
from ego_calibration.evaluate import parameters
from ego_calibration.solve import check_graph, solve


class FreeBoards(unittest.TestCase):
    def test_disconnect(self):
        rows = {(f, b): [(b, 0, None, None)] for f in range(12) for b in range(4)}
        with self.assertRaisesRegex(ValueError, "共视"):
            check_graph(rows, list(rows), 3)

    def test_moving_boards(self):
        baseline = demo_board()
        data, _ = simulate(baseline, frames=16)
        for c, cam in enumerate(data["factory"]):
            cam["kb"][0] += 3.0
            if c:
                cam["T"][0][3] += 0.001
        with tempfile.TemporaryDirectory() as root:
            for single in [True, False]:
                sub = dict(data, hits=[r for r in data["hits"] if not single or r[0] == 0])
                out = Path(root) / str(single)
                result = solve(sub, out, station=single)
                assert not (out / "rig.json").exists()
                cfg = yaml.safe_load((out / "candidate.yaml").read_text())
                _, A = parameters(cfg, sub)
                err = [
                    np.linalg.norm(a[:3, 3] - np.array(cam["T"])[:3, 3]) * 1000
                    for a, cam in zip(A, data["factory"])
                ]
                err[1:] = [
                    np.linalg.norm(a[:3, 3] - np.array(cam["T"])[:3, 3] + [0.001, 0, 0]) * 1000
                    for a, cam in zip(A[1:], data["factory"][1:])
                ]
                self.assertLess(max(err), 2 if single else 0.5)
                if not single:
                    self.assertLess(max(row["rms_px"] for row in result["candidate"].values()), 0.2)
