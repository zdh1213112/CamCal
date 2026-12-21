"""Per-board residuals, with the same scalar soft-L1 objective as the SciPy backend."""

import cv2
import numpy as np

from .geometry import lens_matrix, pack

try:
    import pyceres as ceres
except ModuleNotFoundError:
    # Keep the original Ubuntu project-local installation usable.
    import sys

    from . import ROOT

    if not (ROOT / ".deps").is_dir():
        raise
    sys.path.append(str(ROOT / ".deps"))
    import pyceres as ceres


class Prior(ceres.CostFunction):
    def __init__(self, k, sigma):
        super().__init__()
        self.k, self.sigma = k.copy(), sigma
        self.set_num_residuals(8)
        self.set_parameter_block_sizes([8])

    def Evaluate(self, x, r, jac):
        r[:] = (x[0] - self.k) / self.sigma
        if jac is not None and jac[0] is not None:
            jac[0][:] = np.diag(1 / self.sigma).ravel()
        return True


class View(ceres.CostFunction):
    def __init__(self, p, q, model="fisheye"):
        super().__init__()
        self.p, self.q, self.model = p, q, model
        self.set_num_residuals(q.size)
        self.set_parameter_block_sizes([8 if model == "fisheye" else 9, 6, 6, 6])

    def Evaluate(self, blocks, residual, jac):
        k = blocks[0]
        xyz = self.p
        steps = []
        for v in blocks[1:]:
            R, dR = cv2.Rodrigues(v[:3])
            steps.append((xyz, R, dR))
            xyz = xyz @ R.T + v[3:]
        if self.model == "pinhole":
            # At identity rotation, d pixels / d translation equals d pixels / d XYZ.
            uv, partials = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), lens_matrix(k), k[4:])
            err = uv.reshape(-1, 2) - self.q
        else:
            xy, z = xyz[:, :2], xyz[:, 2]
            rho = np.maximum(np.linalg.norm(xy, axis=1), 1e-12)
            theta = np.arctan2(rho, z)
            powers = np.arange(3, 10, 2)
            poly = theta[:, None] ** powers
            radius = theta + poly @ k[4:]
            unit = xy / rho[:, None]
            norm = unit * radius[:, None]
            err = norm * k[:2] + k[2:4] - self.q
        root = np.hypot(1.0, err)
        weight = np.sqrt(2 / (1 + root))
        residual[:] = (err * weight).ravel()
        if jac is None:
            return True
        scale = 1 / (root * weight)
        if self.model == "pinhole":
            if jac[0] is not None:
                jac[0][:] = (partials[:, 6:15] * scale.reshape(-1, 1)).ravel()
            J = partials[:, 3:6].reshape(-1, 2, 3) * scale[:, :, None]
        else:
            if jac[0] is not None:
                J = np.zeros((len(xy), 2, 8))
                J[:, 0, 0], J[:, 1, 1] = norm.T
                J[:, 0, 2], J[:, 1, 3] = 1, 1
                J[:, :, 4:] = (unit * k[:2])[:, :, None] * poly[:, None, :]
                jac[0][:] = (J * scale[:, :, None]).ravel()
            dr = (1 + (theta[:, None] ** (powers - 1)) @ (powers * k[4:])) / (rho * rho + z * z)
            a = radius / rho
            J = np.empty((len(xy), 2, 3))
            J[:, :, :2] = (
                np.eye(2) * a[:, None, None]
                + (dr * z - a)[:, None, None] * unit[:, :, None] * unit[:, None, :]
            )
            J[:, :, 2] = -xy * dr[:, None]
            J *= (k[:2] * scale)[:, :, None]
        for j in (3, 2, 1):
            p, R, dR = steps[j - 1]
            if jac[j] is not None:
                rot = np.einsum("nij,kjl,nl->nik", J, dR.reshape(3, 3, 3), p)
                jac[j][:] = np.concatenate([rot, J], axis=2).ravel()
            J = J @ R
        return True


def optimize(rows, initial, models, vary_intrinsics, vary_cameras, learn, sigma):
    k, C, B, F = initial
    intr = [v.copy() for v in k]
    cameras, boards, poses = [[pack(t) for t in group] for group in (C, B, F)]
    problem = ceres.Problem()
    costs = []
    for f, c, b, p, q in rows:
        costs.append(View(p, q, models[c]))
        problem.add_residual_block(costs[-1], None, [intr[c], boards[b], poses[f], cameras[c]])
    if sigma is not None:
        for v in intr:
            costs.append(Prior(v, sigma[:8]))
            problem.add_residual_block(costs[-1], None, [v])
    fixed = cameras[:1] if vary_cameras else cameras.copy()
    if not vary_intrinsics:
        fixed += intr
    fixed += boards[:1] if learn else boards
    for v in fixed:
        if problem.has_parameter_block(v):
            problem.set_parameter_block_constant(v)
    opts = ceres.SolverOptions()
    opts.max_num_iterations = 100
    opts.num_threads = 1
    opts.linear_solver_type = ceres.LinearSolverType.SPARSE_NORMAL_CHOLESKY
    result = ceres.SolverSummary()
    ceres.solve(opts, problem, result)
    if result.termination_type != ceres.TerminationType.CONVERGENCE:
        raise RuntimeError(result.BriefReport())
    return np.concatenate(
        [
            *(intr if vary_intrinsics else []),
            *(cameras[1:] if vary_cameras else []),
            *(boards[1:] if learn else []),
            *poses,
        ]
    )
