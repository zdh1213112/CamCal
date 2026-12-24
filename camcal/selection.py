"""Choose whole capture instants, preserving same-panel constraints across a rig."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from .targets import MIN_CALIBRATION_IMAGES


def pose_ids(views, size):
    """Cluster almost identical image measurements within each physical face only.

    Compare equal local corner IDs across time, even if part of the board was lost.
    These comparisons are never required between cameras.
    """
    by_face = defaultdict(list)
    for v in views:
        by_face[v.face].append(v)
    ids = defaultdict(dict)
    radius = max(1.0, min(size) * 0.001)
    for face, rows in by_face.items():
        # A large observation is a better representative for subsequent partial ones.
        rows.sort(key=lambda v: -len(v.points))
        keys = {tuple(p) for v in rows for p in v.points}
        index = {point: j for j, point in enumerate(keys)}
        centers = np.full((len(rows), len(keys), 2), np.nan, dtype=np.float32)
        count = 0
        for v in rows:
            idx = [index[tuple(p)] for p in v.points]
            delta = centers[:count, idx] - v.pixels
            similar = np.sum(delta**2, axis=2) <= radius**2
            votes = similar.sum(axis=1)
            if count and votes.max() >= 0.7 * len(idx):
                label = int(votes.argmax())
            else:
                centers[count, idx] = v.pixels
                label = count
                count += 1
            ids[v.shared_key[0]][face] = label
    return ids


def distinct_count(identities):
    """A frame with several faces counts once. Subsets of a frozen frame add no pose."""
    covered = set()
    count = 0
    for panels in sorted(identities.values(), key=len, reverse=True):
        if not covered.issuperset(panels.items()):
            covered.update(panels.items())
            count += 1
    return count


def grid_cells(v, size):
    xy = np.clip((v.pixels * 4 / size).astype(int), 0, 3)
    return set((4 * xy[:, 1] + xy[:, 0]).tolist())


def coverage_grid(views, size):
    cells = [set() for _ in range(16)]
    for v in views:
        for index in grid_cells(v, size):
            cells[index].add(v.frame)
    return np.asarray([len(cell) for cell in cells]).reshape(4, 4).tolist()


def focus_score(row, median_focus):
    contrast = row["bright_p95"] - row["dark_p05"]
    return min(1.5, row["sharpness"] / max(1e-6, median_focus)) * min(1, contrast / 120)


def projected_shape(view, size, span):
    """A coarse affine footprint for ranking, never used as a lens or board constraint."""
    xy = np.column_stack((view.points[:, :2] / span, np.ones(len(view.points))))
    basis = np.linalg.lstsq(xy, view.pixels / size, rcond=None)[0]
    # Quantize changes of scale and orientation in normalized image coordinates.
    return tuple(np.rint(basis[:2].ravel() * 12).astype(int))


def select_frames(captures, limit=None):
    """Rank duplicates together, then prefer sparse overlaps and under-covered image regions."""
    poses, cells, by_panel = defaultdict(set), defaultdict(set), defaultdict(set)
    scores, links, shapes = defaultdict(list), defaultdict(set), defaultdict(set)
    for name, data in captures.items():
        ids = pose_ids(data.views, data.size)
        if not ids:
            continue
        rows = data.metrics
        focus = np.median([v["sharpness"] for v in rows.values()])
        rank_shapes = limit is not None and len(ids) > limit
        if rank_shapes:
            span = np.ptp(np.vstack([v.points[:, :2] for v in data.views]), axis=0).max()
        for view in data.views:
            key, face = view.shared_key
            poses[key].add((name, face, ids[key][face]))
            by_panel[key, face].add(name)
            cells[key].update((name, i) for i in grid_cells(view, data.size))
            if rank_shapes:
                shapes[key].add((name, face, projected_shape(view, data.size, span)))
            quality = focus_score(rows[view.frame], focus)
            scores[key].append(float(quality + 0.35 * min(1, len(view.points) / 50)))
    for (key, _), names in by_panel.items():
        links[key].update(combinations(sorted(names), 2))
    # Prefer the sharpest occurrence of a static pose. Never mix times across cameras.
    quality = {key: float(np.mean(s)) for key, s in scores.items()}
    unique, duplicates = {}, set()
    for key in sorted(poses, key=quality.get, reverse=True):
        signature = frozenset(poses[key])
        if signature in unique:
            duplicates.add(key)
        else:
            unique[signature] = key
    candidates = list(unique.values())
    if limit is None or len(candidates) <= limit:
        chosen = set(candidates)
    else:
        chosen, seen, covered, angles = set(), set(), set(), set()
        camera_counts, pair_counts = defaultdict(int), defaultdict(int)

        def gain(key):
            new_cameras = {c for c, *_ in poses[key] - seen}
            need = sum(camera_counts[c] < MIN_CALIBRATION_IMAGES for c in new_cameras)
            bridges = sum(pair_counts[pair] < 3 for pair in links[key] if set(pair) <= new_cameras)
            diversity = len(shapes[key] - angles) / max(1, len(shapes[key]))
            return (
                need + bridges,
                len(cells[key] - covered) + diversity + quality[key] + 0.25 * len(links[key]),
            )

        for _ in range(limit):
            key = max(candidates, key=gain)
            candidates.remove(key)
            chosen.add(key)
            covered.update(cells[key])
            angles.update(shapes[key])
            new_cameras = {c for c, *_ in poses[key] - seen}
            for c in new_cameras:
                camera_counts[c] += 1
            for pair in links[key]:
                if set(pair) <= new_cameras:
                    pair_counts[pair] += 1
            seen.update(poses[key])
    for data in captures.values():
        names = {v.shared_key[0]: v.frame for v in data.views}
        data.selection = {
            "detected_frames": len(names),
            "duplicate_frames": [name for key, name in names.items() if key in duplicates],
            "budget_excluded": [
                n for k, n in names.items() if k not in chosen and k not in duplicates
            ],
            "selected_frames": sum(key in chosen for key in names),
        }
        data.views = [v for v in data.views if v.shared_key[0] in chosen]
