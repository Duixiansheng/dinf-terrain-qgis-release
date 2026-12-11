"""Strictly downhill D-infinity flow on rectangular DEM cells."""

import math
from collections import deque
from heapq import heapify, heappop, heappush

import numpy as np


# Rows increase southward. Angles increase counterclockwise from east.
NEIGHBORS = ((0, 1), (-1, 1), (-1, 0), (-1, -1),
             (0, -1), (1, -1), (1, 0), (1, 1))


def _terrain(dem, dx, dy):
    dem = np.asarray(dem, dtype=float)
    if dem.ndim != 2 or min(dem.shape) == 0:
        raise ValueError("DEM must be a nonempty two-dimensional grid")
    if not all(math.isfinite(size) and size > 0 for size in (dx, dy)):
        raise ValueError("Cell sizes must be positive and finite")
    return dem


def _bearings(dx, dy):
    return np.array([math.atan2(-row * dy, col * dx) % math.tau for row, col in NEIGHBORS])


def flow_direction(dem, dx, dy):
    """Return D∞ directions (radians east CCW) and slopes (rise/run).

    Convert source NoData to NaN before calling. Edges and cells touching
    NoData are masked. Strictly unresolved pits/flats have NaN direction and
    zero slope. Flat resolution and depression treatment are separate steps.
    """
    dem = _terrain(dem, dx, dy)
    direction = np.full(dem.shape, np.nan)
    slope = np.full(dem.shape, np.nan)
    if min(dem.shape) < 3:
        return direction, slope
    rows, cols = dem.shape
    center = dem[1:-1, 1:-1]
    neighbors = [dem[1 + row:rows - 1 + row, 1 + col:cols - 1 + col] for row, col in NEIGHBORS]
    valid = np.isfinite(center) & np.logical_and.reduce([np.isfinite(z) for z in neighbors])
    angles = _bearings(dx, dy)
    best = np.zeros(center.shape)
    bearing = np.full(center.shape, np.nan)

    # Facet boundaries are the direct rays to each of the eight neighbors.
    for (row, col), angle, elevation in zip(NEIGHBORS, angles, neighbors):
        candidate = (center - elevation) / math.hypot(row * dy, col * dx)
        better = valid & (candidate > best)
        best[better] = candidate[better]
        bearing[better] = angle

    # On each facet, use orthogonal axes along its cardinal edge and
    # toward its diagonal. The unconstrained gradient only competes when
    # it lies between the two edges; the boundary slopes are already tested.
    for cardinal in (0, 2, 4, 6):
        axis, cross_axis = (dx, dy) if cardinal in (0, 4) else (dy, dx)
        s1 = (center - neighbors[cardinal]) / axis
        half_angle = math.atan2(cross_axis, axis)
        for sign in (-1, 1):
            diagonal = (cardinal + sign) % 8
            s2 = (neighbors[cardinal] - neighbors[diagonal]) / cross_axis
            local = np.arctan2(s2, s1)
            magnitude = np.hypot(s1, s2)
            better = valid & (s1 > 0) & (local > 0) & (local < half_angle) & (magnitude > best)
            best[better] = magnitude[better]
            bearing[better] = (angles[cardinal] + sign * local[better]) % math.tau

    direction[1:-1, 1:-1] = bearing
    slope[1:-1, 1:-1] = np.where(valid, best, np.nan)
    return direction, slope


def _open_boundary(valid):
    """Find valid cells adjacent to the edge or a NoData hole."""
    rows, cols = valid.shape
    padded = np.pad(valid, 1, constant_values=False)
    surrounded = np.logical_and.reduce([
        padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols] for dr, dc in NEIGHBORS
    ])
    return valid & ~surrounded


def fill_depressions(dem):
    """Fill to the lowest eight-connected spill elevation (Priority-Flood)."""
    dem = _terrain(dem, 1, 1)
    filled = dem.copy()
    valid = np.isfinite(dem)
    seen = _open_boundary(valid)
    queue = [(filled[r, c], r, c) for r, c in zip(*np.nonzero(seen))]
    heapify(queue)
    rows, cols = dem.shape
    while queue:
        elevation, row, col = heappop(queue)
        for dr, dc in NEIGHBORS:
            r, c = row + dr, col + dc
            if 0 <= r < rows and 0 <= c < cols and valid[r, c] and not seen[r, c]:
                seen[r, c] = True
                filled[r, c] = max(filled[r, c], elevation)
                heappush(queue, (filled[r, c], r, c))
    return filled


def conditioned_flow(dem, dx, dy, *, fill=True):
    """Return conditioned elevations, directions, slopes and flat routing ranks.

    Flat cells are routed to the nearest outlet in eight-connected steps,
    using one receiver. Tie breaks follow a fixed traversal order. Their
    physical slope remains zero. Closed flats remain unresolved if fill=False.
    """
    dem = _terrain(dem, dx, dy)
    conditioned = fill_depressions(dem) if fill else dem.copy()
    directions, slopes = flow_direction(conditioned, dx, dy)
    ranks = np.zeros(conditioned.shape, dtype=np.int64)
    unresolved = np.isfinite(slopes) & ~np.isfinite(directions)
    ranks[unresolved] = -1
    seeds = _open_boundary(np.isfinite(conditioned)) | np.isfinite(directions)
    rows, cols = conditioned.shape
    bearings = _bearings(dx, dy)
    queue = deque()
    for row, col in zip(*np.nonzero(seeds)):
        elevation = conditioned[row, col]
        if any(0 <= row + dr < rows and 0 <= col + dc < cols
               and unresolved[row + dr, col + dc]
               and conditioned[row + dr, col + dc] == elevation for dr, dc in NEIGHBORS):
            queue.append((row, col))
    while queue:
        row, col = queue.popleft()
        for direction, (dr, dc) in enumerate(NEIGHBORS):
            r, c = row + dr, col + dc
            if (0 <= r < rows and 0 <= c < cols and ranks[r, c] == -1
                    and conditioned[r, c] == conditioned[row, col]):
                ranks[r, c] = ranks[row, col] + 1
                directions[r, c] = bearings[(direction + 4) % 8]
                queue.append((r, c))
    return conditioned, directions, slopes, ranks


def contributing_area(dem, directions, dx, dy, *, flat_rank=None):
    """Accumulate planar cell area (dx*dy) within the supplied grid.

    Finite elevations lacking direction are terminal cells. There is no
    treatment of inflow from outside the DEM. Equal-elevation receivers
    require a lower flat rank from conditioned_flow. Returns physical area.
    """
    dem = _terrain(dem, dx, dy)
    directions = np.asarray(directions, dtype=float)
    if directions.shape != dem.shape:
        raise ValueError("Directions must have the same shape as the DEM")
    valid = np.isfinite(dem)
    active = np.isfinite(directions)
    ranks = np.zeros(dem.shape, dtype=np.int64) if flat_rank is None else np.asarray(flat_rank)
    if ranks.shape != dem.shape or not np.issubdtype(ranks.dtype, np.integer):
        raise ValueError("Flat ranks must be an integer array matching the DEM")
    if np.any(active & (~valid | (directions < 0) | (directions >= math.tau))):
        raise ValueError("Flow directions must originate on valid cells and be in [0, 2π)")
    area = np.where(valid, dx * dy, np.nan)
    angles = np.append(_bearings(dx, dy), math.tau)
    cells = np.flatnonzero(active)
    ordered = cells[np.lexsort((-ranks.flat[cells], -dem.flat[cells]))]
    rows, cols = dem.shape
    for cell in ordered:
        row, col = divmod(int(cell), cols)
        angle = directions[row, col]
        low = np.searchsorted(angles, angle, side="right") - 1
        fraction = (angle - angles[low]) / (angles[low + 1] - angles[low])
        for index, weight in ((low, 1 - fraction), ((low + 1) % 8, fraction)):
            if weight == 0:
                continue
            dr, dc = NEIGHBORS[index]
            r, c = row + dr, col + dc
            if not (0 <= r < rows and 0 <= c < cols and valid[r, c]
                    and (dem[r, c] < dem[row, col]
                         or (dem[r, c] == dem[row, col] and ranks[row, col] > ranks[r, c] >= 0))):
                raise ValueError(f"Direction at cell {(row, col)} has an invalid downslope receiver")
            area[r, c] += area[row, col] * weight
    return area
