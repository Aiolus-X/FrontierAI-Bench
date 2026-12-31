"""Exact nearest-surface queries. The search bounds do not depend on predicted IDs."""
import numpy as np
from scipy.spatial import cKDTree


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def squared(points, triangles, min_area):
    """Point i against triangle i. Small triangles reduce to their edges."""
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    norm2 = dot(normal, normal)
    interior = (norm2 > 0) & (norm2 >= 4 * min_area**2)
    d2 = np.full(len(points), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        e, r = v - u, points - u
        interior &= dot(np.cross(e, r), normal) >= 0
        denom = dot(e, e)
        t = np.divide(dot(e, r), denom, out=np.zeros_like(denom), where=denom > 0)
        delta = r - e * t.clip(0, 1)[:, None]
        d2 = np.minimum(d2, dot(delta, delta))
    d2[interior] = dot(points - a, normal)[interior]**2 / norm2[interior]
    return d2


def neighbors(tree, centers, bounds):
    # A true nearest neighbor must lie in the query ball. Limit temporary arrays.
    for start in range(0, len(centers), 128):
        sl = slice(start, start + 128)
        ids = tree.query_ball_point(centers[sl], bounds[sl] + 1e-12)
        lengths = np.fromiter(map(len, ids), dtype=np.int64)
        live = np.flatnonzero(lengths)
        if not len(live):
            continue
        offsets = np.r_[0, np.cumsum(lengths[live])[:-1]]
        yield (live + start, np.repeat(live + start, lengths[live]),
               np.concatenate(ids).astype(np.int64), offsets)


def surface(points, vertices, faces, *, min_area=0.0, reverse=False):
    """Return squared point-to-face distances and optional face-to-point distances."""
    tri = vertices[faces]
    centers = tri.mean(axis=1)
    radii = np.linalg.norm(tri - centers[:, None, :], axis=2).max(axis=1)
    # A vertex on any face provides an initial upper bound for each point.
    nearest = cKDTree(vertices[np.unique(faces)]).query(points)[0]**2
    # Bucket by face radius so a few long edges cannot inflate all query bounds.
    buckets = np.frexp(radii)[1]
    for key in np.unique(buckets):
        which = np.flatnonzero(buckets == key)
        tree = cKDTree(centers[which])
        bounds = np.sqrt(nearest) + radii[which].max()
        for live, pid, fid, offsets in neighbors(tree, points, bounds):
            distances = squared(points[pid], tri[which[fid]], min_area)
            nearest[live] = np.minimum(nearest[live], np.minimum.reduceat(distances, offsets))
    if not reverse:
        return nearest
    tree = cKDTree(points)
    # Test the nearest point to each face center. If the best distance is d,
    # every improving point lies within d + radius of this center.
    candidate = tree.query(centers)[1]
    back = squared(points[candidate], tri, min_area)
    for live, fid, pid, offsets in neighbors(tree, centers, np.sqrt(back) + radii):
        distances = squared(points[pid], tri[fid], min_area)
        back[live] = np.minimum.reduceat(distances, offsets)
    return nearest, back
