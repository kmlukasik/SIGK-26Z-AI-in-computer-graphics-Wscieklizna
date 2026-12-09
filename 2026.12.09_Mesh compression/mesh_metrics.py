"""Mesh compression metrics

- file-size compression ratio (original file size / compressed file size),
- symmetric Chamfer distance between points sampled on both surfaces,
- angular error of face normals (code from the project description, plus an optional seed).

Convention: every compared mesh lives in the same frame - the cube [-1, 1]^3 obtained by
`normalize_mesh` (the same normalization as in `decimate_mesh`). `load_normalized_original`
applies it to the original mesh, as required by the project description.
"""

import os

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def clean_mesh(mesh):
    """Same cleaning as in decimate_mesh (in place); returns the mesh."""
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def normalization_params(mesh):
    """(center, scale) of the normalization used by decimate_mesh: bbox center -> 0, longest side -> 2."""
    center = np.array(mesh.bounding_box.centroid, dtype=float)
    scale = float(mesh.extents.max()) / 2.0
    return center, scale


def apply_normalization(mesh, center, scale):
    """Apply a given (center, scale) to a mesh (in place); returns the mesh."""
    if scale > 0:
        mesh.vertices = (np.asarray(mesh.vertices) - center) / scale
    return mesh


def normalize_mesh(mesh):
    """Normalize a mesh with ITS OWN bounding box (the same as decimate_mesh does); in place."""
    center, scale = normalization_params(mesh)
    return apply_normalization(mesh, center, scale)


def load_clean_original(path):
    """Original mesh after cleaning, NOT normalized (raw coordinates)."""
    return clean_mesh(trimesh.load(path, force='mesh'))


def load_normalized_original(path):
    """Original mesh, cleaned and normalized exactly like decimate_mesh normalizes its output."""
    return normalize_mesh(load_clean_original(path))


#  metrics listed below
#----------------------------

def compression_ratio(original_path, compressed_path):
    """File size of the uncompressed (original) mesh / file size of the compressed mesh."""
    return os.path.getsize(original_path) / os.path.getsize(compressed_path)


def sample_surface_np(vertices, faces, n, seed=0):
    """Area-weighted uniform sampling of n points on a triangle mesh (pure numpy)."""
    rng = np.random.default_rng(seed)
    tri = vertices[faces]                                           # (F, 3, 3)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2.0
    prob = area / area.sum()
    idx = rng.choice(len(faces), size=n, p=prob)
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1.0
    u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
    t = tri[idx]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


def _dist_to_surface(mesh, points):
    """Exact distance from each point to the nearest point on the surface of `mesh`."""
    _, dist, _ = trimesh.proximity.closest_point(mesh, points)
    return np.asarray(dist)


def chamfer_distance(mesh_a, mesh_b, n_samples=10000, seed=0, exact=True):
    """Symmetric Chamfer distance between two meshes (squared L2 version):
        CD = mean_{p in A} d(p, surface B)^2  +  mean_{q in B} d(q, surface A)^2
    with n_samples points sampled uniformly (area-weighted) on each surface.
    exact=True measures the distance to the other SURFACE (identical meshes give 0 and the value does not depend
    on how densely the other mesh was sampled); exact=False uses point-to-point distances between the two
    point clouds (has a positive noise floor of order (spacing/2)^2).
    Units: squared units of the normalized cube [-1, 1]^3.
    """
    pa = sample_surface_np(np.asarray(mesh_a.vertices), np.asarray(mesh_a.faces), n_samples, seed)
    pb = sample_surface_np(np.asarray(mesh_b.vertices), np.asarray(mesh_b.faces), n_samples, seed + 1)
    if exact:
        d_ab, d_ba = _dist_to_surface(mesh_b, pa), _dist_to_surface(mesh_a, pb)
    else:
        d_ab, _ = cKDTree(pb).query(pa)
        d_ba, _ = cKDTree(pa).query(pb)
    return float(np.mean(d_ab ** 2) + np.mean(d_ba ** 2))


def _sample_surface(mesh, n, seed):
    try:
        return trimesh.sample.sample_surface(mesh, n, seed=seed)
    except TypeError:                       # older trimesh without the `seed` argument
        np.random.seed(seed)
        return trimesh.sample.sample_surface(mesh, n)


def compute_normal_error(mesh_orig, mesh_comp, num_samples=10000, seed=0, unsigned=False):
    """Angular error of normals - code from the project description (the sampling call got a seed; `unsigned=True`
    is an extra diagnostic that ignores the normal's sign, i.e. orientation flips and thin double-sided surfaces)."""
    # Sample strictly inside faces
    # (avoiding edges/vertices where face assignment is ambiguous)
    points, face_indices = _sample_surface(mesh_orig, num_samples, seed)
    normals_orig = mesh_orig.face_normals[face_indices]
    # Find closest points on the compressed mesh
    _, _, closest_faces = trimesh.proximity.closest_point(mesh_comp, points)
    normals_comp = mesh_comp.face_normals[closest_faces]
    # Filter out zero-length normals
    valid = ((np.linalg.norm(normals_orig, axis=1) > 1e-6) &
             (np.linalg.norm(normals_comp, axis=1) > 1e-6))
    normals_orig = normals_orig[valid]
    normals_comp = normals_comp[valid]
    dot_products = np.sum(normals_orig * normals_comp, axis=1)
    if unsigned:
        dot_products = np.abs(dot_products)
    dot_products = np.clip(dot_products, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dot_products))
    return {
        "mean_angle_deg": float(np.mean(angles_deg)),
        "max_angle_deg": float(np.max(angles_deg)),
        "rmse_angle_deg": float(np.sqrt(np.mean(angles_deg ** 2)))
    }


def evaluate_pair(mesh_orig, mesh_comp, orig_path, comp_path, n_samples=10000, seed=0):
    """All metrics for one compressed mesh vs its (normalized) original."""
    ang = compute_normal_error(mesh_orig, mesh_comp, n_samples, seed)
    ang_u = compute_normal_error(mesh_orig, mesh_comp, n_samples, seed, unsigned=True)
    return {
        'verts_orig': len(mesh_orig.vertices), 'verts_comp': len(mesh_comp.vertices),
        'edges_orig': len(mesh_orig.edges_unique), 'edges_comp': len(mesh_comp.edges_unique),
        'faces_orig': len(mesh_orig.faces), 'faces_comp': len(mesh_comp.faces),
        'compression_ratio': compression_ratio(orig_path, comp_path),
        'chamfer': chamfer_distance(mesh_orig, mesh_comp, n_samples, seed),
        'angle_rmse_deg': ang['rmse_angle_deg'],
        'angle_mean_deg': ang['mean_angle_deg'],
        'angle_max_deg': ang['max_angle_deg'],
        'angle_rmse_unsigned_deg': ang_u['rmse_angle_deg'],
    }
