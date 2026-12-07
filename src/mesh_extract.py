"""Marching Cubes STL surface extraction from 3D CBCT masks in physical mm coordinates."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
from skimage.measure import marching_cubes
import trimesh

from .cbct_io import CBCTVolume, resample_isotropic


def extract_surface_stl(
    binary_mask_zyx: np.ndarray,
    spacing_xyz_mm: Tuple[float, float, float],
    origin_xyz_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    output_path: Optional[Union[str, Path]] = None,
    smoothing_iterations: int = 3,
) -> trimesh.Trimesh:
    """Convert a 3D binary mask (Z, Y, X) to a watertight-oriented physical-mm Trimesh/STL."""
    mask = np.asarray(binary_mask_zyx, dtype=np.uint8)
    if mask.ndim != 3:
        raise ValueError("binary_mask_zyx must be a 3D array.")
    if not np.any(mask > 0):
        raise ValueError("Binary mask is empty; cannot extract surface mesh.")

    sx, sy, sz = spacing_xyz_mm
    ox, oy, oz = origin_xyz_mm

    # marching_cubes operates in (Z, Y, X) index order
    verts_zyx, faces, _, _ = marching_cubes(mask, level=0.5, spacing=(sz, sy, sx))

    # Reorder vertices from (z, y, x) -> physical (x, y, z) + origin
    verts_xyz = np.empty_like(verts_zyx, dtype=np.float64)
    verts_xyz[:, 0] = verts_zyx[:, 2] + ox
    verts_xyz[:, 1] = verts_zyx[:, 1] + oy
    verts_xyz[:, 2] = verts_zyx[:, 0] + oz

    # Flip face winding after Z<->X reflection to preserve outward normals
    faces_xyz = faces[:, [0, 2, 1]]
    mesh = trimesh.Trimesh(vertices=verts_xyz, faces=faces_xyz, process=True)

    if smoothing_iterations > 0 and len(mesh.vertices) > 0:
        trimesh.smoothing.filter_humphrey(mesh, iterations=smoothing_iterations)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(out))

    return mesh


def extract_labeled_structures(
    label_volume_zyx: np.ndarray,
    spacing_xyz_mm: Tuple[float, float, float],
    origin_xyz_mm: Tuple[float, float, float],
    label_map: Dict[int, str],
    output_dir: Union[str, Path],
    min_voxels: int = 100,
    smoothing_iterations: int = 3,
) -> Dict[str, Path]:
    """Extract individual STL meshes for each integer label in a 3D segmentation volume."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, Path] = {}

    for label_id, name in label_map.items():
        mask = label_volume_zyx == label_id
        if int(np.sum(mask)) < min_voxels:
            continue
        stl_path = out_root / f"{name}.stl"
        extract_surface_stl(
            binary_mask_zyx=mask,
            spacing_xyz_mm=spacing_xyz_mm,
            origin_xyz_mm=origin_xyz_mm,
            output_path=stl_path,
            smoothing_iterations=smoothing_iterations,
        )
        exported[name] = stl_path

    return exported


def extract_bone_preview_stl(
    volume: CBCTVolume,
    output_path: Union[str, Path],
    intensity_threshold: float = 700.0,
    downsample_spacing_mm: float = 0.8,
    smoothing_iterations: int = 2,
) -> trimesh.Trimesh:
    """Extract a quick downsampled craniofacial bone preview STL from a CBCT volume."""
    work_vol = (
        resample_isotropic(volume, target_spacing_mm=downsample_spacing_mm, is_label=False)
        if downsample_spacing_mm > max(volume.metadata.spacing_xyz_mm)
        else volume
    )
    arr = work_vol.array_zyx
    mask = (arr >= intensity_threshold).astype(np.uint8)
    return extract_surface_stl(
        binary_mask_zyx=mask,
        spacing_xyz_mm=work_vol.metadata.spacing_xyz_mm,
        origin_xyz_mm=work_vol.metadata.origin_xyz_mm,
        output_path=output_path,
        smoothing_iterations=smoothing_iterations,
    )
