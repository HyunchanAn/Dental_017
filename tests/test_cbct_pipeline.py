"""Unit and integration tests for Dental_017 CBCT volume and STL pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
import trimesh

from src.cbct_io import CBCTMetadata, CBCTVolume, load_nifti, resample_isotropic, save_nifti
from src.mesh_extract import extract_labeled_structures, extract_surface_stl
from src.mpr_viz import export_mpr_preview
from src.segmentation import ThresholdBoneBaseline


def _make_synthetic_cbct_volume(spacing_mm: float = 0.5) -> CBCTVolume:
    """Create a 64x64x64 synthetic CBCT volume with a central high-density sphere (radius 8 mm)."""
    shape = (64, 64, 64)
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    center = 32.0
    radius_vox = 8.0 / spacing_mm
    dist2 = (zz - center) ** 2 + (yy - center) ** 2 + (xx - center) ** 2

    arr = np.full(shape, -1000, dtype=np.int16)
    arr[dist2 <= radius_vox ** 2] = 1200

    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((spacing_mm, spacing_mm, spacing_mm))
    img.SetOrigin((10.0, 20.0, 30.0))

    fov = tuple(shape[2 - i] * spacing_mm for i in range(3))
    meta = CBCTMetadata(
        case_id="synthetic_cbct",
        shape_zyx=shape,
        spacing_xyz_mm=(spacing_mm, spacing_mm, spacing_mm),
        origin_xyz_mm=(10.0, 20.0, 30.0),
        fov_xyz_mm=fov,
        dtype="int16",
        intensity_min=-1000.0,
        intensity_max=1200.0,
        slice_count=shape[0],
        transfer_syntax_uid="SYNTHETIC",
        manufacturer="TEST",
        model_name="TEST",
        is_anonymized=True,
    )
    return CBCTVolume(sitk_image=img, metadata=meta)


def test_nifti_roundtrip_and_isotropic_resampling(tmp_path: Path):
    vol = _make_synthetic_cbct_volume(spacing_mm=0.5)
    nii_path = save_nifti(vol, tmp_path / "synthetic.nii.gz")
    assert nii_path.is_file()

    reloaded = load_nifti(nii_path, case_id="reloaded")
    assert reloaded.metadata.shape_zyx == (64, 64, 64)
    assert reloaded.metadata.spacing_xyz_mm == pytest.approx((0.5, 0.5, 0.5))
    assert reloaded.metadata.origin_xyz_mm == pytest.approx((10.0, 20.0, 30.0))

    res = resample_isotropic(reloaded, target_spacing_mm=1.0)
    assert res.metadata.shape_zyx == (32, 32, 32)
    assert res.metadata.spacing_xyz_mm == pytest.approx((1.0, 1.0, 1.0))


def test_mpr_preview_and_stl_physical_scale(tmp_path: Path):
    vol = _make_synthetic_cbct_volume(spacing_mm=0.5)
    mpr_path = export_mpr_preview(vol, tmp_path / "mpr.png")
    assert mpr_path.is_file() and mpr_path.stat().st_size > 1000

    seg = ThresholdBoneBaseline(threshold=500.0, min_component_voxels=100).segment(vol)
    assert int(np.sum(seg.label_volume_zyx == 1)) > 1000

    stl_path = tmp_path / "sphere.stl"
    mesh = extract_surface_stl(
        binary_mask_zyx=(seg.label_volume_zyx == 1),
        spacing_xyz_mm=vol.metadata.spacing_xyz_mm,
        origin_xyz_mm=vol.metadata.origin_xyz_mm,
        output_path=stl_path,
        smoothing_iterations=0,
    )
    assert stl_path.is_file()
    # Expected diameter = 16.0 mm along X, Y, Z
    assert np.allclose(mesh.extents, [16.0, 16.0, 16.0], atol=1.0)

    loaded_stl = trimesh.load(str(stl_path), force="mesh")
    assert len(loaded_stl.vertices) > 100


def test_extract_labeled_structures_batch(tmp_path: Path):
    vol = _make_synthetic_cbct_volume(spacing_mm=0.5)
    seg = ThresholdBoneBaseline(threshold=500.0, min_component_voxels=100).segment(vol)
    exported = extract_labeled_structures(
        label_volume_zyx=seg.label_volume_zyx,
        spacing_xyz_mm=vol.metadata.spacing_xyz_mm,
        origin_xyz_mm=vol.metadata.origin_xyz_mm,
        label_map=seg.label_map,
        output_dir=tmp_path / "stls",
        min_voxels=100,
    )
    assert "hard_tissue_bone_teeth" in exported
    assert exported["hard_tissue_bone_teeth"].is_file()
