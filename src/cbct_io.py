"""CBCT DICOM series loading, PHI verification, resampling, and NIfTI I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pydicom
import SimpleITK as sitk

PHI_TAGS = (
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientSex",
    "InstitutionName",
    "ReferringPhysicianName",
    "AccessionNumber",
)

SAFE_ANON_PREFIXES = ("", "ANON", "CBCT_ANON", "UNKNOWN", "20000101", "O")


@dataclass
class CBCTMetadata:
    """Technical metadata for a loaded 3D CBCT volume."""

    case_id: str
    shape_zyx: Tuple[int, int, int]
    spacing_xyz_mm: Tuple[float, float, float]
    origin_xyz_mm: Tuple[float, float, float]
    fov_xyz_mm: Tuple[float, float, float]
    dtype: str
    intensity_min: float
    intensity_max: float
    slice_count: int
    transfer_syntax_uid: str
    manufacturer: str
    model_name: str
    is_anonymized: bool
    phi_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "shape_zyx": list(self.shape_zyx),
            "spacing_xyz_mm": [round(v, 4) for v in self.spacing_xyz_mm],
            "origin_xyz_mm": [round(v, 4) for v in self.origin_xyz_mm],
            "fov_xyz_mm": [round(v, 2) for v in self.fov_xyz_mm],
            "dtype": self.dtype,
            "intensity_min": float(self.intensity_min),
            "intensity_max": float(self.intensity_max),
            "slice_count": self.slice_count,
            "transfer_syntax_uid": self.transfer_syntax_uid,
            "manufacturer": self.manufacturer,
            "model_name": self.model_name,
            "is_anonymized": self.is_anonymized,
            "phi_warnings": list(self.phi_warnings),
        }


@dataclass
class CBCTVolume:
    """In-memory 3D CBCT volume backed by SimpleITK and NumPy."""

    sitk_image: sitk.Image
    metadata: CBCTMetadata

    @property
    def array_zyx(self) -> np.ndarray:
        """Return 3D NumPy array in (Z, Y, X) order."""
        return sitk.GetArrayFromImage(self.sitk_image)


def audit_dicom_phi(sample_dcm_path: Union[str, Path]) -> Tuple[bool, List[str], Dict[str, str]]:
    """Inspect a representative DICOM slice for un-anonymized PHI and device info."""
    ds = pydicom.dcmread(str(sample_dcm_path), stop_before_pixels=True, force=True)
    warnings: List[str] = []

    for tag in PHI_TAGS:
        if tag in ds:
            val = str(getattr(ds, tag, "")).strip()
            upper = val.upper()
            if upper and not any(upper.startswith(p) for p in SAFE_ANON_PREFIXES if p):
                warnings.append(f"Non-anonymized tag detected: {tag}")

    device_info = {
        "transfer_syntax_uid": str(getattr(ds.file_meta, "TransferSyntaxUID", "")),
        "manufacturer": str(getattr(ds, "Manufacturer", "")).strip(),
        "model_name": str(getattr(ds, "ManufacturerModelName", "")).strip(),
    }
    return len(warnings) == 0, warnings, device_info


def load_cbct_dicom_series(
    dicom_dir: Union[str, Path],
    case_id: Optional[str] = None,
) -> CBCTVolume:
    """Load a multi-slice 3D CBCT DICOM directory using SimpleITK (supports JPEG Lossless)."""
    folder = Path(dicom_dir)
    if not folder.is_dir():
        raise NotADirectoryError(f"DICOM directory not found: {folder}")

    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(folder))
    if not series_ids:
        raise FileNotFoundError(f"No valid DICOM series found in: {folder}")

    # Select the series with the largest number of slices
    best_files: Tuple[str, ...] = ()
    for sid in series_ids:
        files = reader.GetGDCMSeriesFileNames(str(folder), sid)
        if len(files) > len(best_files):
            best_files = files

    if not best_files:
        raise FileNotFoundError(f"Empty DICOM series in: {folder}")

    is_anon, phi_warnings, dev = audit_dicom_phi(best_files[0])

    reader.SetFileNames(best_files)
    sitk_img = reader.Execute()
    arr = sitk.GetArrayViewFromImage(sitk_img)

    spacing = tuple(float(v) for v in sitk_img.GetSpacing())  # (x, y, z)
    origin = tuple(float(v) for v in sitk_img.GetOrigin())    # (x, y, z)
    size_xyz = sitk_img.GetSize()                             # (x, y, z)
    fov = (
        size_xyz[0] * spacing[0],
        size_xyz[1] * spacing[1],
        size_xyz[2] * spacing[2],
    )

    meta = CBCTMetadata(
        case_id=case_id or folder.name,
        shape_zyx=(int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])),
        spacing_xyz_mm=spacing,
        origin_xyz_mm=origin,
        fov_xyz_mm=fov,
        dtype=str(arr.dtype),
        intensity_min=float(np.min(arr)),
        intensity_max=float(np.max(arr)),
        slice_count=len(best_files),
        transfer_syntax_uid=dev["transfer_syntax_uid"],
        manufacturer=dev["manufacturer"],
        model_name=dev["model_name"],
        is_anonymized=is_anon,
        phi_warnings=phi_warnings,
    )
    return CBCTVolume(sitk_image=sitk_img, metadata=meta)


def resample_isotropic(
    volume: CBCTVolume,
    target_spacing_mm: float = 0.4,
    is_label: bool = False,
) -> CBCTVolume:
    """Resample a 3D CBCT volume to isotropic voxel spacing (mm)."""
    if target_spacing_mm <= 0:
        raise ValueError("target_spacing_mm must be positive.")

    img = volume.sitk_image
    orig_spacing = img.GetSpacing()
    orig_size = img.GetSize()
    new_spacing = (float(target_spacing_mm),) * 3
    new_size = [
        max(1, int(round(osz * osp / nsp)))
        for osz, osp, nsp in zip(orig_size, orig_spacing, new_spacing)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(float(volume.metadata.intensity_min) if not is_label else 0.0)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)

    resampled = resampler.Execute(img)
    arr = sitk.GetArrayViewFromImage(resampled)
    fov = tuple(new_size[i] * new_spacing[i] for i in range(3))

    meta = CBCTMetadata(
        case_id=volume.metadata.case_id,
        shape_zyx=(int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])),
        spacing_xyz_mm=new_spacing,
        origin_xyz_mm=tuple(float(v) for v in resampled.GetOrigin()),
        fov_xyz_mm=fov,
        dtype=str(arr.dtype),
        intensity_min=float(np.min(arr)),
        intensity_max=float(np.max(arr)),
        slice_count=int(arr.shape[0]),
        transfer_syntax_uid=volume.metadata.transfer_syntax_uid,
        manufacturer=volume.metadata.manufacturer,
        model_name=volume.metadata.model_name,
        is_anonymized=volume.metadata.is_anonymized,
        phi_warnings=list(volume.metadata.phi_warnings),
    )
    return CBCTVolume(sitk_image=resampled, metadata=meta)


def save_nifti(volume: Union[CBCTVolume, sitk.Image], output_path: Union[str, Path]) -> Path:
    """Save a 3D CBCT volume or segmentation mask as compressed NIfTI (.nii.gz)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = volume.sitk_image if isinstance(volume, CBCTVolume) else volume
    sitk.WriteImage(img, str(out), useCompression=True)
    return out


def load_nifti(nifti_path: Union[str, Path], case_id: Optional[str] = None) -> CBCTVolume:
    """Load a 3D CBCT volume from a NIfTI (.nii / .nii.gz) file."""
    path = Path(nifti_path)
    if not path.is_file():
        raise FileNotFoundError(f"NIfTI file not found: {path}")

    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayViewFromImage(img)
    spacing = tuple(float(v) for v in img.GetSpacing())
    origin = tuple(float(v) for v in img.GetOrigin())
    size_xyz = img.GetSize()
    fov = tuple(size_xyz[i] * spacing[i] for i in range(3))

    meta = CBCTMetadata(
        case_id=case_id or path.name.replace(".nii.gz", "").replace(".nii", ""),
        shape_zyx=(int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])),
        spacing_xyz_mm=spacing,
        origin_xyz_mm=origin,
        fov_xyz_mm=fov,
        dtype=str(arr.dtype),
        intensity_min=float(np.min(arr)),
        intensity_max=float(np.max(arr)),
        slice_count=int(arr.shape[0]),
        transfer_syntax_uid="NIfTI",
        manufacturer="",
        model_name="",
        is_anonymized=True,
    )
    return CBCTVolume(sitk_image=img, metadata=meta)
