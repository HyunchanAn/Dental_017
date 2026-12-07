"""Command-line interface for Dental_017 CBCT preprocessing and STL extraction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np

from .cbct_io import load_cbct_dicom_series, load_nifti, resample_isotropic, save_nifti
from .mesh_extract import extract_bone_preview_stl, extract_labeled_structures
from .mpr_viz import export_mpr_preview, export_segmentation_overlay_mpr
from .segmentation import ThresholdBoneBaseline, TotalSegmentatorTeethBackend


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dental-017",
        description="CBCT DICOM inspection, NIfTI conversion, MPR preview, 3D segmentation, and STL extraction.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect a CBCT DICOM series directory.")
    p_inspect.add_argument("--dicom-dir", required=True, help="Path to multi-slice CBCT DICOM directory.")
    p_inspect.add_argument("--case-id", default=None, help="Optional case identifier.")

    p_prep = sub.add_parser("prepare", help="Convert CBCT DICOM to NIfTI, MPR preview, and optional bone STL.")
    p_prep.add_argument("--dicom-dir", required=True, help="Path to multi-slice CBCT DICOM directory.")
    p_prep.add_argument("--output-dir", required=True, help="Output directory.")
    p_prep.add_argument("--case-id", default=None, help="Optional case identifier.")
    p_prep.add_argument("--resample-mm", type=float, default=None, help="Optional isotropic resampling spacing (mm).")
    p_prep.add_argument("--export-bone-stl", action="store_true", help="Also export downsampled bone preview STL.")
    p_prep.add_argument("--bone-threshold", type=float, default=700.0, help="Intensity threshold for bone preview STL.")
    p_prep.add_argument("--stl-spacing-mm", type=float, default=0.8, help="Spacing (mm) for bone preview STL.")

    p_seg = sub.add_parser("segment", help="Run 3D dental segmentation (teeth FDI, jaws, canals, sinuses) and export STLs.")
    in_group = p_seg.add_mutually_exclusive_group(required=True)
    in_group.add_argument("--dicom-dir", help="Input CBCT DICOM directory.")
    in_group.add_argument("--nifti", help="Input CBCT NIfTI (.nii / .nii.gz) file.")
    p_seg.add_argument("--output-dir", required=True, help="Output directory for label NIfTI, overlay PNG, and STLs.")
    p_seg.add_argument("--case-id", default=None, help="Optional case identifier.")
    p_seg.add_argument("--backend", default="totalsegmentator", choices=["totalsegmentator", "baseline"], help="Segmentation backend.")
    p_seg.add_argument("--device", default="gpu", help="Inference device (gpu, cpu).")
    p_seg.add_argument("--resample-mm", type=float, default=None, help="Optional isotropic resampling spacing before inference (mm).")
    p_seg.add_argument("--export-stls", action="store_true", help="Export individual STL meshes per detected structure.")
    p_seg.add_argument("--min-voxels", type=int, default=150, help="Minimum voxel count per exported STL structure.")

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inspect":
        vol = load_cbct_dicom_series(args.dicom_dir, case_id=args.case_id)
        print(json.dumps(vol.metadata.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "prepare":
        vol = load_cbct_dicom_series(args.dicom_dir, case_id=args.case_id)
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cid = vol.metadata.case_id

        work_vol = resample_isotropic(vol, target_spacing_mm=args.resample_mm) if args.resample_mm else vol
        nii_path = save_nifti(work_vol, out_dir / f"{cid}.nii.gz")
        mpr_path = export_mpr_preview(work_vol, out_dir / f"{cid}_mpr.png")

        summary = work_vol.metadata.to_dict()
        summary["nifti_path"] = str(nii_path)
        summary["mpr_preview_path"] = str(mpr_path)

        if args.export_bone_stl:
            stl_path = out_dir / f"{cid}_bone_preview.stl"
            mesh = extract_bone_preview_stl(
                work_vol,
                output_path=stl_path,
                intensity_threshold=args.bone_threshold,
                downsample_spacing_mm=args.stl_spacing_mm,
            )
            summary["bone_preview_stl_path"] = str(stl_path)
            summary["bone_preview_vertices"] = int(len(mesh.vertices))
            summary["bone_preview_faces"] = int(len(mesh.faces))

        meta_path = out_dir / f"{cid}_metadata.json"
        meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "segment":
        vol = (
            load_nifti(args.nifti, case_id=args.case_id)
            if args.nifti
            else load_cbct_dicom_series(args.dicom_dir, case_id=args.case_id)
        )
        if args.resample_mm:
            vol = resample_isotropic(vol, target_spacing_mm=args.resample_mm)

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cid = vol.metadata.case_id

        backend = (
            TotalSegmentatorTeethBackend(device=args.device)
            if args.backend == "totalsegmentator"
            else ThresholdBoneBaseline()
        )
        seg = backend.segment(vol)

        lbl_nii = out_dir / f"{cid}_labels.nii.gz"
        if seg.label_sitk_image is not None:
            save_nifti(seg.label_sitk_image, lbl_nii)

        overlay_png = export_segmentation_overlay_mpr(
            volume=vol,
            label_volume_zyx=seg.label_volume_zyx,
            output_path=out_dir / f"{cid}_seg_overlay.png",
        )

        # Summarize detected structures and voxel volumes (mm^3)
        sx, sy, sz = vol.metadata.spacing_xyz_mm
        voxel_vol_mm3 = sx * sy * sz
        detected = {}
        unique_ids, counts = np.unique(seg.label_volume_zyx, return_counts=True)
        for lid, cnt in zip(unique_ids, counts):
            lid_int = int(lid)
            if lid_int == 0:
                continue
            name = seg.label_map.get(lid_int, f"label_{lid_int}")
            detected[name] = {
                "label_id": lid_int,
                "voxel_count": int(cnt),
                "volume_mm3": round(float(cnt) * voxel_vol_mm3, 2),
            }

        exported_stls = {}
        if args.export_stls:
            stl_map = extract_labeled_structures(
                label_volume_zyx=seg.label_volume_zyx,
                spacing_xyz_mm=vol.metadata.spacing_xyz_mm,
                origin_xyz_mm=vol.metadata.origin_xyz_mm,
                label_map=seg.label_map,
                output_dir=out_dir / "stls",
                min_voxels=args.min_voxels,
            )
            exported_stls = {k: str(v) for k, v in stl_map.items()}

        report = {
            "case_id": cid,
            "backend": seg.backend_name,
            "spacing_xyz_mm": [round(v, 4) for v in vol.metadata.spacing_xyz_mm],
            "label_nifti_path": str(lbl_nii),
            "overlay_mpr_path": str(overlay_png),
            "detected_count": len(detected),
            "detected_structures": detected,
            "exported_stl_count": len(exported_stls),
        }
        report_path = out_dir / f"{cid}_segmentation_summary.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
