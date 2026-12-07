"""Headless MPR (Axial, Coronal, Sagittal) and Lateral MIP preview rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .cbct_io import CBCTVolume


def _apply_window(slice_2d: np.ndarray, center: float, width: float) -> np.ndarray:
    """Apply intensity window/level normalization to [0, 1]."""
    low = center - width / 2.0
    high = center + width / 2.0
    clipped = np.clip(slice_2d.astype(np.float32), low, high)
    return (clipped - low) / max(high - low, 1e-6)


def export_mpr_preview(
    volume: CBCTVolume,
    output_path: Union[str, Path],
    window_center: float = 500.0,
    window_width: float = 3500.0,
) -> Path:
    """Render a 2x2 grid of mid-Axial, mid-Coronal, mid-Sagittal, and Lateral MIP."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    arr = volume.array_zyx  # (Z, Y, X)
    nz, ny, nx = arr.shape
    sx, sy, sz = volume.metadata.spacing_xyz_mm

    axial = _apply_window(arr[nz // 2, :, :], window_center, window_width)
    coronal = _apply_window(arr[:, ny // 2, :], window_center, window_width)
    sagittal = _apply_window(arr[:, :, nx // 2], window_center, window_width)
    lateral_mip = _apply_window(np.max(arr, axis=2), window_center, window_width)

    fig, axes = plt.subplots(2, 2, figsize=(10, 10), dpi=130)
    fig.patch.set_facecolor("#0f172a")

    panels = [
        (axes[0, 0], axial, "Axial (Mid-Z)", sy / sx, "upper"),
        (axes[0, 1], coronal, "Coronal (Mid-Y)", sz / sx, "lower"),
        (axes[1, 0], sagittal, "Sagittal (Mid-X)", sz / sy, "lower"),
        (axes[1, 1], lateral_mip, "Lateral MIP (Ceph FOV Check)", sz / sy, "lower"),
    ]

    for ax, img_2d, title, aspect, origin in panels:
        ax.imshow(img_2d, cmap="gray", aspect=aspect, origin=origin)
        ax.set_title(title, color="white", fontsize=10, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")

    fov = volume.metadata.fov_xyz_mm
    fig.suptitle(
        f"{volume.metadata.case_id} | Shape(ZYX)={arr.shape} | "
        f"Spacing={sx:.2f}mm | FOV={fov[0]:.1f}x{fov[1]:.1f}x{fov[2]:.1f}mm",
        color="white",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(str(out), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def export_segmentation_overlay_mpr(
    volume: CBCTVolume,
    label_volume_zyx: np.ndarray,
    output_path: Union[str, Path],
    window_center: float = 500.0,
    window_width: float = 3500.0,
    alpha: float = 0.45,
) -> Path:
    """Render a 2x2 MPR grid with colored 3D segmentation label overlays."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    arr = volume.array_zyx
    lbl = np.asarray(label_volume_zyx)
    nz, ny, nx = arr.shape
    sx, sy, sz = volume.metadata.spacing_xyz_mm

    # Pick slice indices near the centroid of segmented teeth/jaws for informative view
    fg = np.argwhere(lbl > 0)
    if len(fg) > 0:
        cz, cy, cx = (int(v) for v in np.median(fg, axis=0))
    else:
        cz, cy, cx = nz // 2, ny // 2, nx // 2

    def _colorize(mask_2d: np.ndarray) -> np.ndarray:
        rgba = np.zeros((*mask_2d.shape, 4), dtype=np.float32)
        nz_mask = mask_2d > 0
        if not np.any(nz_mask):
            return rgba
        # Distinct colors: lower_jaw=cyan, upper_jaw=yellow, canals=red, sinuses=blue, teeth=rainbow
        cmap = plt.get_cmap("turbo")
        norm = ((mask_2d[nz_mask].astype(np.float32) * 19.0) % 77.0) / 77.0
        colors = cmap(norm)
        colors[:, 3] = alpha
        rgba[nz_mask] = colors
        return rgba

    fig, axes = plt.subplots(2, 2, figsize=(10, 10), dpi=130)
    fig.patch.set_facecolor("#0f172a")

    panels = [
        (axes[0, 0], arr[cz, :, :], lbl[cz, :, :], f"Axial (Z={cz})", sy / sx, "upper"),
        (axes[0, 1], arr[:, cy, :], lbl[:, cy, :], f"Coronal (Y={cy})", sz / sx, "lower"),
        (axes[1, 0], arr[:, :, cx], lbl[:, :, cx], f"Sagittal (X={cx})", sz / sy, "lower"),
        (axes[1, 1], np.max(arr, axis=2), np.max(lbl, axis=2), "Lateral MIP + Label Projection", sz / sy, "lower"),
    ]

    for ax, img_2d, m_2d, title, aspect, origin in panels:
        ax.imshow(_apply_window(img_2d, window_center, window_width), cmap="gray", aspect=aspect, origin=origin)
        ax.imshow(_colorize(m_2d), aspect=aspect, origin=origin)
        ax.set_title(title, color="white", fontsize=10, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")

    unique_cnt = int(len(np.unique(lbl)) - (1 if 0 in lbl else 0))
    fig.suptitle(
        f"{volume.metadata.case_id} | 3D Dental Segmentation Overlay ({unique_cnt} structures)",
        color="white",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(str(out), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
