"""3D CBCT segmentation contract, baseline, and TotalSegmentator teeth backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Dict, Optional, Union

import numpy as np
from scipy import ndimage
import SimpleITK as sitk

from .cbct_io import CBCTVolume, save_nifti

# Standard anatomical label registry for Dental_017 (TotalSegmentator teeth 77-class superset)
STANDARD_CBCT_LABELS: Dict[int, str] = {
    1: "lower_jawbone",
    2: "upper_jawbone",
    3: "left_inferior_alveolar_canal",
    4: "right_inferior_alveolar_canal",
    5: "left_maxillary_sinus",
    6: "right_maxillary_sinus",
    7: "pharynx",
    8: "bridge",
    9: "crown",
    10: "implant",
    11: "tooth_fdi11",
    12: "tooth_fdi12",
    13: "tooth_fdi13",
    14: "tooth_fdi14",
    15: "tooth_fdi15",
    16: "tooth_fdi16",
    17: "tooth_fdi17",
    18: "tooth_fdi18",
    19: "tooth_fdi21",
    20: "tooth_fdi22",
    21: "tooth_fdi23",
    22: "tooth_fdi24",
    23: "tooth_fdi25",
    24: "tooth_fdi26",
    25: "tooth_fdi27",
    26: "tooth_fdi28",
    27: "tooth_fdi31",
    28: "tooth_fdi32",
    29: "tooth_fdi33",
    30: "tooth_fdi34",
    31: "tooth_fdi35",
    32: "tooth_fdi36",
    33: "tooth_fdi37",
    34: "tooth_fdi38",
    35: "tooth_fdi41",
    36: "tooth_fdi42",
    37: "tooth_fdi43",
    38: "tooth_fdi44",
    39: "tooth_fdi45",
    40: "tooth_fdi46",
    41: "tooth_fdi47",
    42: "tooth_fdi48",
}


@dataclass
class SegmentationResult:
    """Standard 3D segmentation mask output for downstream STL export and Dental_018."""

    case_id: str
    label_volume_zyx: np.ndarray
    label_map: Dict[int, str]
    backend_name: str
    label_sitk_image: Optional[sitk.Image] = None


class CBCTSegmentationBackend(ABC):
    """Abstract interface for 3D CBCT segmentation backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend identifier."""

    @abstractmethod
    def segment(self, volume: CBCTVolume) -> SegmentationResult:
        """Segment a 3D CBCT volume into an integer label map."""


class ThresholdBoneBaseline(CBCTSegmentationBackend):
    """Lightweight deterministic high-density bone/tooth mask baseline (no GPU required)."""

    def __init__(self, threshold: float = 700.0, min_component_voxels: int = 500) -> None:
        self.threshold = float(threshold)
        self.min_component_voxels = int(min_component_voxels)

    @property
    def name(self) -> str:
        return "threshold_bone_baseline_v1"

    def segment(self, volume: CBCTVolume) -> SegmentationResult:
        arr = volume.array_zyx
        raw_mask = arr >= self.threshold
        labeled, num = ndimage.label(raw_mask)
        cleaned = np.zeros(arr.shape, dtype=np.uint8)

        if num > 0:
            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            keep_ids = np.where(counts >= self.min_component_voxels)[0]
            if len(keep_ids) > 0:
                cleaned[np.isin(labeled, keep_ids)] = 1

        lbl_img = sitk.GetImageFromArray(cleaned)
        lbl_img.CopyInformation(volume.sitk_image)
        return SegmentationResult(
            case_id=volume.metadata.case_id,
            label_volume_zyx=cleaned,
            label_map={1: "hard_tissue_bone_teeth"},
            backend_name=self.name,
            label_sitk_image=lbl_img,
        )


class TotalSegmentatorTeethBackend(CBCTSegmentationBackend):
    """Open-source 3D dental segmentation backend using TotalSegmentator (--task teeth).

    Segments 77 dental & maxillofacial structures including:
    - lower_jawbone (1), upper_jawbone (2)
    - left/right inferior alveolar canals (3, 4)
    - left/right maxillary sinuses (5, 6), pharynx (7)
    - bridge (8), crown (9), implant (10)
    - 32 individual permanent teeth by FDI numbering (11..42)
    - incisive/lingual canals (43..45) and 32 individual tooth pulps (46..77)
    """

    def __init__(
        self,
        device: str = "gpu",
        fastest: bool = False,
        quiet: bool = False,
    ) -> None:
        self.device = device
        self.fastest = fastest
        self.quiet = quiet

    @property
    def name(self) -> str:
        return "totalsegmentator_teeth_v2"

    def segment(self, volume: CBCTVolume) -> SegmentationResult:
        try:
            from totalsegmentator.map_to_binary import class_map
            from totalsegmentator.python_api import totalsegmentator
        except ImportError as exc:
            raise ImportError(
                "TotalSegmentator is not installed. Run: pip install TotalSegmentator"
            ) from exc

        with tempfile.TemporaryDirectory(prefix="dental017_ts_") as tmp:
            tmp_dir = Path(tmp)
            in_nii = tmp_dir / f"{volume.metadata.case_id}.nii.gz"
            out_nii = tmp_dir / f"{volume.metadata.case_id}_teeth_ml.nii.gz"

            # Cast to int16 for compact memory footprint during nnU-Net inference
            img_int16 = sitk.Cast(volume.sitk_image, sitk.sitkInt16)
            save_nifti(img_int16, in_nii)

            totalsegmentator(
                input=str(in_nii),
                output=str(out_nii),
                ml=True,
                task="teeth",
                device=self.device,
                fastest=self.fastest,
                quiet=self.quiet,
            )

            lbl_img = sitk.ReadImage(str(out_nii))
            lbl_arr = sitk.GetArrayFromImage(lbl_img).astype(np.uint8)

        raw_map: Dict[int, str] = {int(k): str(v) for k, v in class_map["teeth"].items()}
        return SegmentationResult(
            case_id=volume.metadata.case_id,
            label_volume_zyx=lbl_arr,
            label_map=raw_map,
            backend_name=self.name,
            label_sitk_image=lbl_img,
        )
