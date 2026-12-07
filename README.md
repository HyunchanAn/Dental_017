![Status](https://img.shields.io/badge/Status-v0.1%20CBCT%20Pipeline%20Ready-brightgreen "Status") ![Python](https://img.shields.io/badge/Python-3.11%2B-blue "Python") ![3D%20Imaging](https://img.shields.io/badge/3D%20Imaging-SimpleITK%20%7C%20Trimesh-orange "3D Imaging") ![License](https://img.shields.io/badge/License-MIT-green "License")

# Dental_017

## 개요

`Dental_017`은 멀티슬라이스 CBCT DICOM 시리즈(`JPEG Lossless` 압축 포함)를 3D 물리 볼륨으로 로딩하고, PHI 익명화 검증, 등방성 리샘플링, NIfTI(`.nii.gz`) 변환, 직교 MPR/Lateral MIP 프리뷰 생성, 3D 분할 인터페이스 및 개별 구조물 `.stl` 표면 메쉬 추출을 수행하는 헤드리스 Python 모듈입니다.

향후 `Dental_CBCT_Reader`의 핵심 전처리·분할 부품으로 설계되었으며, 추출된 `.stl` 표면 메쉬는 `Dental_016`(3D 메쉬 비교 엔진)으로, 3D 볼륨과 분할 라벨은 `Dental_018`(3D 교정 계측 엔진)으로 직접 연동됩니다.

- [표준 문서 체계]: `reports/`, `reports_archive/`, `plans_replies_walkthrough/`, `plans_replies_walkthrough_archive/` 4폴더 체계 및 최상위 `development_log.txt` 단일 로그 프로토콜 준수.
- [주요 기능]:
  - `SimpleITK.ImageSeriesReader` 기반 `JPEG Lossless` (`1.2.840.10008.1.2.4.70`) CBCT DICOM 고속 로딩 및 Z-정렬
  - 대표 슬라이스 PHI 익명화 무결성 감사(`audit_dicom_phi`)
  - 등방성 리샘플링(`resample_isotropic`) 및 압축 NIfTI(`.nii.gz`) 입출력
  - 중앙 Axial / Coronal / Sagittal MPR + Lateral MIP(두개저 FOV 확인용) 2x2 프리뷰 PNG 렌더링
  - `CBCTSegmentationBackend` 표준 분할 인터페이스 및 Marching Cubes 기반 물리 좌표(`mm`) 보존 `.stl` 추출

## 설치 및 실행 방법

### 1. 의존성 설치
```bash
pip install -r requirements.txt
```

### 2. CBCT DICOM 시리즈 사양 및 PHI 점검 (CLI)
```bash
python -m src.cli inspect --dicom-dir /path/to/cbct_dicom_dir
```

### 3. NIfTI 변환, MPR 프리뷰 및 골 프리뷰 STL 추출 (CLI)
```bash
python -m src.cli prepare --dicom-dir /path/to/cbct_dicom_dir --output-dir outputs --resample-mm 0.4 --export-bone-stl
```

### 4. 단위 테스트 실행
```bash
pytest tests/ -v
```

## 라이선스 및 주의사항

- 소스 코드 라이선스: `MIT License` (`Copyright (c) 2026 Hyunchan An`)
- 실제 환자 DICOM 원본 파일(`.dcm`) 및 3D 볼륨(`.nii.gz`)은 `.gitignore`에 의해 Git 버전 관리에서 전면 제외됩니다.
