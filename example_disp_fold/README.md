# 폴딩 통합 해석 틀

폴더블 디스플레이의 티어드롭 접힘을 2D/3D로 만들어 우리 해석기와 FrontISTR에서 돌리고 비교하는 묶음입니다. 층, 재료, 힌지 치수는 `model_spec.py` 한 곳에서 정합니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 파일

| 파일 | 하는 일 |
|---|---|
| [`__init__.py`](__init__.py) | 패키지 표시 |
| [`abaqus_api_builder.py`](abaqus_api_builder.py) | Abaqus 모양의 모델을 만들고 `.inp`를 씀 |
| [`benchmark_14layer_wht_vs_fistr_ny1_vs_ny2.py`](benchmark_14layer_wht_vs_fistr_ny1_vs_ny2.py) | 14층 접힘을 우리 해석기와 FrontISTR에서 비교 |
| [`benchmark_and_capture_fistr_xy.py`](benchmark_and_capture_fistr_xy.py) | FrontISTR 속도 분석과 XY 화면 저장 |
| [`benchmark_mesh_refinement_fistr_wht.py`](benchmark_mesh_refinement_fistr_wht.py) | 격자를 촘촘히 하며 두 해석기 비교 |
| [`capture_3d_depth_iso_pyvista.py`](capture_3d_depth_iso_pyvista.py) | 3D 깊이 방향 경우의 입체 화면 저장 |
| [`capture_all_benchmark_cases.py`](capture_all_benchmark_cases.py) | 모든 비교 경우의 화면 저장 |
| [`ex1_dispfold_teardrop.py`](ex1_dispfold_teardrop.py) | 2D/3D 통합 180도 티어드롭 접힘 실행 |
| [`gmsh_mesh_generator.py`](gmsh_mesh_generator.py) | Gmsh로 2D/3D 격자 생성 |
| [`model_spec.py`](model_spec.py) | 층 구성, 재료, 힌지, 격자 설정의 기준 |
| [`postprocess_fistr_fast.py`](postprocess_fistr_fast.py) | FrontISTR 결과의 변형된 층 그리기 |
| [`report_generator.py`](report_generator.py) | 한 쪽짜리 HTML 보고서 생성 |
| [`run_20deg_parity_study.py`](run_20deg_parity_study.py) | 20도까지 접어 두 해석기 비교 |
| [`run_fistr_conforming_14layer_benchmark.py`](run_fistr_conforming_14layer_benchmark.py) | FrontISTR 14층 절점 공유 격자 시험 |
| [`run_fistr_conforming_benchmark.py`](run_fistr_conforming_benchmark.py) | FrontISTR 절점 공유 격자 기본 시험 |
| [`run_fistr_conforming_teardrop.py`](run_fistr_conforming_teardrop.py) | FrontISTR 14층 절점 공유 180도 접힘 |
| [`run_fistr_fast_8core.py`](run_fistr_fast_8core.py) | FrontISTR 8코어 실행 |
| [`run_fistr_teardrop.py`](run_fistr_teardrop.py) | FrontISTR 2D/3D 접힘 모델 생성과 실행 |
| [`test_wht_neohooke.py`](test_wht_neohooke.py) | PSA를 네오후크로 둔 우리 해석기 시험 실행 |
| [`test_wht_neohooke_full.py`](test_wht_neohooke_full.py) | 위 시험의 2D 실행판 |
| [`viewer_qt_app.py`](viewer_qt_app.py) | PySide6 + PyVista 화면 프로그램 |
| [`vtkhdf_unified_io.py`](vtkhdf_unified_io.py) | VTKHDF 파일 쓰기와 읽기 |

## 검색어

폴딩, 티어드롭, 14층, PET, PSA, Gmsh, FrontISTR, PyVista, Qt 화면, HTML 보고서

## 관련 파일

- [`../examples/README.md`](../examples/README.md)
- [`../dev_log/PRD_unified_disp_fold_2d3d_20261018.md`](../dev_log/PRD_unified_disp_fold_2d3d_20261018.md)
- [`../tests/test_dispfold_solver_e2e.py`](../tests/test_dispfold_solver_e2e.py)
