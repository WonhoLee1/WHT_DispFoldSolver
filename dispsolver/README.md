# 해석기 본체 (dispsolver)

유한요소 해석기 패키지입니다. 폴더마다 맡은 일이 다르며, 큰 폴더는 자기 README에 파일별 설명이 있습니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 해석이 흐르는 순서

`.inp` 또는 Python 모델 → [`io`](io/README.md) → [`model`](model/README.md) → 해석기([`solver2d`](solver2d/dynamic2d.py), [`solver3d`](solver3d/dynamic3d.py), 기존 2D는 [`solver`](solver/README.md)) → 요소와 재료 → [`output`](output/README.md)

## 최상위 파일

| 파일 | 하는 일 |
|---|---|
| [`fold_model_config.py`](fold_model_config.py) | ex12/ex13 폴딩 모델의 모든 조절값 |
| [`warmup.py`](warmup.py) | Numba 커널을 미리 컴파일 |
| [`_jit_cache.py`](_jit_cache.py) | Numba/JAX 컴파일 캐시 위치와 버전 |

## 큰 폴더

| 폴더 | 하는 일 |
|---|---|
| [`constraint`](constraint/README.md) | 2D 타이, RBE2, 접촉 |
| [`constraint3d`](constraint3d/README.md) | 3D 접촉과 타이 |
| [`contact`](contact/README.md) | 접촉 탐색, 일반 접촉, 모르타르 형상 계산 |
| [`element`](element/README.md) | 2D 요소(기존 해석기용) |
| [`element2d`](element2d/README.md) | 2D 요소(새 해석기용) |
| [`element3d`](element3d/README.md) | 3D 요소 |
| [`io`](io/README.md) | `.inp` 읽기 |
| [`material`](material/README.md) | 재료 모델 |
| [`model`](model/README.md) | 모델 객체, 요소/접촉 기준표 |
| [`output`](output/README.md) | 응력 등 결과 계산과 저장 |
| [`solver`](solver/README.md) | 기존 2D 해석기와 공용 해석 제어 |

## 작은 폴더

| 파일 | 하는 일 |
|---|---|
| [`cli/run_inp.py`](cli/run_inp.py) | `.inp` 파일을 명령줄에서 읽고 실행 |
| [`element_shell/mitc3_plus_numba.py`](element_shell/mitc3_plus_numba.py) | MITC3+ 삼각형 쉘 |
| [`element_shell/mitc4_plus_numba.py`](element_shell/mitc4_plus_numba.py) | MITC4+ 사각형 쉘 |
| [`element_shell/shell_kinematics.py`](element_shell/shell_kinematics.py) | 쉘 공통 계산: 두께 방향 적분점, 법선 벡터 갱신, 면내 회전 강성 |
| [`export/plotter.py`](export/plotter.py) | 변형 그림과 GIF 저장 |
| [`export/vtkhdf_exporter.py`](export/vtkhdf_exporter.py) | VTKHDF 저장 |
| [`export/vtu_exporter.py`](export/vtu_exporter.py) | VTU 저장 |
| [`load/amplitude.py`](load/amplitude.py) | 시간에 따른 하중 곡선 |
| [`loads/catalog.py`](loads/catalog.py) | 하중 종류 기준표 |
| [`loads/integration.py`](loads/integration.py) | 체적력과 면 압력의 절점 힘 계산 |
| [`material3d/numba_materials.py`](material3d/numba_materials.py) | 재료 계산 본체. 재료 번호별로 응력과 접선을 계산(2D/3D) |
| [`material3d/plastic3d_jax.py`](material3d/plastic3d_jax.py) | 3D J2 소성(JAX) |
| [`material3d/visco3d_jax.py`](material3d/visco3d_jax.py) | 3D 점탄성(JAX) |
| [`mesh/adaptive_remesh.py`](mesh/adaptive_remesh.py) | 찌그러진 격자 다듬기 |
| [`mesh/display_builder.py`](mesh/display_builder.py) | 디스플레이 패널 격자의 기준 |
| [`mesh/mesh.py`](mesh/mesh.py) | 절점, 요소, 격자 자료 구조 |
| [`mesh/mesh_io.py`](mesh/mesh_io.py) | meshio로 격자 읽기/쓰기 |
| [`mesh/plate_builder.py`](mesh/plate_builder.py) | 접는 강체 판 격자 |
| [`mesh2d/conformal_cpe6m_cpe4h_builder.py`](mesh2d/conformal_cpe6m_cpe4h_builder.py) | CPE6M과 CPE4H가 절점을 공유하는 다층 격자 |
| [`mesh2d/mesh2d.py`](mesh2d/mesh2d.py) | 새 2D 해석기용 격자 |
| [`mesh3d/mesh3d.py`](mesh3d/mesh3d.py) | 3D 격자 |
| [`parallel/partitioner.py`](parallel/partitioner.py) | MPI 병렬을 위한 격자 나누기 |
| [`part/rigid_body.py`](part/rigid_body.py) | 강체 부품. 판 구동에 사용 |
| [`postprocess/animate.py`](postprocess/animate.py) | 저장된 결과로 그림과 동영상 |
| [`postprocess/interlayer.py`](postprocess/interlayer.py) | 층간 미끄럼 기록 |
| [`postprocess/live_view.py`](postprocess/live_view.py) | 저장된 결과를 화면 프로그램에 연결 |
| [`postprocess/model_review.py`](postprocess/model_review.py) | 시작할 때 재료와 부품 구성 출력 |
| [`postprocess/result_io.py`](postprocess/result_io.py) | 결과 저장과 읽기 |
| [`postprocess/viewer.py`](postprocess/viewer.py) | 2D 결과 화면 프로그램 |
| [`postprocess3d/field_output.py`](postprocess3d/field_output.py) | 3D 요소 응력 출력 |
| [`solver2d/assembly_utils2d.py`](solver2d/assembly_utils2d.py) | 2D 희소 행렬 조립 |
| [`solver2d/dynamic2d.py`](solver2d/dynamic2d.py) | 새 2D 해석기 `DynamicSolver2D` |
| [`solver3d/assembly_utils.py`](solver3d/assembly_utils.py) | 3D 희소 행렬 조립 |
| [`solver3d/dynamic3d.py`](solver3d/dynamic3d.py) | 3D 해석기 `DynamicSolver3D` |
| [`solver3d/emcs_contact.py`](solver3d/emcs_contact.py) | 에너지 보존 접촉 |
| [`solver3d/emcs_dynamic3d.py`](solver3d/emcs_dynamic3d.py) | 에너지 보존 동해석기 |
| [`solver3d/time_integrator_emcs.py`](solver3d/time_integrator_emcs.py) | 에너지 보존 시간 적분 |
| [`solver_shell/dynamic_shell.py`](solver_shell/dynamic_shell.py) | 쉘 해석기(절점당 6자유도) |
| [`state/field.py`](state/field.py) | 온도장과 내부 변수 저장 |
| [`utils/dispatch_utils.py`](utils/dispatch_utils.py) | 선언한 이름과 실제 처리 이름이 같은지 검사 |

## 검색어

해석기, 요소, 재료, 접촉, 쉘, 결과 저장, 뷰어, Numba 캐시, 병렬, 강체

## 관련 파일

- [`../README.md`](../README.md)
- [`../AGENTS.md`](../AGENTS.md)
- [`../tests/README.md`](../tests/README.md)
- [`../LESSONS_LEARNED.md`](../LESSONS_LEARNED.md)
