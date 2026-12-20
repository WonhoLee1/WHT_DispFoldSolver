# 기존 2D 해석기와 공용 해석 제어

`dynamic.py`는 폴딩 예제가 쓰는 기존 2D 해석기입니다. 나머지 대부분은 2D/3D 해석기가 함께 쓰는 수렴 판정, 증분, 구속 소거, 동해석, 재시작 기능입니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 파일

| 파일 | 하는 일 |
|---|---|
| [`abaqus_config.py`](abaqus_config.py) | 해석 설정을 Abaqus 키워드 이름으로 묶은 클래스 |
| [`anderson_acceleration.py`](anderson_acceleration.py) | Anderson 가속 뉴턴법 |
| [`convergence.py`](convergence.py) | 2D/3D 공용 수렴 판정 |
| [`diagnostics.py`](diagnostics.py) | 판, 타이, 패널이 실제로 함께 움직이는지 검사 |
| [`dt_controller.py`](dt_controller.py) | 기존 해석기의 증분 크기 조절 |
| [`dynamic.py`](dynamic.py) | 기존 2D 해석기 `DynamicSolver` 본체 |
| [`dynamic_jax.py`](dynamic_jax.py) | 기존 해석기의 JAX 요소 계산 |
| [`element_energy.py`](element_energy.py) | 요소 내력으로 변형에너지 계산 |
| [`elimination.py`](elimination.py) | 타이, 강체 등 구속 자유도의 정확한 소거 |
| [`implicit_dynamics.py`](implicit_dynamics.py) | `*DYNAMIC`(HHT/Newmark) 동해석 |
| [`matrix_check.py`](matrix_check.py) | 강체 운동에서 강성행렬이 0이 되는지 검사 |
| [`pardiso_manager.py`](pardiso_manager.py) | PARDISO 선형 해석기 관리, 대칭 판정 |
| [`restart.py`](restart.py) | 재시작 파일 쓰기와 읽기 |
| [`rigid_motion.py`](rigid_motion.py) | 기준점에 대한 강체 이동과 회전 |
| [`stabilization.py`](stabilization.py) | `*STATIC, STABILIZE` 자동 점성 안정화 |
| [`step_controls.py`](step_controls.py) | 스텝별 외삽, 선탐색, `*CONTROLS`(2D/3D 공용) |
| [`increment_control.py`](increment_control.py) | Abaqus 자동 증분 규칙: 반복 판정과 다음 증분 크기(2D/3D 공용) |
| [`step_executor.py`](step_executor.py) | 여러 스텝과 분기 해석 실행 |
| [`time_integrator_presets.py`](time_integrator_presets.py) | 시간 적분 설정 묶음 |
| [`traction.py`](traction.py) | 2D 요소 면 압력 |
| [`unified.py`](unified.py) | 2D/3D를 보고 알맞은 해석기를 고르는 `DynamicSolver` |

## 검색어

뉴턴 반복, 수렴 판정, 컷백, 증분 크기, 선탐색, PARDISO, HHT, 재시작, 안정화, 외삽, 압력 하중

## 관련 파일

- [`../solver2d/dynamic2d.py`](../solver2d/dynamic2d.py)
- [`../solver3d/dynamic3d.py`](../solver3d/dynamic3d.py)
- [`../model/control.py`](../model/control.py)
- [`../../dev_log/area_analysis_solver_20260919.md`](../../dev_log/area_analysis_solver_20260919.md)
- [`../../LESSONS_LEARNED.md`](../../LESSONS_LEARNED.md)
