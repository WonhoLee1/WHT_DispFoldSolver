# PRD: `P1-3` — 가변 DOF CSR 아키텍처 & 2D RP `UR3`/`CM3` 복구

- **패키지 ID**: `P1-3` (Opus `ADR-Q7-1` 권고에 따라 `P4`에서 `P1` 병행으로 상향)
- **작성일**: `2026-12-13`
- **관련 ADR**: [MASTER_PLAN.md §4.1](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/MASTER_PLAN.md) (`ADR-Q7`, `ADR-Q3`, `ADR-Q8`)
- **도메인 어휘**: [GLOSSARY.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GLOSSARY.md)
- **슬라이스 전략**: `Expand–Contract` (전역 DOF 인덱싱 파급으로 인한 무중단 이관 예외 적용)
- **Seam 합의 상태**: `대기` (`S1~S5` 사전 합의 완료 전 테스트 작성 금지)
- **상태**: `초안 (Seam 합의 대기 — 구현 미착수)`

---

## 1. 배경

- 현행 솔버와 어셈블리는 모든 절점에 대해 고정 스트라이드(`num_dofs = n_nodes * dim`, `2` 또는 `3`)를 전제한다.
- 이로 인해 **2D 참조 절점(Reference Point, RP) 회전 `UR3`(DOF 6)** 및 **집중 모멘트 `CM3`**, 후속 **`P4-1` 쉘 회전 DOF(4–6)** 및 쉘–솔리드 전이, **`P1-1` 쉘 접촉 오프셋·`*TIE`/`*COUPLING` 회전 구속**, **`P5-1` 열 자유도(DOF 11)** 가 일관된 전역 자유도 번호 체계 위에 올라갈 수 없다.
- Opus 이론 자문(`ADR-Q7-1`)에 따라, 모든 절점을 6-DOF/7-DOF로 패딩하고 대각 1을 채우는 방식(잔차 노름·피벗 스케일 오염 및 솔리드–쉘 오결합 유발)을 기각하고 **Abaqus식 활성화 패스 기반 가변 DOF CSR(`node_dof_ptr` + DOF 레이블)** 을 공통 기반(`P1-3`)으로 선행 구축한다.

---

## 2. 코드 실측 현황

직접 열람으로 확인한 현행 이중 실행 경로(Dual Execution Paths) 및 고정 스트라이드 의존 지점은 다음과 같다:

- **평탄화 & 위상 생성** ([assembly.py#L16-L51](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/assembly.py#L16-L51), [assembly.py#L241](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/assembly.py#L241), [assembly.py#L412](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/assembly.py#L412), [assembly.py#L535](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/assembly.py#L535)):
  `dof_per_node = dim`, `num_dofs = n_nodes * dof_per_node` 고정 계산. `_build_topology_indices_numba`가 `na * dof_per_node + da` 고정 곱셈으로 CSR 패턴을 생성한다.
- **경로 A (`Model.create_solver*`)** ([model.py#L1093-L1101](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/model.py#L1093-L1101), [model.py#L1187-L1192](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/model.py#L1187-L1192)):
  3D는 `u1..u3`, 2D는 `u1..u2`만 읽어 `solver.fix_dof`에 넘기며 `ur1..ur3`는 확인조차 하지 않고 침묵 무시한다.
- **경로 B (`.inp` / `MultiStepExecutor`의 `step_plan.lower_step`)** ([step_plan.py#L152](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/step_plan.py#L152), [step_plan.py#L239-L273](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/step_plan.py#L239-L273), [step_plan.py#L306-L337](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/step_plan.py#L306-L337)):
  `lower_step()`가 `dim * len(nid_map)` 및 `names = ("u1", "u2", "u3")[:dim]`과 `dim * int(n_idx) + d`를 하드코딩하며, `_NodalLoad`와 `f_ext()`도 `range(dim)`과 `f.reshape(-1, dim)`만 사용해 `ur1..ur3` 및 집중 모멘트 `cm1..cm3`가 침묵 누락된다.
- **구속 클래스 (`Coupling`, `EquationConstraint`)** ([constraint.py#L187-L228](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/constraint.py#L187-L228), [constraint.py#L274-L283](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/constraint.py#L274-L283)):
  `Coupling.assemble()`이 `range(dim)` 병진 자유도(`u_s - u_RP`)만 페널티 결합해 `ur1..ur3` 및 레버암 회전 항($\boldsymbol{\theta}_{RP} \times (\mathbf{X}_s - \mathbf{X}_{RP})$)을 미구현. `EquationConstraint.bind()`는 `dof < 0 or dof >= dim`에서 오류 없이 침묵 `False`를 반환하며 `idx * dim + int(dof)`로 고정 매핑한다.
- **2D/3D 솔버 본체** ([dynamic2d.py#L389-L395](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver2d/dynamic2d.py#L389-L395), [dynamic2d.py#L619](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver2d/dynamic2d.py#L619), [dynamic2d.py#L642](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver2d/dynamic2d.py#L642), [dynamic3d.py#L902-L908](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/dynamic3d.py#L902-L908)):
  `fix_dof`/`add_nodal_force`가 `2 * nid_map[node_id] + axis` 또는 `3 * ...` 고정 스트라이드를 사용하며 `f_node_mag` 계산도 `[:2*num_nodes]` 슬라이스에 의존한다.
- **공용 수렴 모듈** ([convergence.py#L98-L112](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver/convergence.py#L98-L112)):
  `local_nodal_residual_ok`가 `n_transl = n_nodes * dim` 앞쪽 연속 슬라이스(`[:n_transl]`)를 가정하므로 node-major 가변 DOF 인터리브 시 필드별(힘/모멘트/열) DOF 마스크 지원이 필수이다.

---

## 3. 요구사항 (`R1..R7`)

- **R1 (표준 DOF 레이블 & 가변 DOF CSR 테이블)**: Abaqus 표준 DOF 레이블(1–3 병진 변위, 4–6 회전, 11 온도; 2D RP=`{1, 2, 6}`, 3D RP=`{1..6}`)과 node-major CSR 배열(`node_dof_ptr`, `node_dof_labels`, 전역 DOF 조회 및 필드 마스크 추출)을 단일 Deep Module(`DofMap`)로 제공한다.
- **R2 (활성화 패스 & 솔리드 0% 오버헤드)**: 연결 요소 및 구속(`Coupling`, `RigidBody`, `EquationConstraint` 등)이 절점별로 선언한 DOF 레이블의 합집합으로만 전역 자유도를 번호 부여한다. **순수 2D/3D 솔리드 전용 모델은 `num_dofs`·솔버 벡터 길이·강성 행렬 메모리 증가 0%, 가짜 대각 1 생성 0개**를 보장한다.
- **R3 (비활성 DOF 침묵 무시 금지)**: 해당 절점에 활성화되지 않은 DOF 레이블에 `*BOUNDARY` 또는 `*CLOAD`를 부과하면 `Model.create_solver2d/3d`와 `step_plan.lower_step` **양 실행 경로 모두**에서 침묵 무시 없이 명시적 예외(`ValueError` 또는 `NotImplementedError`)로 거부한다.
- **R4 (2D RP `UR3`/`CM3` 완전 복구)**: `Coupling`(kinematic / distributing)의 2D RP에 `{1, 2, 6}`을 활성화하고 레버암 회전($\Delta u_x = -\theta_z \Delta y,\ \Delta u_y = +\theta_z \Delta x$ 및 대변형/소변형 일관 접선)과 `DisplacementBC.ur3`, `ConcentratedForce.cm3`를 Python API와 `.inp`/`MultiStepExecutor` 양 경로에 일관 배선한다.
- **R5 (`EquationConstraint` 가변 DOF 지원)**: `EquationConstraint`가 `DofMap`을 통해 활성 회전(`4–6`)·온도(`11`) DOF 레이블을 바인딩·어셈블리하며, 미활성 DOF 참조 시 침묵 `False` 대신 명시적 오류를 발생시킨다.
- **R6 (수렴 판정 필드 분리 연동)**: `convergence.py`가 `DofMap`의 물리 필드 마스크(힘/변위 `{1,2,3}`, 모멘트/회전 `{4,5,6}`, 열 `{11}`)를 사용해 필드별(Field-Wise R&C) 및 절점 국소 정규화(`local_nodal_residual_ok`)를 수행, 가짜 대각 1이나 모멘트($\text{N}\cdot\text{mm}$)와 힘($\text{N}$) 단위 혼선 오염을 차단한다.
- **R7 (기존 솔리드 스위트 무회귀)**: 기존 Batch A·B·C(Batch B의 선존재 3D `P1-1` 실패 1건 제외) 전체 2D/3D 솔리드 해석·회귀 결과 100% 유지.

---

## 4. 비범위 (Non-Goals)

- `MITC4+`/`MITC3+` 쉘 요소 정식화 및 `*SHELL TO SOLID COUPLING` 구현 (`P4-1` 담당; `P1-3`은 이를 수용할 DOF `{1..6}` 테이블 토대만 제공).
- 열요소(`DC2D4`/`DC3D8`) 및 `*HEAT TRANSFER` 구현 (`P5-1` 담당; `P1-3`은 DOF `11` 레이블 슬롯과 열 필드 마스크만 지원).
- `*TIE`/`*RIGID BODY`의 Mortar 대수적 응축($u_s = D^{-1} M u_m$) 전면 연결 (`P1-1` 담당).

---

## 5. Deep-Module 경계 및 TDD 시임(Seam) 표 (`S1`–`S5`)

> **사전 합의 규칙 (`tdd` 스킬)**: 내부 협력자 모킹 및 동어반복(Tautological) 단언을 금지한다. 실제 `Model`·리더·`step_plan`·`DynamicSolver2D/3D`를 사용한다. **아래 시임 표(`S1`–`S5`)가 사용자에게 합의되기 전에는 테스트 코드를 작성하지 않는다.**

| 시임 ID | 공개 경계 (Module / Interface) | 포착하는 것 (Catches) | 놓치는 것 (Misses) | 독립 기대값 출처 (Independent Oracle) |
|---|---|---|---|---|
| **S1** | `FlattenedSolverSystem.dof_map` (활성화 패스 & `DofMap` 조회/필드 마스크 API) | 솔리드 전용 모델 `num_dofs == n_nodes*dim` 불변(메모리 증가 0%), 혼합 절점(솔리드+2D RP) 합집합 번호 부여, 비활성 DOF 조회 시 명시적 거부 | 솔버 전역 어셈블리, PARDISO 해, 제약 강성 정확도 | Abaqus DOF 레이블 규약(`1..3,4..6,11`) & CSR 불변식(`node_dof_ptr[-1] == num_dofs`, 노드 수×대각1 오차 0) |
| **S2** | `step_plan.lower_step` & `Model.create_solver2d/3d` 양 경로 BC/하중 해석 경계 | 이중 실행 경로(`create_solver*` vs `lower_step`) 불일치, 비활성 DOF 침묵 무시, 2D RP `UR3`/`CM3` 매핑 누락 | 비선형 뉴턴 수렴, 회전 레버암 운동학, 작용-반작용 평형 | 요구사항 `R3`/`R4` 명세 + Python 경로와 `.inp`/`MultiStepExecutor` 경로의 `(dofs, prescribed_values, f_ext)` 정확 일치 |
| **S3** | 2D RP `UR3` 회전 및 `CM3` 모멘트 하중 e2e 경계 (`DynamicSolver2D.solve` / `MultiStepExecutor` + `Coupling`) | 2D RP `UR3` 강체 레버암 회전 기구학, `CM3` 모멘트 반력 평형, 가짜 대각 1에 의한 PARDISO 조건수/잔차 오염 여부 | 3D 6-DOF 대변형 쉘 요소(`P4-1`), 다층 대변형 접촉 | 닫힌 형식 해석해: ① 강체 레버 회전 시 변형률·내력 $f_{\text{int}} = 0$ 및 팁 변위 $(-\theta \Delta y, \theta \Delta x)$, ② 외팔보 끝단 모멘트 $M_0$ 적용 시 처짐각 $\theta = M_0 L / (EI)$ 및 $\sum M_{\text{react}} = -M_0$ |
| **S4** | `EquationConstraint` 가변 DOF 바인딩·어셈블리 경계 (`Model` → `DynamicSolver2D/3D`) | `dof >= dim` 침묵 `False` 결함, 두 RP `UR3` 또는 선형 다점 회전/온도 구속 불일치 | 대변형 비선형 MPC(`BEAM`/`LINK`) | 두 RP 회전 동기화 해석해($\theta_{RP2} = \alpha\,\theta_{RP1}$, 오차 `< 1e-9`) & 미활성 DOF 지정 시 명시적 예외 |
| **S5** | `convergence.py` 필드 분리 수렴 판정 & 솔리드 회귀 경계 | node-major 인터리브 상태에서 힘($\text{N}$) vs 모멘트($\text{N}\cdot\text{mm}$) 스케일 혼선, `f_node_mag` 슬라이스 오프셋 오류, 솔리드 모델 회귀 | 열전달 실측 비선형 수렴(`P5-1`) | 힘 잔차는 허용치 이내이나 모멘트 잔차가 초과하는 합성 벡터 거부 불변식 + 기존 2D/3D 솔리드 회귀(Batch A/C) 100% 통과 |

---

## 6. 슬라이스 분해 및 실행 순서 (`Expand–Contract`)

> **규칙**: `T1`부터 순차적으로 각 슬라이스마다 **Red(실패 확인) → 최소 Green(통과 확인)** 을 완료한다. 리팩터링 및 구조 정리는 `T6`(Gate 4)에서만 수행한다.

| 슬라이스 ID | 단계 구분 | 선행 (Blocked by) | 전달 행위 (End-to-End) | 대상 시임 | Red→Green 상태 |
|---|---|---|---|---|---|
| **T1** | `Expand` | None | `DofMap` Deep Module 구현 및 `FlattenedSolverSystem.dof_map` + 가변 CSR 위상 생성 병행 추가(기존 솔리드 0% 오버헤드 유지) | `S1` | `대기` |
| **T2** | `Expand` | `T1` | `step_plan.lower_step`(BC+`_NodalLoad`+`f_ext`) 및 `Model.create_solver2d/3d`가 `DofMap` 기반으로 `UR3`/`CM3`/활성 DOF를 해석하고 비활성 DOF를 명시적으로 거부 | `S2` | `대기` |
| **T3** | `Migrate` | `T1, T2` | `DynamicSolver2D`에 `DofMap` 연동(솔리드 fast-path 보존) + 2D `Coupling`의 `UR3` 레버암 운동학·접선 구현 → Python API/`.inp` 양 경로로 2D RP `UR3`/`CM3` e2e 풀기 | `S3` | `대기` |
| **T4** | `Migrate` | `T1, T3` | `EquationConstraint` `DofMap` 전환 + `convergence.py`의 물리 필드 마스크 분리(힘/모멘트/열) 적용 | `S4, S5` | `대기` |
| **T5** | `Migrate` | `T1, T2` | `DynamicSolver3D`에 `DofMap` 호환 배선(3D 솔리드 fast-path 0% 오버헤드 보존, 비활성 DOF 거부 및 `convergence.py` 연동 통일) | `S1, S2, S5` | `대기` |
| **T6** | `Contract & Gate 4` | `T3, T4, T5` | 과도기 고정-스트라이드 분기 제거, 2축 `code-review`(Standards vs Spec) 및 리팩터링, 전체 회귀 A/B 비교 및 Anti-Mocking 2차 검증, `MASTER_PLAN.md §5` 갱신 | `S1..S5` | `대기` |

---

## 7. 완료 기준 & Gate 4 체크리스트

- [ ] **Gate 2**: 사용자와 `§5` 시임 표(`S1`–`S5`) 사전 합의 완료
- [ ] **Gate 3**: `T1`–`T5` 전 슬라이스 Red 선행(실패 확인) → 최소 Green 순서 준수
- [ ] **Gate 4 (Standards 축)**: [`GEMINI.md`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GEMINI.md) / [`LESSONS_LEARNED.md`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/LESSONS_LEARNED.md) 8대 안티패턴 및 코드 스멜 점검 완료
- [ ] **Gate 4 (Spec 축)**: `R1`–`R7` 전 항목 구현 및 `§4 비범위` 준수 확인
- [ ] **Gate 4 (리팩터링)**: `T6` 정리 후 `S1`–`S5` 테스트 무수정 Green 유지
- [ ] **Gate 4 (2차 독립 검증)**: Batch A(`63+`), Batch B(3D `P1-1` 기존 1건 외 0 new fail), Batch C(`101+`), `tests/inp_corpus/` 직접 실행 검증
- [ ] **문서 동기화**: 아래 `§8` 기록 및 [`MASTER_PLAN.md`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/MASTER_PLAN.md) 대시보드·로드맵·`§5` 로그 갱신

---

## 8. 실측 결과 & 열린 항목

*(Gate 2 Seam 합의 및 `T1`–`T6` 실행 완료 후 기록)*
