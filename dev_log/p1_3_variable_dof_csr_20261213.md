# P1-3 가변 DOF CSR & 2D RP `UR3`/`CM3` — 구현·검증 기록 (2026-12-13)

- PRD: [docs/prd/P1-3_variable_dof_csr.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/docs/prd/P1-3_variable_dof_csr.md) (실측·열린 항목은 §8)
- 인수인계 원문: [handoff_P1-3_T6_20261213.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/handoff_P1-3_T6_20261213.md)
- 상태: **완료 — 커밋 `6e145c8`** (사용자 승인 후 커밋, 푸시는 하지 않음).
- 기록 원칙: 아래 수치는 본 세션에서 직접 재실행해 읽은 값. 재현하지 못한 것은 "미확인".

## 1. 무엇이 바뀌었나

- `dispsolver/model/dof_map.py`(신규): `DofMap` — node-major CSR, Abaqus DOF 레이블(1–3 병진, 4–6 회전, 11 온도), 2D RP={1,2,6}/3D RP={1..6}.
  순수 솔리드 모델은 `is_uniform_translational`로 기존 `n_nodes*dim` 레이아웃을 그대로 쓴다.
  `gather_translational`, `set_translational`, `expand_nodal_coords`, `transl_dofs`, `field_mask`, `rot_lever`, `inert_dofs`,
  `resolve_bc_targets`, `refuse_inert_rotation`, `inert_rotations_to_hold`, `check_constraint_dof_support`.
- `assembly.py`: 활성화 패스(연결 요소·구속의 DOF 합집합) 후 `DofMap` 생성. `build_solver_system(..., solver_dim=)`으로 **DOF 차원은 솔버가 결정**.
- `step_plan.py`/`model.py`: 양 경로(`lower_step`, `create_solver2d/3d`)가 `resolve_bc_targets`로 BC/하중 해석, 비활성 DOF는 명시 거부, 비활성 회전은 0으로 고정.
- `constraint.py`: 2D `Coupling` kinematic(`"1, 2"` 강체 회전)·distributing(레버암, 유한 회전, `kr = k·Ip`), `EquationConstraint` `DofMap` 전환, `supports_dof_map`/`uses_rp_rotation`/`rotation_levers`.
- `convergence.py`: 필드별(힘/모멘트/열) 잔차·보정 판정, `compute_roundoff_floor(..., transl_mask=)`.
- `dynamic2d.py`/`dynamic3d.py`: `DofMap` 배선. **3D Newton 루프 2개**(`_solve_step_newton`, `_solve_step_with_hooks_newton`) 모두 필드별 수렴(LESSONS #1 이중 실행 경로). 생성자는 다른 차원의 `DofMap`을 거부. EMCS는 혼합 DOF 모델 거부.
- `bc.py`(`explicit_dof_values`)/`io/keywords/{p0_2,steps,loads}.py`: `*BOUNDARY` DOF 범위 파싱(`1, 6` → 1..6), `ur1..ur3` 플래그를 DOF 4..6에 대응, `ENCASTRE`/`PINNED`/`XSYMM` 같은 단축어는 **활성 DOF와의 교집합**으로만 구속.
  `load.py`: 하중 스케일 평가(`_eval_scale`) 및 `CM1..CM3`. `implicit_dynamics.py`/`restart.py`: `dof_map`이 있으면 그 차원과 병진 슬롯 사용(없으면 기존 `num_dofs // num_nodes`).

## 2. 검증 (최종 코드 기준)

| 항목 | 결과 |
|---|---|
| `tests/test_p1_3_variable_dof_csr.py` | 30 함수 / 44 케이스 PASSED |
| 전체 `pytest tests/ -p no:randomly` | 2137 passed, **21 failed**, 24 skipped, 26 xfailed (2663.55 s) |
| 실패 21건 A/B | HEAD `bdaf5c6` worktree와 작업 트리에서 각각 격리 재실행: 둘 다 21 failed, id 집합 동일, 건별 오류 줄 동일(`test_rbe2` 3건의 `assembly.py` 줄 번호 362→417만 다름). **신규 실패 0** |
| Batch A / Batch C | 63 / 101 PASSED, 실패 0 |
| `tests/inp_corpus` | 113 PASSED |
| `verification.run_all --changed` | 12/13. `bending_2pt` 실패는 HEAD에서도 동일(319.4241, 30.17%). 이후 편집은 레거시 경로 밖이라 재실행 안 함 |

미확인: HEAD 전체 스위트 통과 수(HEAD 전체는 안 돌림 — "HEAD에서만 실패" 테스트는 열거 안 함).

## 3. 이번 세션에서 잡은 결함 (전부 Red 확인 후 수정)

1. `Model.dim` 기본 3 → `create_solver2d()`가 2D 모델에 3D `DofMap`을 만듦 → `test_nodal_transform::test_2d_slanted_roller_bc_physics` 실패. **타깃 배치(P1-3 + EMCS + 접촉 벤치)는 전부 통과했고, 전체 스위트에서만 드러났다.** → LESSONS §26 #9.
2. `get_global_displacements`(2D/3D)의 `i*dim` 슬롯 가정 → `DofMap` 경유로 교체.
3. EMCS + 혼합 DOF: broadcast `ValueError`(침묵 오답 아님 — 처음 진단을 정정) → 명시적 `NotImplementedError`.

## 4. 교훈 (LESSONS_LEARNED.md §26 항목 8·9에 반영)

- DOF 차원은 `Model.dim`이 아니라 솔버가 정한다(모델 기본값이 실제 해석 차원과 다를 수 있다).
- 타깃 배치 통과 ≠ 무회귀. 구조 변경은 전체 스위트를 HEAD와 A/B 해야 한다.
- 전체 스위트 실행 중 코드 편집은 실행을 무효로 만든다 (이번에 한 번 중단·재실행).

## 5. 거동 변경 (사용자 확인 필요)

- 2D kinematic `"1, 2"`: 병진만 → RP 회전 포함 강체 회전.
- 2D distributing 페널티: `kr = k·Ip`.
- 3D `Coupling`: 자유 RP 회전은 0 고정 + 경고, 0이 아닌 UR/CM은 거부(회전 강성 미구현).
- RP가 솔리드 절점보다 앞 번호가 되는 모델에서 `DofMap` 미지원 구속은 `check_constraint_dof_support`가 거부.
- EMCS 적분기는 혼합 DOF 모델 거부.

## 6. 열린 항목

PRD §8.5 참조. 요약: `T1`–`T5` Red 선행 기록 미재현 · `R6` 3D 국소 정규화 비활성 · 과도기 `dof_map=None` 분기 2곳(`_UserBC.prescribed`, `EquationConstraint.bind`) · `u.reshape(-1, dim)` 소비처 중 `get_global_displacements`만 감사 · 3D `Coupling` 회전 강성(`P1-1`/`P4-1`) · translations-first 재번호(사용자 결정).

## 7. 커밋 시 주의

- 스테이징은 파일명 지정. `git add -A`/`git stash` 금지.
- **P1-3 diff에 넣지 않는 변경물**: `verification/results/*`(검증 실행 부산물), `examples/*.png`(테스트 부산물), `.agents/`, `.claude/`, `agent/`, `scratch/`, `.omc/`, `docs/agents/`.
- 사전 실패 `A`(`tests/test_p4_dispfold_parity.py::test_p4_multistage_execution_smoke`)·`B`(`tests/test_schema_parse.py::test_sections`)는 별도 커밋 대상. 이 파일들(`example_disp_fold/ex1_dispfold_teardrop.py`, `io/keywords/sections.py`, `tests/test_schema_parse.py`, `dynamic2d.py` AA 블록)은 P1-3에서 수정하지 않았다.

## 8. 다음 패키지

`MASTER_PLAN.md` 순서상 **`P1-1`**. 큰 패키지이므로 Gate 1(PRD)·Gate 2(Seam 합의) 후 코드 착수. `P2-1`은 `P1-3`과 독립.
