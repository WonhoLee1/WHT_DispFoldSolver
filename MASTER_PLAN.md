# WHT_DispFoldSolver 마스터 플랜 (Single Source of Truth)

> **문서 거버넌스 (`GEMINI.md` 연동 규칙)**
> - 본 문서는 `WHT_DispFoldSolver`를 **Abaqus 급 범용 CAE 유한요소 솔버**로 발전시키기 위한 **단일 진실 원천(Single Source of Truth)** 입니다.
> - 모든 세션은 작업 시작 전 본 문서를 반드시 확인하고, 작업 완료 시 진행 상태, 실측 평가 수치, 계획 변경/보류/폐기 사유를 **[§5 누적 변경·수정·평가 이력 로그](#5-누적-변경수정평가-이력-로그)** 에 누적 기록해야 합니다.
> - **기존 계획이나 이력을 사유 없이 임의로 삭제하지 마십시오.**
> - **`P1–P5` 구현 필수 게이트 (`§4.0`)**: 모든 잔여 워크 패키지는 [**§4.0 PRD + Deep-Module Seam + Vertical-Slice TDD (4-Gate)**](#40-표준-개발-수명주기-prd--deep-module-seam--vertical-slice-tdd-4-gate) 를 의무 준수하며, 영구 PRD 정본은 [`docs/prd/`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/docs/prd/_TEMPLATE_PRD.md) 에 관리하고 **패키지별 Seam 사전 합의 완료 전에는 테스트 코드를 작성하지 않습니다.**
> - 최종 비전 (**6대 핵심 축**):
>   1. **선형 정적 해석** (`*STATIC` 선형, 다중 하중 케이스, 정확한 반력·구조 안정성 기반)
>   2. **비선형 구조 해석** (`*STATIC` `NLGEOM=YES`, 대변형/대회전, Riks 호장법)
>   3. **비선형 동해석** (`*DYNAMIC` 암시적 HHT-α / Newmark-β + 에너지·모멘텀 보존 EMCS/EDMC)
>   4. **비선형 재료 모델** (21개 구성방정식 통합 대변형 계약 + 점탄성/크립/소성/손상)
>   5. **고수렴성 접촉 비선형** (강성비 $10^5$·초기 간섭·대미끄럼 마찰·자기접촉에서도 안정 수렴하는 핵심 차별화 기술)
>   6. **열전달 및 열-구조 연성 해석** (`*HEAT TRANSFER`, `*COUPLED TEMPERATURE-DISPLACEMENT`, `*GAP CONDUCTANCE`)

---

## 1. 6대 핵심 축 현주소 대시보드

| # | 핵심 축 | 현재 성숙도 (2026-12-13 실측) | 핵심 보유 자산 | 치명 공백 / 미해결 이슈 | 목표 로드맵 |
|---|---|---|---|---|---|
| 1 | **선형 정적 해석** | 🟡 **중간 (기반 확보, 쉘/접합 미완)** | 3D 11종 솔리드([element_catalog.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/element_catalog.py)), 2D Q4/EAS/Hybrid, PARDISO 선형 솔버, 선형 쉘 프로토타입([dynamic_shell.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver_shell/dynamic_shell.py)) | `Model`이 `*TIE`/`*RIGID BODY` 거부([model.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/model.py#L74-L75)), 3-DOF/6-DOF 혼합 어셈블리 부재, 2D RP `UR3` 미연결 | `P0-2`, `P1-3`, `P4-1` |
| 2 | **비선형 구조 해석** | 🟡 **중상 (2D 수렴 통합 완료, N6·Riks 잔존)** | 14층 90°/side 폴딩 달성([AGENTS.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/AGENTS.md)), 3D 11종 패치테스트 통과, 공용 수렴 게이트([convergence.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver/convergence.py)), `AdaptiveDtController`, `rbe2_condensed` | `CPE4H` 22° 접선 실패 원인 판별([cpe4h_review_20261022.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/cpe4h_review_20261022.md)), `DynamicSolver3D._converged_by_correction` `R_p_eff` 통합, `*STATIC, RIKS` 미구현 | `P1-1`, `P2-1`, `P2-2` |
| 3 | **비선형 동해석** | 🟠 **분리 (HHT 검증, EMCS 고립)** | 3D HHT-α / Rayleigh 감쇠 검증(`test_implicit_dynamics_hht.py` 등), [emcs_dynamic3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/emcs_dynamic3d.py), [emcs_contact.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/emcs_contact.py) | `EMCSSolver3D`가 선형탄성 단일 재료에만 고립([dynamic3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/dynamic3d.py#L275-L285)), 비선형 재료 소산·3D 충격 접촉과 미연결, 에너지 상시 감사 및 `APPLICATION` 자동전환 부재 | `P3-1` |
| 4 | **비선형 재료 모델** | 🟡 **풍부하나 인터페이스 분열 (N6)** | 21개 재료 카탈로그([catalog.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/material/catalog.py)), Simo 중점 Prony([viscoelastic_time_semantics_20261018.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/viscoelastic_time_semantics_20261018.md)), `element_catalog` hybrid 오경고 해소 | `material_dispatch_2d`가 `F=I` 더미 전달([numba_materials.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/material3d/numba_materials.py#L2127-L2132) — 20% 인장 `-22%` 오차), `*VISCO` `CETOL` 미구현 | `P2-1`, `P2-2` |
| 5 | **고수렴 접촉 비선형** | 🟡 **P0 복구 완료, 3D 통합 착수 대기** | 9개 접촉 클래스([contact_catalog.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/contact_catalog.py)) **9/9 `capture_state/restore_state` 완료**, 2D Uzawa 수축 PASS 복구, `FlatBVHTree3D`, `sutherland_hodgman_clip_quad4_numba` | 기존 3D `test_augmented_lagrangian_now_wired_for_deformable_hard` 실패(`dynamic3d.py:1691` `R_p_eff`), `FiniteSlidingDualMortar3D`/`Nitsche` 마찰 미구현, `GeneralContact3D` 페널티 전용+`DynamicBVHTree3D` 사용, `FlatBVHTree3D`/클리퍼 실전 호출 0건 | `P1-1`, `P1-2` |
| 6 | **열전달·열-구조 연성** | ⚫ **0% (전면 신규 구축)** | 키워드/모델 프레임워크 및 `StepPlan` 기반([step_plan.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/step_plan.py)) | `dispsolver/thermal*` 및 열 키워드(`CONDUCTIVITY`, `HEAT TRANSFER`, `RADIATE`, `GAP CONDUCTANCE` 등) 0%, `*TEMPERATURE`+`*EXPANSION` 거부([model.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/model.py#L1047-L1060)) | `P1-3(DOF11)`, `P5-1`, `P5-2` |

---

## 2. 2026-12-13 라이브 전수 감사 결과 & 실측 기준선

### 2.1 실행 테스트 기준선 (`HEAD: 039c8e4` → `P0-1/P0-2` 검증 후)
초기 감사(`HEAD: 039c8e4`) 4개 배치 실측 총 **373 passed, 1 FAILED**:

1. **Batch 1 (접촉 9개 파일 스위트)**: `58 passed, 1 FAILED, 2 warnings in 79.95s`
   - **실패**: `tests/test_dual_mortar_2d.py::test_uzawa_augmented_lagrangian_contraction` ([test_dual_mortar_2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/tests/test_dual_mortar_2d.py#L270-L330)) — 관통량 `< 1e-8` 기대 대비 **`6.2122421566029846e-06`에서 정체**.
   - **실측 원인 증명**: `DynamicSolver2D._solve_step_newton`이 `r_tol=0.05`로 `iter=2`에서 `r_norm=15.01 N`을 조기 수락한 뒤, `iter=1` 끝의 내부 `update_augmented_multipliers`와 외부 테스트 호출이 동일 `u`에 중복 실행되어 $\omega_{\text{eff}}=2.0$, 유효 수축률 $\frac{K_{\text{struct}}-k_c}{K_{\text{struct}}+k_c} = -0.87389$(실측 `-0.8738`)로 부호 진동 정체.
2. **Batch 2 (`test_contact_friction.py` + `test_abaqus_contact_api.py`)**: `30 passed in 19.17s`
   - 9월 문서에 보고되었던 두 파일 간 실행 순서 의존성 결함은 **해소 확인**.
3. **Batch 3 (`tests/inp_corpus/` + HHT/Rayleigh/EMCS3D/Shell)**: `158 passed, 11 warnings in 155.81s`
4. **Batch 4 (9개 코어 스위트: 요소/재료 카탈로그, restart, orientation, COH2D4, CPE4IH/C3D8IH, convergence/matrix check, CPE4H hyperelastic)**: `127 passed, 24 warnings in 355.00s`
   - 경고 분석에서 [element_catalog.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/element_catalog.py#L311-L322)의 `nu > 0.48` 분기에 `and not desc.is_hybrid` 가드가 빠져 `CPE4H/CPE4IH/C3D8H/C3D8IH`에도 `"non-hybrid element; expect volumetric locking"` 오경고가 출력됨을 확인.

**`P0-1 / P0-2` 적용 후 재검증 실측 (2026-12-13, 3개 배치 총 251 passed, 1 pre-existing 3D FAILED)**:
- **Batch A** ([test_p0_convergence_and_state.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/tests/test_p0_convergence_and_state.py), `test_dual_mortar_2d.py`, `test_convergence_check.py`, `test_element_catalog_integrity.py`, `test_restart.py`): **63 passed, 0 FAILED** (`test_uzawa_augmented_lagrangian_contraction` **PASS 복구**).
- **Batch B** (접촉 12개 파일 스위트): **87 passed, 1 FAILED** — 본 작업 미수정 3D 경로의 기존 실패: `tests/test_deformable_soft_nonlinear_contact.py::test_augmented_lagrangian_now_wired_for_deformable_hard` (관통량 `[0.018708, 0.008370, 0.004329, ...]`, 기대 `<= 1e-8`; 원인: [dynamic3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/dynamic3d.py#L1691) `_converged_by_correction`이 `r_tol=R_p_eff(0.02)`로 `iters=15`, `r_norm=525.4 N`에서 조기 수렴 수락 → `P1-1`에서 정식 해결).
- **Batch C** (2D 솔버 8개 회귀: `test_cpe4i_plasticity_2d.py`, `test_cpe4ih_c3d8ih.py`, `test_coh2d4.py`, `test_reaction_forces_moments.py`, `test_implicit_dynamics_hht.py`, `test_solver_thermal_expansion_2d.py`, `test_p3_procedures.py`, `test_inp_keyword_behavior.py`): **101 passed, 0 FAILED**.

### 2.2 키워드·코퍼스·JIT 캐시 실측
- **키워드 레지스트리** ([keyword_registry.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/io/keyword_registry.py)): 정규 키워드 **78개** (별칭 포함 88개 엔트리) — `FULL 45`, `PARTIAL 24`, `STUB 8`, `IGNORED 1 (HEADING)`. (`S4/S4R/S3/S3R/STRI3/S8/S8R/S9R5/STRI65/M3D4/M3D4R`은 `_SHELL_3D` 미지원 처리)
- **`.inp` 코퍼스 기준선** ([baseline.json](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/tests/inp_corpus/baseline.json)): 총 **1,895개** 덱 (`parse_ok: 1738`, `clean [0 gaps, 0 errs]: 84`, `parse_ok with gaps: 1652`, `parse_fail/errs: 297`; 에러 유형 `unresolved-ref: 103`, `bad-input: 54`). `benchmark_inp/`는 루트 `11`, `official 19`, `phase2_methodology 6` (`#01–#06`/계획 30개), `verification 1859`.
- **Numba JIT 캐시** (`python -m dispsolver.warmup --status`): `P0-1` `scatter_f_node_mag_2d` 추가 후 발견 커널 **335개**, manifest `178`개(216 시그니처, Numba `0.67.0` 기준 기록 vs 현 실행 환경 **`0.63.1`**), **미커버 157개**, 현 머신 미워밍(`never warmed on this machine`).

### 2.3 8대 코드-문서 괴리 및 핵심 결함 요약
1. **접촉 테스트 최신 상태**: `test_uzawa_augmented_lagrangian_contraction` 실패(`6.212e-6`) vs `friction → abaqus_api` 순서 버그는 이미 수정됨(30/30 통과).
2. **`DynamicSolver2D` 수렴 판정 미이식**: [dynamic2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver2d/dynamic2d.py#L789-L826)는 여전히 `r_tol=0.05`(제약 시)/`0.01`, `du_norm < 1e-4` 단독 허용, `SolutionControl`/SDI 게이트 부재를 유지하고 있어 [cpe4h_review_20261022.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/cpe4h_review_20261022.md)의 `0.56 N` 잔차 및 `M_L` 13배 이탈의 직접 원인이 됨.
3. **고속 접촉 자산 고립**: `FlatBVHTree3D` 및 `sutherland_hodgman_clip_quad4_numba`는 단위 테스트만 존재하며 실전 호출처 0건(`GeneralContact3D`는 `DynamicBVHTree3D` 사용, [general_contact3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/contact/general_contact3d.py#L25)).
4. **접촉 상태 계약 & 마찰 공백**: [contact_catalog.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/contact_catalog.py) 9개 클래스 중 [surface_contact3d_deformable.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/constraint3d/surface_contact3d_deformable.py#L500-L511) 단 1개만 `capture_state/restore_state` 구현; [finite_sliding_mortar3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/constraint3d/finite_sliding_mortar3d.py)와 [nitsche_contact3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/constraint3d/nitsche_contact3d.py)는 마찰 미구현; Dual Mortar 양수보존(Positive-Preserving) 기저 미구현; `GeneralContact3D`는 페널티 전용(`augmented_lagrange` 필드만 저장 후 미사용).
5. **`.inp` 파이프라인-솔버 단절**: `Model` ([model.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/model.py#L74-L75))이 `*TIE`/`*RIGID BODY`/`MPC`를 `_UnimplementedConstraint`로 감싸 거부하고, `*TEMPERATURE`+`*EXPANSION`도 `NotImplementedError`로 차단([model.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/model.py#L1047-L1060)).
6. **N6·쉘·EMCS 단절**: `material_dispatch_2d` `F_dummy=I`([numba_materials.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/material3d/numba_materials.py#L2127-L2132)), `DynamicSolverShell` 선형 정적 고립, `EMCSSolver3D` 선형탄성 단일 재료 고립.
7. **9월 릴리즈 문서 노후화**: 9월 19–20일 작성된 `release_notes_*.md` (예: 키워드 48개 표기 등)가 10월 커밋(`*TRANSFORM` 연결, 78 키워드, 쉘/출력/접촉 디렉토리 추가)을 미반영.
8. **JIT 캐시 미정렬**: 156/334 미커버 및 Numba 버전 불일치(`0.67.0` vs `0.63.1`).

---

## 3. 기존 마스터 계획 실행 이력 아카이브 (Wave 1 ~ Wave 7)

| Wave | 기간 | 주요 계획 / 분석 문서 | 실행 성과 및 현재 유효 평가 |
|---|---|---|---|
| **Wave 1** | 2026-09-17 ~ 09-20 | [emcs_dreamteam_master_plan_20260917.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/.agents/plans/emcs_dreamteam_master_plan_20260917.md), [contact_mechanics_master_plan_20260919.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/.agents/plans/contact_mechanics_master_plan_20260919.md), [material_master_plan_20260919_team_ABC.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/.agents/plans/material_master_plan_20260919_team_ABC.md), [abaqus_inp_reader_master_plan_20260920_team_B.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/.agents/plans/abaqus_inp_reader_master_plan_20260920_team_B.md), [devmethod_master_plan_20260920_team_C.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/.agents/plans/devmethod_master_plan_20260920_team_C.md), `release_notes_*.md`, `dev_log/area_analysis_*_20260919.md` | 5개 영역별 마스터 플랜 수립 및 초기 3D 11종 요소/재료/독자 리더/EMCS 프로토타입 착수. 단, 9월 릴리즈 노트는 이후 10월 변경과 괴리 발생. |
| **Wave 2** | 2026-10-04 ~ 10-05 | [deck06_corrections_20261004.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/deck06_corrections_20261004.md), [plan_inp_framework_modernization_20261004.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/plan_inp_framework_modernization_20261004.md), [impl_spec_inp_pipeline_two_agents_20261005.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/impl_spec_inp_pipeline_two_agents_20261005.md) | C1–C13 교정으로 2D Nitsche/Penalty/Dual Mortar $\theta=0$ 정확 수렴(`0.02–0.05%`) 검증, `.inp` 파이프라인 A0–A5/B1–B5/F0–F6 확장. C12(양수보존 기저) 및 `Model` 3D `*TIE` 등 일부 미완 잔존. |
| **Wave 3** | 2026-10-09 ~ 10-11 | [plan_dynamic_hht_20261009.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/plan_dynamic_hht_20261009.md), [AGENTS.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/AGENTS.md) (§1.0, §4.21) | D1–D7 HHT-α 암시적 동해석·Rayleigh 감쇠 구현. 14층+Glass 90°/side 폴딩 `CPE4R`+`CPE4H` 조합 0 cutback `~2m45s` 달성(모서리 Jacobian `-0.18` 품질 이슈 잔존). |
| **Wave 4** | 2026-10-18 ~ 10-19 | [abaqus_feature_gap_dispfold_20261018.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/abaqus_feature_gap_dispfold_20261018.md), [agent_work_packages_20261018.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/agent_work_packages_20261018.md), [handoff_p7_20261018.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/handoff_p7_20261018.md), [handoff_20261019.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/handoff_20261019.md), [plan_finite_strain_material_interface_20261018.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/plan_finite_strain_material_interface_20261018.md), [viscoelastic_time_semantics_20261018.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/viscoelastic_time_semantics_20261018.md) | P1–P7 패키지 정리 및 인수인계, Simo 중점 Prony 수식 확정, N6 대변형 재료 인터페이스 상세 설계(Stages 0–6). 2D RP `UR3`, `*VISCO`, `COH3D8`, `RIKS` 미구현 이관. |
| **Wave 5** | 2026-10-20 ~ 10-24 | [cpe4h_review_20261022.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/cpe4h_review_20261022.md), FrontISTR 3D 14층 패리티 리포트 | `CPE4H` Hencky→GL 전환 후 14층 폴딩 22° 접선 실패 및 `DynamicSolver2D` 레거시 수렴 판정 결함(`0.56 N` 잔차) 규명. FrontISTR 3D `u_z=0` 순수 평면변형률 동등성 검증. |
| **Wave 6** | 2026-12-13 | [GEMINI.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GEMINI.md), `MASTER_PLAN.md` (본 문서) | 라이브 전수 감사(`373 passed, 1 FAILED`), 8대 괴리 확정, 선형 정적·열전달 축을 포함한 6대 축 단일 마스터 플랜 거버넌스 확립. |
| **Wave 7** | 2026-12-13 | [opus_masterplan_theory_prompt_20261213.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/opus_masterplan_theory_prompt_20261213.md), [opus_masterplan_theory_response_20261213.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/opus_masterplan_theory_response_20261213.md) | Claude Code CLI (`claude -p --model opus`) Q1–Q8 이론 자문 수신 및 코드베이스 실측 대조 완료. 본 로드맵 `§4`에 전면 반영. |

---

## 4. 확정된 우선순위 상세 실행 로드맵 (`P0 → P5`)

### 4.0 표준 개발 수명주기: PRD + Deep-Module Seam + Vertical-Slice TDD (4-Gate)

`P0`까지 축적된 수치 무결성 기반 위에, `P1`~`P5` 전 패키지는 아래 **4-Gate PRD+TDD 수명주기**를 필수 실행 규율로 따른다. 도메인 어휘 정본은 [`GLOSSARY.md`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GLOSSARY.md), PRD 표준 양식은 [`_TEMPLATE_PRD.md`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/docs/prd/_TEMPLATE_PRD.md)를 사용한다.

```mermaid
flowchart LR
    G1["Gate 1: PRD & Slice 정의\n(요구사항·비범위·ADR·독립오라클)"] --> G2["Gate 2: Deep-Module & Seam 합의\n(포착/누락 명시 -> 패키지별 사용자 승인)"]
    G2 --> G3["Gate 3: Vertical-Slice TDD\n(1 Seam: Red -> 최소 Green 반복)"]
    G3 --> G4["Gate 4: 2축 리뷰·리팩터 & 2차 검증\n(Standards vs Spec + Anti-Mocking + §5 갱신)"]
```

1. **Gate 1 — PRD & 슬라이스 정의**: 각 워크 패키지 착수 전 [`docs/prd/`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/docs/prd/_TEMPLATE_PRD.md) 에 1개의 PRD를 작성한다(배경, 이중 경로 포함 코드 실측 현황, 요구사항 `R1..Rn`, 비범위, `ADR` 링크, 시임 표, 슬라이스 그래프). 모호한 설계·가정이 있으면 구현 전 `grilling`으로 결정 트리를 확정한다.
2. **Gate 2 — Deep-Module 설계 & Seam 사전 합의**: 테스트 코드를 **단 1줄도 작성하기 전**, 공개 경계(Seam) 목록과 각 Seam이 **무엇을 포착(catches)하고 무엇을 놓치는지(misses)** 를 명시해 **워크 패키지 단위(`P1-3`, `P1-1`, ...)로 사용자 사전 합의**를 받는다. 내부 협력자를 쪼개 노출하지 않고 좁은 인터페이스 뒤에 수치 구현을 은닉(Deep Module)한다.
3. **Gate 3 — Vertical-Slice TDD (`Red → Green`)**:
   - **수평 슬라이싱 금지**: 테스트 전체 선작성 후 일괄 구현을 금지한다. 한 번에 `1 Seam → 1 Red(실패 실측) → 최소 Green(통과 실측)`을 순환한다.
   - **광범위 리팩터링 예외 (`Expand–Contract`)**: `P1-3`(가변 DOF CSR), `P2-1`(N6 재료 계약 A)처럼 호출처 파급이 큰 작업은 **Expand(신규 경계 병행 추가) → Migrate(모듈별 배치 이관, 매 배치 Green) → Contract(구 경로 삭제)** 로 분해한다.
   - **동어반복·구현결합 테스트 금지**: 내부 모킹, private 호출, 구현 수식 복붙 기대값, 현재 출력 자가 스냅샷을 금지하고 아래 **4대 독립 오라클**만 사용한다.
   - **리팩터링 분리**: `Red → Green` 루프 안에서는 구조 정리를 섞지 않는다.
4. **Gate 4 — 2축 코드 리뷰·리팩터 & 2차 독립 검증**:
   - **2축 분리 리뷰 (`code-review`)**: **Standards 축**([`GEMINI.md`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GEMINI.md) · [`LESSONS_LEARNED.md`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/LESSONS_LEARNED.md) 8대 안티패턴 + Fowler code smells)과 **Spec 축**(PRD `R1..Rn` 대조 및 비범위 침범 점검)을 분리 검사한다.
   - **리팩터링 & 2차 독립 검증**: 구조 정리는 Gate 4에서만 수행하며, 이후 **모든 시임 테스트 무수정 Green**, 전체 회귀 A/B 비교, 수학·물리 불변식(RBM=0, C8 FD `< 1e-6` 등)을 메인 에이전트가 직접 실행 확인한 뒤 PRD `§8`과 본 문서 `§5`를 갱신한다.

| FEA 독립 오라클 (Gate 2–3 필수) | 금지 안티패턴 (차단 대상) | 적용 스킬 매핑 (`.agents/skills/`) |
|---|---|---|
| ① 닫힌 형식 해석해 (Neo-Hookean, J2 제하, Euler–Bernoulli, Stefan) | 구현 수식 테스트 내 복붙(Tautological) | `grilling` · `to-spec` → **Gate 1 PRD** |
| ② 물리 불변식 (작용-반작용 $RF$, 강체 회전 객관성, 중단-재개 일치 $10^{-12}$, 에너지 수지) | 내부 협력자 모킹 · private 직접 테스트 | `codebase-design` · `tdd` → **Gate 2 Seam** |
| ③ 회전 참조계 유한차분 접선(C8 FD `< 1e-6`), RBM 6모드=0, 패치 테스트 | 테스트 전체 선작성(Horizontal slicing) | `to-tickets` · `tdd` → **Gate 3 Red→Green** |
| ④ 공인 문헌·상용 벤치마크 (Abaqus Docs, Puso–Laursen, Lee's Frame, Sze–Liu–Lo) | 단일 축 리뷰 · 자가 승인(Anti-Mocking 위반) | `code-review` · `domain-modeling` → **Gate 4** |

### 4.1 Q1–Q8 이론 의사결정 기록 (Architecture Decision Records)
*(근거: [opus_masterplan_theory_response_20261213.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/opus_masterplan_theory_response_20261213.md) + 2026-12-13 코드베이스 교차 검증)*

| ADR | 대상 | 채택 설계 결정 | 기각 대안 | 핵심 이론·수식 및 코드베이스 교차 검증 메모 |
|---|---|---|---|---|
| **ADR-Q1** | 범용 접촉 엔진 (`P1-1`) | **이산화-집행 분리 2계층**: 단일 Segment-to-Segment Mortar 기하 커널(`FlatBVHTree3D` + 투영 + `sutherland_hodgman_clip_quad4_numba` + 분할 적분 → $D, M, \tilde{g}$) 위에 3종 집행기[(a) 자동스케일 Penalty(+선택 CCD 필터), (b) ALM, (c) Dual Mortar LM+PDASS] 구축 | Nitsche 주력 사용 기각(비탄성/비압축 경계 traction 의존); IPC 주력 사용 기각(초기 간섭 $g_0<0$ 불가, 기존 21개 재료 비호환); NTS 기각 | $k_n = s\cdot\min(E_s/h_s, E_m/h_m)$ ($s\approx 10$, 연질 측 기준). 초기 간섭은 $g - (1-\hat{t})g_0 \ge 0$ 선형 해소. **[교차검증]** Opus는 Mortar `*TIE` ($u_s = D^{-1}Mu_m$)에 `rbe2_condensed` 패턴 재사용을 권고함 — `rbe2_condensed` 자체는 강체 회전 소거이고 `*TIE`는 $T=D^{-1}M$ 선형 소거이므로 **대수적 응축($T^T K T$) 패턴 일반화**로 구현. PARDISO `iparm`·기호분석 재사용(`phase 11`)은 구현 전 `[코드 확인 필요]`. Abaqus `10x` 기본값은 `[원문 재확인]`. |
| **ADR-Q2** | 대미끄럼 마찰 (`P1-2`) | **완전 비대칭 일관 접선 + PARDISO LU** + Alart–Curnier/Hüeber–Stadler–Wohlmuth **PDASS** + **비단조 Line Search**(Grippo, $M=5, \sigma=10^{-4}$) + **증분 내 무마찰 예측자** + **부분 피복 요소 $D_e, M_e$ 재적분 / 2차 Popp 기저 / 절점압력 $p_j=\lambda_j/D_{jj}$** | 대칭화+AA/BFGS 기각(활성집합 변이 시 secant 붕괴); 다증분 $\mu$ 램핑 기각(물리 경로 왜곡); Uzawa 마찰 내부루프 기각 | $\mu\,\hat{t}\otimes\partial p_n/\partial u$ 항 때문에 본질적 비대칭. $\mu=0$ 또는 전 절점 stick이고 $\|K-K^T\|_F/\|K\|_F < 10^{-10}$일 때만 조건부 대칭 전환(`[코드 확인 필요]`). 9개 접촉 클래스 전체 `ContactState` (`capture_state`/`restore_state`/`commit`) + import-time 단언 필수. Abaqus $\mu>0.2$ `UNSYMM=YES` 지침 및 2차 Popp $\alpha$ 파라미터는 `[원문 재확인]`. |
| **ADR-Q3** | 수렴 기준 & Uzawa (`P0-1`, `P0-2`) | **Abaqus Field별 R&C ($R_n=0.005, C_n=0.01$) + 회전 불변 절점 유클리드 국소 정규화 $s_n$ (AND)** + **변위 단독 수락 전면 폐지** + `SolutionControl` 연결 + **SDI 게이트**(토글 $\ge 3$ 동결, $N_{SDI}$ 초과 시 cutback $0.25\Delta t$) | 고정 상대 허용치 `0.05` 및 `du_norm < 1e-4` 단독 수락 기각; 성분별 $s_i$ 대신 회전 불변 벡터 노름 $s_n$ 채택 | $s_n = \sum_{e\ni n}\|\mathbf{f}^e_{\text{int},n}\|_2 + \|\mathbf{f}_{\text{ext},n}\|_2 + \|\mathbf{f}_{c,n}\|_2 + \|\mathbf{f}_{\text{th},n}\|_2$, $\|\mathbf{r}_{n,\text{free}}\|_2 \le R_n\max(s_n, \epsilon_\alpha\bar{q}_{\text{node}}) + r_{\text{zero}}$로 $10^5$ 강성비 속 연질 층 잔차 누락(`0.56 N`) 원천 차단. 수용 기준: $R_n/10$ 재해석 시 $M_L$ 변화 $<0.5\%$. Uzawa `6.212e-6` 정체는 `r_tol=0.05` 조기 수락 + `iter=1` 내부/외부 `update_augmented_multipliers` 이중 호출($\omega_{\text{eff}}=2.0$, 수축률 `-0.87389`)의 합작으로 규명(기대값 `<1e-8` 완화 금지). Abaqus $N_{SDI}$, $I_P$, 호환성 허용치는 `[원문 재확인]`. |
| **ADR-Q4** | 재료 계약 N6 & PSA 요소 (`P2-1`) | **계약 A (`update(F_new, F_old, state_old, dt, T_new, T_old, params) -> (S_pk2, C_mat, state_new, extras)`)** 단일화 + 평면응력/쉘 $\sigma_{33}=0$ 중첩 Newton($|S_{33}|\le 10^{-10}\|S\|$, 상태 롤백 필수) + **PSA `Q1P0` Hybrid(`CPE4H`/`C3D8H`) 유지** | 계약 B 주력화 기각(기존 rate-form 어댑터가 존재할 경우에만 UMAT 래핑 `[코드 확인 필요]`); PSA에 EAS(`CPE4IH`/`C3D8IH`) 사용 금지(대전단 모래시계 불안정) | push-forward 단일화로 F4/F6/B1–B3 재발 방지. 2D Q4에서 F-bar와 Q1/P0가 근사 동치이므로 `CPE4H` 22° 실패를 F-bar로 회피하려 하지 말고 **5단계 판별(C8 FD → PARDISO inertia 분기 진단 → 모서리 Jacobian → `iparm(14)` → line search)** 수행 후 조치. |
| **ADR-Q5** | 통합 동해석 (`P3-1`) | **HHT-α 기본** (`APPLICATION` 프리셋 `TRANSIENT FIDELITY` / `MODERATE DISSIPATION` / `QUASI-STATIC` + HAFTOL) + **상시 에너지 감사**(ALLKE~ETOTAL) + **재료별 discrete-gradient EMCS/EDMC 플러그인** | 선형탄성 전용 `EMCSSolver3D` 유지·확장 기각(사다리꼴과 동치, 실익 없음) | 초탄성 Gonzalez(2000), 다승분해 소성 Armero(2006)/Meng-Laursen(2002), 점탄성 Groß-Betsch(2010). 충격 순간은 물리적 반발 소산 $D_c \ge 0$ 명시 처리 + 질량 재분배/contact-stabilized Newmark. Abaqus `APPLICATION` 수치 상수는 `[원문 재확인]`. |
| **ADR-Q6** | `*VISCO` & `RIKS` (`P2-2`) | **CETOL**: $e = \Delta t \max_{gp,i}\|\dot{\varepsilon}^v_i(t_{n+1})-\dot{\varepsilon}^v_i(t_n)\|_{eq}$ (Simo 중점 Prony+WLF 연동). **Riks**: **Batoz–Dhatt 2-solve** + 변위제어 $\hat{q}=q_0-K_{fp}\bar{u}_0$ + 허근 시 Ramm 선형 폴백 + Feng 부호 판정 + 연화 시 **소산 기반 호장** | $\det(K)$ 부호 판정 기각(LU 추출 난점 및 동시 교차 분기 누락) | 접촉력은 절대 $\hat{q}$에 넣지 않고 $f_{\text{int}}(u)$에 포함, 보정 중 접촉 활성집합 동결(해제는 SDI 게이트). `CETOL` 성장 상한 $f_{\max}=1.5$ 등은 `[원문 재확인]`. |
| **ADR-Q7** | 혼합 DOF & 쉘 (`P1-3`, `P4-1`) | **가변 DOF CSR (`node_dof_ptr` + 레이블 1–6, 11, 2D RP={1,2,6})** + **원전 TL degenerated-continuum `MITC4+` / `MITC3+`** (쿼터니언+지수사상 $\exp([\Delta\theta]_\times)$, 접합부 한정 Hughes–Brezzi 드릴링) | 6-DOF 패딩+대각 1 기각(가짜 회전 DOF의 잔차/모멘트 오염 및 솔리드-쉘 오결합); MITC CR 래핑 기각(F6 공변/반변 혼동 재유입) | **[Opus 순서 상향 권고 채택]** 가변 DOF CSR을 P4에서 **P1(`P1-3`)**로 상향 병행(접촉 쉘 오프셋, 2D RP `UR3`, 열 DOF 11의 공통 토대). `MITC3+` `84%` 오차 재발 방지 7개 체크리스트(반변 기저 $g^i\cdot e_j$, 회전 전용 3차 버블 등) 필수 통과. `MITC3+` 거리 파라미터 $d$는 `[원문 재확인]`. |
| **ADR-Q8** | 열전달 & 연성 (`P5-1`, `P5-2`) | **Backward Euler ($\theta=1$)** + **Lumped(1차 행합/2차 HRZ)** + **엔탈피 secant 잠열** + **`*RADIATE` $4\epsilon\sigma T_a^3$**; 연성 **T0→T1(순차)→T2(SEPARATED)→T3(MONOLITHIC)** 단계 도입 | Crank–Nicolson 기본값 기각(L-불안정, 열충격 진동) | Lumped 사용 시에도 AR 33 직사각 요소는 $a/b > \sqrt{2}$로 정상상태 $K$ 비-M-행렬 → 두께방향 언더슈트 감시/전용메쉬·문서화 필요. Monolithic `[u, T]` 시 스케일 차($10^6$+) 대각 equilibration + PARDISO `iparm(11)`/`iparm(13)` `[코드 확인 필요]`, `*GAP CONDUCTANCE`에 $p_j=\lambda_j/D_{jj}$ 사용. Abaqus 기본 계수(`β=0.9, η=1, f=0.5`)는 `[원문 재확인]`. |

---

### 4.2 실행 순서 및 의존성 그래프

```mermaid
flowchart TD
    P01["P0-1: 2D/3D 통합 수렴판정 + SolutionControl + SDI + hybrid경고 수정"]
    P02["P0-2: Uzawa 6.21e-6 수정 + 9종 접촉 StateContract + Model TIE연결 + JIT 워밍"]
    P13["P1-3: 가변 DOF CSR 테이블 (1-6, 11, 2D RP UR3) [Opus 권고 P1 병행]"]
    P11["P1-1: Mortar 기하커널 단일화 + 3종 집행기 (Penalty/ALM/Dual PDASS) + 초기간섭"]
    P12["P1-2: 대미끄럼 비대칭 Coulomb 마찰 + Popp 2차/부분피복 기저 + C8 FD"]
    P21["P2-1: N6 재료 계약 A 단일화 (F_dummy 제거) + 평면응력 + CPE4H 22도 5단 판별"]
    P22["P2-2: VISCO (Simo+CETOL) + STATIC RIKS (Batoz-Dhatt + 소산 호장)"]
    P31["P3-1: HHT-a 기본 + 상시 에너지감사 + EMCS/EDMC 비선형/충격 플러그인"]
    P41["P4-1: TL MITC4+/MITC3+ (지수사상, Hughes-Brezzi, Shell-Solid 커플링)"]
    P51["P5-1: T0/T1 HEAT TRANSFER (BE, HRZ, 복사, 잠열) + 순차 연성 EXPANSION"]
    P52["P5-2: T2/T3 COUPLED TEMP-DISP (SEPARATED -> MONOLITHIC + GAP CONDUCTANCE)"]

    P01 --> P02
    P01 --> P21
    P02 --> P11
    P13 --> P11
    P11 --> P12
    P21 --> P22
    P12 --> P31
    P21 --> P31
    P13 --> P41
    P21 --> P41
    P13 --> P51
    P21 --> P51
    P12 --> P52
    P51 --> P52
```

---

### 4.3 단계별 상세 실행 패키지 (`P0-1` ~ `P5-2`)

#### Phase 0 (`P0`): 긴급 신뢰성 봉합 및 실측 기준선 복구
| ID | 핵심 작업 내용 & 이론 지침 | 주요 대상 파일 (검증된 경로) | 정량적 성공·검증 기준 |
|---|---|---|---|
| **`P0-1` ✅ 완료** *(Test-After)* | **2D/3D 수렴 판정 단일화 & `element_catalog` 수정**: `DynamicSolver2D`의 `r_tol=0.05` 및 `du_norm<1e-4` 단독 수락 삭제. 공용 모듈([convergence.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver/convergence.py), [assembly_utils2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver2d/assembly_utils2d.py))로 Abaqus field별 R&C ($R_n=0.005, C_n=0.01$) + 회전 불변 절점 유클리드 국소 정규화($s_n = \sum_{e\ni n}\|\mathbf{f}^e_{\text{int},n}\|_2 + \|\mathbf{f}_{\text{ext},n}\|_2 + \|\mathbf{f}_{c,n}\|_2 + \|\mathbf{f}_{\text{th},n}\|_2$, $\|\mathbf{r}_{n,\text{free}}\|_2 \le R_n\max(s_n, \epsilon_\alpha\bar{q}_{\text{node}})+r_{\text{zero}}$) AND 결합 + `SolutionControl` 연결 + SDI 게이트 적용. `element_catalog.py:313`에 `and not desc.is_hybrid` 가드 추가. *(방법론 기록: `§4.0` 도입 전 Test-After로 완료)* | [convergence.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver/convergence.py), [dynamic2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver2d/dynamic2d.py), [element_catalog.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/element_catalog.py#L311-L322), [test_p0_convergence_and_state.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/tests/test_p0_convergence_and_state.py) | ① [test_p0_convergence_and_state.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/tests/test_p0_convergence_and_state.py) 4/4 통과($10^5$ 강성비+37° 회전불변+hybrid 무경고), ② Batch A(`63 passed`)·Batch C(`101 passed`) 무결점 통과 *(참고: 14층 `CPE4H` $R_n/10$ 민감도는 `P2-1` N6/22° 규명과 함께 최종 실측)* |
| **`P0-2` ✅ 완료** *(Test-After)* | **Uzawa 이중갱신 해소, `ContactState` 9종 일괄 계약, 2D cutback 롤백**: `test_uzawa_augmented_lagrangian_contraction` (`6.212e-6`)의 `r_tol=0.05` 조기 수락 + 내부/외부 `update_augmented_multipliers` 중복 실행($\omega_{\text{eff}}=2.0$) 해소. `ContactCatalog` 9개 클래스 전부 `pickle` 호환 `capture_state/restore_state` 구현 + `verify_state_contract()` 추가 + `DynamicSolver2D.solve()` cutback 상태 롤백 연결. `warmup --status`: `discovered 335 / uncovered 157` (머신 캐시 워밍은 별도 실행). (*`Model`의 `*TIE`/`*RIGID BODY` 연결은 `P1-1`/`P1-3`으로 이관; 기존 Red 테스트 1건 선행 외 Test-After로 완료 — `P1`부터 `§4.0` 4-Gate 전면 적용*) | [test_dual_mortar_2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/tests/test_dual_mortar_2d.py#L270-L330), [contact_catalog.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/contact_catalog.py), [surface_contact3d_deformable.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/constraint3d/surface_contact3d_deformable.py), [dynamic2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver2d/dynamic2d.py) | ① `test_uzawa_augmented_lagrangian_contraction` `< 1e-8` **PASS 복구**(기대치 무수정), ② `ContactCatalog` 9/9 `pickle`+비트 단위 `restore_state(capture_state())` 통과, ③ Batch B 접촉 12개 파일 `87 passed, 1 pre-existing 3D FAILED` |

#### Phase 1 (`P1`): 범용·고수렴성 접촉 엔진 통합 & 가변 DOF 기반
| ID | 핵심 작업 내용 & 이론 지침 | 주요 대상 파일 | 정량적 성공·검증 기준 | PRD & 핵심 TDD Seam / 슬라이스 전략 |
|---|---|---|---|---|
| **`P1-3`** *(상향)* | **가변 DOF CSR 아키텍처 선행 도입 (Opus Q7-1 권고 반영)**: `node_dof_ptr` 및 Abaqus 표준 DOF 레이블(1–3 변위, 4–6 회전, 11 온도; 2D RP={1,2,6}) 도입. 활성화 패스로 연결 요소 합집합 번호 부여, 미지원 DOF `*BOUNDARY` 명시적 오류 처리. 2D RP `UR3` 복구 및 쉘 접촉 오프셋/MPC(`*COUPLING`, `*TIE`) 토대 구축. | [model.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/model.py), [constraint.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/constraint.py), [dynamic2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver2d/dynamic2d.py), [dynamic3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/dynamic3d.py) | ① 3D 솔리드 전용 모델 메모리 증가 0%, ② 2D RP 회전 `UR3` 하중/경계 회귀 통과, ③ 솔리드+RP 혼합 모델 PARDISO 해 정확도(가짜 대각 1 오염 0) | **[P1-3_variable_dof_csr.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/docs/prd/P1-3_variable_dof_csr.md)** (`Expand–Contract`, 초안 완료 · Seam `S1~S5` 합의 대기): `DofMap` 활성화(`S1`), 양 경로 BC/하중(`S2`), 2D `UR3`/`CM3` e2e(`S3`), `Equation`(`S4`), 필드 분리 수렴(`S5`) |
| **`P1-1`** | **2계층 Mortar 접촉 통합 & 3D 수렴/AL 계약 정비**: `FlatBVHTree3D`를 유일한 Broadphase로 승격(증분 단위 후보 superset 할당으로 PARDISO 기호분석 재사용 검토) + `sutherland_hodgman_clip_quad4_numba` 기반 공통 세그먼트 적분 커널($D, M, \tilde{g}$ + 회전·대미끄럼 일관 선형화). 집행 3종[(a) 연질측 기준 $k_n\approx 10\min(E/h)$ 자동 Penalty + 선택 CCD 필터, (b) ALM, (c) Dual Mortar LM+PDASS] 구축, `*CONTACT INTERFERENCE` ($g-(1-\hat{t})g_0$) 지원, `Nitsche` 주력 경로 정리. **아울러 [dynamic3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/dynamic3d.py#L1691) `_converged_by_correction`(`R_p_eff` vs `R_n_eff`)을 [convergence.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver/convergence.py)로 이식·통합하고 3D AL 단일루프/외부루프 계약(`test_augmented_lagrangian_now_wired_for_deformable_hard` 실패 해소) 및 `Model` `*TIE`/`*RIGID BODY`($u_s=D^{-1}Mu_m$) 연결 완료.** | [general_contact3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/contact/general_contact3d.py), [finite_sliding_mortar3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/constraint3d/finite_sliding_mortar3d.py), [nitsche_contact3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/constraint3d/nitsche_contact3d.py), [interaction.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/interaction.py), [dynamic3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/dynamic3d.py) | ① Puso–Laursen 비정합 Mortar 패치 테스트 기계 정밀도 통과, ② 강성비 $10^5$ / $g_0<0$ 초기 간섭 해석 단조 반력 + $\hat{t}=1$ 관통 0, ③ 회전 참조계 접촉 C8 FD 오차 `< 1e-6`, ④ 90° 강체 회전 시 $\tilde{g}, \lambda$ 불변 및 슬립 0, ⑤ `test_augmented_lagrangian_now_wired_for_deformable_hard` 포함 전 접촉 스위트 **0 FAILED** | `docs/prd/P1-1_mortar_contact_and_3d_convergence.md` *(작성 예정, `Vertical Slice`)*: 3D AL 수렴 Red→Green(`S1`), Mortar 클리핑 기하 커널(`S2`: Puso–Laursen+90° 회전불변), 3종 집행기 & $g_0<0$ 간섭(`S3`), `Model` `*TIE`/`*RIGID BODY` 응축(`S4`) |
| **`P1-2`** | **대미끄럼 3D/2D Coulomb 마찰 & Dual 기저 보강**: 완전 비대칭 일관 접선 + PARDISO LU(조건부 대칭 게이트 포함) + PDASS(Alart–Curnier / Hüeber–Stadler–Wohlmuth) + Grippo 비단조 Line Search($M=5$) + 증분 내 $\mu=0$ 예측자 + 부분 피복 요소 clip 영역 $D_e, M_e$ 재적분 + 2차 요소 Popp 기저 + 객관적 슬립 + 절점 압력 $p_j=\lambda_j/D_{jj}$ 보고. | [finite_sliding_mortar3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/constraint3d/finite_sliding_mortar3d.py), [general_contact3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/contact/general_contact3d.py), [dynamic3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/dynamic3d.py) | ① 2D/3D Ironing 대미끄럼 벤치마크 stick-slip 구간 2차 수렴(컷백 0), ② 부분 피복 및 2차 요소(C3D10M/C3D20) 접촉압력 진동 해소, ③ 14층 90° 폴딩 + 자기/플레이트 마찰 접촉 전 구간 수렴 | `docs/prd/P1-2_finite_sliding_friction.md` *(작성 예정, `Vertical Slice`)*: 비대칭 Coulomb 일관 접선 C8 FD(`S1`), PDASS+Grippo LS Ironing stick-slip(`S2`), 부분피복·Popp 2차 기저 압력 안정성(`S3`) |

#### Phase 2 (`P2`): 대변형 재료 계약(N6), `CPE4H` 규명, `*VISCO` & `RIKS`
| ID | 핵심 작업 내용 & 이론 지침 | 주요 대상 파일 | 정량적 성공·검증 기준 | PRD & 핵심 TDD Seam / 슬라이스 전략 |
|---|---|---|---|---|
| **`P2-1`** | **N6 재료 계약 A 단일화 & `CPE4H` 22° 원인 규명**: `update(F_new, F_old, state_old, dt, T_new, T_old) -> (S_pk2, C_mat, state_new, extras{dS_dT, Dpl_dot})` 계약 도입. `material_dispatch_2d` `F_dummy=I` 삭제, 평면응력/쉘 $\sigma_{33}=0$ Klinkel–Govindjee 중첩 Newton(반복마다 상태 $n$ 리셋), push-forward 단일화. `CPE4H` 14층 22° 실패 5단 판별(C8 FD → PARDISO `iparm(22/23)` inertia 분기 검사 → 모서리 Jacobian → `iparm(14)` → line search) 실행 후 분기 시 미소 불완전성/`*STATIC, STABILIZE`로 정리. | [numba_materials.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/material3d/numba_materials.py#L2127-L2132), [catalog.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/material/catalog.py), [plan_finite_strain_material_interface_20261018.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/plan_finite_strain_material_interface_20261018.md), [cpe4h_review_20261022.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/cpe4h_review_20261022.md) | ① 일축 신장 $\lambda=1.2$에서 2D vs 3D($F_{33}=1$) **비트 동등성** & Neo-Hookean/Hencky 닫힌해 오차 `< 1e-10`(기존 `-22%` 제거), ② 21개 전 재료 회전 참조계 C8 FD `< 1e-6`, ③ `CPE4H` 22° 실패 원인 보고서 및 90° 완주 조건 확립 | `docs/prd/P2-1_material_contract_a_cpe4h.md` *(작성 예정, `Expand–Contract`)*: 계약 A 2D/3D 비트동등 & 닫힌해(`S1`), 21재료 회전 C8 FD(`S2`), 평면응력 $\sigma_{33}=0$ 롤백(`S3`), `CPE4H` 22° 5단 진단(`S4`) |
| **`P2-2`** | **`*VISCO` (CETOL) & `*STATIC, RIKS` 호장법**: Simo 중점 Prony+WLF 연동 `CETOL` 오차 추정기($\Delta t\max\|\dot{\varepsilon}^v_i(t_{n+1})-\dot{\varepsilon}^v_i(t_n)\|_{eq}$) 및 $\Delta t_0$/컷백 구현. Batoz–Dhatt 2-solve 구면 호장법($\hat{q}=q_0-K_{fp}\bar{u}_0$, 접촉력은 $f_{\text{int}}$에만 포함, 허근 시 Ramm 선형 폴백, Feng 예측자 부호) + 손상/CDP 연화용 소산 기반 호장(Verhoosel et al.) 구현. | [step_plan.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/step_plan.py), [dynamic3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/dynamic3d.py), [dynamic2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver2d/dynamic2d.py), [viscoelastic_time_semantics_20261018.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/viscoelastic_time_semantics_20261018.md) | ① `*VISCO` Prony/WLF 완화 벤치마크 해석해 오차 `< 0.1%` 및 `CETOL` 민감도 수렴, ② Lee's Frame / Shallow Arch Snap-through & Snap-back 벤치마크 꺾임 구간 무컷백 통과 | `docs/prd/P2-2_visco_and_riks.md` *(작성 예정, `Vertical Slice`)*: `*VISCO` Prony/WLF 해석해 & `CETOL`(`S1`), `RIKS` Batoz–Dhatt Lee's Frame/Snap-back(`S2`), 접촉·소산 호장(`S3`) |

#### Phase 3 (`P3`): 비선형 재료·3D 접촉 통합 동해석
| ID | 핵심 작업 내용 & 이론 지침 | 주요 대상 파일 | 정량적 성공·검증 기준 | PRD & 핵심 TDD Seam / 슬라이스 전략 |
|---|---|---|---|---|
| **`P3-1`** | **HHT-α + 상시 에너지 감사 + EMCS/EDMC 플러그인**: HHT-α를 기본 적분기(`APPLICATION`: `TRANSIENT FIDELITY` / `MODERATE DISSIPATION` / `QUASI-STATIC` 자동전환 + HAFTOL)로 확립하고 증분별 ALLKE/ALLSE/ALLPD/ALLCD/ALLFD/ALLVD/ALLSD/ETOTAL 에너지 감사 상시 활성화. 기존 선형 고립 `EMCSSolver3D`를 대체하여 비선형 재료별 discrete-gradient 플러그인(초탄성 Gonzalez, 다승분해 소성 Armero/Meng-Laursen, 점탄성 Groß–Betsch) + Armero–Petőcz 접촉 및 충격 명시적 소산 $D_c \ge 0$ 통합. | [dynamic3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/dynamic3d.py#L275-L285), [emcs_dynamic3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/emcs_dynamic3d.py), [emcs_contact.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/emcs_contact.py) | ① 초탄성 텀블링/비선형 접촉 장시간 해석에서 EMCS 에너지 표류 `< 1e-10` & 각운동량 보존, ② 소산 재료(EDMC)에서 모든 이산 소산 $D_* \ge 0$, ③ `QUASI-STATIC` 자동전환 전후 $(u,v,a)$ 연속성 및 정적 기준해 일치 `< 1%` | `docs/prd/P3-1_unified_nonlinear_dynamics.md` *(작성 예정, `Vertical Slice`)*: `APPLICATION` 프리셋·에너지 감사 불변식(`S1`), 비선형 EMCS 텀블링 에너지/모멘텀 보존(`S2`), EDMC 비음 소산 & 충격 접촉(`S3`) |

#### Phase 4 (`P4`): 구조 요소(`MITC4+`/`MITC3+` 쉘, 보, 쉘-솔리드 전이)
| ID | 핵심 작업 내용 & 이론 지침 | 주요 대상 파일 | 정량적 성공·검증 기준 | PRD & 핵심 TDD Seam / 슬라이스 전략 |
|---|---|---|---|---|
| **`P4-1`** | **TL `MITC4+` / `MITC3+` 쉘 & `*SHELL TO SOLID COUPLING`**: `P1-3` 가변 DOF 위에서 원전 TL degenerated-continuum 형식(Ko–Lee–Bathe 2017; Lee–Lee–Bathe 2014; Jeon et al. 2015)으로 구현(CR 래핑 금지). 쿼터니언 + Rodrigues $\exp([\Delta\theta]_\times)$ + 2차 회전항 + 반변 기저 $g^i\cdot e_j$ + 회전 전용 3차 버블 + 꺾임/교차/RP 접합부 한정 Hughes–Brezzi 드릴링. 분포 커플링 MPC 소거(`u=Tu_{red}+g`)로 `*SHELL TO SOLID COUPLING` 및 `S4/S4R/S3/S3R` 키워드 활성화. | [dynamic_shell.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver_shell/dynamic_shell.py), [element_catalog.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/element_catalog.py), [keyword_registry.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/io/keyword_registry.py) | ① 6 RBM = 0 & 가짜 모드 = 0, ② MacNeal–Harder (Twisted beam, Scordelis–Lo, Pinched cylinder, Hemisphere) `< 1%` 오차(`MITC3+` 84% 재발 0), ③ Sze–Liu–Lo 대변형(Slit annular plate, Pull-out cylinder) & Roll-up ($M=2\pi EI/L$) + 회전 참조계 C8 FD `< 1e-6`, ④ 절점 순열 불변성 | `docs/prd/P4-1_tl_mitc_shells.md` *(작성 예정, `Vertical Slice`)*: Rank/RBM/순열 불변성 & 패치(`S1`), MacNeal–Harder 선형 4종(`S2`), Sze–Liu–Lo/Roll-up 대변형 & C8 FD(`S3`), Shell–Solid MPC 결합(`S4`) |

#### Phase 5 (`P5`): 열전달 & 열-구조 완전 연성
| ID | 핵심 작업 내용 & 이론 지침 | 주요 대상 파일 | 정량적 성공·검증 기준 | PRD & 핵심 TDD Seam / 슬라이스 전략 |
|---|---|---|---|---|
| **`P5-1`** | **T0/T1 `*HEAT TRANSFER` & 순차 열응력**: `DC2D4/DC3D8` 열요소 + Backward Euler($\theta=1$) + Lumped/HRZ 용량행렬 + `*RADIATE` ($4\epsilon\sigma T_a^3$) + `*LATENT HEAT` 엔탈피 secant 구현. AR 33 고종횡비 비-M-행렬 언더슈트 진단·가드 포함. `Model._refuse_unwired_temperature()` 해제하여 `*TEMPERATURE` + `*EXPANSION` (Abaqus secant $\varepsilon^{th}$ + 대변형 $F=F_m F_\theta$) 순차 연성(T1) 완성. | [model.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/model.py#L1047-L1060), [keyword_registry.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/io/keyword_registry.py), 신규 `dispsolver/thermal/` | ① 1D/2D 정상·일시 열전도·대류·복사·스테판 상변화 해석해 오차 `< 0.5%`, ② 급냉 열충격에서 스퓨리어스 진동(CN 오실레이션) 0건, ③ 바이메탈/다층 14층 온도 하중 열응력 Abaqus/이론해 일치 `< 0.5%` | `docs/prd/P5-1_heat_transfer_and_sequential_stress.md` *(작성 예정, `Vertical Slice`)*: 정상/일시 열전도·복사·스테판 해석해(`S1`), 급냉 무진동 & AR 언더슈트 진단(`S2`), T1 순차 `*EXPANSION` 바이메탈(`S3`) |
| **`P5-2`** | **T2/T3 `*COUPLED TEMPERATURE-DISPLACEMENT`**: `SEPARATED`(단열 분할) → `MONOLITHIC`(`K_uu, K_uT, K_Tu, K_TT` 완전 비대칭 블록) 단계 구축. 소성 발열($\beta=0.9$), 마찰 발열($\eta=1, f=0.5$), `*GAP CONDUCTANCE` $q_c=h(g, p_j)(T_m-T_s)$ ($p_j=\lambda_j/D_{jj}$ 사용)의 일관 연성 접선 + 블록 대각 스케일링 + field별 열유속/변위 수렴 판정. | [dynamic3d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver3d/dynamic3d.py), [dynamic2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver2d/dynamic2d.py), 신규 `dispsolver/thermal/` | ① 접촉 간극 개폐 수반 열-구조 벤치마크 `MONOLITHIC` 2차 수렴, ② 연성 블록($K_{uT}, K_{Tu}$) C8 FD 오차 `< 1e-6`, ③ 마찰 발열/소성 발열 에너지 보존 오차 `< 1e-4` | `docs/prd/P5-2_coupled_temp_displacement.md` *(작성 예정, `Vertical Slice`)*: `SEPARATED` 단열 소성/마찰 발열 에너지 수지(`S1`), `MONOLITHIC` 블록 C8 FD `< 1e-6`(`S2`), `*GAP CONDUCTANCE` 간극 개폐 수렴(`S3`) |

#### 병행 트랙: `.inp` 코퍼스 & 릴리즈 문서 위생 (`Corpus Hygiene`)
- `phase2_methodology` 나머지 24개 (`#07–#30`) 완성 및 [baseline.json](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/tests/inp_corpus/baseline.json)의 `clean` 비율(`84/1895`) 단계적 상향(`unresolved-ref 103`, `bad-input 54` 우선 해소).
- 각 Phase 완료 시 노후화된 `release_notes_*.md` (`element`, `material`, `solver`, `contact`, `constraint`, `keyword`) 및 `dev_log/area_analysis_*.md` 동기화(`release-docs` 스킬 준수).

---

## 5. 누적 변경·수정·평가 이력 로그

| 일자 | 구분 | 변경 / 평가 / 의사결정 내용 | 근거·산출물 링크 |
|---|---|---|---|
| **2026-12-13** | **기준선 감사** | 프로젝트 6대 핵심 축(선형 정적, 비선형 구조, 비선형 동해석, 비선형 재료, 고수렴 접촉 비선형, 열전달·열-구조 연성) 재정립 및 `HEAD (039c8e4)` 전수 감사 수행. 테스트 **373 passed, 1 FAILED**(`test_uzawa_augmented_lagrangian_contraction` `6.212242e-06` 정체), 키워드 78 정규(88 엔트리), 코퍼스 1,895 덱(`clean 84`), JIT 334 커널 중 156 미커버(Numba `0.63.1` vs `0.67.0`), 8대 코드-문서 괴리 확정. | [baseline.json](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/tests/inp_corpus/baseline.json), [test_dual_mortar_2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/tests/test_dual_mortar_2d.py#L270-L330), [dynamic2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver2d/dynamic2d.py#L789-L826) |
| **2026-12-13** | **거버넌스** | `GEMINI.md`에 `MASTER_PLAN.md` 기반 누적 진행·평가·변경 관리 절대 규칙 추가(`+12/-0` lines) 및 본 단일 진실 원천 문서 최초 제정. | [GEMINI.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GEMINI.md), `MASTER_PLAN.md` (본 문서) |
| **2026-12-13** | **이론 자문 (Opus)** | Claude Code CLI (`claude -p --model opus --tools ""`)로 Q1–Q8 이론 자문 수행 및 코드베이스 실측 교차 검증. 주요 반영: ① 접촉 이산화-집행 분리 2계층(Mortar 커널 + Penalty/ALM/Dual PDASS, Nitsche/IPC 주력 배제), ② 완전 비대칭 LU 마찰 + 비단조 LS + 무마찰 예측자 + 부분피복/Popp/절점압력 $p_j$, ③ Field R&C + 절점 국소 정규화 $s_i$ AND 결합 + 변위 단독 금지, ④ 재료 계약 A & Q1P0 유지 + 22° 5단 판별, ⑤ HHT-α 기본 + 상시 에너지 감사 + EMCS/EDMC 플러그인, ⑥ CETOL + Batoz–Dhatt/소산 호장 Riks, ⑦ **가변 DOF CSR(`node_dof_ptr`)을 P4에서 P1(`P1-3`)로 상향 병행**, ⑧ Backward Euler + HRZ + T0→T3 연성 로드맵. (`[코드 확인 필요]`/`[원문 재확인]` 항목은 각 작업 착수 시 확정) | [opus_masterplan_theory_prompt_20261213.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/opus_masterplan_theory_prompt_20261213.md), [opus_masterplan_theory_response_20261213.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/opus_masterplan_theory_response_20261213.md) |
| **2026-12-13** | **교차 자문 보류 (Carbon) & P0 설계 확정** | Carbon (`google/gemini-4-carbon`) 교차 자문 질의서(`Q-C1 ~ Q-C5`) 작성 완료했으나, OpenCode CLI 실행 시 Google AI Studio Free Tier 할당량 `limit: 0` 오류(`1h32m` 대기) 발생 → 사용자 합의 하에 프롬프트만 보존해 보류. 대신 직접 프로브로 ① Uzawa `6.212e-6` 실측 원인(`r_tol=0.05` 조기 수락 + `iter=1` 내부/외부 `update_augmented_multipliers` 이중 호출로 $\omega_{\text{eff}}=2.0$, 수축률 `-0.87389` 부호 진동) 확정, ② 좌표 회전 불변 절점 유클리드 국소 정규화 $s_n$ 채택, ③ `*TIE`/`*RIGID BODY` `Model` 연결은 과도기 페널티 브리지 코드 낭비 방지를 위해 `P1-1`/`P1-3`으로 이관 확정. | [carbon_masterplan_review_prompt_20261213.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dev_log/carbon_masterplan_review_prompt_20261213.md), [test_dual_mortar_2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/tests/test_dual_mortar_2d.py#L270-L330) |
| **2026-12-13** | **`P0-1` & `P0-2` 구현·검증 완료** | `element_catalog.py:313` `and not desc.is_hybrid` 가드 추가, 공용 [convergence.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver/convergence.py) 및 `scatter_f_node_mag_2d` 구축, `DynamicSolver2D` 레거시 `0.05`/`du_norm` 단독 수락 제거 및 `STRICT`+국소 $s_n$+사후 `u_next` 잔차 검증+`SolutionControl`+SDI 게이트+cutback 롤백 적용, `ContactCatalog` 9/9 `capture_state/restore_state`+`verify_state_contract()` 일괄 구현. 검증: Batch A `63 passed`, Batch C `101 passed`, Batch B `87 passed, 1 pre-existing 3D FAILED` (`test_uzawa_augmented_lagrangian_contraction` **PASS 복구**; 기존 3D `test_augmented_lagrangian_now_wired_for_deformable_hard` 실패는 `dynamic3d.py:1691` `R_p_eff` 결함으로 `P1-1`에 공식 편입). `warmup --status`: `discovered 335 / uncovered 157`. | [convergence.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver/convergence.py), [contact_catalog.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/contact_catalog.py), [dynamic2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver2d/dynamic2d.py), [test_p0_convergence_and_state.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/tests/test_p0_convergence_and_state.py) |
| **2026-12-13** | **개발방법론 거버넌스 (`PRD + Seam + TDD`)** | 현행 마스터플랜 감사에서 PRD+TDD 실행 규칙 공백 확인(기존 `P0`는 Test-After 완료) → `§4.0` **PRD + Deep-Module Seam + Vertical-Slice TDD 4-Gate** 수명주기(광범위 리팩터 `Expand–Contract` 예외, FEA 4대 독립 오라클, 2축 `code-review` + Anti-Mocking 2차 검증)를 `MASTER_PLAN.md` 및 `GEMINI.md` 의무 규칙으로 편입. 영구 PRD 디렉터리 `docs/prd/` 및 표준 템플릿 `_TEMPLATE_PRD.md`, 도메인 어휘집 `GLOSSARY.md` 초판, 첫 정식 PRD 초안 **`P1-3` (가변 DOF CSR, `S1~S5` Seam 합의 대기)** 작성. | [MASTER_PLAN.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/MASTER_PLAN.md), [GEMINI.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GEMINI.md), [_TEMPLATE_PRD.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/docs/prd/_TEMPLATE_PRD.md), [GLOSSARY.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GLOSSARY.md), [P1-3_variable_dof_csr.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/docs/prd/P1-3_variable_dof_csr.md) |
