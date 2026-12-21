# 작업 기록 (dev_log)

설계, 조사, 시험 결과 문서 297개입니다. 아래 제목은 각 문서의 첫 제목을 그대로 옮긴 것이며, 본문까지 모두 읽고 요약한 것은 아닙니다. 날짜는 파일 이름의 날짜입니다.

같은 주제의 문서가 여러 개면 날짜가 늦은 것을 먼저 보세요. 현재 상태의 기준은 [`../MASTER_PLAN.md`](../MASTER_PLAN.md)와 [`../AGENTS.md`](../AGENTS.md)입니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 영역별 분석(살아 있는 문서) (4개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-09-19 | [`area_analysis_solver_20260919.md`](area_analysis_solver_20260919.md) | 영역별 분석: Solver (living doc, 초판 2026-09-19) |
| 2026-09-19 | [`area_analysis_material_20260919.md`](area_analysis_material_20260919.md) | 🔬 WHT_DispFoldSolver: Material Domain Deep Analysis (Living Document) |
| 2026-09-19 | [`area_analysis_element_20260919.md`](area_analysis_element_20260919.md) | 영역별 분석: Element (living doc, 초판 2026-09-19) |
| 2026-09-19 | [`area_analysis_constraint_20260919.md`](area_analysis_constraint_20260919.md) | 영역별 분석: Constraint (living doc, 초판 2026-09-19) |

## 인수인계와 날짜별 기록 (38개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-10-22 | [`research_log_20261022.md`](research_log_20261022.md) | 2026-10-22 연구 개발 일지 (Research & Development Log) |
| 2026-10-19 | [`handoff_20261019.md`](handoff_20261019.md) | 📋 Session Handoff Report (2026-10-19) |
| 2026-10-18 | [`handoff_p7_20261018.md`](handoff_p7_20261018.md) | Hand-off: feat/p7-restart-orientation (AGENTS.md §3.2 형식) |
| 2026-10-11 | [`walkthrough_hourglass_and_distortion_control_20261011.md`](walkthrough_hourglass_and_distortion_control_20261011.md) | 2D/3D Solid Elements Hourglass Control & Universal Distortion Control Integration Walkthrough |
| 2026-10-11 | [`walkthrough_ex12_hinge_reactions_and_unification_20261011.md`](walkthrough_ex12_hinge_reactions_and_unification_20261011.md) | (Walkthrough) ex12 정본 통합 및 힌지 반력/모멘트 정밀도 검증 결과 |
| 2026-10-11 | [`handoff_section_controls_findings_20261011.md`](handoff_section_controls_findings_20261011.md) | Hand-off: findings from the stopped section-controls agent (2026-10-11) |
| 2026-10-04 | [`session_20261004_handoff.md`](session_20261004_handoff.md) | Session Handoff Document (2026-10-04) |
| 2026-09-13 | [`walkthrough_literature_verification_audit_20260913.md`](walkthrough_literature_verification_audit_20260913.md) | Walkthrough - 3D Solid Elements Literature Fact-Checking Audit & Verification |
| 2026-09-13 | [`walkthrough_element_genealogy_and_literature_20260913.md`](walkthrough_element_genealogy_and_literature_20260913.md) | Walkthrough: 3D Solid Elements Literature, Developer Genealogies & Benchmark Database |
| 2026-09-12 | [`walkthrough_cae_constraints_and_branching_20260912.md`](walkthrough_cae_constraints_and_branching_20260912.md) | Commercial CAE Architecture Walkthrough: Constraints, Loads, and Multi-Step Branching Engine |
| 2026-09-12 | [`walkthrough_3d_element_renovation_20260912.md`](walkthrough_3d_element_renovation_20260912.md) | 3D Element Library & Fastpath Solver Kernel Renovation — Walkthrough |
| 2026-09-12 | [`walkthrough_3d_element_benchmark_and_verification_20260912.md`](walkthrough_3d_element_benchmark_and_verification_20260912.md) | 3D 요소 구현 (C3D8R, C3D4_ANP) 및 11종 솔리드 요소 벤치마크 완료 보고서 |
| 2026-09-12 | [`walkthrough_20260912.md`](walkthrough_20260912.md) | 🌟 3D 다층 박판 180° 완전 폴딩 및 Abaqus 왜곡 제어(SectionControls) 완결 보고서 |
| 2026-09-09 | [`handoff_20260909_3d_fem_numba.md`](handoff_20260909_3d_fem_numba.md) | Handoff Document: 3D Solid Finite Element Solver & Production Numba JIT Suite |
| 2026-09-08 | [`handoff_numba_sign_bug_and_nodeid_overflow_20260908.md`](handoff_numba_sign_bug_and_nodeid_overflow_20260908.md) | Handoff addendum (2026-09-08) — SRI sign bug, node-id overflow, CPE4I/CPE4H Numba |
| 2026-09-08 | [`handoff_20260908_f4_f5_f6_nlgeom.md`](handoff_20260908_f4_f5_f6_nlgeom.md) | Handoff — 2026-09-08 session (F4/F5/F6 fixes, CPE4, NLGEOM) |
| 2026-09-07 | [`handoff_element_ul_numba_20260907.md`](handoff_element_ul_numba_20260907.md) | Handoff — element formulation, UL, Numba, and the ~21% fold wall (2026-09-07) |
| 2026-09-06 | [`handoff_tie_state_propagation_fix_20260906.md`](handoff_tie_state_propagation_fix_20260906.md) | 🤝 Handoff Document: Surface Tie Detachment & Rotation DOF Drift Fix (2026-09-06) |
| 2026-08-30 | [`handoff_plan_implementation_20260830.md`](handoff_plan_implementation_20260830.md) | Handoff — Abaqus 초월 계획·구현 점검용 (ex13 transient solver + 요소 모델) |
| 2026-07-30 | [`session_20260730_reduced_integration_failure.md`](session_20260730_reduced_integration_failure.md) | Session 2026-07-30 (continued): Reduced-Integration+Hourglass Failure Diagnosis |
| 2026-07-30 | [`session_20260730_handoff.md`](session_20260730_handoff.md) | Session Handoff Document (2026-07-30) |
| 2026-07-29 | [`walkthrough_phase1_phase2_20260729.md`](walkthrough_phase1_phase2_20260729.md) | Walkthrough — Two-Phase Optimization (Phase 1: Solver Acceleration & Phase 2: Numba Backend) |
| 2026-07-29 | [`walkthrough_numba_vs_jax_20260729.md`](walkthrough_numba_vs_jax_20260729.md) | Walkthrough — Numba Element Expansion & Numba vs JAX Speed Comparison |
| 2026-07-29 | [`session_20260729_handoff.md`](session_20260729_handoff.md) | Session Handoff — 2026-07-29 |
| 2026-07-29 | [`discussion_log_20260729.md`](discussion_log_20260729.md) | Discussion & Development Log — 2026-07-29 |
| 2026-07-28 | [`session_20260728_handoff.md`](session_20260728_handoff.md) | Session Handoff — 2026-07-28 |
| 2026-07-26 | [`correctness_pass_20260726.md`](correctness_pass_20260726.md) | Correctness-first backlog pass — 2026-07-26 |
| 2026-07-26 | [`checkpoint_fold_90deg_baseline_20260726.md`](checkpoint_fold_90deg_baseline_20260726.md) | Checkpoint: validated 90deg/side U-shape fold baseline (2026-07-26) |
| 2026-07-25 | [`walkthrough_20260725.md`](walkthrough_20260725.md) | Walkthrough: 디스플레이 90° 폴딩 수치해석 38° 벽 완전 돌파 및 100% 완주 성공 (2026-07-25) |
| 2026-07-25 | [`task_20260725.md`](task_20260725.md) | WHT_DispFoldSolver Task Log — 2026-07-25 |
| 2026-07-24 | [`task_20260724.md`](task_20260724.md) | WHT_DispFoldSolver Task Log — 2026-07-24 |
| 2026-06-26 | [`walkthrough_20260626.md`](walkthrough_20260626.md) | Walkthrough: ex03 디스플레이 폴딩 수렴성 개선 — 요소 기술·일관 접선·대변형 점탄성 (2026-06-26) |
| 2026-06-25 | [`walkthrough_20260625.md`](walkthrough_20260625.md) | Walkthrough: `*RIGID BODY` 키워드 지원 — Abaqus `.inp` 파이프라인 확장 (2026-06-25) |
| 2026-06-24 | [`walkthrough_20260624.md`](walkthrough_20260624.md) | Walkthrough: 수치 강건화 · 멀티코어 · 하이브리드 점탄성 · 시간의존 하중 (2026-06-24) |
| 2026-06-23 | [`walkthrough_20260623.md`](walkthrough_20260623.md) | Walkthrough: 구현 코드 검사, 수렴성 개선 및 Hybrid 요소 이식 (2026-06-23) |
| 2026-06-23 | [`task_20260623.md`](task_20260623.md) | TODO Checklist: Contact & Multilayer Display Folding |
| 2026-06-22 | [`walkthrough_20260622.md`](walkthrough_20260622.md) | VTKHDF Exporter 구현 요약 |
| 2026-06-21 | [`walkthrough_20260621.md`](walkthrough_20260621.md) | (제목 없음) |

## 요구사항(PRD) (5개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-10-18 | [`prd_restart_20261018.md`](prd_restart_20261018.md) | PRD: `*RESTART` (재시작 쓰기/읽기) |
| 2026-10-18 | [`prd_orientation_20261018.md`](prd_orientation_20261018.md) | PRD: `*ORIENTATION` 연결 (3D 직교이방성 + 재료 방향) |
| 2026-10-18 | [`prd_initial_stress_20261018.md`](prd_initial_stress_20261018.md) | PRD: `*INITIAL CONDITIONS, TYPE=STRESS` 실행 연결 |
| 2026-10-18 | [`prd_2d_material_wiring_20261018.md`](prd_2d_material_wiring_20261018.md) | PRD: 2D 요소가 재료 모델을 실제로 따르게 하기 + 프레임워크 재료 전달 |
| 2026-10-18 | [`PRD_unified_disp_fold_2d3d_20261018.md`](PRD_unified_disp_fold_2d3d_20261018.md) | 📄 PRD: Unified 2D/3D Display Folding Solver Framework (`example_disp_fold`) |

## 접촉 (42개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-10-18 | [`lessons_3d_folding_convergence_and_contact_20261018.md`](lessons_3d_folding_convergence_and_contact_20261018.md) | 3D 다층 디스플레이 180° 대변형 폴딩 수렴성 가속 및 접촉 역학 교훈 (2026-10-18) |
| 2026-10-04 | [`plan_deck06_contact_fix_20261004.md`](plan_deck06_contact_fix_20261004.md) | Deck #06 접촉/솔버 수정 계획 (2026-10-04) |
| 2026-10-04 | [`lessons_learned_contact_harmonization_20261004.md`](lessons_learned_contact_harmonization_20261004.md) | Deck #06 비선형 접촉 해석 조화 및 수치해석 교훈 (2026-10-04) |
| 2026-10-04 | [`deck06_corrections_20261004.md`](deck06_corrections_20261004.md) | Deck #06 정정 요약 (2026-10-04) |
| 2026-10-04 | [`benchmark_06_mortar_fix_20261004.md`](benchmark_06_mortar_fix_20261004.md) | Phase 2 Methodology Benchmark #06: 3D Bolt Preload Gasket Flange Dual Mortar Convergence Resolution |
| 2026-10-02 | [`punch_indentation_plastic_2d_completion_20261002.md`](punch_indentation_plastic_2d_completion_20261002.md) | 🎯 Phase 2 Methodology Benchmark #03 완주 및 무결성 검증 보고서 |
| 2026-10-01 | [`hertz_roller_contact_stabilization_20261001.md`](hertz_roller_contact_stabilization_20261001.md) | Hertz 롤러 접촉 벤치마크 안정화 보고서 (2026-10-01) |
| 2026-09-20 | [`contact_bc_speedup_20260920.md`](contact_bc_speedup_20260920.md) | Contact 속도: `apply_boundary_conditions` LIL→COO (2026-09-20) |
| 2026-09-19 | [`contact_team_c_comprehensive_research_and_roadmap_20260919.md`](contact_team_c_comprehensive_research_and_roadmap_20260919.md) | 🎭 lucy-orcha Team C: Contact Mechanics Comprehensive Research & Master Roadmap (2026-09-19) |
| 2026-09-19 | [`contact_mechanics_hardening_and_dual_mortar_20260919.md`](contact_mechanics_hardening_and_dual_mortar_20260919.md) | 🚀 Contact Mechanics Hardening, Numba JIT & Dual-Mortar S2S Verification Log |
| 2026-09-19 | [`abaqus_s2s_vs_dual_mortar_analysis_20260919.md`](abaqus_s2s_vs_dual_mortar_analysis_20260919.md) | 🔬 Abaqus Surface-to-Surface vs Dual Mortar & 접촉 알고리즘 심층 분석 및 로드맵 |
| 2026-09-18 | [`contact_stabilization_abaqus_parity_20260918.md`](contact_stabilization_abaqus_parity_20260918.md) | Abaqus-Parity Contact Stabilization & Property Sub-Methods System Design |
| 2026-09-18 | [`contact_autonomous_self_tuning_guide_20260918.md`](contact_autonomous_self_tuning_guide_20260918.md) | Autonomous In-Situ Contact Auto-Tuner & Parameter Recommendation Architecture |
| 2026-09-18 | [`contact_abaqus_general_api_20260918.md`](contact_abaqus_general_api_20260918.md) | Abaqus Python API Parity for Contact General & Part Exterior Self-Contact |
| 2026-09-18 | [`adaptive_soft_contact_design_20260918.md`](adaptive_soft_contact_design_20260918.md) | Adaptive Soft Contact & Power-Law Stiffness Auto-Tuning System Design |
| 2026-09-17 | [`contact_team_b_implementation_plan_20260917.md`](contact_team_b_implementation_plan_20260917.md) | Contact Team B Implementation Plan: EMCS Conserving Contact & PDASS (2026-09-17) |
| 2026-09-17 | [`contact_team_a_implementation_plan_20260917.md`](contact_team_a_implementation_plan_20260917.md) | Team A Detailed Implementation Plan: Dual Mortar & Nitsche Contact (2026-09-17) |
| 2026-09-17 | [`commercial_grade_contact_and_dual_mortar_master_plan_20260917.md`](commercial_grade_contact_and_dual_mortar_master_plan_20260917.md) | Commercial-Grade Contact Mechanics & Dual Mortar Master Plan (2026-09-17) |
| 2026-09-16 | [`contact_surface_to_surface_implementation_20260916.md`](contact_surface_to_surface_implementation_20260916.md) | Surface-to-surface (dual-mortar) contact -- Stage A implementation (2026-09-16) |
| 2026-09-16 | [`contact_friction_precise_design_20260916.md`](contact_friction_precise_design_20260916.md) | Precise design: penalty-regularized Coulomb friction for 3D contact (2026-09-16) |
| 2026-09-16 | [`contact_friction_implementation_20260916.md`](contact_friction_implementation_20260916.md) | Penalty-regularized Coulomb friction -- Stage 1 implementation (2026-09-16) |
| 2026-09-16 | [`contact_deformable_soft_nonlinear_20260916.md`](contact_deformable_soft_nonlinear_20260916.md) | Deformable-vs-deformable: nonlinear penalty / soft laws / AL wiring (2026-09-16) |
| 2026-09-15 | [`contact_surface_to_surface_precise_design_20260915.md`](contact_surface_to_surface_precise_design_20260915.md) | Precise design pass: true surface-to-surface (segment-to-segment) 3D contact discretization (2026-09-15) |
| 2026-09-15 | [`contact_stabilization_precise_design_20260915.md`](contact_stabilization_precise_design_20260915.md) | Precise design: contact active-set CHATTERING stabilization (2026-09-15) |
| 2026-09-15 | [`contact_pdass_precise_design_20260915.md`](contact_pdass_precise_design_20260915.md) | Precise PDASS / semi-smooth Newton design for 3D contact (2026-09-15) |
| 2026-09-15 | [`contact_dual_mortar_precise_design_20260915.md`](contact_dual_mortar_precise_design_20260915.md) | Precise design pass: Dual Mortar shape functions for 3D contact (2026-09-15) |
| 2026-09-15 | [`contact_development_report_20260915.md`](contact_development_report_20260915.md) | 3D Contact 개발 보고서 (2026-09-13 ~ 2026-09-15) |
| 2026-09-15 | [`contact_beyond_abaqus_research_20260915.md`](contact_beyond_abaqus_research_20260915.md) | Contact beyond Abaqus: is semi-smooth Newton / Nitsche worth adopting now for deformable-vs-deformable contact |
| 2026-09-15 | [`contact_abaqus_grade_design_20260915.md`](contact_abaqus_grade_design_20260915.md) | Contact: hardened penalty + soft contact — Abaqus-support-grade design (2026-09-15) |
| 2026-09-13 | [`hertz_contact_benchmark_20260913.md`](hertz_contact_benchmark_20260913.md) | Hertz contact benchmark vs Phase 1 contact — findings (2026-09-13) |
| 2026-09-13 | [`3d_contact_implementation_design_20260913.md`](3d_contact_implementation_design_20260913.md) | 3D Contact Implementation — Design (deferred, no timeline) |
| 2026-08-30 | [`phase2_plan_s2s_contact_stabilization_20260830.md`](phase2_plan_s2s_contact_stabilization_20260830.md) | Phase2 Plan — S2S Contact, Numba/GPU, AMG, EAS-7 (deferred) |
| 2026-07-29 | [`plan_s2s_contact_stabilization_REVIEWED_20260729_0314.md`](plan_s2s_contact_stabilization_REVIEWED_20260729_0314.md) | PLAN (reviewed + enhanced) — Surface-to-Surface penalty contact & contact stabilization |
| - | [`deep_research/contact_stabilization_fem/phase6_report/report.md`](deep_research/contact_stabilization_fem/phase6_report/report.md) | Contact Stabilization in Implicit FEM — Deep Research Report |
| - | [`deep_research/contact_stabilization_fem/phase5_synthesis/synthesis.md`](deep_research/contact_stabilization_fem/phase5_synthesis/synthesis.md) | Phase 5: Synthesis — 교차 분석 및 격차(Gap) 분석 |
| - | [`deep_research/contact_stabilization_fem/phase5_synthesis/gaps.md`](deep_research/contact_stabilization_fem/phase5_synthesis/gaps.md) | Phase 5: Gaps Analysis |
| - | [`deep_research/contact_stabilization_fem/phase4_code/code_repos.md`](deep_research/contact_stabilization_fem/phase4_code/code_repos.md) | Phase 4: Code & Tools — 오픈소스 생태계 조사 |
| - | [`deep_research/contact_stabilization_fem/phase3_deep_dive/selection.md`](deep_research/contact_stabilization_fem/phase3_deep_dive/selection.md) | Phase 3 Selection — 8개 심층 독해 대상 논문 |
| - | [`deep_research/contact_stabilization_fem/phase3_deep_dive/deep_dive.md`](deep_research/contact_stabilization_fem/phase3_deep_dive/deep_dive.md) | Phase 3: Deep Dive — 8개 핵심 논문 상세 노트 |
| - | [`deep_research/contact_stabilization_fem/phase2_survey/survey.md`](deep_research/contact_stabilization_fem/phase2_survey/survey.md) | Phase 2: Survey — 광역 문헌 지형 (35–55 논문 분류) |
| - | [`deep_research/contact_stabilization_fem/phase1_frontier/frontier.md`](deep_research/contact_stabilization_fem/phase1_frontier/frontier.md) | Phase 1: Frontier — 접촉 안정화 FEM 최신 트렌드 (2023–2025) |
| - | [`contact_review.md`](contact_review.md) | Self-Contact Penalty Smoothing — Review |

## 타이, RBE2, 강체 (9개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-10-18 | [`rp_ur3_2d_verification_20261018.md`](rp_ur3_2d_verification_20261018.md) | 2D Reference Node (RP) UR3 Rotation BC & RigidBody Solver Verification Report |
| 2026-09-13 | [`surface_tie_unified_abaqus_parity_20260913.md`](surface_tie_unified_abaqus_parity_20260913.md) | (Tech Note) Abaqus Scripting Interface 호환 2D/3D 단일 통합 SurfaceTie API 구축 |
| 2026-09-06 | [`rbe2_tie_fundamental_lessons_20260906.md`](rbe2_tie_fundamental_lessons_20260906.md) | RBE2 & Surface Tie Implementation Lessons & Principles (2026-09-06) |
| 2026-07-25 | [`rigid_plate_and_convergence_20260725.md`](rigid_plate_and_convergence_20260725.md) | Work Log: Rigid Plate System & Solver Convergence Optimization |
| 2026-07-25 | [`rbe2_mpc_theory_and_implementation_plan_20260725.md`](rbe2_mpc_theory_and_implementation_plan_20260725.md) | 📚 RBE2 / MPC 강체 구동 유한요소 해석의 이론적 근거 및 고도화 계획서 |
| - | [`rbe2_prescribed_rotation_drive.md`](rbe2_prescribed_rotation_drive.md) | RBE2 U-bend Folding: Prescribed-Rotation Drive (2026-07-01) |
| - | [`rbe2_element_refactoring_report.md`](rbe2_element_refactoring_report.md) | RBE2 Element Refactoring — 종합 보고서 |
| - | [`rbe2_element_refactoring.md`](rbe2_element_refactoring.md) | RBE2 Element Refactoring — Implementation Log |
| - | [`rbe2_condensation_review.md`](rbe2_condensation_review.md) | RBE2 Saddle-Point → Master-Slave Condensation — Review |

## 폴딩 모델과 예제 (38개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-10-24 | [`report_14layer_parity_and_2d_3d_equivalence_conditions_20261024.md`](report_14layer_parity_and_2d_3d_equivalence_conditions_20261024.md) | 14개 적층 디스플레이 2D-3D-FrontISTR 동등성(Parity) 최종 보고서 및 2D-3D 결과 일치 필수 조건 정립 |
| 2026-10-24 | [`report_14layer_90deg_conforming_refinement_benchmark_20261024.md`](report_14layer_90deg_conforming_refinement_benchmark_20261024.md) | 14층 폴더블 디스플레이 90°(180° 접힘) 티어드롭 벤치마크 및 Conforming 메쉬 세분화·순수 평면변형률 비교 검증 보고서 |
| 2026-10-20 | [`fistr_14layer_conforming_teardrop_report_20261020.md`](fistr_14layer_conforming_teardrop_report_20261020.md) | FrontISTR 14층 적합 하이브리드 (362 + 361UP) 180° 티어드롭 접힘 해석 보고서 |
| 2026-10-20 | [`benchmark_14layer_wht_vs_fistr_ny1_vs_ny2_20261020.md`](benchmark_14layer_wht_vs_fistr_ny1_vs_ny2_20261020.md) | 14-Layer Foldable Display 180° Teardrop Folding Benchmark |
| 2026-10-18 | [`plan_unified_disp_fold_2d3d_architecture_20261018.md`](plan_unified_disp_fold_2d3d_architecture_20261018.md) | (Architecture & Implementation Plan) 통합 2D/3D 다층 디스플레이 티어드롭 폴딩 프레임워크 (`example_disp_fold/`) - 확장 확정안 |
| 2026-10-18 | [`dispfold_parity_p4_20261018.md`](dispfold_parity_p4_20261018.md) | Package P4: Framework Parity & Multi-Stage Folding Verification Report |
| 2026-10-18 | [`abaqus_feature_gap_dispfold_20261018.md`](abaqus_feature_gap_dispfold_20261018.md) | example_disp_fold 대비 Abaqus 미구현 기능 목록 (구현 용이도 순) |
| 2026-10-11 | [`report_psa_modulus_theory_vs_fea_verification_20261011.md`](report_psa_modulus_theory_vs_fea_verification_20261011.md) | (수치역학 검증 보고서) PSA 탄성계수/전단탄성률 조정에 따른 이론치 수렴성 및 정확도 검증 보고서 |
| 2026-10-11 | [`plan_theoretical_mechanics_validation_20261011.md`](plan_theoretical_mechanics_validation_20261011.md) | (Implementation Plan) 이론적 물성·두께·깊이 기반 하중 및 모멘트 정합성 검증 계획서 |
| 2026-10-11 | [`plan_resolving_moment_discrepancy_20261011.md`](plan_resolving_moment_discrepancy_20261011.md) | (Implementation Plan) 피벗 모멘트 2.67배 차이의 수치역학적 실체 규명 및 물리 검증 계획서 |
| 2026-10-11 | [`plan_propagate_ex12_to_ex13_20261011.md`](plan_propagate_ex12_to_ex13_20261011.md) | (Implementation Plan) ex12 우수 설계 구조의 ex13(3D 멀티레이어 폴딩 솔버) 이식 및 고도화 |
| 2026-10-11 | [`plan_hinge_reaction_and_moment_evaluation_20261011.md`](plan_hinge_reaction_and_moment_evaluation_20261011.md) | (Implementation Plan) 힌지(Hinge) 단면 반력 및 굽힘 모멘트 계산 정밀도 평가 계획서 |
| 2026-10-11 | [`plan_claude_opus_cli_verification_20261011.md`](plan_claude_opus_cli_verification_20261011.md) | (Implementation Plan) Claude Code CLI (Opus 모델) 독립 수치역학 교차 검증 계획서 |
| 2026-10-11 | [`implementation_plan_unify_ex12_canonical_20261011.md`](implementation_plan_unify_ex12_canonical_20261011.md) | (Implementation Plan) ex12 정본 승격 및 단일화 통합 (Canonical ex12 Unification Plan) |
| 2026-10-11 | [`ex12_vs_ex12a_comparison_20261011.md`](ex12_vs_ex12a_comparison_20261011.md) | ex12 vs ex12a 심층 비교 분석 및 통합 계획서 (Master Comparison & Merge Plan) |
| 2026-10-11 | [`claude_opus_analysis_report_20261011.md`](claude_opus_analysis_report_20261011.md) | 14층 티어드롭 폴딩: Elastica 이론과 FEM 정합성 검증 보고서 |
| 2026-10-10 | [`ex12a_convergence_lessons_learned_20261010.md`](ex12a_convergence_lessons_learned_20261010.md) | Numerical Lessons Learned: Timestep Decay & Abaqus Convergence Parity (2026-10-10) |
| 2026-10-09 | [`ex12a_abaqus_api_convergence_20261009.md`](ex12a_abaqus_api_convergence_20261009.md) | ex12a Abaqus Python API Architecture & Full Folding Convergence Plan (2026-10-09) |
| 2026-10-09 | [`ex12_fold_wall_root_cause_20261009.md`](ex12_fold_wall_root_cause_20261009.md) | ex12 fold wall -- root-cause analysis (2026-10-09) |
| 2026-09-13 | [`ex15_multilayer_thin_bar_fold_fix_20260913.md`](ex15_multilayer_thin_bar_fold_fix_20260913.md) | (Work Log) ex15 Multilayer Thin Bar Fold Convergence & Topology Fix (2026-09-13) |
| 2026-09-13 | [`benchmark_element_folder_setup_20260913.md`](benchmark_element_folder_setup_20260913.md) | benchmark_element/ folder setup & first evidence-backed run (2026-09-13) |
| 2026-09-12 | [`multilayer_folding_verification_report_20260912.md`](multilayer_folding_verification_report_20260912.md) | 4층(PET-PSA) 3D 박판 180° 대변형 폴딩 및 인장 Draw-In 해석 검증 보고서 |
| 2026-09-05 | [`plan_two_point_bending_and_ex13_verification_20260905.md`](plan_two_point_bending_and_ex13_verification_20260905.md) | (계획서) Thin Glass 2-Point Bending 벤치마크 검증 및 ex13 폴딩 형상 왜곡 규명/개선 계획 |
| 2026-09-05 | [`plan_teardrop_solve_and_viewer_20260905.md`](plan_teardrop_solve_and_viewer_20260905.md) | (Implementation Plan) PET-PSA 다층 적층체 90° 물방울(Teardrop) 폴딩 완주 및 대화형 포스트 뷰어(Interactive Post Viewer) 검증 |
| 2026-09-05 | [`plan_teardrop_multilayer_folding_20260905.md`](plan_teardrop_multilayer_folding_20260905.md) | (구현 계획서) PET-PSA 다층 적층 구조에서의 물방울형(Teardrop-shaped) 폴딩 시뮬레이션 및 검증 계획 |
| 2026-09-05 | [`plan_teardrop_folding_configuration_20260905.md`](plan_teardrop_folding_configuration_20260905.md) | (구현 계획서) 물방울형(Teardrop-shaped) 디스플레이 폴딩 기구학 구현 및 검증 |
| 2026-09-05 | [`plan_psa_inversion_control_20260905.md`](plan_psa_inversion_control_20260905.md) | Implementation Plan: PSA 극박층 요소 뒤집힘(Element Inversion) 제어 및 고속 수렴 솔버 아키텍처 |
| 2026-09-05 | [`plan_distortion_control_option_and_folding_20260905.md`](plan_distortion_control_option_and_folding_20260905.md) | Implementation Plan: 왜곡 제어(Distortion Control) 옵션화 및 정통 역학 90° 물방울 폴딩 완주 계획 |
| 2026-09-05 | [`plan_distortion_control_and_orthodox_folding_20260905.md`](plan_distortion_control_and_orthodox_folding_20260905.md) | Implementation Plan: 최신 상용 S/W(Abaqus)의 왜곡 제어(Distortion Control) 이식 및 정통 역학 90° 물방울 폴딩 완주 계획 |
| 2026-08-30 | [`review_ex13_transient_solver_and_elements_20260830.md`](review_ex13_transient_solver_and_elements_20260830.md) | ex13 기반 2D FEM Transient Implicit Solver & 요소 모델 심층 리뷰 — Abaqus 초월 설계안 |
| 2026-07-29 | [`plan_tape_void_layers_and_nplate_20260729_0350.md`](plan_tape_void_layers_and_nplate_20260729_0350.md) | PLAN — Tape layers with void regions + N-plate part-to-part contact |
| 2026-07-26 | [`interlayer_shear_verification_20260726.md`](interlayer_shear_verification_20260726.md) | Interlayer shear (PSA staircase) verification — 2026-07-26 |
| 2026-07-26 | [`ex13_unified_model_io_read_roundtrip_20260726.md`](ex13_unified_model_io_read_roundtrip_20260726.md) | ex13_unified_model_io.py: read + roundtrip modes (2026-07-26) |
| 2026-07-26 | [`ex12_corotational_dtstall_recheck_20260726.md`](ex12_corotational_dtstall_recheck_20260726.md) | ex12_rigid_plate_display_fold_corotational.py: dt-stall re-check (2026-07-26) |
| 2026-07-26 | [`ex12_14layer_viscoelastic_stack_20260726.md`](ex12_14layer_viscoelastic_stack_20260726.md) | ex12: 14-layer multi-material stack + viscoelastic adhesive (2026-07-26) |
| 2026-07-25 | [`integrated_folding_strategy_plan_20260725.md`](integrated_folding_strategy_plan_20260725.md) | WHT_DispFoldSolver — 3대 극복 기법 (대안 A·B·C) 통합 구현 및 검증 계획서 |
| 2026-07-25 | [`ex12_tip_inversion_fix_and_full_closure_20260725.md`](ex12_tip_inversion_fix_and_full_closure_20260725.md) | Session log: tip-element inversion fix → full 90°/side U-shape closure achieved |
| - | [`folding_solver_gap_analysis_and_plan.md`](folding_solver_gap_analysis_and_plan.md) | WHT_DispFoldSolver — Folding Solver Gap Analysis & Development Plan |

## FrontISTR 비교와 화면 (7개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-10-20 | [`plan_use_6_cores_benchmark_20261020.md`](plan_use_6_cores_benchmark_20261020.md) | Implementation Plan: 6-Core CPU Parallel Acceleration for FrontISTR & WHT Solver Benchmarks (2026-10-20) |
| 2026-10-20 | [`plan_fistr_wht_mesh_refinement_benchmark_20261020.md`](plan_fistr_wht_mesh_refinement_benchmark_20261020.md) | FrontISTR vs WHT Solver 2D/3D 메쉬 세분화 벤치마크 및 성능·정확도 비교 계획서 |
| 2026-10-20 | [`plan_diagnose_wht_accuracy_and_isolated_nodes_20261020.md`](plan_diagnose_wht_accuracy_and_isolated_nodes_20261020.md) | Implementation Plan: WHT 솔버 14-Layer 풀스택 정확도 저하 원인 규명 및 해결 방안 (2026-10-20) |
| 2026-10-20 | [`plan_capture_all_cases_pyvista_20261020.md`](plan_capture_all_cases_pyvista_20261020.md) | 각 벤치마크 케이스별 고해상도 시각화 이미지 캡처 계획서 |
| 2026-10-20 | [`plan_3d_depth_isometric_captures_20261020.md`](plan_3d_depth_isometric_captures_20261020.md) | 3D 깊이 방향 요소 수 증가 케이스 등각투영(Isometric) 뷰 캡처 계획서 |
| 2026-10-20 | [`fistr_element_strategy_and_conforming_benchmark_plan_20261020.md`](fistr_element_strategy_and_conforming_benchmark_plan_20261020.md) | FrontISTR 박막 적층 굽힘 요소 전략 종합 분석 및 2차-1차 적합 메쉬(Conforming Mesh) 벤치마크 구현 계획 |
| 2026-10-20 | [`benchmark_mesh_refinement_fistr_wht_20261020.md`](benchmark_mesh_refinement_fistr_wht_20261020.md) | FrontISTR vs WHT Solver 메쉬 세분화 및 14-Layer Full-Stack 폴딩 벤치마크 보고서 |

## Abaqus 대조와 입력 파일 (19개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-10-05 | [`plan_a4_step_plan_20261005.md`](plan_a4_step_plan_20261005.md) | A4 — StepPlan (LOWER): plan (2026-10-05) |
| 2026-10-05 | [`plan_a3_bind_20261005.md`](plan_a3_bind_20261005.md) | A3 — BIND pass: plan (2026-10-05) |
| 2026-10-05 | [`impl_spec_inp_pipeline_two_agents_20261005.md`](impl_spec_inp_pipeline_two_agents_20261005.md) | Implementation spec: .inp pipeline modernization, split between two agents (2026-10-05) |
| 2026-10-05 | [`design_inp_pipeline_20261005.md`](design_inp_pipeline_20261005.md) | Design: the .inp input pipeline as a compiler (2026-10-05) |
| 2026-10-04 | [`plan_inp_framework_modernization_20261004.md`](plan_inp_framework_modernization_20261004.md) | Plan: input-keyword framework modernization (2026-10-04) |
| 2026-10-04 | [`keyword_behavior_audit_20261004.md`](keyword_behavior_audit_20261004.md) | Keyword -> solver behavior audit (2026-10-04) |
| 2026-10-03 | [`inp_driven_field_history_output_and_vtkhdf_20261003.md`](inp_driven_field_history_output_and_vtkhdf_20261003.md) | INP-Driven Output Parsing, Streaming VTKHDF Exporter & Deck #06 3D Bolted Flange Gasket Sealing Benchmark |
| 2026-09-28 | [`official_benchmark_audit_20260928.md`](official_benchmark_audit_20260928.md) | Official Benchmark Decks Audit & Verification Walkthrough (2026-09-28) |
| 2026-09-24 | [`inp_solver_runner_plan_20260924.md`](inp_solver_runner_plan_20260924.md) | Abaqus .inp Solver Runner (CLI & Automation Engine) Implementation Plan |
| 2026-09-20 | [`abaqus_material_benchmark_matrix_20260920.md`](abaqus_material_benchmark_matrix_20260920.md) | Abaqus Material 검증 전체 매트릭스 (2026-09-20 통합) |
| 2026-09-19 | [`abaqus_reader_and_executor_20260919.md`](abaqus_reader_and_executor_20260919.md) | Abaqus Input Reader & Executor Engine 개발 및 검증 보고서 (2026-09-19) |
| 2026-09-19 | [`abaqus26_material_models_analysis_20260919.md`](abaqus26_material_models_analysis_20260919.md) | Abaqus 26 Verification 문서 분석 + WHT_DispFoldSolver 재료 물성 고도화 마스터 플랜 |
| 2026-09-15 | [`benchmark_abaqus_verification_20260915.md`](benchmark_abaqus_verification_20260915.md) | Abaqus 2024 공식 Verification Manual 1:1 대조 정밀 검증 보고서 |
| 2026-09-11 | [`plan_abaqus_spirit_element_refactor_20260911.md`](plan_abaqus_spirit_element_refactor_20260911.md) | Plan: Abaqus-spirit 2D element architecture refactor (2026-09-11) |
| 2026-09-10 | [`abaqus_official_benchmarks_report_20260910.md`](abaqus_official_benchmarks_report_20260910.md) | Abaqus Official Benchmark Comprehensive Verification Report — 3D Solid Elements |
| 2026-09-08 | [`plan_abaqus_element_consolidation_20260908.md`](plan_abaqus_element_consolidation_20260908.md) | Plan: Abaqus-standard element/material unification (2026-09-08, revised after opus Phase B review) |
| 2026-09-06 | [`optistruct_galpha_table_20260906.md`](optistruct_galpha_table_20260906.md) | Altair OptiStruct Generalized-α (GALPHA) 0.1-Step Parameter Reference Table |
| 2026-09-06 | [`abaqus_solver_config_architecture_20260906.md`](abaqus_solver_config_architecture_20260906.md) | Abaqus-Style FEA Solver Configuration Architecture Reference (2026-09-06) |
| 2026-06-23 | [`implementation_plan_abaqus_20260623.md`](implementation_plan_abaqus_20260623.md) | Abaqus `.inp` 파서 구현 계획 |

## 재료 (12개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-10-18 | [`viscoelastic_time_semantics_20261018.md`](viscoelastic_time_semantics_20261018.md) | 점탄성 시간 의미 조사 및 *VISCO 해석 절차 설계 보고서 |
| 2026-10-18 | [`plan_finite_strain_material_interface_20261018.md`](plan_finite_strain_material_interface_20261018.md) | 계획: 대변형·대회전에서 PSA·PET·GLASS를 정확히 풀기 (재료-요소 인터페이스) |
| 2026-10-18 | [`kinematic_hardening_p5_20261018.md`](kinematic_hardening_p5_20261018.md) | Abaqus Feature Parity Package P5: Kinematic & Combined Hardening Integration |
| 2026-09-20 | [`material_parallel_strategy_20260920.md`](material_parallel_strategy_20260920.md) | 재료 잔여 개발 병렬 전략 (2026-09-20) |
| 2026-09-20 | [`material_accuracy_report_20260920.md`](material_accuracy_report_20260920.md) | 재료 모델 정확도 평가 보고서 (2026-09-20 실측) |
| 2026-09-20 | [`design_frequency_viscoelasticity_20260920.md`](design_frequency_viscoelasticity_20260920.md) | 설계 J: 주파수영역 점탄성 (Wave3 구현용 — 신규 물성상수 없음) |
| 2026-09-20 | [`design_damage_ductile_jc_20260920.md`](design_damage_ductile_jc_20260920.md) | 설계 I: 연성/JC 손상 개시·진전·요소삭제 (Wave3 구현용) |
| 2026-09-20 | [`design_anisotropic_hyperelastic_20260920.md`](design_anisotropic_hyperelastic_20260920.md) | 설계 K: 이방성 초탄성 HGO (Wave3 구현용) |
| 2026-09-19 | [`material_verification_requirements_20260919.md`](material_verification_requirements_20260919.md) | 재료 검증 요구사항 정리 (Abaqus Verification Manual 기준, 2026-09-19) |
| 2026-09-19 | [`material_implementation_walkthrough_20260919.md`](material_implementation_walkthrough_20260919.md) | 🚀 Abaqus 호환 열-역학 연계 및 고급 소성(Johnson-Cook, Cowper-Symonds, Kinematic Hardening) 완성 보고서 |
| 2026-09-05 | [`plan_element_material_inversion_prevention_20260905.md`](plan_element_material_inversion_prevention_20260905.md) | Implementation Plan: 요소 및 재료 모델 차원의 물리적 뒤집힘 방지 정공법 (Simplicity First) |
| 2026-07-27 | [`material_registry_and_viewer_ux_20260727.md`](material_registry_and_viewer_ux_20260727.md) | Material-registry refactor, viewer performance/UX overhaul, PSA re-tune — 2026-07-27 |

## 동해석과 병렬 (10개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-10-09 | [`plan_dynamic_hht_20261009.md`](plan_dynamic_hht_20261009.md) | Plan: Abaqus/Standard *DYNAMIC (HHT) end to end -- 2026-10-09 |
| 2026-09-20 | [`design_rayleigh_damping_20260920.md`](design_rayleigh_damping_20260920.md) | 설계: Rayleigh 감쇠 (Wave2-H 잔여, Wave3 구현용) |
| 2026-09-19 | [`emcs_energy_conservation_stabilization_20260919.md`](emcs_energy_conservation_stabilization_20260919.md) | 3D EMCS Energy Conservation & Newton Convergence Stabilization Report (2026-09-19) |
| 2026-09-17 | [`emcs_implicit_dynamic_solver_design_20260917.md`](emcs_implicit_dynamic_solver_design_20260917.md) | EMCS (Energy-Momentum Conserving Scheme) Implicit Dynamic 3D/2D Solver Architecture & Precision Design Specifi |
| 2026-09-17 | [`emcs_implicit_dynamic_implementation_and_verification_20260917.md`](emcs_implicit_dynamic_implementation_and_verification_20260917.md) | 3D EMCS (Energy-Momentum Conserving Scheme) Implicit Dynamic FEA Solver Implementation & Verification Report |
| 2026-09-13 | [`mpi_testing_sweep_report_20260913.md`](mpi_testing_sweep_report_20260913.md) | Implementation Plan — MPI 도메인 분해 병렬 해석 종합 테스트 계획 |
| 2026-09-13 | [`mpi_process_spawning_and_rank_communication_20260913.md`](mpi_process_spawning_and_rank_communication_20260913.md) | Architectural Guide — `mpiexec` 프로세스 생성 및 MPI Rank/Size 전달 메커니즘 |
| 2026-09-13 | [`mpi_domain_decomposition_20260913.md`](mpi_domain_decomposition_20260913.md) | Implementation Plan — WHT_DispFoldSolver MPI 분산 병렬 솔빙 아키텍처 및 구현 계획 |
| 2026-09-13 | [`implicit_solver_parity_report_20260913.md`](implicit_solver_parity_report_20260913.md) | Implementation Plan & Benchmark Report — Implicit Dynamics Solver 구현 현황 및 Abaqus / OptiStruct 대조 분석 |
| 2026-07-29 | [`plan_two_phase_solver_numba_optimization_20260729.md`](plan_two_phase_solver_numba_optimization_20260729.md) | Plan: Two-Phase Solver Acceleration & Numba Backend Integration — 2026-07-29 |

## CAE 모델, 세트, 출력 (14개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-10-18 | [`output_variables_p2_20261018.md`](output_variables_p2_20261018.md) | 📊 Package P2: 출력 변수 인프라 (Abaqus Parity Output Variables) 검증 및 구현 보고서 |
| 2026-09-13 | [`output_system_improvements_20260913.md`](output_system_improvements_20260913.md) | Output System Improvements — 20260913 (세션 후반) |
| 2026-09-12 | [`set_operations_and_findat_plan_20260912.md`](set_operations_and_findat_plan_20260912.md) | Implementation Plan: Set Operations & findAt-Style Proximity Extraction |
| 2026-09-12 | [`set_general_feature_plan_20260912.md`](set_general_feature_plan_20260912.md) | Smart GeneralSet (통합 세트/리전) 아키텍처 구현 계획서 |
| 2026-09-12 | [`proximity_tolerance_and_advanced_selection_plan_20260912.md`](proximity_tolerance_and_advanced_selection_plan_20260912.md) | Search Tolerance, Orthogonal Projection & Advanced CAE Selection Plan |
| 2026-09-12 | [`proximity_and_angle_propagation_plan_20260912.md`](proximity_and_angle_propagation_plan_20260912.md) | Proximity Search & Feature Angle Propagation Plan |
| 2026-09-12 | [`multi_step_cae_and_branching_execution_plan_20260912.md`](multi_step_cae_and_branching_execution_plan_20260912.md) | Implementation Plan: Commercial Multi-Step CAE Architecture & Branching Step Tree Execution Engine |
| 2026-09-12 | [`geometric_set_generation_plan_20260912.md`](geometric_set_generation_plan_20260912.md) | Advanced Geometric Region Filtering Plan (Sphere, Cylinder, Plane, Normal, Predicate) |
| 2026-09-12 | [`comprehensive_cae_implementation_plan_20260912.md`](comprehensive_cae_implementation_plan_20260912.md) | Commercial CAE Comprehensive Implementation Plan: Multi-Step Branching, SectionControls, Constraints & Loads ( |
| 2026-09-12 | [`comprehensive_cae_and_constraint_plan_20260912.md`](comprehensive_cae_and_constraint_plan_20260912.md) | Commercial CAE Comprehensive Implementation Plan: Multi-Step Branching, SectionControls, Constraints & Loads ( |
| 2026-09-12 | [`commercial_cae_model_architecture_plan_20260912.md`](commercial_cae_model_architecture_plan_20260912.md) | 상용 S/W(Abaqus) 기반 CAE 모델 아키텍처 구축 구현 계획서 |
| 2026-09-12 | [`commercial_cae_architecture_20260912.md`](commercial_cae_architecture_20260912.md) | Commercial CAE Model Architecture & Smart GeneralSet (2026-09-12) |
| 2026-07-26 | [`result_persistence_and_slip_table_20260726.md`](result_persistence_and_slip_table_20260726.md) | Result persistence, interlayer-slip table, animation — 2026-07-26 |
| 2026-07-26 | [`qt_viewer_file_loading_20260726.md`](qt_viewer_file_loading_20260726.md) | Qt viewer: open a saved result file, with full stress support — 2026-07-26 |

## 요소 (78개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-12-18 | [`benchmark_2d_mechanics_20261218.md`](benchmark_2d_mechanics_20261218.md) | 2D Solid Finite Element Mechanics Benchmark Report (20261218) |
| 2026-12-17 | [`benchmark_2d_mechanics_20261217.md`](benchmark_2d_mechanics_20261217.md) | 2D Solid Finite Element Mechanics Benchmark Report (20261217) |
| 2026-12-17 | [`benchmark_2d_elements_20261217.md`](benchmark_2d_elements_20261217.md) | 2D Solid Finite Element Verification & Performance Benchmark (20261217) |
| 2026-10-22 | [`cpe4h_review_20261022.md`](cpe4h_review_20261022.md) | CPE4H review after 6456909 (2026-10-22) |
| 2026-10-21 | [`c3d8h_consistent_tangent_and_jax_cleanup_20261021.md`](c3d8h_consistent_tangent_and_jax_cleanup_20261021.md) | C3D8H consistent tangent, C3D8R JAX removal, JIT warmup (2026-10-21) |
| 2026-10-20 | [`plan_use_canonical_c3d8i_nlgeom_and_fix_void_accuracy_20261020.md`](plan_use_canonical_c3d8i_nlgeom_and_fix_void_accuracy_20261020.md) | Implementation Plan: 표준 C3D8I/CPE4I 요소 경로(nlgeom=True) 사용 및 14-Layer 보이드 고립 절점 소거 (2026-10-20) |
| 2026-10-20 | [`plan_element_specification_and_table_update_20261020.md`](plan_element_specification_and_table_update_20261020.md) | Implementation Plan: 요소 정식화(Element Formulations) 표 표기 및 고속 대안 요소(Opt2-H) 비교 방안 (2026-10-20) |
| 2026-10-20 | [`fem_history_incompatible_modes_and_wht_development_20261020.md`](fem_history_incompatible_modes_and_wht_development_20261020.md) | 유한요소법(FEM) 요소 개발사(史)와 비적합 I-요소의 혁신: FrontISTR의 한계와 WHT Solver의 극복 |
| 2026-10-20 | [`cpe4i_cpe4ih_repair_20261020.md`](cpe4i_cpe4ih_repair_20261020.md) | CPE4I / CPE4IH / C3D8IH repair — 2026-10-20 |
| 2026-10-19 | [`plan_cpe4ih_c3d8ih_elements_20261019.md`](plan_cpe4ih_c3d8ih_elements_20261019.md) | Implementation Plan: `CPE4IH` (2D) & `C3D8IH` (3D) Incompatible Modes + Hybrid ($u\text{-}\boldsymbol{\alpha}\ |
| 2026-10-18 | [`cohesive_coh2d4_p6_20261018.md`](cohesive_coh2d4_p6_20261018.md) | COH2D4 2D Cohesive Element & Bilinear Traction-Separation Mechanics Verification (Package P6) |
| 2026-10-10 | [`plan_hourglass_and_distortion_control_20261010.md`](plan_hourglass_and_distortion_control_20261010.md) | 2D/3D 유한요소 아워글래스 제어·왜곡 제어 마스터 구현 및 수치역학 Pro 에이전트 규칙화 계획서 |
| 2026-10-10 | [`C3D8R_Enhanced_Hourglass_Distortion_Control_20261010.md`](C3D8R_Enhanced_Hourglass_Distortion_Control_20261010.md) | C3D8R 물리적 안정화(Puso, 2000) 및 Distortion Control 정식화 보고서 |
| 2026-10-01 | [`benchmark_3d_mechanics_20261001.md`](benchmark_3d_mechanics_20261001.md) | 3D Solid Elements Mechanics Patch & Benchmark Report (20261001) |
| 2026-09-29 | [`phase2_methodology_benchmark_audit_20260929.md`](phase2_methodology_benchmark_audit_20260929.md) | Methodology Benchmark & Abaqus Python API Parity Audit (2026-09-29) |
| 2026-09-20 | [`warn3_tangent_analysis_20260920.md`](warn3_tangent_analysis_20260920.md) | 3D WARN 3종 탄젠트 분석 및 ANP 수정 (2026-09-20) |
| 2026-09-20 | [`benchmark_3d_elements_20260920.md`](benchmark_3d_elements_20260920.md) | 3D Solid Elements Verification & Performance Benchmark Report (20260920) |
| 2026-09-19 | [`shell_elements_status_and_team_a_discussion_20260919.md`](shell_elements_status_and_team_a_discussion_20260919.md) | (진단 및 현황 보고) 3D Shell 요소(MITC3+, MITC4+) 및 Solid-Shell 구현 상태 및 미완성 항목 분석 |
| 2026-09-19 | [`scordelis_lo_mitc4_shear_fix_20260919.md`](scordelis_lo_mitc4_shear_fix_20260919.md) | Scordelis-Lo MITC4+ 전단 스케일 수정 완료 보고 (2026-09-19) |
| 2026-09-16 | [`solver3d_common_ramp_and_k_sigma_20260916.md`](solver3d_common_ramp_and_k_sigma_20260916.md) | 3D 공통 솔버 적응형 하중 제어(solve_load_ramp) & 기하 강성(K_sigma) 전 요소 구현 및 검증 보고서 |
| 2026-09-16 | [`solid_shell_cr_and_mitc4_fix_20260916.md`](solid_shell_cr_and_mitc4_fix_20260916.md) | 대변형 캔틸레버 벤치마크 & 세션 2 결과 기록 |
| 2026-09-16 | [`nlgeo_cantilever_final_verification_20260916.md`](nlgeo_cantilever_final_verification_20260916.md) | SOLID_SHELL_CR 대변형 벤치마크 최종 검증 결과 |
| 2026-09-16 | [`nlgeo_cantilever_agy_issues_resolution_20260916.md`](nlgeo_cantilever_agy_issues_resolution_20260916.md) | NLGEO Cantilever: agy 잔류 이슈 3건 해소 + SOLID_SHELL 분리 입증 (2026-09-15/16) |
| 2026-09-15 | [`solid_shell_design_and_verification_20260915.md`](solid_shell_design_and_verification_20260915.md) | 3D 8-Node Solid-Shell (ANS+EAS) Element Design and Verification Report |
| 2026-09-15 | [`mitc_shell_design_roadmap_20260915.md`](mitc_shell_design_roadmap_20260915.md) | WHT_DispFoldSolver: 3D MITC Shell Element (MITC3+ / MITC4+) Design Roadmap |
| 2026-09-15 | [`benchmark_verification_roadmap_20260915.md`](benchmark_verification_roadmap_20260915.md) | CAE 공인 표준 벤치마크 및 플렉서블 디스플레이 특화 역학 검증 로드맵 계획서 |
| 2026-09-15 | [`benchmark_macneal_harder_20260915.md`](benchmark_macneal_harder_20260915.md) | MacNeal-Harder (1985) 표준 유한요소 왜곡 벤치마크 검증 보고서 |
| 2026-09-15 | [`benchmark_3d_mechanics_20260915.md`](benchmark_3d_mechanics_20260915.md) | 3D Solid Elements Mechanics Patch & Benchmark Report (20260915) |
| 2026-09-13 | [`static_analysis_benchmark_design_20260913.md`](static_analysis_benchmark_design_20260913.md) | Static Stress/Displacement Analysis Benchmark Suite — Design (not implemented) |
| 2026-09-13 | [`shear_locking_mechanics_and_element_selection_plan_20260913.md`](shear_locking_mechanics_and_element_selection_plan_20260913.md) | Implementation Plan - Shear Locking Theory & Element Selection Architecture |
| 2026-09-13 | [`mesh_interface_cpe6m_to_cpe4h_20260913.md`](mesh_interface_cpe6m_to_cpe4h_20260913.md) | Technical Report: Interface Mesh Coupling Between CPE6M (Quadratic Triangle) and CPE4H (Linear Hybrid Quad) |
| 2026-09-13 | [`literature_verification_audit_20260913.md`](literature_verification_audit_20260913.md) | 3D Solid Finite Elements Literature Fact-Checking & Authenticity Audit Report |
| 2026-09-13 | [`literature_verification_and_fact_checking_plan_20260913.md`](literature_verification_and_fact_checking_plan_20260913.md) | Implementation Plan - 3D Solid Elements Literature Verification & Fact-Checking |
| 2026-09-13 | [`literature_fact_checking_execution_plan_20260913.md`](literature_fact_checking_execution_plan_20260913.md) | Implementation Plan - 3D Solid Elements Literature Fact-Checking & Verification Execution |
| 2026-09-13 | [`element_ecosystem_and_i_element_analysis_20260913.md`](element_ecosystem_and_i_element_analysis_20260913.md) | Analysis: Incompatible (I) Elements Dominance and the Finite Element Ecosystem Survival Guide |
| 2026-09-13 | [`element2d_theoretical_code_deep_analysis_20260913.md`](element2d_theoretical_code_deep_analysis_20260913.md) | 2D 솔리드 유한요소 이론 및 코드 구현 심층 분석 보고서 |
| 2026-09-13 | [`element2d_genealogy_and_literature_20260913.md`](element2d_genealogy_and_literature_20260913.md) | 2D 솔리드 유한요소 학술 계보, 이론 정식화 및 발전사 총람 |
| 2026-09-13 | [`comprehensive_element_matrix_2d_3d_20260913.md`](comprehensive_element_matrix_2d_3d_20260913.md) | Comprehensive Finite Element Verification & Mechanics Matrix (2D vs 3D) |
| 2026-09-13 | [`code_review_element2d_20260913.md`](code_review_element2d_20260913.md) | 2D 솔리드 유한요소 및 솔버 아키텍처 코드 리뷰 & 오류 분석 보고서 |
| 2026-09-13 | [`benchmark_pure_moment_rollup_20260913.md`](benchmark_pure_moment_rollup_20260913.md) | 5층 복합 박막 순수 굽힘 모멘트 롤업(Roll-Up) 180° 대변형 벤치마크 개정 보고서 (Rev 3) |
| 2026-09-13 | [`benchmark_nlgeo_multilayer_cantilever_20260913.md`](benchmark_nlgeo_multilayer_cantilever_20260913.md) | (Benchmark Report) 5층 복합 박막(PET-PSA-PET-PSA-PET) 기하비선형 캔틸레버 벤치마크 |
| 2026-09-13 | [`benchmark_nlgeo_cantilever_20260913.md`](benchmark_nlgeo_cantilever_20260913.md) | Abaqus 공식 벤치마크: simabmk-c-nlgeocantilever 종합 검증 보고서 (Figures 1 ~ 6) |
| 2026-09-13 | [`benchmark_nafems_20260913.md`](benchmark_nafems_20260913.md) | 🏛️ NAFEMS Finite Element Benchmarks: Comprehensive Verification Report |
| 2026-09-13 | [`benchmark_mesh_refinement_3d_20260913.md`](benchmark_mesh_refinement_3d_20260913.md) | 3D 메쉬 정밀화(Mesh Refinement) 및 해석 성능 스케일링 분석 보고서 |
| 2026-09-13 | [`benchmark_3d_mechanics_20260913.md`](benchmark_3d_mechanics_20260913.md) | 3D Solid Elements Mechanics Patch & Benchmark Report (20260913) |
| 2026-09-13 | [`benchmark_3d_elements_20260913.md`](benchmark_3d_elements_20260913.md) | 3D Solid Elements Verification & Performance Benchmark Report (20260913) |
| 2026-09-13 | [`benchmark_2d_mechanics_20260913.md`](benchmark_2d_mechanics_20260913.md) | 2D Solid Finite Element Mechanics Benchmark Report (20260913) |
| 2026-09-13 | [`benchmark_2d_elements_20260913.md`](benchmark_2d_elements_20260913.md) | 2D Solid Finite Element Verification & Performance Benchmark (20260913) |
| 2026-09-13 | [`3d_missing_capabilities_summary_20260913.md`](3d_missing_capabilities_summary_20260913.md) | 3D Solver — Missing/Unimplemented Capabilities (consolidated, 2026-09-13) |
| 2026-09-13 | [`3d_elements_mechanics_patch_and_benchmark_plan_20260913.md`](3d_elements_mechanics_patch_and_benchmark_plan_20260913.md) | Implementation Plan - 3D Solid Elements Mechanics Patch & Benchmark Suite |
| 2026-09-13 | [`3d_element_benchmark_and_improvement_framework_plan_20260913.md`](3d_element_benchmark_and_improvement_framework_plan_20260913.md) | Implementation Plan - 3D Element Benchmark & Multi-Agent Renovation Framework |
| 2026-09-12 | [`verification_report_3d_fem_20260912.md`](verification_report_3d_fem_20260912.md) | Geometrically Nonlinear Analysis of a Cantilever Beam — Official 6-Figure Suite |
| 2026-09-12 | [`tier2_numba_jax_rootcause_20260912.md`](tier2_numba_jax_rootcause_20260912.md) | Tier 2 — root-causing the Numba/JAX backend drift, and the B4 FD-step tail (2026-09-12) |
| 2026-09-12 | [`solid_element_controls_and_anti_inversion_plan_20260912.md`](solid_element_controls_and_anti_inversion_plan_20260912.md) | Implementation Plan: Commercial-Grade 3D Solid Element Controls (`SectionControls`), Distortion Control, & Ant |
| 2026-09-12 | [`plan_2d_3d_interface_alignment_20260912.md`](plan_2d_3d_interface_alignment_20260912.md) | Pre-design: 2D ↔ 3D interface alignment (2026-09-12) |
| 2026-09-12 | [`implementation_plan_3d_solid_element_20260912.md`](implementation_plan_3d_solid_element_20260912.md) | 3D Solid 및 2D 솔버 딥리서치 기반 초정밀 엔지니어링 기술 명세서 및 구현 마스터 플랜 (Deep-Research Production Engineering Specification & Ma |
| 2026-09-12 | [`element_benchmark_matrix_20260912.md`](element_benchmark_matrix_20260912.md) | Element Benchmark Comparison Matrix — 3D Solid Elements |
| 2026-09-12 | [`c3d10m_element_implementation_plan_20260912.md`](c3d10m_element_implementation_plan_20260912.md) | Development of Genuine Abaqus-Grade C3D10M Modified 10-Node Tetrahedron Element — Implementation Plan |
| 2026-09-12 | [`benchmark_3d_elements_20260912.md`](benchmark_3d_elements_20260912.md) | 3D Solid Elements Verification & Performance Benchmark Report (20260912) |
| 2026-09-12 | [`3d_multilayer_bending_hybrid_element_and_nz3_plan_20260912.md`](3d_multilayer_bending_hybrid_element_and_nz3_plan_20260912.md) | Implementation Plan: 3D Multi-Layer Bending with Hybrid Hex Elements (`C3D8H`) and $Z$-Direction Mesh Refineme |
| 2026-09-12 | [`3d_kernel_defect_remediation_and_renovation_plan_20260912.md`](3d_kernel_defect_remediation_and_renovation_plan_20260912.md) | 3D Finite Element Library & Fastpath Kernel Renovation — Implementation Plan |
| 2026-09-12 | [`3d_element_genealogy_and_literature_plan_20260912.md`](3d_element_genealogy_and_literature_plan_20260912.md) | Implementation Plan: 3D 솔리드 요소 학술 계보, 개발자 및 문헌 DB 구축 |
| 2026-09-12 | [`3d_element_development_status_report_20260912.md`](3d_element_development_status_report_20260912.md) | 3D 유한요소(FEA) 라이브러리 개발 현황 및 로드맵 보고서 |
| 2026-09-12 | [`3d_element_defects_and_kernel_renovation_plan_20260912.md`](3d_element_defects_and_kernel_renovation_plan_20260912.md) | Implementation Plan: 3D Element Library Renovation & Theoretical Correction |
| 2026-09-12 | [`3d_element_defect_audit_20260912.md`](3d_element_defect_audit_20260912.md) | 3D element library defect audit (2026-09-12) |
| 2026-09-12 | [`3d_c3d8r_c3d4anp_and_benchmark_implementation_plan_20260912.md`](3d_c3d8r_c3d4anp_and_benchmark_implementation_plan_20260912.md) | Implementation Plan: Development of C3D8R, C3D4_ANP Elements and benchmark_3d_elements Suite |
| 2026-09-10 | [`eas_frame_consistency_benchmarks_20260910.md`](eas_frame_consistency_benchmarks_20260910.md) | EAS frame-consistency — four defects found by two real Abaqus benchmarks (2026-09-10) |
| 2026-09-10 | [`benchmark_prompt_guide_20260910.md`](benchmark_prompt_guide_20260910.md) | AI 에이전트 수치 해석 & 벤치마크 프롬프트 가이드 (Prompting Guide for FEA Benchmarks) |
| 2026-09-09 | [`implementation_plan_3d_solid_element_20260909.md`](implementation_plan_3d_solid_element_20260909.md) | 3D Solid 및 2D 솔버 딥리서치 기반 초정밀 엔지니어링 기술 명세서 및 구현 마스터 플랜 (Deep-Research Production Engineering Specification & Ma |
| 2026-09-09 | [`element_comparison_benchmark_20260909.md`](element_comparison_benchmark_20260909.md) | 2D (CPE Series) & 3D Finite Element Formulation Comprehensive Comparison Encyclopedia |
| 2026-09-09 | [`eas_stabilization_modernization_20260909.md`](eas_stabilization_modernization_20260909.md) | EAS stabilization modernization — removing the `_ALPHA_MAX` clamp (2026-09-09) |
| 2026-09-09 | [`3d_solid_element_verification_report_20260909.md`](3d_solid_element_verification_report_20260909.md) | 3D Solid Finite Element Solver & Theoretical Strain-Stress Verification Report |
| 2026-09-08 | [`cpe4rh_element_and_numba_crash_fix_20260908.md`](cpe4rh_element_and_numba_crash_fix_20260908.md) | CPE4RH element + CPE4I Numba crash resolution (2026-09-08, continued session) |
| 2026-09-05 | [`plan_orthodox_inversion_prevention_benchmark_20260905.md`](plan_orthodox_inversion_prevention_benchmark_20260905.md) | Implementation Plan: PSA 포아송비(ν=0.490) 반영 및 정통 역학 기반 90° 물방울 폴딩 완주 계획 |
| 2026-08-31 | [`action_plan_solver_element_fixes_20260831.md`](action_plan_solver_element_fixes_20260831.md) | Action Plan: Solver & Element Phase 1.5 보정 및 Phase 2 구현 계획 |
| 2026-07-29 | [`plan_numba_all_elements_20260729.md`](plan_numba_all_elements_20260729.md) | Implementation Plan — Complete Numba LLVM JIT Backend Expansion for All Elements |
| - | [`ul_formulation_and_bc_debug.md`](ul_formulation_and_bc_debug.md) | UL Formulation 도입 및 경계조건 디버깅 기록 |
| - | [`3d_element_defects_and_kernel_renovation_plan.md`](3d_element_defects_and_kernel_renovation_plan.md) | 3D element defects — verification of claimed fixes + renovation plan (2026-09-12) |

## 해석기, 수렴, 성능 (12개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-09-15 | [`ultimate_nonlinear_solver_roadmap_20260915.md`](ultimate_nonlinear_solver_roadmap_20260915.md) | Ultimate Non-Linear Numerical Engine Architecture & Roadmap (2026-09-15) |
| 2026-09-13 | [`solve_step_false_convergence_20260913.md`](solve_step_false_convergence_20260913.md) | (CRITICAL) `DynamicSolver3D.solve_step()` reports `converged=True` even when Newton never converged |
| 2026-09-06 | [`solver_development_precautions_20260906.md`](solver_development_precautions_20260906.md) | 비선형 유한요소 솔버 개발 필수 준수 수칙 (Solver Development Guidelines) |
| 2026-09-06 | [`solver_config_options_20260906.md`](solver_config_options_20260906.md) | WHT_DispFoldSolver — FEA 솔버 전체 설정 옵션 레퍼런스 Guide |
| 2026-09-05 | [`plan_pardiso_and_pet_review_20260905.md`](plan_pardiso_and_pet_review_20260905.md) | (검토 및 개선 계획서) PARDISO mtype별 해석 특성 분석 및 사용자 맞춤 설정 아키텍처 구현 |
| 2026-09-05 | [`plan_convergence_recovery_20260905.md`](plan_convergence_recovery_20260905.md) | Implementation Plan: 수렴성 저하 원인 규명 및 뉴턴-랩슨 고속 수렴성(2 Iterations/step) 복원 계획 |
| 2026-07-28 | [`plan_verification_suite_extension_20260728_2248.md`](plan_verification_suite_extension_20260728_2248.md) | PLAN — Verification suite extension: nonlinear convergence study + speed benchmark |
| 2026-07-28 | [`config_module_relocation_20260728.md`](config_module_relocation_20260728.md) | Config/factory modules moved into the package; session commit — 2026-07-28 |
| 2026-07-26 | [`perf_assembly_batch_neohookean_20260726.md`](perf_assembly_batch_neohookean_20260726.md) | Assembly performance: 301s -> 204s on ex12 (2026-07-26) |
| 2026-07-24 | [`advanced_numerical_methods_plan_20260724.md`](advanced_numerical_methods_plan_20260724.md) | WHT_DispFoldSolver — Abaqus 최신 버전 수준의 수렴 성능 및 정확도 확보 계획서 |
| - | [`v_a_zeroing_in_quasistatic.md`](v_a_zeroing_in_quasistatic.md) | v/a Zeroing Fix in Quasistatic Mode |
| - | [`solver_comparison_pardiso_vs_scipy.md`](solver_comparison_pardiso_vs_scipy.md) | Solver Comparison: PARDISO vs scipy (2026-07-01) |

## 그 밖의 계획과 기록 (9개)

| 날짜 | 파일 | 제목 |
|---|---|---|
| 2026-12-13 | [`p1_3_variable_dof_csr_20261213.md`](p1_3_variable_dof_csr_20261213.md) | P1-3 가변 DOF CSR & 2D RP `UR3`/`CM3` — 구현·검증 기록 (2026-12-13) |
| 2026-12-13 | [`opus_masterplan_theory_response_20261213.md`](opus_masterplan_theory_response_20261213.md) | WHT_DispFoldSolver 마스터 플랜 기술 자문 보고서 (Q1–Q8) |
| 2026-12-13 | [`opus_masterplan_theory_prompt_20261213.md`](opus_masterplan_theory_prompt_20261213.md) | (기술 자문 요청) WHT_DispFoldSolver — Abaqus 급 범용 비선형 CAE 솔버 마스터 플랜 이론·수치해석 설계 질의 (Q1–Q8) |
| 2026-12-13 | [`carbon_masterplan_review_prompt_20261213.md`](carbon_masterplan_review_prompt_20261213.md) | (교차 기술 자문 요청) WHT_DispFoldSolver 마스터 플랜 및 P0–P1 수치해석·아키텍처 교차 검토 (to Carbon) |
| 2026-10-18 | [`agent_work_packages_20261018.md`](agent_work_packages_20261018.md) | 에이전트 작업 패키지 P1~P6 (워크트리별 병렬 진행용) |
| 2026-09-10 | [`commercial_architecture_design_20260910.md`](commercial_architecture_design_20260910.md) | SOTA(최신 연구 동향) 반영 상용화 수준 3D 비선형 해석 아키텍처 및 구현 계획서 |
| 2026-08-31 | [`review_phase0_phase1_20260831.md`](review_phase0_phase1_20260831.md) | Phase 0 & Phase 1 구현 심층 코드 리뷰 (Abaqus 초월 과제 점검) |
| 2026-06-23 | [`implementation_plan_20260623.md`](implementation_plan_20260623.md) | JAX 기반 자가 접촉(Self-Contact) 및 적층 디스플레이 폴딩 해석 구현 계획 (갱신안) |
| 2026-06-22 | [`implementation_plan_20260622.md`](implementation_plan_20260622.md) | VTKHDF Exporter Implementation Plan |

## 관련 파일

- [`../docs/README.md`](../docs/README.md)
- [`../LESSONS_LEARNED.md`](../LESSONS_LEARNED.md)
- 그림 파일(`.png`)은 이 폴더와 하위 폴더에 있고, 쓰는 문서에서 연결합니다.

## scratch_20261218

- [`scratch_20261218/`](scratch_20261218/): 12-18 실험 기록(CPE4R·C3D10M 실험 로그 8개, C3D10M 역산·유한차분 진단 스크립트 2개). 루트에서 옮김.
