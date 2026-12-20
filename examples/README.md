# 예제 (examples)

폴딩 해석 예제와 시연 프로그램입니다. 처음 보신다면 첫 표부터 보세요.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 지금 기준이 되는 폴딩 예제

| 파일 | 하는 일 |
|---|---|
| [`ex12_abaqus_inp_plate_fold.py`](ex12_abaqus_inp_plate_fold.py) | 기준 예제. `.inp`를 읽어 2D 다층 패널을 한쪽 90도씩 접음 |
| [`gen_ex12_inp.py`](gen_ex12_inp.py) | 위 예제가 읽는 `.inp` 생성 |
| [`ex13_3d_display_plate_fold.py`](ex13_3d_display_plate_fold.py) | 3D 다층 180도 티어드롭 접힘 |
| [`ex13_unified_model_io.py`](ex13_unified_model_io.py) | 읽기, 왕복, 직접 생성 세 방식으로 같은 해석 실행 |
| [`ex12_rigid_plate_display_fold_corotational.py`](ex12_rigid_plate_display_fold_corotational.py) | 단일 재료 패널 + 강체 판 접힘 |
| [`DispFoldApp.py`](DispFoldApp.py) | 폴딩 해석 통합 실행 프로그램 |
| [`README_folding_model.md`](README_folding_model.md) | 폴딩 모델 설명 |

## 검증과 확인

| 파일 | 하는 일 |
|---|---|
| [`check_interlayer_shear.py`](check_interlayer_shear.py) | PSA 층의 미끄럼 확인 |
| [`eval_hinge_reactions.py`](eval_hinge_reactions.py) | 힌지 반력과 모멘트 평가 |
| [`verify_psa_shear_sensitivity.py`](verify_psa_shear_sensitivity.py) | PSA 전단 강성을 바꿔 가며 비교 |
| [`verify_theoretical_mechanics.py`](verify_theoretical_mechanics.py) | ex12의 반력과 모멘트 검증 |
| [`verify_two_point_bending_vs_ex13.py`](verify_two_point_bending_vs_ex13.py) | 2점 굽힘 문헌과 비교 |
| [`fd_jacobian_check.py`](fd_jacobian_check.py) | 접선 행렬을 수치 미분과 비교 |
| [`NODE_MOV_BC.py`](NODE_MOV_BC.py) | U자 굽힘 구속 진단 |
| [`test_lower_G.py`](test_lower_G.py) | PSA를 아주 무르게 했을 때 수렴 확인 |

## 보기와 그림

| 파일 | 하는 일 |
|---|---|
| [`view_ex13_pyvista.py`](view_ex13_pyvista.py) | ex13 결과 3D 보기 |
| [`launch_post_viewer.py`](launch_post_viewer.py) | 2D 결과 화면 프로그램 실행 |
| [`export_demo_png.py`](export_demo_png.py) | 접힘 그림 저장 |
| [`ex15_3d_viewer.py`](ex15_3d_viewer.py) | ex15 결과 보기 |
| [`ex15_visualize_multilayer.py`](ex15_visualize_multilayer.py) | ex15 그림 |
| [`plot_ex04.py`](plot_ex04.py) | ex04 그림 |

## 기능 시연

| 파일 | 하는 일 |
|---|---|
| [`run_abaqus_inp.py`](run_abaqus_inp.py) | `.inp` 실행 예 |
| [`ex14_3d_display_fold.py`](ex14_3d_display_fold.py) | 3D 판 회전으로 접기 |
| [`ex15_multilayer_thin_bar_fold.py`](ex15_multilayer_thin_bar_fold.py) | 3D 다층 얇은 막대 접기 |
| [`ex16_cae_smart_selection_demo.py`](ex16_cae_smart_selection_demo.py) | 영역 선택 |
| [`ex16_mpi_domain_decomposition_2d.py`](ex16_mpi_domain_decomposition_2d.py) | MPI 영역 분할 |
| [`ex17_cae_full_features_demo.py`](ex17_cae_full_features_demo.py) | CAE 기능 전체 |
| [`ex17_multi_step_branching_demo.py`](ex17_multi_step_branching_demo.py) | 여러 스텝과 분기 |
| [`ex04_cantilever_test.py`](ex04_cantilever_test.py) | 외팔보 굽힘 |
| [`gen_cantilever_bending_inp.py`](gen_cantilever_bending_inp.py) | 외팔보 `.inp` 생성 |
| [`mode_comparison.py`](mode_comparison.py) | 시간 적분 방식 비교 |
| [`profile_solver.py`](profile_solver.py) | 실행 시간 측정 |

## 예전 방식(참고용)

| 파일 | 하는 일 |
|---|---|
| [`ex03_display_fold.py`](ex03_display_fold.py) | 7층 패널 첫 예제. `ex03_optimized*`, `ex03_v*` 등은 이것의 개선 시도 |
| [`ex03_corotational_v4.py`](ex03_corotational_v4.py) | 공회전 요소로 한쪽 45도 접힘 |
| [`gen_ex03_inp.py`](gen_ex03_inp.py) | ex03의 `.inp` 생성 |
| [`ex06_rbe2_penalty.py`](ex06_rbe2_penalty.py) | 벌칙 스프링으로 힌지 구동 |
| [`ex07_rbe2_bc.py`](ex07_rbe2_bc.py) | 힌지 각도를 경계조건으로 구동 |
| [`ex08_rbe2_bc_buckle.py`](ex08_rbe2_bc_buckle.py) | 초기 결함을 준 힌지 구동 |
| [`ex11_rigid_plate_display_fold.py`](ex11_rigid_plate_display_fold.py) | **기준으로 쓰지 말 것**: 실패한 방식으로 판을 구동함(`AGENTS.md` 4.10) |
| [`ex13_3d_display_plate_fold_backup.py`](ex13_3d_display_plate_fold_backup.py) | ex13의 예전 사본 |

## 그 밖의 파이썬 파일

ex03의 여러 시도와 임시 확인용 파일입니다.

- [`_eas_block_verify.py`](_eas_block_verify.py)
- [`_eas_fs_verify.py`](_eas_fs_verify.py)
- [`_eas_verify.py`](_eas_verify.py)
- [`_jax_diag.py`](_jax_diag.py)
- [`_run_solver.py`](_run_solver.py)
- [`ex03_corotational_pure.py`](ex03_corotational_pure.py)
- [`ex03_optimized.py`](ex03_optimized.py)
- [`ex03_optimized_v2.py`](ex03_optimized_v2.py)
- [`ex03_optimized_v3-1.py`](ex03_optimized_v3-1.py)
- [`ex03_optimized_v3.py`](ex03_optimized_v3.py)
- [`ex03_rbe2_fea_folding.py`](ex03_rbe2_fea_folding.py)
- [`ex03_shell_v1.py`](ex03_shell_v1.py)
- [`ex03_v10_rbe2_spd.py`](ex03_v10_rbe2_spd.py)
- [`ex03_v4_rbe2_element.py`](ex03_v4_rbe2_element.py)
- [`ex03_v5_theta_bc.py`](ex03_v5_theta_bc.py)
- [`ex03_v6_prescribed_theta.py`](ex03_v6_prescribed_theta.py)
- [`ex03_v7_ul.py`](ex03_v7_ul.py)
- [`ex03_v8_j0_only.py`](ex03_v8_j0_only.py)
- [`ex03_v9_mesh_refined.py`](ex03_v9_mesh_refined.py)

## 검색어

폴딩, 접힘, 힌지, 티어드롭, 층간 미끄럼, 2점 굽힘, 외팔보, 그림, 뷰어

## 관련 파일

- [`../dispsolver/fold_model_config.py`](../dispsolver/fold_model_config.py)
- [`../example_disp_fold/README.md`](../example_disp_fold/README.md)
- [`../dev_log/ex12_fold_wall_root_cause_20261009.md`](../dev_log/ex12_fold_wall_root_cause_20261009.md)
