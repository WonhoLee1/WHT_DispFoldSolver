# 입력 파일 모음 (benchmark_inp)

Abaqus `.inp` 파일 모음입니다. 파일이 많아 묶음으로만 설명합니다. 전체를 읽어 보는 회귀 시험은 [`../tests/inp_corpus/test_corpus_baseline.py`](../tests/inp_corpus/test_corpus_baseline.py)입니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 묶음

| 폴더 | `.inp` 수 | 내용 |
|---|---|---|
| 최상위 | 11 | 손으로 만든 작은 기본 문제 |
| [`official`](official) | 19 | Abaqus 공식 벤치마크 |
| [`phase2_methodology`](phase2_methodology) | 6 | 접촉 중심 종합 문제 6개와 생성, 확인, 그림 프로그램 |
| [`verification`](verification) | 1859 | Abaqus 검증 매뉴얼 입력 파일 |

## 최상위 파일

- [`assembly_rotated_2d.inp`](assembly_rotated_2d.inp)
- [`cantilever_2d.inp`](cantilever_2d.inp)
- [`cantilever_moment_2d.inp`](cantilever_moment_2d.inp)
- [`contact_2block_2d.inp`](contact_2block_2d.inp)
- [`cook_2d_coarse.inp`](cook_2d_coarse.inp)
- [`cook_3d_coarse.inp`](cook_3d_coarse.inp)
- [`cube_c3d8.inp`](cube_c3d8.inp)
- [`gen_official_decks.py`](gen_official_decks.py)
- [`patch_2d.inp`](patch_2d.inp)
- [`shear_2d.inp`](shear_2d.inp)
- [`tensile_bar_3d.inp`](tensile_bar_3d.inp)
- [`thick_cylinder_2d.inp`](thick_cylinder_2d.inp)
- [`verification_joblist.txt`](verification_joblist.txt)

## official

- [`official/anisoplate_s9r5_orient_sect.inp`](official/anisoplate_s9r5_orient_sect.inp)
- [`official/beamgap.inp`](official/beamgap.inp)
- [`official/compositeshells_c3d20r.inp`](official/compositeshells_c3d20r.inp)
- [`official/concreteslump_beta30.inp`](official/concreteslump_beta30.inp)
- [`official/cook_2d.inp`](official/cook_2d.inp)
- [`official/cook_3d.inp`](official/cook_3d.inp)
- [`official/elasticsheet_cps8r_biderman.inp`](official/elasticsheet_cps8r_biderman.inp)
- [`official/eref3ksg.inp`](official/eref3ksg.inp)
- [`official/hertzcontact_2d_rsurf.inp`](official/hertzcontact_2d_rsurf.inp)
- [`official/inventory.py`](official/inventory.py)
- [`official/joblist.txt`](official/joblist.txt)
- [`official/neckingtensilebar_cax4r.inp`](official/neckingtensilebar_cax4r.inp)
- [`official/nlgeocantilever_c3d8_coarse.inp`](official/nlgeocantilever_c3d8_coarse.inp)
- [`official/nlgeocantilever_c3d8i_coarse.inp`](official/nlgeocantilever_c3d8i_coarse.inp)
- [`official/nlgeocantilever_c3d8r_coarse_eh.inp`](official/nlgeocantilever_c3d8r_coarse_eh.inp)
- [`official/pipecrushing_cpe4i.inp`](official/pipecrushing_cpe4i.inp)
- [`official/radstr_holcyl_cax4r.inp`](official/radstr_holcyl_cax4r.inp)
- [`official/roofsnapthrough_s4r.inp`](official/roofsnapthrough_s4r.inp)
- [`official/rubberdisk_cax4ih_poly.inp`](official/rubberdisk_cax4ih_poly.inp)
- [`official/thickcompcyl_8el.inp`](official/thickcompcyl_8el.inp)
- [`official/unifcollapspipe_str_elbelem.inp`](official/unifcollapspipe_str_elbelem.inp)

## phase2_methodology

번호별로 `gen_`(생성), `verify_`(확인), `run_benchmark_matrix_`(조건별 실행), `view_`/`export_`(보기) 파일이 있습니다.

| 번호 | 문제 | 입력 파일 |
|---|---|---|
| 01 | 헤르츠 롤러와 판 접촉(3D) | [`01_hertz_roller_plate_3d.inp`](phase2_methodology/01_hertz_roller_plate_3d.inp) |
| 02 | 원통과 블록 마찰 접촉(2D) | [`02_elastic_block_cylinder_friction_2d.inp`](phase2_methodology/02_elastic_block_cylinder_friction_2d.inp) |
| 03 | 소성 압입(2D) | [`03_punch_indentation_plastic_2d.inp`](phase2_methodology/03_punch_indentation_plastic_2d.inp) |
| 04 | 고무 씰 압축(3D) | [`04_elastomer_seal_compression_3d.inp`](phase2_methodology/04_elastomer_seal_compression_3d.inp) |
| 05 | 기어 이 대미끄럼(2D) | [`05_gear_tooth_finite_sliding_2d.inp`](phase2_methodology/05_gear_tooth_finite_sliding_2d.inp) |
| 06 | 볼트 체결과 개스킷 플랜지(3D) | [`06_bolt_preload_gasket_flange_3d.inp`](phase2_methodology/06_bolt_preload_gasket_flange_3d.inp) |

## verification

이름 앞글자별 개수입니다. `cdp`로 시작하는 파일은 콘크리트 손상 소성 문제입니다. 나머지 약자의 뜻은 Abaqus 검증 매뉴얼에서 확인하세요.

`ec` 139, `dam` 115, `mde` 97, `mar` 87, `vis` 58, `cdp` 54, `fvd` 54, `x` 54, `eca` 49, `mpl` 46, `mce` 45, `mmo` 43, `mme` 38, `ece` 37, `ecn` 32, `ecg` 28, `mvh` 28, `xx` 27, `eb` 24, `mhe` 23, `mhv` 23, `ecs` 22, `mhg` 22, `mbb` 21, `mco` 20

## 검색어

inp, Abaqus 공식 예제, 검증 매뉴얼, 헤르츠, 마찰, 압입, 고무 씰, 기어, 볼트, 콘크리트

## 관련 파일

- [`../dispsolver/io/README.md`](../dispsolver/io/README.md)
- [`../tools/inp_corpus/sweep.py`](../tools/inp_corpus/sweep.py)
- [`../dev_log/official_benchmark_audit_20260928.md`](../dev_log/official_benchmark_audit_20260928.md)
