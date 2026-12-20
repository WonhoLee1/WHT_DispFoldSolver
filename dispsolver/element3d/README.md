# 3D 요소

`solver3d/dynamic3d.py`의 `DynamicSolver3D`가 쓰는 3D 요소입니다. `_numba` 파일이 실제 해석에 쓰이고, `_jax` 파일은 개발과 대조용입니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 파일

| 파일 | 하는 일 |
|---|---|
| [`base3d.py`](base3d.py) | 3D 요소의 바탕 클래스와 적분점 상태 |
| [`c3d10_jax.py`](c3d10_jax.py) | C3D10 10절점 사면체(JAX) |
| [`c3d10_numba.py`](c3d10_numba.py) | C3D10의 Numba판 |
| [`c3d10m_jax.py`](c3d10m_jax.py) | C3D10M 수정 사면체(JAX) |
| [`c3d10m_numba.py`](c3d10m_numba.py) | C3D10M. 특허 공식을 따르고 Abaqus 2024 LE 강성행렬과 대조함 |
| [`c3d20_numba.py`](c3d20_numba.py) | C3D20, C3D20R 20절점 육면체 |
| [`c3d4_anp_jax.py`](c3d4_anp_jax.py) | 절점 평균 압력 사면체(JAX) |
| [`c3d4_anp_numba.py`](c3d4_anp_numba.py) | 절점 평균 압력 사면체(Numba) |
| [`c3d4_jax.py`](c3d4_jax.py) | C3D4 4절점 사면체(JAX) |
| [`c3d4_numba.py`](c3d4_numba.py) | C3D4의 Numba판 |
| [`c3d6_jax.py`](c3d6_jax.py) | C3D6 쐐기(JAX) |
| [`c3d6_numba.py`](c3d6_numba.py) | C3D6 쐐기(Numba) |
| [`c3d8_corotational_numba.py`](c3d8_corotational_numba.py) | 공회전 B-bar C3D8. 재료 모델을 연결함 |
| [`c3d8_eas_jax.py`](c3d8_eas_jax.py) | EAS 육면체(JAX) |
| [`c3d8_eas_numba.py`](c3d8_eas_numba.py) | C3D8I 소변형(Numba) |
| [`c3d8_eas_tl_numba.py`](c3d8_eas_tl_numba.py) | C3D8I 대변형 9모드 EAS |
| [`c3d8_fbar_jax.py`](c3d8_fbar_jax.py) | F-bar 육면체(JAX) |
| [`c3d8_fbar_numba.py`](c3d8_fbar_numba.py) | F-bar 육면체(Numba) |
| [`c3d8_fbar_tl_numba.py`](c3d8_fbar_tl_numba.py) | F-bar 대변형 육면체 |
| [`c3d8_hybrid_numba.py`](c3d8_hybrid_numba.py) | C3D8H 하이브리드 |
| [`c3d8_numba.py`](c3d8_numba.py) | C3D8 기본 조립 커널 |
| [`c3d8_tl_numba.py`](c3d8_tl_numba.py) | C3D8 대변형(전체 라그랑주) |
| [`c3d8ih_numba.py`](c3d8ih_numba.py) | C3D8IH 비적합 모드 + 선형 압력 |
| [`c3d8r_numba.py`](c3d8r_numba.py) | C3D8R 1점 적분과 모래시계 제어 |
| [`cr_generic_3d.py`](cr_generic_3d.py) | 소변형 커널을 대회전에 쓰게 하는 공통 공회전 처리 |
| [`cr_wrapper_3d.py`](cr_wrapper_3d.py) | C3D8I, C3D8H 등의 공회전 처리 |
| [`emcs_kernels3d.py`](emcs_kernels3d.py) | 에너지-운동량 보존 동해석 커널 |
| [`hyperelastic_eas_numba.py`](hyperelastic_eas_numba.py) | 비적합 모드 대변형 초탄성 요소(2D/3D) |
| [`hyperelastic_tl_numba.py`](hyperelastic_tl_numba.py) | 2D/3D 공용 대변형 초탄성 요소 |
| [`initial_stress3d.py`](initial_stress3d.py) | 초기 응력이 만드는 내력 |
| [`solid_shell_numba.py`](solid_shell_numba.py) | 8절점 솔리드 쉘(ANS+EAS) |

## 검색어

C3D8, C3D8I, C3D8H, C3D8IH, C3D8R, C3D4, C3D10, C3D10M, C3D20, C3D6, F-bar, EAS, 초탄성, EMCS, 공회전

## 관련 파일

- [`../model/element_catalog.py`](../model/element_catalog.py)
- [`../solver3d/dynamic3d.py`](../solver3d/dynamic3d.py)
- [`../element2d/README.md`](../element2d/README.md)
- [`../../benchmark_element/README.md`](../../benchmark_element/README.md)
- [`../../tests/test_c3d10m_abaqus.py`](../../tests/test_c3d10m_abaqus.py)
