# 2D 요소(기존 해석기용)

`solver/dynamic.py`의 `DynamicSolver`가 쓰는 2D 요소입니다. JAX판(개발용)과 Numba판(속도용)이 짝을 이룹니다. 새 2D 해석기의 요소는 `element2d`에 있습니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 파일

| 파일 | 하는 일 |
|---|---|
| [`cpe4_jax.py`](cpe4_jax.py) | Abaqus CPE4: 완전 적분, 체적만 감차 적분 |
| [`cpe4r_jax.py`](cpe4r_jax.py) | Abaqus CPE4R: 1점 적분, 모래시계 제어, J2 소성 |
| [`kinematics/frame.py`](kinematics/frame.py) | 모든 값이 어느 형상 기준인지 기록하고 내력을 한곳에서 계산 |
| [`q4.py`](q4.py) | B-bar Q4 요소(NumPy) |
| [`q4_corotational_eas.py`](q4_corotational_eas.py) | 공회전 + EAS Q4(NumPy) |
| [`q4_corotational_eas_jax.py`](q4_corotational_eas_jax.py) | 공회전 + EAS Q4(JAX) |
| [`q4_corotational_jax.py`](q4_corotational_jax.py) | 공회전 Q4와 J2 소성(JAX) |
| [`q4_corotational_sri_j2_numba.py`](q4_corotational_sri_j2_numba.py) | 공회전 + 선택 감차 적분 + J2의 Numba판 |
| [`q4_eas.py`](q4_eas.py) | Simo-Rifai EAS Q4(NumPy) |
| [`q4_eas_jax.py`](q4_eas_jax.py) | EAS Q4의 JAX판 |
| [`q4_eas_numba.py`](q4_eas_numba.py) | EAS Q4 + J2 소성의 Numba판 |
| [`q4_hybrid_jax.py`](q4_hybrid_jax.py) | 압력을 따로 푸는 하이브리드 Q4(JAX) |
| [`q4_hybrid_numba.py`](q4_hybrid_numba.py) | 하이브리드 Q4의 Numba판 |
| [`q4_jax.py`](q4_jax.py) | Q4 형상함수와 B 행렬(JAX) |
| [`q4_numba.py`](q4_numba.py) | Q4 B-bar 등 2D 조립 커널(Numba) |
| [`q4_plastic_numba.py`](q4_plastic_numba.py) | J2 소성 응력 계산(Numba) |
| [`q4_reduced_jax.py`](q4_reduced_jax.py) | 1점 적분 Q4와 Flanagan-Belytschko 모래시계 제어 |
| [`q4_sri_hybrid_jax.py`](q4_sri_hybrid_jax.py) | 선택 감차 적분 + 일정 압력 하이브리드(JAX) |
| [`q4_sri_hybrid_numba.py`](q4_sri_hybrid_numba.py) | 위 요소의 Numba판 |
| [`q4_sri_jax.py`](q4_sri_jax.py) | 선택 감차 적분 Q4. 자체 요소이며 Abaqus 요소가 아님 |
| [`q4_sri_numba.py`](q4_sri_numba.py) | 선택 감차 적분 Q4의 Numba판 |
| [`q4_up_jax.py`](q4_up_jax.py) | Q1P0 하이브리드(에너지 방식, JAX) |
| [`q4_visco_eas_jax.py`](q4_visco_eas_jax.py) | PSA용 CPE4I/CPE4IH 상당 점탄성 요소(JAX) |
| [`q4_visco_eas_numba.py`](q4_visco_eas_numba.py) | 점탄성 CPE4I의 Numba판 |
| [`q4_visco_hybrid.py`](q4_visco_hybrid.py) | 소변형 선형 점탄성 Q1P0 요소 |
| [`q4_visco_hybrid_fs_jax.py`](q4_visco_hybrid_fs_jax.py) | 대변형 F-bar 점탄성 Q4(JAX) |
| [`q4_visco_hybrid_jax.py`](q4_visco_hybrid_jax.py) | 소변형 선형 점탄성 Q1P0의 JAX판 |
| [`q4_visco_hybrid_reduced_jax.py`](q4_visco_hybrid_reduced_jax.py) | CPE4RH 상당 요소(JAX) |
| [`q4_visco_hybrid_reduced_numba.py`](q4_visco_hybrid_reduced_numba.py) | CPE4RH의 Numba판 |
| [`q4_visco_hybrid_simo_numba.py`](q4_visco_hybrid_simo_numba.py) | 대변형 점탄성 F-bar 요소의 Numba판 |
| [`q4_visco_hybrid_up_numba.py`](q4_visco_hybrid_up_numba.py) | CPE4H(변위-압력 혼합)의 Numba판 |
| [`q4_visco_simo_fs_jax.py`](q4_visco_simo_fs_jax.py) | 바탕 초탄성 법칙을 바꿀 수 있는 대변형 점탄성 요소(JAX) |
| [`rbe2.py`](rbe2.py) | RBE2 힌지 요소(NumPy) |
| [`rbe2_jax.py`](rbe2_jax.py) | RBE2 힌지 요소(JAX) |
| [`shell_2d_jax.py`](shell_2d_jax.py) | 얇은 층용 2D 쉘/보 요소(JAX) |
| [`t3.py`](t3.py) | F-bar 3절점 삼각형 요소 |

## 검색어

CPE4, CPE4R, CPE4I, CPE4H, CPE4IH, CPE4RH, EAS, SRI, 공회전, 하이브리드, 점탄성 요소, RBE2, JAX

## 관련 파일

- [`../element2d/README.md`](../element2d/README.md)
- [`../solver/dynamic.py`](../solver/dynamic.py)
- [`../../tests/element_contract/test_contract.py`](../../tests/element_contract/test_contract.py)
- [`../../dev_log/area_analysis_element_20260919.md`](../../dev_log/area_analysis_element_20260919.md)
