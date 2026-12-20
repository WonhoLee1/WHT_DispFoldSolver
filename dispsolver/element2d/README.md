# 2D 요소(새 해석기용)

`solver2d/dynamic2d.py`의 `DynamicSolver2D`가 쓰는 Numba 2D 요소입니다. 이름은 Abaqus 요소 이름을 따릅니다. 어떤 요소에 어떤 커널을 쓰는지는 `model/element_catalog.py`가 정합니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 파일

| 파일 | 하는 일 |
|---|---|
| [`base2d.py`](base2d.py) | 2D 요소의 바탕 클래스와 적분점 상태 |
| [`coh2d4_numba.py`](coh2d4_numba.py) | COH2D4 응집 요소(접착층 벌어짐) |
| [`cpe3_numba.py`](cpe3_numba.py) | CPE3 3절점 삼각형 |
| [`cpe4_cr_numba.py`](cpe4_cr_numba.py) | 대회전용 공회전 CPE4 |
| [`cpe4_numba.py`](cpe4_numba.py) | CPE4와 축대칭 CAX4 |
| [`cpe4h_numba.py`](cpe4h_numba.py) | CPE4H 변위-압력 혼합 |
| [`cpe4i_numba.py`](cpe4i_numba.py) | CPE4I 비적합 모드 |
| [`cpe4ih_numba.py`](cpe4ih_numba.py) | CPE4IH 비적합 모드 + 선형 압력 |
| [`local_line_search.py`](local_line_search.py) | 비적합 모드 요소 안 Newton 반복의 선탐색(2D, 3D, 응력 출력 공용) |
| [`cpe4r_numba.py`](cpe4r_numba.py) | CPE4R 1점 적분과 모래시계 제어 |
| [`cpe6_numba.py`](cpe6_numba.py) | CPE6 6절점 삼각형 |
| [`cpe6m_hyperelastic_numba.py`](cpe6m_hyperelastic_numba.py) | CPE6M 대변형 초탄성 |
| [`cpe6m_numba.py`](cpe6m_numba.py) | CPE6M 수정 6절점 삼각형 |
| [`cpe8_numba.py`](cpe8_numba.py) | CPE8, CPE8R 8절점 사각형 |
| [`cps4r_numba.py`](cps4r_numba.py) | CPS4R 평면 응력 |
| [`cr_generic_2d.py`](cr_generic_2d.py) | 소변형 커널을 대회전에 쓰게 하는 공통 공회전 처리 |
| [`cr_wrapper_2d.py`](cr_wrapper_2d.py) | CPE4I, CPE4H 등의 공회전 처리 |
| [`initial_stress2d.py`](initial_stress2d.py) | 초기 응력이 만드는 내력 |
| [`t2d2_numba.py`](t2d2_numba.py) | T2D2 트러스 |

## 검색어

CPE3, CPE4, CPE4R, CPE4I, CPE4H, CPE4IH, CPE6, CPE6M, CPE8, CPS4R, CAX4, COH2D4, T2D2, 모래시계, 비적합 모드

## 관련 파일

- [`../model/element_catalog.py`](../model/element_catalog.py)
- [`../solver2d/dynamic2d.py`](../solver2d/dynamic2d.py)
- [`../element3d/README.md`](../element3d/README.md)
- [`../../tests/test_2d_elements.py`](../../tests/test_2d_elements.py)
- [`../../docs/element_suitability_guide_kr.md`](../../docs/element_suitability_guide_kr.md)
