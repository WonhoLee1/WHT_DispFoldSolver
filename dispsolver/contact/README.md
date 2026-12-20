# 접촉 탐색과 공용 계산

무엇이 어디에 닿는지 찾는 탐색 트리, 일반 접촉, 2D/3D가 함께 쓰는 모르타르 형상 계산을 담습니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 파일

| 파일 | 하는 일 |
|---|---|
| [`bvh_tree3d.py`](bvh_tree3d.py) | 3D 충돌 탐색용 동적 경계 상자 트리 |
| [`contact_auto_tuner.py`](contact_auto_tuner.py) | 접촉이 수렴하지 않거나 떨릴 때 값을 조정하고 권장하는 기능 |
| [`contact_solver.py`](contact_solver.py) | JAX 자동 미분 벌칙 절점 대 선분 접촉 |
| [`contact_surface.py`](contact_surface.py) | 2D/3D 격자의 바깥면을 자동으로 찾아 접촉면을 만듦 |
| [`flat_bvh_tree3d.py`](flat_bvh_tree3d.py) | 배열로 펼친 빠른 탐색 트리(Morton)와 다각형 자르기 커널 |
| [`general_contact3d.py`](general_contact3d.py) | Abaqus 방식 일반 접촉(ALL EXTERIOR, 부품 제외) |
| [`general_contact_numba.py`](general_contact_numba.py) | 일반 접촉의 세부 판정과 조립 Numba 커널 |
| [`mortar_kernel3d.py`](mortar_kernel3d.py) | 3D 모르타르 형상 계산을 한곳에 모은 커널(D, M, 가중 간격) |
| [`nodal_output.py`](nodal_output.py) | 접촉 클래스가 절점 접촉 결과를 내놓는 약속된 형식 |
| [`tie_weights.py`](tie_weights.py) | `*TIE`의 종속 절점 가중치 계산 |

## 검색어

일반 접촉, General Contact, BVH, 충돌 탐색, 모르타르 커널, CPRESS, COPEN, 접촉 자동 조정, 타이 가중치

## 관련 파일

- [`../constraint3d/README.md`](../constraint3d/README.md)
- [`../constraint/README.md`](../constraint/README.md)
- [`../output/contact_fields.py`](../output/contact_fields.py)
- [`../../dev_log/contact_development_report_20260915.md`](../../dev_log/contact_development_report_20260915.md)
