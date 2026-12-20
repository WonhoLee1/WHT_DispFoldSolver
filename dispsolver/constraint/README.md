# 2D 구속과 접촉

2D 해석에서 부품을 묶거나(타이, RBE2 강체 연결) 서로 닿게 하는(접촉) 구속 조건 모음입니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 파일

| 파일 | 하는 일 |
|---|---|
| [`base.py`](base.py) | 라그랑주 승수 구속의 공통 바탕 클래스 |
| [`contact_jax.py`](contact_jax.py) | JAX로 만든 2D 벌칙 자기 접촉 |
| [`dual_mortar_contact.py`](dual_mortar_contact.py) | 2D 면 대 면 듀얼 모르타르와 Nitsche 접촉 |
| [`finite_sliding_mortar2d.py`](finite_sliding_mortar2d.py) | 2D 대미끄럼 모르타르 접촉과 쿨롱 마찰. 계산은 3D 클래스를 빌려 씀 |
| [`penalty_hinge.py`](penalty_hinge.py) | 벌칙 방식 힌지. 절점이 겹쳐 있어도 동작 |
| [`rbe2.py`](rbe2.py) | 라그랑주 승수 방식 RBE2 힌지 |
| [`rbe2_condensed.py`](rbe2_condensed.py) | 종속 자유도를 정확히 소거하는 RBE2. ex12의 판 구동에 사용 |
| [`rigid_segment_contact2d.py`](rigid_segment_contact2d.py) | 회전하는 강체 판 윗면과의 무마찰 벌칙 접촉 |
| [`spring_hinge.py`](spring_hinge.py) | 스프링(벌칙)으로 회전을 구동하는 힌지 |
| [`surface_contact2d.py`](surface_contact2d.py) | 절점 대 해석적 강체 직선 접촉 |
| [`surface_contact2d_deformable.py`](surface_contact2d_deformable.py) | 변형체끼리의 2D 절점 대 선분 접촉. 법선을 평균해 부드럽게 함 |
| [`surface_tie.py`](surface_tie.py) | 벌칙 방식 2D 면 타이 |
| [`surface_tie_unified.py`](surface_tie_unified.py) | Abaqus Python API 모양의 타이 생성 함수 `SurfaceTie` |
| [`tie.py`](tie.py) | 가장 가까운 절점끼리 묶는 단순 타이 |

## 검색어

타이, TIE, RBE2, 강체, 힌지, 2D 접촉, 모르타르, 마찰, 자기 접촉, plate contact

## 관련 파일

- [`../constraint3d/README.md`](../constraint3d/README.md)
- [`../contact/README.md`](../contact/README.md)
- [`../model/README.md`](../model/README.md)
- [`../../dev_log/area_analysis_constraint_20260919.md`](../../dev_log/area_analysis_constraint_20260919.md)
