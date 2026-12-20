# 3D 구속과 접촉

3D 접촉 클래스와 타이, 그리고 접촉이 함께 쓰는 강성, 압력 법칙, 증강 라그랑주 규칙을 담습니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 파일

| 파일 | 하는 일 |
|---|---|
| [`augmentation.py`](augmentation.py) | 증강 라그랑주의 침투 허용치와 승수 갱신 배율(`*CONTACT CONTROLS`) |
| [`contact_geometry.py`](contact_geometry.py) | 접촉 형상 규칙: 소/대미끄럼 구분, 가장 가까운 점 찾기 |
| [`contact_stiffness.py`](contact_stiffness.py) | 요소 강성에서 접촉 강성을 자동으로 정함 |
| [`dual_mortar_clipping3d.py`](dual_mortar_clipping3d.py) | 격자가 맞지 않는 면을 다각형으로 잘라 적분하는 듀얼 모르타르 |
| [`finite_sliding_mortar3d.py`](finite_sliding_mortar3d.py) | 대미끄럼 3D 모르타르 접촉. 겹침을 매번 다시 계산하고 접선은 정확한 미분 |
| [`interference.py`](interference.py) | `*CONTACT INTERFERENCE`: 초기 겹침을 스텝 동안 서서히 해소 |
| [`nitsche_contact3d.py`](nitsche_contact3d.py) | 승수 없는 대칭 Nitsche 접촉 |
| [`pressure_overclosure.py`](pressure_overclosure.py) | 압력-침투 법칙: 강성, 비선형 벌칙, 선형, 지수 |
| [`rbe3_distributing3d.py`](rbe3_distributing3d.py) | RBE3 분포 구속: 기준점 이동을 종속 절점의 가중 평균에 벌칙으로 묶음(회전은 제외) |
| [`surface_contact3d.py`](surface_contact3d.py) | 절점 대 해석적 강체 평면 접촉 |
| [`surface_contact3d_deformable.py`](surface_contact3d_deformable.py) | 변형체끼리의 3D 절점 대 면 접촉 |
| [`surface_contact3d_s2s.py`](surface_contact3d_s2s.py) | 면 대 면 듀얼 모르타르 접촉(1단계) |
| [`surface_tie3d.py`](surface_tie3d.py) | 벌칙 방식 3D 면 타이 |

## 검색어

3D 접촉, 모르타르, Nitsche, 증강 라그랑주, 침투 허용치, 접촉 강성, 압력-침투 법칙, 간섭, RBE3

## 관련 파일

- [`../contact/README.md`](../contact/README.md)
- [`../constraint/README.md`](../constraint/README.md)
- [`../model/contact_catalog.py`](../model/contact_catalog.py)
- [`../../docs/prd/P1-1_mortar_contact_and_3d_convergence.md`](../../docs/prd/P1-1_mortar_contact_and_3d_convergence.md)
- [`../../docs/prd/P1-2_finite_sliding_friction.md`](../../docs/prd/P1-2_finite_sliding_friction.md)
