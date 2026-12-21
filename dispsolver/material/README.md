# 재료 모델

재료 법칙과 재료 번호표입니다. 3D 해석의 재료 계산 본체는 [`../material3d/numba_materials.py`](../material3d/numba_materials.py)에 있고, 2D 커널도 그것을 부릅니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 파일

| 파일 | 하는 일 |
|---|---|
| [`anisotropic_hyperelastic.py`](anisotropic_hyperelastic.py) | HGO 섬유 보강 초탄성 |
| [`anneal.py`](anneal.py) | `*ANNEAL TEMPERATURE` 경화 초기화 |
| [`arruda_boyce.py`](arruda_boyce.py) | Arruda-Boyce 8사슬 초탄성 |
| [`base.py`](base.py) | 초탄성 모델의 바탕 클래스(JAX 자동 미분) |
| [`bergstrom_boyce.py`](bergstrom_boyce.py) | Bergstrom-Boyce 점초탄성 |
| [`catalog.py`](catalog.py) | 재료 종류, 번호, 물성 배열의 단일 기준표 |
| [`creep_extended.py`](creep_extended.py) | 쌍곡사인 크리프와 Anand 점소성 |
| [`creep_numba.py`](creep_numba.py) | 거듭제곱 크리프 |
| [`damage_initiation.py`](damage_initiation.py) | 연성/Johnson-Cook 손상의 시작과 진행 |
| [`dependence_table.py`](dependence_table.py) | 온도와 필드 변수에 따른 물성표 보간 |
| [`expansion_hyper.py`](expansion_hyper.py) | 초탄성 재료의 열팽창 분리(2D) |
| [`factory.py`](factory.py) | 폴딩 설정의 재료 정의를 해석용 재료나 `.inp` 문장으로 바꿈 |
| [`forming_limit.py`](forming_limit.py) | 성형 한계(네킹) 판정 |
| [`frequency_viscoelastic.py`](frequency_viscoelastic.py) | 주파수 영역 점탄성 |
| [`linear_viscoelastic.py`](linear_viscoelastic.py) | 소변형 선형 점탄성과 온도 이동 |
| [`mooney_rivlin.py`](mooney_rivlin.py) | Mooney-Rivlin 초탄성 |
| [`mullins_damage.py`](mullins_damage.py) | Mullins 효과(Ogden-Roxburgh) |
| [`neohookean.py`](neohookean.py) | 압축성 네오후크 |
| [`neuber_glinka.py`](neuber_glinka.py) | 노치 소성 보정(후처리) |
| [`ogden.py`](ogden.py) | Ogden 초탄성 |
| [`orientation.py`](orientation.py) | 직교 이방성 강성과 재료 방향 회전 |
| [`plastic.py`](plastic.py) | 대변형 J2 소성(NumPy) |
| [`plastic_hardening.py`](plastic_hardening.py) | 이동/복합 경화 등 확장 소성 |
| [`plastic_jax.py`](plastic_jax.py) | J2 소성(JAX) |
| [`plasticity_hill.py`](plasticity_hill.py) | Hill48 이방성 소성 |
| [`rate_form_adapter.py`](rate_form_adapter.py) | 속도형 재료 법칙을 연결하는 틀. 아직 쓰는 재료 없음 |
| [`required.py`](required.py) | 재료별 필수 물성 검사(없으면 기본값 대신 오류) |
| [`resolve.py`](resolve.py) | 해석기가 재료를 (커널 번호, 물성 배열)로 바꾸는 유일한 곳 |
| [`response_interface.py`](response_interface.py) | 재료 응답의 공통 형식 |
| [`solver_thermal_adapter.py`](solver_thermal_adapter.py) | 열변형의 절점 힘 계산 |
| [`thermal_expansion.py`](thermal_expansion.py) | 열변형률 계산과 변형 분리 |
| [`type_tags.py`](type_tags.py) | 재료 종류 이름 상수 |
| [`van_der_waals.py`](van_der_waals.py) | 늘어남 한계가 있는 초탄성 |
| [`viscoelastic.py`](viscoelastic.py) | Prony + WLF 점탄성. 초탄성 재료를 감쌈 |
| [`yeoh.py`](yeoh.py) | Yeoh 초탄성 |

## 검색어

초탄성, 네오후크, 무니-리블린, 오그덴, Arruda-Boyce, 점탄성, Prony, WLF, 소성, 경화, 크리프, 손상, 콘크리트, Mullins, 열팽창, 이방성

## 관련 파일

- [`../material3d/numba_materials.py`](../material3d/numba_materials.py)
- [`../io/keywords/material.py`](../io/keywords/material.py)
- [`../../tests/test_material_catalog.py`](../../tests/test_material_catalog.py)
- [`../../dev_log/area_analysis_material_20260919.md`](../../dev_log/area_analysis_material_20260919.md)
