# 해석 모델 객체(Abaqus CAE 구조)

부품, 조립, 스텝, 하중, 접촉 정의 등 Abaqus와 같은 구조의 모델 객체입니다. 요소와 접촉을 어떤 계산 코드로 보낼지 정하는 기준표도 있습니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 파일

| 파일 | 하는 일 |
|---|---|
| [`amplitude.py`](amplitude.py) | 시간에 따른 하중 곡선 |
| [`assembly.py`](assembly.py) | 조립과 전체 격자로 펼치기 |
| [`base.py`](base.py) | 좌표 변환 등 공통 도구 |
| [`bc.py`](bc.py) | 변위, 속도, 사용자 함수 경계조건 |
| [`bind.py`](bind.py) | 모델이 가리키는 이름(세트, 재료 등)을 한 번에 확인 |
| [`constraint.py`](constraint.py) | 강체, 타이, 커플링 등 구속 정의 |
| [`contact_catalog.py`](contact_catalog.py) | 접촉 정의를 어떤 접촉 클래스로 실행할지 정하는 표 |
| [`control.py`](control.py) | `*CONTROLS` 값: 수렴 허용치, 증분, 선탐색 |
| [`dof_map.py`](dof_map.py) | 절점마다 다른 자유도 수를 다루는 번호표 |
| [`element_catalog.py`](element_catalog.py) | 요소 이름별로 어떤 커널을 쓸지 정하는 단일 기준표 |
| [`instance.py`](instance.py) | 부품 인스턴스 |
| [`interaction.py`](interaction.py) | 접촉 성질, 접촉쌍, 일반 접촉 정의 |
| [`load.py`](load.py) | 집중 하중, 압력, 중력 등 |
| [`material.py`](material.py) | 모델용 재료 정의 |
| [`model.py`](model.py) | 최상위 Model |
| [`names.py`](names.py) | 대소문자를 가리지 않는 이름표 |
| [`nodal_transform.py`](nodal_transform.py) | `*TRANSFORM` 절점 좌표계 |
| [`part.py`](part.py) | 부품과 단면 배정 |
| [`regions.py`](regions.py) | 이름으로 적은 영역을 절점/요소 번호로 바꿈 |
| [`section.py`](section.py) | 단면, 재료 방향, `SectionControls` |
| [`sensor.py`](sensor.py) | 해석 중 감시와 제어 |
| [`set.py`](set.py) | 절점/요소/면 세트와 통합 `GeneralSet` |
| [`step.py`](step.py) | 스텝과 스텝별 조건 변화 |
| [`step_plan.py`](step_plan.py) | 스텝의 하중과 경계조건을 해석 직전에 한 번 정리 |

## 검색어

Model, Part, Assembly, Step, 경계조건, 하중, 세트, 요소 카탈로그, 접촉 카탈로그, 자유도 번호, *CONTROLS, *TRANSFORM

## 관련 파일

- [`../io/README.md`](../io/README.md)
- [`../solver/README.md`](../solver/README.md)
- [`../element2d/README.md`](../element2d/README.md)
- [`../element3d/README.md`](../element3d/README.md)
- [`../../dev_log/commercial_cae_architecture_20260912.md`](../../dev_log/commercial_cae_architecture_20260912.md)
