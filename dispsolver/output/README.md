# 결과 계산과 저장

응력, 변형률, 접촉 압력, 에너지 같은 출력값을 구하고 저장합니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 파일

| 파일 | 하는 일 |
|---|---|
| [`contact_fields.py`](contact_fields.py) | CPRESS, COPEN, CSTATUS, CSHEAR, CSLIP |
| [`field_data.py`](field_data.py) | 필드 출력 자료 구조 |
| [`history_data.py`](history_data.py) | 이력 출력과 에너지 기록 |
| [`manager.py`](manager.py) | 출력 요청과 실시간 저장을 조율 |
| [`odb.py`](odb.py) | Abaqus Odb 모양의 결과 묶음과 HDF5 저장 |
| [`peeq.py`](peeq.py) | 등가 소성변형률(PEEQ) 출력, 지원하지 않는 출력 변수 경고 |
| [`recovery2d.py`](recovery2d.py) | 2D 요소의 응력/변형률 계산 |
| [`recovery3d.py`](recovery3d.py) | 3D 요소의 응력, 변형률, 소성변형률, 에너지 계산 |
| [`requests.py`](requests.py) | 출력 요청과 출력 시점 |
| [`variables.py`](variables.py) | 출력 변수 이름 상수 |
| [`vtkhdf_writer.py`](vtkhdf_writer.py) | 해석 중 쓰는 VTKHDF 파일 |

## 검색어

응력 출력, S, E, LE, PEEQ, SENER, CPRESS, 이력 출력, ODB, VTKHDF, ParaView

## 관련 파일

- [`../postprocess/result_io.py`](../postprocess/result_io.py)
- [`../export/vtkhdf_exporter.py`](../export/vtkhdf_exporter.py)
- [`../contact/nodal_output.py`](../contact/nodal_output.py)
- [`../../dev_log/output_variables_p2_20261018.md`](../../dev_log/output_variables_p2_20261018.md)
