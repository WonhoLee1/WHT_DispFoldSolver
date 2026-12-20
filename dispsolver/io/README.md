# Abaqus 입력 파일(.inp) 읽기

`.inp` 파일을 잘라 읽고, 키워드를 해석해 `model` 객체로 만듭니다. 입력 오류 안내와 `.sta`/`.msg` 기록도 여기 있습니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 파일

| 파일 | 하는 일 |
|---|---|
| [`abaqus_lexer.py`](abaqus_lexer.py) | 텍스트를 키워드 묶음으로 자름 |
| [`abaqus_reader.py`](abaqus_reader.py) | 키워드 묶음으로 Model을 만드는 본체 |
| [`cae_logger.py`](cae_logger.py) | `.sta`, `.msg` 기록 |
| [`diagnostics.py`](diagnostics.py) | 입력 문제를 모으는 단일 통로 |
| [`error_report.py`](error_report.py) | 입력 오류를 줄 번호와 올바른 형식으로 보여 줌 |
| [`keyword_base.py`](keyword_base.py) | 쉼표로 나뉜 데이터 줄을 표로 바꾸는 도구 |
| [`keyword_index.py`](keyword_index.py) | Abaqus가 정의한 키워드와 매개변수 목록 조회 |
| [`keyword_registry.py`](keyword_registry.py) | 이 프로그램이 지원하는 키워드 등록소 |
| [`keywords/interaction.py`](keywords/interaction.py) | `*TIE`, `*RIGID BODY`, `*CONTACT PAIR`, 접촉 성질, 간섭 |
| [`keywords/loads.py`](keywords/loads.py) | `*CLOAD`, `*DLOAD`, `*DSLOAD` |
| [`keywords/material.py`](keywords/material.py) | 재료 키워드 전체 |
| [`keywords/mesh.py`](keywords/mesh.py) | `*NSET`, `*ELSET`, `*SURFACE` |
| [`keywords/p0_2.py`](keywords/p0_2.py) | `*AMPLITUDE` |
| [`keywords/restart_kw.py`](keywords/restart_kw.py) | `*RESTART` |
| [`keywords/scope.py`](keywords/scope.py) | `*PART`, `*ASSEMBLY`, `*INSTANCE`와 그 끝 |
| [`keywords/sections.py`](keywords/sections.py) | `*SOLID SECTION`, `*SHELL SECTION`, `*COHESIVE SECTION`, `*SECTION CONTROLS` |
| [`keywords/solution.py`](keywords/solution.py) | `*CONTROLS`와 접촉 안정화 |
| [`keywords/springs.py`](keywords/springs.py) | `*SPRING`과 감쇠기 |
| [`keywords/steps.py`](keywords/steps.py) | `*STEP`, `*STATIC`, `*DYNAMIC`, `*BOUNDARY` |
| [`legacy_adapter.py`](legacy_adapter.py) | 새 Model을 예전 ex12, ex13이 쓰는 형식으로 바꿈 |
| [`schema.py`](schema.py) | 키워드의 매개변수와 데이터 줄을 선언하는 틀 |

## 검색어

inp, 키워드, 파서, 입력 오류, sta 파일, msg 파일, *STEP, *MATERIAL, *CONTACT PAIR, *RESTART

## 관련 파일

- [`../model/README.md`](../model/README.md)
- [`../../docs/abaqus_keyword_support.md`](../../docs/abaqus_keyword_support.md)
- [`../../benchmark_inp/README.md`](../../benchmark_inp/README.md)
- [`../../dev_log/design_inp_pipeline_20261005.md`](../../dev_log/design_inp_pipeline_20261005.md)
