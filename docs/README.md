# 정식 문서

키워드 지원표, 요소 안내, 작업 꾸러미별 요구사항 문서(PRD)입니다. 날짜가 붙은 작업 기록은 `dev_log`에 있습니다.

> 파일 지도입니다(2026-12-20 작성). 각 파일의 첫머리 설명을 바탕으로 했습니다. 파일을 추가하거나 옮기면 이 표도 함께 고쳐 주세요.

## 파일

| 파일 | 하는 일 |
|---|---|
| [`abaqus_keyword_support.md`](abaqus_keyword_support.md) | Abaqus 키워드별 지원 여부. 도구가 자동으로 만듦 |
| [`element_suitability_guide_kr.md`](element_suitability_guide_kr.md) | 요소별 적합성 시험 결과와 선택 안내 |
| [`prd/P1-1_mortar_contact_and_3d_convergence.md`](prd/P1-1_mortar_contact_and_3d_convergence.md) | 모르타르 접촉 통합과 3D 수렴 |
| [`prd/P1-2_finite_sliding_friction.md`](prd/P1-2_finite_sliding_friction.md) | 대미끄럼 마찰과 접촉 출력 |
| [`prd/P1-3_variable_dof_csr.md`](prd/P1-3_variable_dof_csr.md) | 절점별 자유도 수가 다른 행렬 구조, 2D 기준점 회전 |
| [`prd/P2-1_cpe4h_hyperelastic_tl.md`](prd/P2-1_cpe4h_hyperelastic_tl.md) | CPE4H 대변형 초탄성과 90도 접힘 |
| [`prd/P5-1a_prescribed_temperature_thermal_strain.md`](prd/P5-1a_prescribed_temperature_thermal_strain.md) | 덱이 주는 온도장의 전달과 재료점 열변형(시임 합의 2026-12-22, 진행 중) |
| [`prd/_TEMPLATE_PRD.md`](prd/_TEMPLATE_PRD.md) | 요구사항 문서 양식 |

## 검색어

키워드 호환표, 요소 선택, PRD, 요구사항, 접촉, 마찰, 자유도

## 관련 파일

- [`../MASTER_PLAN.md`](../MASTER_PLAN.md)
- [`../dev_log/README.md`](../dev_log/README.md)
- [`../tools/abaqus_keyword_index/build_support_doc.py`](../tools/abaqus_keyword_index/build_support_doc.py)
