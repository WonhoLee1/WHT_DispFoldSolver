# PRD: `<패키지 ID>` — <기능/작업명>

- **패키지 ID**: `<P1-X>`
- **작성일**: `YYYY-MM-DD`
- **관련 ADR**: [MASTER_PLAN.md §4.1](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/MASTER_PLAN.md) (`ADR-QX`)
- **도메인 어휘**: [GLOSSARY.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GLOSSARY.md)
- **슬라이스 전략**: `Vertical Slice` | `Expand–Contract`
- **Seam 합의 상태**: `대기` (`승인: YYYY-MM-DD`)
- **상태**: `초안 (Seam 합의 대기)` | `TDD 진행 중` | `Gate 4 리뷰 중` | `완료`

---

## 1. 배경

- 해결하려는 물리적·수치적·아키텍처 문제와 Abaqus 동등성 목표를 서술한다.
- 이 작업이 전체 로드맵(`P0 → P5`)에서 어떤 후속 작업의 선행 조건인지 명시한다.

---

## 2. 코드 실측 현황

> **필수 원칙**: 모든 파일 경로·라인 번호·동작은 직접 열람(`read_file`)으로 검증한 사실만 기재한다. 특히 **이중 실행 경로(Dual Execution Paths)** (예: Python `Model.create_solver2d/3d` vs `.inp`/`MultiStepExecutor`의 `step_plan.lower_step`) 존재 여부를 반드시 확인한다([`LESSONS_LEARNED.md`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/LESSONS_LEARNED.md) #1).

- **현행 진입점 / 경로 A**: `<파일#라인>` — 동작 요약
- **현행 진입점 / 경로 B**: `<파일#라인>` — 동작 요약
- **기존 한계 / 결함**: `<파일#라인>` — 실측 증상

---

## 3. 요구사항 (`R1..Rn`)

- **R1.** <검증 가능한 외부 동작 요구사항 1>
- **R2.** <검증 가능한 외부 동작 요구사항 2>
- **R3.** <오류/거부 경로 및 침묵 폴백 금지 요구사항>
- **R4.** <기존 스위트 무회귀 및 성능/메모리 제약 요구사항>

---

## 4. 비범위 (Non-Goals)

- 이번 패키지에서 의도적으로 다루지 않는 항목과 이관 대상(`PX-Y`)을 명시하여 스코프 크립을 차단한다.

---

## 5. Deep-Module 경계 및 TDD 시임(Seam) 표

> **사전 합의 규칙 (`tdd` 스킬)**: 내부 협력자 모킹 및 동어반복(Tautological) 단언을 금지한다. 실제 리더·모델·솔버를 사용한다. **아래 시임 표가 사용자에게 사전 합의되기 전에는 테스트 코드를 단 1줄도 작성하지 않는다.**

| 시임 ID | 공개 경계 (Module / Interface) | 포착하는 것 (Catches) | 놓치는 것 (Misses) | 독립 기대값 출처 (Independent Oracle) |
|---|---|---|---|---|
| **S1** | `<Public Interface / Seam>` | <무엇을 검증·포착하는가> | <이 시임이 못 보는 범위> | <닫힌 형식 해석해 / 물리 불변식 / C8 FD / 공인 Abaqus 벤치마크> |
| **S2** | `<Public Interface / Seam>` | <...> | <...> | <...> |

---

## 6. 슬라이스 분해 및 실행 순서 (`Vertical Slice` / `Expand–Contract`)

> **규칙**: `Red → Green` 사이클에서는 한 번에 1개의 시임만 대상으로 최소 구현한다. 리팩터링은 슬라이스 완료 후 Gate 4에서 수행한다. 광범위 리팩터링만 예외적으로 `Expand → Migrate → Contract` 순서를 따른다.

| 슬라이스 ID | 단계 구분 | 선행 (Blocked by) | 전달 행위 (End-to-End) | 대상 시임 | Red→Green 상태 |
|---|---|---|---|---|---|
| **T1** | `Slice` / `Expand` | None | <단독 검증 가능한 동작> | `S1` | `대기` |
| **T2** | `Slice` / `Migrate` | `T1` | <...> | `S2` | `대기` |

---

## 7. 완료 기준 & Gate 4 체크리스트

- [ ] **Gate 2**: 사용자와 `§5` 시임 표(포착/누락/독립 오라클) 사전 합의 완료
- [ ] **Gate 3**: 모든 대상 시임(`S1..Sn`)에서 **Red 선행(실패 실측)** → 최소 구현 **Green** 순서 준수
- [ ] **Gate 4 (Standards 축)**: [`GEMINI.md`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GEMINI.md) / [`LESSONS_LEARNED.md`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/LESSONS_LEARNED.md) 8대 안티패턴 및 코드 스멜(중복·산탄총 수술·추측성 일반화 등) 점검 완료
- [ ] **Gate 4 (Spec 축)**: 본 PRD `§3 R1..Rn` 전 항목 누락 없음 및 `§4 비범위` 침범 없음 확인
- [ ] **Gate 4 (리팩터링)**: 리팩터링 후 모든 시임 테스트가 테스트 코드 수정 없이 Green 유지
- [ ] **Gate 4 (2차 독립 검증)**: 시작 기준선 대비 전체 `pytest` 회귀(A/B 비교) 및 수치 검증(RBM=0, C8 FD `< 1e-6` 등 해당 시) 직접 실행 확인
- [ ] **문서 동기화**: 아래 `§8 실측 결과` 기록 및 [`MASTER_PLAN.md`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/MASTER_PLAN.md) 대시보드·로드맵·`§5` 로그 갱신

---

## 8. 실측 결과 & 열린 항목

*(구현 및 Gate 4 검증 완료 후 작성 — 커밋 해시, 실행 명령·카운트, 발견된 후속 과제를 기록한다.)*
