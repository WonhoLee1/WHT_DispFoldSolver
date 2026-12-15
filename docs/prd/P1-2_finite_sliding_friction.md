# PRD: `P1-2` — 대미끄럼 Coulomb 마찰 (Mortar) & 접촉 출력 계약

- **패키지 ID**: `P1-2`
- **작성일**: `2026-12-16`
- **관련 ADR**: [MASTER_PLAN.md §4.1](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/MASTER_PLAN.md) (`ADR-Q2`)
- **도메인 어휘**: [GLOSSARY.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GLOSSARY.md)
- **선행 패키지**: `P1-1` (커밋 `3b17138`)
- **슬라이스 전략**: `Vertical Slice`
- **Seam 합의 상태**: `승인: 2026-12-16` (사용자 "권장대로 쭈욱 진행해줘")
- **상태**: `T1·T2·T4 Green, T3·T5 남음`

---

## 1. 배경

- 면-면(mortar) 접촉은 마찰이 있으면 거부한다. 폴딩 모델의 판-디스플레이, 자기 접촉에는 마찰이 필요하다.
- `P1-1`에서 넘어온 항목: LM+PDASS(`R3(c)`), 2D 대미끄럼 접선, 접촉 출력(`CPRESS` 등).

## 2. 코드 실측 현황 (2026-12-16 직접 열람)

- `FiniteSlidingDualMortar3D`: 무마찰, 정확 접선(복소 스텝), 페널티/AL. 마찰은 `model/interaction.py`의 빌더가 거부한다.
- 노드-면 클래스(`surface_contact3d*.py`)에는 앵커 기반 벌점 마찰이 있다. 정확한 비대칭 접선은 선택 사항(`consistent_friction_tangent`)이고 기본은 대칭 근사다.
- 3D 풀이기: 수치 대칭 검사 뒤 비대칭이면 LU를 쓴다. 수렴 시 `commit_friction_state(u)`를 부르고, 두 Newton 루프가 stick/slip 변화를 추적한다(`get_friction_state`). 컷백·재시작은 `capture_state/restore_state`.
- 접촉 출력: mortar는 `CPRESS`·`COPEN`이 항상 0, 절점 스프링은 압력 대신 힘, 2D는 AL·압력-침투 법칙 무시(`P1-1` PRD §3.8).

## 3. 정식화 (Opus 자문 + Abaqus 2025 문서, 테스트로 확인할 가설)

종속 절점 $a$, 현재 위치 $x$, 마지막 수렴 상태 $n$.

- **슬립 증분**: $\Delta_a = T_a[\,D_a^{-1}(D^n x_s - M^n x_m) - g_a(x)\,]$, $g_a=\int\Psi_a(x_s-x_m)dA/D_a$. 이전에 짝이던 재료점의 상대 이동이다(Puso–Laursen 2004 객관적 슬립). 강체 운동과 순수 법선 닫힘에서 0이다.
- **법선**: $n_a \propto \int\Psi_a n\,dA$(주 면 법선의 가중 평균). 마찰이 법선 합력에 정확히 수직이다.
- **저장한 슬립의 회전**: 법선끼리의 최소 회전은 법선 축 회전을 놓친다. 종속 면 모서리를 접평면에 투영한 $(e_1,e_2)$ 성분으로 저장한다.
- **법칙**: $t_a=\mu p_a\,s/\max(|s|,\gamma)$, $\gamma = F_f\,l$. $F_f=0.005$는 Abaqus `SLIP TOLERANCE` 기본값(문서 확인), $l$은 종속 면의 대표 길이(Abaqus 정의는 "모든 종속 면을 훑은 특성 길이"이고 계산식은 문서에 없음, 여기서는 평균 모서리 길이). stick 강성이 $\mu p/\gamma$라는 식은 문서에서 찾지 못했다(Abaqus 관행에 대한 해석).
- **힘**: $f_t = +\sum_a t_a\int\Psi_a(N_s,-N_m)dA$, 현재 연산자. 접선은 전부 미분(비대칭).
- **처음 닿는 절점**: 열려 있었으나 덮여 있던 절점은 닿은 뒤의 슬립만 센다($w=\pi/(\pi-\pi_n)$). 덮이지 않았던 절점은 들어온 증분에는 마찰이 없다.
- **모멘트 평형**: 오차 $\sum D_a\,g_a\times t_a$(침투 x 마찰력)가 남고 법선 AL로 사라진다.

## 4. 요구사항

- **R1** 3D mortar 마찰: $|t_a|\le\mu p_a$, stick/slip, 객관성, 정확 접선.
- **R2** `Model`·`.inp` 경로 모두에서 동작. `SLIP TOLERANCE`, `ELASTIC SLIP` 반영. `LAGRANGE`·`ROUGH`·`TAUMAX`·속도 의존 등 미구현 조합은 거부.
- **R3** 컷백·재시작에서 마찰 이력이 되돌려진다.
- **R4** 2D mortar 마찰. 2D는 3D 커널로 돌출해 같은 구현을 쓴다(`*TIE`와 같은 방식).
- **R5** 접촉 출력 공통 계약: 절점별 압력·간격·상태·전단·누적 슬립. 힘과 압력을 구별하고, 낼 수 없는 값은 0이 아니라 없음으로 둔다.
- **R6** 벤치마크: ironing, 캡스턴, Cattaneo–Mindlin. 선형탐색·무마찰 예측자·LM+PDASS는 **필요가 실측될 때만** 구현한다.

## 5. 비범위

2차 요소 면의 Popp 기저(별도 패키지), 이방성·속도 의존 마찰, 소미끄럼 mortar 마찰(요구 시), 열 발생.

## 6. 시임 표

| ID | 공개 경계 | 포착 | 놓침 | 독립 기대값 |
|---|---|---|---|---|
| **S1** | `FiniteSlidingDualMortar3D.assemble/commit_friction_state/capture_state` | 접선, 슬립 측정, 회전, 이력 | 풀이기 결합 | 유한차분, 닫힌식(Coulomb, 호 길이), 강체 회전 불변 |
| **S2** | `Model`/`.inp` → `MultiStepExecutor` | 배선, commit 시점, 컷백, 재시작 | 2D | 미끄러지는 블록 반력 `μN`, 증분 수 불변 |
| **S3** | 2D `ContactPair` → `DynamicSolver2D` | 2D 배선, 두께 | 축대칭 | 3D 평면변형률 해와 일치, 닫힌식 |
| **S4** | `recover_2d/3d_fields` | 출력 단위·부호 | 보간 | 균일 압력 블록, Hertz |
| **S5** | 벤치마크 스크립트/테스트 | 수렴 차수, 컷백 | - | 캡스턴 $e^{\mu\varphi}$, Mindlin $c/a$ |

## 7. 슬라이스

| ID | 내용 | 시임 | 상태 |
|---|---|---|---|
| **T1** | 3D mortar 마찰력·접선·이력 | `S1` | `Green` |
| **T2** | `Model`·`.inp` 배선, 풀이기 | `S2` | `Green` |
| **T3** | 2D를 3D 커널로 | `S3` | `진행 중 (커널 포장 클래스와 테스트 작성, 배선 전)` |
| **T4** | 접촉 출력 계약 | `S4` | `Green` |
| **T5** | 벤치마크와 강건화 판단 | `S5` | `대기` |

## 8. 실측 결과 & 열린 항목

### T1·T2 (2026-12-16)

- 정식화 §3의 가설 확인: 90° 강체 회전(법선 축, 접선 축, 일반 축)에서 힘이 그대로 회전(1e-9), 법선 닫힘에서 마찰 0, 착지 증분의 슬립 비율, 3.7면을 1증분과 37증분으로 미끄러뜨린 결과 일치(1e-8). 접선은 stick·slip·착지, 완전·부분 피복, DUAL·STANDARD 모두 유한차분과 1e-6 안에서 일치. `tests/test_p1_2_mortar_friction.py` 25건(재시작 파일 왕복 포함).
- `.inp` → 풀이기: 연질 블록을 강체 판 위로 0.7 끌면 반력비가 μ와 1e-3 안에서 일치(페널티·AL), 증분 수에 무관. `tests/test_p1_2_friction_model.py` 8건.
- 수렴(0.7을 4증분 또는 20증분): 컷백 0. 페널티 5~7회, AL 9~12회. 선형탐색·무마찰 예측자가 필요하다는 근거는 아직 없다.
- `*FRICTION`: `SLIP TOLERANCE`·`ELASTIC SLIP` 지원. 속도·압력·온도 의존 데이터는 오류로 보고(종전에는 조용히 첫 값만 사용). `LAGRANGE`·`TAUMAX`·`ROUGH`·`EXPONENTIAL DECAY`·`USER`는 미지원으로 보고. `TangentialBehavior`의 다른 정식화는 거부(종전에는 조용히 PENALTY로 처리).
- 노드-면 클래스는 탄성 슬립 설정을 쓰지 않고 경고한다(자체 접선 강성).
- 기존 테스트 2건의 거부 대상·메시지를 바꿈(`test_p1_1_enforcers.py`): 대미끄럼 마찰이 구현되어 소미끄럼 쌍의 거부를 본다.

### T4 (2026-12-16)

- **계약**: 접촉 클래스가 `nodal_output(u)`로 절점별 압력·간격·미끄럼 여부·전단·누적 슬립을 낸다(`contact/nodal_output.py`). `output/contact_fields.py`가 2D·3D 공통으로 필드를 만들고, `recovery2d/3d`의 속성 유무 분기는 삭제했다. `ContactCatalog`의 8개 클래스 모두 구현했다.
- **정의(Abaqus 문서)**: 절점 힘 클래스의 압력은 힘/종속 면적이다. 면적은 소미끄럼에서 기준 형상, 대미끄럼에서 현재 형상, 절점으로만 정의한 면은 1.0이다. `CSLIP`은 접촉 중인 증분의 슬립 합이다.
- **값이 없는 경우는 NaN**: 주 면이 마주보지 않는 절점의 `COPEN`, Nitsche·`GeneralContact`의 `COPEN`, 3D 노드-면과 강체 평면의 `CSLIP`(종전에는 탄성 슬립을 `CSLIP`으로 냈다). 계약이 없는 클래스(`SurfaceToSurfaceContactConstraint3D`, EMCS)는 경고하고 NaN을 쓴다.
- **함께 고친 것**: 수렴 뒤 미끄러지는 절점이 stick(1)으로 출력되던 `CSTATUS`, 2D에서 무시되던 AL 승수와 압력-침투 법칙, 두 쌍에 속한 절점에서 마지막 쌍만 남던 값(응력은 합, 간격은 최솟값).
- **테스트**: `tests/test_p1_2_contact_output.py` 23건. 클래스별 균일 압력, 힘/면적, 전면 미끄럼 전단, 열림·착지를 포함한 누적 슬립, 90° 회전한 면의 접선 방향. `.inp`에서 끈 블록은 `CPRESS`·`CSHEAR`의 적분이 반력과 일치(1e-3, 1e-2). 변이 3종(면적, 누적, 접선 방향)을 모두 잡는다.
- **열린 항목(코드 확인)**: 절점 힘 클래스는 연성 법칙(`*SURFACE BEHAVIOR`의 압력-침투)의 압력을 면적 없이 힘으로 쓴다. Abaqus에서는 압력이므로 메시에 따라 강성이 달라진다. 3D 노드-면 마찰은 열린 동안의 이동도 다시 닿을 때 슬립으로 센다. 둘 다 이번 변경 전부터 있던 동작이고, 원인 위치와 수정안을 확인해 두었다(다음 작업).

### 커밋 전 리뷰에서 나온 열린 항목 (2026-12-16, 코드 미수정)

- **R1 절점 출력의 번호**: `output/contact_fields.py`, `recovery2d.py`, `recovery3d.py`는 `labels`를 `mesh.nodes`의 삽입 순서로, `data`를 정렬된 번호 순서(`node_id_to_index()`)로 만든다. 절점이 오름차순으로 들어오지 않은 메시에서는 모든 절점 출력의 번호가 어긋난다. `recovery2d/3d` 쪽은 이번 변경 전부터 있던 결함이다.
- **R2 합력에서 압력을 나누는 클래스**(`contact/nodal_output.py`의 `from_nodal_force`, `GeneralContact3D`·Nitsche): (a) μ가 1/√3(약 0.577)보다 크면 힘과 60° 안쪽인 옆면까지 면적에 들어가 `CPRESS`·`CSHEAR`가 틀린다(μ=0.8 실측: 압력 10이 9, 전단 8이 -1). (b) 미끄럼 여부가 항상 거짓이라 `CSTATUS`가 2가 되지 않는다.
- **R3 탄성 슬립 설정**: 2D 변형체 노드-면 접촉과 `GeneralContact`는 `SLIP TOLERANCE`·`ELASTIC SLIP`을 경고 없이 무시한다(다른 노드-면 클래스는 경고한다).

### 회귀 (T1·T2·T4, 2026-12-16)

- 접촉 관련 테스트 묶음: 1389 passed / 13 failed / 4 xfailed. 실패 13건은 모두 T4 이전부터 있던 것이다.
- 전체 스위트: 2513 passed / 20 failed / 24 skipped / 26 xfailed(새 실패 0, 실패 20건은 모두 기준선에 있던 것).
- `python -m verification.run_all --changed bf0b0d9`: 13개 중 12개 통과. 실패는 Gulati 2점 굽힘 하나이고 `bf0b0d9`부터 있던 것이다(오차 30.17 %, 값 같음).
