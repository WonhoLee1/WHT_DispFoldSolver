# PRD: `P1-2` — 대미끄럼 Coulomb 마찰 (Mortar) & 접촉 출력 계약

- **패키지 ID**: `P1-2`
- **작성일**: `2026-12-16`
- **관련 ADR**: [MASTER_PLAN.md §4.1](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/MASTER_PLAN.md) (`ADR-Q2`)
- **도메인 어휘**: [GLOSSARY.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GLOSSARY.md)
- **선행 패키지**: `P1-1` (커밋 `3b17138`)
- **슬라이스 전략**: `Vertical Slice`
- **Seam 합의 상태**: `승인: 2026-12-16` (사용자 "권장대로 쭈욱 진행해줘")
- **상태**: `T1·T2·T3·T4 Green, T5 남음`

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
| **T3** | 2D를 3D 커널로 | `S3` | `Green` |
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
- **열린 항목 해소**: 연성 법칙의 면적과 3D 노드-면 마찰의 재접촉은 아래 "후속 수정"에서 고쳤다.

### 커밋 전 리뷰에서 나온 항목 (2026-12-16, 아래 "후속 수정"에서 모두 해소)

- **R1 절점 출력의 번호**: `output/contact_fields.py`, `recovery2d.py`, `recovery3d.py`는 `labels`를 `mesh.nodes`의 삽입 순서로, `data`를 정렬된 번호 순서(`node_id_to_index()`)로 만든다. 절점이 오름차순으로 들어오지 않은 메시에서는 모든 절점 출력의 번호가 어긋난다. `recovery2d/3d` 쪽은 이번 변경 전부터 있던 결함이다.
- **R2 합력에서 압력을 나누는 클래스**(`contact/nodal_output.py`의 `from_nodal_force`, `GeneralContact3D`·Nitsche): (a) μ가 1/√3(약 0.577)보다 크면 힘과 60° 안쪽인 옆면까지 면적에 들어가 `CPRESS`·`CSHEAR`가 틀린다(μ=0.8 실측: 압력 10이 9, 전단 8이 -1). (b) 미끄럼 여부가 항상 거짓이라 `CSTATUS`가 2가 되지 않는다.
- **R3 탄성 슬립 설정**: 2D 변형체 노드-면 접촉과 `GeneralContact`는 `SLIP TOLERANCE`·`ELASTIC SLIP`을 경고 없이 무시한다(다른 노드-면 클래스는 경고한다).

### 회귀 (T1·T2·T4, 2026-12-16)

- 접촉 관련 테스트 묶음: 1389 passed / 13 failed / 4 xfailed. 실패 13건은 모두 T4 이전부터 있던 것이다.
- 전체 스위트: 2513 passed / 20 failed / 24 skipped / 26 xfailed(새 실패 0, 실패 20건은 모두 기준선에 있던 것).
- `python -m verification.run_all --changed bf0b0d9`: 13개 중 12개 통과. 실패는 Gulati 2점 굽힘 하나이고 `bf0b0d9`부터 있던 것이다(오차 30.17 %, 값 같음).

### T3 (2026-12-16)

- **방법**: `FiniteSlidingMortar2D`(`constraint/finite_sliding_mortar2d.py`)는 2D 선분을 평균 선분 길이 h만큼 돌출시켜 3D 클래스로 계산하고
  `f2 = Pᵀf3/h`, `K2 = PᵀK3P/h`로 되돌린다. P와 h가 상수라 접선은 정확하고 결과는 h에 무관하다. 평면 변형률·평면 응력만 해당한다(축대칭 제외).
- **배선**: 2D `FINITE` 면-면의 페널티, AL, 쌍대·표준 mortar가 이 클래스를 쓰고 마찰을 받는다. 소미끄럼 면-면의 페널티·AL은 2D에서 계속 거부한다.
- **동작 변화**: 소미끄럼은 같은 클래스를 같은 인자로 만든다. 달라진 것은 경고뿐이다. 소미끄럼에 나오던 "항상 현재 형상을 추적한다"는 경고는 사실과
  달라 없앴고, 2D `FINITE` + `NITSCHE`는 선분 짝을 기준 형상에서 정한다는 경고를 낸다.
- **테스트**: `test_p1_2_mortar_friction_2d.py` 46건(커널), `test_p1_2_friction_model_2d.py` 8건(`Model`·`.inp`·풀이기). 미끄럼 도중의 강제 컷백은
  접촉 상태를 되돌리고, 미끄럼 도중의 재시작은 연속 해와 같은 변위를 낸다(차이 0). `ContactCatalog`의 접촉 클래스는 10개가 됐다.

### 후속 수정 (2026-12-16)

- **R1 절점 출력의 번호**: `labels`를 `node_id_to_index()`의 행 순서로 만든다(`contact_fields.py`, `recovery2d.py`, `recovery3d.py`). 값이 실제로 어긋난 것은
  번호순으로 정렬하는 `Mesh3D`다. `Mesh2D`는 행도 삽입 순서라 원래 맞았다.
- **R2 합력에서 압력을 나누는 클래스**: 힘의 방향으로 면을 고르지 않고, 접촉 클래스가 닫힌 면과 상대 면의 법선을 넘긴다. `GeneralContact3D`는 닫힌 접촉점이 모두
  미끄러지는 절점을 `CSTATUS` 2로 낸다. Nitsche는 마찰이 없어 1이 맞다.
- **R3 탄성 슬립 설정**: 2D 변형체 노드-면 접촉과 `GeneralContact`도 쓰지 않는 `SLIP TOLERANCE`·`ELASTIC SLIP`을 경고한다.
  R1~R3 테스트: `test_p1_2_contact_output_review.py` 18건.
- **3D 풀이기의 대칭 판정**: 2D와 같은 `is_numerically_symmetric`(`solver/pardiso_manager.py`)을 쓴다. 각 성분을 `sqrt(|K_ii K_jj|)`와 비교한다. 종전에는 전체의
  최대 비대각 성분과 비교해, 강성이 큰 부분이 있으면 연한 부분의 비대칭을 놓쳤다. `test_3d_symmetry_check_scaling.py` 5건.
- **3D 마찰 기준점**: 강체 평면, 변형체 노드-면, `GeneralContact3D`는 열리거나 짝을 잃은 점의 기준점을 수렴한 증분에서 지우고, 다시 닿은 위치에서 새로 잡는다.
  수렴하지 않은 반복은 기준점을 바꾸지 않는다. `test_p1_2_friction_reopen_3d.py` 28건.
- **연화 법칙의 면적**: 절점 힘 클래스 4개에서 연화 법칙(`LINEAR`·`EXPONENTIAL`·`TABULAR`)의 값은 압력이고, 절점 힘은 압력 × 종속 면적이다. 마찰 한계도 같은 힘을 쓴다.
  절점으로만 정의한 면의 면적은 1.0이다. `FINITE`에서는 접선에 면적 변화 항이 있다(유한차분과 1e-9 안에서 일치, 항을 빼면 4~10%). 강성을 주지 않은 연화 법칙은
  자동 강성을 평균 절점 면적으로 나눈다. `test_p1_2_soft_law_area.py` 59건.
- **결과가 달라지는 모델**: 요소로 정의한 면에 연화 법칙을 쓴 노드-면 접촉. 종전 결과는 메시 크기에 따라 달랐다.
- **기존 테스트의 변경**: 접촉 클래스 수 9 → 10, 상태 왕복 목록에 새 클래스 추가, `test_p1_2_contact_output.py`의 연화 법칙 기대값 1건(힘/면적 → 법칙의 압력).

### 열린 항목 (2026-12-16)

- 다시 닿는 증분의 마찰은 3D 노드-면, 강체 평면, `GeneralContact3D`에서 0이다(mortar는 닫힌 비율만큼 센다). 증분마다 열리고 닫히는 절점은 마찰을 받지 않는다.
- `GeneralContact3D`를 법칙 없이 직접 만들고 면이 모두 사각형이면 마찰이 0이다(`contact/general_contact_numba.py`가 투영점까지의 벡터로 슬립을 재는데, 그 접선 성분은
  항상 0이다). `Model`의 `GeneralContact`는 법칙을 넘기므로 해당하지 않는다.
- 2D 두께가 1이 아닌 모델에서 연화 법칙의 면적은 두께를 곱하지 않는다.
- 변형체 노드-면의 정확한 마찰 접선(`consistent_friction_tangent`)은 절점이 면을 건너는 증분에서 이전 면의 절점에 대한 미분을 뺀다. 힘은 맞다.

### 회귀 (T3와 후속 수정, 2026-12-16)

- T3 + R1~R3 트리의 접촉 테스트 묶음(105개 파일): 1398 passed / 13 failed / 4 xfailed. 새 실패 0.
- 합친 트리의 접촉 테스트 묶음(면적 계산 비용 수정 전): 1489 passed / 13 failed / 4 xfailed. 새 실패 0, 실패 13건은 모두 기준선에 있던 것이다.
- 면적 계산 비용 수정 뒤 영향 테스트 10개 파일: 181 passed / 0 failed.
- 합친 트리의 전체 스위트: 2677 passed / 20 failed(전부 기준선) / 24 skipped / 26 xfailed (232개 파일), 새 실패 0, 기준선 실패 1건 해소.
- `python -m verification.run_all --changed 9bbd103`: 13개 중 12개 통과. 실패는 기준선에 있던 Gulati 2점 굽힘 하나다.
