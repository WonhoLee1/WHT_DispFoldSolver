# PRD: `P1-1` — 2계층 Mortar 접촉 통합 & 3D 수렴/AL 계약 정비

- **패키지 ID**: `P1-1`
- **작성일**: `2026-12-13`
- **관련 ADR**: [MASTER_PLAN.md §4.1](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/MASTER_PLAN.md) (`ADR-Q1` 접촉 이산화–집행 분리, `ADR-Q3` 수렴 기준·Uzawa)
- **도메인 어휘**: [GLOSSARY.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GLOSSARY.md)
- **선행 패키지**: `P1-3` ✅ (`DofMap`, 커밋 `6e145c8`) — `S4`의 `*RIGID BODY` 회전 DOF가 이를 사용한다
- **슬라이스 전략**: `Vertical Slice` (`S2`의 기하 커널 교체만 `Expand–Contract`: 신규 커널 병행 추가 → 접촉 클래스 이관 → 중복 구현 삭제)
- **Seam 합의 상태**: `S1 승인 (2026-12-13, "권장으로 진행")`, `S2~S4 대기` — 해당 슬라이스 착수 직전에 합의를 받는다. 합의 전 슬라이스의 테스트·코드는 쓰지 않는다.
- **상태**: `T1·T2·T3·T3b·T4(a~e)·T5·T6 구현·통합` (커밋 `3b17138`). `T4`의 LM+PDASS(`R3(c)`)는 미구현, `T7`(Gate 4) 진행 중. 구현 기록은 `§3.1`~`§3.8`

> 기록 원칙: `§2`의 수치는 2026-12-13에 직접 실행·grep으로 읽은 값이다. 직접 확인하지 못한 것은 "미확인"이라 쓴다.
> 패키지 크기 경고: `MASTER_PLAN.md §4.3`의 `P1-1` 한 줄에는 서로 독립인 작업이 6개 들어 있다 (3D AL 계약, 기하 커널 통합, 집행기 3종, `*CONTACT INTERFERENCE`, Nitsche 정리, `*TIE`/`*RIGID BODY`). `§6`에서 가치 순으로 슬라이스를 나눈다.

---

## 1. 배경

- 3D 접촉은 클래스가 여러 개로 갈라져 있다: 노드-면 변형체 접촉, Nitsche, Mortar 소변형(기준 형상 클립), Mortar 대미끄럼, `GeneralContact3D`. 같은 "면-면 적분" 기하(투영·클립·분할 적분)가 클래스마다 따로 구현돼 있고, 집행 방식(Penalty/ALM/Mortar LM)은 클래스에 묶여 있다.
- `ADR-Q1`은 **이산화–집행 분리 2계층**을 채택했다: 단일 Segment-to-Segment Mortar 기하 커널이 $D, M, \tilde{g}$를 만들고, 그 위에 집행기 3종[(a) 자동 스케일 Penalty(+선택 CCD), (b) ALM, (c) Dual Mortar LM+PDASS]을 얹는다.
- 3D 변형체 AL 테스트 1건이 실패 중이다(`P0` 작업의 Batch B 검증에서 "본 작업 미수정 3D 경로의 기존 실패"로 기록된 것, `MASTER_PLAN.md` 참조). 원인 가설은 `§2.1`에 있고 **확정된 것이 아니다**.
- `Model`의 `*TIE`/`*RIGID BODY` 레코드는 솔버 구현이 없어 첫 어셈블리에서 `NotImplementedError`를 던진다(침묵 스킵을 막기 위한 의도적 거부).

---

## 2. 코드 실측 현황

### 2.1 3D AL / 수렴 계약 (`S1`)

- 실패 테스트: `tests/test_deformable_soft_nonlinear_contact.py::test_augmented_lagrangian_now_wired_for_deformable_hard` — 8사이클 모두 `max_penetration <= 1e-8`을 기대하는데, 실측은 `[0.01870802, 0.00836997, 0.00432949, 0.00235027, 0.00126745, 0.00068428, ...]`. 사이클마다 약 0.45~0.55배로 줄 뿐 첫 사이클부터 바닥에 닿지 않는다. HEAD(`bdaf5c6`)에서도 같은 값으로 실패한다(`P1-3` A/B 확인). 이 테스트는 2026-09-16 `fd5cadc`에서 추가됐고 **마지막으로 통과한 시점은 미확인**(bisect 안 함).
- 픽스처: 변형체 정육면체 2개, 노드-면 쌍 슬레이브 4개, `k_contact = 2e5`, 상단면 -0.55 처방. 유효 허용치 `(R_n, C_n, R_p, C_a) = (0.005, 0.01, 0.02, 0.001)`, `STRICT`.
- 수락 분기 실측: 사이클 0은 15회 반복(승수 갱신 14회) 끝에 `_converged_by_correction`이 수락(`r = 1.316e4 N`, `q = 1.114e6 N`, `r/q = 0.0118`). 사이클 1~3은 `_converged_by_residual`이 `r/q = 0.0039 / 0.0018 / 0.00098`에서 수락. (`MASTER_PLAN.md`의 `r_norm = 525.4 N`은 재현되지 않았다.)
- **원인(실험 4종 + Opus 자문으로 확인, 스크래치 `probe_p11_h.py`, `probe_p11_opus.py`)**: 수락 판정이 **힘 잔차**만 보고, 승수 고정점(`λ = max(0, λ + k·pen)`)·**길이 허용치**는 보지 않는다. 승수가 갱신된 뒤에 잔차를 재므로 평형 근처에서 `r ≈ k·pen`이고, 수락은 `pen ≤ R_n·q/k ≈ 8e-3`(실측 수락 시 `8.37e-3`)을 뜻한다. 이 때문에 `converged=True`로 돌아와도 `HARD` 접촉의 관통이 `1e-2` 단위로 남는다. 승수 갱신은 반복마다 Uzawa 한 걸음일 뿐이라(단일루프 PDASS의 Newton율 수렴이 아님) 관통은 갱신 1회당 약 0.765배로 선형 수축한다(설계 문서 `contact_pdass_precise_design_20260915.md`의 단일 요소 실측 ~0.771과 일치). 구조 강성 $k_s \approx 3.3k$이고 $\rho = k_s/(k_s+k)$.
- 가설 H1(`R_p` 조기 수락)은 **단독 원인이 아니다**: 수락을 `R_n`으로 조이면(`strict`) 사이클 0이 19회 반복에 `8.37e-3`(=기존 사이클 1과 자릿수까지 동일)으로 한 단계만 앞선다. 가설 H2(이중 갱신)도 **단독 원인이 아니다**: 외부 갱신을 빼면 사이클당 0.765배, 넣으면 약 0.53배일 뿐이다. 테스트가 사이클마다 부르는 외부 갱신은 `u`가 수락 시점에서 움직이지 않으므로 **과이완 ω=2**와 같다.
- 확인 실험: 두 수락 분기를 `R_n = 3e-9`로 조이면(`max_iters=200`) 사이클 0이 **72회 반복에 `max_pen = 5.709e-09`**, 사이클 1~3은 `2.95e-9 / 1.60e-9 / 8.65e-10`. 페널티를 `k = 2e6`, `2e7`로 올리면 사이클 0 관통이 `9.85e-4`, `1.13e-5`(반복 6, 5회). 따라서 `1e-8`은 달성 가능하지만, 지금 알고리즘으로는 반복 약 70회가 든다(`max_iters=80`에 근접).
- **기존 허용치 파싱·사용 결함 (T1 범위에 포함)**: `io/keywords/solution.py:233-236`은 `*CONTACT CONTROLS`의 `ABSOLUTE PENETRATION TOLERANCE`와 `RELATIVE PENETRATION TOLERANCE`를 `ContactControl.penetration_tolerance` **한 필드로 합친다** — 둘 다 주면 오류 없이 절대값을 고르고, 상대값만 주면 **상대 비율(예: 0.001)을 길이로 취급**한다(침묵 치환). 이 필드를 읽는 곳은 두 군데다: `ContactPair`의 `_resolve_delta()`(`interaction.py:1227`, 소프트 압력-과폐합 법칙의 전이 길이 `delta`로 사용, 없으면 `prop.allowable_penetration` 또는 `0.01·L_char`)와 `GeneralContact` 빌드(`interaction.py:1761`, `law.delta`에 대입). 즉 **Abaqus의 AL 수락 허용치 의미로는 어디서도 쓰이지 않고**, 소프트 법칙 파라미터로 전용돼 있다. (앞서 이 문단이 "읽는 코드가 없다"고 쓴 것은 grep 결과를 `head`로 잘라 읽은 오류였고 정정한다.) 기존 `ContactProperty.allowable_penetration`도 같은 소프트 법칙 스케일 용도다. 새 AL 허용치 필드는 이들과 **의미를 분리**해야 하며, 기존 소프트 법칙 동작(`test_abaqus_contact_api` 등)은 유지해야 한다. 상대값만 준 덱이 길이로 쓰이던 침묵 치환은 바뀌므로 동작 변경으로 기록한다.
- 설명되지 않은 것: `strict` 실험의 사이클 0이 기존 사이클 1과 자릿수까지 같은데 해가 한 번 더 풀렸다(18 vs 17회). 15번째 반복에서 `u`가 안 움직였을 가능성 — 선탐색 `alpha`와 `|du|`를 찍어 확인해야 한다(Gate 3 Red 첫 단계).
- 이중 실행 경로: `_solve_step_newton`(`L2007`)과 `_solve_step_with_hooks_newton`(`L2433`) 둘 다 수락 헬퍼를 호출한다. `S1` 수정은 **양쪽**에 적용돼야 한다(`LESSONS_LEARNED.md` #1).

### 2.2 Broadphase와 기하 커널 (`S2`)

- `FlatBVHTree3D`(`contact/flat_bvh_tree3d.py:679`)와 Numba 클립 `sutherland_hodgman_clip_quad4_numba`(`:256`), 이중 Mortar 다각형 적분 `integrate_dual_mortar_polygon_numba`(`:479`), 방법 `clip_and_integrate_quad4_pair`(`:1021`)가 **존재한다**. 그러나 `dispsolver/` 안에서 이 클래스를 쓰는 접촉 클래스는 없다(`__init__` 재노출과 `tests/test_flat_bvh_tree3d.py` 5건뿐). `GeneralContact3D`는 `DynamicBVHTree3D`를 쓴다(`general_contact3d.py:301`).
- Python 수준 클립 `clip_polygon_2d`/`triangulate_convex_polygon`이 `constraint3d/dual_mortar_clipping3d.py`와 `constraint3d/finite_sliding_mortar3d.py`에 **각각 따로** 있다(중복). Numba 클립은 그와 또 다르다. 세 구현의 수치 일치 여부는 미확인.
- `tests/`에 Puso–Laursen 비정합 Mortar 패치 테스트는 **없다**(`Puso`는 `test_hourglass_3d_puso.py`뿐 — 다른 논문의 모래시계 테스트). 90° 강체 회전 불변 테스트도 없다(미확인: 다른 이름으로 있을 가능성 — grep은 `clip`/`Puso`/`FlatBVH`만 확인).

### 2.3 집행기와 카탈로그 (`S3`)

- `model/contact_catalog.py`가 (차원, 범위, 마스터, 집행, 미끄럼) → 클래스 표를 가진다. 3D 변형체 쌍: PENALTY/AL → `DeformableSurfaceContactConstraint3D`(노드-면), NITSCHE → `NitscheContactConstraint3D`, MORTAR 소변형 → `DualMortarClippedContactConstraint3D`(**기준 형상 클립, NLGEOM 접촉 모드 무시**라고 표에 적힘), MORTAR 대미끄럼 → `FiniteSlidingDualMortar3D`.
- `GeneralContact3D`는 `contact_enforcement`/`augmented_lagrange`를 **저장만 하고 읽지 않는다**(카탈로그 `honors_enforcement=False`, `_NOT_HONORED`). AL/NITSCHE 요청은 penalty로 돌고 문서화된 한계로만 표시된다.
- 자동 Penalty 강성: `constraint3d/contact_stiffness.py`는 "first-cut estimator"(슬레이브 절점의 부모 요소 `E_eff·L_elem`의 최솟값, `L_elem = cbrt(bbox 부피)`)다. `ADR-Q1`의 $k_n = s\cdot\min(E_s/h_s, E_m/h_m)$ ($s\approx 10$, 연질측)와 **다르다**. CCD 필터는 코드에 없다(grep 0건). `s≈10`은 `[원문 재확인]`.
- `*CONTACT INTERFERENCE`: `io/`·`model/`에 핸들러가 없다(grep 0건).
- 기존 접촉 스위트(최종 전체 스위트 로그): `test_flat_bvh_tree3d` 5, `test_finite_sliding_mortar3d` 7, `test_nitsche_contact3d` 3, `test_standard_vs_dual_mortar` 4, `test_contact_pair_mortar_dispatch` 3, `test_contact_catalog` 13, `test_surface_to_surface_contact` 9, `test_augmented_lagrangian_contact` 2, `test_hertz_contact_benchmark` 4, `test_deformable_contact_consistent_tangent` 7, `test_contact_nlgeom_sliding` 11 — **모두 PASSED, 실패 0**. 접촉 관련 실패는 `test_deformable_soft_nonlinear_contact` 1건(위)과 `test_deck06_contact::test_increment_log_records_real_increments`(`assert 3 >= 4`) 1건이며 둘 다 HEAD에서도 동일.

### 2.4 `*TIE` / `*RIGID BODY` (`S4`)

- `model/constraint.py`의 `Tie`(`:80`)와 `RigidBody`(`:35`)는 **데이터 클래스일 뿐 `assemble()`이 없다**. `Model`은 이런 레코드를 `_UnimplementedConstraint`로 감싸 첫 어셈블리에서 `NotImplementedError`("has no solver implementation")를 던진다(`model.py:57`).
- 모델 경로 밖에는 구현이 있다: 레거시 `SurfaceTieConstraint`/`SurfaceTieConstraint3D`(페널티, `constraint/surface_tie_unified.py` 팩토리), `rbe2_condensed`(강체 회전 소거). 관련 테스트 `test_3d_surface_tie` 2, `test_surface_tie_unified` 4, `test_tie` 1, `test_rigid_plate_tie` 3이 통과한다. 이 구현은 `Model`/`.inp` 경로에 연결돼 있지 않다.
- `P1-3`이 3D RP에 DOF `{1..6}`를 활성화했지만, **3D `Coupling`은 회전 강성이 없다**(자유 RP 회전은 0으로 고정 + 경고, 0이 아닌 UR/CM 거부). `*RIGID BODY`의 $u_s = u_{RP} + \theta_{RP}\times(X_s - X_{RP})$는 페널티가 아니라 **운동학적 소거**로 구현해야 RP 회전이 의미를 가진다.
- `ADR-Q1`의 `*TIE` 방식: 슬레이브 변위를 $u_s = D^{-1}M u_m$으로 소거하고 $T^T K T$로 응축(`rbe2_condensed`의 강체 소거가 아니라 **선형 소거로의 일반화**).

---

## 3. 요구사항 (`R1..R8`)

- **R1 (3D AL 계약)**: 수락된 반복은 필드 잔차·보정 기준을 만족해야 한다. `solve_step` 내부의 단일루프 PDASS 갱신과 호출자의 외부 Uzawa 갱신이 **한 사이클에 이중으로 작용하지 않는다**. `test_augmented_lagrangian_now_wired_for_deformable_hard`가 **기대값 `1e-8`을 그대로 둔 채** 통과한다. 수정은 두 Newton 루프 모두에 적용한다.
  - **R1a (사용자 설정 가능한 침투 허용 수준, 2026-12-13 사용자 요청)**: AL 수락 허용치를 사용자가 직접 정할 수 있어야 한다. Abaqus 옵션을 모두 수용한다 —
    `RELATIVE PENETRATION TOLERANCE`(특성 면 치수 대비 비, 기본 0.1%, **유한 미끄럼 면-면 5%**)와 `ABSOLUTE PENETRATION TOLERANCE`(길이)는 **상호 배타**이며 둘 다 주면 명시 오류.
    설정 경로 3가지와 우선순위: ① Python API `ContactControl(relative/absolute 허용치)`를 `ContactPair`/`GeneralContact`에 연결, ② `.inp` `*CONTACT CONTROLS` 두 파라미터(합치지 않고 분리 저장), ③ 생략 시 접촉 이산화별 Abaqus 기본값. 
    솔버 호출 인자(`solve_step`의 증강 허용치)는 이 값을 대체하지 않고, 구속에 값이 없을 때의 폴백만 한다. 특성 면 치수 산정은 Abaqus 문서에 없으므로 **가정을 문서화**한다(결정 전, `§8.1`).
    기존 소프트 법칙 `delta`(`ContactProperty.allowable_penetration`)와 의미가 다르므로 필드를 분리하고, 기존 소프트 법칙 동작은 유지한다.
- **R2 (단일 면-면 기하 커널)**: Broadphase → 투영 → 클립 → 분할 적분으로 $D, M, \tilde{g}$를 만드는 커널이 **하나**이고, Mortar 계열 클래스가 이를 공유한다. 중복 `clip_polygon_2d`/`triangulate_convex_polygon`은 이관 후 삭제한다.
- **R3 (집행기 3종과 침묵 무시 금지)**: (a) 자동 스케일 Penalty, (b) ALM, (c) Dual Mortar LM+PDASS가 같은 기하 커널 위에서 동작한다. 어떤 접촉 클래스도 요청된 집행 방식을 **저장만 하고 무시하지 않는다**(지원하거나 명시적으로 거부 — `GeneralContact3D`의 AL/Nitsche 요청 포함).
- **R4 (`*CONTACT INTERFERENCE`)**: 초기 간섭 $g_0<0$를 $g-(1-\hat t)g_0 \ge 0$로 선형 해소하고 $\hat t=1$에서 관통 0.
- **R5 (`Model` `*TIE`)**: `Model`/`.inp`의 `*TIE`가 $u_s = D^{-1}M u_m$ 응축으로 풀린다(`_UnimplementedConstraint` 거부 제거).
- **R6 (`Model` `*RIGID BODY`)**: `*RIGID BODY`가 RP 병진·회전을 포함한 운동학적 소거로 풀린다(3D는 `P1-3` `DofMap`의 RP `{1..6}` 사용).
- **R7 (물리 불변식)**: 회전 참조계 접촉의 C8 유한차분 접선 오차 `< 1e-6`; 90° 강체 회전 시 $\tilde g$, $\lambda$ 불변, 슬립 0; Puso–Laursen 비정합 패치 테스트 기계 정밀도 통과.
- **R8 (무회귀)**: 접촉·타이 스위트는 §2.3의 PASSED 수를 유지하고, 전체 스위트 실패는 `P1-3` 종료 시점의 21건에서 늘지 않는다(R1로 1건 감소 예상).

---

### 3.1 T1 구현 기록 (2026-12-13, 커밋 `3b17138`)

- **수락 게이트**: `DynamicSolver3D._freeze_lift_ok` 맨 앞에 `max_violation(constraints, u) > 1 → 거부`를 넣었다. 이 함수는 두 Newton 루프의 수락 지점 6곳 모두가 후보 `u`로 호출하므로 편집 한 곳이 양쪽에 적용된다. 위반량은 `max|max(0, λ+k·pen) − λ|/k`(길이), 기준은 구속의 `augmentation_tolerance`. 평형 허용치는 바꾸지 않았다.
- **허용치**: `constraint3d/augmentation.py`. 상대 0.1%(유한 미끄럼 면-면 5%), 절대, 동시 지정 오류, 비양수·NaN 오류.
- **특성 면 치수 가정(Abaqus 문서에 정의 없음)**: 변형체 마스터 = 마스터 면 평균 변 길이, 해석적 강체 마스터 = 슬레이브 요소 최소 길이(`representative_element_length`). 강체 클래스를 직접 생성하면 슬레이브 절점 최근접 간격 평균이고, 슬레이브가 1개면 허용치를 명시해야 한다(오류).
- **우선순위**: 쌍에 연결한 `ContactControl` > 덱의 `*CONTACT CONTROLS, MASTER=, SLAVE=` > 덱의 범위 없는 `*CONTACT CONTROLS` > Abaqus 기본값. `CPSET`은 리더가 접촉쌍 집합을 지원하지 않으므로 허용치를 적용하지 않고 경고한다.
- **동작 변경**: 덱의 두 허용치 파라미터는 더 이상 소프트 법칙 `delta`로 들어가지 않는다(Python `penetrationTolerance`는 종전 의미 유지). `solve_step`에 증강 허용치 인자는 추가하지 않았다.
- **5% 기본값의 한계**: `T1` 시점에는 실행 경로가 없었다. `T4`(3.5 (e))가 `TYPE=SURFACE TO SURFACE` AL을 추가하면서 유한 미끄럼 면-면 쌍에 적용된다. 해석적 강체면 상대로는 노드-면으로 풀고 경고하며 0.1%를 쓴다.
- **반복 비용(2-큐브 픽스처, max_iters=120, plain/hooks)**: 기본 1e-2 → 18/19회, 1e-3 → 26/28, 1e-5 → 44/45, 1e-8 → 69/71. 모두 수렴하고 관통은 허용치 이하. `solve_step` 기본 `max_iters=25`, hooks 기본 50이므로 **기본 허용치보다 조이면 반복 한도를 넘어 `converged=False`(컷백)가 될 수 있다** — 선형 수축(0.765/회)이 원인이며 쌍대 Newton 가속기(`T1b`)의 근거다.
- **테스트**: `tests/test_p1_1_al_contract.py` 17건(Red 확인 후 Green). 기존 `test_augmented_lagrangian_now_wired_for_deformable_hard`는 단언 `1e-8` 불변, 픽스처에 절대 허용치 요청 추가.

### 3.2 T2 구현 기록 — 단일 면-면 커널 (2026-12-13, 커밋 `3b17138`)

- **신규 파일만 추가(Expand)**: `dispsolver/contact/mortar_kernel3d.py`의 `mortar_coupling(slave_faces, master_faces, x, search_distance, basis)` → `D, M, gap, normals, weight, area`. 슬레이브 면 중심 법선 평면에 투영 → 기존 Numba 클립·역사상 재사용 → 부채꼴 분할 7점(5차) 적분. 삼각형·사각형 혼합, DUAL(피복 영역 기준 쌍직교)·STANDARD 기저. 후보쌍은 `FlatBVHTree3D`이며 버퍼가 차면 키워서 다시 찾는다(잘림 방지).
- **테스트**: `tests/test_p1_1_mortar_kernel.py` 25건. 변형(mutation) 10종을 모두 검출(1차에는 4종이 살아남아 테스트를 보강). 해석해: 비정합 면의 선형장 재현, 상수 압력의 일관 절점하중(양면), 부분 겹침 면적, 90°·임의 회전 불변, 길이 단위 불변.
- **기존 두 Mortar 클래스와 비교(1×1 슬레이브 3×3, 평면 겹침; 정답 면적 1.0)** — §2.2의 "세 구현의 일치 여부 미확인"에 대한 답:

  | 형상 | 커널 | `DualMortarClippedContactConstraint3D` | `FiniteSlidingDualMortar3D` |
  |---|---|---|---|
  | 정렬 격자 | 1.000000 | 1.000000 | 1.000000 |
  | 찌그러진 사각형 | 1.000000 | 1.000000 | **1.091696** (+9.2%) |
  | 큰 마스터 1면, 30° 회전 | 1.000000 | **0.767949** (−23.2%) | 1.000000 |
  | 부분 겹침 0.3 | 0.300000 | 0.300000 | 0.300000 |

  원인은 미확정(가설): 마스터 꼭짓점을 슬레이브 **매개변수 공간**으로 역사상한 뒤 자르기 때문에, 전자는 역사상 값이 ±2로 잘리고(`surface_tie3d.py:79-80`) 후자는 찌그러진 면 바깥에서 다른 근으로 간다. 커널은 물리 평면에서 자르므로 해당 경로가 없다.
- **초기 관통 부호**: 두 클래스를 `master_interior` 없이 만들면 처음부터 관통한 면을 **열린 틈으로 읽어 접촉력이 0**이다(위 비교에서 관통 0.01 → −0.01). `ContactPair`는 대미끄럼 클래스에만 `master_interior`를 넘기므로 소미끄럼 Mortar 경로에 남아 있다. `T3`/`T4`에서 해소 대상.

### 3.3 T3 구현 기록 — Mortar 클래스 이관 (2026-12-13, 커밋 `3b17138`)

- 두 클래스의 겹침 다각형·적분점 생성을 `mortar_kernel3d.facet_overlaps`로 교체하고 중복 `clip_polygon_2d`/`triangulate_convex_polygon` 2벌을 삭제했다. 힘·접선 조립 코드는 유지했다. `tests/test_p1_1_mortar_classes.py` 18건(이관 전 11건 실패 → 전부 통과).
- 쌍대 기저: 소미끄럼은 피복 영역 기준. 대미끄럼은 완전 피복 면만 적분점과 같은 구적으로 다시 계산하고, 부분 피복 면은 종전의 전체 면 기저를 유지했다(§3.8에서 피복 영역 기준으로 교체).
- 적분은 7점(5차)이다. 3점으로는 $\int N_aN_b$(4차)가 부정확해 기존 직교성 테스트가 깨졌다.
- 소미끄럼 클래스와 `GeneralContact`의 Mortar 경로에 `master_interior`를 전달해, 초기 관통을 열린 틈으로 읽던 결함을 해소했다.
- **발견(HEAD부터 존재, `R7` 위반)**: 대미끄럼 클래스의 접선은 유한차분과 **43~110%** 어긋난다. 이관 전후 값이 같다. 경계선 적분(`use_contour_integral`) 항이 슬레이브 면 자신의 모서리까지 더하는 것이 큰 원인으로, 이 항을 끄면 시험한 6개 형상 모두에서 4~19%로 준다. 나머지는 법선·가중치 미분 누락이다(추정). `T3b`에서 정확한 접선으로 교체한다. 소미끄럼 클래스는 2~4%(법선 회전 미분 생략, 코드에 문서화된 근사).

- T1~T3 시점 스냅샷의 전체 스위트(3분할, 2026-12-14): 2200 passed / 20 failed. 실패 목록은 기준선 20건과 같다(새 실패 0, 해소 0).

### 3.4 T3b 구현 기록 — 두 Mortar 클래스의 정확 접선 (2026-12-14, 커밋 `3b17138`, `R7`)

- **대미끄럼(`FiniteSlidingDualMortar3D`)**: 면 쌍 적분을 24개 좌표로 복소 스텝 미분하고 희소 연쇄법칙으로 조립한다. 유한차분 대비 오차는 HEAD 43~110%에서 1e-6 미만이 됐다.
- 경계선 적분 항(`use_contour_integral`)은 유한차분과 맞지 않는 항으로 확인돼 삭제했다. Python 대체 경로와 `assemble_finite_sliding_mortar_numba`도 삭제했다.
- **소미끄럼(`DualMortarClippedContactConstraint3D`)**: 적분점 배열로 벡터화하고, 빠져 있던 법선 회전 미분을 넣었다. 종전 접선 오차는 2.5~7.4%였다(Red 12/12, 수정 후 Green).
- **방향 결함(HEAD부터 존재)**: 기준 형상의 간극·내부점을 변형된 법선과 비교해, 대미끄럼 클래스가 강체 회전 80°에서 힘 14%를, 170°에서 전부를 잃었다. 기준 형상끼리 비교하도록 고쳤다.
- **삭제한 테스트 2건**: `test_popp_leibniz_boundary_variation_contour_integral`(틀린 항을 고정하던 테스트), `test_numba_jit_assembly_parity`(비교할 두 번째 경로가 없어짐).
- 검증: `tests/test_p1_1_mortar_classes.py`의 유한차분 접선 테스트와 강체 회전 불변 테스트(두 클래스 공통).

### 3.5 T4 구현 기록 — 집행기와 간섭 (2026-12-14, 커밋 `3b17138`)

- **(a) 자동 강성**: Mortar 페널티는 $k = s\cdot\min(E/h)\cdot$ scale이며 단위는 압력/길이다. 종전 기본값은 블록 크기 0.05에서 힘이 76배 작았다.
- **(b) 침묵 무시 제거**: Mortar의 지수·표·비선형 법칙, 마찰, 0이 아닌 간극은 `NotImplementedError`다. `SOFT_LINEAR`는 입력한 기울기를 쓴다.
- **(c) `GeneralContact3D`**: 생성자를 직접 호출해 `augmented_lagrange=True`를 주면 오류다. 모델 경로에서는 전부터 `contact_catalog`가 거부하고 있었으므로 `§2.3`의 서술은 직접 생성 경로에만 해당한다.
- **(d) `*CONTACT INTERFERENCE`**: `constraint3d/interference.py`. $h(t)-v(t)\le 0$, 기본은 스텝 끝까지 선형 감소, `SHRINK`(첫 스텝만), `AMPLITUDE`, `OP=MOD|NEW`를 지원한다. 대상은 3D 노드-면(페널티·AL)과 두 Mortar 클래스다. 강체면, Nitsche, 2D, `TYPE=ELEMENT`, 이동 방향 벡터는 오류다.
  - **가정**: Abaqus 문서는 `AMPLITUDE`가 $v$의 배수인지 대체값인지 밝히지 않는다. 배수로 구현했다.
- **(e) 면-면 AL**: `*CONTACT PAIR, TYPE=SURFACE TO SURFACE`와 `*SURFACE BEHAVIOR, AUGMENTED LAGRANGE`를 읽어 Mortar 클래스로 보낸다. 승수는 수락된 반복에서만 갱신한다(종전 대미끄럼 클래스는 `assemble()` 호출마다 갱신했다).
- **AL 기본 강성 1000배**: Abaqus 기본값이다(선형 페널티는 10배). 2D를 포함한 `ContactPair` 전체에 적용된다.
- **해결한 실패 2건 (2026-12-14)**:
  - 소미끄럼 면-면 AL이 1000배 강성에서 수렴하지 않던 원인은 접선이 아니라 `get_active_set` 누락이었다. 풀이기가 접촉 상태 변화를 몰라 선탐색이 걸음을 잘랐다. 계약을 구현한 뒤 증분당 3~6회에 수렴한다.
  - `test_deck06_contact::test_step1_dual_mortar`의 2.6% 차이는 페널티 유연성이다. 강성 x1/x3/x10/x100/x1000에서 -6491.5/-6637.5/-6690.2/-6711.0/-6712.5 N이며 오차는 $1/k$에 비례한다. **테스트 기준을 바꿨다**: 기본 강성에서 -6666±2% 대신, x100에서 Nitsche 값과 1% 이내이고 오차가 $1/k$ 법칙을 따를 것.
- **함께 고친 기존 결함**: 대미끄럼 클래스는 고정(freeze)된 절점이 모두 벌어지면 힘을 0으로 돌려줬다. 노드-면 클래스의 고정 분기는 AL 승수를 빼고 $k\cdot g$만 썼다(승수를 갱신해도 힘이 변하지 않음).
- **2D 강체선 접촉(`constraint/surface_contact2d.py`)**: AL 승수와 압력-관통 법칙을 저장만 하고 쓰지 않았고, 승수 갱신 호출은 인자 이름이 달라 `TypeError`였다. AL·법칙·접촉 고정을 구현하고, 마찰·접촉 안정화는 거부하도록 했다. 2D 풀이기에도 승수 고정점 수락 게이트를 넣었다. 테스트: `tests/test_p1_1_rigid_line_2d.py`(Red 3/3 후 Green).
- **미구현**: `R3(c)`의 진짜 LM+PDASS. 현재 `DUAL_MORTAR`는 쌍대 기저를 쓰는 페널티/AL이다.

- **코드 리뷰(2026-12-15, 별도 에이전트)와 조치**. 확인 후 고친 것:
  - 2D 변형체 접촉(`surface_contact2d_deformable.py`)의 AL이 순수 페널티였고 압력-관통 법칙도 무시했다. 둘을 구현했다. 마스터 선분의 바깥 방향도 슬레이브 위치로 추정해 맞닿거나 겹친 면에서 틀릴 수 있었으므로 3D처럼 요소 내부점으로 정한다.
  - `GeneralContact` Mortar가 상호작용 특성과 자동 강성을 무시했다. `ContactPair`와 같은 규칙(`mortar_penalty_stiffness`)을 쓴다. **동작 변화**: 강성을 주지 않으면 1e8 대신 하부 요소 강성의 10배다.
  - 스텝 체크포인트가 접촉 승수·허용 관통을 저장하지 않았다. 이제 저장한다.
  - 대미끄럼 클래스의 `get_active_set`이 절대 문턱(1e-4, 1e-7)을 써서 작은 압력의 접촉을 열린 것으로 보고했다. 힘이 있으면 닫힌 것으로 본다.
  - 삼각형 면(사면체·쐐기 요소)은 두 Mortar 클래스에서 종전에도 `IndexError`로 죽었다. 생성 시점에 `NotImplementedError`로 거부한다(미지원 유지).
  - 실측: 면이 마스터 가장자리를 벗어날 때 힘은 덮인 면적과 함께 연속으로 0이 된다(급변 없음). **일부만 덮인 면**은 2026-12-16에 해결했다(§3.8).
  - 미확인: Riks·모달·양해법과 `*RIGID BODY`·`*CONTACT INTERFERENCE`의 조합.
  - 남김: `solve_step_augmented`/`solve_augmented_step`의 `augment_tol`은 쌍의 허용치와 별개인 절대값이다(벤치마크에서만 호출).

### 3.6 T6 구현 기록 — `*RIGID BODY` (2026-12-14, 브랜치 `worktree-agent-ac01251978913aa77`, 커밋 `b1bac7d`)

- 2026-12-14에 master 작업 트리로 합쳤다(커밋 `3b17138`, 충돌 없음).
- **통합 중 발견한 결함**: Newton 반복의 `u`에는 슬레이브의 새 위치가 없어서(조립 함수 안에서만 반영) AL 승수 갱신과 수락 판정이 지난 증분의 위치를 봤다. 그 결과 강체로 누르는 AL 접촉이 승수 없이 순수 페널티 값으로 수락됐다(9.995, 정답 10.0). 두 Newton 루프가 공유하는 `_update_contact_state`와 `_freeze_lift_ok`에서 슬레이브를 먼저 강제하도록 고쳤다. 테스트: `test_augmented_lagrange_contact_under_a_rigid_body`.
- **RP 번호 제약 해제**: `DofMap`을 모르는 구속에는 풀이기가 병진 자유도만 모은 벡터를 주고 힘·접선을 전역 번호로 옮긴다(`dof_map.constraint_u`, `constraint_to_global`). 기준 노드가 둘 이상이거나 솔리드 절점보다 앞에 있어도 접촉을 쓸 수 있다. 종전의 거부 검사 `check_constraint_dof_support`는 없앴고, 그 거부를 요구하던 `P1-3` 테스트는 올바른 DOF에 작용하는지 보는 테스트로 바꿨다.
- `solver/elimination.py`의 `elimination(u) -> EliminationTerms` 계약을 `T5` `*TIE`($u_s = D^{-1}M u_m$)가 그대로 쓴다.
- 거부하는 조합: 동역학(HHT), 안정화, `*TRANSFORM`, 연쇄 소거(강체면 타이는 제외, 3.7), 슬레이브 DOF의 경계조건, `emcs` 적분기, `ISOTHERMAL`, `POSITION=CENTER OF MASS`, 해석적 강체면 단독. 회전 크기는 제한하지 않는다(자유로운 RP 회전은 $2\pi$에서 특이).

### 3.7 T5 구현 기록 — `*TIE` (2026-12-15, 별도 브랜치 `worktree-agent-a855525f6018611e9` 커밋 `fd94a9e`에서 통합)

- **방식**: 종속 절점을 $u_s = W u_m$으로 정확히 소거한다. 면-면은 공용 커널의 $D^{-1}M$, 노드-면은 최근접점 보간(`contact/tie_weights.py`). 2D는 선분을 사각형으로 돌출해 같은 커널을 쓴다. 축대칭은 원주 가중.
- **Abaqus 2025 기본값**(*TIE, Mesh Tie Constraints, Overconstraint Checks 페이지): 면-면, `ADJUST=YES`(무응력 이동), 위치 허용치는 주 면 대각선의 10%(면-면) / 5%(노드-면), 허용치 밖 절점은 경고 후 자유. 문서에 없는 해석: "상당 부분"은 면적의 50%, "대표 대각선"은 평균, 하나도 묶이지 않으면 오류.
- **강체면 타이**: 주 면이 `*RIGID BODY`에 속하면 강체 식을 대입해 기준점 DOF로 바로 소거한다(`elimination.resolve_chains`). 2D·3D에서 유한 회전 무응력(1e-8), 기준점 힘·모멘트 닫힌식, 응축 접선의 유한차분(1e-6) 확인. 폴딩 모델(강체 판 + 디스플레이)에 필요하다.
- **하중·경계조건**: 종속 절점의 하중은 조립한 내력에서 뺀 뒤 응축한다. 현재 모멘트 팔과 하중 강성이 자동으로 들어가고 반력에도 포함된다. `*RIGID BODY` 슬레이브의 하중도 같은 방식으로 받는다(종전에는 거부, 테스트 1건 교체). 주 절점 모두가 같은 경계조건이면 종속 절점의 조건은 중복으로 보고 받아들이고, 아니면 과구속 오류.
- **거부**: 절점 기반 주 면, 2차 면, 회전 DOF가 있는 면 절점, 틈이 있는 `ADJUST=NO`, 이중 타이, 타이-타이 연쇄, `*DYNAMIC`·`STABILIZE`·`*TRANSFORM`, `CONSTRAINT RATIO`, `CYCLIC SYMMETRY`.
- **한계**: `ADJUST`는 최근접점이 아니라 $W X_m$에 놓는다(곡면 차이 미측정). 노드-면 탐색은 7,225 절점에 약 20초. 쐐기·사면체 면은 전체 해석 미검증. 실제 Abaqus와 비교하지 않았다.
- **2차 코드 리뷰(2026-12-15)와 조치**. 고친 것:
  - RP 번호 제약을 없애면서 `output/recovery2d.py`·`recovery3d.py`의 `U`·`RF`·`S`가 RP 뒤 절점에서 틀렸다(전역 벡터를 `dim*node+d`로 읽음). 병진 DOF를 모아 읽도록 고쳤다.
  - `time_integrator="emcs"`가 `*TIE`를 조용히 무시했다. 거부한다.
  - 2D 접촉이 강성 0(표 법칙의 평탄 구간)을 열린 것으로 처리해 힘을 버렸다.
  - 주 면 가장자리를 허용치보다 더 벗어난 종속 절점이 외삽 가중치(-0.4, 1.4)로 묶였다. 이제 경고하고 자유로 둔다.
  - 남김: 체크포인트 뒤에 만들어진 접촉의 승수는 되돌리지 않는다. 3D 변형체 노드-면 접촉의 `CPRESS` 출력이 0이다(`recovery3d.py`가 없는 이름 `_pairs`를 찾음, 기존 결함). 기본 `C3D8`은 큰 처짐에서 내력의 모멘트 평형이 2% 어긋난다(`C3D8_FBAR`는 0, 기존 특성).
- **테스트**: `tests/test_p1_1_tie.py` 63건. `test_tie_without_solver_implementation_fails_at_solve_not_silently`는 전제(미구현)가 사라져 허용치 밖 쌍이 오류를 내는지 보는 테스트로 바꿨다.

### 3.8 일부만 덮인 면의 기저 (2026-12-16)

- **결함**: 종속 면이 주 면의 가장자리를 벗어나면 힘이 `압력 x 덮인 면적`과 달랐다. 가중 기저 `A`와 `D`를 면 전체로 적분했기 때문이다. 절반이 덮인 단일 면에서 DUAL 1.56배, STANDARD 0.63배였다. 2D `DualMortarContactConstraint2D`도 같은 결함이 있었다.
- **수정**: `A = D M^-1`, `D_a = int N_a`를 **덮인 부분에서만** 적분한다(Cichosz & Bischoff 2011, Popp 등 2013). `ΣΨ = 1`과 `∫Ψ_a = D_a`가 유지되어 균일 관통의 압력과 합력 위치가 정확하다. 3D 접선은 기저의 변화까지 미분한다. 질량 행렬이 특이해지는 가는 띠(조건수 1e10 초과)만 `A = I`를 쓴다.
- **2D에서 함께 고친 것**: 보간한 쌍대 압력이 음수인 적분점을 버려 힘이 접선과 맞지 않던 것, `total_normal_force`가 힘이 아니라 절점 압력의 합이던 것, 상태 복원 뒤 기저가 갱신되지 않을 수 있던 것.
- **테스트**: 덮인 비율 0.999~0.001의 힘·합력 위치(3D 두 클래스 x 기저 2종 x 메시 2종, 2D는 100%까지). 수정 전 3D 대미끄럼 20건 실패. 기대값은 그대로 두고 입력만 고친 기존 테스트 2건: 주 면이 종속 면 자신이거나 같은 방향을 향해 접촉이 성립하지 않던 것(`test_wohlmuth_biorthogonality`, `test_finite_sliding_mortar_supports_standard_and_dual`).
- **남음**: 2D 대미끄럼 접선은 법선·구간 경계·기저의 변화를 뺀 근사다(종전과 같음, `P1-2`).

- **접촉 출력(`CPRESS` 등)은 믿을 수 없다(코드 확인, 기존 결함, `P1-2`에서 설계)**: mortar 클래스와 3D 변형체 노드-면은 `CPRESS`·`COPEN`이 항상 0이고, 절점 스프링 클래스는 압력이 아니라 힘을 낸다. 2D는 AL 승수와 압력-침투 법칙을 무시한다(`output/recovery2d.py`·`recovery3d.py`가 클래스 이름 대신 속성 유무로 분기). 접촉 클래스가 절점별 압력·간격·상태를 직접 내는 공통 계약이 필요하다.

---

## 4. 비범위 (Non-Goals)

- 대미끄럼 Coulomb 마찰·비대칭 접선·PDASS 마찰·Grippo 선형탐색 (`P1-2`).
- 쉘 접촉 오프셋·`MITC4+` (`P4-1`), 열 접촉 `*GAP CONDUCTANCE` (`P5`).
- IPC를 주력 접촉으로 쓰는 것 (`ADR-Q1`에서 기각).
- 3D `Coupling`의 회전 **페널티 강성** (`P4-1`; 단 `*RIGID BODY` 운동학적 소거는 `R6`에 포함).

---

## 5. Deep-Module 경계 및 TDD 시임(Seam) 표 (`S1`–`S4`)

> **사전 합의 규칙 (`tdd` 스킬)**: 내부 협력자 모킹·동어반복 단언 금지. 실제 `Model`·`DynamicSolver3D`·접촉 클래스를 쓴다. **아래 표가 사용자에게 합의되기 전에는 테스트 코드를 쓰지 않는다.**

| 시임 ID | 공개 경계 | 포착하는 것 (Catches) | 놓치는 것 (Misses) | 독립 기대값 출처 |
|---|---|---|---|---|
| **S1** | `DynamicSolver3D.solve_step`(+ hooks 경로)와 `augmented_lagrange` 구속의 수락·승수 갱신 계약 | 힘 잔차만 보고 수락해 승수 고정점·관통(길이)이 남은 채 `converged=True`가 되는 것, 두 Newton 루프 간 불일치, 이중 갱신(과이완) | 접촉 기하 정확도, 마찰 | ① 물리 불변식: 처방 변위 반력의 합 = 접촉 법선력의 합(작용-반작용). 닫힌 형식 후보는 2블록 직렬 1D 압축 $F=\delta\,/\,(L_1/E_1A+L_2/E_2A)$이며 기존 픽스처의 기하·재료와 대조한 뒤 Gate 2에서 확정(현재 미확인) ② 기존 테스트의 `1e-8` 관통 바닥(완화 금지) ③ 수락 시점 불변식: 평형(`r/q <= R_n`) **그리고** $\max_s|\max(0,\lambda+k\,\text{pen})-\lambda|/k \le$ 허용치 |
| **S2** | 면-면 기하 커널 공개 함수(후보 쌍 → 클립 다각형 → $D, M, \tilde g$)와 그것을 쓰는 Mortar 클래스의 `assemble` | 비정합 메쉬에서 $M$ 적분 오류, 클립 누락·중복 면적, 90° 회전 시 $\tilde g$ 변화, 세 클립 구현의 불일치 | 비선형 수렴, 마찰 | ① Puso–Laursen(2004) 비정합 패치: 상수 응력장 재현, 완전 클립 면적 합 = 겹침 면적 ② 90° 강체 회전 불변 ③ C8 FD `< 1e-6` |
| **S3** | 집행기 3종과 `contact_catalog.resolve_contact` / 접촉 `assemble` 계약, `*CONTACT INTERFERENCE` | 집행 요청 침묵 무시(`GeneralContact3D`), 초기 간섭 오해석, $k_n$ 스케일 오류 | 대변형 마찰 | ① 강성비 `1e5` / $g_0<0$ 초기 간섭에서 단조 반력, $\hat t=1$ 관통 0 ② Hertz 해석해(기존 `test_hertz_contact_benchmark`) ③ 카탈로그: 지원하지 않는 조합은 `NotImplementedError` |
| **S4** | `Model`/`.inp` `*TIE`·`*RIGID BODY` → 풀린 변위 | 응축 $T^TKT$ 오류, 슬레이브 변위 불일치, RP 회전 미연결 | 접촉(`S2`·`S3`) | ① 강체 병진·회전에서 $u_s = u_{RP}+\theta\times r$ 정확 일치 ② 타이된 두 블록의 이음매 없는 인장 해(균일 응력 패치) ③ `rbe2_condensed`/기존 `SurfaceTieConstraint3D`와 교차 비교 |

---

## 6. 슬라이스 분해 및 실행 순서

> **규칙**: 슬라이스마다 **Red(실패 실측) → 최소 Green(통과 실측)**. 리팩터링은 `Gate 4`에서만. 큰 슬라이스(`T3`, `T4`)의 구현은 Opus 위임이 허용된다(`MASTER_PLAN.md §4.0` Gate 3).
> 제안 순서는 **작고 독립이며 기존 실패를 닫는 것부터**다. 최종 순서는 `§8` 결정에 따른다.

| 슬라이스 ID | 단계 구분 | 선행 | 전달 행위 | 대상 시임 | Red→Green 상태 |
|---|---|---|---|---|---|
| **T1** | `Slice` | None | 3D AL 수락·승수 갱신 계약: 승수 고정점(길이 허용치) 수락 게이트를 두 Newton 루프의 공유 헬퍼로 추가, 실패 테스트 해소 | `S1` | `Green, 3b17138` |
| **T2** | `Expand` | None | 단일 면-면 기하 커널 신규 추가(`FlatBVHTree3D` 승격 포함) + Puso–Laursen/90° 회전 테스트 | `S2` | `Green, 3b17138` |
| **T3** | `Migrate` | `T2` | Mortar 클래스(소변형·대미끄럼)를 신규 커널로 이관, 중복 클립 구현 삭제(`Contract`) | `S2` | `Green, 3b17138 (T3b 포함)` |
| **T4** | `Slice` | `T2` | 집행기 3종 정리, 자동 $k_n$ 재정의(`s≈10`, 연질측), `GeneralContact3D` 침묵 무시 해소, `*CONTACT INTERFERENCE` | `S3` | `a~e Green, 3b17138; LM+PDASS 미구현` |
| **T5** | `Slice` | `P1-3` | `Model` `*TIE`($T^TKT$ 응축) 연결, 강체면 타이 포함 | `S4` | `Green, 3b17138` |
| **T6** | `Slice` | `P1-3` | `Model` `*RIGID BODY` 운동학적 소거(RP 회전 포함), 2D·3D | `S4` | `Green, 3b17138` |
| **T7** | `Contract & Gate 4` | `T1~T6` | 2축 `code-review`, 전체 회귀 A/B, `MASTER_PLAN.md §5` 갱신 | `S1..S4` | `진행 중` |

---

## 7. 완료 기준 & Gate 4 체크리스트

- [ ] **Gate 2**: `S1`–`S4` 시임 표 사전 합의
- [ ] **Gate 3**: 모든 슬라이스 Red 선행 → 최소 Green
- [ ] **Gate 4 (Standards 축)**: [`GEMINI.md`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GEMINI.md) / [`LESSONS_LEARNED.md`](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/LESSONS_LEARNED.md) 점검(특히 #1 이중 실행 경로, `cache=True` 호출자 재컴파일 확인 §4.19)
- [ ] **Gate 4 (Spec 축)**: `R1`–`R8` 구현 및 `§4 비범위` 준수
- [ ] **Gate 4 (리팩터링)**: 정리 후 `S1`–`S4` 테스트 무수정 Green
- [ ] **Gate 4 (2차 독립 검증)**: 전체 `pytest tests/`를 HEAD와 A/B(실패 id 집합·건별 오류 줄 비교), 접촉 스위트 PASSED 수 유지, `tests/inp_corpus/` 직접 실행
- [ ] **문서 동기화**: `§8` 기록 + `MASTER_PLAN.md` 대시보드·`§4.3`·`§5`

---

## 8. 열린 질문 (Gate 2 전 사용자 결정 필요) & 실측 결과

### 8.1 사용자 결정이 필요한 것

1. ~~**패키지 분할/순서**~~ **결정됨 (2026-12-13, "권장으로 진행")**: `T1`(3D AL)을 먼저 끝내 별도 커밋으로 닫는다.
2. ~~**`T1`의 기본 허용치**~~ **결정됨 (2026-12-13, 사용자: "유한 미끄럼 면-면을 사용하는 경우도 고려하고 abaqus 옵션을 모두 수용하도록 하자")**:
   AL 수락 계약은 Abaqus `*CONTACT CONTROLS`의 **`RELATIVE PENETRATION TOLERANCE`**(기본 0.1%, **유한 미끄럼 면-면은 5%**, 특성 면 치수 대비)와 **`ABSOLUTE PENETRATION TOLERANCE`**(상호 배타, 둘 다 주면 명시 오류)를 **모두 수용**하고, 생략 시 접촉 이산화에 따라 위 기본값을 쓴다. 이 테스트는 절대 `1e-8`을 명시 요청한다(단언 불변, 픽스처 생성부에 파라미터 추가). 쌍대 Newton 단계 가속기는 필수가 아니므로 별도 슬라이스로 분리한다.
   *(아래는 결정 전 분석 기록)* **기본 허용치(설계 결정)**: 원인은 확인됐다(`§2.1`). 수락에 승수 고정점 게이트를 넣으면 `1e-8`은 달성되지만, 현재 Uzawa만으로는 이 픽스처에서 약 70회 반복이 든다. Opus 자문의 권고: 게이트(공유 헬퍼, 양 Newton 루프)를 먼저 넣고, 이어서 **쌍대 Newton 단계**(활성 집합에서 $S=B K_T^{-1}B^T$, 같은 분해 재사용)로 가속한다. 결정할 것: 기본 허용치를 (a) 절대 `1e-8`로 두고 가속기를 함께 도입(권고) 할지, (b) 면 크기에 비례한 기본값으로 두고 이 테스트가 `1e-8`을 명시 요청하도록 호출을 바꿀지(단언은 유지하지만 테스트 호출을 수정하게 됨 — 기대값 약화로 볼 여지가 있음). 테스트의 외부 `update_augmented_multipliers` 호출은 수락 시점에 `u`가 움직이지 않으므로 과이완 ω=2와 같고, 수렴 후에는 무해하다.
   **문헌·문서 조사 결과 (2026-12-13, 직접 읽은 것만)**:
   - Abaqus/Standard 2025 문서(`*CONTACT CONTROLS`, [VT 미러](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKEYRefMap/simakey-r-contactcontrols.htm)): 증강 라그랑지 구속에만 적용되는 **`RELATIVE PENETRATION TOLERANCE`**(허용 관통 / "characteristic contact surface face dimension"의 비)의 기본값은 **0.1%**, 유한 미끄럼 면-면 접촉은 **5%**. 상호 배타 파라미터로 **`ABSOLUTE PENETRATION TOLERANCE`**가 있다. 특성 면 치수의 산정 방식은 문서에 없다(미확인). 즉 Abaqus의 수락 계약에는 **관통 허용치가 들어 있고**, 절대/상대 둘 다 선택 가능하다.
   - MOOSE/BISON `AugmentedLagrangianContact`([문서](https://mooseframework.inl.gov/moose/source/convergence/AugmentedLagrangianContactConvergence.html)): 중첩 구조 — 승수를 고정한 내부 풀이 → **구속 만족 여부 검사** → 미수렴이면 승수 갱신 후 내부 풀이 반복. 승수 갱신 상한 기본 100회, `acceptable_iterations` 이후에는 완화 허용치(`acceptable_multiplier`배)를 수락. (Abaqus 문서에서 "augmentation 반복 상한 기본값"은 이번에 확인하지 못했다.)
   - Wohlmuth, Acta Numerica 2011 ([링크](https://www.cambridge.org/core/journals/acta-numerica/article/variationally-consistent-discretization-schemes-and-numerical-algorithms-for-contact-problems/7B66B8B7573361A299206BE15E1B325D)) 및 Hüeber–Stadler–Wohlmuth: 반평활 Newton = PDASS는 **초선형** 수렴이며 승수를 미지수로 함께 푼다. 이는 Opus가 권고한 쌍대 Newton 단계와 같은 계열이다. 이번 조사에서 "gap 기반 수렴 허용치" 수치는 찾지 못했다(미확인).
   - 프로젝트 규칙(메모리 `feedback_abaqus_defaults`): 생략된 입력은 **Abaqus Keywords Guide 기본값**을 따르고 사내 임의값을 쓰지 않는다 → 기본 허용치는 상대 0.1%가 일관적이다. 이 경우 이 테스트의 `1e-8`은 **절대 허용치 `1e-8`을 명시 요청**하는 방식(Abaqus `ABSOLUTE PENETRATION TOLERANCE`에 해당)으로 충족되고, 단언은 그대로지만 픽스처 생성부에 파라미터가 추가된다.
3. **"`Nitsche` 주력 경로 정리"의 정의**: `ADR-Q1`은 Nitsche를 주력으로 쓰지 않기로 했다. `MASTER_PLAN.md §4.3`의 "정리"가 (i) 삭제, (ii) 보존하되 카탈로그에서 비주력 표시, (iii) 그대로 둠 중 무엇인가.
4. **`test_deck06_contact::test_increment_log_records_real_increments`** (`assert 3 >= 4`)를 `P1-1` 범위로 볼지. 원인 미분석.
5. ~~**`*RIGID BODY` 범위**~~ **결정됨 ("권장으로 진행")**: `R6`의 운동학적 소거(3D 회전 포함)를 `P1-1`에 포함한다. *(근거: 포함 — `P1-3`이 RP 회전 DOF를 열었고 이 구현이 `P1-3` 열린 항목("3D `Coupling` 회전 강성")의 실용적 해소다.)*
6. **`[원문 재확인]` 항목**: Abaqus의 $k_n$ 기본 배수 `s`(≈10), $R_p$·$I_p$ 적용 반복 수. 근거 문서가 없으면 구현은 파라미터로 노출하고 기본값은 문서화된 가정으로 둔다. **확인됨(2026-12-13)**: Abaqus 2025 문서의 기본 배수는 선형 페널티 10, 증강 라그랑지 1000이다.

### 8.2 실측 결과

**전체 회귀 (2026-12-16, 기준선은 `P1-3` 종료 시점의 실패 21건)**

- 커밋 `3b17138`: 2365 passed / 21 failed. 해소 1건(`test_augmented_lagrangian_now_wired_for_deformable_hard`), 새 실패 1건(`test_p2_output_vars.py::...::test_contact_field_output_recovery_3d`). 새 실패는 출력이 `DofMap`으로 절점 변위를 모으는데 테스트의 가짜 풀이기에 `DofMap`이 없던 것이고, 가짜 풀이기에 추가해 해소했다(기대값 불변).
- `§3.8`과 `P1-2` T1·T2·T4를 더한 트리: 2513 passed / 20 failed / 24 skipped / 26 xfailed(새 실패 0, 실패 20건은 모두 기준선에 있던 것).
- `python -m verification.run_all --changed bf0b0d9`: 13개 중 12개 통과. 실패는 Gulati 2점 굽힘 하나이고 `bf0b0d9`부터 있던 것이다(오차 30.17 %, 값 같음).
- **남음**: LM+PDASS(`R3(c)`), `§8.1`의 미결정 항목(3, 4). `test_deck06_contact::test_increment_log_records_real_increments`는 기준선부터 실패하며 원인은 분석하지 않았다.
