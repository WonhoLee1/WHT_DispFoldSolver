# [교차 기술 자문 요청] WHT_DispFoldSolver 마스터 플랜 및 P0–P1 수치해석·아키텍처 교차 검토 (to Carbon)

> **⚠️ 필독 지시사항 (Carbon 응답 규칙)**
> 1. **절대로 저장소 내 어떤 파일도 생성·수정·삭제하거나 도구(Read, Edit, Bash 등)를 호출하지 마십시오.**
> 2. **오직 표준 출력(stdout)으로 순수 한국어 Markdown 기술 검토 보고서만 작성하십시오.**
> 3. 모든 수식, 알고리즘, 수치해석 판단은 Abaqus/Standard Theory & Analysis User's Guide, Simo & Laursen (1992), Laursen & Simo (1993), Popp et al. (2009/2012), Klinkel & Govindjee (2002), Crisfield (1991), Ko/Lee/Bathe (2014/2017), Rank/Katz/Werner (1983) 등 공인된 원전과 아래 제시된 **실측 코드·로그 사실**에 근거하여 엄밀하게 답하십시오.
> 4. 확실하지 않거나 원문 확인이 필요한 Abaqus 기본값·수치에는 추측하지 말고 명시적으로 구분해 주십시오.

---

## 0. 프로젝트 현황 및 선행 Opus 자문 요약 (`HEAD: 039c8e4`)

- **최종 비전 (6대 핵심 축)**: (1) 선형 정적, (2) 비선형 구조(`NLGEOM=YES`, Riks), (3) 비선형 동해석(HHT-α, EMCS/EDMC), (4) 비선형 재료(21개 구성방정식), (5) 고수렴성 접촉 비선형, (6) 열전달 및 열-구조 연성.
- **대표 벤치마크 극한 조건 (14층 폴더블 디스플레이 90°/side 폴딩)**: PET($E=4000\text{ MPa}$, J2) + Cover Glass + 초연질 PSA($\mu\approx 0.0156\text{ MPa}$, $\nu\to 0.499\text{–}0.4999$, AR=33, 공칭 전단 최대 700%), 순수 변위/회전 제어, `*TIE` + 플레이트/자기접촉.
- **라이브 실측 기준선**: 4개 배치 총 **373 passed, 1 FAILED** (`tests/test_dual_mortar_2d.py::test_uzawa_augmented_lagrangian_contraction`만 실패, `6.212242e-06`에서 정체).
- **Claude Opus CLI Q1–Q8 주요 권고 (`MASTER_PLAN.md §4.1`)**:
  - **ADR-Q1 (접촉)**: 이산화(Segment-to-Segment Mortar 커널 단일화: `FlatBVHTree3D` + `sutherland_hodgman_clip_quad4_numba`)와 집행(자동스케일 Penalty[+선택 CCD], ALM, Dual Mortar LM+PDASS) 분리. `Nitsche`/`IPC` 주력 배제.
  - **ADR-Q2 (마찰)**: 완전 비대칭 일관 접선 + PARDISO LU + PDASS + Grippo 비단조 Line Search($M=5$) + 증분 내 $\mu=0$ 예측자 + 부분 피복 요소 $D_e,M_e$ 재적분 / 2차 Popp 기저 / 절점압력 $p_j=\lambda_j/D_{jj}$ + 9종 접촉 `ContactState` 계약.
  - **ADR-Q3 (수렴)**: Abaqus Field R&C ($R_n=0.005, C_n=0.01$) + 절점 국소 정규화 AND 결합 + 변위 단독 수락 폐지 + `SolutionControl` 연결 + SDI 게이트.
  - **ADR-Q4 (재료/요소)**: Total-form 3D $F$ **계약 A** 단일화(N6), 평면응력/쉘 `S33=0` 중첩 Newton, PSA는 `Q1P0` Hybrid(`CPE4H`/`C3D8H`) 유지 + 22° 실패 5단 판별(C8 FD → PARDISO inertia → 모서리 Jacobian → `iparm(14)` → line search).
  - **ADR-Q5 (동해석)**: HHT-α 기본 + 상시 에너지 감사(ALLKE~ETOTAL) + 비선형 재료별 discrete-gradient EMCS/EDMC 플러그인(선형 전용 `EMCSSolver3D` 대체).
  - **ADR-Q6 (`*VISCO`/`RIKS`)**: `CETOL` 점성변형률 속도 차이 오차추정, Batoz–Dhatt 2-solve Riks + Ramm 폴백 + Feng 부호 + 연화용 소산 기반 호장.
  - **ADR-Q7 (DOF/쉘)**: **가변 DOF CSR(`node_dof_ptr`)을 P4에서 P1(`P1-3`)로 상향 병행**, 원전 TL degenerated-continuum `MITC4+`/`MITC3+` + 지수 사상 + 접합부 한정 Hughes–Brezzi 드릴링.
  - **ADR-Q8 (열/연성)**: Backward Euler($\theta=1$) + Lumped/HRZ + 엔탈피 secant 잠열 + `T0 → T1(순차) → T2(SEPARATED) → T3(MONOLITHIC)`.

---

## 1. Carbon 교차 검토 질의 (Q-C1 ~ Q-C5)

### Q-C1. `P0-1`/`P0-2` Uzawa `6.212242e-06` 정체 근본 원인 및 단일루프 PDASS ↔ 외부 Uzawa 공존 계약
`tests/test_dual_mortar_2d.py::test_uzawa_augmented_lagrangian_contraction`을 직접 프로브한 결과 다음과 같은 실측 로그를 얻었습니다 (`k_contact = 2.0e6`, `D_global = {13: 0.125, 14..16: 0.25, 17: 0.125}`):
- `cycle=0`: `iters=5, r_norm=15.01, g_tilde=+1.0653e-05, lam_new=692.948`
- `cycle=1`: `iters=2, r_norm=13.12, g_tilde=-9.309e-06, lam_new=655.7121`
- `cycle=2`: `iters=2, r_norm=11.46, g_tilde=+8.135e-06, lam_new=688.2516`
- `cycle=3`: `iters=2, r_norm=10.02, g_tilde=-7.109e-06, lam_new=659.8162`
- `cycle=4`: `iters=2, r_norm=8.755, g_tilde=+6.212e-06, lam_new=684.6651`

원인 분석 결과 **두 결함의 합작**으로 나타났습니다:
1. `DynamicSolver2D._solve_step_newton`이 `r_tol=0.05` 때문에 `iter=2`에서 `r_norm = 15 N` 잔차 상태를 조기 수락함 (`DynamicSolver3D`와 달리 `STRICT` AND 판정 및 `SolutionControl` 미적용).
2. `iter=1` 끝(836–838행)에서 내부 `update_augmented_multipliers(u_k, omega=1.0)`를 이미 1회 호출했는데, `iter=2`가 아무 step도 밟지 않고 즉시 return한 뒤, 외부 테스트(`test_dual_mortar_2d.py:304`)가 **동일한 `u`에 대해** `update_augmented_multipliers`를 1회 더 호출함. 결과적으로 동일 `u`에 $\omega_{\text{eff}} = 2.0$ 이 적용되어 유효 수축률이 $\frac{K_{\text{struct}}-k_c}{K_{\text{struct}}+k_c} = \frac{1.346\times 10^5 - 2\times 10^6}{1.346\times 10^5 + 2\times 10^6} = -0.87389$ (실측 `-0.8738`과 5자리 일치!)로 부호 진동하며 감쇠가 극도로 느려짐.

**질문:**
1. `DynamicSolver2D`에 `DynamicSolver3D` 방식의 단일루프 PDASS (`solve_step` 내부 accepted Newton iterate마다 `update_augmented_multipliers` 호출) + 엄격한 수렴 판정(`STRICT`)을 적용하면:
   - 첫 `solve_step` 내부에서 PDASS가 이미 수렴하여 마지막 `u`에서 `g_tilde`가 $10^{-10}$ 이하로 떨어지는지,
   - 그런데 `test_dual_mortar_2d.py`의 `cycle=0..4` 루프 및 `test_surface_to_surface_contact.py`, `test_augmented_lagrangian_contact.py`처럼 **외부 루프**가 `solve_step()` 후 다시 `update_augmented_multipliers()`를 호출하는 레거시 테스트·API와 **단일루프 PDASS**가 충돌/이중갱신 없이 공존하려면 `solve_step` 및 `update_augmented_multipliers` 계약을 어떻게 설계해야 합니까? (예: `solve_step` 내부 PDASS가 수렴된 최종 `u`에서 잔차 검사와 multiplier 갱신 순서를 어떻게 두어야 마지막 수락 상태에서 `r_free ≈ 0`과 `g_tilde ≈ 0`을 동시에 보장하는가?)
2. 특히 `DynamicSolver2D._solve_step_newton`에서 `du_norm < 1e-4` 단독 수락을 폐지하고 `STRICT` (`resid_ok AND corr_ok`, 단 선형 증분 예외 `r_norm <= 1e-8 * q` 또는 `iter == 1` 후 `iter == 2` 검사)를 적용할 때, `update_augmented_multipliers`가 `r_free`를 다시 키우는 순환과 `c_max <= C_n * du_inc_max` 조건 사이의 정합성을 어떻게 맞춰야 합니까?

### Q-C2. `P0-1` 회전 불변 절점 국소 정규화 $s_n$ 및 Abaqus Field R&C 상세 설계
Opus는 강성비 $10^5$ 문제를 풀기 위해 성분별 `|r_i| <= R_n * max(s_i, eps * q_avg)`를 제안했습니다. 그러나 2D/3D에서 성분별($x, y, z$) 비교는 **좌표계 회전 불변성(Frame Indifference)** 이 깨집니다(예: 45° 회전된 하중/경계에서 한 성분의 `s_i`가 0에 가깝고 노이즈에 취약해짐).
1. 이를 **절점 유클리드 벡터 크기**로 재정의한 아래 식의 수치적·역학적 타당성을 평가하십시오:
   $$s_n = \sum_{e \ni n} \|\mathbf{f}^e_{\text{int},n}\|_2 + \|\mathbf{f}_{\text{ext},n}\|_2 + \|\mathbf{f}_{c,n}\|_2 + \|\mathbf{f}_{\text{th},n}\|_2, \qquad \|\mathbf{r}_{n,\text{free}}\|_2 \le R_n \max\!\big(s_n,\ \epsilon_\alpha \bar{q}_{\text{node}}\big) + r_{\text{zero}}$$
   (단, $\mathbf{r}_{n,\text{free}}$는 절점 $n$의 자유 병진 DOF 성분만 모은 부분 벡터, 회전/온도 field는 각 field별로 분리)
2. 다음 3가지 엣지 케이스에서 이 식이 잘못된 거절/수락을 일으키지 않는지 검증하십시오:
   - **(a) 롤러 경계조건 절점** (`u_x` 고정, `u_y` 자유 — `*TRANSFORM` 포함): 구속 방향의 큰 반력 $|f_{\text{int},x}|$가 $s_n$을 과도하게 키워 자유 방향 $r_y$의 검사를 느슨하게 만드는가? (구속 DOF 성분을 $s_n$에서 제외해야 하는가, 포함해야 하는가?)
   - **(b) 완전 무부하/강체 이동(rigid translation) 및 자유단 절점**: `s_n ≈ 0`, `q ≈ 0`일 때 `_r_zero = 1e3 * eps * max|diag(K)| * max|X+u|`와의 조합이 과도한 오탐을 막는지.
   - **(c) `SolutionControl`의 `CONVERGENCE CHECK` 4모드(`STRICT`, `MODERATE`, `RELAXED`, `CONCEPT DESIGN`)와의 상호작용**: `STRICT`/`MODERATE`에서만 $s_n$ AND 조건을 강제하고 `RELAXED`/`CONCEPT DESIGN`에서는 어떻게 동작해야 Abaqus 의도와 모순이 없는지.

### Q-C3. Claude Opus Q1–Q8 ADR 비판적 교차 감사 & Abaqus 원문 기본값 대조
1. **가변 DOF CSR(`P1-3`)을 `P4`에서 `P1`로 상향 병행하는 Opus 권고에 대한 실무 리스크 평가**:
   - 현재 `DynamicSolver2D`(`2 * node_idx + d`)와 `DynamicSolver3D`(`3 * node_idx + d`, `scatter_f_int_2d`, `topo_to_csr_map`, Numba DOD 커널)는 고정 stride를 가정합니다.
   - `node_dof_ptr`로 전면 전환할 때 **솔리드 전용 커널의 Numba 속도 저하 없이** 안전하게 전환하는 전략(예: 솔리드 요소 커널은 내부 2D/3D stride 유지 + 어셈블리/제약 레이어만 `elem_dof_map` 또는 `node_dof_ptr` 매핑 vs 전면 변경)을 제안하십시오.
2. **Opus의 접촉 엔진 결정(Nitsche/IPC 주력 배제, 2계층 Mortar[Penalty/ALM/Dual PDASS])의 맹점 점검**:
   - 박판 14층 디스플레이의 90° 자기접촉/모서리-모서리 폴딩 및 향후 `GeneralContact3D`에서 Dual Mortar PDASS가 취약한 지형(예: 교차(T-junction), 날카로운 모서리-모서리 접촉, 급격한 다중 쌍 동시 개폐)과 이때 Penalty+CCD 필터로 우아하게 폴백/공존하는 구체적 경계 기준은 무엇입니까?
3. **Abaqus/Standard 공식 기본값 및 문헌 수치 교차 확인**:
   - 현재 [control.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/model/control.py)의 `TimeIncrementationControl` 기본값이 `(I_0=16, I_R=16, I_P=9, I_C=25, I_L=2, I_G=4, D_G=1.25, D_C=0.25)`로 되어 있는데, 이는 **표준 Abaqus/Standard 기본값(`I_0=4, I_R=8, I_P=9, I_C=16, I_L=2, I_G=10` 또는 `I_G=8`, `D_G=1.5`, `D_C=0.25`, `N_SDI=12` 등)과 다릅니다**. (이 프로젝트에서는 과거 수렴 병목을 피하려 의도적으로 완화된 값이 들어간 것으로 보임.) Abaqus/Standard 공식 기본값과 현행 `control.py` 값의 차이 중 **수렴 정체나 조기 컷백에 미치는 영향**을 분석하고, `STANDARD` vs `ADAPTIVE` 프리셋 분리 방안을 권고하십시오.
   - 아울러 Opus가 `[원문 재확인]`으로 표기한 `APPLICATION=TRANSIENT FIDELITY / MODERATE DISSIPATION`의 HHT $\alpha$ 값, `Popp et al. (2012)` 2차 Dual Mortar 수정 기저의 $\alpha$ 값, `MITC3+` 내부 tying 거리 파라미터에 대해 정확한 원전 수식을 검증/보완해 주십시오.

### Q-C4. `P0-2` `Model`의 `*TIE` / `*RIGID BODY` 연결 전략
현재 `dispsolver/model/model.py`는 `Tie`, `RigidBody`를 `_UnimplementedConstraint`로 감싸 첫 `assemble_system()`에서 `NotImplementedError`를 발생시키며, `tests/test_inp_keyword_behavior.py::test_tie_without_solver_implementation_fails_at_solve_not_silently`가 이 동작을 테스트합니다. 한편 standalone 모듈로는 `SurfaceTieConstraint`, `SurfaceTieConstraint3D`, `rbe2_condensed`, `penalty_hinge` 등이 이미 존재합니다.
- **질문**:
  - `P0-2` 단계에서 `*TIE`와 `*RIGID BODY`를 (A) 기존 `SurfaceTieConstraint`/`SurfaceTieConstraint3D`(자동 스케일 페널티) 및 `rbe2_condensed`/`Coupling`으로 먼저 연결하고 위 테스트를 "실제 `*TIE` 강제 + 패치/합치 검증"으로 전환하는 것이 좋습니까, 아니면
  - (B) `P1-1`/`P1-3`의 Mortar 응축($u_s = D^{-1}Mu_m$) 및 가변 DOF CSR 완료 시점까지 `P0-2`에서는 `*TIE` 연결을 보류하고 `P0-2` 범위를 Uzawa 수정 + `ContactState` 9종 + JIT 워밍에 집중하는 것이 낭비 없는 엔지니어링입니까? (특히 향후 `Dual Mortar *TIE`로 대체할 때 페널티 브리지 코드가 버려질 비용 대비 이득을 평가하십시오.)

### Q-C5. `P0-2` 9종 접촉 `ContactState` 스키마 & `P2-1` `CPE4H` 22° 6번째 실패 모드 점검
1. 9개 `ContactCatalog` 클래스 중 현재 `DeformableSurfaceContactConstraint3D`만 `capture_state / restore_state`를 구현했고(`_lam`, `_gate_active`, `_anchor_xi`, `_anchor_eta`, `_anchor_face`, `pairs`), `dispsolver/solver/restart.py`도 `capture_state/restore_state`를 호출합니다. 2D/3D Penalty, ALM, Dual Mortar, Nitsche, Rigid, GeneralContact 9개 전 클래스를 아우르는 **최소 표준 `ContactState` 프로토콜**(`capture_state`, `restore_state`, `commit_state` vs `commit_friction_state`, `frozen_active_nodes` 및 `_sdi` 처리 포함)을 설계하십시오.
2. `CPE4H` Hencky→GL 전환(`6456909`) 후 14층 폴딩 22° 접선 실패에 대해, Opus가 제시한 5단 진단(C8 FD → PARDISO inertia → 모서리 Jacobian → `iparm(14)` → line search) 외에 **대변형 J2 소성 + 평면변형률 Hybrid(`CPE4H`)** 조합에서 빠뜨린 6번째 원인(예: 총라그랑주 $E=\tfrac{1}{2}(F^T F - I)$ GL 변형률 기반 소성 vs Hencky 대수 변형률 소성 정식화의 체적-편차 커플링 또는 `dt` 제어/`update_state` 타이밍 문제)이 있는지 점검하십시오.

---

## 2. 출력 형식 요구사항
1. **Q-C1 ~ Q-C5 핵심 결론 요약표**
2. **Q-C1 ~ Q-C5 상세 기술 검토 답변** (Opus ADR과의 일치/수정/보완 사항 명확히 대조)
3. **권고하는 `P0-1` / `P0-2` 착수 전 최종 수정사항 목록**
