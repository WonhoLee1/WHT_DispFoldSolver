# [기술 자문 요청] WHT_DispFoldSolver — Abaqus 급 범용 비선형 CAE 솔버 마스터 플랜 이론·수치해석 설계 질의 (Q1–Q8)

> **⚠️ 필독 지시사항 (Claude Opus 응답 규칙)**
> 1. **절대로 저장소 내 어떤 파일도 생성·수정·삭제하거나 도구(Bash, Edit, Read 등)를 호출하지 마십시오.**
> 2. **오직 표준 출력(stdout)으로 순수 한국어 Markdown 기술 자문 보고서만 작성하십시오.**
> 3. 모든 수식, 알고리즘, 수치해석 판단 기준은 **Abaqus Theory Guide, Simo & Hughes (1998), Belytschko et al. (2014), Wriggers (2006/2008), Popp & Wall (2014), Gonzalez (2000), Simo & Taylor & Pister (1985)** 등 공인된 원전 이론에 근거하여 구체적으로 논증하십시오.
> 4. 일반론적 요약을 피하고, 아래에 제시된 본 프로젝트의 **실측 수치, 기존 결함, 극한 물성·형상 조건**에 정면으로 답하는 **의사결정(ADR) 수준의 권고안**을 제시하십시오.

---

## 0. 프로젝트 배경 및 검증된 코드베이스 현주소 (2026-12-13 기준)

### 0.1 최종 비전 (6대 핵심 축)
`WHT_DispFoldSolver`를 단일 폴더블 디스플레이 해석 도구를 넘어, 다음 6대 축을 통합 지원하는 **Abaqus 급 범용 CAE 유한요소 솔버**로 완성하고자 합니다:
1. **선형 정적 해석** (`*STATIC` 선형, 다중 하중 케이스, 정확한 반력·모드/좌굴 확장 기반)
2. **비선형 구조 해석** (`*STATIC` 대변형/대회전 `NLGEOM=YES`, Riks 호장법)
3. **비선형 동해석** (`*DYNAMIC` 암시적 HHT-α / Newmark-β 및 에너지-모멘텀 보존 EMCS/EDMC)
4. **비선형 재료 모델** (21개 구성방정식: 초탄성, J2/Drucker-Prager/Hill/Gurson 소성, 점탄성 Prony+WLF, 크립, CDP, cohesive 등)
5. **고수렴성 접촉 비선형** (극한 강성비·대미끄럼·자기접촉·간섭 맞춤에서도 안정적으로 수렴하는 핵심 차별화 기술)
6. **열전달 및 열-구조 연성 해석** (`*HEAT TRANSFER`, `*COUPLED TEMPERATURE-DISPLACEMENT`, `*GAP CONDUCTANCE`)

### 0.2 대표 벤치마크(14층 폴더블 디스플레이 폴딩)의 수치적 극한 조건
- **다층 적층 구조**: PET ($E = 4000\text{ MPa}$, J2 소성) + Cover Glass + 초연질 PSA (점탄성/Arruda-Boyce/Neo-Hookean, $\mu \approx 0.0156\text{ MPa}$, $\nu \to 0.499\text{–}0.4999$)
  - **강성 대비(Stiffness Contrast)**: 인접 층 간 영률/전단강성 비 $\sim 10^5$ 배 (`4000 MPa` vs `~0.04 MPa`)
  - **초연질 전단 변형률**: PSA 층에서 공칭 전단 변형률 최대 **700%** 이상, 요소 종횡비(Aspect Ratio) **AR = 33** 이상
  - **경계 조건**: 강체 플레이트 회전(90°/side, 총 180° 접힘)에 의한 **순수 변위/회전 제어(Displacement-driven)** + 자유단 + `*TIE` + 플레이트/자기접촉
- **최근 실측 상태 (`HEAD: 039c8e4`)**:
  - 373 passed, **1 FAILED** (`tests/test_dual_mortar_2d.py::test_uzawa_augmented_lagrangian_contraction`: 관통량 `< 1e-8` 기대했으나 `6.212242e-06`에서 정체)
  - `DynamicSolver2D`: 레거시 수렴 판정(`r_tol = 0.05` when constraints > 0, `f_tol = 0.05`, `du_norm < 1e-4` 단독 허용, `SolutionControl` 미연결)으로 인해 `CPE4H` 14층 해석에서 **수렴 상태에서도 자유 DOF 잔차 0.56 N**이 남거나 수정 뉴턴법이 물리해에서 이탈($M_L$ 13배 오차), 정접선 사용 시 22° 부근에서 실패(`dev_log/cpe4h_review_20261022.md`)
  - 2D 재료 디스패치(`material_dispatch_2d`): `material_dispatch_3d` 호출 시 `F_dummy = I`, `detF_dummy = 1.0` 전달(N6 버그 — 대변형 20% 인장에서 -22% 오차 확인)
  - 접촉 엔진 파편화: `ContactCatalog`에 9개 클래스 공존(`GeneralContact3D`는 Penalty 전용이며 `DynamicBVHTree3D` 사용, `FlatBVHTree3D`와 `sutherland_hodgman_clip_quad4_numba`는 실전 호출처 0건, 9개 중 `DeformableSurfaceContactConstraint3D` 1개만 `capture_state/restore_state` 구현, `FiniteSlidingDualMortar3D` 및 `NitscheContactConstraint3D`는 마찰 미구현, Dual Mortar 양수보존(Positive-Preserving) 기저 미구현)
  - 선형 솔버: `pypardiso` (Intel MKL PARDISO) 사용 중
  - `.inp` 파이프라인: 정규 키워드 78개(전체 88개 엔트리: FULL 45, PARTIAL 24, STUB 8, IGNORED 1), 1,895개 덱 코퍼스 중 `clean = 84`, `parse_ok = 1738`; `Model`은 `*TIE`, `*RIGID BODY`, `*TEMPERATURE`+`*EXPANSION`을 거부/미연결 상태
  - `DynamicSolverShell`: 선형 정적 프로토타입만 존재(3D 솔리드 3-DOF vs 쉘 6-DOF 결합 미해결)
  - 열전달: `dispsolver/thermal*` 및 열 키워드 **0% 미구현**

---

## 1. 핵심 이론·아키텍처 질의 (Q1–Q8)

각 질문에 대해 **(a) 엄밀한 수식/이론적 근거, (b) 타 대안 대비 트레이드오프, (c) WHT_DispFoldSolver에 채택할 구체적 알고리즘·파라미터·구현 지침**을 구조화하여 답변해 주십시오.

### Q1. [P1 핵심] 범용·고수렴성 3D/2D 접촉 주력 엔진 아키텍처 선정
현재 코드베이스에 **Dual Mortar + PDASS**, **Nitsche**, **Penalty / Augmented Lagrangian (Uzawa)** 가 혼재되어 있습니다.
1. 강성 대비 $10^5$ 배(PET/Glass vs 비압축성 PSA $\nu=0.4999$), 초기 과도 관통/간섭($g_0 > 0$, `*CONTACT INTERFERENCE`), 대미끄럼 마찰, 그리고 쉘/솔리드 혼합 경계를 모두 포괄하는 **범용 주력(Primary) 접촉 엔진**으로 무엇을 선택해야 합니까?
   - **Dual Mortar + PDASS (Primal-Dual Active Set Strategy)**
   - **대칭/비대칭 Nitsche + 안정화**
   - **IPC (Incremental Potential Contact) / C1-Barrier + CCD (Continuous Collision Detection)**
   - **하이브리드 2-계층 구조** (예: 일반 접촉/강건성 백업 vs 고정밀 Tie/Mortar)
2. `pypardiso` 환경에서 **PDASS 정적 응축(Dual biorthogonal basis)** 과 **IPC Barrier Hessian + Projected Newton (SPD 보장)** 이 선형 솔버(Cholesky vs LU) 및 일관 접선강성 구축에 미치는 계산적·수치적 영향을 비교 평가하십시오.
3. 기존 자산(`FiniteSlidingDualMortar3D`, `FlatBVHTree3D`, `sutherland_hodgman_clip_quad4_numba`)을 살릴 수 있는 최적 아키텍처는 무엇입니까?

### Q2. [P1-2] 대미끄럼 Coulomb 마찰의 비대칭 일관 접선과 수렴 안정화 전략
1. 3D 대미끄럼 Coulomb 마찰은 비연관(Non-associated) 유동칙으로 인해 **일관 접선강성(Consistent Tangent) $K_T$가 본질적으로 비대칭**입니다.
   - `pypardiso` LU로 완전 비대칭 일관 접선($K_{\text{geom}} + K_{\text{mat}} + K_{\text{fric}}$)을 푸는 전략 vs
   - 대칭화 접선($K_{\text{sym}}$) + **Anderson Acceleration (AA)** 또는 **BFGS/Quasi-Newton** 조합 전략 중, Stick-Slip 천이가 빈번한 대변형/다층 구조에서 2차 수렴성과 벽시계(wall-clock) 속도 면에서 어느 쪽이 유리합니까? 조건부 전환 기준이 있다면 제시하십시오.
2. **Active Set Chattering / Zig-zagging** 억제를 위해 **PDASS + Non-monotone Line Search (Grippo/Armijo) + Friction-Free-to-Friction Homotopy** vs **Augmented Lagrangian 내부 루프** 중 어떤 조합이 가장 견고합니까?
3. Dual Mortar에서 마찰/법선 응축 시 **Biorthogonal dual basis의 음수 가중치로 인한 진동**을 막기 위한 **Positive-Preserving / Popp 수정 기저**의 정확한 구성 방법과, 슬립/고착 상태 변수의 `capture_state / restore_state` 롤백 계약을 정식화하십시오.

### Q3. [P0-1 & P0-2] 극한 강성비·변위제어 문제의 통합 수렴 기준 및 Uzawa 정체 원인
1. `DynamicSolver2D`의 현행 수렴 판정이 `CPE4H`에서 0.56 N 잔차 오차와 13배 모멘트 오차를 유발했습니다.
   - 강성비 $10^5$ 다층 구조 + **변위/회전 제어(외력 $F_{\text{ext}} \approx 0$)** + 접촉 상태에서, 강성 층의 큰 반력과 연질 층의 작은 내부 변형력이 공존할 때 **무차원 힘/모멘트 잔차 스케일 $q_{\text{avg}}$** 를 어떻게 정의해야 합니까? (Abaqus `q^\alpha` time-averaged flux 방식 vs DOF/물성별 가중 정규화, 변위 보정량 $\Delta u_{\max}$ 단독 수렴 금지 규칙 포함)
   - Severe Discontinuity Iteration (**SDI**, 접촉 상태 변화 횟수 상한 및 cutback/damping 연동) 게이트의 최적 설계안을 제시하십시오.
2. `tests/test_dual_mortar_2d.py::test_uzawa_augmented_lagrangian_contraction`이 기대값 `< 1e-8` 대비 **`6.212242e-06`에서 정체(stalling)** 하는 현상에 대해:
   - Uzawa AL ($\lambda_{k+1} = \max(0, \lambda_k + \varepsilon_n g_k)$) 의 **이론적 선형 수렴 조건($0 < \varepsilon_n < 2 / \|G M^{-1} G^T\|$ 또는 슈어 여수 조건)** 을 정리하고,
   - 정체의 4가지 대표 원인(내부 뉴턴 잔차 허용치 `tol_newton` > 목표 관통량 $\varepsilon_n^{-1}\text{tol}$, 활성/비활성 투영 경계 진동, 페널티 $\varepsilon_n$ 부적정, 초기 투영/갭 부호·법선 갱신 누락)별 진단 체크리스트를 작성하십시오.

### Q4. [P2-1 N6] 대변형 재료-요소 인터페이스 통합 및 비압축성 혼합요소(AR=33, 전단 700%)
1. 현재 `material_dispatch_2d`가 `F=I` 더미를 넘기는 N6 결함이 있으며, 21개 재료 모델이 2D/3D 및 `NLGEOM=NO/YES`에 걸쳐 혼재되어 있습니다.
   - **표준 통합 재료 인터페이스 계약**으로 **(A) Total Lagrangian `(F, F_bar) → (S [PK2], ℂ_mat)` + 정적 변환** vs **(B) Updated Lagrangian `(F, F_bar, ΔR) → (τ [Kirchhoff], c_spatial)`** 중 J2/Hill/Gurson 유한변형 소성(Hencky 로그 변형률 기반), 초탄성(Neo-Hookean/Mooney-Rivlin/Ogden/Arruda-Boyce/Yeoh), 점탄성(Simo 중점 Prony 재귀)을 2D 평면변형률/평면응력/축대칭 및 3D/쉘(평면응력 제약)에 **중복 없이 단일 경로로** 수용하는 최적 계약을 설계하십시오.
   - 특히 2D 평면응력(Plane Stress)과 쉘에서의 $\sigma_{33}=0$ 정적/반복 응축(Nested Newton vs Augmented) 처리법을 명시하십시오.
2. 14층 폴더블 벤치마크의 PSA 층(`AR = 33`, 전단 700%, $\nu = 0.4999$)에서 `CPE4H` 정확한 접선강성 실패(22° 스텝 22)가 보고된 바 있습니다:
   - **F-bar (de Souza Neto)** vs **u-p-Jbar 3-field (Simo-Taylor-Pister)** vs **Incompatible Modes + Hybrid (`CPE4IH`/`C3D8IH`)** 의 대변형 전단 잠김·체적 잠김·요소 뒤집힘(negative Jacobian) 한계를 비교하고,
   - 왜 `CPE4H`의 정확 접선강성이 22° 부근에서 수렴 실패하는지(압력 DOF 소거 시 야코비안 부호/대변형 체적 항 부호/안정화 누락/모래시계 등 가능 원인) 수치적 판별 기준을 제시하십시오.

### Q5. [P3-1] 비선형 재료 + 3D 접촉과 양립하는 EMCS / EDMC / HHT-α 통합 동해석
현재 `EMCSSolver3D`는 선형탄성 단일 재료에만 연결되어 있고 다중 재료/일반 3D 접촉과 분리되어 있습니다.
1. 초탄성·소성(소산)·점탄성을 포함하는 비선형 재료와 3D 마찰 접촉이 동시에 존재할 때, **Gonzalez (2000) 에너지-모멘텀 보존 적분(EMCS)** 및 **Energy-Dissipative Momentum-Conserving (EDMC)** 기법은 **접촉 임팩트(Impact) 순간의 불연속 운동량·에너지 점프**와 **유한소성의 이력 소산**을 어떻게 이산 보존/소산(Discrete Energy Balance)하도록 구성해야 합니까?
2. `HHT-α` (무조건 안정, 수치 감쇠 제어 $\alpha \in [-1/3, 0]$) vs `EDMC/EMCS` 의 동해석 기본 적분기 선정 기준과, Abaqus `*DYNAMIC, APPLICATION=MODERATE DISSIPATION / QUASI-STATIC`에 대응하는 자동 시간적분 전환 아키텍처를 설계하십시오.

### Q6. [P2-2] `*VISCO` 시간적분(CETOL) 및 접촉/연화 동반 `*STATIC, RIKS` 호장법
1. 점탄성(Prony + WLF) 및 크립(`Norton` 등)을 다루는 준정적 `*VISCO` 스텝에서:
   - **Simo 중점 Prony 재귀식**과 연계한 자동 시간증분 제어기(`CETOL` = 최대 비탄성/점성 변형률 오차 증분 추정식)의 정확한 수식과, 초기 $\Delta t$ 및 컷백 규칙을 제시하십시오.
2. 좌굴(Snap-through/Snap-back)과 접촉/손상 연화(CDP)를 동시에 다루는 `*STATIC, RIKS` 호장법(Crisfield 구면 호장법 / Modified Riks)에서:
   - 비례 하중 벡터 $q_0$가 **비선형 접촉력/변위 제어 경계조건**과 만날 때 호장 방정식($\Delta u^T \Delta u + \psi^2 \Delta \lambda^2 q_0^T q_0 = \Delta l^2$)이 깨지거나 근이 허수(Imaginary roots)가 되는 문제를 해결하는 해법(예: Bordered System vs Sherman-Morrison 2-solve, 분기점/접선 반전 부호 판정 $\Delta u_1^T \Delta u_{\text{prev}}$ vs 최소 고유값/피벗 부호)을 제시하십시오.

### Q7. [P4] 3-DOF 솔리드 + 6-DOF 쉘/보/강체 RP 혼합 DOF 아키텍처 및 `MITC4+` / `MITC3+`
1. 현재 `DynamicSolver3D`는 절점당 3-DOF(`ux,uy,uz`) 고정이며, `DynamicSolverShell`은 별도 6-DOF 프로토타입이고, 2D RP 회전 `UR3`도 미완성입니다.
   - 범용 솔버에서 **절점별 가변 DOF 오프셋 테이블(CSR-like `node_dof_ptr`)** vs **6-DOF 패딩 + 미사용 회전 DOF 대각 1 고정** 방식의 메모리, `pypardiso` 행렬 구조/대역폭, `*COUPLING`/`*TIE`/MPC/쉘-솔리드 전이(Transition) 확장성을 비교 평가하고 최적안을 확정하십시오.
2. 대변형 복합재/박판 쉘 요소로 **`MITC4+` (Ko, Lee & Bathe, 2017)** 를 Co-rotational 프레임으로 구현할 때:
   - 회전 DOF 매개변수화(SO(3) 지수 사상/쿼터니언 증분 vs 직교 드릴링 페널티) 및 **Drilling DOF 안정화($\alpha_{\text{drill}} G t A$)** 의 최적 선택,
   - `MITC3+` 삼각형 쉘 요소 구현 시 기존 보고된 대변형/뒤틀림 벤치마크 오차(특히 **84% 오차 사례 등**에 대한 기구학적 원인: Assumed Transverse Shear Interpolation 또는 Drilling/Warping 처리 오류)가 재발하지 않기 위한 이론적 검증 체크리스트를 제시하십시오.

### Q8. [P5] `*HEAT TRANSFER` 및 `*COUPLED TEMPERATURE-DISPLACEMENT` 열-구조 연성 설계
현재 열전달 기능은 0% 상태입니다.
1. 일시 열전달(`*HEAT TRANSFER`, Crank-Nicolson $\theta=0.5$ vs Backward Euler $\theta=1.0$)에서:
   - 초기 급냉/열충격 시 발생하는 **공간-시간 진동(Spurious spatial oscillations)을 방지하는 최소 시간증분 조건 $\Delta t_{\min} \ge \frac{\rho c \Delta x^2}{6 k}$** 의 의미와, **Lumped Capacitance $C_L$ vs Consistent Capacitance $C_C$** 선택이 최대 원리(Maximum Principle) 및 온도 언더슈트/오버슈트에 미치는 영향을 정리하십시오.
   - 복사 경계조건(`*RADIATE`, $q = \epsilon \sigma (T^4 - T_\infty^4)$) 및 잠열(`*LATENT HEAT`)의 일관 접선($4\epsilon\sigma T^3$) 및 엔탈피/비열 스무딩 처리법을 명시하십시오.
2. **열-구조 완전 연성(`*COUPLED TEMPERATURE-DISPLACEMENT`)**:
   - **Monolithic `[u, T]` 완전 결합 뉴턴**(소성 열소산 $\beta \boldsymbol{\sigma}:\dot{\boldsymbol{\varepsilon}}^p$, 마찰 발열, `*GAP CONDUCTANCE`에 의한 접촉 압력·간극 의존 열전도 계수 $h_c(p, g)$의 비대칭 연성 접선 $\partial q_c / \partial u$, $\partial f_{\text{th}} / \partial T$ 포함) vs
   - **Staggered / Operator-Split (고정점 반복)** 전략의 수렴 영역, 조건수($K_{uu}$ vs $K_{TT}$ 스케일 차 $10^6$ 이상), 구현 복잡도를 비교하고, `WHT_DispFoldSolver`의 아키텍처에 맞는 단계적 도입 로드맵을 제안하십시오.

---

## 2. 출력 형식 요구사항
응답은 아래 구조로 작성해 주십시오:
1. **총괄 아키텍처 권고 요약표 (Q1–Q8 의사결정 매트릭스)**
2. **Q1 ~ Q8 상세 이론 및 수치해석 답변** (각 항목마다 `핵심 결론 (ADR)` → `수식·이론 근거` → `트레이드오프` → `구현·검증 체크리스트` 포함)
3. **실행 우선순위(`P0 → P5`) 간 의존성 및 리스크 경고** (특히 `WHT_DispFoldSolver`의 기존 코드 자산과 충돌하거나 주의해야 할 함정 지적)
