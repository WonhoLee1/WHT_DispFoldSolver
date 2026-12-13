# WHT_DispFoldSolver 마스터 플랜 기술 자문 보고서 (Q1–Q8)

**전제.** 지시대로 저장소 코드는 읽지 않았고 도구도 호출하지 않았습니다. 판단 근거는 세 가지입니다.

- 질의서에 적힌 실측치
- 세션 컨텍스트에 이미 있던 AGENTS.md 기록 (§4.x)
- 공인 원전

특정 코드 사실에 기대는 주장에는 **[코드 확인 필요]** 표기를 붙였습니다. Abaqus 기본값 가운데 기억에 의존한 수치에는 **[원문 재확인]** 표기를 붙였습니다.

---

## 1. 총괄 의사결정 매트릭스

| Q | 채택 (ADR) | 기각 또는 보조 | 결정적 근거 |
|---|---|---|---|
| Q1 접촉 엔진 | **이산화와 집행(enforcement)을 분리한 2계층.** 기하 커널은 mortar 하나로 통일합니다 (BVH → 투영 → Sutherland–Hodgman clipping → 분할 적분 → $D, M, \tilde g$ 및 그 선형화). 집행 방식은 세 가지를 둡니다. (i) 자동 스케일 penalty는 general contact 기본값, (ii) ALM, (iii) dual mortar LM + PDASS는 contact pair, mortar `*TIE`, 고정밀 용도 | Nitsche를 주력으로 쓰지 않음 (경계 traction이 비탄성·비압축 재료에 의존). IPC를 주력으로 쓰지 않음 (초기 간섭 불가, 소성·점탄성에 potential 없음). CCD 스텝 필터만 차용 | Popp et al. 2009/2010, Puso & Laursen 2004, Wriggers 2006 |
| Q2 마찰 | **완전 비대칭 일관 접선 + LU (PARDISO mtype 11).** Alart–Curnier / Hüeber–Stadler–Wohlmuth 상보함수에 semi-smooth Newton(=PDASS)을 적용. 여기에 비단조 line search, SDI 상한, 마찰 없는 예측자를 결합 | 대칭화 접선 + AA/BFGS 기각 (활성집합이 바뀌면 secant 정보가 무너짐) | Laursen & Simo 1993, Alart & Curnier 1991, Gitterle et al. 2010 |
| Q3 수렴 | **Abaqus 방식의 field별 R&C 판정** ($R_n=0.005$, $C_n=0.01$)에 **절점 국소 크기 정규화를 AND로 추가.** 접촉·체적 호환성 판정과 SDI 게이트도 둠. 변위 단독 수렴 경로는 전부 삭제 | 고정 상대 허용치 0.05와 `du_norm` 단독 수렴 기각 | Abaqus Analysis User's Guide "Convergence criteria for nonlinear problems", AGENTS §4.20 |
| Q4-1 재료 계약 | **계약 A**: 항상 3D $F$를 받는 total-form, 즉 $(F,\bar F,\text{state},\Delta t,T)\to(S,\mathbb C,\text{state}',\partial S/\partial T,\dot D_{pl})$. 평면변형률, 축대칭, 평면응력·쉘은 **운동학 어댑터**가 담당 | 계약 B(rate form)는 UMAT 호환 어댑터로만 유지 (`rate_form_adapter.py` 재사용) | Simo & Hughes 1998, Simo 1992, Klinkel & Govindjee 2002 |
| Q4-2 PSA 요소 | **Q1P0 hybrid (CPE4H/C3D8H) 유지.** 22° 실패는 FD 접선 검사(C8)와 inertia 진단으로 원인을 먼저 가름. PSA에 EAS 계열 요소는 금지 | 2D에서 F-bar로 바꾸는 것은 해법이 아님 (§4.2에서 설명하는 근사 동치 때문) | Simo, Taylor & Pister 1985, Wriggers & Reese 1996 |
| Q5 동해석 | **기본 적분기는 HHT-α** (Abaqus APPLICATION preset). 에너지 감사는 항상 켬. EMCS/EDMC는 재료별 discrete gradient 플러그인 옵션 | EMCS를 기본으로 두는 안 기각 (재료마다 $W$나 소산 구조가 필요) | Hilber–Hughes–Taylor 1977, Gonzalez 2000, Armero 2006, Laursen & Love 2002 |
| Q6 VISCO/Riks | **CETOL**은 점성 변형률 속도 차이에서 국소 오차를 추정. **Riks**는 Batoz–Dhatt 2-solve 방식이며 허근이면 선형 제약으로 폴백, 예측자 부호는 Feng 기준, 연화 문제에는 소산 기반 호장 | det(K) 부호 판정 기각 | Simo 1987, Crisfield 1981/1991, Feng, Perić & Owen 1996, Verhoosel et al. 2009 |
| Q7 DOF/쉘 | **가변 DOF CSR** (`node_dof_ptr` + DOF 레이블 1–6, 11). **MITC4+/3+**는 Bathe 원전과 같은 TL degenerated-continuum 형식으로 구현. director 갱신은 지수 사상. 드릴링 DOF는 접합부에서만 활성 | 6-DOF 패딩 기각. MITC를 CR 래핑하는 안 기각 (F6 계열 위험) | Ko, Lee & Bathe 2017, Lee, Lee & Bathe 2014, Jeon et al. 2015 |
| Q8 열/연성 | **Backward Euler 기본**, lumped(HRZ) 용량 행렬, 엔탈피 secant. 연성 해석은 T1 순차 → T2 separated → T3 monolithic 순서로 도입 | CN 기본값 기각 (L-안정이 아님) | Rank, Katz & Werner 1983, Armero & Simo 1992 |

**순서 변경 권고 (핵심).** Q7의 가변 DOF 테이블은 P4가 아니라 **P1과 병행**해야 합니다. 접촉(쉘 오프셋 회전 DOF), 열(DOF 11), RP `UR3`가 모두 이 테이블 위에 올라가므로, 나중에 넣으면 세 영역을 다시 손봐야 합니다.

---

## 2. 상세 답변

### Q1. 범용 접촉 주력 엔진

#### 핵심 결론 (ADR-Q1)

1. **"엔진 하나를 고른다"는 질문 자체를 바꿔야 합니다.** 이산화(gap을 어떻게 측정·적분하는가)와 집행(제약을 어떻게 강제하는가)은 서로 직교하는 축입니다. 현재 9개 클래스가 파편화된 원인은 이 두 축이 클래스마다 묶여 있기 때문입니다.
2. **이산화는 segment-to-segment mortar 하나로 통일합니다.** slave 면 위에서 적분하고 clipping으로 polygon을 만듭니다. node-to-segment(NTS)는 patch test를 통과하지 못하고, 대미끄럼 중 법선이 불연속이 되어 chattering을 일으키므로 주력에서 제외합니다 (Puso & Laursen 2004).
3. **집행은 세 가지입니다.**
   - (a) **Penalty, 자동 스케일**: general contact와 자기접촉의 기본값. Abaqus general contact의 기본 동작과 같은 철학입니다.
   - (b) **ALM**: penalty의 관통 잔여분을 없애는 정밀 모드.
   - (c) **Dual mortar LM + PDASS**: contact pair, mortar `*TIE`, 관통 0이 필요한 고정밀 계면.
4. **Nitsche**는 선형탄성 비정합 tie 용도로만 남기거나 폐기합니다. 주력 경로에서는 제거합니다.
5. **IPC**는 주력으로 쓰지 않습니다. **CCD 기반 스텝 길이 필터만** penalty 경로의 line search 안전장치로 차용합니다 (터널링 방지).

#### 수식 및 이론 근거

**Mortar 가중 갭과 결합 행렬** (Popp et al. 2009 IJNME 79; Popp et al. 2010 IJNME 83):

$$
\tilde g_j=\int_{\gamma_s}\Phi_j\,g_n\,dA,\quad
D_{jk}=\int_{\gamma_s}\Phi_j N^s_k\,dA,\quad
M_{jl}=\int_{\gamma_s}\Phi_j\,(N^m_l\circ\chi)\,dA
$$

Dual 기저는 쌍직교성 $\int\Phi_j N_k\,dA=\delta_{jk}\int N_k\,dA$를 만족하므로 $D$가 **대각**입니다. 따라서 LM $\lambda$를 행 단위로 국소 소거할 수 있습니다 (정적 응축, 안장점 계 없음).

KKT 조건과 NCP 형식은 다음과 같습니다.

$$
\tilde g_j\ge0,\ \lambda_{n,j}\ge0,\ \lambda_{n,j}\tilde g_j=0
\iff C_j=\lambda_{n,j}-\max(0,\lambda_{n,j}-c_n\tilde g_j)=0
$$

**PDASS**는 이 $C_j$에 대한 semi-smooth Newton입니다. 활성집합이 안정되면 국소 초선형 수렴합니다 (Hintermüller, Ito & Kunisch 2002 SIAM J Optim 13).

**초기 간섭** (`*CONTACT INTERFERENCE, SHRINK` 대응): 초기 과폐합 $g_0<0$을 허용 간섭 $a(\hat t)=(1-\hat t)\,g_0$로 둡니다. 제약을 $g-a(\hat t)\ge0$으로 바꾸고 스텝 진행률 $\hat t$에 따라 선형으로 해소합니다. LM과 penalty 모두에서 쉽게 구현됩니다. 반면 IPC barrier는 $g\le0$에서 정의되지 않으므로 **원리적으로 수용할 수 없습니다.**

**쉘/솔리드 혼합 경계**: 쉘의 접촉면을 $x_c=x_{mid}\pm\tfrac t2\,d$ (director $d$)로 오프셋합니다. 이 선형화는 회전 DOF로 전달되므로 Q7의 가변 DOF가 선행 조건입니다. $\partial d/\partial\theta$ 항을 생략하면 2차 수렴을 잃습니다.

**강성비 $10^5$일 때 penalty 스케일**: $k_n=s\cdot\min(E_s/h_s,\ E_m/h_m)$, $s\approx10$을 권고합니다. Abaqus는 "대표 하위 요소 강성의 10배"를 씁니다 **[원문 재확인]**. 연질 측 강성을 기준으로 해야 조건수가 강성 측 $10^5$배로 오염되지 않습니다. 이때 생기는 관통은 연질 측 변형 수준이며, 필요하면 ALM 1–3회로 없앱니다.

#### Q1.2 PDASS 응축과 IPC (Projected Newton) 비교, pypardiso 환경

| 항목 | Dual mortar + PDASS | IPC + Projected Newton |
|---|---|---|
| 전역 미지수 | 변위만 ($\lambda$는 $D^{-1}$로 국소 소거) | 변위만 |
| 대칭성 | 유한변형에서 $D, M, n$의 선형화 때문에 **본질적으로 비대칭** (마찰이 없어도) | element Hessian을 PSD로 투영해 **SPD 강제** |
| 선형 솔버 | LU (mtype 11). pypardiso 기본값이 mtype 11이므로 **추가 비용 없음** [코드 확인 필요] | Cholesky (mtype 2) 가능. 회당 비용은 약 1/2 |
| Newton 수렴 | 활성집합이 안정되면 초선형~2차 | PSD 투영 때문에 정확한 Hessian이 아님 → 선형~초선형. 접촉 근처에서 barrier 곡률이 $\propto d^{-2}$로 커져 반복 수가 많아짐 (통상 수십 회) |
| 제약 정확도 | 관통 0 (기계 정밀도) | 활성 거리 $\hat d$만큼 접촉 전 반발 (원거리 힘이 생김) |
| 비가역 재료 | 무관 | 증분 potential이 필요. J2 return map, Prony 재귀와 정합시키려면 Ortiz–Stainier 형식의 variational update로 재정식화해야 함. 현 21개 재료와 비호환 |
| 마찰 | 상보함수 안에서 일관 처리 | lagged (고정점 외부 루프) |
| 회당 부가 비용 | clipping 적분 | CCD (쌍 수에 비례, line search마다) |

**결론.** 수백~수천 증분의 준정적 폴딩에서는 PDASS가 벽시계 시간에서 우세합니다. IPC가 독보적으로 잘하는 것은 "교차 없음 보장" 하나이고, 이것은 CCD 스텝 필터만 떼어 penalty 경로에 붙이면 얻을 수 있습니다. CCD 필터는 line search 단계 $\alpha$를 첫 충돌 시각의 0.8배 이하로 자르는 방식입니다.

**pypardiso 주의.** 접촉 쌍이 바뀌면 희소 패턴도 바뀝니다. 증분 시작 때 broadphase 후보 쌍의 **상위집합(superset)**으로 패턴을 미리 할당해 두면 증분 안에서는 패턴이 고정됩니다. 그러면 기호 분석(phase 11)을 재사용할 여지가 생깁니다. pypardiso의 `factorize`가 매번 phase 12를 호출하는지는 **[코드 확인 필요]**이며, 재사용하려면 `set_phase` 수준의 제어가 필요합니다.

#### Q1.3 기존 자산 재배치

| 자산 | 새 위치 |
|---|---|
| `FlatBVHTree3D` | **유일한 broadphase.** 증분마다 rebuild하고 Newton 반복 중에는 refit. `DynamicBVHTree3D`는 같은 인터페이스 뒤로 숨겼다가 폐기 |
| `sutherland_hodgman_clip_quad4_numba` | mortar **segment 적분 커널**. penalty, ALM, dual LM이 모두 공유. tri3/quad4와 auxiliary plane 투영 (Puso–Laursen 2004의 평면 근사) |
| `FiniteSlidingDualMortar3D` | 집행 (c)의 원형. 마찰은 Q2 방식으로 추가 |
| 기존 `rbe2_condensed` | **dual mortar `*TIE`의 집행기.** 제약 $Du_s-Mu_m=0$에서 $u_s=D^{-1}Mu_m$을 얻는 master–slave 소거이므로 SPD가 보존됨. FrontISTR 규칙이 피하려 한 "TIE penalty $10^6$ 조건수 악화"와 무관 |
| `GeneralContact3D` (penalty 전용) | 집행 (a)로 흡수 |

**목표 구조**: `Search(BVH)` → `Geometry(projection, clip, integrate → D, M, g̃, 선형화)` → `Enforcement{Penalty, ALM, DualLM-PDASS}` + `FrictionLaw` 플러그인 + `StateContract`(Q2.3).

#### 구현·검증 체크리스트

- [ ] Mortar 접촉 patch test (Puso–Laursen): 비정합 계면에서 균일 압력이 기계 정밀도로 전달되는지
- [ ] Hertz 2D/3D (기존 corpus 재사용)와 Ironing (대미끄럼) 벤치마크
- [ ] **접촉 선형화 C8**: 회전된 참조계와 유한 미끄럼 상태에서 $K_c$와 $\partial f_c/\partial u$의 FD 오차가 $10^{-6}$ 이하인지. §4.15의 교훈("부분 수정이 더 나쁘다")을 그대로 적용
- [ ] 강체 회전 canary: 접촉 쌍 전체를 90° 회전했을 때 $\tilde g$, $\lambda$ 불변, 슬립 증분 0
- [ ] 초기 간섭 shrink: $\hat t=1$에서 관통이 0인지, 반력이 단조 증가하는지

---

### Q2. 대미끄럼 Coulomb 마찰

#### 핵심 결론 (ADR-Q2)

1. **완전 비대칭 일관 접선을 LU로 풉니다.** pypardiso가 이미 비대칭 LU로 동작한다면 대칭화로 얻는 이득은 없고, 오히려 수렴률만 잃습니다. 조건부 대칭 경로는 하나만 둡니다: 마찰이 없거나($\mu=0$) 전 절점이 stick이면서 $\|K-K^T\|_F/\|K\|_F<10^{-10}$이면 mtype −2 (Bunch–Kaufman)를 씁니다. 기존 `is_numerically_symmetric`를 재사용합니다.
2. **Chattering 억제 조합**: PDASS (Alart–Curnier 형식 semi-smooth Newton) + 비단조 line search + SDI 상한·동결 + **증분 내부의** 마찰 없는 예측자. Uzawa 내부 루프는 선형 수렴이라 기각합니다. PDASS 자체가 증강 라그랑지안에 대한 일반화 Newton이므로, "AL 대 PDASS"는 사실상 "고정점 대 Newton"의 선택입니다.

#### 수식 근거: 비대칭성의 출처

Penalty 정규화 return mapping (Laursen & Simo 1993 IJNME 36; Wriggers 2006 §5):

$$
t^{tr}=t_n+\varepsilon_t\Delta g_\tau,\quad \Phi=\|t^{tr}\|-\mu p_n
$$

$$
\text{slip: } t_\tau=\mu p_n\,\frac{t^{tr}}{\|t^{tr}\|},\qquad
\frac{\partial t_\tau}{\partial u}=\frac{\mu p_n\varepsilon_t}{\|t^{tr}\|}\Big(I-\hat t\otimes\hat t\Big)\frac{\partial\Delta g_\tau}{\partial u}+\mu\,\hat t\otimes\frac{\partial p_n}{\partial u}
$$

마지막 항 $\mu\,\hat t\otimes\partial p_n/\partial u$가 비연관 유동칙의 흔적입니다. 마찰 상한이 법선압에 의존하기 때문에 생기는 항이며 **구조적으로 비대칭**이고, 대칭화하면 이 항이 사라집니다.

LM 형식 (Hüeber, Stadler & Wohlmuth 2008 SIAM J Sci Comput 30; Gitterle et al. 2010 IJNME 84):

$$
C_{\tau,j}=\max\!\big(\mu(\lambda_{n,j}-c_n\tilde g_j),\ \|\lambda_{\tau,j}+c_t\tilde u_{\tau,j}\|\big)\lambda_{\tau,j}
-\mu\max(0,\lambda_{n,j}-c_n\tilde g_j)\,(\lambda_{\tau,j}+c_t\tilde u_{\tau,j})=0
$$

$C_{\tau,j}$의 일반화 미분 하나로 stick, slip, open 세 상태가 일관되게 선형화됩니다.

#### 트레이드오프: 비대칭 LU 대 대칭 + AA/BFGS

| 기준 | 비대칭 LU (일관) | 대칭화 + AA/BFGS |
|---|---|---|
| 수렴 | stick-slip이 안정된 뒤 2차 | 선형. AA는 고정점 가속기일 뿐 Newton을 대체하지 못함 |
| stick↔slip 천이 | 상보함수 미분이 즉시 반영 | 천이 때 secant 이력이 무효가 되어 재시작 필요 (BFGS 갱신이 불연속을 가로지름) |
| 회당 비용 | LU 1회 | 대칭 인수분해는 약 0.5–0.6배지만 반복이 3–10배 |
| Abaqus 지침 | $\mu>0.2$이면 `UNSYMM=YES` 권고 **[원문 재확인]** | — |

**판정**: 다층 대변형처럼 stick-slip 천이가 잦은 문제에서는 비대칭 LU가 벽시계 시간에서도 우세합니다. 대칭 경로는 위의 조건부 자동 전환에만 씁니다.

#### Q2.2 활성집합 진동 억제 설계

1. **$c_n, c_t$ 스케일**: $c_n\approx E_{slave}/h_{slave}$. $c$는 해에 영향을 주지 않고 활성집합 **예측**에만 영향을 줍니다. 단위를 맞추지 않으면 예측이 한쪽으로 쏠립니다.
2. **비단조 line search** (Grippo, Lampariello & Lucidi 1986 SIAM J Numer Anal 23): $\Theta=\tfrac12\|R(u,\lambda)\|^2$ (NCP 포함)에 대해 다음 조건으로 수락합니다.
   $$\Theta(x_k+\alpha d)\le\max_{0\le j\le M}\Theta(x_{k-j})+\sigma\alpha\nabla\Theta^Td,\qquad M=5,\ \sigma=10^{-4}$$
   단조 Armijo는 활성집합 경계에서 $\alpha$를 과도하게 줄여 정체를 일으킵니다.
3. **증분 내 마찰 없는 예측자**: 같은 committed state에서 $\mu=0$으로 먼저 풀고 그 해를 초기값으로 마찰을 넣습니다. 이력은 committed state로만 전달되므로 **물리 경로는 바뀌지 않습니다.** 반대로 $\mu$를 여러 증분에 걸쳐 0에서 램프하는 것은 물리를 바꾸므로 금지합니다.
4. **SDI 게이트**는 Q3.1에서 정의합니다. 같은 절점의 상태가 증분 안에서 3회 이상 토글되면 해당 절점을 동결합니다(닫힘 또는 stick 유지). 최종 수락 조건은 호환성·잔차 허용치로 확인합니다.

#### Q2.3 Dual 기저의 음수 가중치, 위치 보존, 상태 계약

**기저 구성** (요소 $e$, slave 노드 $j,k$):

$$
A_e=D_eM_e^{-1},\quad D_e=\mathrm{diag}\!\Big(\int_{e}N_j\Big),\quad M_e=\int_eN_jN_k,\quad \Phi_j=\sum_k(A_e)_{jk}N_k
$$

음수 문제의 실체와 대응은 다음과 같습니다.

1. **선형 요소(tri3/quad4)**: $\Phi_j$는 국소적으로 음수입니다 (1D의 경우 $\Phi_1=2N_1-N_2$). 하지만 $D_{jj}=\int N_j>0$이 항상 성립하고 KKT는 절점 $\lambda_j\ge0$에 걸리므로 **이산해는 정상**입니다. 진동은 점별 압력 $p_h=\sum\lambda_j\Phi_j$를 후처리할 때만 보입니다. 따라서 **절점 압력은 $p_j=\lambda_j/D_{jj}$로 보고하고**, Q8의 gap conductance $h(p)$에도 $p_j$를 넣습니다. $p_h$를 쓰면 음압 때문에 열전도가 음수가 됩니다.
2. **부분 피복 요소** (접촉 영역의 경계, slave 요소의 일부만 투영됨): 전체 요소로 계산한 $A_e$는 실제 결합 영역에서 쌍직교성을 잃습니다. 그 결과 경계에서 진동과 음의 $\tilde g$가 생깁니다. **clip된 실제 결합 영역에서 $D_e, M_e$를 적분해 $A_e$를 다시 계산해야 합니다** (Cichosz & Bischoff 2011 CMAME 200; Popp et al. 2012). 실무에서 가장 흔한 진동 원인입니다.
3. **2차 요소(tri6/quad8)**: 표준 기저에서 일부 꼭짓점의 $\int N_j\le0$이 되어 $D$의 양정치성이 깨집니다. 기저를 $\hat N=TN$ (모서리 중점 가중치 $\alpha$)로 변환해야 합니다 (Popp, Wohlmuth, Gee & Wall 2012 SIAM J Sci Comput 34). $\alpha$ 값은 원전 권장값을 쓰십시오 **[원문 재확인]**. 이 변환이 질의서에서 말한 "Popp 수정 기저"의 정체입니다.
4. **Crosspoint/Dirichlet 경계 slave 노드**: LM을 제거하는 crosspoint 수정이 필요합니다 (Wohlmuth 2000 계열).

**객관적 슬립**: 가중 슬립 $\tilde u_{\tau,j}$는 $D, M$의 시간 차분 형태로 구성해 강체 회전에서 0이 되게 합니다 (Gitterle et al. 2010). 구현 검증은 **강체 회전 시 슬립 0 시험** 한 줄로 합니다. 이 검사가 프로젝트에서 이미 쓰는 canary 패턴과 같다는 점이 핵심입니다.

**`capture_state` / `restore_state` 계약 (정식화)**

```
ContactState := {
  A_n (활성), S (stick) ⊂ A_n,           # 집합 (bool mask)
  λ_n, λ_τ                                # LM (dual) 또는 traction (penalty)
  t_τ^n  (마지막 committed 접선 traction)  # penalty return-map의 기준
  ξ^n    (committed 투영 좌표, slave→master)
  D^n, M^n (committed mortar 행렬: 객관적 슬립용)
  λ̄_AL  (ALM 승수), c_n, c_t
  a(t̂)  (간섭 잔여량), SDI/토글 카운터
  candidate_pairs_version (BVH 패턴 ID)
}
```

규칙은 다음과 같습니다.

- (R1) Newton 반복 중에는 scratch만 갱신합니다.
- (R2) `commit()`은 수렴한 증분에서 정확히 1회 호출합니다.
- (R3) `restore_state(capture_state())`는 비트 단위로 같아야 합니다.
- (R4) cutback 후 재시도는 첫 시도와 비트 단위로 같은 반복 이력을 재현해야 합니다 (결정론).
- (R5) import 시점에 `_assert_state_contract()`가 `ContactCatalog`의 모든 클래스가 프로토콜을 구현했는지 검사합니다. 이것은 §4.16 `_assert_dispatch_integrity()`와 같은 패턴입니다.

**현재 9개 중 1개만 구현된 상태는 cutback 뒤 마찰 이력과 ALM 승수를 오염시키는 침묵형 오답 경로입니다** (§4.8 계열).

---

### Q3. 통합 수렴 기준과 Uzawa 정체

#### 핵심 결론 (ADR-Q3)

1. Abaqus field별 판정을 기본으로 합니다. 강성비 대책으로 **절점 국소 크기 정규화를 AND 조건으로 추가**합니다.
2. **변위 보정량 단독 수락을 전면 금지**합니다. 레거시 솔버에서 §4.20으로 고친 결함이 `DynamicSolver2D`에 그대로 남아 있으므로 이식이 필요합니다.
3. `SolutionControl`은 반드시 연결하고, 값을 지정하지 않은 항목은 Abaqus Keywords Guide 기본값을 씁니다.
4. 0.56 N 잔차와 $M_L$ 13배 오차는 **접선 종류(수정 Newton)의 문제가 아니라 판정 기준의 문제**입니다. Abaqus는 quasi-Newton을 써도 같은 R&C 기준을 요구합니다. 느슨한 기준으로 평형이 아닌 상태를 수락하면 증분마다 드리프트가 누적되어 다른 경로로 이탈합니다.

#### 수식: Abaqus field α 기준

field α는 힘, 모멘트, 열유속 등입니다. Abaqus AUG "Convergence criteria for nonlinear problems"를 따르며, 기본값은 **[원문 재확인]** 대상입니다.

- $\bar q^\alpha$: 그 시점 모델 전체 절점 유속 크기의 공간 평균. 내력, 외력, **반력**, 접촉력을 모두 포함합니다.
- $\tilde q^\alpha$: 스텝 안 증분들의 $\bar q^\alpha$를 시간 평균한 값.

$$
r^\alpha_{\max}\le R^\alpha_n\,\tilde q^\alpha\ \ (R_n=5\times10^{-3}),\qquad
c^\alpha_{\max}\le C^\alpha_n\,\Delta u^\alpha_{\max}\ \ (C_n=10^{-2})
$$

- 두 조건을 **모두** 만족해야 수렴입니다.
- 예외: $r^\alpha_{\max}\le\epsilon_l\tilde q^\alpha$ ($\epsilon_l\approx10^{-8}$)이면 선형 증분으로 보고 잔차만으로 수락합니다.
- 반복이 $I_P$회를 넘으면 $R_p=0.02$로 완화합니다.

**변위 제어 문제에서 $F_{ext}\approx0$이어도 $q$는 0이 아닙니다.** 반력이 $\bar q$에 들어가기 때문입니다. 따라서 Abaqus 정의를 그대로 써도 0으로 나누는 문제는 생기지 않습니다.

**강성비 $10^5$의 함정**: $\bar q$는 PET/Glass 반력이 지배합니다. 그래서 $R_n\tilde q$가 PSA 내력 전체보다 커질 수 있고, 이것이 0.56 N 잔차가 "수렴"으로 통과한 구조입니다.

**추가 조건 (AND), 절점 국소 정규화**:

$$
s_i=\sum_{e\ni i}\big|f^{e}_{int,i}\big|+|f_{ext,i}|+|f_{c,i}|,\qquad
|r_i|\le R_n\cdot\max\!\big(s_i,\ \epsilon_\alpha\tilde q^\alpha\big)\quad\forall i\in\text{free}
$$

$s_i$는 해당 절점에 기여하는 요소력 크기의 합입니다. 따라서 PSA 내부 절점은 PSA 응력 수준과 비교되고, 강성비와 무관하게 불변인 판정이 됩니다. $\epsilon_\alpha\approx10^{-5}$ 바닥값으로 무부하 절점의 0 나눗셈을 막습니다.

**잔차와 호환성의 정의**

| 항목 | 정의 |
|---|---|
| 잔차 $r$ | **자유 DOF만**, MPC/RBE2 응축 후 $T^Tr$, LM 항 포함. 지정 DOF의 반력은 $\bar q$에만 기여 |
| field 분리 | 힘(UX–UZ), 모멘트(UR1–3), 열유속(11). 플레이트 RP의 반력 모멘트는 모멘트 field의 $q$에 기여 |
| 접촉 호환성 | $\max_j|\tilde g_j|/D_{jj}\le$ tol$_c$ (특성 접촉 길이 대비 $10^{-3}$ 수준 **[원문 재확인]**) |
| 체적 호환성 | 압력이 전역 DOF인 hybrid 경로에만 적용 (Abaqus 기본 약 $10^{-5}$ **[원문 재확인]**). 요소 내 응축이면 불필요 |
| 에너지 (선택적 AND) | $\|\Delta u^T r\|\le\epsilon_E\|\Delta u_1^Tr_0\|$ (Bathe 1996 §8.4) |
| 변위 단독 | **금지.** 절대 보정 바닥값은 $r_{\max}\le\epsilon_l\tilde q$를 함께 만족할 때만 수락 |

**SDI 게이트 설계**

1. 접촉, 마찰, 소성 상태가 바뀐 반복을 SDI로 분류합니다. 수락하려면 **마지막 반복이 non-SDI**이고 R&C를 만족해야 합니다. 상태 변화가 있더라도 관통과 접촉력 오차가 허용치 이하로 작으면 "small discontinuity"로 인정할 수 있습니다 (Abaqus 방식).
2. 증분당 SDI 상한 $N_{SDI}$ (Abaqus 계열 약 12 **[원문 재확인]**)를 넘으면 cutback $\Delta t\leftarrow0.25\,\Delta t$.
3. 토글 감지: 같은 절점이 3회 이상 상태를 바꾸면 동결합니다. 동결한 채 R&C와 호환성으로 판정하고, 다음 증분에 해제합니다.
4. 열린 갭의 강체 모드 특이성은 접촉 안정화(소량 법선 점성)로 처리하고 스텝 안에서 램프 오프합니다. 이 소산 에너지는 에너지 감사(Q5)에서 ALLSD로 보고합니다.
5. 증분 성장은 연속 2개 증분이 $I_G$ (약 4)회 이하로 수렴했을 때만 1.5배로 늘립니다.

**수용 시험 (필수)**: 같은 모델을 $R_n/10$으로 다시 돌렸을 때 $M_L$ 변화가 0.5% 미만이어야 합니다. 이 **판정 기준 민감도 시험**에 실패하면 결과는 무효입니다.

#### Q3.2 Uzawa AL 정체 (`6.212242e-06`)

**이론.** 활성집합을 고정한 선형 모델에서 $\min\tfrac12u^TKu-f^Tu$ s.t. $Gu=g_0$을 다룹니다.

- **순수 Uzawa** (primal에 penalty 없음), $S=GK^{-1}G^T$ (Schur, 컴플라이언스):
  $$e_{k+1}=(I-\varepsilon S)e_k\ \Rightarrow\ 0<\varepsilon<2/\lambda_{\max}(S)$$
- **승수법(AL)** (primal에 $\tfrac\varepsilon2\|Gu-g_0\|^2$ 포함): Woodbury 항등식으로
  $$u_k=(K+\varepsilon G^TG)^{-1}(\cdots),\qquad e_{k+1}=(I+\varepsilon S)^{-1}e_k,\qquad \rho=\frac1{1+\varepsilon\lambda_{\min}(S)}$$
  **모든 $\varepsilon>0$에서 수렴**합니다. 관통은 $g_k\propto\rho^k$로 기하급수 감소합니다.
- **비정확 내부 해법**: 내부 Newton의 절대 잔차 허용치가 $\eta$이면 관통 바닥값은 대략 $g_{floor}\sim\eta/(\varepsilon D_{jj})$입니다. 따라서 $\eta\le\text{tol}_g\,\varepsilon\,D_{jj}$가 필요하고, $\eta_k=\min(\eta_0,\ c\,\varepsilon D\|g_k\|)$처럼 줄여 가야 합니다.

**결정적 관찰**: 정체 값이 7자리까지 **같다면** 기하 감소가 느린 것이 아니라 **결정론적 고정점**입니다. 그래서 원인 ①(내부 0회 반복)과 ④(부호·정합성)를 1순위로 의심합니다.

| # | 원인 | 판별 시험 | 판정 |
|---|---|---|---|
| ① | 내부 Newton 허용치 > $\varepsilon D\cdot$tol$_g$, 또는 **내부 Newton 0회 반복 수락** ($\lambda$ 갱신이 만든 $\Delta r=G^T\Delta\lambda$가 내부 허용치보다 작아 $u$가 갱신되지 않음) | 외부 반복마다 내부 반복 수를 기록. 내부 허용치를 100배 엄격하게 | 0회가 보이거나 바닥이 약 100배 낮아지면 원인 ① |
| ② | 활성/비활성 투영 경계 진동 | 외부 반복마다 활성집합 해시와 토글 절점 기록 | 주기 2 진동이면 원인 ②. 해법은 hysteresis 또는 동결 |
| ③ | $\varepsilon$ 부적정 | $\log g_k$ 대 $k$의 기울기. $\varepsilon$를 2배로 | 일정 비율로 감소하면 단순히 느린 것이므로 외부 반복 수 부족. $\varepsilon$를 과대하게 잡으면 PARDISO 섭동 피벗 수(`iparm(14)`)가 0보다 커지고 반올림 바닥이 생김 |
| ④ | 갭, 법선, 투영 갱신 누락 또는 정합성 불일치 (primal은 $G_{old}$를 강제하는데 측정은 새 형상으로 함, 가중 갭 $\tilde g$와 절점 갭 혼용, 법선 부호 반전으로 $\max(0,\cdot)$가 해당 절점을 영구 비활성화) | 소변형·고정 형상·마찰 없음 선형 문제로 축소. 의심 절점의 $\lambda_j$와 $g_j$ 부호 출력 | 선형 문제에서 $10^{-12}$까지 수렴하면 형상 갱신이 원인. 관통 중인데 $\lambda_j=0$이면 부호가 원인 |

**금지 사항**: 근본 원인을 밝히기 전에 테스트 기대값(`<1e-8`)을 완화하지 마십시오. 반대로 $\rho$로 계산한 필요 외부 반복 수가 테스트의 `max_outer`보다 크다면 **테스트 설계 결함**이고, 이 경우에는 `max_outer`를 근거와 함께 조정하는 것이 정당합니다.

---

### Q4. 재료–요소 인터페이스와 비압축 혼합요소

#### 핵심 결론 (ADR-Q4-1): 계약 A, total-form, 항상 3D $F$

```python
# 단일 경로 (Numba batch, n_gp 축)
update(F_new[3,3], F_old[3,3], state_old, dt, T_new, T_old, params)
  -> S_pk2[6], C_mat[6,6]  (= 2 ∂S/∂C, 대칭 Voigt; 비연관이면 비대칭 허용 플래그)
     state_new, extras{ dS_dT[6], Dpl_dot, flags }
# hybrid 요소용 선택 인터페이스 (decoupled 재료)
vol(J) -> U'(J), U''(J);  iso(C̄) -> S_iso, C_iso
```

**계약 A를 고르는 이유**

1. 21개 재료가 거의 모두 total-form입니다. 초탄성은 $W(C)$, Hencky 다승분해 소성은 $b^e=FC_p^{-1}F^T$, Simo Prony는 PK2 등체적 이력이므로 모두 $F$만 있으면 닫힙니다.
2. **F4/F6/B1–B3 결함은 모두 "요소마다 push-forward를 직접 했다"는 데서 생겼습니다.** 그러므로 재료는 PK2와 $\mathbb C$만 반환하고, push-forward는 `kinematics/frame.py`의 `gp_internal_force()` 한 곳에서만 하도록 합니다. 이렇게 하면 해당 결함 부류가 구조적으로 재발하지 않습니다.
3. 계약 B ($\Delta R$와 Jaumann 접선)는 Abaqus UMAT 같은 rate-form 사용자 재료가 있을 때만 필요합니다. 기존 `rate_form_adapter.py` (B를 A로 변환, Jaumann)로 감쌉니다.

**Hencky 소성의 계약 A 수용** (Simo 1992 CMAME 99; Simo & Hughes 1998 ch.9): 내부에서는 주축 로그 변형률로 공간 return map을 하여 $\tau$와 $a$를 얻고, 출구에서 $S=F^{-1}\tau F^{-T}$로 당깁니다. $\mathbb C$는 공간 모듈러스 $a$를 Lie 미분 모듈러스로 바꾼 뒤 pull-back합니다. 기하항의 인덱스 배치가 오류가 가장 잦은 곳이므로 **C8 (FD 접선) 통과를 완료 조건**으로 둡니다.

**운동학 어댑터 (재료 중복 없이 단일 경로)**

| 가정 | $F$ 구성 | 출력 처리 |
|---|---|---|
| 평면변형률 | $F_{33}=1$, $F_{13}=F_{23}=F_{31}=F_{32}=0$ | $S_{11},S_{22},S_{12}$와 $\mathbb C$ 부분행렬 |
| 축대칭 | $F_{33}=r/R$ (원주 신장) | 4성분 |
| 평면응력 | $F_{33}$은 미지수, **중첩 Newton**으로 $S_{33}=0$ | 응축 접선 |
| 쉘 | lamina 좌표계에서 $S_{33}=0$, 횡전단 유지 | 응축 접선 (5성분) |
| NLGEOM=NO | $F_{lin}=I+\mathrm{sym}\nabla u$, $S\approx\sigma$, 기하강성 없음 | 1차까지 정합 |

**N6 수정**: 2D 디스패치는 2D 변위 기울기를 3×3에 끼워 넣은 **실제 $F$를 3D 커널에 그대로 전달**합니다. `F_dummy=I`는 삭제합니다. 회귀 시험: 일축 신장비 1.2에서 (i) Neo-Hookean 닫힌 해, (ii) Hencky 탄성 $\tau=K\ln J\,I+2\mu\,\mathrm{dev}\ln V$와 비교하고, 2D 평면변형률과 3D($F_{33}=1$)의 **비트 동등성**을 확인합니다.

**평면응력·쉘의 $\sigma_{33}=0$ 처리 (Klinkel & Govindjee 2002 Eng Comput 19)**

$$
F_{33}^{(k+1)}=F_{33}^{(k)}-\frac{S_{33}}{\mathbb C_{3333}F_{33}},\qquad(\partial E_{33}/\partial F_{33}=F_{33})
$$

$$
\mathbb C^{red}_{\alpha\beta\gamma\delta}=\mathbb C_{\alpha\beta\gamma\delta}-\frac{\mathbb C_{\alpha\beta33}\,\mathbb C_{33\gamma\delta}}{\mathbb C_{3333}}
$$

- 허용치는 $|S_{33}|\le10^{-10}\|S\|$, 최대 20회. 실패하면 bisection으로 폴백합니다.
- **반드시 지킬 규칙**: 중첩 반복마다 상태를 $n$으로 되돌린 뒤 return map을 합니다. 중첩 루프 안에서 이력을 갱신하는 것은 금지합니다.
- 수렴한 $F_{33}$는 state에 저장해 다음 반복의 초기값으로 씁니다.
- 증강 방식($F_{33}$를 요소 DOF로 두는 것)은 강건하지만 전역 DOF가 늘고 Numba 배치 구조가 깨지므로 기각합니다.

#### 핵심 결론 (ADR-Q4-2): PSA 요소

**2D 이중선형 요소에서의 동치 관계**: §4.16과 §4.18에 따르면 2D Q4에서는 $\bar J_{avg}\equiv J_{centroid}$입니다. 여기서 다음이 따라나옵니다.

- **3D**: decoupled 에너지 $W(\bar C)+U(J)$에 대해 F-bar ($\bar F=(\bar J/J)^{1/3}F$)와 Simo–Taylor–Pister Q1/P0 3-field는 **정확히 동치**입니다. $\bar F$의 등체적 부분이 $J^{-1/3}F$와 같기 때문입니다.
- **평면변형률**: F-bar의 면내 스케일 $(\bar J/J)^{1/2}$ 때문에 편차부가 $(\bar J/J)^{1/6}$만큼 다릅니다. 하지만 $\nu\to0.5$이면 $\bar J/J\approx1$이므로 무시할 수 있습니다.
- **결론**: CPE4H의 22° 실패를 F-bar로 바꿔 고치려는 것은 같은 정식화로 바꾸는 것과 같습니다. 원인을 먼저 가려야 합니다.

| 정식화 | 체적 잠김 | 전단 잠김 (AR 33) | 대전단 700% | 요소 뒤집힘 |
|---|---|---|---|---|
| F-bar (de Souza Neto et al. 1996) | 해소 | 굽힘에서는 남지만 PSA는 단순전단 지배라 문제 적음 | 안정. 대압축에서 모래시계 사례 보고 | $J$ 중심값만 감시 → 모서리 음수를 못 봄 |
| Q1P0 u-p-$\bar J$ (STP 1985) | 해소 | 위와 같음 | 안정 (P0 압력은 요소 내 응축) | 위와 같음 |
| CPE4IH/C3D8IH (EAS+hybrid) | 해소 | 해소 | **대압축·대전단에서 모래시계 불안정** (Wriggers & Reese 1996 CMAME 135; Glaser & Armero 1997) | — |

**단순전단은 아핀 변형**이므로 bilinear 요소가 정확히 표현합니다. 따라서 AR 33 자체는 PSA의 잠김 문제가 아니라 왜곡 문제이고, 700% 전단은 약 82° 기울어짐에 해당합니다. EAS 계열을 PSA에 쓰는 것은 금지합니다.

**CPE4H 정확 접선이 22°에서 실패하는 원인 판별 (순서대로)**

| 단계 | 시험 | 결과에 따른 판정 |
|---|---|---|
| 1 | 22° 직전에 수렴한 상태에서 요소별 C8: $\|K-K_{FD}\|/\|K\|$ | $>10^{-6}$이면 **접선 결함** (압력 응축 $K_{up}K_{pp}^{-1}K_{pu}$의 부호 또는 perturbed Lagrangian $K_{pp}=-V/\kappa$ 부호, 체적항 $U''$ 누락). 정상이면 2단계로 |
| 2 | **inertia**: 같은 상태의 $K$를 mtype −2로 인수분해해 음의 고유값 수 확인 (PARDISO `iparm(22)`/`iparm(23)`) | 음수 개수가 0에서 1 이상으로 바뀌면 **물리적 분기**. 폴드 안쪽 압축면의 PET가 연질 PSA 기초 위에서 주름(wrinkling)질 가능성이 큼. 이 경우 솔버 결함이 아니므로 2'으로 |
| 2' | 대칭 상태에서 출발한 완전 Newton은 분기점에서 실패하는 것이 정상입니다. 수정 Newton이 "통과"한 것은 불안정 분기에 머물렀거나 이탈했기 때문입니다 | 1차 좌굴 모드 형상의 미소 불완전성($10^{-3}t$ 수준)을 넣거나, `*STATIC, STABILIZE`형 점성 안정화(에너지비 보고)를 쓰거나, Riks(Q6)를 씁니다 |
| 3 | 모서리(노드) Jacobian 검사 (Gauss점 $J>0$여도 모서리 $J<0$ 가능. AGENTS에 기록된 J/J0 = −0.18 사례) | 음수이면 **요소 뒤집힘 임박** → 메쉬 그레이딩 (§4.12 방식) |
| 4 | PARDISO 섭동 피벗 수 `iparm(14)` | 0보다 크면 조건수 붕괴. $\kappa/\mu\approx5000$ (ν=0.4999)과 강성비 $10^5$가 겹친 결과 → 행·열 스케일링, 해 반복 개선 |
| 5 | line search 비활성 여부 | 잔차가 단조 증가하다 발산하면 과도 스텝 → 에너지 또는 잔차 Armijo 적용 |

---

### Q5. 비선형 재료와 3D 접촉을 아우르는 동해석

#### 핵심 결론 (ADR-Q5)

1. **기본 적분기는 HHT-α**입니다 (Abaqus 호환 preset).
2. **에너지 감사는 항상 켭니다.** Abaqus 출력 ALLKE, ALLSE, ALLPD, ALLCD, ALLFD, ALLVD, ALLSD, ETOTAL에 해당하는 항목을 증분마다 보고합니다. 이것이 동해석 결과를 받아들이는 1차 근거입니다.
3. EMCS/EDMC는 **재료별 discrete-gradient 플러그인**으로 옵션 제공합니다. 감사에서 비물리적 에너지 증가가 감지된 장시간 접촉·충격 문제에 씁니다.
4. 현재 선형탄성 전용 `EMCSSolver3D`는 **실익이 없습니다.** 선형 문제에서는 사다리꼴(Newmark 평균가속도) 공식이 이미 에너지를 보존합니다. EMCS는 비선형 재료와 함께 쓸 때만 의미가 있습니다.

#### 수식

**HHT-α**:

$$
Ma_{n+1}+(1+\alpha)f_{int}(u_{n+1})-\alpha f_{int}(u_n)=(1+\alpha)f_{ext,n+1}-\alpha f_{ext,n},\qquad
\beta=\tfrac{(1-\alpha)^2}{4},\ \gamma=\tfrac12-\alpha
$$

$\alpha\in[-1/3,0]$에서 무조건 안정성과 2차 정확도가 보장되지만 이는 **선형 결과**입니다. 비선형이고 강성비가 큰 경우(접촉 포함)에는 에너지 폭주가 가능합니다 (Kuhl & Crisfield 1999 IJNME 45). 그래서 감사가 필수입니다.

**Gonzalez (2000) discrete gradient** (초탄성):

$$
S_{alg}=2\frac{\partial W}{\partial C}\Big|_{C_{n+\frac12}}
+2\,\frac{W(C_{n+1})-W(C_n)-2\frac{\partial W}{\partial C}\big|_{n+\frac12}:\tfrac12\Delta C}{\Delta C:\Delta C}\,\Delta C,
\qquad f_{int}=\int B(F_{n+\frac12})^TS_{alg}
$$

이 형식은 임의의 $\Delta t$에서 $W_{n+1}-W_n=S_{alg}:\tfrac12\Delta C$를 정확히 만족합니다. 중점 $F$와 대칭 $S$를 쓰므로 선·각운동량도 보존됩니다.

**소산 재료 (EDMC)**:

- 다승분해 소성: Armero 2006 CMAME 195, Meng & Laursen 2002 CMAME 191. 탄성부는 discrete gradient, 소성 흐름은 return map으로 처리해 이산 소산 $D_{pl}\ge0$을 보장합니다.
- 점탄성: Groß & Betsch 2010 IJNME 81.

**이산 에너지 균형 (감사식)**:

$$
(K+W)_{n+1}-(K+W)_n=W^{ext}_{n\to n+1}-D_{pl}-D_{v}-D_{fric}-D_{c}-D_{num},\qquad D_\ast\ge0
$$

**접촉·충격**:

- (i) penalty 접촉은 penalty potential의 discrete gradient $f_c=\frac{V(g_{n+1})-V(g_n)}{g_{n+1}-g_n}\nabla g_{n+\frac12}$를 씁니다 (Armero & Petőcz 1998 CMAME 158).
- (ii) LM 접촉은 지속성 조건과 속도 갱신으로 처리합니다 (Laursen & Chawla 1997 IJNME 40; Laursen & Love 2002 IJNME 53).
- (iii) 접촉 경계 진동은 **질량 재분배**로 억제합니다 (Khenous, Laborde & Renard 2008 Eur J Mech A 27). 접촉 경계 절점의 질량을 내부로 옮겨 반이산계를 적정하게 만드는 방식입니다. 또는 contact-stabilized Newmark (Deuflhard, Krause & Ertel 2008 IJNME 73)를 씁니다.
- 충격 순간의 불연속 운동량 점프는 반발 법칙에 따른 $D_c\ge0$으로 **명시적으로 소산 처리**하고 감사에 보고합니다. 충격에서 에너지를 "보존"하려 하면 비물리적 반발 진동이 생깁니다.

#### 자동 전환 아키텍처

| APPLICATION preset | 적분기와 파라미터 [원문 재확인] |
|---|---|
| TRANSIENT FIDELITY | HHT α=−0.05, β=0.275625, γ=0.55 |
| MODERATE DISSIPATION | HHT α≈−0.414, β=0.5, γ≈0.914 |
| QUASI-STATIC | backward Euler 계열, 큰 Δt, 초기 가속도 계산 생략 |

- 시간 증분 제어는 **반증분 잔차(half-increment residual, HAFTOL)** 방식입니다 (Hulbert & Jang 1995). 증분 중간 시점의 평형 잔차로 국소 오차를 추정합니다.
- **자동 전환**: ALLKE/ALLIE < 1–5%가 N 증분 이상 지속되면 QUASI-STATIC으로, 접촉 상태 변화가 생기거나 ALLKE가 급증하면 MODERATE로 돌아갑니다. 전환 시 $(u,v,a)$ 상태를 연속적으로 이어받고, 전환 이력을 로그로 남깁니다.

---

### Q6. `*VISCO` CETOL과 Riks

#### CETOL (ADR-Q6-1)

Prony 항 $i$의 점성 변형률 속도 등가는 1D 표준 선형고체에서 일반화해 정의합니다. 등체적 과응력 $h_i$, $\mu_i=g_i\mu_0$를 써서

$$
\dot\varepsilon^{v}_i=\frac{h_i}{2\mu_i\tau_i}
$$

**국소 오차 추정** (Abaqus CETOL의 의미: 증분 시작과 끝의 비탄성 변형률 증분 차이):

$$
e=\Delta t\cdot\max_{gp}\max_i\big\|\dot\varepsilon^v_i(t_{n+1})-\dot\varepsilon^v_i(t_n)\big\|_{eq},\quad
\|\cdot\|_{eq}=\sqrt{\tfrac23\,\varepsilon:\varepsilon}
$$

- 수락 조건: $e\le$ CETOL.
- 다음 증분: $\Delta t_{new}=\Delta t\cdot\min\!\big(f_{max},\,0.85\sqrt{\text{CETOL}/e}\big)$. $e\propto\Delta t^2$이므로 제곱근을 씁니다. $f_{max}=1.5$ **[원문 재확인]**.
- 거부 시: $\Delta t\leftarrow\Delta t\cdot\max(0.25,\ 0.85\sqrt{\text{CETOL}/e})$로 다시 풉니다.
- 초기값: $\Delta t_0=\min\!\big(\tau_{min},\ \text{CETOL}\cdot\tau_{min}/(g_{max}\varepsilon^{el}_{max})\big)$. 순간 탄성 응답 직후 $\dot\varepsilon^v(0^+)\approx g\,\varepsilon^{el}/\tau$를 이용한 값입니다.

**Simo 재귀식과의 관계** (Simo 1987 CMAME 60; Simo & Hughes 1998 §10.3):

$$
H_i^{n+1}=e^{-\Delta t/\tau_i}H_i^n+g_i\,e^{-\Delta t/2\tau_i}\big(\tilde S_0^{n+1}-\tilde S_0^n\big)
$$

이 식은 지수 적분기라서 **무조건 안정**입니다. $\Delta t\gg\tau$가 되면 오차 지표가 저절로 작아지므로 별도의 $\tau$ 상한은 필요 없습니다. 오차의 원천은 증분 안에서 $\tilde S_0$가 선형이라고 가정한 부분뿐이고, 위 지표가 바로 그 부분을 측정합니다.

**WLF**: $\log a_T=-C_1(T-T_r)/(C_2+T-T_r)$. 환산 시간 $\Delta\xi=\Delta t/a_T(T_{n+\frac12})$을 지수에 넣습니다. 온도가 변하면 $a_T$를 중점에서 평가합니다.

#### Riks (ADR-Q6-2)

**Batoz–Dhatt 2-solve** (bordered 계 불필요, 같은 LU 재사용):

$$
\delta u=\delta u_R+\delta\lambda\,\delta u_q,\quad \delta u_R=K^{-1}r,\quad \delta u_q=K^{-1}\hat q
$$

**구면 제약** $\|\Delta u+\delta u\|^2+\psi^2(\Delta\lambda+\delta\lambda)^2\|\hat q\|^2=\Delta l^2$에서

$$
a=\|\delta u_q\|^2+\psi^2\|\hat q\|^2,\quad
b=2\big[\delta u_q^T(\Delta u+\delta u_R)+\psi^2\Delta\lambda\|\hat q\|^2\big],\quad
c=\|\Delta u+\delta u_R\|^2+\psi^2\Delta\lambda^2\|\hat q\|^2-\Delta l^2
$$

**변위 제어와 접촉의 결합 (핵심)**

1. **접촉력은 절대 $q_0$에 넣지 않습니다.** 접촉력은 $f_{int}(u)$의 일부입니다. 비례 하중에 넣으면 호장 방정식 자체가 성립하지 않습니다.
2. **지정 변위도 비례 파라미터로 둡니다**: $u_p=\lambda\bar u_0$. 그러면 실제 하중 도함수는 $\partial r/\partial\lambda=q_0-K_{fp}\bar u_0$이므로 $\hat q=q_0-K_{fp}\bar u_0$로 두고 **매 반복 다시 계산**합니다 ($K$가 바뀌기 때문).
3. 순수 변위 구동($q_0=0$)이면 $\|\hat q\|$ 항 대신 $\psi^2\Delta\lambda^2\|\bar u_0\|^2$를 써서 단위를 맞춥니다.
4. 접촉 활성집합은 보정 단계에서 동결하고, 해제는 Q3의 SDI 규칙을 따릅니다. 이렇게 하면 제약 곡면이 반복 중에 비매끄럽게 바뀌는 것을 막을 수 있습니다.

**허근 ($b^2-4ac<0$) 처리 순서**: (i) 같은 반복에서 **선형(normal-plane, Ramm) 제약**으로 폴백합니다: $\delta\lambda=-\dfrac{\Delta u^T\delta u_R}{\Delta u^T\delta u_q+\psi^2\Delta\lambda\|\hat q\|^2}$. 분모가 0이 아니면 항상 실근입니다. (ii) 두 번 연속 실패하면 $\Delta l\leftarrow\Delta l/2$로 증분을 다시 시작합니다 (Crisfield 1991, *Non-linear FEA of Solids and Structures*, Vol.1). 근 선택은 이전 $\Delta u$와 이루는 각이 최소인 근을 고릅니다.

**예측자 부호**: $\mathrm{sign}(\Delta\lambda_{pred})=\mathrm{sign}(\Delta u_{prev}^T\delta u_q)$ (Feng, Perić & Owen 1996 Comput Struct 58). det(K) 부호 방식은 기각합니다. 분기점에서 고유값 두 개가 동시에 교차하면 부호가 바뀌지 않아 놓치고, LU에서 행렬식을 얻기도 번거롭기 때문입니다. **분기점 검출은 별도로 하며**, 대칭인 경우 mtype −2 inertia (음의 고유값 수 변화)를 진단 모드에서 씁니다.

**연화 (CDP, 손상)**: 국소화가 일어나면 전역 변위 노름 호장은 둔감해져 snap-back을 놓칩니다. **소산 기반 호장**을 씁니다 (Gutiérrez 2004 CNME 20; Verhoosel, Remmers & Gutiérrez 2009 IJNME 77):

$$
\tfrac12\hat q^T(\lambda_n\Delta u-\Delta\lambda\,u_n)=\Delta\tau
$$

탄성 구간에서는 변위 호장으로 시작하고, 소산이 시작되면 이 제약으로 전환합니다.

---

### Q7. 혼합 DOF 아키텍처와 MITC4+/MITC3+

#### 핵심 결론 (ADR-Q7-1): 가변 DOF CSR

| 기준 | 가변 DOF (`node_dof_ptr`) | 6-DOF 패딩 + 대각 1 |
|---|---|---|
| 메모리 | 솔리드 위주 모델에서 최소 | 벡터·이력 2배 (솔리드 절점이 대부분이므로) |
| PARDISO | 실제 DOF만 | 단위 대각 행은 fill-in이 없어 인수분해 비용은 거의 같음. 그러나 **스케일 불일치** (1 대 $10^6$)로 피벗과 잔차 노름이 오염됨 |
| 수렴 판정 | DOF 레이블로 field 분리가 자연스러움 (Q3) | 가짜 회전 DOF가 모멘트 field의 $q$를 오염 |
| TIE/COUPLING/전이 | 활성 DOF 합집합으로 자동 처리 | 솔리드 절점의 가짜 회전이 쉘과 연결되면 **잘못 고정되거나 풀림** (침묵형 오류) |
| 열 DOF 11, RP `UR3` | 레이블만 추가 | 7-DOF 이상으로 다시 패딩해야 함 |

**결정**: 가변 DOF로 갑니다. 각 요소와 제약은 절점별로 사용하는 **DOF 레이블 집합**을 선언하고, 활성화 패스에서 그 합집합으로 전역 번호를 매깁니다 (Abaqus의 "절점 DOF는 연결된 요소가 정한다"와 같은 원리). 레이블은 Abaqus 규약을 따릅니다: 1–3 변위, 4–6 회전, 11 온도. 2D RP는 {1, 2, 6}입니다. 번호는 node-major 인터리브로 매기고, PARDISO는 METIS 재정렬(`iparm(2)=2`)에 맡깁니다.

- 쉘–솔리드 전이 (`*SHELL TO SOLID COUPLING` 대응)는 분포 커플링 MPC로 구현합니다. **$u=Tu_{red}+g$ 소거**로 `rbe2_condensed`의 일반화를 재사용합니다.
- 존재하지 않는 DOF에 걸린 `*BOUNDARY`는 오류로 처리합니다 (침묵 무시 금지).

#### 핵심 결론 (ADR-Q7-2): MITC4+/MITC3+

1. **정식화**: 원전과 같은 **TL degenerated-continuum** 형식으로 구현합니다. 근거 논문은 Ko, Lee & Bathe 2017 C&S 182 (선형) / 185 (기하 비선형), Lee, Lee & Bathe 2014 C&S 138 (MITC3+), Jeon, Lee, Lee & Bathe 2015 C&S 146 (MITC3+ 기하 비선형)입니다. **CR 래핑은 기각합니다.** MITC의 tying 보간은 공변 변형률 성분으로 유도되어 있어, CR 프레임에 감싸면 F6 계열의 "인덱스 형(공변/반변) 혼동"을 다시 들여올 위험이 큽니다. 원전 벤치마크를 재현할 때도 같은 형식이어야 1:1 비교가 됩니다.
2. **회전 매개변수화**:
   - 절점 삼중축은 쿼터니언으로 저장합니다 (정규화 유지).
   - 증분은 공간 회전 벡터 $\Delta\theta$로 $R_{n+1}=\exp([\Delta\theta]_\times)R_n$ (Rodrigues)를 적용합니다.
   - 총 회전 벡터를 덧셈으로 누적하는 것은 금지합니다 ($2\pi$ 특이점, 비벡터성).
   - director 변위는 원전대로 **2차 회전항을 포함**한 증분 보간을 씁니다.
   - 접선은 평형점에서만 대칭이므로 (Simo 1992 CMAME 96) LU를 씁니다.
3. **드릴링**:
   - MITC는 절점당 5-DOF이므로 매끄러운 쉘에서는 드릴링이 필요 없습니다. 절점 삼중축 기준으로 6-DOF로 변환할 때 드릴링 방향에 **미소 강성** $\alpha_{drill}GtA$, $\alpha\sim10^{-4}$–$10^{-3}$를 둡니다.
   - **꺾임, 쉘 교차, 보·RP 연결 절점**에서만 실질 드릴링이 필요합니다. 이곳에는 Hughes–Brezzi 정식화 ($\Pi_{dr}=\tfrac\gamma2\int(\theta_3-\tfrac12(v_{,x}-u_{,y}))^2$, $\gamma\sim G$; Hughes & Brezzi 1989 CMAME 72; Ibrahimbegović, Taylor & Wilson 1990 IJNME 30)를 씁니다.
   - 일괄 penalty를 크게 잡으면 twisted beam에서 잠김이 생깁니다.

**MITC3+ 84% 오차 재발 방지 체크리스트**

| # | 점검 항목 | 결함의 신호 |
|---|---|---|
| 1 | 가정 횡전단의 tying 점 위치와 보간식이 원전과 같은지 (내부 tying 점, 거리 파라미터 $d$ [원문 재확인]) | twisted beam, 비틀린 요소에서 큰 오차 |
| 2 | 공변 변형률을 국소 직교 성분으로 바꿀 때 **반변 기저** $g^i\cdot e_j$를 쓰는지 ($g_i$ 사용은 F6과 같은 부류) | 축 정렬 메쉬는 정확하고, 회전·비틀림 메쉬만 틀림 |
| 3 | 3차 버블은 **회전에만** 적용하고 변위에는 적용하지 않는지, 요소 단위 정적 응축 순서가 맞는지 | 굽힘 지배 문제에서 과연성 또는 과강성 |
| 4 | 기하 비선형에서 2차 회전항이 있는지 | 대회전 roll-up에서 오차 |
| 5 | director 정의 (절점 평균 법선과 요소 법선) | 곡면(반구, Scordelis–Lo)에서 오차 |
| 6 | 드릴링 강성 크기 | twisted beam이 과강성 |
| 7 | 공간 등방성 (절점 순서를 바꿔도 결과 불변, MITC3+의 설계 요건) | 순열에 따라 결과가 바뀜 |

**검증 세트**: 고유값 6개가 0이고 가짜 모드가 0개인 rank 시험, 막·굽힘 patch, MacNeal–Harder 1985 (twisted beam, Scordelis–Lo, pinched cylinder, hemisphere), Chapelle–Bathe hyperboloid의 s-norm 수렴 (Hiller & Bathe 2003). 대변형은 Sze, Liu & Lo 2004 FEAD 40 (slit annular plate, hemisphere with hole, pull-out cylinder)과 끝 모멘트 roll-up ($M=2\pi EI/L$)을 씁니다. 여기에 **회전 참조계 sweep과 C8을 프로젝트 표준으로 추가**합니다.

---

### Q8. 열전달과 열–구조 연성

#### 핵심 결론 (ADR-Q8)

1. 일시 열전달은 **backward Euler(θ=1)**가 기본입니다 (Abaqus `*HEAT TRANSFER`와 동일). 용량 행렬은 **lumped**를 씁니다. 1차 요소는 행 합으로, 2차 요소는 꼭짓점 질량이 음수가 되므로 HRZ 대각 스케일링(Hinton, Rock & Zienkiewicz 1976)으로 만듭니다.
2. 잠열은 **엔탈피 secant** 방식으로 처리합니다.
3. 연성 해석은 **T1 순차 연성 → T2 separated → T3 monolithic** 순서로 단계 도입합니다.

#### Q8.1 수식과 해석

**θ-법의 모드별 증폭률**: $A(\lambda\Delta t)=\dfrac{1-(1-\theta)\lambda\Delta t}{1+\theta\lambda\Delta t}$.

- θ=0.5 (CN): $\lambda\Delta t\to\infty$에서 $A\to-1$. 고주파 모드가 감쇠 없이 부호를 바꾸며 진동하므로 **열충격 시 지속 진동**이 생깁니다 (A-안정이지만 L-안정이 아님).
- θ=1: $A\to0$ (L-안정).

**최소 시간증분 조건의 의미** (Rank, Katz & Werner 1983 IJNME 19): 1D 선형 요소에서 consistent 용량 $C_C$를 쓰면 $(C/\Delta t+K)$의 비대각 항이 $\rho c h/(6\Delta t)-k/h$입니다. 이것이 M-행렬 조건(비대각 ≤ 0)을 만족해야 이산 최대원리가 성립하므로

$$
\Delta t\ \ge\ \frac{\rho c\,h^2}{6k}
$$

이 조건을 어기면(너무 작은 Δt) 언더슈트와 오버슈트가 생깁니다. **Lumped $C_L$은 비대각 항이 0이므로 모든 Δt에서 성립**합니다 (단, $K$가 M-행렬일 때).

**프로젝트 특유의 함정: 고종횡비 요소.** $a\times b$ 직사각 bilinear 요소의 전도 행렬 성분은

$$
K_{12}=k\Big(-\frac{b}{3a}+\frac{a}{6b}\Big)>0\iff a/b>\sqrt2
$$

디스플레이 적층 메쉬(AR 33)는 **정상 상태에서도 M-행렬이 아닙니다.** 그러므로 두께 방향 온도 분포에 국소 언더슈트가 가능합니다. 대응은 셋 중 하나입니다: 1D 두께 방향 해석해로 오차 크기를 확인하고 문서화, 열 해석 전용 메쉬 세분, 또는 비둔각 삼각형·사면체 메쉬. lumping으로는 해결되지 않습니다.

**복사** (`*RADIATE`): 절대온도 $T_a=T-\Theta_Z$ (`*PHYSICAL CONSTANTS, ABSOLUTE ZERO`)를 씁니다.

$$
q=\epsilon\sigma(T_a^4-T_{\infty,a}^4),\qquad \frac{\partial q}{\partial T}=4\epsilon\sigma T_a^3
$$

이것을 일관 접선으로 쓰면 2차 수렴합니다. mm–tonne–s 단위에서는 $\sigma=5.670\times10^{-11}\ \mathrm{mW\,mm^{-2}K^{-4}}$입니다 (SI 값 $5.670\times10^{-8}\ \mathrm{W/m^2K^4}$를 환산).

**잠열** (`*LATENT HEAT`, solidus–liquidus): 엔탈피 $H(T)=\int\rho c\,dT+\rho L\,f(T)$이고 $f$는 $[T_s,T_l]$에서 $C^1$로 매끄럽게 만듭니다. 용량 항은 **$(H(T_{n+1})-H(T_n))/\Delta t$로 정확히** 계산합니다 (에너지 보존). 겉보기 비열은 secant $c_{app}=\Delta H/\Delta T$를 씁니다 (Morgan, Lewis & Zienkiewicz 1978 계열). 이렇게 해야 Δt가 상변화 구간을 건너뛰어 잠열 피크를 놓치는 일을 막을 수 있습니다. 접선에는 $dH/dT$ 스무딩과 line search를 함께 씁니다.

#### Q8.2 연성 전략

**블록 계**:

$$
\begin{bmatrix}K_{uu}&K_{uT}\\K_{Tu}&K_{TT}\end{bmatrix}
\begin{Bmatrix}\delta u\\\delta T\end{Bmatrix}=-\begin{Bmatrix}r_u\\r_T\end{Bmatrix},\quad K_{uT}\ne K_{Tu}^T
$$

| 연성 항 | 출처 | 블록 | Abaqus 기본 [원문 재확인] |
|---|---|---|---|
| 열팽창 | $\partial S/\partial T$ (재료 계약 A의 출력) | $K_{uT}$ | Abaqus secant 정의 $\varepsilon^{th}=\alpha(T)(T-T^0)-\alpha(T^I)(T^I-T^0)$를 그대로 따름 |
| 소성 발열 | $\beta\,\tau:d^p$ | $K_{Tu}$ | `*INELASTIC HEAT FRACTION` β=0.9 |
| 마찰 발열 | $\eta\,t_\tau\cdot\dot g_\tau$, 두 면에 $f$, $1-f$로 분배 | $K_{Tu}$ | `*GAP HEAT GENERATION` η=1, f=0.5 |
| 간극 전도 | $q_c=h(g,p)(T_m-T_s)$, $\partial q_c/\partial u=(T_m-T_s)(h_{,g}g_{,u}+h_{,p}p_{,u})$ | $K_{Tu}$ | `*GAP CONDUCTANCE` |

대변형에서 열팽창은 승법 분해 $F=F_mF_\theta$, $F_\theta=(1+\varepsilon^{th})I$로 처리합니다. 간극 전도의 $p$에는 Q2.3의 **절점 압력 $p_j=\lambda_j/D_{jj}$**를 씁니다.

| 기준 | Monolithic | Staggered (operator split) |
|---|---|---|
| 수렴 | 2차 (일관 접선 사용 시) | 고정점, 선형 수렴. 강한 연성(접촉이 닫히면서 $h(p)$가 급변)에서는 발산 가능 |
| 안정성 | — | **등온 분할은 조건부 안정, 단열 분할은 무조건 안정** (Armero & Simo 1992 IJNME 35) |
| 조건수 | $K_{uu}\sim EL$, $K_{TT}\sim kL$로 스케일 차가 $10^6$ 이상. 필드 스케일링(대각 equilibration)과 PARDISO 스케일링·매칭(`iparm(11)`, `iparm(13)`, 비대칭 기본값 [코드 확인 필요])이 필수 | 블록별로 해결되어 문제 적음 |
| 구현 | 비대칭 블록과 모든 연성 접선의 C8 검증 필요 | 기존 솔버 두 개를 재사용 |

**도입 로드맵**

- **T0**: 정상·일시 열전도 단독 (DC2D4/DC3D8 대응). BE, lumped, 대류, 복사, 잠열. 1D·2D 해석해 검증.
- **T1**: **순차 연성 열응력.** 현재 `Model`이 거부하는 `*TEMPERATURE` + `*EXPANSION`을 연결합니다. 산업 수요의 대부분이 여기에 있고, 계약 A에 $T$ 입력만 추가하면 됩니다. 비용 대비 효과가 가장 큰 단계입니다.
- **T2**: `*COUPLED TEMPERATURE-DISPLACEMENT`의 SEPARATED 해법 (Abaqus `*SOLUTION TECHNIQUE, TYPE=SEPARATED` 대응). 비대각 블록을 생략하거나 단열 분할을 씁니다. 같은 수렴 판정(field별 q, Q3)을 사용합니다.
- **T3**: 완전 monolithic. 간극 전도, 마찰 발열, 소성 발열의 일관 연성 접선을 포함합니다. 연성 블록 FD 검증(C8 확장)을 완료 조건으로 둡니다.

---

## 3. 실행 우선순위, 의존성, 리스크

### 3.1 의존성

```
P0  수렴 판정 (Q3) ──┬──> 모든 검증의 전제. 판정이 거짓이면 이후 모든 수치가 무효
    N6 재료 계약 (Q4)─┤
                      ├──> P1  가변 DOF 테이블 (Q7-1)  ← 순서 상향 (권고)
                      │         │
                      │         ├──> P1  접촉 통합 (Q1/Q2) ── SDI·상태 계약은 Q3에 의존
                      │         ├──> P4  쉘 MITC4+/3+ (Q7-2), 쉘 접촉 오프셋
                      │         └──> P5  열 DOF 11 (Q8)
                      ├──> P2  VISCO/CETOL (Q6-1)  ── 계약 A의 dt·state
                      ├──> P2  Riks (Q6-2) ── Q3 + inertia 진단
                      └──> P3  동해석 (Q5) ── 재료별 에너지·소산 출력(계약 A의 extras)
```

### 3.2 리스크와 함정 (기존 자산과 충돌하는 부분)

1. **"수렴했다"를 증거로 삼으면 안 됩니다** (§4.9, §4.20). `DynamicSolver2D`의 변위 단독 수락과 0.05 상대 허용치는 레거시 솔버에서 이미 한 번 고친 결함입니다. 2D, 3D, 쉘 솔버가 **같은 판정 모듈 하나**를 공유하도록 하십시오. 솔버마다 따로 구현하면 이 결함이 다시 생깁니다.
2. **부분 수정이 더 나쁜 결과를 냅니다** (§4.15). 접촉 선형화, 평면응력 응축, 열 연성 접선은 모두 "일부 항만 일관"인 상태가 가장 위험합니다. 각 항목의 완료 조건에 **회전 참조계에서의 C8 FD 검사**를 넣으십시오.
3. **대칭 가정**: 접촉(마찰이 없어도 유한변형이면), 마찰, F-bar, 연성 해석은 모두 비대칭입니다. 대칭 Cholesky를 가정하는 경로가 남아 있지 않은지 전수 점검하고, 각 경로에 `is_numerically_symmetric` 게이트를 붙이십시오 (§4.20 RBE2 사례).
4. **상태 계약 미구현은 침묵형 오답입니다.** 9개 중 8개 클래스가 미구현이므로 cutback 후 마찰 이력과 ALM 승수가 오염됩니다. 접촉 마찰 작업보다 먼저 import 시점 단언을 추가하십시오.
5. **22° 실패를 솔버 결함이라고 가정하지 마십시오.** 먼저 inertia를 확인하십시오. 물리적 주름 분기일 수 있으며, 그 경우 F-bar나 CPE4IH로 바꿔도 해결되지 않습니다 (2D 동치성). `kink_detected` 사례(§1.2)처럼 진단 플래그를 쫓는 작업이 될 위험이 있습니다.
6. **dual 기저 압력을 점별로 쓰면 안 됩니다.** 후처리와 gap conductance에는 반드시 절점 $\lambda_j/D_{jj}$를 쓰십시오.
7. **희소 패턴 변동**: 접촉 후보가 바뀔 때마다 기호 분석을 다시 하면 §4.11과 같은 종류의 성능 낭비가 생깁니다. 증분 단위 상위집합 패턴을 쓰십시오.
8. **열 메쉬 AR 33**: 구조용 고종횡비 메쉬를 열 해석에 그대로 쓰면 최대원리가 깨집니다. 결과를 문서화하거나 전용 메쉬를 쓰십시오.
9. **Uzawa 테스트**: 근본 원인을 찾기 전에 기대값을 완화하는 것은 금지입니다. 다만 $\rho$로 계산한 필요 반복 수가 `max_outer`를 넘는다면 그것은 테스트 설계 결함이므로, 근거를 기록하고 조정하십시오.
10. **Abaqus 기본값**: 이 보고서에서 **[원문 재확인]**으로 표시한 수치는 구현 전에 Abaqus Keywords Guide와 Analysis User's Guide 원문으로 확정하십시오. 지정하지 않은 입력에 자체 값을 쓰지 않는다는 프로젝트 규칙과 같은 원칙입니다.
