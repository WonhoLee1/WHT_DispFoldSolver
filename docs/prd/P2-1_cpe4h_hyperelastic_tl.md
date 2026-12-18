# PRD: `P2-1` — 2D `CPE4H` / `CPE4H_CR` 초탄성 Total Lagrangian Q1P0 전환과 teardrop 90° 완주

- **패키지 ID**: `P2-1`
- **작성일**: `2026-12-16`
- **관련 ADR**: [MASTER_PLAN.md §4.1](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/MASTER_PLAN.md)
- **도메인 어휘**: [GLOSSARY.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GLOSSARY.md)
- **슬라이스 전략**: `Vertical Slice`
- **Seam 합의 상태**: `합의 완료 (2026-12-17, 9.5절 권장안대로)`
- **상태**: `Stage A 완료` / `Stage B 실험 완료, 본 구현 전`

---

## 1. 배경

- 2D Teardrop 다층 폴더블 패널 모델(`2D-Opt1`: `CPE4I_CR` PET/Glass + `CPE4H_CR` PSA + `CPE4_CR` Plate)에서 점착제(PSA, 비압축성 초탄성 `NEOHOOKEAN`, $\nu = 0.499$)가 $100\%$ 이상 대변형 층간 전단을 흡수할 때, 과거 P0 이전(`dev_log/cpe4h_review_20261022.md`)에는 `22°` 에서 발산했고, 현재 HEAD(`9bbd103`, `substeps=90`, `1.0°/step`, `max_iters=25`, `tol=1e-4`)에서도 `30.0°` 수렴 후 **Step 31(`31.0°`) 에서 정체**하고 `2.0°/step` (`substeps=45`) 에서 **`ZeroDivisionError` 크래시**가 발생했다.
- 목적은 모던 2D 스택(`DynamicSolver2D` / `dispsolver/element2d/`)의 초탄성 `CPE4H`/`CPE4H_CR` 에서 비변분 정식화, 단순전단 +132% 과대강성, CR 회전 투영 누락, 비유한 입력 크래시를 제거해 물리 정합성(Abaqus `CPE4H` 동등)을 확보하고, 이후 Stage B(`PET CPE4I_CR` + 라인서치)로 `90°` 완전 폴딩을 달성하는 선행 기반을 구축하는 데 있다.
- **이중 실행 경로 구분 (CRITICAL)**:
  - **경로 A (모던 2D 스택 — `P2-1` 직접 대상)**: `DynamicSolver2D` ([dynamic2d.py](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/dispsolver/solver2d/dynamic2d.py#L561-L589)) → `dispsolver/element2d/cpe4h_numba.py` / `cr_wrapper_2d.py` → `dispsolver/material3d/numba_materials.py`. (`example_disp_fold/`, `benchmark_element/`, `test_plastic_history_2d.py`, `test_element_nlgeom_contract.py` 등)
  - **경로 B (레거시/ex12 프로덕션 2D 스택 — `P2-1` 비범위·무영향)**: `DynamicSolver` (`dispsolver/solver/dynamic.py`) → `dispsolver/element/q4_visco_hybrid_up_numba.py`. (`examples/ex12_abaqus_inp_plate_fold.py`, `tests/element_contract/test_contract.py C1~C11`, `verification/run_all.py`)

---

## 2. 코드 실측 현황 (`9bbd103` 기준 3대 결함 원인 + 수치)

| 결함 ID | 파일 및 위치 | 기구학/수치 원인 | `9bbd103` 실측 수치 |
|---|---|---|---|
| **결함 1 (비변분 Hencky–PK2 혼합)** | `dispsolver/element2d/cpe4h_numba.py:19-61, 172-232` | `_hencky_to_green_gl_numba` 가 단순전단 구배 $\mathbf{F}=\mathbf{I}+\nabla\mathbf{u}$ 대신 대칭 지수 `exp(eps_sym)` 으로 매핑하고, 내력 적분(`B*^T dev(S)`)에 `(dE_gl/deps)^T` 변분 풀백을 빠뜨린 채 접선에만 `P_dev C6 dEde` 를 곱함 | ① $\gamma=1.37$ 단순전단 상단 X-반력 `0.053101` vs 정해 $\mu_0\gamma=0.022849$ (**`+132.40%`** 과대 예측)<br>② 단일요소 강성 비대칭 `||K-K.T||/||K||`: `unit_square` **`1.1346 (113.5%)`**, `psa_ar16` **`1.1333 (113.3%)`**, Teardrop 30° PSA #740 **`1.2499 (125.0%)`** (로컬 FD 오차 `8.42e-09` 는 통과해 은폐됨)<br>③ Teardrop 30° 모멘트 `ML = -1.3705 N·mm` (약 65% 과대) |
| **결함 2 (CR 래퍼 스핀 투영·기하강성 누락)** | `dispsolver/element2d/cr_wrapper_2d.py:90-108, 202-206` | `f = R^T f_loc`, `K = R^T K_loc R` 만 적용하고 $G_{\text{loc}}=\partial u_{\text{loc}}/\partial u$ 및 회전 초기응력 강성 $K_\sigma=(\partial R^T/\partial u)f_{\text{loc}}$ 를 생략함 | ① `38.5°` 회전 + $\gamma=1.37$ PSA `CPE4H_CR` 전역 FD 오차 **`8.17%` (`0.0817`)**, Teardrop 30° PSA 메쉬 최대 FD 오차 **`12.75%`** (중앙값 `4.43%`)<br>② PET `CPE4I_CR` 전역 FD 오차 `0.11%`<br>③ Teardrop `2D-Opt1` (`1°/step, mit=25`) 에서 좌굴(`raw_neg=0`)이나 요소반전(`min_J_PSA=0.7061>0`) 없이 `0.71×/iter` 선형수렴으로 **Step 31 (`31.0°`) 반복 고갈 실패** |
| **결함 3 (`fastmath=True` NaN 나눗셈 크래시)** | `dispsolver/element2d/cpe4h_numba.py:37` + `dispsolver/material3d/numba_materials.py:603, 664, 672` | Line Search 의 큰 trial 변위(`u_top_x=42.6`, 고유치 `±710`) 시 `exp(710)` 오버플로 → `detF=inf` 가 `if detF <= 0.0:` (`L603`) 을 통과 → `cpe4h_numba.py:45` 에서 `NaN` 생성 → `@njit(fastmath=True)` LLVM 코드가 `L672` `(S_p - S_m)/(2*h)` 나눗셈에서 `ZeroDivisionError` 발생 (`prange` 가 `SystemError` 로 래핑) | `substeps=45 (2.0°/step)` Teardrop 실행 및 단일요소 `u_top_x=42.6` 에서 **`ZeroDivisionError: division by zero`** |

---

## 3. 요구사항 (`R1..R5`)

- **R1 (변분 일관성 & 단순전단 물리 정합)**: 초탄성(`is_hyperelastic_material(mat_type) == True`, ID `{1,4,5,6,8,9,10,11}`) 2D `CPE4H`/`CPE4H_CR` 은 단일 포텐셜에서 유도된 해석적 Total Lagrangian Q1P0 으로 작동해, 대변형 단순전단($\gamma=1.37$)에서 비압축 Neo-Hookean 해석해($\mu_0\gamma$)와 6자리 이상 일치하고, `||K-K_FD||/||K_FD|| < 1e-8` 및 `||K-K.T||/||K|| < 1e-12` 를 만족해야 한다.
- **R2 (프레임 불변 & CR 래퍼 정합)**: 초탄성 `CPE4H_CR` 은 본질적으로 프레임 불변인 TL Q1P0 를 직접 호출해 임의의 유한 회전+전단(`38.5°`, `gamma=1.37`) 하에서 접선 FD 오차 `< 1e-8`, 대칭 오차 `< 1e-12` 를 만족해야 한다.
- **R3 (극단 trial 변위 무크래시 & 비대상 경로 불변)**: 비유한/반전 입력은 `fastmath=False` 가드로 `error_flag = 1` 을 반환해 `ZeroDivisionError` 를 원천 차단한다. 선형탄성·J2 소성·기타 비초탄성 `CPE4H`/`CPE4H_CR` 경로는 **byte 단위로 무변경 보존**되어야 한다.
- **R4 (Teardrop Step 31 돌파 & SDV 격리)**: `2D-Opt1` (`1°/step, mit=25`) 에서 Step 31 (`31.0°`) 을 통과해 최소 `35°` 이상 수렴하고 `2°/step` 크래시가 소멸해야 하며, `MAT_HYPER_VISCOELASTIC` 은 비영 Prony 이력 상태에서 `sdv.copy()` 격리 및 접선 일치(`< 1e-8`)를 유지해야 한다.
- **R5 (기존 2D/P2 계약 & 요소 벤치마크 무회귀)**: §4B 기존 `pytest` 계약 및 `tests/test_p2_*.py`, `benchmark_2d_elements` / `benchmark_2d_mechanics` / `benchmark_nlgeo_cantilever` 2D 행에서 기대값 수정 없이 신규 실패 0건이어야 한다.

---

## 4. 비범위 (Non-Goals)

- 초탄성 재료를 쓰는 `CPE4`, `CPE4I` 등 다른 2D 요소의 결함(`MASTER_PLAN.md` §4.4 A7). Stage A의 방식을 넓히는 별도 작업이다.
- **`CPE4IH` (`cpe4ih_numba.py`)** 및 **레거시 `DynamicSolver` / `examples/ex12_*`** 경로는 수정 대상에서 제외한다.

---

## 5. Deep-Module 경계 및 TDD 시임(Seam) 표

| 시임 ID | 공개 경계 (Module / Interface) | 포착하는 것 (Catches) | 놓치는 것 (Misses) | 독립 기대값 출처 |
|---|---|---|---|---|
| **S1** | `compute_cpe4h_element_numba` | 코어 비변분성(`K!=K.T`), 단순전단 `exp(eps)` 오류, 전 8종 초탄성 접선 오차 | CR 래퍼 회전 투영, 다층 굽힘 수렴 | 비압축 Neo-Hookean 단순전단 $\mu_0\gamma$, 중앙 FD `K_FD`, 대칭 불변식 |
| **S2** | `compute_cpe4h_cr_element_numba` | 회전+전단 시 CR `G_loc`/`K_sigma` 누락, `CPE4H`↔`CPE4H_CR` 불일치 | 전체 솔버 라인서치 및 다층 결합 | 중앙 FD `K_FD`, 대칭 불변식, TL 코어 직접 비교 |
| **S3** | `material_dispatch_3d` + `compute_cpe4h_cr_element_numba` | `exp` 오버플로/비유한 입력의 `fastmath=True` `ZeroDivisionError` | 실제 `sub=45` 스텝 크기 제어 | 비예외 `err != 0` / 유한 `(fe, Ke)` 계약 |
| **S4** | `compute_cpe4h_element_numba` (`MAT_HYPER_VISCOELASTIC`) | `K_bulk` 평가/접선 내 `vol_boost` 잔류 및 Prony SDV 변조 | 다중 스텝 글로벌 이완 곡선 | 비영 Prony 상태 `sdv.copy()` 비트 동일성 + FD `K_FD` |
| **S5** | `DynamicSolver2D` (`2D-Opt1` Teardrop `1°/step`) | Step 31 선형수렴 정체, PSA 반전(`min_J_PSA`), 자유 DOF 불평형 | `39°~90°` 구간 PET 병목 (Stage B) | `converged=True`, `min_J_PSA > 0`, 자유 잔차 `< 1e-2` |

---

## 6. Stage A 슬라이스 분해 및 실행 순서 (완료)

| 슬라이스 ID | 수정 파일 | 전달 행위 | 대상 시임 | 상태 (`wht_p2_1`) |
|---|---|---|---|---|
| **T1 (1/4)** | `dispsolver/material3d/numba_materials.py#L567-L616` | `@njit(fastmath=False, cache=True)` `_is_valid_material_input(detF, E_voigt)` 가드 | `S3` | **완료 (`1/6 → GREEN`)** |
| **T2 (2/4)** | `dispsolver/element2d/cpe4h_numba.py#L92-L393` | 초탄성 전용 `_compute_cpe4h_tl_q1p0_numba` (Holzapfel 6.166 + Q1P0 $\ln\bar{J}$ + `vol_boost` 분리 + `sdv_pt.copy()`); 비초탄성 본문 byte 동결 | `S1, S4, S5` | **완료 (`6/6 → GREEN`)** |
| **T3 (3/4)** | `dispsolver/element2d/cr_wrapper_2d.py#L203-L206` | `compute_cpe4h_cr_element_numba` 내 `is_hyperelastic_material` 우회; 비초탄성 CR byte 동결 | `S2` | **완료 (`6/6 → GREEN`)** |
| **T4 (4/4)** | `dispsolver/_jit_cache.py#L43-L89` | `DISPFOLD_CACHE_VERSION` `"v8"` → `"v9"` 디스크 JIT 캐시 무효화 | 전체 | **완료 (`6/6 → GREEN`)** |

---

## 7. Stage A 완료 기준 체크리스트

- [x] **RED 선행 확인**: `9bbd103` 무수정 상태에서 6건 모두 실패 확인 (`115.38s`)
- [x] **조건 (1) Diff 감사**: `cpe4h_numba.py` 비초탄성 본문 및 `cr_wrapper_2d.py` 비초탄성 경로 byte-for-byte 무변경 확인
- [x] **조건 (2) 순차 검증**: `0/6` → `1/6` (`T1`) → `6/6` (`T2`) → `6/6` (`T3`) → `6/6` (`T4`) 단계별 통과 확인
- [x] **조건 (3) 2차 독립 회귀**: `agy` 14파일 209건(`208 passed, 1 failed` = 기준선 `CPE4R`) + `t12` 재검증(`172 passed, 1 failed` = 기준선 `CPE4R`), 기대값 수정 0건, 신규 실패 0건
- [x] **조건 (4)·(5) 단일요소·초점탄성 검증**: `FD < 1e-8`, `sym < 1e-12`, $\gamma=1.37$ 6~8자리 일치, `MAT_HYPER_VISCOELASTIC` `sdv.copy()` 및 전 8종 초탄성 통과

---

## 8. 실측 검증표 (전/후 비교) & 열린 항목 (= Stage B)

### 8.1 단일요소 · Teardrop · 회귀 · 벤치마크 전/후 비교표
| 구분 / 항목 | Before (`9bbd103`) | After (`Stage A`, `fix/p2-1-cpe4h`) | 판정 |
|---|---:|---:|---|
| `unit_square` ($\gamma=1.37$) FD / 대칭 | `8.416e-09` / **`1.135` (113.5%)** | **`6.881e-10`** / **`3.632e-16`** | PASS |
| `unit_square` 단순전단 $F_x$ (정해 `0.02284857`) | `0.053101` (`+132.40%`) | **`0.02284857`** (8자리 일치) | PASS |
| `psa_ar16` ($\gamma=1.37$) FD / 대칭 | `—` / **`1.133` (113.3%)** | **`3.585e-11`** / **`1.841e-16`** | PASS |
| `CPE4H_CR` ($38.5^\circ$ 회전 + $\gamma=1.37$) FD / 대칭 | **`8.170e-02` (8.17%)** | **`6.524e-11`** / **`1.052e-15`** | PASS |
| `u_top_x = 42.6` 극단 trial | `ZeroDivisionError` | `err=1`, 크래시 0건 | PASS |
| `MAT_HYPER_VISCOELASTIC` `sdv.copy()` + 전 8종 초탄성 | 미검증 | `9.723e-11 ~ 2.679e-10` / `< 4.5e-16` | 8/8 PASS |
| `benchmark_2d_elements` `CPE4H` (Rank / Tangent / Speed) | `3/5 PASS` / `9.167e-15` / `2.52 us` | `3/5 PASS` / `9.167e-15` / `2.63 us` | 무회귀 |
| `benchmark_2d_mechanics` `CPE4H` (Patch/Shear/Vol/Cook/2pt) | `1.51e-19` / `1.2286` / `16671.1 N` / `0.04931 N` / `1.40e-6%` | **전 지표 비트 동일** | 무회귀 |
| `benchmark_nlgeo_cantilever` 2D `CPE4H` (Coarse / Fine) | `1.3883 m` / `4.2335 m` | **`1.3883 m` / `4.2335 m`** | 비트 동일 |
| **Teardrop `2D-Opt1`** (`sub=90`, `1°/step, mit=25`) | `30.0°` (`ML30=-1.3705`, Step 31 실패) | **`38.0°`** (`ML30=-0.8307 N·mm`, Step 31 20회 통과, Step 39 실패) | **+8.0° 개선** |
| **Teardrop `2D-Opt1`** (`sub=45`, `2°/step, mit=25`) | `ZeroDivisionError` 크래시 | **크래시 소멸, `32.0°` 도달** (Step 17 실패) | 크래시 제거 |
| **전체 회귀 (`agy` 14파일 209건 / `t12` 173건)** | `CPE4R-make_quad4_mesh` 1건 기존 실패 (`10.01350`) | **`208/209` (`t12` `172/173`)**, 유일한 1건은 기준선 `CPE4R` | **신규 실패 0** |

---

## 9. Stage B: 38°에서 90°까지

### 9.1 실험으로 확인한 사실
`1°/증분`, `2D-Opt1`, 수렴 판정 무변경. 출처: `agy` 실험 B1, B2, B5와 `t12`의 재실행.

- 38° 정지는 해가 없어서가 아니라 반복 상한 25회에 걸린 것이다. 상한 100이면 74°까지 가고, 75°는 초기 추정이 PSA 요소를 뒤집어 실패한다.
- 반복이 많은 이유는 `CPE4I_CR` 접선이 자기 힘의 미분이 아니기 때문이다(요소별 최대 0.19 %).
- 접선만 고치면 44°에서 실패한다. 판 쪽 절점만 1° 돌려 놓는 스크립트의 초기 추정이 힌지 경계를 꺾고, 정확한 접선은 그 상태에서 음의 고윳값을 가진다.

| CR | 초기 추정 | 도달 각도 | 총 반복 |
|---|---|---|---|
| 기존 | 스크립트의 강체 회전 | 74° | 1842 |
| 변분 | 스크립트의 강체 회전 | 44° | 821 |
| 기존 | 이전 증분 외삽 | 90° | 627 |
| **변분** | **이전 증분 외삽** | **90°** | **245** |

- 기존 CR은 힘도 어긋난다. 90° 힌지 모멘트(N·mm)를 격자를 나누어 비교했다. 두 방식은 약 2.59로 모인다.

| 힌지 요소 수 | 변분 CR | 기존 CR |
|---|---|---|
| 30 (현재) | 2.640 | 3.157 |
| 60 | 2.602 | 2.644 |
| 120 | 2.592 | 2.587 |

### 9.2 요구사항
- **R6 (변분 CR)**: 4절점 2D CR 래퍼의 힘은 `f = G_loc^T f_loc`, 접선은 `G_loc^T K_loc G_loc + K_sigma`다. 비대상 요소(3, 6, 8절점, 3D)는 바꾸지 않는다.
- **R7 (외삽)**: Abaqus `*STEP, EXTRAPOLATION=LINEAR|PARABOLIC|NO`를 풀이기에 구현한다. 생략하면 Abaqus 기본값 `LINEAR`. 첫 증분에는 외삽이 없고,
  컷백 뒤에는 증분 크기 비로 줄인다. 처방 자유도는 항상 목표값을 따른다.
- **R8 (결과)**: teardrop `2D-Opt1`이 `max_iters=25`로 90°까지 컷백 없이 가고, 모멘트가 격자 수렴값 2.59에서 3 % 이내다.
- 수렴 판정, 임의 강성 추가, 음의 고윳값 보정은 쓰지 않는다. 2°에서 7° 사이 반복이 많은 것(최대 27회)은 R6, R7을 넣은 뒤 다시 재고 라인서치 변경 여부를 정한다.

### 9.3 시임

| 시임 ID | 공개 경계 | 포착하는 것 | 놓치는 것 | 독립 기대값 |
|---|---|---|---|---|
| **S6** | `compute_cpe4i_cr_element_numba` 등 4절점 CR 요소 | 힘과 접선의 불일치, 회전 뒤 합력과 모멘트의 불평형 | 전체 수렴 | 중앙 유한차분, 힘과 모멘트 평형, 강체 회전 불변 |
| **S7** | `DynamicSolver2D.solve`, 덱의 `EXTRAPOLATION=` | 외삽이 해를 바꾸는 오류, 컷백 뒤의 잘못된 추정 | 문제별 최적 | 선형 문제는 외삽이 있으면 1회에 수렴, `NO`와 같은 해 |
| **S8** | teardrop `2D-Opt1` 90° | 실제 모델의 완주와 모멘트 | 14층 전체 모델 | 격자 수렴 모멘트 2.59 N·mm, 좌우 대칭, 최소 Jacobian > 0 |

### 9.4 구현 순서
T5: Stage A 커밋 → T6: 변분 CR(S6) → T7: 외삽(S7) → T8: 90° 검증(S8). 변분 CR은 선형 탄성과 소성 재료의 2D 대회전 결과를 바꾸므로 T6에서
`tests/`의 기대값과 벤치마크 변화를 표로 낸다. 기대값이 이전 코드의 출력이었던 테스트는 해석해로 바꿀지 사용자에게 묻는다.

### 9.5 합의한 것 (2026-12-17)
1. Stage A를 그대로 커밋하는 것과 시임 S1~S5.
2. 변분 CR을 새 기본값으로 하는 것(기존 방식은 남기지 않는다).
3. 외삽을 Abaqus 기본값(`LINEAR`)대로 기본으로 켜는 것과 시임 S6~S8.
