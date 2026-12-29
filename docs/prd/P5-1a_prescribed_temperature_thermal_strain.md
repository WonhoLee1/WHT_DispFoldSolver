# PRD: `P5-1a` — 주어진 온도장에 의한 열변형과 열응력

- **패키지 ID**: `P5-1a` (`P5-1`의 앞부분: 열전달 요소 없이, 덱이 주는 온도장으로 하는 순차 열응력)
- **작성일**: `2026-12-22`
- **관련 ADR**: [MASTER_PLAN.md §4.1](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/MASTER_PLAN.md) (`ADR-Q8`)
- **도메인 어휘**: [GLOSSARY.md](file:///D:/PythonCodeStudy/WHT_DispFoldSolver/GLOSSARY.md)
- **슬라이스 전략**: `Vertical Slice` (마지막 `T7`만 `Expand–Contract`: 등가 열하중 경로 제거)
- **Seam 합의 상태**: `승인` (`승인: 2026-12-22`, §7 설계 선택 1 = 재료점에서 뺌)
- **상태**: `TDD 진행 중`

---

## 1. 배경

덱의 `*TEMPERATURE`, `*INITIAL CONDITIONS, TYPE=TEMPERATURE`는 지금 풀이기에 전달되지 않는다. 그래서 `*EXPANSION`이나 온도 의존 물성과 함께 쓰면 `Model._refuse_unwired_temperature()`가 거부한다. Python API로 `set_temperature()`를 부르면 열변형이 생기지만, 방식이 Abaqus와 다르고 출력 응력이 틀린다(§2.4 실측).

목표는 Abaqus와 같은 개념으로 다음을 구현하는 것이다.

- 덱의 절점 온도를 시간에 따라 풀이기에 전달한다.
- 열변형을 재료점에서 기계적 변형에서 빼는 방식으로 넣는다. 지금처럼 선형 탄성 등가 하중으로 넣지 않는다.
- 온도 의존 탄성, 여러 행의 `*EXPANSION`(온도 의존 α), 초기 온도 항을 Abaqus 식 그대로 반영한다.

이 패키지는 `P5-1` 나머지(열전달 요소, `*HEAT TRANSFER`)와 `P5-2`(연성 해석)의 선행 조건이다. 열전달 해석이 끝나면 그 온도를 같은 경로로 받기 때문이다.

### 1.1 Abaqus 기준 (로컬 2024 매뉴얼에서 직접 확인)

| 항목 | Abaqus 규칙 | 출처 |
|---|---|---|
| 열변형 | `ε_th = α(θ)(θ − θ0) − α(θI)(θI − θ0)`. θ0는 `*EXPANSION, ZERO`, θI는 초기 온도. α가 온도와 무관하면 θ0는 필요 없다. 두 번째 항은 초기 온도에서 열변형이 0이 되게 한다. | Materials Guide, Thermal Expansion (`simamat-c-thermalexpan`) |
| 금속·탄성 재료의 분해 | `ε_el = ε − ε_th − ε_pl`. ε는 변형률 속도를 적분한 값(대변형에서는 로그 변형률)이고, 분해는 더하기다. | Theory Guide (`simathe-c-plasticheatgen`, 식 2) |
| 초탄성 재료 | 등방 팽창만 허용. `J_el = J / J_th`, `J_th = (1 + ε_th)^3`. 편차 부분은 영향 없음. | Materials Guide / Theory Guide, Hyperelastic |
| 온도 전달 | 절점에 크기와 시간 변화를 주면 Abaqus가 재료점으로 보간한다. | Analysis Guide, Predefined Fields (`simaprc-c-fields`) |
| `*TEMPERATURE` 시간 변화 | `AMPLITUDE`가 없으면 `*STEP, AMPLITUDE` 값에 따라 단계 처음에 즉시 또는 단계에 걸쳐 선형으로 적용한다. | Keywords Guide, `*TEMPERATURE` |
| `OP=NEW` | 기존 온도를 모두 지운다. 지운 온도는 `*INITIAL CONDITIONS` 값으로, 없으면 0으로 돌아간다. 초기값으로 돌아갈 때는 `*TEMPERATURE`의 AMPLITUDE가 아니라 단계의 AMPLITUDE가 적용된다. | Keywords Guide, `*TEMPERATURE` |
| 단계 간 전파 | 앞 일반 단계에서 정한 온도는 다음 일반 단계에서 그대로 유지된다. | Predefined Fields |
| 재시작 | 재시작 해석에서 `*TEMPERATURE`를 쓰려면 원래 해석에 `*TEMPERATURE`나 `*INITIAL CONDITIONS, TYPE=TEMPERATURE`가 있어야 한다. | Keywords Guide, `*TEMPERATURE` |

확인 결과(2026-12-22, Seam 합의 뒤):

- **적분점 온도** (Elements Guide, Solid (Continuum) Elements, "Interpolation of Temperature and Field Variables in Stress/Displacement Elements"):
  - 1차 호환 요소(C3D8, C3D8R, C3D4, C3D6, CPE4, CPE4R, CPE3 등): 적분점마다 **평균 온도**를 써서 요소 안 열변형이 일정하다.
  - 비적합 모드 요소(C3D8I, CPE4I 등): 온도를 **선형 보간**한다.
  - 2차 완전 적분 요소: 근사 선형 분포. 2차 저감 적분 요소: 선형 보간.
  - 장 변수도 같은 규칙. 이유: 열변형 보간을 전체 변형 보간보다 한 차수 낮게 맞춘다(Analysis Guide, Sequentially coupled thermal-stress analysis).
  - 남은 모호점: "평균"이 절점 산술 평균인지 체적 가중 평균인지, 2차 완전 적분의 "근사 선형"이 정확히 무엇인지. 균일 온도 시험에는 영향이 없다. 비균일 온도 시험(T3)에서 Abaqus 결과로 정한다(실행 승인 필요).
- **대변형에서 빼는 변형률**: Theory Guide(`simathe-c-plasticheatgen`, 식 2)는 변형률 속도를 적분한 변형률(로그 변형률)에서 `ε_th`를 더하기로 뺀다. 우리 커널 중 Green-Lagrange를 쓰는 탄성 법칙에는 `F_me = F/θ`, `θ = exp(ε_th)`를 쓴다. 그러면 로그 변형률이 정확히 `ε_th I`만큼 줄어 Abaqus 분해와 같다. 초탄성은 Abaqus 식대로 `θ = 1 + ε_th`.

---

- **Abaqus 실측 (2026-12-22, 로컬 Abaqus 2024, 사용자 승인 1회)**: C3D8 두 개(자유, x 양끝 구속), NLGEOM=YES, E=200000, ν=0.3, α=1e-3, 0→100도(αΔT=0.1). 자유: (1,1,1) 변위 0.10517604 = exp(0.1)−1, LE = THE = 0.1, S = 0. 구속: S11 = −20000, S22 = S33 = 0, LE22 = 0.13, 옆 변위 0.13883997 = exp(0.13)−1. 즉 Abaqus는 로그 변형률에서 THE를 더하기로 빼고, 탄성은 로그 탄성 변형률에 대한 Hooke다.
  - 우리 C3D8(NLGEOM) 결과: 응력은 두 경우 모두 Abaqus와 같다(0, −20000). 변위는 0.1, 0.13으로 다르다. 원인은 열변형 분해가 아니라 커널의 변형률 척도(늘어난 비율 − 1, Abaqus는 로그)이며 순수 역학 대변형에도 같은 차이가 있다. `exp(ε_th)−1`을 빼면 자유 변위는 맞지만 구속 응력이 −21034로 틀어진다. 그래서 `ε_th`를 그대로 빼고, 변위 차이는 `tests/test_p5_1a_thermal_strain_c3d8.py`의 strict xfail로 남긴다. 커널을 로그 변형률로 바꾸는 일은 별도 과제(§4 비범위).
- **재료 거부 (T2 보강, 2026-12-22)**: T2는 요소 종류만 검사해 C3D8 + 초탄성·소성 재료에서도 열변형을 빼고 돌았다. 이제 선형 탄성(`MAT_LINEAR_ELASTIC`, `MAT_CUSTOM_ELASTIC`) 밖의 재료는 T4 전까지 오류로 멈춘다.

## 2. 코드 실측 현황

> 모든 위치는 `wht_fbar` 작업 폴더(base `8a995e5`)에서 직접 열어 확인했다.

### 2.1 덱 읽기 경로 (경로 B: `.inp` → `Model` → 풀이기)

- `dispsolver/io/keywords/steps.py#L463-L488` `_handle_temperature`: 데이터 줄을 `(영역, 값)` 2열로만 읽고, 영역마다 `PredefinedField(field_type="TEMPERATURE", values=float)`를 만든다. `AMPLITUDE`는 받지만 어디에도 저장하지 않는다. `OP=NEW`는 `target_step.predefined_fields.clear()`로 온도가 아닌 장까지 모두 지운다.
- `dispsolver/io/keywords/p0_2.py#L113-L118`: `*INITIAL CONDITIONS, TYPE=TEMPERATURE`를 `IC_TEMP_<영역>` 장으로 저장한다.
- `dispsolver/io/keywords/material.py#L196-L206`: 온도·장 의존 `*ELASTIC`을 `Unsupported`로 거부한다("deck temperatures are not passed to the solver").
- `dispsolver/io/keywords/material.py#L234-L261` `*EXPANSION`: `TYPE=ISO`만, `DEPENDENCIES`·`USER`·`FIELD` 등은 거부. 표는 `_tabulate(..., 1, 0, ("alpha",))`로 읽어 `(α, θ)` 여러 행을 받을 수 있다.
- `dispsolver/model/material.py#L1126-L1136` `to_numba_props`: **첫 행의 α만** `props["alpha"]`에 넣고 `props["T0"] = ZERO`. 여러 행이면 `expansion_table`도 넣지만 풀이기는 읽지 않는다.
- `dispsolver/model/model.py#L1085-L1123` `_refuse_unwired_temperature`: 온도 의존 `*PLASTIC`, 온도장이 있거나 첫 온도가 음수인 온도 의존 탄성, Johnson-Cook d5, 온도장 + `*EXPANSION`을 거부한다. `create_solver*` 세 곳(L1047, L1160, L1275)에서 부른다.
- `dispsolver/model/model.py#L1218-L1220`, `#L1331-L1333`: 예정 장 중 `STRESS`만 풀이기에 넘기고 나머지는 건너뛴다.
- `dispsolver/model/step_plan.py`: BC와 하중만 시간 함수로 만든다. 온도 항은 없다.

### 2.2 Python API 경로 (경로 A: 풀이기 직접 호출)

- `dispsolver/solver2d/dynamic2d.py#L477-L483`, `dispsolver/solver3d/dynamic3d.py#L979-L1026` `set_temperature(temp, ref_temp)`: **모델 전체에 하나의 스칼라 온도**. 절점별 값이 없다.
- 3D `set_temperature`는 `mat_obj.extra_params["temp_elastic_table"]`가 있으면 `elem_props`의 E, ν를 보간한다. 그런데 모델에서 만든 풀이기는 재료를 dict로 넘기므로 `hasattr(mat_obj, "extra_params")`가 거짓이고, **이 분기는 모델 경로에서 실행되지 않는다**. 2D에는 이 갱신이 아예 없다.
- `dynamic3d.py#L1028-L1057` `set_field_variable`: 부르는 곳이 없다(`io/keywords/material.py#L203` 주석과 일치).

### 2.3 열변형을 넣는 방식

- `dynamic2d.py#L485-L540`, `dynamic3d.py#L1059-L1110` `compute_thermal_load_vector`: `f_th = ∫ Bᵀ C ε_th dV`를 **초기 좌표에서, 선형 등방 C로** 계산해 `f_int`에서 뺀다(`dynamic2d.py#L744`, `dynamic3d.py#L1463`).
  - 3D는 8절점, 2D는 4절점 요소만 계산한다. 다른 요소는 **경고 없이 건너뛴다**.
  - 재료에 `E`가 없으면 `E = 4000.0`(2D), `200000.0`(3D), `nu = 0.3`을 쓴다. 이는 2026-12-21에 정한 "재료 상수 기본값 없음" 규칙에 어긋난다. 초탄성 재료에 `*EXPANSION`을 주면 이 값으로 계산된다.
  - α는 첫 행 값, 기준 온도는 `T0`(ZERO). 초기 온도 θI 항이 없다.
  - 2D는 `_elem_thickness`를 곱한다(A14).
- `dispsolver/material/thermal_expansion.py`(`decompose_f_thermal_3d/2d`, `F_me = F/θ`), `dispsolver/material/expansion_hyper.py`(Ogden, Mooney-Rivlin, Arruda-Boyce 2D용 열 분해): 올바른 분해 함수가 있지만 **풀이기는 쓰지 않는다**(사용처는 `tests/test_expansion_hyper.py`, `tests/test_thermal_mechanical_coupling.py`뿐).
- `dispsolver/solver/restart.py#L81-L117`: `current_temperature`와 `_temperature_given`을 저장·복원한다.

### 2.4 실측한 결함 (2026-12-22)

C3D8 한 개, E = 200000, ν = 0.3, α = 1.5e-5, ΔT = 100, 자유 팽창(강체 운동만 구속). 스크립트: `C:\Users\GOODMAN\AppData\Local\Temp\claude\s\072467370039\scratchpad\free_exp_stress.py`.

| NLGEOM | 수렴 | 꼭짓점 변위 | 출력 응력 S11=S22=S33 | Abaqus 기대값 |
|---|---|---|---|---|
| 꺼짐 | 예 | 0.003 (정확) | **750.0** | 0 |
| 켜짐 | 예 | 0.003 (정확) | **750.0** | 0 |

750 = EαΔT/(1−2ν). 등가 하중 방식은 변위는 맞추지만 재료가 보는 변형률에서 열변형을 빼지 않으므로 응력 출력이 틀린다. 같은 이유로 소성(항복 판정), 초탄성(J), 점탄성에서 응답 자체가 틀린다. 기존 `tests/test_solver_thermal_expansion_3d.py`와 바이메탈 시험은 변위와 반력만 보아 이를 잡지 못했다.

### 2.5 관련 결함 (같은 패키지에서 고침)

- `dispsolver/model/step_plan.py#L218`, `#L273`, `#L409-L410`: `UserFunctionAmplitude.evaluate(t, step_time, total_time)`의 `total_time`에 **단계 기간(time_period)** 이 들어간다. Abaqus의 총 시간은 `step_start_total_time(step) + t`(같은 파일 L79-L100)이다. 온도 진폭도 같은 평가기를 쓰게 되므로 함께 고친다.

---

## 3. 요구사항 (`R1..R9`)

- **R1. 덱 온도 전달.** `*INITIAL CONDITIONS, TYPE=TEMPERATURE`와 `*TEMPERATURE`(절점 번호 또는 절점 집합, `OP=MOD/NEW`, `AMPLITUDE`, 단계 기본 변화)를 읽어, 매 증분 시간 t의 **절점 온도 배열**을 풀이기에 준다. 정하지 않은 절점의 초기 온도는 0이다. 단계가 끝난 온도는 다음 단계로 이어진다.
- **R2. 재료점 열변형.** 열변형은 재료점에서 뺀다. 등방 팽창만 다룬다.
  - 금속·탄성 계열: `ε_el = ε − ε_th I − ε_pl`.
  - 초탄성 계열: `J_el = J / (1 + ε_th)^3`, 편차 부분은 그대로.
  - 자유 팽창에서 출력 응력과 등가 소성 변형은 0이어야 한다.
- **R3. Abaqus 열변형 식.** `ε_th = α(θ)(θ − θ0) − α(θI)(θI − θ0)`. 여러 행 `*EXPANSION`은 온도에 대해 선형 보간하고, 표 밖에서는 끝값을 유지한다(Abaqus 기본).
- **R4. 온도 의존 탄성.** `*ELASTIC`의 `(E, ν, θ)` 여러 행을 재료점 온도로 보간한다. 2D, 3D, 모델 경로, Python 경로가 같은 결과를 낸다.
- **R5. 요소 범위.** 지금 풀이기가 받는 모든 연속체 요소에 적용한다. 열변형을 적용하지 못하는 요소·재료 조합에 온도와 `*EXPANSION`을 함께 주면 **오류로 멈춘다**. 건너뛰지 않는다.
- **R6. 기본 상수 금지.** 열변형 계산에서 재료에 없는 `E`, `ν`를 가정하지 않는다(4000, 200000, 0.3 제거).
- **R7. 재시작.** 재시작 뒤 온도 배열, 초기 온도, 단계 진행이 이어진다. 재시작 전후의 해가 끊김 없이 같다.
- **R8. 사용자 함수 진폭의 총 시간.** `UserFunctionAmplitude`에 Abaqus 총 시간을 준다.
- **R9. 무회귀.** 바이메탈(Timoshenko) 시험, `test_solver_thermal_expansion_2d/3d.py`의 변위·반력 기대값은 바꾸지 않고 통과한다. 온도를 주지 않은 해석은 비트 단위로 같다(`tests/test_no_temperature_no_thermal_strain.py`). 전체 pytest와 `verification.run_all` 기준선 대비 새 실패 0.

---

## 4. 비범위 (Non-Goals)

- 열전달 요소, `*HEAT TRANSFER`, 대류·복사·잠열: `P5-1` 나머지.
- `*COUPLED TEMPERATURE-DISPLACEMENT`, 소성·마찰 발열: `P5-2`.
- 직교·이방성 팽창(`TYPE=ORTHO/ANISO/TRANSVERSELY ISOTROPIC`), `*EXPANSION, USER`(UEXPAN), `FIELD`·`DEPENDENCIES` 의존, 분포(distribution) α: 계속 거부.
- `*TEMPERATURE, FILE=`(결과 파일에서 읽기), `INTERPOLATE`, `USER`(UTEMP), 보·쉘의 단면 온도 기울기(데이터 줄 3열 이상): 계속 거부.
- `*FIELD`와 장 변수 의존 물성: 계속 거부. `set_field_variable`은 이번에 손대지 않는다.
- 온도 의존 `*PLASTIC`: 거부를 유지하고 별도 패키지로 넘긴다(경화 곡선 보간이 커널 변경을 크게 늘림).
- 선형 섭동 단계의 온도 섭동(`α′(θB)Δθ`).

---

## 5. Deep-Module 경계 및 TDD 시임(Seam) 표

> 사전 합의 규칙: 내부 협력자를 모킹하지 않고 실제 리더·모델·풀이기를 쓴다. 아래 표가 합의되기 전에는 시험 코드를 쓰지 않는다.

| 시임 ID | 공개 경계 | 포착하는 것 | 놓치는 것 | 독립 기대값 |
|---|---|---|---|---|
| **S1** | `.inp` 문자열 → `AbaqusInputReader` → `Model` → `create_solver*` → 증분 시간 t의 절점 온도 배열(풀이기의 공개 속성) | 초기 온도, `OP=MOD/NEW`, `AMPLITUDE`, 단계 기본 RAMP/STEP, 단계 간 유지, 절점 집합 해석 | 재료점 보간과 응력 | Keywords Guide 규칙으로 손으로 계산한 값 |
| **S2** | 풀이기 + `recover_*_fields(solver, ["S","E","PEEQ"])` (단일 요소, 요소 종류마다) | 재료점 열변형 분해: 자유 팽창 응력 0, 양끝 구속 막대 응력 `−EαΔT`(1축)·`−EαΔT/(1−2ν)`(3축) | 요소 보간 방식의 미세한 차이 | 닫힌 형식 해, 물리 불변식(자유 팽창 응력 0) |
| **S3** | S2와 같은 경계 + 초탄성·소성 재료 | 초탄성 자유 팽창 `J = (1+ε_th)^3`, 응력 0. 구속 막대 소성: 항복 온도 `ΔT_y = σ_y/(Eα)`, 이후 PEEQ | 고차 재료 모델의 세부 | 닫힌 형식 해 |
| **S4** | S1 경로 전체(덱 → 해) + 온도 의존 표 | 여러 행 α와 θI 항, 온도 의존 E·ν: 초기 온도 ≠ ZERO일 때 시작 변형 0, 보간된 E로 구속 반력 | 표 밖 외삽 이외의 보간 형태 | Materials Guide 식으로 손으로 계산한 값 |
| **S5** | 접선 일관성: 요소 내력의 FD 야코비안 대 조립 K (온도 일정, 회전된 기준) | 열변형을 넣은 뒤 K가 자기 잔차의 미분인지(C8) | 물리적 정확성 | 유한 차분 |
| **S6** | 덱 → 풀이 → 재시작 → 이어 풀이 | 재시작 뒤 온도·초기 온도 유지, 해의 연속성 | 재시작 파일 형식 | 재시작 없이 푼 같은 해석 |
| **S7** | 덱 → `create_solver*` 거부 메시지 | 지원하지 않는 요소·재료·키워드 조합이 오류로 멈춤 | — | Keywords Guide의 비지원 범위 |
| **S8** | 바이메탈 벤치마크(기존), 공인 Abaqus 예제(찾으면) | 다층 열굽힘 전체 | — | Timoshenko(1925), Abaqus 결과 |

S8의 Abaqus 실행은 승인 범위(`ec3aske1.inp`, `ece6ske1.inp`와 그 1요소 변형) 밖이면 사용자 승인을 받은 뒤에만 한다.

---

## 6. 슬라이스 분해 및 실행 순서

| 슬라이스 ID | 단계 | 선행 | 전달 행위 | 대상 시임 | 상태 |
|---|---|---|---|---|---|
| **T1** | `Slice` | 없음 | 덱의 초기 온도와 `*TEMPERATURE`가 증분마다 절점 온도 배열로 풀이기에 도착(열변형은 아직 없음, 거부도 유지) | S1 | `Green` (2026-12-22, `tests/test_p5_1a_temperature_field.py` 10건; Red: `history_temperature` 없음) |
| **T2** | `Slice` | T1 | 3D C3D8 + 선형 탄성: 재료점 열변형, 자유 팽창 응력 0, 구속 막대 응력. 이 조합만 거부 해제 | S2, S5 | `Green` (2026-12-22, `tests/test_p5_1a_thermal_strain_c3d8.py` 3건. 시험을 구현 뒤에 썼음; 기준 코드에서 3건 실패(거부) 확인. S5: 미소변형 접선 FD 9e-10; NLGEOM 접선은 온도 없이도 FD와 2.3e-2 차이(회전 미분 생략, 기존), 열변형으로 넓어지지 않음(1.9e-2) — 시험 2건 추가, 계 5건) |
| **T3** | `Slice` | T2 | 나머지 3D 요소와 2D 요소(평면 변형 두께 포함)로 확장. 못 하는 조합은 오류 | S2, S5, S7 | `Green` (2026-12-29. 열응력 `σ_th = -ε_th·D·[1,1,1,0,0,0]`을 초기 응력 경로로 넣음(`C3D8` 커널 1/16은 재료점 열변형 유지). 비적합 모드·2차 요소는 균일하지 않은 요소 온도를 거부. `C3D4`/`C3D6`/`C3D10`/`C3D10M` + `NLGEOM=YES`는 거부: 3D co-rotational 틀(`cr_generic_3d.py`)이 극분해 회전이 아니어서 응력에 O(변형률²) 오차(상대 1e-4), 틀 수정은 별건. 승인된 시험 변경: 거부 시험의 요소 `CPE4`→`CPE4RH`, `C3D8R`→`C3D8_FBAR`. 선형 탄성 `C3D8R` 출력의 PK1 변환 생략(승인). 시험: `test_p5_1a_thermal_strain_elements.py` 102 passed; 온도 시험 3파일 23 passed 1 xfailed(A20 로그 변형률); 응력 출력 5파일 141 passed) |
| **T4** | `Slice` | T2 | 초탄성(`J_el`)과 J2 소성(`ε_el = ε − ε_th − ε_pl`) | S3, S5 | `대기` |
| **T5** | `Slice` | T2 | 여러 행 α, θI 항, 온도 의존 E·ν(2D·3D·모델 경로 공통) | S4 | `대기` |
| **T6** | `Slice` | T1 | 재시작과 `UserFunctionAmplitude` 총 시간 | S6, S1 | `대기` |
| **T7** | `Contract` | T3, T4 | 등가 열하중(`compute_thermal_load_vector`)과 기본 상수 제거, `set_temperature`를 절점 배열 경로로 통일, 바이메탈 무회귀 | S8, R9 | `대기` |

---

## 7. Gate 2에서 정할 설계 선택

1. **열변형을 넣는 자리.** 권장: 재료점(커널 안). 대안: 지금처럼 등가 하중을 쓰고 출력 응력만 보정. 대안은 소성·초탄성에서 응답이 틀리므로 Abaqus와 같은 개념이 아니다.
2. **커널에 온도를 주는 방식.** 요소마다 적분점 온도 배열을 커널 인자로 추가하고, 재료 함수가 변형률에서 `ε_th`를 뺀다. 보간 규칙은 §1.1 확인 결과를 따른다.
3. **대변형 분해 형태.** 권장: 초탄성은 `F_me = F/(1+ε_th)`(Abaqus `J_th` 식 그대로), 로그 변형률을 쓰는 재료는 `ε − ε_th I`(Abaqus 더하기 분해 그대로). 두 식은 2차 항에서 다르므로 재료 계열별로 Abaqus 식을 그대로 쓴다.
4. **온도 의존 `*PLASTIC`.** 권장: 이번에는 거부 유지(§4).

---

## 8. 완료 기준 & Gate 4 체크리스트

- [x] **Gate 2**: §5 시임 표와 §7 설계 선택 사전 합의 (2026-12-22)
- [ ] **Gate 3**: 시임마다 Red(실패 실측) 뒤 최소 구현 Green
- [ ] **Gate 4 (Standards)**: `LESSONS_LEARNED.md` 안티패턴 점검, 침묵 폴백 0
- [ ] **Gate 4 (Spec)**: R1..R9 누락 없음, §4 비범위 침범 없음
- [ ] **Gate 4 (리팩터링)**: 리팩터링 뒤 시임 시험이 시험 코드 수정 없이 Green
- [ ] **Gate 4 (독립 검증)**: 전체 pytest A/B, `verification.run_all`, C8 FD `< 1e-6`
- [ ] **문서**: §9 실측 결과, `MASTER_PLAN.md` 대시보드·`P5-1` 행 갱신

---

## 9. 실측 결과 & 열린 항목

*(구현 후 작성)*

- 열린 항목: §1.1의 평균 방식 모호점, 공인 Abaqus 열팽창 예제 검색(S8).
