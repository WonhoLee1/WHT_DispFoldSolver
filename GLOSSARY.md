# WHT_DispFoldSolver 도메인 어휘집 (GLOSSARY)

Abaqus 급 범용 비선형 유한요소(FEA) CAE 솔버 개발 및 문서·PRD·TDD 명세 전반에서 사용하는 표준 도메인 용어를 정의한다. 모든 PRD, 이슈 제목, 테스트 시임(Seam) 및 설계 문서는 이 어휘를 일관되게 사용한다.

---

## 모델 및 자유도 (Model & Degrees of Freedom)

**DOF Label (자유도 레이블)**:
Abaqus 규약에 따라 절점의 물리적 자유도 성분을 식별하는 정수 번호(1–3 병진 변위, 4–6 회전, 11 온도).
_Avoid_: 축 번호(axis index), 원시 컴포넌트 번호

**Variable DOF CSR (가변 DOF 테이블)**:
연결된 요소와 구속이 실제로 요구하는 DOF 레이블의 합집합만 절점마다 압축 포인터(`node_dof_ptr`)로 번호 매겨 할당하는 전역 자유도 배치 구조.
_Avoid_: 6-DOF 패딩(6-DOF padding), 고정 스트라이드(fixed stride)

**Reference Point (RP, 참조 절점)**:
강체 운동, 집중 모멘트, 회전 경계조건을 부여하기 위해 기하 위치에 두고 종속 표면·절점 집합을 결합하는 기준 절점(예: 2D RP는 자유도 `{1, 2, 6}`).
_Avoid_: 더미 노드(dummy node), 피벗 더미(pivot dummy)

**Flattened System (평탄화 솔버 시스템)**:
파트 인스턴스, 재료, 섹션, 좌표변환, 경계·구속을 전역 연속 0-기반 인덱스와 솔버 소비용 희소 위상으로 정규화한 단일 어셈블리 산출물.
_Avoid_: 원시 모델 딕셔너리, 파트 딕셔너리

---

## 접촉 및 구속 (Contact & Constraints)

**Mortar Discretization (모르타르 이산화)**:
대면하는 종속면과 주면을 클리핑 교차 세그먼트 위에서 변분적으로 적분하여 비정합 격자에서도 접촉 간극과 적분 연산자 $D, M$을 구성하는 Segment-to-Segment 기법.
_Avoid_: Node-to-Segment, NTS 투영

**Dual Mortar Basis (쌍직교 모르타르 기저)**:
종속 형상함수와 쌍직교($\int \psi_j N_k\,d\Gamma = \delta_{jk} D_{jj}$)를 이루어 연산자 $D$가 대각행렬이 되도록 하는 라그랑주 승수 기저함수.
_Avoid_: 단순 노드 승수, 페널티 가중치

**Enforcement Layer (접촉 집행 계층)**:
모르타르 이산화가 산출한 기하 연산자($D, M, \tilde{g}$) 위에서 비관통 및 마찰 조건을 수치적으로 강제하는 알고리즘 계층(Penalty, ALM, Dual Mortar PDASS).
_Avoid_: 접촉 판별 로직(Contact Detection과 혼용 금지)

**SDI (Severe Discontinuity Iteration)**:
증분 내에서 접촉 개폐(Open↔Closed) 또는 마찰 고착-미끄럼(Stick↔Slip) 활성 집합이 변화함에 따라 수행되는 불연속 반복 및 진동 방지 제어 상태.
_Avoid_: 단순 뉴턴 반복, 인공 접착 동결(artificial stick freeze)

**Algebraic Condensation (대수적 응축)**:
종속 자유도를 라그랑주 승수나 페널티 없이 선형 또는 기구학적 관계($u_s = D^{-1}M u_m$, $u = T u_{\text{red}} + g$)로 전역 강성행렬($T^T K T$)에서 사전 소거하는 기법.
_Avoid_: 페널티 근사 결합

**Contact State Contract (접촉 상태 계약)**:
시간 증분 커트백·재시작·수렴 사후 검증 시 모든 접촉 구속이 이력 상태를 손실 없이 캡처하고 비트 단위로 복원할 수 있어야 하는 불변 규칙.
_Avoid_: 스텝 중 상태 초기화, 커트백 무시

---

## 수렴 및 구성방정식 (Convergence & Constitutive Mechanics)

**Field-Wise R&C Criterion (필드별 R&C 수렴 기준)**:
힘·모멘트·열유속 등 물리적 차원이 다른 필드마다 잔차비($R_n$)와 보정변위비($C_n$)를 독립 검사하고 모두 통과할 때만 수렴을 인정하는 비선형 평형 판정 기준.
_Avoid_: 단일 변위 단독 허용(displacement-only check), 고정 상수 허용치

**Local Nodal Force Scale (절점 국소 하중 스케일)**:
전역 평균 하중이 강성비 $10^5$ 모델의 연질 층 잔차를 가리지 않도록 각 절점에 모인 요소 내력·외력·접촉력·열력의 유클리드 노름 합으로 산정하는 회전 불변 정규화 기준값.
_Avoid_: 전역 평균 단독 정규화, 좌표축별 $L_1$ 스케일

**Material Contract A (대변형 재료 계약 A)**:
모든 구성방정식이 현재 및 직전 변형구배($F_{\text{new}}, F_{\text{old}}$), 상태변수, 시간 증분, 온도 쌍을 받아 제2 Piola–Kirchhoff 응력과 일관 접선계수 및 갱신 상태를 반환하는 단일 유한변형 인터페이스.
_Avoid_: 소변형 `F=I` 더미 어댑터

**Discrete-Gradient EMCS/EDMC (이산 구배 에너지·모멘텀 적분기)**:
초탄성 및 소산 재료의 비선형 동해석에서 시간 이산화 후에도 전체 선형/각운동량과 에너지 수지(보존 또는 비음 이산 소산 $D_* \ge 0$)를 대수적으로 보장하는 시간 적분 기법.
_Avoid_: 단순 사다리꼴 적분

---

## 개발 방법론 (Engineering Workflow)

**Seam (시임)**:
내부 구현 세부 사항에 접근하지 않고도 모듈의 외부 동작을 관찰·검증할 수 있는 사전 합의된 공개 인터페이스 경계.
_Avoid_: private 메서드 직접 호출, 내부 협력자 모킹

**Independent Oracle (독립 오라클)**:
테스트 대상 코드의 구현 수식을 복제하지 않고 기대값을 도출하는 외부 기준 원천(닫힌 형식 해석해, 물리 불변식, 회전 참조계 유한차분 접선, 공인 Abaqus 벤치마크).
_Avoid_: 구현 코드 복붙 기대값, 자기 출력 스냅샷(tautological assertion)

**Vertical Slice (수직 슬라이스)**:
입력·모델·솔버·검증 테스트 전 계층을 좁지만 완전하게 관통하여 단독으로 동작 확인 가능한 개발 단위(트레이서 불릿).
_Avoid_: 수평 슬라이싱(테스트 전부 선작성 후 일괄 구현)

**Expand–Contract (확장-축소 리팩터)**:
전역 파급이 큰 인터페이스 전환 시 ① 새 경로를 병행 추가(Expand)하고 ② 호출처를 배치 단위로 이관하며 매 배치 통과를 유지(Migrate)한 뒤 ③ 구 경로를 제거(Contract)하는 무중단 전환 기법.
_Avoid_: 일괄 파괴적 수정(Big-Bang Rewrite)
