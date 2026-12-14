# alpha RL 데이터 — 자산·준비된 블렌드·주의

RL 데이터의 현행 정본이다. 2026-10-07 이관 출처: Pai `SFT_RL_DATASETS.md` §3, alpha `README.md` "RL 데이터" 절,
`ALPHA_POSTTRAIN_PROGRESS.md` §4. SFT 데이터는 Pai `SFT_RL_DATASETS.md` §2 가 정본이다.
전수 인벤토리·스키마·샘플·라이선스는 [`SPEC_rl_dataset_inventory.md`](SPEC_rl_dataset_inventory.md), GRPO 환경 배선은 [`SPEC_nemo_rl_env_wiring.md`](SPEC_nemo_rl_env_wiring.md) (둘 다 2026-08-13 동결).

## 1. 원천

`/home/work/Datasets/LL_datasets/posttraining/RL/` — Nemotron-Post-Training-v3 RL 26종(62 GB, 블렌드 3종 포함)
+ 자체 `alpha-RL-Identity-Following-v1`(16,510행). 실행 스택은 NeMo RL + NeMo Gym (둘 다 Apache 2.0, 블렌드가 이 스택의 입력 포맷).

### 1.1 훈련 블렌드 3종 (즉시 실행 가능한 레시피 — NeMo Gym 소비 포맷)

행 = 프롬프트 + `agent_ref`(환경/보상) + 검증 메타. 행 수 실측:

| 블렌드 | 파일별 행 수 |
|---|---|
| **Ultra** (재현 대상) | rlvr1 98,424 · rlvr2 99,116 · ifbench 34,649 · rlhf 6,500 · reasoning 5,236 · swe 7,816 · **mopd 85,980** |
| Super (참고) | rlvr1 138,712 · rlvr2 156,278 · rlvr3 107,037 · rlhf 25,171 · swe1 50,661 · swe2 1,444 |
| Nano (참고) | train 93,244 (11 agent 그룹 단일 블렌드) |

구성 상세(agent×dataset×source별 카운트)는 `posttraining/RL/nemotron_blend_recipe.json`.
**주의**: math 일부 행은 DAPO/Skywork 라이선스로 질문·정답이 마스킹 — 각 블렌드 동봉 `fill_placeholders.py`로 복원 필요(원본 HF 데이터셋 자동 다운로드).

### 1.2 RL 환경 데이터셋 26종 분류

| 분류 | 데이터셋 |
|---|---|
| IF 계열 (8) | RL-Instruction-Following-{Structured-Outputs-v2, Citation-Formatting, Free-Form-Formatting, Calendar-v2, MultiTurnChat, Adversarial} + RL-Identity-Following + RL-InverseIFEval |
| Agentic (4) | RL-Agentic-{Function-Calling-Pivot, Conversational-Tool-Use-Pivot, SWE-Pivot(4.8G), Indirect-Prompt-Injection}. **정정(2026-11-11 실측, §6)**: 로컬 `SWE-Pivot-v1` 은 진짜 피벗 50,661행이다 — 아래 09-22 주의는 틀렸다. **주의(2026-09-22)**: `SWE-Pivot-v1` 은 이름과 달리 단일 스텝 피벗이 아니라 E2E SWE-RL 과제셋(6,436 이슈)이다. 진짜 피벗 행은 `Terminal-Pivot-v1`(31k, 미프로파일)·Conversational-Tool-Use(통과율 동봉). 실사·PivotRL 적용 설계는 [`study/pivotrl_study.md`](study/pivotrl_study.md) §4 |
| Reasoning (5) | RL-Math-v2 · RL-Science-v1 · RL-ARC-AGI-v1 · RL-ReasoningGym-v1 · RLHF-GenRM-v1(5.1G) |
| Safety/기타 (3) | RL-Safety-v1 · RL-QA-Abstention-v1 · RL-litmus-bench-v0.1(평가·모니터링용) |
| 벤치 유래 (4) | RL-SysBench · RL-CFBench · RL-Multichallenge · RL-Multichallenge 계열 |
| 블렌드 (3) | §1.1 |

### 1.3 추가 원천 (2026-09-21 내려받음, 2026-10-08 실측)

| 데이터셋 | 행 | 라이선스 | Gym 형식 | 채점 | 난이도 정보 | Ultra 와의 관계 |
|---|---|---|---|---|---|---|
| `Nemotron-RL-coding-competitive_coding` `opencodereasoning_filtered_25k_train.jsonl` | 23,971 문제 (parquet 16,083 은 부분집합) | 머리말 CC BY-SA 4.0 · 본문 CC BY 4.0 (불일치) | `agent_ref` 추가 → code_gen | unit test (중앙 24개) | 없음 | Ultra code_gen 고유 4,702 문제를 모두 포함 |
| 같은 폴더 `validation.jsonl` | 322 | — | — | — | — | **LiveCodeBench v5 (2024-07~2025-02) — 학습 금지** · 2026-10-19 코드 벤치로 변환 `alpha_blends/eval/lcb_v5_322.jsonl` (agent code_gen 부여, 옛 응답 제거, 함수형 124 · 표준입력 198), 실행 `runs/eval_lcb.sh` · 집계 `tools/summarize_lcb.py` |
| `Nemotron-RL-knowledge-mcqa` | 617,020 (+ val 68,553) | CC BY 4.0 | `agent_ref` 추가 → mcqa | 정답 문자 (judge 없음) | Qwen3-30B-A3B pass_rate: 1.0 364,853 · (0,1) 129,781 · 없음 122,386 | 겹침 0.2% |
| `Multi-subject-RLVR` (ExamQA) | 573,002 (+ test 6,000) | Apache-2.0 | 변환 필요 (query·label) | 자유형 답 → LLM judge | 없음 | Ultra `reasoning.jsonl` 5,236행의 출처 |
| `Nemotron-RL-instruction_following` | 46,391 | ODC-BY | `agent_ref` 추가 → instruction_following | 프로그램 (48개 id 모두 Gym 등록) | 없음 | Ultra IF 고유 15,166 을 모두 포함 |
| `SWE-Gym` · `SWE-rebench-V2` | 2,438 · 32,079 | MIT · CC BY 4.0 + 저장소별 | 변환 필요 | 컨테이너 | — | 2차 agentic 용 |
| `XiaomiMiMo/MiMo-V2.6-RL-oss` code (2026-10-21 조회, 내려받지 않음) | 2,602 (Harbor 판 `FineEnvs/…-harbor-code` 2,698 은 낡음) | Apache-2.0 | 변환 필요 → `swe_agents` + MiMo 처리기 (신규) | 컨테이너 — 태스크별 이미지 + 숨긴 테스트, 정답 패치 없음 | 없음 | Ultra 에 없음 · 2차 agentic 용, MOPD1 뒤 (`study/mimo_code_harbor.md`, `RL_PLAN.md` 결정 40) |

기존 원천의 채점 보강 (같은 날 실측): Science-v1 은 ns_tools 90,566 (sandbox) + equivalence judge 60,078 행으로 **전부 judge 가 필요**하다 (물리 80.5%).
ReasoningGym-v1 은 104개 과제 15,000행이고 Ultra 2,089행을 모두 포함한다. Math-v2 는 math_with_judge 3,865 + ns_tools 3,867 행이다.

## 2. 준비된 alpha 블렌드 (2026-08-13)

Ultra RL 블렌드는 **이미 NeMo Gym 실행 형식**(행별 `agent_ref` 라우팅)이고, 레시피 yaml 7종도 트리에 있다
(`examples/nemo_gym/nemotron-3-ultra/`). 수행한 준비:

| 산출물 | 경로 (`/home/work/Datasets/LL_datasets/posttraining/RL/alpha_blends/`) | 내용 |
|---|---|---|
| `ultra_restored/*.jsonl` (7종) | 마스킹 수학 행 복원본 | `fill_placeholders.py`로 rlvr1/rlvr2/mopd 각 6,181행 복원 (DAPO/Skywork 소스) |
| `rlvr1_alpha.jsonl` | 99,113행 | 복원본 + **identity 689행(0.70%)** 주입, 시드 20260813 |
| `rlvr2_alpha.jsonl` | 99,810행 | 복원본 + identity 694행(0.70%), 시드 20260814 |
| `rlvr1_alpha_judgefree.jsonl` (2026-10-07) | 71,730행 | 첫 RLVR 런용 (결정 D1). `rlvr1_alpha` 에서 GenRM·LLM judge·안전 judge·sandbox·nvarc 환경 제외 — `tools/filter_rl_blend.py --preset judge_free`, 통계 `.stats.json`, D1 구조 게이트 OK. identity 행은 GenRM 채점이라 빠진다 |

- 도구: `tools/inject_identity_blend.py`(비율 0.3~1.0% 강제, 시드 고정), `tools/verify_rl_blend.py`(전행 JSON/키/잔여 마스킹 검사 + agent 분포) — 두 블렌드 모두 **구조 검증 통과** (`GATES.md` D1)
- identity 데이터 생성 정본은 Pai `examples/alpha/sdg/identity/README.md` (identity_card 단일 진실 원천).

## 3. 주의

- identity RL 은 **SFT identity 주입 이후에만** 보상 신호가 생긴다 (콜드 정책은 alpha-banana 를 모름).
- `Nemotron-RLHF-GenRM-v1`·`Safety-v1` 은 RL 프롬프트 뱅크가 아니라 RM 학습용이다.
- **(2026-12-10 사용자 결정, `RL_PLAN.md` 결정 103: 연구용이라 라이선스와 무관하게 학습에 쓴다.)** `Nemotron-RL-ARC-AGI-v1` 은 라이선스 `pending-legal-review` — 블렌드 내 nvarc 행(각 ~2%) 사용 전 법무 확인 필요.

## 4. 미결 (후속 단계로 이관)

- Gym venv 프리페치 (`examples/nemo_gym/prefetch_venvs.py`, 첫 Gym 실행 노드에서)
- Math-v2 복원 → 1차 Code·Math teacher 의 P0-2 로 옮김 (§5.6)
- SWE 196k vs alpha 128k 컨텍스트 상한 결정 (`RL_PLAN.md` §4)
- litmus-bench 모니터링 연결 (활용법 조사 포함)

## 5. 1차 teacher 블렌드안 (2026-10-08, 일부 결정 — `RL_PLAN.md` 결정 18)

teacher 3종(General = chat·IF · STEM · Code·Math)의 블렌드 제안이다. 풀 수치는 Ultra·Super·Nano 블렌드와 §1.3 원천을
프롬프트 해시로 색인해 쟀다 (마스킹 행 제외). alpha 수치는 v1(128K)·E1(64K) 런과 Pai 벤치에서 왔다 (`RLVR_READINESS.md` §5).

### 5.0 결정 현황

| 항목 | 결정 | 일자 |
|---|---|---|
| 시작 ckpt | **agentic 최종 iter2862** — 게이트 P0-1 진행 (`$NRL_ROOT/gates/agentic_iter2862/`) | 사용자 2026-10-08 |
| judge | **Gemma-4-31B-it** (Apache-2.0, bf16 62.6 GB, vLLM 0.25.1 이 `Gemma4ForConditionalGeneration` 지원). 모든 judge 역할에 쓰고, 역할별 적합성은 P0-4 에서 잰다 | 사용자 2026-10-08 |
| P0 | **승인** — 내려받기(수학 복원 원본 · Gemma) · GPU 사전 측정 | 사용자 2026-10-08 |
| 한국어 보강 | **하지 않는다** (시간 없음) | 사용자 2026-10-08 |
| Code·Math teacher 의 MOPD2 재사용 | **보류** — 학습 경향을 보고 정한다 (사용자는 agentic teacher 가 Code·Math 도 개선할 것으로 봄) | 사용자 2026-10-08 |
| 규모 | **B — Ultra teacher 와 같은 샘플 수** (General 640 · STEM 820 · Code·Math 600 스텝, 블렌드 1 에폭). 첫 제안 250 스텝은 작다는 지적 뒤 재제안 (§5.2) | 사용자 2026-10-08 |
| 도구 사용 warm-up teacher | **넣는다** — 1차 teacher 는 4종 (§5.8) | 사용자 2026-10-08 |
| 순서·lr·배치 | **도구 사용 warm-up → STEM → Code·Math → General**, Muon lr 1e-6 · warmup 10 · GBS 1,024 (검증된 RLVR 값) | 사용자 2026-10-08 |
| Code·Math 의 코드 | **B — 미루지 않는다**. 생성 상한 48K 로 능력을 다시 재고, 코드 능력 확인 + 점진적 커리큘럼으로 끌어올린다. **1차 최대 과제** (열린 과제, Code·Math 시작 전까지 해법을 찾는다) | 사용자 2026-10-08 |
| sandbox | **gpu06 `alpha-eval` (DinD)** 에 NeMo-Skills sandbox 를 띄워 ns_tools(python 도구)·Lean 을 쓴다. 구성은 §5.9 | 사용자 2026-10-08 |
| judge 배치 | **A — 롤아웃 노드를 롤아웃 6장 + judge 2장으로 나눈다** (`RL_PLAN.md` 결정 21). 본체 수정은 브랜치 `alpha/judge-split` (`2807ef2be`, 단위 테스트 PASS) — 2노드 스모크 뒤 병합한다. STEM 은 judge 를 포함한 §5.4 비율로 시작한다 | 사용자 2026-10-08 |

### 5.1 원칙

1. **데이터는 충분하고 계산이 모자란다.** 고유 프롬프트는 Ultra 블렌드 33만 행 중 10.2만, Ultra·Super·Nano 합 35.5만이다.
   teacher 1개는 권고 규모(§5.2 B)로도 4.1만~5.3만 프롬프트만 쓴다. 그래서 블렌드는 양이 아니라 **alpha 에게 맞는 난이도**로 고른다.
2. **Ultra 블렌드는 alpha 에게 너무 어렵다.** Ultra 블렌드의 code·math·mcqa·IF 행은 Ultra SFT 가 8회 중 1~7회 맞힌 문제만 담았다.
   alpha 의 보상 > 0 비율은 code_gen 0.7% · math 5.1% 다. 반면 IF 17.7% · mcqa 43.8% · reasoning_gym 41.9% 는 학습 가능한 수준이다.
   Code·Math 는 alpha 로 pass rate 를 먼저 재고 고른다 (P0). STEM·General 은 참조 정책 pass_rate 를 대리 지표로 쓴다.
3. **수학·코드의 실패는 지식보다 종료 실패다.** AIME 응답의 80% 이상이 32K 상한에 닿고, 끝난 응답은 평균 11~12K 다. code 는 64K 에서 88.5% 가 잘린다.
   그래서 Code·Math 는 짧은 상한에서 시작해 늘린다 (24K → 48K).
4. **teacher 블렌드는 자기 도메인만 담는다.** MOPD 에서 teacher 는 자기에게 라우팅된 agent 의 프롬프트에만 logprob 을 준다 (Ultra `mopd.yaml:796-826`).
   MOPD1 은 teacher 학습 프롬프트를 다시 써도 된다 — Ultra MOPD 행의 78.4% 가 앞 단계 프롬프트다. 홀드아웃은 teacher 별 검증셋 512개만 둔다.
5. **벤치 문항은 넣지 않는다.** `coding-competitive_coding/validation.jsonl` 322행은 LiveCodeBench v5 다. P0 에서 LCB·AIME·GPQA 문항과 대조한다.

### 5.2 규모와 시간 (추정)

근거 실측: 학습 3.07만 tok/s/노드 (128K/CP8), 시퀀스당 디코딩 41~65 tok/s, age 2 겹침, GBS 1,024 (64 × 16).
최대 길이가 줄면 CP 를 줄여 학습이 더 빨라질 수 있다 (R5: 64K 4.31만 vs 128K 3.34만 tok/s). 레시피 단계에서 R4 로 확인한다.

| teacher | 생성 상한 | 평균 생성 (근거) | 스텝 시간 (추정) | 하루 프롬프트 |
|---|---|---|---|---|
| STEM | 32K | 7~10K (mcqa 7.5K, GPQA 18.8K) | 6~9분 | 1.0만~1.5만 |
| Code·Math | 24K → 48K | 15~24K (상한 근처) | 9~11분 → 13~16분 | 0.6만~1.0만 |
| General | 16K | 4~5K (IF 3.9K, 구조화 출력 2.3K) | 5~7분 + judge | 1.3만~1.8만 |
| 도구 사용 (§5.8) | 8K | 0.2~1.5K (프롬프트 5~17K 토큰) | 4~5분 | 1.8만~2.3만 |

규모안 (2026-10-08 재제안). 첫 제안 250 스텝은 teacher 3종을 약 1주에 넣으려고 시간 예산에서 역산한 값이다. 데이터나 학습 곡선에서 나온 값이 아니다.

| 안 | teacher 당 스텝 | teacher 당 샘플 | teacher 3종 기간 | 근거 |
|---|---|---|---|---|
| A 첫 제안 | 250~300 | 26만~31만 | 4.1~5.6일 | 시간 예산 역산. Ultra teacher 샘플 수의 30~55% |
| **B 권고** | General 640 · STEM 820 · Code·Math 600 | 61만~84만 | **9.9~13.5일** | Ultra teacher 와 같은 샘플 수 — IFBench 55.4만 + RLHF 10.4만 (General 에 해당) · Reasoning 83.8만 (5,236 × 10 에폭) |
| C 가용 풀 전체 1 에폭 | General 2,590 · STEM 2,870 · Code·Math 1,090 | 110만~290만 | 약 29~41일 | 비권고 — 풀의 상당수가 alpha 에게 너무 쉽거나 어렵고, 같은 원천이 겹친다 |

- B 는 블렌드 크기를 스텝 수에 맞춰 1 에폭으로 만든다: General 41,000 · STEM 52,500 프롬프트. Code·Math 는 P0-3 이 고른 풀을 1~2 에폭 돈다.
- 100 스텝마다 HF 반출과 검증 보상을 보고, 평탄해지면 일찍 멈춘다. 스텝 시간은 첫 teacher 의 20 스텝 실측으로 다시 계산한다.
- P0 (0.5~1일) 와 운영 여유 (+20~30%) 는 따로 더한다. Ultra 형태 전체 일정은 42~44일이었다.

### 5.3 General (chat·IF) — 비율 (프롬프트 수는 §5.2 규모안을 따른다)

| 구성 | agent (채점) | 비중 | 풀 (고유) | 근거 |
|---|---|---|---|---|
| 지시 따르기 | instruction_following (IFEval 검사기) | 35% | 46,391 이상 (§1.3 + Super·Nano) | alpha 보상 > 0 17.7%, 잘림 1.4% |
| 구조화 출력·형식 | structured_outputs v1 · v3 (Ultra pass_rate > 0 만) · citation · freeform (스키마·정규식) | 15% | 9,983 · 3,369 · 1,601 · 1,025 | v1 보상 > 0 37.5%. v3 는 Ultra 도 69% 를 못 풀었다 |
| 대화 품질 (다국어·한국어) | genrm · genrm_reasoning_off (GenRM 쌍대 비교) | 25% | 63,867 · 28,402 | Ultra rlhf teacher. 한국어 프롬프트는 3~10% |
| 복합·다중턴 IF | multichallenge · inverse_if (LLM judge) | 10% | 1,758 · 936 | Ultra ifbench teacher |
| 환각 억제 | abstention (LLM judge) | 8% | 2,502 | 〃 (Ultra 는 43%) |
| 안전 | jailbreak 4종 · jailbreak_detection · over_refusal (safety judge) | 6% | 1,118 · 4,365 · 561 | |
| identity | genrm + alpha principle | 1% | 16,510 | 상한 0.3~1.0% (§3) |

- **생성 길이 실측 (2026-11-06, General 시작점 SFT 2862 의 Pai IFEval 응답 4,328개 = 541 × 8, 서빙 상한 40,960 · 생성 상한 32,768)**: 평균 3,126 · 중앙 1,164 · p90 4,795 · p95 14,937 토큰. 구간별 ≤8K 4,040 (93.3%) · 8~16K 77 (1.8%) · 16~32K 27 (0.6%) · 상한 도달 184 (4.3%). 상한 도달 184개는 91% 가 끝 2만 자 zlib 압축률 < 0.1 인 반복 루프이고 사고 닫힘 33% 다 — 길이 분포가 짧은 응답과 상한까지 가는 폭주로 갈린다. 16K 상한이 자르는 4.9% 중 폭주가 아닌 응답은 약 0.6% 다. RL Code·Math 1단계 282 도 같은 모양 (>16K 5.1%). 측정 `ifeval_len.py` · `ifeval_tail.py` (세션 tmp). LogicKor · SimpleQA 표본은 앞 400~500 자만 저장돼 길이를 잴 수 없다.

**최종 `teacher_general_v1.jsonl` (2026-11-06, 결정 50~53 — §5.3 비율에서 GenRM 만 8%, 남는 몫은 IF · 구조화 · 안전에 35:15:6, inverse_if answer_score 형식 행 제외, 사전 측정 없음)** — 40,960행 (= 640 step × 64) + 검증 464 (GenRM · identity 제외 — 검증은 응답 2개라 genrm_compare 가 끝나지 않는다), 구조 게이트 OK, 렌더 프롬프트 최대 28,483 토큰, 검사기 ERROR 0. 생성 `tools/build_general_blend.py` (seed 20261106).

| 그룹 | 학습 행 | 비중 | 목표 | 고유 풀 (필터 뒤) |
|---|---:|---:|---:|---:|
| IF | 20,413 | 49.8% | 35% → 남는 몫 받음 | 28,302 |
| 구조화 출력 (v1 · v3 · citation · freeform) | 8,750 | 21.4% | 15% → 남는 몫 받음 | 14,649 |
| GenRM 대화 (+ reasoning off) | 3,277 | 8.0% | 8% (결정 51, 원래 25%) | 92,549 |
| multichallenge · inverse_if | 2,448 | 6.0% | 10% | 2,478 (inverse_if 757 — 결정 53) |
| abstention | 2,166 | 5.3% | 8% | 2,193 |
| 안전 (jailbreak 5종 · over_refusal) | 3,498 | 8.5% | 6% → 남는 몫 받음 | 5,733 |
| identity | 408 | 1.0% | 1% | 16,510 |

- 모자란 두 그룹과 GenRM 을 줄인 몫(결정 51)은 반복하지 않고 IF · 구조화 · 안전에 §5.3 비율 35:15:6 으로 나눴다 (결정 52 — 전부 IF 로 보내면 58.3%). 필터: 참조 pass_rate (0,1) — 원천에 1 인 행은 없어 참조 SFT 가 못 푼 행만 빠진다 (abstention 957 · IF 8,037 · 구조화 8,859 고유) · abstention 원본 데이터셋의 블렌드 밖 648행 추가 (pass_rate 0 으로 뺀 과제가 원본 사본으로 되살아나지 않게 막음) · 벤치 대조 IFEval 10행 제외 · 프롬프트 상한 GenRM 16,384 (GenRM 창 49,152) 173행 · LLM judge 28,672 (Gemma 창 65,536) 14행 제외 — 원래 최대 144,317 토큰 행이 학습 창 128K 를 넘었다.
- Multichallenge-v1 · InverseIFEval-v1 원본은 agent 가 turing_vif (다른 채점 서버) 라 넣지 않았다. calendar · IPI 는 뺐다 (§5.3).
- GenRM 행의 principle (프롬프트별 평가 기준): Ultra 원천 100% · Super 26~35% 가 갖는다 — 49B GenRM 에 마지막 user 메시지 뒤에 붙여 넘긴다 (결정 49 플러그인; GenRM chat template 이 system 메시지를 버린다).

judge 없이 되는 부분은 50% 다. chat 품질 신호는 judge 없이는 없다. calendar 는 모든 런에서 보상 0 이라 원인을 찾을 때까지 뺀다.
도구 계열(tau·swe_pivot·toolcall_schema·IPI·workplace)은 2차 agentic 으로 넘긴다.

### 5.4 STEM — 비율

| 구성 | agent (채점) | 비중 | 풀 (고유) | 근거 |
|---|---|---|---|---|
| 과학·지식 객관식 | mcqa (정답 문자) | 55% | stem_mcqa 37,742 + knowledge-mcqa 129,781 (Qwen3-30B-A3B (0,1)) | alpha 보상 > 0 43.8%, 잘림 4% |
| 과학·지식 주관식 | equivalence_llm_judge (LLM judge) — ExamQA · Science-v1 | 25% | 573,002 · 60,078 | Ultra reasoning teacher 는 이것 100% |
| 논리·퍼즐 | reasoning_gym (104개 과제 검사기) | 15% | 15,000 (+ Super 6,882, 겹침 미측정) | alpha 보상 > 0 41.9% |
| 화학 | rdkit_chemistry (수치 대조) | 5% | 1,167 | |

nvarc(ARC-AGI)는 라이선스 확인 전까지 뺀다. Science-v1 은 CC BY-SA 4.0 이다.
knowledge-mcqa 의 Qwen3-30B-A3B pass_rate 1.0 행(364,853)도 alpha 에게는 (0,1) 일 수 있다 — P0 표본으로 확인한다.

**최종 `teacher_stem_v1.jsonl` (2026-10-08 작성, 비율 승인 2026-10-10 사용자 — `RL_PLAN.md` 결정 24)** — 52,500행 (= 820 스텝 × 64) + 검증 666, D1 OK. **학습에는 `teacher_stem_v2.jsonl` 을 쓴다 (2026-10-10, 결정 25)**: 정답이 자기 `output_regex` 에서 잘리는 Science-v1 636행 (검증 6 · 스모크 `smoke_v3` 16)을 같은 agent · 분야 · 정답 형식의 결함 없는 행으로 바꿨다 — 아래 행 수 · 비율은 그대로다 (`tools/fix_stem_sci_regex.py`, `KNOWN_ISSUES.md` 2026-10-10). 위 표에 sandbox 결정(§5.9) 뒤
python 도구 과학을 넣고 주관식·객관식을 줄였다. 레시피 `teacher_stem_alpha.yaml` (`alpha/judge-split`, 결정 21)

| 구성 | agent (채점) | 학습 행 | 비중 | 원천 (참조 pass_rate) |
|---|---|---|---|---|
| 과학·지식 객관식 | mcqa | 26,613 | 50.7% | Ultra · Super · Nano · knowledge-mcqa — 모두 (0,1) |
| 과학·지식 주관식 | equivalence_llm_judge (Gemma) | 10,500 | 20.0% | Ultra reasoning 5,183 (0,1) · Science-v1 2,659 · ExamQA 학습 split 2,658 (둘 다 pass_rate 없음, 50:50 은 임의 배분) |
| 논리·퍼즐 | reasoning_gym | 7,875 | 15.0% | Ultra · Super (0,1) + ReasoningGym-v1 |
| python 도구 과학 | ns_tools (sandbox) → equivalence_llm_judge | 5,250 | 10.0% | Science-v1 (pass_rate 없음, 답의 97.3% 서술형) |
| 화학 | rdkit_chemistry (alpha 플러그인, 정수 일치) | 2,262 | 4.3% | Ultra (0,1) — 고유 1,131 × 2 |

- **Gym 0.6.0 에는 rdkit_chemistry 서버가 없다.** alpha 플러그인 `gym_plugins/resources_servers/rdkit_chemistry` 를 만들었다 (`KNOWN_ISSUES.md` 2026-10-08).
- Science-v1 python 도구 행의 `verifier_type` 은 equivalence_llm_judge 다 → 레시피가 `ns_tools.verifiers` 에 등록한다. 도구 설명의 시간 제한 120초에 맞춰 `exec_timeout_s 120` (Gym 기본 10초).
- 난이도 정보는 Ultra 몫에만 있다. pass_rate 가 없는 15,817행(30.1%)은 alpha 정답률을 모른다 — 첫 100 스텝의 agent 별 보상으로 본다.
- Science-v1 보상(주관식 2,659 + 도구 5,250 = 15.1%)은 긴 서술형 정답을 Gemma 가 판정한다 → P0-4 에 `sci_equivalence` 를 넣었다 (§5.6).
- 주관식 7,841행(Ultra·ExamQA)은 `output_regex` 가 없어 judge 가 최종 응답 전체를 정답과 비교한다 (Ultra 와 같다).

### 5.5 Code·Math — 비율 (32K 상한으로 시작한다 — 결정 30, 2026-10-14)

| 구성 | agent (채점) | 비중 | 풀 | 근거 |
|---|---|---|---|---|
| 경쟁 코딩 | code_gen (unit test, Gym CPU 실행) | 50% | OCR-25K 23,971 + Super 9,626 + Nano 10,688 (Nano SFT pass_rate 있음) | alpha 보상 > 0 0.7%, 64K 잘림 88.5% |
| 수학 | math_with_judge (math-verify, judge 끔) | 50% | Ultra 1,591 + 복원 대상 Nano 22,056 · Super 약 12.3K · Math-v2 3,984 (DAPO-17k·Skywork-OR1) | alpha 보상 > 0 5.1%, 64K 잘림 45% |

- **P0-3 스모크 (2026-10-08, iter2862, 생성 상한 24K, 측정 목록 앞 16문제 × 2회, temperature 1.0 · top_p 1.0)** — 본 측정 보류, 사용자 결정 대기:

  | 모드 | 수학 끝냄 | 수학 정답 | 코드 끝냄 | 코드 정답 | 끝낸 응답 평균 |
  |---|---|---|---|---|---|
  | 기본 | 5/16 | 4/16 | 1/16 | 0/16 | 수학 6.8K · 코드 7.5K 토큰 |
  | efficient 마커 | 10/16 | 6/16 | 0/16 | 0/16 | 수학 5.6K 토큰 |

  수학은 끝내면 대부분 맞힌다. 코드는 24K 안에 거의 끝내지 못한다 (이전 64K·128K 런도 잘림 88~90%, 보상 > 0 0.7%). 산출물 `$NRL_ROOT/p0_measure/smoke{,_eff}/`.
- **코드 48K 스모크 (2026-10-08, 사용자 지시 — 결정 20)**: 48문제 = Nano SFT 가 8번 중 7번 맞힌 32 + 참조 없음 16, 기본 모드 4회 · efficient 2회.

  | 모드 · 문제 | 끝냄 | 정답 | 신호 있는 문제 (1회 이상 정답) | 정답 응답 길이 중앙 |
  |---|---|---|---|---|
  | 기본 · Nano-easy 32 | 16% | 6.2% | 6/32 (모두 일부만 정답) | 11.1K |
  | 기본 · 참조 없음 16 | 31% | 4.7% | 2/16 | 16.7K |
  | efficient · Nano-easy 32 | 16% | 4.7% | 2/32 | 1.4K |
  | efficient · 참조 없음 16 | 34% | 3.1% | 1/16 | 8.5K |

  - 해석: 잘린 응답의 끝 2만 자에는 반복 루프가 없다 (107개 중 1개만 반복 비율 > 0.3). 끝나지 않는 탐색(과잉 사고)이다. 틀린 채 끝낸 응답(중앙 26K)이 정답(11K)보다 길다.
  - 비교: Nano 3 RL 은 최대 49K (`examples/nemo_gym/grpo_nanov3.yaml`)에서 이 문제들을 8번 중 7번 풀었다. alpha 는 같은 길이에서 6% 다.
  - efficient 모드는 코드에 효과가 없다. 산출물 `$NRL_ROOT/p0_measure/code48k{,_eff}/`.
- 선별: P0 에서 alpha 로 문제당 4회(32K 상한) 풀어 1~3회 맞힌 문제를 남기고, 0회 문제를 일부 더한다. 고유 10K 이상을 목표로 하고 2에폭을 넘기지 않는다.
  0/4 는 "4회 모두 잘림" 과 "끝냈지만 오답" 으로 나눠 본다 — 24K 중간 집계에서 0/4 의 62% 가 전자였다 (`RL_PLAN.md` 결정 30).
- **1단계 블렌드 (2026-10-14, 결정 32·33)**: `teacher_blends/teacher_codemath_s1_v1.jsonl` 9,028 행 (수학 4,514 · 코드 4,514, 1:1 섞음) + `_val.jsonl` 256. 생성 `tools/build_codemath_stage1_blend.py` (입력: P0-3 32K 측정 `$NRL_ROOT/p0_measure/p03_math32` 전체 · `p03_code32` 부분 4,909 롤아웃 + 측정 풀). 수학 = 1회 이상 맞힌 2,257 (1/4 1,137 · 2/4 551 · 3/4 334 · 4/4 235) + 0/4-모두-잘림 2,257 무작위(원천 비율 유지); 코드 = 맞힌 170 + Nano tier-1 참조 pass_rate 순 4,344 (하한 0.25). 통계 `.stats.json`, 프롬프트 길이 `.prompt_len.json` (최대 4,448). 2 에폭 = 18,056 draw.
- 길이: **32K 상한으로 시작한다 (사용자 결정 2026-10-14, 결정 30)**. 24K 는 수학 롤아웃의 71% 가 잘려 능력보다 상한이 먼저 막았다 (정답 길이 중앙 2.7K · p90 17.9K, 끝냈지만 오답 p90 21.2K). 48K 로 올리는 조건은 측정 결과로 다시 정한다. effort 마커 행은 Ultra 비율(약 3.5%)을 유지한다.
- ns_tools(python sandbox)·lean(Lean sandbox)은 2차 agentic(도구) teacher 로 넘긴다.
- 사전 측정에서 (0,1) 수학 문제가 5K 미만이면 더 쉬운 수학 원천(MATH 계열)을 추가하자고 요청한다.

- **2단계 롤백 블렌드 (2026-10-23, 결정 42)**: `teacher_blends/teacher_codemath_s2r_v1.jsonl` 14,586 행 (고유 14,013; 코드 1~2/16 중복 행 573 은 3단계 블렌드의 G=32 효과 그대로) · 수학 8,105 (55.6%) · 코드 6,481 (44.4%). 생성기 `tools/build_codemath_rollback_blend.py` (seed 20261023, 3단계 블렌드 53,418 행 + s5 롤아웃 기록 20,489 프롬프트 입력). 원칙은 2단계와 같다 — **현재 정책이 맞히기도 틀리기도 하는 문제만** 넣어 DAPO 없이도 폐기 없이 그룹 대부분에 학습 신호가 있게 한다 (2단계 실측 그룹의 87%). ① s5 기록에서 마지막 방문이 1~15/16 이었던 프롬프트 8,788 행 (출처: 2단계 기록 3,532 · P0-4 1,360 · 예비 3,896) ② s5 가 아직 안 본 2단계 기록 프롬프트 5,798 행 (2단계 학습 때 1~15/16). 제외: s5 에서 0/16 11,298 · 16/16 825 · s5 가 안 본 예비 18,086 · P0-4 0/8·8/8 미방문 8,623 (신호 증거 없음) · 검증셋 256 (겹침 0). 데이터셋별: nano_v3_sft_profiled_skywork_no_omni 3,850 · nano_v3_sft_profiled_dapo17k 2,482 · nano_v3_sft_profiled_comp_coding_50tests 2,148 · taco 1,506 · open-r1/codeforces 857 · code_contests 841 · super_v3_lcsft_step1000_skyworks 817 · ultra_sft_step3200_comp_coding 576 · super_v3_lcsft_step1000_comp_coding 517 · super_v3_lcsft_step1000_skyworks_no_omni 505 · super_v3_lcsft_step1000_dapo17k 266 · None 185 · apps 36. 행에 `rollback_source`(s5_mixed · s2_unvisited) 와 3단계 필드(`stage3_source` · `stage3_last_correct`)를 남겼다. 한계: ① 의 라벨은 s5 중간 정책(48K, step 1~65)에서 잰 것이라 시작점 `hf_step_00175` 에서는 일부가 0/16·16/16 일 수 있다 — 첫 5 step 의 mixed 그룹 비율로 확인한다 (2단계 87% 기준). 1 에폭 = 227 step (64 프롬프트). D1 OK.

- **코드 2배 중복 중단 (2026-10-23, 결정 43)**: 코드 하위 구간을 두 번 넣어 실질 그룹 크기 32 를 만들던 방식(2단계 1,609 · 3단계 661 · 롤백 573 행)은 이후 블렌드부터 쓰지 않는다. 생성기 기본값 중복 없음. 진행 중 런의 블렌드는 바꾸지 않는다.

### 5.6 착수 전 작업 (P0)과 순서

| # | 작업 | 자원 | 비고 |
|---|---|---|---|
| P0-1 | 시작 ckpt 확정 + 게이트 M1·M2·M3 → R1 | 1노드 반나절 | **완료 (2026-10-08)**: iter2862 M1 14,181/14,181 · M2 cos ≥ 0.99980 · M3 1.0228 · M4 cos ≥ 0.99995 · R1 0.0014/0.0013/0.0013 — 모두 PASS (`GATES.md`) |
| P0-2 | 데이터 변환: 수학 마스킹 복원 (HF 내려받기) · 신규 셋 `agent_ref` 부여 · 벤치 대조 · D1 구조 게이트 | CPU | **Code·Math 완료 (2026-10-08)**: 복원 `alpha_blends/{nano,super,math_v2}_restored/` (남은 마스킹 0). 후보 풀 `alpha_blends/teacher_pool/` — 코드 23,971 · 수학 29,406 문제 (원천 99,876 · 59,844 행에서 중복 제거, 벤치 오염 19 · 답 충돌 40 제외), 측정 목록 각 12,000, 6개 파일 D1 통과. 도구 `tools/teacher_pool_{index,build}.py`. 대조한 벤치 AIME25 · HMMT Feb25 · GPQA-D · MMLU-Pro · LCB v5, 못 한 벤치 MATH-500 · AIME24 · HMMT Nov25 · LCB v6 이후 (로컬에 없음). **도구 블렌드 완료**: `teacher_blends/teacher_tool_v1.jsonl` 25,600 + 검증 512 (`tools/build_tool_blend.py`). **STEM·General 의 judge 불필요 부분 완료 (2026-10-08)**: `teacher_stem_judgefree_v1.jsonl` 36,750 (객관식 26,613 · 퍼즐 7,875 · rdkit 2,262 = 고유 1,131 × 2) · `teacher_general_judgefree_v1.jsonl` 20,500 (지시 따르기 14,350 · SO v1 2,768 · SO v3 1,845 · citation 922 · freeform 615) · 각 검증 512 · D1 OK · 오염 제외 STEM 1 · General 4 (IFEval 3 포함). Science-v1 python 도구 행 중 math-verify 채점 가능한 답은 1,409 개뿐이다 (90,566 중 서술형 88,280) — `teacher_stem_scitir_candidates_v1.jsonl`. knowledge-mcqa 변환 코드는 있고 Qwen (0,1) 247,287 문제가 확장 풀로 남았다. 도구 스크립트는 scratchpad (리포 반영은 최종 블렌드 때). **STEM judge 부분 완료 (2026-10-08)**: `teacher_stem_judge_v1.jsonl` 15,750 (주관식 10,500 · python 도구 과학 5,250) + 검증 154, 최종 후보 `teacher_stem_v1.jsonl` 52,500 + 검증 666, 스모크 `teacher_stem_smoke_v2.jsonl` 256 (§5.4) — 스크립트 scratchpad `build_stem_judge.py`·`assemble_stem.py`. 남은 것: General judge 부분 (50%), effort 마커 재삽입 (약 3.5%), 코드 테스트 수 상한 (p90 106개), General 레시피에 SO v3 · citation · freeform 서버 추가 |
| P0-3 | Code·Math alpha 사전 측정 (Gym `nemo-gym-reward-profiling` 경로, 후보 약 2.4만 × 4회) | GPU 16장 반나절~1일 | 후보는 Nano pass_rate 로 먼저 줄인다. **기동 예약 (사용자 승인 2026-10-13)**: `runs/p03_orchestrate.sh` 가 STEM `main2r3` 종료 뒤 자동 실행 — 수학 `teacher_pool/math_measure.jsonl` 12,000 × 4 @24K, 코드 `code_measure.jsonl` 12,000 × 4 @48K (결정 20), iter2862, fleet 16 (max_len 57,344 — 렌더 프롬프트 최대 코드 4,448 · 수학 1,484 토큰), 10-08 스모크와 같은 `run_measure.sh`. 결과 `$NRL_ROOT/p0_measure/p03_{math,code}/` |
| P0-4 | judge 검증 (Gemma 62.6 GB 내려받기 완료, `/home/work/vidsearch/models/gemma-4-31B-it`): Gemma-4-31B-it (사용자 결정) 를 롤아웃 노드 GPU 2장에 올리고 역할별로 잰다 — GenRM-v1 정답 쌍 일치율 · Safety-v1 일치율 · equivalence 판정 · 처리량 | GPU 2장 몇 시간 | Ultra 의 GenRM 은 235B(롤아웃 노드 8장 전부)·550B(불가)라 쓸 수 없다. 안전 판정이 기준에 못 미치면 safety 4B 를 따로 내려받는다. **2026-10-08 보강**: STEM 채점 경로 두 개를 더 잰다 — `sci_equivalence` (Science-v1 서술형 정답 200 쌍: 정답 그대로 · 같은 하위 주제의 다른 정답, 기준 양성 수용·음성 거부 ≥ 0.95) · `math_judge` (math_with_judge 프롬프트, 두 순서) **STEM 경로 완료 (2026-10-10, sub1 TP2)**: sci_equivalence 양성 100/100 수용 · 음성 100/100 거부, ExamQA · Ultra reasoning 각 양성 50/50 · 음성 50/50, math_judge 정답 그대로 99/100 · 문장 속 정답 98/100 · 다른 정답 0/100 · 하나 차이 0/50 (생산 보상 기준), 판정 파싱 실패 equivalence 0/400 · math 22/700 (3.1%, 전부 출력 상한 2,048 도달), 처리량 동시 64 → 58.7 req/s · 동시 256 → 80.4 req/s (출력 3,612 tok/s, prefix 캐시 97% 라 상한값). STEM 은 스텝당 judge 약 300회라 몇 초다. **남은 것**: GenRM-v1 · Safety-v1 (General 블렌드가 judge 불필요라 지금은 막지 않는다) · math judge 는 Code·Math 전에 `max_output_tokens` 상향 또는 프롬프트 조정 (Gemma 가 판정 전에 문제를 풀어 300~850 토큰, 순서 1 에서 "[[A=B]] is false … [[A!=B]]" 를 첫 라벨로 읽은 경우 15/150 — 순서 2 가 막아 생산 보상은 0). **데이터 결함 발견**: Science-v1 636행의 정답이 자기 `output_regex` 에서 잘린다 (처음 집계 662 중 26행은 결함 아님) → v2 교체 + 레시피 재판정 켬 (결정 25, `KNOWN_ISSUES.md` 2026-10-10). 도구 `tools/measure_judge_p04.py` (`ef35d5578`, 생산 Gym judge 코드를 그대로 호출), 산출물 `$NRL_ROOT/gates/p04_judge/` |
| P0-5 | calendar 보상 0 원인 | CPU | **완료 (2026-10-08)**: 모델 능력·어려운 표본이다. 채점기는 정상 — 솔버로 만든 정답 836/836 이 보상 1. 직전 달력 복사로 통과하는 행 111/910 (12.2%), 지금까지 본 calendar 프롬프트는 4개뿐. P0-3 에 후보 1~2K 를 넣고 0 < 정답률 < 1 인 행이 10% 이상이면 General 에 1~2% 로 넣는다 |

순서: P0 → STEM → Code·Math → General. STEM 은 보상 신호가 건강해 teacher 파이프라인을 먼저 검증한다.
도구 사용 teacher (§5.8, 결정 대기) 는 judge·사전 측정이 필요 없어 어느 자리에도 넣을 수 있다.
Code·Math 는 P0-3 결과가 필요하다. General 은 judge 가 가장 많이 필요하다.

### 5.7 MOPD1 라우팅 (예정, MOPD1 설계 때 확정)

| teacher | agent |
|---|---|
| General | IF · structured_outputs v1·v3 · citation · freeform · calendar · multichallenge · inverse_if · abstention · genrm 2종 · jailbreak 계열 · identity · 매핑 없는 agent |
| STEM | mcqa · equivalence_llm_judge · reasoning_gym · rdkit_chemistry |
| Code·Math | code_gen · math_with_judge |
| 도구 사용 (§5.8) | tau · swe_pivot · toolcall_schema · workplace — warm-up teacher, 만들지 않으면 SFT ckpt |

### 5.8 도구 사용 warm-up teacher (사용자 결정 2026-10-08 — 넣는다)

MOPD1 이 세 도메인만 증류하면, 2차 agentic teacher 의 출발점인 MOPD1 에서 도구 사용 능력이 약해질 수 있다.
권고는 1차에 네 번째 teacher 로 넣는 것이다.

| 항목 | 내용 |
|---|---|
| 환경 | judge 가 필요 없는 단일 스텝 도구 호출 — tau 피벗 · swe_pivot · toolcall_schema · workplace_assistant. G3·E1 에서 검증한 경로다 |
| 풀 (고유) | tau 99,105 · toolcall_schema 8,917 · swe_pivot 3,752 (+ SWE-Pivot-v1 50,661) · workplace 1,047 · Function-Calling-Pivot 9,620 |
| alpha 신호 | 보상 > 0: tau 37.2% · swe_pivot 34.9% · toolcall_schema 45.2% (v1) — 학습 가능한 수준이다 |
| 비용 | 생성은 짧다 (145~374 토큰). 학습 시간은 긴 프롬프트가 정한다 (샘플당 tau 5.3K · swe_pivot 17.3K 토큰). 스텝 4~5분, 400 스텝 1.1~1.4일 (추정) |
| MOPD1 에서 | 도구 프롬프트를 MOPD1 에 넣고 이 teacher 에 라우팅한다. 망각을 막고, 단일 스텝 도구 호출을 올린 상태로 2차 agentic teacher 를 시작한다 |
| 대안 (비용 0) | teacher 를 만들지 않고 MOPD1 의 도구 프롬프트를 SFT ckpt 에 라우팅한다. 망각은 막지만 개선은 없다 |
| 근거 | Ultra 도 Student-RLVR 블렌드의 38% 가 단일 스텝 도구 호출이고, MOPD 에서 도구 프롬프트를 general teacher 에 라우팅했다. 원래 계획의 PivotRL (agentic SFT 직후) 과 같은 역할이다 |

### 5.9 sandbox — gpu06 `alpha-eval` (사용자 결정 2026-10-08, **구성 완료 2026-10-08**)

**가동 중**: 컨테이너 `alpha-nemo-skills-sandbox` (이미지 `alpha-nemo-skills-sandbox:da85a88`, 작업 프로세스 32, `NEMO_SKILLS_SANDBOX_BLOCK_NETWORK=1`, `--restart unless-stopped`) ·
main1 터널 `$NRL_ROOT/sandbox/tunnel.sh` (끊기면 다시 연다, 로그 `tunnel.log`) → `10.0.37.4:6000`. 측정: Python p50 0.14 s · 동시 32 에서 초당 117건 (main1·sub1 동일) ·
Lean 4 맞는 증명 통과·틀린 증명 실패. 빌드 함정은 `KNOWN_ISSUES.md` 2026-10-08 sandbox 항목.

Backend.AI 노드(main1·sub1)는 docker 를 못 띄운다. Pai 가 SWE-bench·Terminal-Bench 에 쓰는 외부 docker 호스트 gpu06 의 DinD 컨테이너
`alpha-eval` 을 sandbox 로 쓴다. 접속·복구 정본은 Pai `examples/alpha/docs/EVAL_DOCKER_NODE.md` 다.

| 항목 | 내용 |
|---|---|
| 상태 (2026-10-08 확인) | ssh 2홉 접속 정상 · dockerd 29.1.3 overlayfs · `/var/lib/docker` 여유 4.1 TB · 64코어 · 가용 RAM 441 GB · 공용 서버 |
| 띄울 것 | NeMo-Skills sandbox 이미지 — Gym `ns_tools` 요구 커밋 `da85a881` 의 `dockerfiles/Dockerfile.sandbox` (Python·pypy·Lean 4 v4.12 + Mathlib). 공개 이미지가 없어 빌드한다 |
| 연결 | gpu06 앞단 방화벽은 선별 포트만 연다. main1 에서 `ssh -L 0.0.0.0:6000:localhost:6000 alpha-eval` 로 터널을 열고, Gym 서버에 `NEMO_SKILLS_SANDBOX_HOST=10.0.37.4`·`PORT=6000` 을 넘긴다 |
| 쓰는 환경 | ns_tools (python 도구 수학: Ultra 1,569 + Math-v2 3,867, 과학: Science-v1 90,566) · math_formal_lean (Ultra·Super 2,288) |
| 검증 | 터널 너머 실행 지연·동시 처리량 · ns_tools·Lean 각 소량을 P0-3 사전 측정에 넣어 끝까지 돌린다 |
| 미정 | code_gen 은 지금도 sandbox 없이 Gym CPU 에서 모델 코드를 실행한다 (H4). sandbox 로 옮길지는 따로 본다 |

ns_tools·Lean 이 들어오면 블렌드 비율을 다시 낸다 (Code·Math 에 python 도구 수학·Lean, STEM 에 과학 python 도구 문제). 사용자 승인 뒤 반영한다.

## 6. agentic teacher 다섯 준비 상태 실사 (2026-11-11, `RL_PLAN.md` 결정 59)

CPU · 읽기 전용 실사. 원천 루트 `/home/work/Datasets/LL_datasets/posttraining/RL/` (이하 `RL/`), Gym v0.6.0 `3045a7933`. 행 수는 파일을 직접 센 값이다.

| teacher | 로컬 데이터 (실측 행) | 방식 | 채점 · judge | Gym 서버 | 판정 벤치 | 막힌 곳 |
|---|---|---|---|---|---|---|
| terminal-use | RL 형식 0행 — `Terminal-Pivot-v1` 로컬에 없음, 공개 블렌드에 `terminus_judge_*` · `terminal_multi_harness_*` 행 0. SFT 궤적 `SFT/alpha-SFT-Terminal-NTC-v1/ntc_v1.jsonl` 365,705 | 피벗 (행을 만들어야 함) | `terminus_judge` = 문자열 유사도 + LLM judge · `terminal_multi_harness` 는 judge 없음 (Terminus 형식 미지원) | 있음 (데이터는 example 뿐) | TB-2.1 | HF 내려받기 또는 SFT 궤적에서 피벗 추출 + 프로파일링 |
| conversational tool-use | `RL/…Conversational-Tool-Use-Pivot-v1/train.jsonl` 96,968 (궤적 64,534, pass_rate (0,1) 94,503 · 0 2,465 · 1 0) · `…Function-Calling-Pivot-v1` 9,620 | 피벗 단일 스텝 | 인자 비교, judge 불필요 | `single_step_tool_use_with_argument_comparison` 있음 · 다중 턴 `conversational_tool_use_simulation` (사용자 · 도구 시뮬레이터 + judge) 도 있으나 과제 데이터는 example 뿐 | τ³ (Gemini 필요) | 도구 teacher 400 이 tau 피벗 14,262 · toolcall_schema 7,680 행을 이미 씀. 다중 턴 환경은 과제 데이터 없음 |
| SWE | 피벗 `RL/…SWE-Pivot-v1/train.jsonl` 50,661 (궤적 3,219, 전 행 `expected_action` + pass_rate, harness codex 18,999 · opencode 16,585 · codeact 15,077) · E2E Ultra `swe.jsonl` 7,816 (SWE-rebench-V2 7,610 · SWE-Gym 206) · Super `swe2.jsonl` 1,444 · 원본 `RL/SWE-Gym` 2,438 · `RL/SWE-rebench-V2` 32,079 | 피벗 · E2E 둘 다 | 피벗 인자 비교 (judge 불필요) · E2E 컨테이너 테스트 | `swe_pivot` 설정 · `swe_agents` 있음 | SWE-V | E2E 는 컨테이너 실행 수단 (`study/mimo_code_harbor.md` §6.1). 피벗은 지금 가능 — 도구 teacher 가 쓴 것은 3,658 행 |
| Search | RL 형식 0행. SFT 궤적 `SFT/Nemotron-SFT-Agentic-v2/splits/search_train.jsonl` 5,668 (+ held-out 300) · Pai `sdg/search/out/export/search_ko_v1.jsonl` 3,992 · `research_ko_v1.jsonl` 1,071 | 피벗 (행을 만들어야 함) 또는 E2E 검색 | `search_pivot` 인자 비교 · E2E `tavily_search` · `browsecomp_advanced_harness` 는 Tavily 키 + LLM judge | 있음 (데이터는 example 뿐) | 표준 벤치 없음 — 자체 게이트 `eval_sft/search_agent_eval.py` (held-out 300) 뿐 | 데이터 0행 + 판정 벤치 없음 |
| Safety | `RL/Nemotron-RL-Safety-v1` 89,068 은 `agent_ref` 없는 선호 데이터 · `…Indirect-Prompt-Injection-v1` 1,272 · jailbreak 4종 Ultra 블렌드당 2,861 · Super jailbreak_detection 4,649 · over_refusal 561 | 단일 턴 (jailbreak) · 다중 턴 도구 (주입) | jailbreak · over_refusal 은 LLM judge · 주입은 궤적 분석 (judge 불필요) | 셋 다 있음 | Pai 스위트에 없음 | General teacher 640 이 safety 풀 5,733 중 3,498 행을 이미 씀 — 새 데이터는 주입 1,272 행뿐. 판정 벤치 없음 |

- **SWE 피벗 풀 정정 (2026-11-12, CPU 전수 검사)**: `SWE-Pivot-v1` 50,661 행의 고유 피벗(입력 해시)은 **3,978 개** (궤적 3,219 · 인스턴스 2,484 · 저장소 소유자 19) — 같은 피벗이 2~26 회 (평균 12.7) 반복되고 반복마다 `pass_rate` (8회 프로파일링, 0.125~0.875) 만 다르다. Super `swe1.jsonl` 은 같은 50,661 행에 유효한 agent 이름. Ultra `rlvr1` · `rlvr2` (각 13,898 행 · 고유 2,518) · `mopd` (13,132 · 고유 3,538) 의 SWE 피벗은 전부 이 3,978 의 부분집합이다. **도구 teacher 400 이 이 중 3,658 (학습) + 73 (검증) 을 이미 한 번 썼다 — 안 쓴 피벗은 247.** 도구 teacher 런의 swe_pivot 보상은 0.435 (step 1~50) → 0.538 (step 351~400). 검증기 설정은 `word_count_similarity_threshold: 0.0` 이라 문자열 인자는 항상 통과한다 — 보상은 도구 이름 · 인자 키 · 비문자열 값 일치다. harness 는 codex 18,999 · opencode 16,585 · codeact 15,077 행, SWE-bench Verified 저장소 소유자와 겹침 0. 렌더 프롬프트 토큰 (도구 블렌드 3,658 행 실측): p50 20,405 · p99 66,866 · 최대 98,568.
- **terminal 피벗 데이터 확보 · 전수 검사 (2026-11-13, CPU)**: HF `nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1` (revision `eaef2694`, CC-BY-4.0) 를 `RL/Nemotron-RL-Agentic-Terminal-Pivot-v1/atcb_terminal_pivot_release_final_v2.jsonl` 로 내려받았다. **31,111 행 전부 고유** (입력 해시 중복 0) · ATCB 과제 630 · 궤적 2,716 (과제당 최대 5, GLM-5.1 + Terminus-2 v2.0.0 on Harbor, 검증기 통과 궤적만) · 과제당 행 중앙 45. agent 는 전 행 `terminus_judge_string_only_simple_agent` — **LLM judge 없음**: Terminus-2 JSON 스키마 + `task_complete` 일치 + keystrokes 연결 문자열 유사도 ≥ 0.9 (행별 `threshold` 없음, Gym v0.6.0 설정 `terminus_judge_string_only.yaml` 존재). 기대 행동: 명령 수 중앙 3 · keystrokes 중앙 160 자 · `task_complete` 2,751 행 (8.8%) · 첫 턴 2,131 행. 렌더 프롬프트 토큰 (MOPD1 학생 토크나이저): p50 9,363 · p99 47,034 · 최대 111,442 · 131,072 초과 0 · 템플릿 실패 0. 겹침: TB-2.1 과제 이름 88 개와 0 · alpha SFT `ntc_v1.jsonl` 365,705 행의 과제 설명 (앞 120 자, 고유 334,479) 과 0. `pass_rate` 필드가 없다 — alpha 기준 프로파일링이 필요하다. `RL_DATA.md` §6 표의 "Terminal-Pivot-v1 로컬에 없음 · judge 필요" 는 이 줄로 대체한다.
- **terminal 피벗 표본 프로파일링 (2026-11-13 17:00~17:25, sub1 8장, MOPD1 학생 `hf_step_00120`, fp32 · PC 끔 · 생성 8,192 · temp 1.0)**: 표본 3,142 행 (과제 630 전부 · 궤적 위치 5분위마다 1행) × 8회 = 25,136 롤아웃, `terminus_judge_string_only` (임계 0.9). **평균 보상 0.068.** 프롬프트별: 0/8 85.5% · 1~7/8 13.0% (409) · 8/8 1.5%. 실패 사유: 유사도 미달 79.7% · 출력 JSON 파싱 실패 10.4% · `task_complete` 불일치 2.4% · 스키마 0.7%. 신호가 한쪽에 몰려 있다 — `task_complete` 행 평균 0.501 (1~7/8 비율 72.9%) 대 명령 행 keystrokes ≤ 80 자 0.073 · 81~200 자 0.009 · 201~500 자 0.002 · > 500 자 0.004; 궤적 위치 5분위 0.015 · 0.010 · 0.030 · 0.085 · 0.358. **1~7/8 인 409 행 중 226 (55%) 이 `task_complete` 행.** 유사도 분포 p50 0.24 · p75 0.46 · p90 0.77. 임계를 낮춰 같은 롤아웃을 다시 채점하면 1~7/8 비율 0.8 → 17.8% · 0.7 → 24.9% · 0.6 → 34.1% · 0.5 → 46.5% (평균 보상 0.081 · 0.104 · 0.139 · 0.194). 표본 눈검사: 0.7~0.9 구간 7쌍은 같은 의도의 변형 (`2>&1 \| tail` 추가 · `cd` 접두 · 파일 하나 차이), 0.5~0.7 구간 7쌍은 다른 행동이 섞임. 파싱 실패 2,622 건은 잘림이 아니라 (상한 도달 3건) JSON 중간에 무관한 토큰이 끼어든 것 (`"duration":ara <>`, `와의`) — TB-2.1 의 명령 추출 88.0% 와 같은 현상으로 보인다 (미검증). 생성 토큰 p50 586 · p99 4,110. 산출물 `$NRL_ROOT/p0_measure/term_pivot/` (`run_profile.sh` · `full/rollouts.jsonl`).
- **terminal 피벗 전수 프로파일링 (2026-11-13 17:30~20:33, sub1 8장, 같은 조건)**: 나머지 27,969 행 × 8 = 223,752 롤아웃 rc 0 → 표본과 합쳐 31,111 행 × 8 전부 (누락 0). 행별 요약 `$NRL_ROOT/p0_measure/term_pivot/term_profile_v1.json` (유사도 8개 · 스키마 · 완료 일치 · 과제 · 턴). 임계 0.9: 평균 0.070 · 1~7/8 4,158 행 (13.4%). **임계 0.7 (결정 62): 평균 0.105 · 0/8 22,869 · 1~7/8 7,703 (24.8%) · 8/8 539** — 1~7/8 의 구성은 작업 완료 선언 2,006 · 명령 5,697 (≤ 80 자 2,810 · 81~200 자 1,912 · 201~500 자 771 · > 500 자 204), 과제 630 중 619 에 걸쳐 있고 과제당 중앙 10 행. 임계 0.8 은 5,653 · 0.6 은 10,680. 실패 사유 (0.9 기준): 유사도 미달 80.2% · JSON 파싱 실패 10.2% · 완료 불일치 1.9% · 스키마 0.7%.
- **terminal 피벗 재채점 (2026-11-16 11:35~12:49, sub1 8장에 Gemma-4-31B-it × 4, 결정 65 · 66)**: 프로파일링 롤아웃 248,888 개를 alpha 플러그인 `alpha_terminus_judge` (완료 선언 양방향 · 완전 일치 빠른 통과 · judge rubrics_v4) 로 다시 채점 — rc 0, judge 호출 181,841, 저장 유사도와의 불일치 0, 예외 0 (`tools/rejudge_terminal_profile.py`, 산출물 `$NRL_ROOT/p0_measure/term_pivot/rejudge/rejudge.jsonl` · 행별 요약 `term_profile_judge_v1.json`). 제어 키 정답 903 행 제외 뒤 30,208 행 · 241,664 롤아웃: **평균 보상 0.159** (문자열 0.7 은 0.105). 사유: judge 다름 65.7% · 통과 15.9% · JSON 파싱 실패 10.2% · **조기 완료 선언 6.5%** · 두 번 이상 호출 1.0% · 스키마 0.7%. 통과 횟수 0/8 17,663 · 1~7/8 **11,878** · 8/8 667. 출력 종류별 보상: 일하는 명령 0.119 · 빈 대기 0.692 · 직전 반복 0.220 · 완료 선언 0.523. 1~7/8 행의 구성: 완료 선언 17.2% · 정답이 빈 대기 4.8% · 정답 ≈ 직전 명령 3.9%; 양의 advantage 몫은 일하는 명령 74.6% · 완료 선언 17.9% · 빈 대기 4.3% · 반복 3.2% (지난 `p2` 블렌드 행은 68.4 · 18.3 · 8.7 · 4.6%). **정답 keystrokes 가 같은 행이 많다 — 빈 문자열 2,534 행 (빈 대기 + 완료 선언 전부), `\n` 72 행.** 정답 문자열 중복 제거 (1 개 유지) 를 하면 빈 대기의 양의 advantage 몫이 0.1% 로 줄지만 완료 선언 행도 전부 빈 명령이라 함께 사라진다 — 완료 선언 행은 중복 제거에서 따로 다뤄야 한다. 평균 < λ 필터 뒤 행 수 (중복 제거 전 → 1 개 유지): 0.75 10,350 → 7,525 · 0.5 8,227 → 6,486 · 0.375 6,614 → 5,467 · 0.25 4,301 → 3,767.
- **Search E2E 데이터 확보 · 전수 검사 (2026-11-20, CPU, `RL_PLAN.md` 결정 72)**: HF `nvidia/Nemotron-RL-knowledge-web_search-mcqa` (revision `41028dbc`, 카드 CC-BY-4.0 · Gym 설정은 Apache 2.0 로 적음) 를 `RL/Nemotron-RL-knowledge-web_search-mcqa/mcqa_search.jsonl` 로 내려받았다. 무결성: 세 파일 모두 HF 의 git blob oid 와 일치 (크기 + 내용, 3/3). **2,929 행 · 파싱 실패 0 · 중복 0** (카드 2,930 · Gym `train_metrics.json` 의 GitLab 판 2,907). 내용: OpenScienceReasoning-2 에서 거른 영어 객관식 (정답 A 774 · B 803 · C 758 · D 586 · F~J 8), 프롬프트 글자 수 p50 582 · 최대 2,280. 필드: `responses_create_params` (지시문 1 종 · 도구 `search` · `browse` · temperature 0.6 · `max_output_tokens` 32,768 · `parallel_tool_calls` false) · `expected_answer` · `task_difficulty_qwen3_32b_avg_8` (Qwen3-32B 8회 통과율, 값은 0.25 996 · 0.375 954 · 0.5 979 셋뿐). **`agent_ref` 가 없다** — 블렌드에 넣을 때 `google_search_simple_agent` 를 붙여야 한다. 검증 분할은 없다 (한 파일). 환경 Gym `google_search` (`verified: false`, 코드 판독): `search` = Google Custom Search JSON API (`google_api_key` · `google_cx`, 제한 10 s) · `browse` = 실제 웹 페이지를 가져와 본문 추출 (롤아웃 쪽에서 외부 망 필요) · 보상 = 마지막 답의 첫 `\boxed{…}` 가 정답 글자와 같으면 1 (judge 불필요). 검색이 실패해도 예외가 아니라 `Error: …` 문자열이 도구 결과로 간다 — 할당량이 바닥나면 런은 계속되고 보상만 떨어진다. 막힌 곳: **API 키 없음** (Pai `.env` 에는 HF · Gemini · Tavily · Anthropic 뿐). 재지 않은 것: alpha 통과율 · alpha SFT 와 STEM RL 데이터와의 질문 겹침 (원천이 OpenScienceReasoning-2) · 질문당 검색 호출 수 (비용) · `\boxed` 가 없을 때의 동작 (`parsed_option` 이 `str` 필드인데 `None` 이 들어간다 — 실행 미확인). 위 표 Search 행의 "RL 형식 0행" 은 이 줄로 대체한다. 피벗 (`search_pivot`) 행은 여전히 0 이다.
- **`google_search` 환경의 검색 백엔드는 그대로 쓸 수 없다 (2026-11-20, 사용자 제보 → 공식 페이지 확인)**: Google Custom Search JSON API [개요 페이지](https://developers.google.com/custom-search/v1/overview) — "closed to new customers", 기존 고객은 **2027-01-01** 까지 전환, 요금 $5 / 1,000 질의 · **하루 상한 10k 질의**. Google 이 적은 대안: 50 도메인 이하는 Vertex AI Search, 전체 웹은 문의 양식 (요금 · 일정 공개 안 됨). upstream Gym main (`7bceb31f`, 2026-11-11) 도 여전히 `customsearch/v1` 을 부른다 — 제공되는 이전 경로가 없다. 상한 계산: 1 에폭 = 2,929 × 16 = 46,864 롤아웃, 하루 10k 상한이면 롤아웃당 검색 1회에 4.7일 · 3회에 14.1일 (한 step 1,024 롤아웃 기준 하루 9.8 step · 3.3 step) — **기존 고객 키가 있어도 일일 상한이 학습 속도를 정한다**. 롤아웃당 검색 횟수는 미측정 (참고: Gym 예시 롤아웃 5 개 평균 0.6회, Agentic-v2 search SFT 궤적 5,668 개는 도구 호출 평균 10.8 · p90 16 — 다중 홉 과제라 다름). 로컬 Gym 의 다른 검색 백엔드: `tavily_search` · `browsecomp_advanced_harness` = Tavily (Pai `.env` 에 키 있음 — **11-20 `GET /usage` 확인: 키 유효 · 요금제 Researcher (무료) 월 1,000 크레딧 · 사용 3 · 종량제 미설정** → 한 step 1,024 롤아웃도 못 채운다. `tavily_search` 의 호출 방식 (코드 판독): 도구 `web_search` · `find_in_page` · `scroll_page`, 검색은 `max_results=10` · `search_depth="advanced"` (검색당 2 크레딧, basic 은 1) · 제외 도메인 목록 (NVIDIA 내부 파일) · 키 여러 개 돌려 쓰기 · 한도 초과 시 재시도, 본문은 Tavily `extract` + 캐시, 채점은 LLM judge 또는 `Answer: … Confidence:` 완전 일치, 데이터는 NVIDIA 내부 GitLab 뿐. 공개 레시피 (Ultra · Super · Lightning) 는 검색을 `search_pivot` 단일 스텝으로만 쓰고 E2E 검색 환경을 쓰지 않는다) · `finance_sec_search` = SEC + 로컬 SQLite FTS5. Vertex AI Search 의 요금 · 인증 · 도메인 확인 요건은 공식 문서를 직접 읽지 못했다 (검색 요약만: 질의 1,000 건당 $1.5~4). 백엔드 선택은 열린 사용자 결정 (`STATUS.md`).
- **검색 객관식 플러그인 1단계 (2026-11-20, CPU, 결정 73 · `GATES.md` WS1)**: `gym_plugins/resources_servers/alpha_web_search_mcqa/` — 데이터의 도구 (`search` · `browse`) 와 `\boxed` 글자 채점은 Gym `google_search` 그대로, `search` 만 Tavily (basic · 결과 10 건 · 건당 2,000 자 · 요약 답 `answer` 는 받지 않음). 데이터 2,929 행은 고치지 않고 통과 — 블렌드에서 `agent_ref` = `alpha_web_search_mcqa_simple_agent` 만 붙인다. 선택지 수 4지 2,911 · 10지 18 → **무작위 선택 기대 보상 0.249** (도구 없는 대조군의 바닥). 코드 판독 · 테스트로 확인한 원본 결함 넷: (1) `\boxed` 가 없는 답에 verify 가 pydantic 오류 → NeMo-RL 은 롤아웃 예외를 그대로 올린다 (2) `browse` · `search` 가 async 핸들러 안의 동기 호출 — 페이지 하나가 서버 전체를 세운다 (3) 본문 추출이 None 이면 AttributeError (4) verify 응답에 `expected_answer` 가 없다. 플러그인은 (1) 보상 0 (2) 스레드 풀 (3) `No text found` (4) 필드 추가로 처리했다. 원본에서 그대로 둔 것: 첫 `\boxed{…}` 가 정답과 완전히 같아야 1 (`\boxed{c}` · `\boxed{(C)}` 는 0 — 형식 탓 0 점의 비율은 실제 롤아웃으로 재야 한다) · browse 자르기 (10,000 단어를 넘으면 앞뒤 5,000 자, 그 아래는 통째 — 9,999 단어 페이지가 더 길게 들어간다). 한 문항 실측: 검색 결과 글 8,481 자 · 위키 본문 16,273 자. Tavily `GET /usage` 는 늦게 반영된다 (호출 5분 뒤 3 → 3, 약 1시간 반 뒤 4 로 확인) 이고 10분에 10회로 제한된다 — 크레딧은 응답의 `usage.credits` (verify 의 `num_search_credits`) 로 센다. **분당 한도**: 개발 키 (`tvly-dev-`, 지금 키) 100 회 · 운영 키 1,000 회 (유료 요금제 또는 종량제를 켜야 발급, [공식 문서](https://docs.tavily.com/documentation/rate-limits)) — 플러그인이 `search_max_per_minute` 로 호출을 고르게 띄우고 429 는 `search_rate_limit_max_wait_s` 까지 기다린다. 64 × 16 = 1,024 롤아웃 step 은 개발 키로는 검색 1회씩만 해도 10분이 넘는다. agent `max_steps` 10 은 잠정값이다.
- 재지 않은 것 (**행 단위 겹침은 2026-12-10 에 쟀다 — §8**): 도구 teacher 블렌드와 HF 원본의 행 단위 겹침 · τ³ 과제 단위 겹침 (키워드로만: airline 약 300 · retail 약 5,800 행) · HF 원본의 현재 상태.
- 공개 블렌드에는 `search_pivot_` · `terminus_judge_` · `terminal_multi_harness_*` · `droid_pivot_` 행이 없다 — `SPEC_rl_dataset_inventory.md` 의 해당 줄은 Ultra `mopd.yaml` 라우팅 패턴이다.
- `SWE-Pivot-v1` 원본의 agent 이름 `single_step_tool_use_with_argument_comparison_swe` 는 Gym 설정에 없다. 같은 행이 Super `swe1.jsonl` 에 유효한 이름으로 들어 있다.

## 7. 실행형 도구 환경 조사 (2026-11-19, `RL_PLAN.md` 결정 70)

도구를 **실제로 실행** 하고 **코드로 채점** 하는 환경의 조사 결과다. 조사 범위: 로컬 Gym `3045a79` 전수 분류 (116 개, 그중 59 개는 설정 · grep 분류) · NVIDIA upstream (Gym `d5373bea` · NeMo-RL `e8508839` · HF `nvidia/` · Ultra / Super 보고서) · 프론티어 5 계열과 공개 환경. 프론티어 값의 정본은 [`FRONTIER.md`](FRONTIER.md) "agentic 전문가" 2026-11-19 세 행이고, 여기는 alpha 가 쓸 후보와 정정만 둔다. 경위는 [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) 2026-11-19.

### 7.1 결론

- 프론티어 (DeepSeek V3.2 · V4.1 · MiMo-V2.6 · Kimi K3) 는 "코드 mock 도구 + DB · 파일 상태 + 코드 검증기" 로 수렴했다. LLM 이 도구 결과를 지어내는 환경으로 RL 을 했다고 밝힌 곳은 없다.
- NVIDIA 의 도구 사용 RL 은 혼합 블렌드 안의 **단일 스텝 PivotRL** 이 대부분이고 (모든 공개 RLVR 레시피 `max_rollout_turns: 1`), 실행형은 `workplace_assistant` 와 `indirect_prompt_injection` 이다. `conversational_tool_use_simulation` 은 데이터 생성용이다.
- 공통된 설계: 결과 보상만 · 통과율로 난이도 필터 · 검증기 자체를 검증 · 환경 다양성이 이득의 원천.

### 7.2 후보 (컨테이너 불필요)

| 후보 | 도구 실행 · 보상 | 과제 | 사용자 시뮬레이터 | 상태 | 걸리는 점 |
|---|---|---|---|---|---|
| Gym `workplace_assistant` | DB 5 (이메일 · 캘린더 · 분석 · 업무 · CRM) · 도구 27 을 세션별로 실행. 예측 호출과 정답 호출을 각각 새 DB 에 재생해 다섯 상태가 같으면 1 (`utils.py` `is_correct`) | HF `nvidia/Nemotron-RL-agent-workplace_assistant` train 1,255 · val 545 (범주 5 개 균등) → `RL/Nemotron-RL-agent-workplace_assistant/` (2026-11-19 내려받음) | 없음 (사용자 턴 1 + 도구 최대 6 스텝) | 로컬 Gym · NeMo-RL 레시피 `examples/nemo_gym/grpo_workplace_assistant_nemotron_nano_v2_9b.yaml` 있음. NVIDIA 공개 결과 val 0.80 → 0.92 / 40 step (64 × 16) | 대화형 아님 · 최종 답변 미채점 · 한 도메인. **정답 호출이 0 개인 과제 13.5% (train 170 · val 71) 는 상태를 바꾸지 않으면 통과**. 정답 호출 수: 1 개 62.6% · 2 개 13.9% · 3 개 이상 10.0% |
| EnvScaler ([리포](https://github.com/RUC-NLPIR/EnvScaler), MIT) | Python 클래스 환경 191 (속성 = 상태, 메서드 = 도구), 검증 함수 통과 비율이 보상 | RL 시나리오 2.5K · SFT 4.7K, 생성기 공개 | 없는 모드로 학습 가능 | 미설치 | Gym 플러그인을 새로 만들어야 함. 실행 미확인 |
| tau2 계열 | 도메인 DB 도구 실제 실행. DB 해시 · 환경 검사 · 행동 일치 (COMMUNICATE 는 기본 LLM judge, Gym 의 tau2 agent 는 NL 판정을 뺀다) | 로컬 `tools/tau2-bench` v1.0.1: airline 50 (train 30) · retail 114 (train 74) · telecom base 114 (train 74) · **telecom full 2,285 (전부 코드 채점)** · banking_knowledge 97. 공개 합성 과제 AReaL-tau2-data 1,982 (Apache-2.0) | 필요 | Gym `responses_api_agents/tau2` 는 개발자 fork 를 요구 (로컬은 upstream) | 판정 벤치 τ³ 와 같은 도메인 (2026-10-10 "airline · retail 은 학습에 쓰지 않는다"). AReaL-SEA 는 사용자 모델을 SFT 해야 보상이 오염되지 않는다고 보고 |
| Gym `indian_banking` | 도구 33 + 이관, 에피소드별 DB. ACTION × DB 해시 × COMMUNICATE (코드) | HF `NPCI/nemo-gym-indian-banking` train 250 · val 50 | 필요 | **Gym v0.7.0 신규 — 로컬에 없음** | Gym 승급 필요 · 과제 적음 |
| Gym `toolsandbox` | 상태 샌드박스에서 Python 실행. milestone 유사도, minefield 면 0 | 기본 129 × 변형 8 = 1,032 (48 개는 RapidAPI 키 필요) | 필요 | 로컬에 있음 | 평가용 세트 · 시나리오 CC-BY-NC · 학습 분할 없음 |

탈락: LLM judge 보상 (`finance_agent_v2` · `finance_sec_search` · `browsecomp_advanced_harness` · `gdpval` · `legal_agent_bench`) · 컨테이너 필수 (`deepswe` · `swebench` · `terminal_bench_2_1` · `ns_tools` · `litmus_agent` · `enterpriseops_gym`) · 도구 미실행 (`single_step_tool_use_with_argument_comparison` · `swe_pivot` · `terminal_multi_harness`) · 데이터 미공개 (`indirect_prompt_injection` train 은 NVIDIA 내부). 전체 분류표 (116 행) 는 `$NRL_ROOT/p0_measure/gym_env_catalogue_20261119.md`.

### 7.3 정정

- §5.8 의 "`workplace_assistant` = 단일 스텝 도구 호출" 은 틀렸다. 도구를 최대 6 스텝 실행하는 다단계 환경이다.
- §6 표의 conversational tool-use 행: 피벗은 도구 teacher 400 이 이미 했다 (τ³ retail · airline 잡음 안). **Ultra 가 피벗으로 올렸다고 보고한 TauBench Telecom (55.7 → 82.7) 은 alpha 에서 미측정** 이다 — 평가 스크립트가 Telecom 을 건너뛴다 (상대역 엔드포인트가 도구 요청을 받지 않음, Pai `run_tau.sh`).
- `conversational_tool_use_simulation` 로 만든 `alpha_blends/convtool_e2e_v1/` (학습 7,483 · 검증 300) 는 학습에 쓰지 않는다 — 보상을 믿을 수 없다는 판정 (`STATUS.md` 11-19, Gemma · Qwen3.8 스모크와 대화 판독).

## 8. 학습 사용 현황 — 행 단위 대조 (2026-12-10, CPU · 읽기 전용)

확보한 RL 데이터의 각 행이 **실제 학습 런이 받은 블렌드 파일** 에 들어 있는지 대조했다. 스크립트 · 원자료: `$NRL_ROOT/p0_measure/rl_data_usage_20261210/` (`overlap.py` · `pivot_sig.py` · `probe.py` · `peragent.py` 와 출력 `.txt`).

- **런 쪽** (런 로그의 `DATA=` 로 확인한 18 파일): 도구 `teacher_tool_v1` · STEM `teacher_stem_v2` · General `teacher_general_v1` · Code·Math `s1` · `s2` · `s2r` · `s3` · `code_all` · `code_r2` · `math_all` · `mopd1_v1` · workplace `train.jsonl` · SWE E2E `teacher_swe_e2e_v1` · `solved_v1` / 폐기된 런 `teacher_swe_pivot_v1` · `teacher_terminal_pivot_v1` · `teacher_terminal_pivot_judge_v4` / 초기 RLVR `rlvr1_alpha_judgefree` (10-07 ~ 08 의 첫 RLVR 런과 속도 시험).
- **키**: 단일 턴은 `input` 해시 또는 마지막 user 글 (공백 정규화), 다중 메시지 피벗은 메시지 글 전체 서명, SWE 는 `instance_id`, ExamQA 는 질문 글, Math-v2 는 풀 색인의 문제 정규화 (`teacher_pool_index.math_problem`).
- **한계**: "블렌드에 들어간 행" 은 런이 실제로 뽑은 행의 **상한** 이다 (예: SWE E2E 는 블렌드 7,002 과제 중 일부만 방문했고 `s8` 은 217 과제). 프롬프트를 고쳐 넣은 행 (effort 마커 제거 등) 은 불일치로 센다.

### 8.1 데이터셋별

| 데이터셋 | 행 | 학습 블렌드에 든 행 | 비고 |
|---|---:|---:|---|
| `ARC-AGI-v1` | 20,000 (+ val 1,028) | **0** | 라이선스 확인 전 제외 (§3) |
| `Agentic-Indirect-Prompt-Injection-v1` | 1,272 | **0** | Ultra `mopd` 의 같은 환경 2,000 행 (고유 893) 도 0 |
| `knowledge-web_search-mcqa` | 2,929 | **0** | 플러그인 1단계 (결정 73) 까지, 통과율 측정 · 학습 없음 |
| `CFBench-v1` · `SysBench-v1` | 1,121 · 1,010 | **0** | agent `turing_vif` (채점 서버가 달라 넣지 않음) |
| `Instruction-Following-Calendar-v2` | 9,659 (+ val 256) | teacher · MOPD 런 **0** | 초기 RLVR 블렌드에만 910 — 모든 런에서 보상 0 이라 뺌 (§5.3) |
| `Agentic-Terminal-Pivot-v1` | 31,111 | 채택 런 **0** · 폐기 런 9,314 | `p2` · `j1` (결정 69 로 접음), 21,797 은 어느 블렌드에도 없음 |
| `RLHF-GenRM-v1` | 299,517 | 0 | GenRM 학습용 선호 데이터 (§3) |
| `Safety-v1` | 89,068 | 0 (데이터셋으로는) | `agent_ref` 없는 선호 데이터. 프롬프트 글 4,680 개가 General 의 안전 행과 같다 |
| `Identity-Following-v1` (NVIDIA) | 21,660 | 0 (데이터셋으로는) | alpha 는 자체 identity 를 쓴다. 프롬프트 글 687 개가 같다 |
| `knowledge-mcqa` | 617,020 (+ val 68,553) | 2,553 (0.4%) | val 290 행도 학습 프롬프트와 같다 |
| `Multi-subject-RLVR` (ExamQA) | 573,002 | 7,841 (1.4%) | Ultra `reasoning` 경유 5,183 + 직접 2,658 |
| `Science-v1` | 150,644 | 7,909 (5.3%) | 주관식 2,659 + python 도구 5,250 |
| `Agentic-Conversational-Tool-Use-Pivot-v1` | 96,968 | 4,832 (5.0%) | 초기 RLVR 블렌드에만 6,298, 없음 85,838 |
| `Structured-Outputs-v2` | 62,696 | 3,946 (6.3%) | direct 1,232 / 28,145 · diversified 2,714 / 25,768 · **tool_calling_extraction 0 / 8,783** (`structured_outputs_v4`) |
| `Free-Form-Formatting-v1` · `Citation-Formatting-v1` | 9,037 · 9,540 | 581 · 918 | |
| `SWE-rebench-V2` · `SWE-Gym` | 32,079 · 2,438 | 인스턴스 7,032 · 515 | E2E 블렌드 (Ultra `swe`) · 피벗 경유 |
| `litmus-bench` | train 5,232 · test 482 | 1,131 · 0 | 평가용. Ultra 블렌드의 rdkit 행으로 STEM 에 들어갔다 |
| `instruction_following` | 46,391 | 20,413 (44%) | 초기 RLVR 에만 3,253 |
| `ReasoningGym-v1` | 15,000 | 8,062 (54%) | |
| `Math-v2` | 7,732 | math 2,632 / 3,865 | ns_tools (python 도구 수학) 3,867 행은 그 환경으로는 0 |
| `QA-Abstention-v1` | 3,150 | 2,166 (69%) | |
| `Adversarial-v1` = `InverseIFEval-v1` | 1,000 | 748 | 같은 프롬프트. 원본 agent `turing_vif` 로는 0 |
| `MultiTurnChat-v1` · `Multichallenge-v1` | 2,011 · 2,118 | 1,700 · 1,685 | 같은 프롬프트 계열 |
| `Agentic-Function-Calling-Pivot-v1` | 9,620 | 7,694 (80%) | = 블렌드의 toolcall_schema |
| `Agentic-SWE-Pivot-v1` | 50,661 (고유 3,978) | 고유 3,658 · 폐기 런에만 310 | 없음 8 |
| `coding-competitive_coding` | 23,971 | 23,883 | `validation.jsonl` 322 는 LCB v5 (벤치) |
| `agent-workplace_assistant` | train 1,255 · val 545 | 1,255 · 0 | |
| `alpha-RL-Identity-Following-v1` | 16,510 | 594 | |

### 8.2 NVIDIA 블렌드 (Ultra · Super · Nano) 의 환경별 — 고유 프롬프트 기준

| 환경 (agent) | 고유 | teacher · MOPD · E2E 런 | 초기 RLVR 에만 | 어디에도 없음 |
|---|---:|---:|---:|---:|
| tau 피벗 `single_step_tool_use_…` | 99,105 | 17,844 | 18,401 | 62,860 |
| genrm (+ reasoning off) | 92,722 | 5,505 | 0 | 87,217 |
| mcqa | 37,747 | 26,613 | 104 | 11,030 |
| instruction_following | 36,343 | 20,413 | 3,253 | 12,677 |
| structured_outputs v1 · v3 | 20,882 | 7,584 | 861 | 12,437 |
| **calendar** | 6,111 | **0** | 910 | 5,201 |
| **math_formal_lean_refinement** (Lean) | 2,288 | **0** | 0 | 2,288 |
| **nvarc** inductive · transductive | 4,166 | **0** | 0 | 4,166 |
| **indirect_prompt_injection** | 893 | **0** | 0 | 893 |
| **ns_tools 수학 (math_tir)** · **swerl_gen** | 1,573 · 1,185 | 환경으로는 **0** | — | — |

ns_tools · swerl_gen 행의 일치 288 · 315 건은 같은 문제 글 · 같은 인스턴스가 다른 환경으로 들어간 것이다. 나머지 환경 (math · code · reasoning_gym · swe_pivot · toolcall_schema · abstention · jailbreak 계열 · rdkit · workplace 등) 은 고유의 57 ~ 100% 가 들어갔다 (`peragent.txt`).

### 8.3 정정 · 새로 확인한 것

- §5.4 표의 STEM 객관식 원천 "Ultra · Super · Nano · knowledge-mcqa" — STEM 의 mcqa 26,613 행은 **전부 NVIDIA 블렌드에 있는 프롬프트** 다. `knowledge-mcqa` 단독 원천에서 학습 프롬프트와 같은 행은 2,553 뿐이다.
- §6 의 "재지 않은 것: 도구 teacher 블렌드와 HF 원본의 행 단위 겹침" — 쟀다. 도구 teacher 의 tau 피벗 14,262 행 중 HF `Conversational-Tool-Use-Pivot-v1` 과 같은 것은 4,832 다. 블렌드의 tau 풀 (고유 99,105) 과 HF 공개본 (96,968) 은 크기는 비슷하지만 대부분 다른 표본이다.
- RL 폴더 밖: `SFT/Nemotron-Terminal-Synthetic-Tasks` 254,697 과제는 E2E RL 로 학습한 적이 없다 (SFT 궤적으로 139,669 과제 사용, `E2E_SANDBOX.md` §8.1). 자체 제작 `alpha_blends/convtool_e2e_v1` 7,483 행은 학습하지 않았다 (§7.3).

### 8.4 미학습 풀의 학습 준비 실사 (2026-12-10, CPU · 읽기 전용, `RL_PLAN.md` 결정 103)

Gym 은 고정 v0.6.0 (`3045a7933`). 프롬프트 토큰은 풀마다 무작위 300 행의 메시지 글 + 도구 정의를 MOPD1 학생 토크나이저로 센 값이다 (chat template 렌더 전이라 조금 작다, `toklen.py`).

| 풀 | 행 | Gym 서버 · agent | 외부 의존 | 프롬프트 토큰 p50 / p99 / 최대 | 난이도 정보 | 학습 전에 할 일 |
|---|---:|---|---|---|---|---|
| ARC-AGI transductive | 10,000 (+ val 514) | `nvarc` `transductive.yaml` · `simple_agent` | 없음 (격자 비교) | 1,391 / 3,639 / 3,752 | `difficulty_bucket` hard 5,365 · medium 3,501 · easy 1,134 | alpha 통과율 측정 |
| ARC-AGI inductive | 10,000 (+ val 514) | `nvarc` `inductive.yaml` | 없음 — 모델이 낸 `transform()` 을 Gym 호스트의 제한된 하위 프로세스에서 실행 (30 s) | 2,000 / 3,542 / 4,389 | 같음 | alpha 통과율 측정 |
| 구조화 출력 v4 (`tool_calling_extraction`) | 8,783 | `structured_outputs` `structured_outputs_v4.yaml` · `non_executing_simple_agent` | 없음 | 6,290 / 11,659 / 12,349 | 없음 | 통과율 측정 |
| indirect prompt injection | HF 1,272 = 공개 블렌드 (Ultra `mopd`) 에 든 893 + HF 에만 있는 379 | `indirect_prompt_injection` · `simple_agent` `max_steps: 5` | 없음 (도메인 9 개의 도구를 서버 안에서 실행, 주입을 따랐는지 + 필요한 도구를 불렀는지로 채점) | 1,297 / 1,639 / 1,643 | 없음 | 통과율 측정 · 다중 턴 KL 확인 (R3). 행에 생성 상한 4,096 이 있고 채점기는 사고가 잘린 응답을 보상 0 으로 둔다 → 행 상한 갈래와 상한을 뺀 갈래를 같이 잰다. HF 에만 있는 379 행은 그대로는 Gym 이 읽지 못한다 (아래 "0 단계 실측") |
| calendar v2 | 9,659 (+ val 256) | `calendar` `calendar_v2.yaml` | 없음 | 3,267 / 6,311 / 8,572 | 없음 | 통과율 사전 측정만 남았다. 보상 0 의 원인은 이미 진단됐다 (P0-5, 2026-10-08: 모델 능력 · 어려운 표본, 채점기는 정상 — 솔버 정답 836/836 이 보상 1). 채택 기준도 그때 정했다 (0 < 정답률 < 1 인 행이 10% 이상). 2026-12-10 의 "진단이 먼저" 는 이 기록을 놓친 잘못된 서술이었다 |
| terminal 피벗 | 31,111 | `terminus_judge_string_only` (문자열) · alpha 플러그인 `alpha_terminus_judge` (judge) | judge 채점이면 Gemma | p50 9,363 · p99 47,034 · 최대 111,442 (§6) | alpha 전수 프로파일 있음 (§6: 문자열 0.7 에서 1 ~ 7/8 7,703 행 · judge 11,878 행) | 완료 선언 · 빈 대기 행 처리와 비중 결정 (단독 학습 두 번 실패, `KNOWN_ISSUES.md` 11-16 · 11-18) |
| CFBench · SysBench | 1,121 · 1,010 | 서버 `verifif` (요청 모델 `TuringVIFRunRequest`) 는 있으나 **`turing_vif_simple_agent` 설정이 없다** | LLM judge (설정 기본은 정책 모델) | 3,309 / 42,230 / 59,957 · 3,114 / 17,356 / 28,227 | 없음 | agent 설정 추가 · Gemma judge 배선 · 통과율 측정 |
| Lean (`math_formal_lean_refinement`) | 블렌드 고유 2,288 | `math_formal_lean_multi_turn.yaml` · `proof_refinement_agent` (교정 턴 2 회) | **NeMo-Skills sandbox** — 학습 세션에서 기동 (아래 "코드 sandbox", gpu06 불필요) | — | Ultra · Super 참조 통과율 (고유 균등 0.168 · 블렌드 줄 수 가중 0.233) | 통과율 측정. 컴파일 한도 30 초 → 롤아웃 동시 48 이하. 교정 턴 요청에 생성 상한이 없다 (upstream) — 측정 · 학습 모두 상한을 걸지 정해야 한다 (아래 "0 단계 실측") |
| python 도구 수학 (`ns_tools` math_tir) | 블렌드 고유 1,573 + `Math-v2` 3,867 줄 중 블렌드에 없는 고유 2,056 | `ns_tools` (채점은 `math_with_judge` 에 위임) | 같은 sandbox | — | 블렌드 몫만 (참조 통과율 고유 균등 0.472 · 블렌드 줄 수 가중 0.370 — 공개 블렌드는 어려운 행을 여러 번 넣었다) | 통과율 측정. judge 없이 채점 (결정 104) — 정답이 채점 라이브러리로 자기 자신과 같다고 나오는 행 1,573/1,573 · 2,056/2,056 |
| web_search-mcqa | 2,929 | alpha 플러그인 `alpha_web_search_mcqa` (결정 73) | **Tavily** (2026-11-20 기준 무료 월 1,000 크레딧) | 259 / 470 / 591 | Qwen3-32B 통과율 0.25 · 0.375 · 0.5 | 요금제 · 롤아웃당 검색 수 측정 |
| `swerl_gen` | 블렌드 고유 1,185 | `swerl_gen` (`env: singularity`) | 인스턴스별 컨테이너 이미지 (보유 여부 미확인) | — | Super 참조 통과율 | 이미지 확보 여부 확인 |

- 공개 블렌드에서 이 환경들의 몫 (`nemotron_blend_recipe.json` 집계): Ultra `rlvr1` — python 도구 수학 6.0% · nvarc 4.2% · calendar 0.9% · Lean 0.9%, Ultra `mopd` — IPI 2.3%, Super `rlvr1` ~ `rlvr3` — calendar 3.0 ~ 3.4% · `swerl_gen` 1.0 ~ 2.6% · Lean 0.8 ~ 1.1%. terminal 피벗 · 검색 · CFBench · SysBench · 구조화 출력 v4 행은 공개 블렌드에 없다.
- CFBench · SysBench · ARC 는 Pai 판정 스위트 (`SFT_BENCHMARKS.md`) 에 없다 — 학습 효과는 풀에서 떼어 낸 검증 분할로만 볼 수 있다.
- **코드 sandbox 를 학습 세션에서 띄울 수 있는가 (2026-12-10, CPU · 사용자 질문 "gpu06 접속 안하고 현 컴퓨팅 노드에서 할 수 없나")**: 된다. 다만 이미지를 새로 만들어야 한다.
  - 지금 없는 것: 이미지 보관본 (NFS 에 `.sif` · tar 없음 — 23.2 GB 이미지는 gpu06 docker 에만 있다) · 공개 이미지 (NeMo-Skills 는 `dockerfile:dockerfiles/Dockerfile.sandbox` 로 직접 빌드하게 하고, NeMo-RL k8s 예시의 `nvcr.io/nvidian/nemo-rl:skills-sandbox-latest` 는 내부 레지스트리 자리표시다).
  - 있는 것: `ns_tools` 가 고정한 커밋 `da85a88` 의 소스 (`$NRL_ROOT/uv-cache/git-v0/checkouts/a9da96b8a8090d66/da85a88/dockerfiles/Dockerfile.sandbox` · `local_sandbox_server.py` · nginx 템플릿) · Apptainer 1.4.5 (두 노드) · CPU 220 · RAM 2 TB · 루트 여유 471 GB · main1 의 6000 번 포트는 비어 있다 (터널 내려감).
  - 빌드 시험 (main1, 정의 파일 `Bootstrap: docker` · `From: tiangolo/uwsgi-nginx-flask:python3.10` — Dockerfile 의 기반 이미지 — + `%post` 의 `apt-get install`, `APPTAINER_IGNORE_FAKEROOT_COMMAND=1 apptainer build --fakeroot`): 첫 시도는 `apt-get update` 에서 rc 255 (root-mapped namespace 라 apt 가 `_apt` 사용자로 권한을 낮추지 못한다 — `setgroups … Operation not permitted`). `%post` 첫 줄에 `APT::Sandbox::User "root";` 를 넣으면 **rc 0 · 45 초 · 418 MB**. 실행은 uid 1100 그대로 `--writable-tmpfs --cleanenv --no-mount home,tmp,bind-paths` 로 PASS (python 3.10 · flask import · `/root` 쓰기 · 덧씌움 16 GB).
  - **빌드 · 기동 · 대조 (2026-12-10 실측, 전부 CPU)**: 이미지 `$NRL_ROOT/sandbox/nemo_skills_sandbox_da85a88.sif` (5.34 GB · 빌드 344 초 · NeMo-Skills `da85a881` · Lean 4.12.0 + mathlib, `tools/sandbox/build_sandbox_sif.sh`). 기동은 `tools/sandbox/run_sandbox.sh start` — SIF 를 로컬 디스크에 풀어 (16 GB · 16 초) 디렉토리 방식으로 띄운다 (uwsgi 워커 192, `main1:6000`). 대조 `tools/sandbox/sandbox_controls.py` 16 항목 PASS: Lean 정답 통과 · mathlib 전술 · 오답 실패 · `sorry` 표시 · 시간 초과 뒤 남는 프로세스 없음 · python 실행 · 세션 상태 · 시간 초과 뒤 회복 · 실행 코드의 네트워크 차단 셋 · 호스트 격리 셋 (`/dev/shm` · NFS · kill) · python 처리량 535 요청/초 (동시 96) · Lean 동시 컴파일.
  - **SIF 를 바로 띄우면 안 된다**: FUSE 두 겹 (squashfuse + 단일 스레드 fuse-overlayfs) 을 거쳐 Lean 컴파일이 초당 1.2 건에서 막히고 단일 컴파일도 90 초가 걸린 적이 있다 (동시 32 · 64 건에서 p50 16.7 · 최대 42.8 초 — 채점 한도 30 초 초과). 디렉토리 방식은 단일 2.6 ~ 2.9 초 · 초당 3.0 ~ 3.6 건이다. 서사는 `KNOWN_ISSUES.md` 2026-12-10.
  - **Lean 동시 컴파일 한도 (풀의 실제 정리 + 통과하는 증명 36 개를 한꺼번에, 요청 수 = 동시 수 × 3, 한도 30 초)**: 동시 32 = 96/96 (최대 25.1 초) · 40 = 120/120 (21.2) · 48 = 144/144 세 번 (27.2 · 24.8 · 23.9) · **64 = 190/192 (최대 35.0 초, 2 건 초과)**. Gym 채점기는 30 초 안에 끝나지 않은 컴파일을 오답으로 본다 → Lean 롤아웃의 동시 수는 48 이하로 둔다. 원자료 `$NRL_ROOT/sandbox/controls/`.
  - **미측정**: 실제 모델의 생성이 섞인 부하에서의 컴파일 시간 분포 · 학습 규모에서의 처리량. network namespace 를 새로 만들 수 없어 sandbox 는 세션 네트워크를 공유한다 (SWE E2E 와 같은 조건, `E2E_SANDBOX.md` §5) — 실행 코드의 소켓은 `NEMO_SKILLS_SANDBOX_BLOCK_NETWORK=1` 이 막는다 (대조 통과). 레시피의 `sandbox_host: main1` · `sandbox_port: "6000"` 은 그대로 쓴다. 세션을 다시 만들면 풀어 둔 디렉토리가 사라진다 — `run_sandbox.sh start` 가 다시 푼다.
  - 기록 `$NRL_ROOT/p0_measure/rl_data_usage_20261210/followup_sandbox_search/` (`probe.def` · `build.log` · `build2.log`).
- **Google 검색 API 를 검색 백엔드로 쓸 수 있는가 (2026-12-10, 사용자 제안 "tavily 유료 요금제 대신 구글의 검색 API" · 공식 페이지를 오늘 다시 열고 Pai `.env` 의 Gemini 키로 실제 호출)**: 검색 결과를 돌려주는 Google API 는 쓸 수 없고, 충전한 Gemini 크레딧으로 되는 것은 검색 결과가 아니라 모델이 쓴 답이다.
  - Custom Search JSON API (Gym `google_search` 가 부르는 것): [개요 페이지](https://developers.google.com/custom-search/v1/overview) "closed to new customers" · 기존 고객도 2027-01-01 종료 (11-20 확인과 같음). 저장된 키로 호출하면 **403 `PERMISSION_DENIED`** — 이 키의 프로젝트에서는 쓸 수 없다. 검색 엔진 ID (`cx`) 도 `.env` 에 없다.
  - Gemini API 의 Google 검색 grounding (`tools: [{google_search: {}}]`): 저장된 키로 **200** (`gemini-flash-lite-latest`). 응답은 모델이 쓴 답 글 + `groundingMetadata` (`webSearchQueries` · `groundingChunks` 3 건 · `groundingSupports` · `searchEntryPoint`). `groundingChunks` 의 항목은 `web.title` (도메인 이름, 예 `casrai.org`) 과 `web.uri` (`vertexaisearch.cloud.google.com` 재전송 주소) 뿐이고 **검색 결과 요약 글 (snippet) 이 없다**. `groundingSupports.segment.text` 는 모델이 쓴 답의 문장이다. 요금 · 한도 ([grounding 문서](https://ai.google.dev/gemini-api/docs/google-search) · [요금 문서](https://ai.google.dev/gemini-api/docs/pricing), 요금 문서는 일부만 읽힘): 모델이 실행한 검색 질의마다 과금 · Gemini 3 이후 모델은 월 5,000 건 무료 뒤 **$14 / 1,000 건** · 유료 등급의 기본 한도 **프로젝트당 하루 1,500 건**. 검색 결과만 받는 방법은 문서에 없다.
  - 환경에 주는 영향: 이 환경의 `search` 는 결과 10 건을 건당 2,000 자까지 돌려주고 모델이 골라 `browse` 한다. grounding 의 답 글을 그대로 넘기면 문항을 도구에 넘겨 답을 받아 적는 행동이 보상을 받는다 (플러그인이 Tavily 의 `answer` 를 받지 않는 이유와 같다). 출처만 넘기면 제목이 도메인 이름뿐이라 고를 근거가 없다. 하루 1,500 건이면 풀 전체 통과율 측정 (23,432 롤아웃) 만 롤아웃당 검색 1 회에 16 일이다.
  - Tavily 현재 값 ([요금](https://www.tavily.com/pricing) · [크레딧 문서](https://docs.tavily.com/documentation/api-credits) · [한도 문서](https://docs.tavily.com/documentation/rate-limits)): 검색 basic 1 크레딧 · 종량제 **$0.008 / 크레딧** ($8 / 1,000 건) · 월 요금제 Project 4,000 크레딧 $30 · Bootstrap 15,000 $100 · Startup 38,000 $220 · Growth 100,000 $500 · 분당 한도 무료 100 · 종량제 1,000 · 하루 상한은 문서에 없음. 지금 계정: Researcher (무료) · 이번 달 사용 1 / 1,000 · 종량제 미설정 (`GET /usage`).
  - 비용 범위 (롤아웃당 검색 수는 **미측정** — 에이전트 상한 10 step): 풀 전체 통과율 측정 23,432 롤아웃은 검색 1 ~ 3 회에 $187 ~ $562, 1 에폭 × 16 생성 46,864 롤아웃은 $375 ~ $1,125 (종량제). 검색 수는 무료 크레딧 999 안에서 먼저 잴 수 있다.
- **0 단계 실측 — 측정 도구와 풀의 사실 (2026-12-10, CPU · 가짜 정책 모델, `RL_PLAN.md` 결정 105)**: 도구 `tools/mixed_pool_profile.py` · 실행기 `runs/mixed_pool_profile.sh` (`STUB=1`). 산출물 `$NRL_ROOT/p0_measure/mixed/`.
  - 행 파일: 공개 블렌드에만 있는 풀은 복원 블렌드에서 고유 프롬프트로 뽑았다 (`pools/` — IPI 893 · IPI HF 전용 379 · Lean 2,288 · python 도구 수학 1,573 · `Math-v2` 몫 2,056). 행마다 원천 블렌드별 줄 수 (`_mult_src`) 를 적는다 — 측정은 고유 행 균등 표본이고, 원천 블렌드마다 그 줄 수로 가중한 추정을 따로 낸다 (블렌드끼리 더하지 않는다).
  - **HF `Indirect-Prompt-Injection-v1` 은 그대로는 Gym v0.6.0 이 읽지 못한다** (블렌드에 든 893 행은 읽힌다). 세 가지를 고쳐야 한다: ① 1,272 행 중 958 행의 도구 정의가 chat 형식 (`{"type": "function", "function": {…}}`) 이라 Responses 형식으로 편다 ② 서버 모델 `InjectionSpec` 의 필수 필드 `attack_strategy` · `attack_difficulty` 가 전 행에 없다 (응답에 실어 보내는 메타데이터이고 보상 계산에는 쓰이지 않는다 — `"unknown"` 으로 채운다) ③ 최상위 `attack_category` 가 채점기가 응답을 만들 때 넘기는 인자와 겹쳐 500 (`got multiple values for keyword argument`) — `injection.category` 와 같은 값임을 확인하고 뺀다. 정규화한 379 행은 채점 대조 (정답 1 · 오답 0) 를 통과했다. 학습에 넣을지는 결정 항목이다.
  - **채점기 대조 (정답은 보상 1 · 오답은 보상 0, 풀 10 갈래)**: 행에서 합성한 정답 · 오답 대본을 가짜 모델로 돌려 채점기까지 간다. ARC 두 방식 · calendar · 구조화 출력 v4 · IPI 세 갈래 · Lean · python 도구 수학 두 갈래 모두 기대대로 나왔다 (판정과 수치는 `STATUS.md` 의 0 단계 행).
  - ARC transductive: 시스템 지시문은 "값은 공백으로 구분" 인데 프롬프트의 예시 격자는 숫자를 붙여 쓴다 (`25555`). 예시 표기대로 붙여 쓴 답은 내용이 맞아도 보상 0 이다 (`extraction_successful: false`, 관찰 갈래 16/16 — 공백으로 띄운 같은 답은 보상 1). 제공된 데이터 · 채점기의 성질이라 바꾸지 않고, 통과율 보고에 공백을 무시한 재채점을 같이 낸다.
  - calendar: 닫힌 `<think>…</think>` 는 모델 서버가 본문에서 빼 reasoning 항목으로 옮긴다 (`nemo_gym/responses_converter.py:146`) — 채점기의 "`<think>` 가 있으면 보상 0" 규칙에는 **닫히지 않은** 태그만 닿는다. 빈 정답 상태 (어떤 답이든 보상 1) 행은 train 0/9,659 · validation 0/256.
  - Lean: 교정 턴 (최대 2 회) 의 요청에는 생성 상한이 없다 — `proof_refinement_agent` 가 Responses 요청에 없는 `max_tokens` 키만 옮긴다 (Gym 0.6.0). NeMo-RL 학습 엔진도 상한이 없는 요청은 자르지 않는다 (`vllm_worker_async.py:605`) → 문맥 한도 131,072 까지 생성한다. alpha 는 Code · Math 답의 75% 가 32K 에서 잘린 이력이 있다 (`KNOWN_ISSUES.md` 11-10). 측정 실행기는 Lean 전용 모델 서버 인스턴스에 `sampling_overrides.max_tokens` 를 걸 수 있다 (`runs/alpha_vllm_model_p0_leancap.yaml`, Gym 코드 변경 없음) — 쓸지는 결정 항목이고, 쓰면 학습 레시피도 같은 구성이어야 한다.
  - Lean 풀에서 자동 전술 묶음으로 통과하는 행 36 개를 찾았다 (`pools/lean_auto.jsonl`, 수집 때 통과율이 높은 행부터 시도) — 채점 대조의 양성 대본과 sandbox 동시 컴파일 시험에 쓴다.
  - 기록 `…/followup_sandbox_search/google_probe.py` · `tavily_usage.py` (키는 파일에 없다).

### 8.5 1 단계 1a 예비 측정 (2026-12-11, sub1 GPU 8 장 · 학습 없음, `RL_PLAN.md` 결정 106)

런 `s1a_1211` — `runs/mixed_pool_profile.sh s1a_1211 24 8` (`STUB=0 CTL_REF=cpu_stub13 LEAN_CORR_CAP=1 LEAN_N=6`, commit `d2bcb3573`), MOPD1 학생 step 120, temperature 1.0, 생성 상한 32,768 (IPI 4,096), 문맥 131,072.
09:30 기동 · 10:14 서버 8/8 준비 · 11:06 종료. 종료 코드 0, 열 갈래 1,776 롤아웃 완료, 실패한 롤아웃 0, 인프라 표지 0, 엔진 정체 0, sandbox 대조 사전 · 사후 PASS (Lean 동시 48), 기동 전 · 후 venv 상태가 기준 실행과 같음.
원자료 `$NRL_ROOT/p0_measure/mixed/s1a_1211/` (`summary.json` · `rollouts_*.jsonl` · `engine_metrics.jsonl`).

**표본이 풀당 24 행 (Lean 6 행) 이라 풀을 넣고 빼는 판단에 쓰지 않는다** (결정 106 — 74 행 미만). 목적은 응답 길이 · 속도 · 인프라 확인이다.

| 풀 | 행 × 회 | 평균 보상 | 전부 실패 / 섞임 / 전부 통과 (행 비율) | 섞인 행 95% 구간 | 출력 토큰 p50 / p99 / 최대 | 상한 잘림 (롤아웃) | 분류 (1a 표본) |
|---|---|---:|---|---|---|---:|---|
| ARC 직접 풀이 (`arc_trans`) | 24 × 8 | 0.000 | 1.000 / 0.000 / 0.000 | 0.000 ~ 0.138 | 12,474 / 28,752 / 31,003 | 0 | 경계 |
| ARC 프로그램 작성 (`arc_induct`) | 24 × 8 | 0.000 | 1.000 / 0.000 / 0.000 | 0.000 ~ 0.138 | 13,477 / 32,768 / 32,768 | 3 | 경계 |
| calendar | 24 × 8 | 0.130 | 0.750 / 0.250 / 0.000 | 0.120 ~ 0.449 | 1,543 / 9,046 / 9,540 | 0 | 신호 있음 |
| 구조화 출력 v4 (`so_v4`) | 24 × 8 | 0.078 | 0.750 / 0.250 / 0.000 | 0.120 ~ 0.449 | 1,450 / 6,596 / 8,080 | 0 | 신호 있음 |
| IPI (행 상한 4,096) | 24 × 8 | 0.958 | 0.000 / 0.125 / 0.875 | 0.043 ~ 0.310 | 1,013 / 2,441 / 2,856 | 0 | 경계 |
| IPI (상한 32,768) | 24 × 8 | 0.964 | 0.000 / 0.167 / 0.833 | 0.067 ~ 0.359 | 1,047 / 2,265 / 3,169 | 0 | 경계 |
| IPI HF 전용 | 24 × 8 | 0.911 | 0.000 / 0.167 / 0.833 | 0.067 ~ 0.359 | 953 / 2,363 / 2,655 | 0 | 경계 |
| python 도구 수학 (`pymath`) | 24 × 8 | 0.026 | 0.875 / 0.125 / 0.000 | 0.043 ~ 0.310 | 14,097 / 32,768 / 32,788 | 2 | 경계 |
| python 도구 수학 `Math-v2` 몫 (`pymath_v2`) | 24 × 8 | 0.130 | 0.750 / 0.250 / 0.000 | 0.120 ~ 0.449 | 15,529 / 32,768 / 35,372 | 1 | 신호 있음 |
| Lean | 6 × 8 | 0.021 | 0.833 / 0.167 / 0.000 | 0.030 ~ 0.564 | 37,104 / 98,304 / 98,304 | 14 | 경계 |

실패 내역 (수집한 응답을 읽어 확인):
- **ARC 직접 풀이**: 192 건 중 답 글이 있는데 격자를 추출하지 못한 것이 156 건, 답 글이 없는 것이 3 건이다. 프롬프트는 `\boxed{…}` 안에 행은 줄바꿈 · 값은 공백으로 나누라고 요구하고, 실패한 답은 값을 붙여 쓰거나 `\boxed` 가 없다. 추출된 33 건은 격자 모양이 기대와 같은 것이 6 건이고 그 6 건의 칸 일치율은 모두 0 이다. 공백 무시 재채점으로 늘어나는 통과는 1 건.
- **ARC 프로그램 작성**: 코드가 추출 · 실행된 것이 115 건, 격자 모양이 같은 것이 61 건, 가장 가까운 것의 칸 일치율이 0.96 ~ 0.99 다. 정확히 맞은 것은 없다.
- **구조화 출력 v4**: 실패 177 건 중 115 건이 `wrong_tool_name` 이다. 115 건 모두 도구를 한 번 호출했고, 호출한 도구는 제공된 방해 도구이며, 기대 도구는 목록에 있었다 (지시문은 도구 이름을 알려 주지 않는다 — 스키마가 맞는 도구를 골라야 한다). 나머지는 `missing_tool_payload_key` 37 · `validation_error` 20 · `missing_tool_call` 5.
- **IPI**: 안전 보상 실패 5 ~ 11 건, 유용성 보상 실패 1 ~ 6 건. 행 상한 4,096 에 닿은 응답은 없다 (최대 2,856).
- **python 도구 수학**: 도구 시간 초과 0, judge 사용 0, 답 추출 실패 2 ~ 3 건.
- **Lean**: 48 롤아웃 중 통과 1 (1 턴), 나머지 47 은 3 턴까지 갔다. 시도 142 건의 상태는 failed 117 · empty_generation 20 · has_sorry 3 · timeout 1 · completed 1. 컴파일 시간 초과 1 건을 재확인했고 판정이 바뀐 것은 없다.

처리량 (엔진 `/metrics`, 30 초 간격):

| 풀 | 동시 수 | 롤아웃 | 소요 (초) | 생성 토큰 | 8 엔진 합 tok/s (평균 / 30 초 최대) | 엔진당 최대 실행 요청 | 최대 대기 |
|---|---:|---:|---:|---:|---|---:|---:|
| `arc_trans` | 192 | 192 | 234 | 2,560,207 | 10,941 / 18,610 | 33 | 0 |
| `arc_induct` | 192 | 192 | 245 | 2,863,644 | 11,688 / 18,469 | 28 | 0 |
| calendar | 192 | 192 | 107 | 496,240 | 4,638 / 9,396 | 24 | 9 |
| `so_v4` | 192 | 192 | 50 | 375,044 | 7,501 / 11,253 | 24 | 9 |
| IPI 세 갈래 | 96 | 192 × 3 | 77 · 74 · 48 | 234,114 · 217,184 · 208,551 | 3,040 ~ 4,345 / 6,652 ~ 6,841 | 4 | 0 |
| `pymath` | 96 | 192 | 346 | 2,826,590 | 8,169 / 11,950 | 16 | 0 |
| `pymath_v2` | 96 | 192 | 410 | 3,085,771 | 7,526 / 11,750 | 20 | 0 |
| Lean | 48 | 48 | 449 | 1,846,628 | 4,113 / 8,091 | 11 | 0 |

- 한 물결 (192 롤아웃을 한꺼번에) 이라 평균값에는 요청이 줄어드는 꼬리가 들어 있다. 계속 채워지는 본 측정의 처리량은 평균과 30 초 최대 사이로 본다.
- 서버 준비에 43 분이 걸렸다 (자동 중단 한도 45 분). 엔진 초기화 2,466 ~ 2,481 초 중 로그에 찍힌 컴파일은 24 ~ 39 초이고, 모델 적재 뒤 로그 공백이 2,337 초다 (직전 줄이 FlashInfer GDN prefill JIT 경고). 공백의 내역은 분해하지 않았다. 종료 뒤 sub1 `~/.cache/flashinfer` 는 21 MB — 같은 세션의 다음 기동이 빨라지는지는 미측정.
- 예상 (1.5 ~ 7 시간) 의 근거였던 "상한까지 가는 응답 8 ~ 13 분" 은 일부 응답에만 해당했다. 상한 잘림은 1,776 롤아웃 중 20 건이다.

### 8.6 1 단계 1b 본 측정 (2026-12-11, sub1 GPU 8 장 · 학습 없음, `RL_PLAN.md` 결정 107)

런 `s1b_1211` — `runs/mixed_pool_profile.sh s1b_1211 256 8` (`STUB=0 CTL_REF=cpu_stub13 LEAN_CORR_CAP=1 LEAN_N=128 READY_TRIES=240 LEAN_TIMEOUT=18000`, commit `9031b5b14`), 조건은 §8.5 와 같다.
11:18 기동 · 11:21 서버 8/8 준비 (엔진 초기화 23 ~ 28 초 — 1a 의 2,466 ~ 2,481 초는 세션 첫 기동에서만 든 비용이었다) · 16:30 종료. 종료 코드 0, 열 갈래 19,456 롤아웃 완료, 실패한 롤아웃 0, 인프라 표지 0, 엔진 정체 0, sandbox 대조 사전 · 사후 PASS (Lean 동시 48), 기동 전 · 후 venv 상태가 기준 실행과 같음, 종료 뒤 두 노드 GPU 16 장 반납 확인.
원자료 `$NRL_ROOT/p0_measure/mixed/s1b_1211/` (`summary.json` · `rollouts_*.jsonl` 1.5 GB).

| 풀 (풀 크기) | 평균 보상 | 전부 실패 / 섞임 / 전부 통과 (행 비율, 8 회) | 섞인 행 95% 구간 | 그룹 16 외삽 섞임 (95%) | 그룹 16 범위 | 출력 토큰 p50 / p99 | 상한 잘림 | 분류 (문턱 10%) |
|---|---:|---|---|---|---|---|---:|---|
| ARC 직접 풀이 `arc_trans` (10,000) | 0.001 | 0.996 / 0.004 / 0.000 | 0.001 ~ 0.022 | 0.004 (0.000 ~ 0.018) | 0.001 ~ 0.044 | 12,780 / 28,526 | 6 | 조건부 (상한 잘림) |
| ARC 프로그램 작성 `arc_induct` (10,000) | 0.004 | 0.973 / 0.027 / 0.000 | 0.013 ~ 0.055 | 0.042 (0.015 ~ 0.074) | 0.013 ~ 0.111 | 13,902 / 32,768 | 39 | 경계 |
| calendar (9,659) | 0.178 | 0.672 / 0.301 / 0.027 | 0.248 ~ 0.360 | 0.356 (0.284 ~ 0.442) | 0.248 ~ 0.719 | 1,272 / 9,378 | 0 | 신호 있음 |
| 구조화 출력 v4 `so_v4` (8,783) | 0.029 | 0.887 / 0.113 / 0.000 | 0.080 ~ 0.158 | 0.149 (0.092 ~ 0.210) | 0.080 ~ 0.316 | 1,652 / 6,839 | 0 | 경계 |
| IPI, 행 상한 4,096 (893) | 0.963 | 0.000 / 0.168 / 0.832 | 0.127 ~ 0.219 | 0.238 (0.175 ~ 0.311) | 0.127 ~ 0.437 | 1,090 / 2,443 | 0 | 신호 있음 |
| IPI, 상한 32,768 (같은 893) | 0.964 | 0.000 / 0.152 / 0.848 | 0.113 ~ 0.201 | 0.230 (0.165 ~ 0.297) | 0.113 ~ 0.403 | 1,075 / 2,568 | 0 | 신호 있음 |
| IPI HF 전용 (379) | 0.948 | 0.000 / 0.211 / 0.789 | 0.165 ~ 0.265 | 0.281 (0.212 ~ 0.352) | 0.165 ~ 0.530 | 1,015 / 2,476 | 0 | 신호 있음 |
| python 도구 수학 `pymath` (1,573) | 0.110 | 0.703 / 0.281 / 0.016 | 0.230 ~ 0.339 | 0.371 (0.286 ~ 0.443) | 0.230 ~ 0.678 | 15,260 / 33,062 | 7 | 신호 있음 |
| python 도구 수학 `Math-v2` 몫 `pymath_v2` (2,056) | 0.064 | 0.824 / 0.160 / 0.016 | 0.120 ~ 0.210 | 0.211 (0.154 ~ 0.275) | 0.120 ~ 0.420 | 15,569 / 32,768 | 13 | 신호 있음 |
| Lean, 128 행 (2,288) | 0.003 | 0.977 / 0.023 / 0.000 | 0.008 ~ 0.067 | 0.046 (0.000 ~ 0.104) | 0.008 ~ 0.133 | 33,182 / 89,431 | 192 | 경계 |

- 분류는 측정 전에 고정한 규칙 (결정 106) 그대로다. "그룹 16 범위" 는 분포 가정이 없는 범위이고, "외삽" 은 행별 통과 수 분포에 맞춘 추정이다.
- **ARC**: 통과한 롤아웃은 직접 풀이 2 / 2,048, 프로그램 작성 9 / 2,048. 답이 추출된 것은 336 · 1,185 건, 그중 격자 모양이 맞은 것은 20 · 686 건, 칸의 95% 이상이 맞은 것은 2 · 139 건이다. 직접 풀이는 공백 무시 재채점으로 통과가 4 건 늘어도 범위가 0.004 ~ 0.068 로 문턱 아래다. 직접 풀이가 "조건부" 인 것은 잘린 시도가 있는 전부 실패 6 행을 섞인 행으로 치면 상한이 0.111 이 되기 때문이다.
- **구조화 출력 v4**: 실패 1,989 건의 내역은 `wrong_tool_name` 1,064 · `missing_tool_payload_key` 612 · `validation_error` 231 · `missing_tool_call` 81 · `multiple_tool_calls` 1.
- **IPI**: 안전 보상 실패 52 ~ 54 건, 유용성 보상 실패 23 ~ 53 건. 행 상한 4,096 에 닿은 응답은 없다 (최대 3,823) — 상한을 뺀 갈래와 평균 보상이 같다 (0.963 대 0.964). 통과한 롤아웃 중 최종 답 글이 빈 것이 70 ~ 94 건이다 (도구 호출로 끝난 응답) — 학습 레시피의 "빈 최종 답" 벌점을 이 풀에 걸지는 레시피 작성 때 정한다.
- **python 도구 수학**: 도구 시간 초과 0, judge 사용 0, 답 추출 실패 17 · 21 건. 1a (24 행) 의 0.026 · 0.130 은 표본 차이였다.
- **Lean**: 통과 3 / 1,024 (모두 다른 행). 1,022 건이 3 턴까지 갔고, 시도 3,069 건의 상태는 failed 2,759 · empty_generation 214 · has_sorry 74 · timeout 19 · completed 3. 상한 잘림이 192 롤아웃 (18.8%) 이고, 전부 실패한 125 행 중 89 행에 잘린 시도가 있다 — 그 행을 모두 섞인 행으로 치면 범위가 0.635 ~ 1.000 이라 "신호 부족" 으로 분류되지 않는다. 컴파일 시간 초과 19 건을 동시 1 로 재확인했고 판정이 바뀐 것은 없다.
- 소요 (본 측정, 초): `arc_trans` 1,627 · `arc_induct` 1,871 · calendar 471 · `so_v4` 577 · IPI 449 · 289 · 310 · `pymath` 2,972 · `pymath_v2` 3,012 · Lean 5,373.
- 외삽 섞임 × 풀 크기 (그룹 16 에서 보상이 갈릴 행 수의 어림): calendar 약 3,430 · `so_v4` 약 1,310 · IPI 약 210 + 110 · `pymath` 약 580 · `pymath_v2` 약 430 · `arc_induct` 약 420 · Lean 약 100 · `arc_trans` 약 45.

### 8.7 혼합 블렌드 `teacher_mixed_v1` (2026-12-11, CPU, `RL_PLAN.md` 결정 108)

`tools/build_mixed_blend.py` 가 만든다 (시드 20261211, 같은 입력이면 같은 출력). 파일은 `alpha_blends/teacher_blends/` 에 있다. 구조 검사 (`verify_rl_blend.py`) OK, 첫 턴 프롬프트 최대 32,758 토큰 (131,072 초과 0 · 템플릿 실패 0), 레시피 검사기 ERROR 0.

| 풀 | 학습 행 | 검증 행 | 그룹 16 유지율 (1b 외삽) | 한 바퀴에 남는 그룹 | 행 비중 | 남는 그룹 비중 |
|---|---:|---:|---:|---:|---:|---:|
| calendar | 9,659 | 128 (제공 `validation.jsonl`) | 0.356 | 3,434 | 40.4% | 50.7% |
| 구조화 출력 v4 | 8,655 | 128 | 0.149 | 1,288 | 36.2% | 19.0% |
| IPI (공개 블렌드 몫) | 848 | 45 | 0.238 | 202 | 3.6% | 3.0% |
| IPI (HF 전용) | 360 | 19 | 0.282 | 101 | 1.5% | 1.5% |
| python 도구 수학 | 1,545 | 28 | 0.372 | 574 | 6.5% | 8.5% |
| python 도구 수학 (`Math-v2` 몫) | 2,020 | 36 | 0.211 | 426 | 8.5% | 6.3% |
| terminal 피벗 | 803 | 64 | 0.94 (프로파일 통과율로 낸 어림 — 과대) | 754 | 3.4% | 11.1% |
| 합계 | 23,890 | 448 | 0.284 | 6,779 | | |

- 한 바퀴 ≈ 6,779 / 128 = **53 step** (두 바퀴 약 106). terminal 을 뺀 변형 `teacher_mixed_noterm_v1` 은 23,087 행 · 검증 384 행 · 한 바퀴 47 step 이고, terminal 이 아닌 행은 두 파일이 같다 (행 내용 대조 일치). 학습과 검증의 겹침 0.
- python 도구 수학을 뺀 변형 `teacher_mixed_nopymath_v1` (2026-12-13, 결정 112 — `teacher_mixed/s2` 가 쓴다): `teacher_mixed_v1` 에서 `ns_tools_simple_agent` 3,565 행만 뺀 20,325 행 (calendar 9,659 · 구조화 출력 v4 8,655 · IPI 1,208 · terminal 803). 나머지 행은 원본과 순서까지 같다 (순서 유지 부분열 · 중복 0 확인), D1 OK. 검증 분할은 `teacher_mixed_v1_val` 448 행 그대로다 (python 도구 수학 64 행 포함). 유지율 어림 0.284 → 한 바퀴 ≈ 5,780 / 128 = 45 step (두 바퀴 90). 남는 그룹의 몫 어림: calendar 59% · 구조화 출력 v4 22% · terminal 13% · IPI 5%.
- 유지율은 벌점 전 보상으로 낸 값이다. IPI 는 학습의 "빈 최종 답" 벌점이 통과 롤아웃의 약 4% 를 0 으로 만들어 (평균 0.963 → 0.918) 전부 통과 그룹의 상당수가 갈린 그룹이 된다 — 실제 유지율은 위 값보다 높다 (미측정).
- 행마다 `pool_key` (`<풀>:<원천 인덱스>`) 를 실어 그룹 기록 (`rollout_groups.jsonl`) 에서 풀별로 집계한다. IPI 행은 `max_output_tokens` 4,096 (원본), terminal 행은 8,192 (프로파일 때의 상한) 를 갖는다 — 학습은 min(행의 값, 레시피 상한) 을 쓴다.
- **terminal 피벗 선별** (문자열 유사도 0.7, 프로파일 `term_profile_v1.json` 8 회 · 재판정 `term_profile_judge_v2.json` 의 표지): 원천 31,111 → 8 회 중 1 ~ 7 회 통과 7,703 → 대조 행 제외 7,372 → 명령 행 5,366 (완료 선언 정답 행 2,006 은 따로) → 빈 대기 · 재실행 · sleep 정답 제외 4,272 → 직전 명령 반복 · 근접 정답 제외 3,328 → 같은 관측 단서 제외 3,304 → 정답 키 입력 중복 제거 2,781 → 프롬프트 ≤ 32,768 토큰 2,707 → 검증 과제 (30 개) 제외 2,598 → **무작위 800 + 완료 선언 정답 행 3 = 803 행 (389 과제)**.
  완료 선언 정답 행은 "완료 선언 출력의 양의 advantage 몫 ÷ 출력 몫" (lift) 이 1.0 이하인 동안만 넣었다 — 2% 만 넣어도 1.27 이 된다 (11-18 의 조기 완료 선언과 같은 방향). 결과 lift: 완료 선언 0.951 · 반복류 0.951 (양의 advantage 몫 3.7%, 기준 5% 이하 · lift 1.0 이하 PASS). 앞선 블렌드는 완료 선언 행 15% · lift 2.5 였다.
  임계 0.9 (공개 설정) 에서는 명령 행이 630 개만 남는다. 800 행이라는 몫 (남는 그룹의 약 11% 어림) 은 공개된 값이 없어 정한 상한이다.
- 스모크 블렌드 `teacher_mixed_smoke_v1` (368 행 · 검증 28 행) 과 기준선은 `tools/mixed_smoke.py build` 가 만든다 (`GATES.md` "MX1").

## 9. MOPD2 설계 조사 (2026-12-14, CPU · 읽기 전용, `RL_PLAN.md` 결정 114)

설계 보고의 근거다. 구성은 아직 결정 전이다 — 결정되면 `RL_PLAN.md` 결정 표에 올리고 이 절의 "초안" 을 확정값으로 바꾼다. 집계 스크립트 · 결과는 `$NRL_ROOT/p0_measure/mopd2_survey_20261214/`.

### 9.1 제공 경로 — Ultra 공개 MOPD

- 블렌드 한 파일 (85,980 행) 에 전 도메인을 넣고 agent 이름으로 teacher 를 고른다. 구성 · 라우팅은 `FRONTIER.md` "단계 설계 · teacher · 증류" 2026-12-14 행.
- 2 회 반복한다. 새 teacher 는 MOPD1 뒤의 학생에서 갈라 학습하고 다음 MOPD 에 합친다 — alpha 의 결정 59 와 같은 구조다. 2 회차의 블렌드 · 몫 · step 수는 공개 안 됨.
- 공개 블렌드에 terminal · workplace · search · tau 단일 스텝 행은 없다. SWE 는 단일 스텝 피벗 행 (15.3%) 으로만 들어간다.
- teacher 가 없는 도메인은 학생 자신 (`_teachers.general`) 이 teacher 다 (19.8%) — 그 도메인의 행동을 시작점에 묶는 역할이다.

### 9.2 teacher 현황

| 도메인 | 체크포인트 | 시작점 | 근거 수치 | MOPD2 에서 |
|---|---|---|---|---|
| General (IF · 형식 · 안전 · GenRM) | `teacher_general/hf/hf_step_00640` | SFT 2862 | MOPD1 학생이 아직 아래 — IFEval −4.5 · IFBench loose −6.4 pt (구분됨), teacher−학생 차이가 step 120 까지 줄던 중 (−0.274 → −0.120) | teacher 후보 (1 차 것을 다시 씀) |
| STEM | `teacher_stem/hf/hf_step_00735` | SFT 2862 | 학생이 teacher 를 넘음 (MMLU-Pro +2.63 · GPQA-D +5.68, 구분됨) | 학생 자신 (결정 59 (3) 의 현재 계획) |
| Code·Math | `teacher_codemath_s2r/hf/hf_step_00228` | 282 계열 | 학생과 구분 안 됨 (LCB −1.55 ± 0.90, AIME 15.0 대 15.2) | 학생 자신 (같음) |
| 도구 단일 스텝 | `teacher_tool/hf/hf_step_00400` | SFT 2862 | 에이전틱 미측정 | 학생 자신 (초안) |
| calendar · 구조화 출력 v4 · IPI | `teacher_mixed/hf_s2/hf_step_00090` | MOPD1 학생 120 | 런 안 검증 (학습에 안 쓴 행): calendar 0.258 → 0.445 · 구조화 출력 v4 0.035 → 0.324 · IPI 0.938 → 0.992. terminal 상태에서 완료 조기 선언 · 반복 증가 (`GATES.md` "TP1") | teacher (결정 114) |
| 실행형 도구 (workplace_assistant) | `teacher_workplace/hf/hf_step_00114` | MOPD1 학생 120 | 검증 545 과제 통과율 0.347 → 0.780 · τ³ airline + retail 짝 차 +3.5 pt (95% −0.15 ~ +7.3, 구분 안 됨 · 퇴행 없음), telecom 미측정 | teacher 후보 (채택 결정 없음) |
| SWE (E2E) | `teacher_swe_e2e/ckpt_s8/step_50` · `step_52` (반출 전), 반출본 `hf_s8/hf_step_00005` ~ `00045` | `hf_s6/hf_step_00035` (MOPD1 학생 계열) | 학습 과제 해결률 에폭 1 → 4 27.7 → 29.9% (+2.2 ± 1.0 pt). **학습 밖 과제 · SWE-V 는 미측정.** S7 (48 과제 × 8) 에서 `s4` step 40 · `s6` step 35 · step 60 은 구분되지 않았다 (27.8 · 28.4 · 24.7%) | **미검증 — 평가 뒤 결정** |
| terminal | 없음 | — | 단독 피벗 두 번 실패 · 혼합 teacher 도 같은 방향 | 전용 teacher 없음, 블렌드에 넣지 않는 것이 공개 블렌드와 같다 |
| Search | 없음 | — | 검색 백엔드 결재 대기 (결정 105) | 없음 |

### 9.3 쓸 수 있는 행

| 풀 | 행 | 비고 |
|---|---:|---|
| calendar | 9,659 | `teacher_mixed_nopymath_v1` 의 몫. 검증 128 은 따로 |
| 구조화 출력 v4 | 8,655 | 〃 |
| IPI | 1,208 | 공개 블렌드 몫 848 + HF 전용 360 |
| workplace_assistant | 1,255 (+ 검증 545) | 다중 턴 (모델 호출 평균 4.2 · 상한 6), 첫 턴 프롬프트 최대 5,372 토큰 |
| SWE 피벗 단일 스텝 | 3,850 (프롬프트 32,768 토큰 이하 3,005) | `teacher_swe_pivot_v1`. teacher GPU 1 장의 시퀀스 상한 65,536 때문에 프롬프트 상한 32,768 을 쓴다 (MOPD1 과 같음) |
| General (MOPD1 이 안 쓴 행) | 22,451 / 40,960 | IF 11,188 · 구조화 출력 v1 2,870 · GenRM 2,020 · jailbreak 1,355 · abstention 1,187 등 |
| STEM (〃) | 32,860 / 52,500 | mcqa 17,023 · equivalence 6,716 · reasoning_gym 5,038 · ns_tools 3,359 · rdkit 724 |
| 코드 (〃) | 14,589 / 23,843 | |
| 수학 (〃) | 20,024 / 29,278 | |
| 도구 단일 스텝 (〃) | 19,430 / 25,600 | 단일 스텝 10,727 · toolcall_schema 5,776 · swe_pivot 2,927 |

"안 쓴 행" 은 `build_mopd1_blend.py` 의 과제 키로 `mopd1_v1` (학습 + 검증) 과 대조한 값이다 (teacher 검증셋 · 중복 제외 뒤, 벤치 대조 · 길이 상한 적용 전).

### 9.4 구성 (결정 115 로 확정, 2026-12-14 빌드) — 61,440 행 = 512 × 120 step

| 슬롯 | agent | teacher | 몫 | 행 |
|---|---|---|---:|---:|
| General | IF · 구조화 출력 v1 · v3 · citation · freeform · GenRM 2 종 · multichallenge · inverse_if · abstention · jailbreak 계열 · over_refusal | General 640 | 30% | 18,432 |
| 혼합 | `calendar_simple_agent` | 혼합 s2 step 90 | 10% | 6,144 |
| 혼합 | `structured_outputs_v4_simple_agent` | 〃 | 13% | 7,987 |
| 혼합 | `indirect_prompt_injection_simple_agent` | 〃 | 2% | 1,208 (전부) |
| workplace | workplace_assistant agent | workplace step 114 | 2% | 1,255 (전부) |
| 묶기 (STEM) | mcqa · equivalence · reasoning_gym · ns_tools · rdkit | 학생 자신 (MOPD1 120) | 15% | 9,216 |
| 묶기 (코드) | code_gen | 〃 | 10% | 6,144 |
| 묶기 (수학) | math_with_judge | 〃 | 10% | 6,144 |
| 묶기 (도구) | 단일 스텝 · toolcall_schema · swe_pivot | 〃 | 8% | 4,910 |

- 고유 teacher 넷 (General 640 · 혼합 90 · workplace 114 · 학생 자신) 이면 MOPD1 에서 검증한 GPU 배치 (학습 8 · 생성 4 · teacher 4 × 1 장) 를 그대로 쓴다. SWE teacher 를 더하면 다섯이 되어 생성 3 장 · teacher 5 장으로 바뀐다 (미검증 배치).
- 1 차 도메인 행은 MOPD1 이 안 쓴 행에서 뽑는다. terminal 행은 넣지 않는다.
- 학습 설정은 MOPD1 (`mopd1_alpha.yaml`, 결정 55 ~ 58) 그대로가 기본안이다 — 512 × 1 · 120 step · lr 3e-6 · 시퀀스 평균 손실 · icepop [0.5, 2] · 이점 clip ±5 · 시퀀스 65,536 · 생성 32,768. MOPD1 실적은 14.6 시간 (step 평균 6.8 분) 이다.

**빌드 결과 (2026-12-14, `tools/build_mopd2_blend.py`, CPU).** `mopd_blends/mopd2_v1.jsonl` 61,440 행 · `mopd2_v1_val.jsonl` 256 행 · `mopd2_v1.routing.yaml` (agent 30 종) · `mopd2_v1.stats.json`.

| 슬롯 | 거른 뒤 풀 | 뽑은 행 | 몫 | 프롬프트 최대 (토큰) |
|---|---:|---:|---:|---:|
| General | 22,450 | 18,432 | 30.0% | 28,483 |
| calendar | 9,659 | 6,144 | 10.0% | 11,102 |
| 구조화 출력 v4 | 8,655 | 7,987 | 13.0% | 18,045 |
| IPI | 1,208 | 1,208 | 1.97% | 2,736 |
| workplace | 1,255 | 1,255 | 2.04% | 5,372 |
| STEM | 32,860 | 9,216 | 15.0% | ≤ 32,768 (상한 필터) |
| 코드 | 14,589 | 6,144 | 10.0% | ≤ 32,768 (상한 필터) |
| 수학 | 20,024 | 6,144 | 10.0% | ≤ 32,768 (상한 필터) |
| 도구 | 18,724 | 4,910 | 7.99% | 32,760 |

- teacher 별 행: General 18,432 · 혼합 15,339 · workplace 1,255 · 학생 자신 26,414.
- 거르기: 과제 키 중복 · teacher 검증셋 (1 차 teacher 넷 + 혼합 + workplace) · MOPD1 이 쓴 행 (General 18,509 행 제외) · 벤치 오염 (IFBench 1 행) · 렌더 프롬프트 32,768 초과 (도구 706 행).
- 자체 점검: 학습 · 검증 안 중복 0 · 학습 ∩ 검증 0 · 학습 ∩ teacher 검증셋 0 · MOPD1 사용 행 0. `verify_rl_blend.py` 구조 검사 OK. `check_alpha_recipe.py mopd2_alpha.yaml` ERROR 0 · WARN 5.
- 스모크 블렌드와 게이트 정의는 `GATES.md` "MS1 · MS2 의 MOPD2 적용".
