# alpha RL 검증 게이트 — 정본

게이트의 이름·기준·명령·결과·재실행 조건을 여기 한 곳에 둔다. 2026-10-07 에 alpha `README.md` 통합 상태표,
`NEMO_RL_SETUP.md` §1·§4.5·§4.6, `ALPHA_POSTTRAIN_PROGRESS.md` §1, Pai `STATUS.md` RL 행에 흩어져 있던 것을 합쳤다.
새 게이트 결과는 이 표의 "결과" 열에 날짜와 함께 추가한다. 해석·사고는 [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) 에 쓴다.
**게이트·스모크를 새로 만들거나 기준·측정 방식을 바꾸면 기준선 실행 전에 적대적 검토를 받는다** — "고장 난 상태에서도 PASS 할 수 있는가"
(사용자 공통 원칙 "문제 진단과 독립 검증", `problem-diagnosis` skill 부록, 2026-10-21). 검토 판정은 해당 게이트 행의 결과 열에 남긴다.

## 재실행 조건

| 바뀐 것 | 다시 돌릴 게이트 |
|---|---|
| 체크포인트 (새 `hfmodel_*`) | M1 · M2 · M3 → R1 |
| RL 반출 체크포인트를 시작점으로 (`hf/hf_step_*`, 사용자 결정 2026-10-19) | M1 · M2 · M4 → **R1** (M3 는 기록만 — R3 없는 10토큰 비교라 RL 로 라우팅이 민감해진 체크포인트에서 1.05 를 넘는다. 판정은 R3 를 켠 R1 과 반출 직전 학습 중 `token_mult_prob_error`·gen KL) |
| AlphaBridge 코드 (Megatron-Bridge fork) | M1 · M2 · M3 (`force_reconvert_from_hf: true`) |
| vLLM 플러그인 코드 | M3 · M4 → R1 |
| 레시피의 생성·라우팅 설정 (`vllm_kwargs`, `router_replay` 등) | R1 |
| 옵티마이저 설정 | R2 → R1 |
| GDN 커널 백엔드 (`ALPHA_GDN_BACKEND`) | K1 · M2 |
| RL 블렌드 파일 | D1 |
| Pai 또는 NeMo-RL 의 mcore·TE 버전, 학습 forward 설정(라우터 dtype·fusion 등) | M5 |
| chat template·토크나이저, Gym 버전·alpha Gym 서버, `openai_server_utils.py`·vLLM 서빙 계층, 레시피 `turn_end_token_id`·`chat_template_kwargs` | R3 |
| 컨텍스트 길이·CP·EP, logprob 설정(`logprob_chunk_size`·`fuse_loss`·`defer_fp32_logits`), 할당자(`PYTORCH_CUDA_ALLOC_CONF`), 옵티마이저 | R4 |
| 환경 재구축 (venv·툴킷·lock) | E1 ~ E3 |
| GDN 커널·packing 코드(mcore GDN·NeMo-RL `data.py` packing)·`ALPHA_GDN_BACKEND` | G1 |
| 레시피 (alpha GRPO 레시피 전부) | `tools/check_alpha_recipe.py` (CPU, ERROR 0 이어야 실행) |
| Gym judge 모델·롤아웃 GPU 수 (`policy.generation.colocated.resources.gpus_per_node`)·`grpo.py` 자원 배치 코드 | J1 |
| `alpha_web_search_mcqa` 플러그인 · 설정, 검색 객관식 행 파일 (블렌드), Tavily 키 · 요금제 | WS1 (CPU). `tools/web_search_probe.py` · `wsm/run_wsm_probe.sh` 를 바꾸면 자가 시험 + `DRY=1` 예행 |

## 모델 정합성 (M)

| # | 게이트 | 도구 | 기준 | 결과 |
|---|---|---|---|---|
| M1 | 가중치 라운드트립 HF→mcore→HF | `tools/verify_bridge_roundtrip.py` | 텐서별 `max_diff==0.0` + 양방향 커버리지 (`A_log` 만 문서화된 dtype 예외) | 2026-08-13 base **14,181/14,181** · 2026-10-06 agentic iter2400 **14,181/14,181** · 2026-10-08 agentic iter2862 **14,181/14,181** · 2026-10-19 RL 반출 `teacher_codemath2/hf_step_00282` **PASS** (`$NRL_ROOT/gates/codemath2_step282`, MOPD1 학생 재사용 2026-11-10) · 2026-11-12 RL 반출 `mopd1/hf/hf_step_00120` **PASS** (`$NRL_ROOT/gates/mopd1_step120`) |
| M2 | forward 로짓 패리티 (mcore vs Pai 검증 HF 참조) | `tools/verify_forward_parity.py` + `tools/gen_hf_reference_logits.py` | 영/한/887토큰 3종 argmax 일치 + cos ≥ 0.99. 참조 (bf16) 의 최댓값이 정확히 같은 토큰이 2 개면 어느 쪽이든 일치, 3 개 이상이면 퇴화한 참조로 FAIL (2026-11-27, M4 와 같은 규칙 · 허용 폭 없음). top5 일치 · `KL(HF\|\|mcore)` · 로짓 이동은 출력만 한다 (도구는 처음부터 top5 를 판정에 쓰지 않았다) | 2026-08-13 cos ≥ 0.99988 · 2026-08-18 FlashQLA 활성 3종 PASS (TileLang 실행 확인) · 2026-10-06 iter2400 argmax 3/3, cos ≥ 0.99984 · 2026-10-08 iter2862 argmax 3/3, cos ≥ 0.99980 · 2026-10-19 RL 반출 `teacher_codemath2/hf_step_00282` **PASS** (`$NRL_ROOT/gates/codemath2_step282`, MOPD1 학생 재사용 2026-11-10) · 2026-11-12 RL 반출 `mopd1/hf/hf_step_00120` argmax 3/3, cos ≥ 0.99937 **PASS** |
| M3 | mcore→vLLM refit (토큰별 logprob) | upstream `tools/refit_verifier.py` (우리 수정 `1eca2f383`) | mean(exp\|Δ\|) = mult_prob_err < 1.05 | 2026-08-13 mean diff 0.020 / max 0.122 (≈1.02) · 2026-10-06 iter2400 **1.0293** · 2026-10-08 iter2862 **1.0228** (mean diff 0.022 / max 0.111) · 2026-10-19 RL 반출 `teacher_codemath2/hf_step_00282` **FAIL 1.07** (mean diff 0.068 / max 0.159, 10토큰 중 8개 0.03~0.16) — 진단 (같은 날 08:43~09:11): 대조군 iter2862 재실행 **1.025** (0.0249, 환경 변화 없음) · step_282 재실행 0.0558 (≈1.057, 재현) · 같은 ckpt 의 R1(R3 켬) **KL 0.0010 × 3 · mult_prob_err 1.018 · \|d\|>1 토큰 0**. 결론: M3(R3 없음, 10토큰)의 초과는 RL 로 라우팅 경계가 민감해진 체크포인트의 성질이고 refit 경로 결함이 아니다 (KNOWN_ISSUES 10-16). 사용자 결정 2026-10-19: RL 반출 시작점은 M3 대신 R1 로 판정 (재실행 조건 표) |
| M4 | vLLM 단독 서빙 (디스크 직접 로드) | `tools/verify_vllm_serving_parity.py` | 전체 vocab(163,968) next-token 분포: 3종 argmax 일치 + cos ≥ 0.99 (KL 은 보고) | 2026-08-24 argmax·top5 일치, cos ≥ 0.99997, KL(HF‖vLLM) ≤ 0.0013 · 2026-10-08 iter2862 argmax 3/3 (top5 1/3), cos ≥ 0.99995, KL ≤ 0.0074 — KL 이 8월보다 크고 원인은 미확인 (GDN 상태를 fp32 로 바꿔도 같은 값). RL 경로 정합은 R1 이 본다 · 2026-10-19 RL 반출 `teacher_codemath2/hf_step_00282` **PASS** (`$NRL_ROOT/gates/codemath2_step282`, MOPD1 학생 재사용 2026-11-10) · 2026-11-12 RL 반출 `mopd1/hf/hf_step_00120` argmax 3/3, cos ≥ 0.99993, KL ≤ 0.0081 **PASS** |
| M5 | SFT 엔진(Pai Megatron-LM-251125) ↔ RL 엔진(NeMo-RL mcore) forward·gradient 동등성 | `tools/engine_parity_{pai,nemorl,hf,compare}.py` (+ `engine_parity_common.py`) | Pai↔NeMo-RL 거리가 bf16 노이즈 바닥 이내. 바닥은 두 기준선으로 잰다: HF 를 제3 구현으로 둔 삼각측량, 같은 Pai 엔진에 라우터 dtype 만 바꾼 섭동 런 | 2026-10-07 iter2400 **PASS** (아래 표) |

M2 의 참조 로짓은 **Pai 환경(transformers 4.57)** 에서 만든다 — `modeling_alpha.py` 가 transformers 5.x 와 비호환(OutputRecorder)이다.
M1·M2 는 반드시 **함께** 돌린다. zero-centered RMSNorm 델타는 M1 을 통과하고 M2 에서만 잡힌다 (`archive/KNOWN_ISSUES_2026-08_10-07.md`).

**M5 상세 (2026-10-07, sub1 8-GPU, EP8, 고정 배치 2×2048 토큰, 같은 iter2400 가중치).**
두 엔진은 모델 클래스와 파라미터 이름이 다르다(Pai MambaModel 48층 + megatron_patch GDN, NeMo-RL GPTModel 24층 + mcore GDN).
그래서 텐서를 이름이 아니라 가중치 비트의 정수 해시 지문으로 짝짓는다. 판정은 절대 임계가 아니라 기준선 비교다.
MoE·bf16 에서는 같은 엔진끼리도 gradient cos 가 0.98 근처에서 포화한다 (`archive/KNOWN_ISSUES_2026-08_10-07.md` 2026-10-07 엔진 동등성 항목).

| 지표 | Pai ↔ NeMo-RL | 노이즈 기준선 |
|---|---|---|
| loss | 2.41961 / 2.41911 (상대 차 2.1e-4) | HF 2.41863 · 섭동 런 상대 차 1.1e-3 |
| 토큰 logprob mean\|Δ\| | **0.0673** | HF↔Pai 0.0686 · HF↔NeMo-RL 0.0685 · 섭동 0.0677 — 세 구현이 서로 같은 거리 |
| k3 KL (위치 구간별) | 0.0076 (0.0063~0.0085, 위치에 따라 커지지 않음) | 섭동 0.0079 |
| gradient cos 중앙값 | embedding 0.987 · output 0.998 · experts 0.982 · GDN 0.994~0.995 · shared experts 0.991 | 섭동 0.984 · 0.998 · 0.986 · 0.994 · 0.990 |
| 층별 gradient norm 비율 | 1.000~1.008 (embedding 만 1.023) | 섭동 0.989~0.999 |
| 비교 범위 | 9,459/9,495 텐서, 파라미터의 97.2% | GDN `in_proj`·`conv1d` 36개는 결합 레이아웃이 달라 제외(그 layernorm 은 비교). router 는 RL 동결이라 grad 없음 |
| peak 메모리 | Pai 30.7 GB · NeMo-RL 32.2 GB | — |

M5 의 KL 은 고정 배치 teacher-forced 값이고 R1 의 KL 은 모델 자신의 롤아웃 샘플 값이다. 측정 분포가 달라 두 수치를 직접 비교하지 않는다.
미검증 범위: 시퀀스 2048·CP1 만 봤다. packing·CP 경로의 수치 동등성은 열려 있다 (`STATUS.md`).
산출물·실행 스크립트: `$NRL_ROOT/gates/engine_parity_iter2400/` (`run_{pai,nemorl,hf}_sub1.sh`, `report.json`, 섭동 기준선 `report_pai_vs_pai_router_bf16.json`). 랭크별 로짓 덤프(9.4 GB)는 2026-10-07 판정 기록 뒤 삭제했다 (`report*.json`·로그·스크립트는 남김).

```bash
# 공존 환경(SETUP.md §1)에서는 앞에 $NRL_ROOT/clean_run.sh, uv 는 $NRL_ROOT/bin/uv, 끝에 </dev/null
uv run --locked --extra mcore python examples/configs/alpha/tools/verify_bridge_roundtrip.py --hf-path <hfmodel_00NNNNN>
# M2 참조 로짓 (Pai 환경, 시스템 python):
LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:/usr/local/cuda-12.8/targets/x86_64-linux/lib" \
    python3 examples/configs/alpha/tools/gen_hf_reference_logits.py --hf-path <hfmodel_00NNNNN> --out <ref.pt>
uv run --locked --extra mcore python examples/configs/alpha/tools/verify_forward_parity.py --hf-path <hfmodel_00NNNNN> --ref <ref.pt>
uv run --locked --extra mcore python3 tools/refit_verifier.py --model_name <hfmodel_00NNNNN>
uv run --locked --extra vllm python examples/configs/alpha/tools/verify_vllm_serving_parity.py --hf-path <hfmodel_00NNNNN> --ref <ref.pt>
```

## RL 실행 (R)

| # | 게이트 | 도구 | 기준 | 결과 |
|---|---|---|---|---|
| R1 | GRPO Generation KL (rollout vLLM vs 학습 mcore), 8-GPU 1노드 | `grpo_alpha_smoke.yaml` (Muon 은 `grpo_alpha_smoke_muon.yaml`), 진단 `tools/analyze_rollout_logprob_gap.py` | step 1·2·3 의 `Generation KL Error` < **0.001** (2026-11-25 사용자 결정 — 그 전 기록은 0.002 기준으로 판정한 것이다. 아래 "기준의 출처") | 2026-10-06 iter2400: 기본 0.0042 FAIL → R3 0.0026 → **R3 + GDN 상태 fp32 Adam 0.0015/0.0013/0.0014 PASS · Muon 0.0015/0.0013/0.0013 PASS** · 2026-10-08 iter2862 Muon **0.0014/0.0013/0.0013 PASS** · 2026-10-11 `vllm_kwargs.gdn_prefill_backend: triton` + 학습 `NCCL_MAX_NCHANNELS=16` 재실행 (본 런 `main2r3` 의 `ckpt/step_40` 재개 step 41·42·43, 32K 생성·CP8·packing) **0.00177/0.00180/0.00198 PASS** · 마스킹 0/0/0 (이전 step 21~40 은 0.00177~0.00193) · 2026-10-19 RL 반출 `teacher_codemath2/hf_step_00282` (Muon) **0.0010/0.0010/0.0010 PASS** · mult_prob_err 1.018 · 위치별 평탄 · \|d\|>1 토큰 0 · 2026-11-12 RL 반출 `mopd1/hf/hf_step_00120` (Muon) **0.0006/0.0007/0.0006 PASS** (M3 기록 mean diff 0.053 / max 0.219) |
| R2 | Muon 실적용 (워커와 같은 setup 경로로 옵티마이저 직접 검사) | `tools/verify_muon_optimizer.py` | 4항목 전부 PASS: Muon·Adam 클래스 공존 · 파라미터 분배 · qkv 4-way split · 하이퍼파라미터 레시피 일치 | 2026-10-06 PASS — TensorParallelMuon 15.34B · Adam 0.67B · qkv 4-way · extra_scale 0.2 · nesterov · router 동결(RL 기본) |
| R3 | chat 렌더 패리티 — RL 프롬프트 토큰 ID 가 SFT 변환기(`build_alpha_sft_idxmap.py`)의 학습 토큰 ID 와 정확히 같은가 (CPU) | `tools/verify_chat_render_parity.py` | 경로별 토큰 ID 완전 일치 | 2026-10-07: 네이티브 GRPO **PASS** · Gym 멀티턴 경로 **부분** — 턴 경계 수정 반영, `strict` 유지 미구현 (아래 표) · **2026-11-25 재실행** (alpha 모델 서버 플러그인 변경, `RL_PLAN.md` 결정 78; `--ckpt results/alpha/mopd1/hf/hf_step_00120`): P0 22/0 · P1 12/0 · P2 22/0 · P4 0/40 · P5 8/32 · P6 36/4 — 10-07 표와 같음 (산출물 `$NRL_ROOT/p0_measure/r3_render_20261125b/`). 도구의 기본 `CKPT` 경로는 스토리지 정리로 없어져 `--ckpt` 를 줘야 한다 (없으면 stage-sft 가 종료 2) |
| R5 | 학습 처리량·recompute 변형 (`tools/measure_train_memory.py --samples-per-dp N --recompute ...`) | 같은 도구 | 정상 상태(3번째 스텝) 처리량·peak. 판정 게이트가 아니라 기준선 | 2026-10-07 부분 실행: 128K/CP8 full **33.4K tok/s**·peak 57.2 GB, selective 전 변형 OOM (`RLVR_READINESS.md` §5). 나머지는 첫 RLVR 런 뒤 (사용자 지시) |
| R4 | 학습 스텝 메모리 실측 — NeMo-RL 실제 학습 경로(`MegatronPolicyWorkerImpl.train` + `ClippedPGLossFn` + Muon step), 학습 전용 노드 가정(vLLM 없음) | `tools/measure_train_memory.py` | 80 GB 안에 2 스텝 완주 (1 스텝째 Muon momentum 지연 할당 포함) | 2026-10-07 sub1: 1노드 **128K/CP8 OK**, 단 `expandable_segments` 필요 (아래 표) · 2026-10-21 적대적 검토(원본 하네스 `e2a777d86` 대상 보정 시험): **보완 필요** — 10-07 에 드러난 두 결함(없는 `loss` 키 · 워밍업 처리량)을 다시 찾음. 지금 하네스에도 남은 것: 합성 `prev_logprobs`(−U(0,1), ratio ≈ e⁻¹¹ 라 기울기가 거의 0) · reference 모델·logprob 패스 없는 스텝 순서 · torch 할당기 밖 메모리 미측정 — 다음 R4 재실행 전에 보완하고 다시 검토한다 |

R1 의 step 1 은 갱신 전 가중치라 옵티마이저와 무관하고, step 2·3 은 갱신 후 refit 경로까지 본다.
mcore 는 Muon 경로 로그를 기본 설정에서 숨기므로 GRPO 런 로그만으로는 Muon 적용을 증명할 수 없다 → R2 가 필요하다.
게이트 산출물: `$NRL_ROOT/gates/<ckpt>/`.

**R3 상세 (2026-10-07, iter2400 토크나이저, 케이스 12종: 단일 턴 3 · 비도구 멀티턴 2 · 도구 3 · 실제 SFT 행 2 · 실제 RL 블렌드 행 2).**
경로마다 실제 코드를 호출한다(서버·엔진 없이). 멀티턴은 "모델이 SFT 정답 토큰을 그대로 냈다"고 가정하고 Gym 이 다음 요청을 만드는 과정을 재생한다.

| 경로 | MATCH / MISMATCH | 판정 |
|---|---|---|
| P0 SFT 자기 일관성 (`add_generation_prompt`) | 22 / 0 | PASS |
| P1 NeMo-RL 네이티브 GRPO 데이터 프로세서 | 12 / 0 | PASS — 생성 시작점(`<think>`)·정지 토큰 {0, 3} 도 SFT 와 같음 |
| P2 transformers 4.57 · 5.5 · 5.8 교차 전체 렌더 | 22 / 0 | PASS |
| P4 Gym → vLLM + `replace_prefix_tokens` (수정 전, 경계 = EOS 0) | 0 / 40 | FAIL — 2번째 호출부터 전부 (`archive/KNOWN_ISSUES_2026-08_10-07.md` 2026-10-07 턴 경계) |
| P5 위 + `turn_end_token_id=3` (실제 패치 호출) | 8 / 32 | 도구 정의 차이만 남음 |
| P6 위 + 도구 정의 보정 시뮬레이션 (`strict` 복원 · `None` 키 제거) | 36 / 4 | 남은 4건은 c3b(도구 없는 멀티턴 롤아웃의 이전 reasoning 복원) — 구조적, 현 블렌드 영향 없음 |

P6 의 도구 정의 보정은 아직 **시뮬레이션**이다. `strict` 유지(사용자 결정 2026-10-07)를 구현한 뒤 P6 을 실경로로 다시 돌린다.
미검증 범위: vLLM 서버를 띄우지 않았다. SWE·terminus 등 개별 에이전트 하니스의 메시지 조립은 보지 않았다.
산출물: `$NRL_ROOT/gates/render_parity_iter2400/` (`run_full/` 수정 전, `run_patched/` 수정 후, `REPORT.txt`, `strict_survey.py`).

**R4 상세 (2026-10-07, sub1 8×80 GB, EP8 · TP1 · DP = 8/CP, 합성 배치 1 샘플/DP, Muon 레시피, R3 끔, 2 스텝).**
CP>1 은 NeMo-RL 이 packing 을 요구해 `sequence_packing.enabled: true`(`train_mb_tokens` = 길이)로 쟀다.

| 길이 / CP | rank 당 토큰 | 할당자 | chunk | peak alloc | peak reserved | 결과 |
|---|---|---|---|---|---|---|
| 32K / 2 | 16K | 기본 | 없음 | — | — | OOM (Triton) |
| 16K / 2 | 8K | 기본 | 2048 | 50.7 GB | 60.7 GB | OK |
| 64K / 8 | 8K | 기본 | 2048 | 50.7 GB | 60.8 GB | OK |
| 96K / 8 | 12K | 기본 | 2048 | 54.0 GB | 67.6 GB | OK |
| 32K/2 · 64K/4 · 128K/8 | 16K | 기본 | 2048 | — | — | OOM (Triton) |
| 128K / 8 | 16K | **expandable_segments** | 2048 | 57.2 GB | 59.5 GB | **OK** · 2 스텝째 8.7 s |
| 128K / 8 | 16K | **expandable_segments** | 1024 | 53.4 GB | 55.7 GB | **OK** · 2 스텝째 8.5 s |

"chunk" = `policy.logprob_chunk_size`(+ `sequence_packing.fuse_loss: true`, Ultra 레시피 값). 고정 바닥(가중치·grad·Muon 상태)은 27.0 GB 다.
나머지는 RL loss 의 logprob backward 가 차지한다. OOM 원인은 총량이 아니라 단편화다 (`archive/KNOWN_ISSUES_2026-08_10-07.md` 2026-10-07 메모리 항목).
미검증 범위: vLLM 동거(colocated), R3 켠 상태, 실제 데이터 분포, ES 가 refit 시간에 주는 영향, packing+CP 의 KL 수치.
결과 JSON 의 `loss: NaN` 은 하네스 키 오류다(워커 반환 키는 `global_loss`). 그래서 R4 는 loss·grad norm 유한성을 확인하지 않았다 (`archive/KNOWN_ISSUES_2026-08_10-07.md` 2026-10-07, G0 에서 수정).
산출물: `$NRL_ROOT/gates/train_memory/` (`mem_*.json`·`.log`, 런처 `run_mem_sub1.sh`, 스냅샷 분석 `analyze_snapshot.py`).

```bash
cd NeMo-RL && $NRL_ROOT/clean_run.sh $NRL_ROOT/bin/uv run --locked python examples/run_grpo.py \
  --config examples/configs/alpha/grpo_alpha_smoke.yaml policy.model_name=<hfmodel_00NNNNN> logger.log_dir=<dir> </dev/null
python examples/configs/alpha/tools/analyze_rollout_logprob_gap.py <dir>/exp_*/train_data_step*.jsonl   # CPU
$NRL_ROOT/clean_run.sh $W/bin/python -m torch.distributed.run --nproc_per_node 8 \
  examples/configs/alpha/tools/verify_muon_optimizer.py --config examples/configs/alpha/grpo_alpha_smoke_muon.yaml </dev/null
# R3 (CPU, 5개 인터프리터를 단계별로 호출):
CUDA_VISIBLE_DEVICES="" python3 examples/configs/alpha/tools/verify_chat_render_parity.py run --out <dir> --ckpt <hf 체크포인트>   # 종료 1 이 기준선이다 (P4 · P5 는 수정 전 경로를 일부러 잰다) — 경로별 MATCH / MISMATCH 수를 R3 상세 표와 대조한다
# R4 (8 GPU, 조건 하나당 1회). whitelist 밖 환경변수는 clean_run.sh 뒤 /usr/bin/env 로 넘긴다 (원장 #23):
$NRL_ROOT/clean_run.sh /usr/bin/env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $W/bin/python -m torch.distributed.run \
  --nproc_per_node 8 examples/configs/alpha/tools/measure_train_memory.py --config examples/configs/alpha/grpo_alpha_smoke_muon.yaml \
  --seq-len 131072 --cp 8 --logprob-chunk-size 2048 --fuse-loss --out mem.json </dev/null
# M5: $NRL_ROOT/gates/engine_parity_iter2400/run_{pai,nemorl,hf}_sub1.sh 실행 뒤
#     <NeMo-RL venv python> examples/configs/alpha/tools/engine_parity_compare.py --pai-dir <pai> --nemorl-dir <nemorl> --out report.json
```
GPU 게이트 런처는 기동 직전에 GPU 점유를 검사한다. 한 장이라도 1 GiB 이상 쓰이면 중단한다 (원장 #25).

### R1 2×2 — R3 × 학습 라우터 정밀도 (2026-11-25, `$NRL_ROOT/gates/r3_router_20261125/`)

10-06 의 R3 결정 실험은 학습 라우터 fp64 · 고정 (`grpo_math_1B.yaml` 상속), vLLM 플러그인 라우터 fp32 였고, R3 의 효과 (0.0042 → 0.0026) 는 GDN 상태 bf16 에서 쟀다 (그때 로그로 확인) — "R3 끔 + 상태 fp32" 와 "학습 라우터 fp32" 는 재지 않았다. 그 빈칸을 R1 로 메웠다. 공통: 체크포인트 `mopd1/hf/hf_step_00120` · GDN 상태 fp32 · 라우터 고정 · commit `d6422627b`~`10b60024f`.

| 런 | R3 | 학습 라우터 | KL step 1 / 2 / 3 | 그때 기준 0.002 | 새 기준 0.001 |
|---|---|---|---|---|---|
| K0 | 켬 | fp64 (지금 기본값) | 0.00062 / 0.00062 / 0.00058 | PASS | PASS |
| K1 | 켬 | fp32 | 0.00061 / 0.00063 / 0.00057 | PASS | PASS |
| K2 | 끔 | fp64 | 0.00150 / 0.00149 / 0.00139 | PASS | **FAIL** |
| K3 | 끔 | fp32 (Ultra 방식) | 0.00151 / 0.00153 / 0.00135 | PASS | **FAIL** |

- 네 런의 step 1 롤아웃은 128/128 시퀀스가 비트 단위로 같다 (롤아웃측 logprob 도 같다) — 같은 토큰 위에서 학습측만 비교한 값이다. 두 노드 (K2 sub1 · K3 main1) 도 같은 롤아웃을 낸다.
- **R3 를 빼면 KL 이 2.4 배** — 프롬프트 48 개 짝 비교 (`tools/judge_prefix_cache_gate.py --pair`) 로 생성 위치 [0,256) 의 k3 +0.00117 (z 19~20), [0,2048) +0.00095 (z 24), \|d\| > 0.5 토큰 비율 +0.07%p (z 15). 기준은 넘지 않지만 여유가 25% 다.
- **학습 라우터 정밀도는 영향이 없다** — R3 켬: fp32 − fp64 z −0.04 / +0.83 / −1.45, R3 끔: z +0.95 / +0.04 / −0.45. expert 뒤집힘의 원인이 라우터 계산 정밀도가 아니라 입력 hidden state 차이라는 10-06 진단과 일치한다.
- 같은 토큰 위에서도 학습측 logprob 은 런마다 다르다 (K1 대 K0: \|Δ\| > 1e-3 34% · > 0.1 1.4 만 토큰 · 최대 1.0; 평균 KL 은 같다) — 학습측 런 간 비결정의 크기이고, R1-L 의 같은 조건 반복이 이 바닥을 잰다.

**기준의 출처와 변경 (2026-11-25)**: 사용자 결정 2026-11-25 15:36 "기준을 1e-3 으로 낮춰" — R1 · R1-L 의 KL 기준은 이제 **0.001** 이다 (`RL_PLAN.md` 결정 80). 실제 런의 첫 step 판정 (G5 · G7 · G8 · J1 · JG1 · MS1 · MS2 행의 "KL < 0.002") 에도 같은 값을 쓸지는 미결이다 — 11 월 실제 런 (R3 켬) 의 step KL 중앙값이 0.0008 ~ 0.0010 이라 그대로 옮기면 경계에 걸린다 (아래 표). 그전 기준 0.002 의 경위: 이 값의 근거는 기록돼 있지 않다 — 2026-08 준비 문서 (`archive/POSTTRAIN_PREP_2026-08.md`) 에 "Generation KL < 0.002" 로 처음 나오고 유도 과정이 없다. upstream 의 안내는 더 엄하다: `docs/guides/grpo.md` "KL Divergence Error" — "values below 1e-3 considered acceptable. Investigate any metric that shows spikes above this threshold" (출처 논문 *When Speed Kills Stability* 의 경험값 약 1e-3), `docs/guides/dtensor-tp-accuracy.md` — `token_mult_prob_error` 1.05 초과는 프레임워크 결함 의심. 즉 0.002 는 "고장 경보" 로 쓰인 값이고 (10-06 의 0.0042 를 잡았다), "이 아래면 비용이 없다" 는 뜻이 아니다.

| 같은 토큰 위의 비교 (2×2 덤프) | R3 켬 (K0) | R3 끔 (K3) |
|---|---|---|
| Generation KL (k3 평균) | 0.00060 | 0.00145 (upstream 허용 1e-3 초과) |
| `token_mult_prob_error` (평균 exp\|d\|) | 1.0125 | 1.0207 |
| \|d\| > 0.5 토큰 | 0.009% (110 개) | 0.075% (878 개) |
| IS 비율 exp(d) 가 [0.8, 1.25] 밖인 토큰 | 0.295% | 1.188% |
| 시퀀스 logprob 합 오차 Σd 의 표준편차 | 2.28 | 3.70 |
| 생성 위치별 KL [0,256) · [256,1024) · [1024,2048) · [2048,4096) | 0.00055 · 0.00063 · 0.00061 · 0.00060 | 0.00172 · 0.00158 · 0.00145 · 0.00134 (위치 누적 없음) |
| 시퀀스 마스킹 (`seq_logprob_error_threshold` 2) | 0 / 384 | 0 / 384 |

| 11 월 실제 런 (R3 켬, 로그의 step KL — 소수 4 자리) | step 수 | 중앙 | p90 | 최대 | 0.001 초과 step |
|---|---|---|---|---|---|
| `teacher_workplace/w1r` (11-19) | 76 | 0.0010 | 0.0010 | 0.0010 | 0% |
| `teacher_workplace/w1` (11-19) | 38 | 0.0010 | 0.0011 | 0.0011 | 11% |
| `teacher_terminal_pivot_judge/j1` (11-17) | 68 | 0.0009 | 0.0010 | 0.0010 | 0% |
| `teacher_terminal_pivot/p2` (11-15) | 200 | 0.0008 | 0.0009 | 0.0010 | 0% |
| `teacher_swe_pivot/p1` (11-13) | 120 | 0.0008 | 0.0009 | 0.0009 | 0% |
| `mopd1/s3` (11-11) | 120 | 0.0009 | 0.0011 | 0.0013 | 18% |
| `mopd1/s2` (11-10) | 43 | 0.0018 | 0.0018 | 0.0023 | 100% |

### R1-L — prefix cache 적중이 실제로 일어나는 R1 변형 (2026-11-25)

R1 은 프롬프트가 약 50 토큰이라 prefix cache 가 한 번도 적중하지 않는다 (엔진 로그 적중률 0.0% — 10-06 · 11-12 · 11-25 K0 전부; alpha 의 캐시 블록은 GDN 상태 fp32 에서 1,056 토큰이고 align 모드는 블록 경계에서만 상태를 캐시한다). 그래서 캐시 적중 경로와 그 위의 R3 경로 재생은 학습 스택에서 검증된 적이 없다. R1-L 이 그 구멍을 메운다.

| 항목 | 내용 |
|---|---|
| 지키는 것 | ① 캐시 적중 경로 (블록 경계에서 복원한 GDN 상태 · KV 재사용) 가 롤아웃 logprob 을 바꾸지 않는다 ② R3 를 켠 채 캐시된 토큰의 경로 행이 온전히 학습으로 간다 ③ 두 후보 설정 — A (R3 유지) · B (R3 끔 + 학습 라우터 fp32, Ultra 방식) — 의 KL |
| 명령 | `$NRL_ROOT/gates/prefix_cache_<날짜>/run_l.sh withB\|noB` — R1 과 같은 명령 · 레시피 (`grpo_alpha_smoke_muon.yaml`) 에 오버라이드만 더한다 |
| R1 과 다른 점 | 프롬프트 틀 `tools/gate_assets/long_prefix_prompt.txt` (문제 → 긴 참고 자료 → 문제; 프롬프트 3,400 토큰대 = 블록 3 개, 서로 다른 문제의 공유 구간 12 토큰) · 시퀀스 상한 7,168 · 엔진 인자를 학습 레시피와 같게 (chunked prefill · `max_num_batched_tokens` 16384 · `max_num_seqs` 256 · `gdn_prefill_backend` triton) · prefix caching 명시 · `RAY_DEDUP_LOGS=0` |
| 런 | `LA_off` · `LA_on` · `LA_off2` (같은 조건 반복) · `LB_off` · `LB_on` · 음성 대조 `NC_zero` · `NC_shift` · `NC_trunc` (반드시 잡혀야 함) · `NC_state` (검출 한계 참고) |
| 판정 | `tools/judge_prefix_cache_gate.py <gate_dir> --mode withB\|noB` (CPU). 유효성: rc 0 · KL 줄 정확히 3 개이고 덤프 재계산과 일치 · 엔진의 캐시 켬/끔 표지 · **엔진 8 개 각각 step 마다 적중률이 기대값과 "한 블록 덜 적중" 의 중간 이상** · 결함 주입 표지. 통과: KL < 0.001 (R1 기준 — 11-25 15:36 에 0.002 에서 낮춤, 그 시점에 R1-L 결과는 아직 없었다) + 캐시 켬 − 끔의 프롬프트 단위 짝 비교 (48 개) 세 통계가 모두 z < 2.33 — 생성 위치 [0,256) 의 k3 · [0,2048) 의 k3 · \|d\| > 0.5 토큰 비율 + (A) R3 경로 누락 경고 0 줄 + 음성 대조 3 개가 잡힘 |
| 음성 대조 | `tools/gate_assets/fault_inject/sitecustomize.py` — `PYTHONPATH` + `ALPHA_GATE_FAULT` 로 음성 대조 런에서만 설치된 vLLM 을 메모리에서 고친다 (운영 코드 · 플러그인 불변). `state_zero` · `state_scale:1.01` (GDN prefill 이 이어받는 상태) · `routes_trunc:8` · `routes_shift:3168` (`RoutedExpertsManager.get`) |
| 못 보는 것 | 단일 턴이라 캐시 블록이 전부 prefill 산출물이고 깊이가 하나다 (디코드 중에 만든 블록 · 부분 적중 · 연쇄 적중 없음) · sync · eager · colocated (async · CUDA graph · in-flight 갱신 아님) · 캐시 축출 · 슬롯 재사용 뒤의 낡은 경로 행 · async 경로에서 `reset_prefix_cache()` 가 실행 중 요청이 있으면 False 를 돌려주는데 반환값을 아무도 보지 않는다 → 엔진 단독 2 턴 시험과 실제 SWE 런의 첫 step 으로 본다 |
| 적대적 검토 | 2026-11-25 1 차 **보완 필요** — 고장 나도 통과하는 경로 4 개 (모든 요청이 같은 블록을 타 요청 간 뒤섞임이 안 보임 · R3 누락은 오류가 아니라 경고 + 조용한 대체 · 절대 기준 0.002 는 기준선 0.0006 의 3 배까지 통과시키고 앞부분 오차가 희석됨 · Ray 로그 합치기가 엔진별 적중률을 가림) + 작은 것 5 개 → 전부 반영. 2 차 **보완 필요 (판정기만)** — 음성 대조를 캐시 끔 기준선에 대어 채점 · 같은 조건 반복은 step 1 롤아웃이 비트 동일이라 표준오차 0 → NaN → 반영 (민감도는 `LA_on` 대비 · A/A 는 step 2·3 · step 1 은 토큰 동일성 보고 · `state_zero` 를 필수 음성 대조로). 실행기는 2 차에서 수정 사항 없음. 3 차 (판정기만) **보완 필요** — 필수 런이 빠져도 있는 항목만으로 PASS 가 나옴 · 경로만 건드리는 음성 대조의 step 1 토큰 동일성을 보고만 하고 강제하지 않음 · 엔진 표지 줄 수를 세지 않음 → 반영 (`--mode withB\|noB` 의 필수 항목이 빠지면 FAIL · 토큰이 다르면 그 런 무효 · 표지 8 줄 이상). 통계 · NaN 처리 · 적중률 문턱 · 파서는 K 매트릭스 로그로 확인됨 |

**R1-L 결과 (2026-11-25 15:32 ~ 17:10, `$NRL_ROOT/gates/prefix_cache_20261125/`, 체크포인트 `mopd1/hf/hf_step_00120`, commit `cd8c1f55f`, 판정기 `--mode withB` → `judge.txt` · `judge.json`)**

| 런 | R3 | 캐시 | KL step 1 / 2 / 3 | 엔진 8 개 적중률 (step 별 최소 ~ 최대) | 유효성 |
|---|---|---|---|---|---|
| `LA_off` | 켬 | 끔 | 0.00063 / 0.00060 / 0.00057 | 0.0% | 통과 |
| `LA_on` | 켬 | 켬 | 0.00061 / 0.00059 / 0.00058 | 85.7 ~ 92.9% (문턱 약 66%) | 통과 · R3 경로 누락 경고 0 줄 |
| `LA_off2` (같은 조건 반복) | 켬 | 끔 | `LA_off` 와 step 1 토큰 128/128 · 학습측 logprob 까지 동일 | 0.0% | 통과 |
| `LB_off` | 끔 | 끔 | 0.00154 / 0.00150 / 0.00138 | 0.0% | KL 기준 0.001 FAIL |
| `LB_on` | 끔 | 켬 | 0.00148 / 0.00152 / 0.00139 | 87.8 ~ 92.9% | KL 기준 0.001 FAIL |
| `NC_zero` (복원 상태 0) | 켬 | 켬 | 0.0014 / 0.0020 / 0.0014 | — | 결함 주입 확인 |
| `NC_shift` (접두사 expert 번호 +1) | 켬 | 켬 | 0.0385 / 0.0715 / 0.0350 | — | 결함 주입 확인 · step 1 토큰은 `LA_on` 과 128/128 동일 |
| `NC_trunc` (경로 행 끝 8 개 누락) | 켬 | 켬 | 4.170 / 4.168 / 4.349 | — | 결함 주입 확인 · 누락 경고 24 줄 |
| `NC_state` (복원 상태 × 1.01) | 켬 | 켬 | 0.0006 / 0.0006 / 0.0006 | — | 결함 주입 확인 |

| 판정 | 결과 | 근거 (프롬프트 단위 짝 비교, z 는 [0,256) · [0,2048) · \|d\| > 0.5 순) |
|---|---|---|
| A/A 보정 | PASS | step 2·3: z −0.92 / −0.11 / +0.02 |
| **A — R3 유지 + 캐시 켬** | **PASS** | 켬 − 끔: −0.000006 · −0.000014 · −0.000008, z −0.32 / −0.88 / −0.46. 검출 가능한 최소 효과 [0,256) k3 0.00008 |
| B — R3 끔 · 라우터 fp32 + 캐시 켬 | FAIL | 캐시 효과는 없다 (z +0.27 / −0.98 / +0.68) — 절대 기준에서 떨어진다 (R3 를 뺀 효과 z +21.6 / +28.3 / +18.2) |
| 음성 대조 `NC_zero` | 잡힘 | `LA_on` 대비 z +15.6 / +11.1 / +5.5 |
| 음성 대조 `NC_shift` | 잡힘 | z +4.1 / +6.5 / +16.6 |
| 음성 대조 `NC_trunc` | 잡힘 | 누락 경고 24 줄 (KL 4.17 — 대체가 아니라 뒤 토큰의 경로가 통째로 어긋난다) |
| (참고) `NC_state` × 1.01 | 못 잡음 | z +0.34 / −0.89 / −0.97 — 복원 상태의 1% 오차는 이 게이트의 검출 한계 아래다 |

읽는 법: 캐시 켬은 R3 를 켠 채로 MDE 보다 큰 KL 차이를 내지 않고, 캐시된 토큰의 경로 행이 온전히 학습으로 갔다 (누락 0). 검출력이 확인된 것은 "복원 상태가 통째로 틀림" 과 "경로가 틀림 · 빠짐" 수준이다. 캐시를 켜면 같은 seed 라도 샘플이 달라진다 (step 1 공통 접두 평균 67 토큰 — 요청이 스케줄되는 순서가 바뀐다) — 그래서 켬 대 끔은 토큰 동일 비교가 아니라 프롬프트 단위 통계 비교다. 엔진 통계의 적중률은 구간별 값이라 누적 예측 (77 ~ 82%) 보다 높게 찍혔다 (요청당 상한 3,168 / 3,430 ≈ 92%). 못 보는 것 (디코드 중에 만든 블록 · async · in-flight 갱신 · 축출) 은 위 표 그대로다.

### Pai fleet 설정의 fp32 prefix caching 게이트 — FAIL 과 진단 (2026-11-25, `$NRL_ROOT/gates/prefix_cache_20261125/pai_v2b` · `pai_diag`)

Pai `eval_sft/prefix_cache_check.py` (서버 두 대에 같은 토큰을 강제하고 다음 토큰 logprob 을 위치별로 대조; 통과 = 캐시 적중 턴의 mean exp\|Δlogprob\| < 1.05 · top-1 ≥ 14/16 · max < 0.5) 를 GDN 상태 fp32 · 블록 1,056 으로 돌렸다. 검사 스크립트는 transformers 5.x 가 `apply_chat_template(tokenize=True)` 에서 `BatchEncoding` 을 돌려줘 죽으므로 그 한 줄을 푼 사본으로 돌렸다 (원본 미수정, 자명한 도구 오류라 진단 절차에서 제외).

| 비교 (캐시 적중 턴 · 60K 프롬프트) | 위치 | mean exp\|Δlogprob\| [부트스트랩 95%] | top-1 |
|---|---|---|---|
| 끔 ↔ 켬 (첫 실행 — **FAIL**) | 16 | 1.095 [1.039, 1.163] | 16/16 |
| 켬 ↔ 켬 대조군 (첫 실행) | 16 | 1.036 [1.008, 1.071] | 15/16 |
| C 끔 ↔ 켬 | 64 | 1.054 [1.035, 1.075] | 61/64 |
| B 끔 (청크 7392) ↔ 켬 | 64 | 1.057 [1.025, 1.100] | 60/64 |
| A 끔 ↔ 끔 (같은 설정) | 64 | 1.048 [1.026, 1.078], max 0.547 | 61/64 |
| D 끔 (8192) ↔ 끔 (7392) | 64 | 1.062 [1.031, 1.098] | 62/64 |

- **진단 (독립 검증 "확인 — 단, 안전 주장은 범위를 좁힐 것")**: FAIL 의 원인은 게이트 통계다. 임계 1.05 가 따로 띄운 서버 두 대 사이의 잡음 바닥 위에 있고 (캐시를 전혀 쓰지 않는 쌍 A · D 도 같은 크기), 위치 16 개의 표본 오차가 크다 (A 의 64 행에서 16 개를 뽑으면 평균이 1.05 를 넘을 확률 0.38). 서버 하나는 같은 요청에 비트 단위로 같은 값을 낸다 — 차이는 서버 사이에서 난다 (기전 미확정).
- **캐시 적중 경로에 대해 말할 수 있는 것**: 캐시 켠 서버가 낀 쌍 전체에서 캐시 끈 쌍 평균을 뺀 값이 적중 턴 +0.005 [−0.017, +0.023] · 1 턴 +0.002 [−0.007, +0.012] — 서버 간 잡음 위로 드러나는 오차는 없고, 95% 상한은 통계에서 약 +0.02 다. **범위**: 대화 하나 · 적중 위치 하나 (59,136) · 순차 단일 요청 · prefill 직후의 다음 토큰. "캐시가 안전하다" 는 문장은 이 자료로 쓸 수 없다.
- **쓰지 않는 문장 (검증에서 반박)**: "끔 ↔ 켬 이 끔 ↔ 끔 보다 크지 않다" (1 턴에서는 +0.016 [+0.004, +0.031] 로 크다 — 서버 8011 과 짝지은 효과이지 캐시 효과가 아니다) · "D 는 청크 크기만의 효과" (프로세스도 다르다) · "잡음이 fp32 때문에 두 배" (9 월 대비 위치당 잡음 1.6 ~ 3.3 배이나 체크포인트 · 스택도 바뀌었고 9 월에는 캐시 끈 쌍이 없다).
- **게이트 이력의 오류 (Pai 문서 쪽)**: `turn1_long` 은 "캐시 무관" 이 아니다 (켠 서버에서는 이미 캐시에 있다) · 켬 ↔ 켬 대조군은 잡음 바닥이 아니다 (캐시 경로끼리의 비교). 9 월 PASS 는 이 조건으로 넘어오지 않는다.
- **선행 사례**: Pai `SFT_BENCHMARKS.md` §2.5 (9-17, bf16 · 블록 544: 끔 ↔ 켬 1.040 · 대조군 1.045 — 임계 1.05 의 출처) · vLLM 은 하이브리드의 align 모드 캐시를 experimental 로 표시 · R1-L (학습 엔진, 3.4K 프롬프트) 은 캐시 켬 − 끔 KL 차이 없음.
- **다음 (승인 대기)**: 게이트 재정의 — 같은 서버에서 `cache_salt` 로 차갑게 계산한 값과 캐시 적중 값을 대조한다 (서버 간 잡음이 사라진다). 적중 위치가 차가운 요청의 청크 경계와 같을 때만 비트 동일을 기대할 수 있다 (청크 경계 = 7,392 의 배수 + 마지막 1,056 배수; `MAX_BATCHED_TOKENS=1056` 시험 서버면 모든 블록 경계). 디코드 중에 만든 블록 · 결함 주입 음성 대조 포함. 적대적 검토 뒤 실행.

### PC-S — 같은 서버의 "차가운 계산 대 캐시 적중" (2026-11-25 PASS, `$NRL_ROOT/gates/prefix_cache_20261125/pcs` · `run_pcs.sh`)

끔 ↔ 켬 게이트 (위) 를 대신한다 (사용자 승인 11-25). 캐시 켠 서버 한 대가 같은 프롬프트를 두 번 계산한다 — 한 번은 캐시 적중, 한 번은 요청마다 새 `cache_salt` 로 차갑게. 서버 한 대는 같은 요청에 같은 비트를 내므로 **기준은 비트 동일** 이다 (토큰 · logprob · top-5 전체, 요청당 32 토큰). 임계 상수가 없다. 정의의 정본은 `tools/prefix_cache_selfcheck.py` 머리말이다.

- **비트 동일을 기대할 수 있는 조건**: 적중 경로와 차가운 경로가 prefill 을 같은 자리에서 끊을 때뿐이다 (vLLM `_mamba_block_aligned_split`: 계산을 시작한 자리부터 예산을 블록 배수로 내린 청크 + 프롬프트의 마지막 블록 경계에서 강제 절단. 상태는 청크 끝에만 있다). 도구의 `Model` 이 요청마다 적중 위치와 청크 순서를 예측하고, 엔진 카운터가 그 적중 위치를 요청마다 확인한다.
- **서버**: `prod` = fleet 설정 그대로 (청크 예산 8192 = 7 블록) — 끊는 자리가 맞는 적중만 판정. `b1056` = `MAX_BATCHED_TOKENS=1056` — 모든 블록 경계가 청크 끝이라 임의 위치의 적중을 판정. 음성 대조 2 대 = fleet 설정 + 복원 전용 결함 (`restore_scale:1.01` · `restore_bf16`, `gate_assets/fault_inject`).
- **판정 행**: 같은 프롬프트의 차가운 계산 2 회 (다르면 기준 무효) · 적중 대 차가움 (8K ~ 60K, 같은 블록 꼬리 · 예산 배수 경계 · 3 턴 연쇄, 적중마다 2 회 + 원본 경계 재적중) · 생성 중에 만든 경계 블록의 적중 (원래 생성과 이어 붙여 비교; 생성 요청이 차가운 경우와 적중으로 시작한 경우) · 공통 접두사 admission 경로 대 격자 밖 경계의 적중 뒤 7 블록 청크.

| 런 | 판정 행 비트 동일 | 위치 | 차가운 반복 | 요청 (적중 위치 예측 일치) | 결함 발동 |
|---|---|---|---|---|---|
| `prod` (fleet 설정) | **24/24** | 768 | 2/2 동일 | 92/92 (적중 47) | 0 |
| `b1056` | **19/19** | 608 | 1/1 동일 | 67/67 (적중 36) | 0 |
| 음성 대조 × 1.01 | 0/18 (전부 검출, 최소 max\|Δ\| 0.0011) | 519 | 1/1 동일 | 74/74 (적중 39) | 39 = 적중 39, 위치 일치 |
| 음성 대조 bf16 반올림 | 0/18 (전부 검출, 최소 max\|Δ\| 0.013) | 541 | 1/1 동일 | 74/74 (적중 39) | 39 = 적중 39, 위치 일치 |

- **판정하지 않고 보고하는 값 (`prod`, 끊는 자리가 다른 적중 — 운영의 흔한 경우)**: 적중 대 차가움 mean exp\|Δlogprob\| 1.021 (28K) · 1.063 (60K, 2 위치) · 1.031 (admission 경로), max\|Δ\| 0.12 ~ 0.19. 같은 서버 안에서 청크 경계만 달라도 서버 간 잡음 (1.03 ~ 1.06) 과 같은 크기가 난다 — 옛 게이트가 본 차이의 크기와 맞는다. 이 비교에서는 × 1.01 결함이 보이지 않는다 (음성 대조의 같은 행 1.008 ~ 1.015). 생성 경계 뒤의 다음 토큰: 적중 대 차가움 1.012 · 원래 생성 대 차가움 1.007 (16 위치, top-1 16/16).
- **독립 검토 (새 에이전트 Opus · xhigh, 3 회)**: ① 보완 필요 — 같은 블록의 두 번째 적중과 적중으로 시작한 요청이 생성 중 남긴 경계가 판정 밖 (고장 4 종이 통과) → 반복 적중 행 · `decode_hit` · admission 행 · 요청 전수 기록 추가 ② 보완 필요 — admission 이 저장한 상태를 나중에 읽는 행은 attention 블록이 더 긴 청크에서 계산된 사본이라 정상 엔진에서도 다를 수 있다 → 비판정으로 내림 (실측은 32/32 동일) ③ **신뢰 가능 (명시한 범위 안에서)**. CPU 시험 `gate_assets/test_pc_selfcheck.py` 30/30 (정상 1 · 고장과 조작 29).
- **PASS 가 말하지 않는 것**: 캐시 켬 = 캐시 끔 (차가운 경로까지 똑같이 틀리게 하는 결함은 안 보인다) · 격자 밖에서 시작하는 다중 블록 청크 자체의 결함 · 생성 경계 상태를 여러 토큰 prefill 이 읽는 경로 · 동시 요청 · 선점 · 축출 · 채팅 템플릿 경로 · **FlashInfer 가 아닌 GDN prefill 백엔드** (NeMo-RL 학습 엔진은 triton — 학습에 캐시를 켜기 전에 학습 엔진에 같은 검사를 돌린다, 미실행).
- **재실행 조건**: 서빙 venv 의 vLLM · alpha 플러그인 · GDN 상태 dtype · 블록 크기 · 청크 예산 · prefill 백엔드 중 하나가 바뀔 때. 약 6 분 (GPU 2 장).

#### PC-S — 학습 엔진 설정 (2026-11-26 PASS, `gates/prefix_cache_20261125/pcs_train2` · `run_pcs_train.sh`, 사용자 승인 11-26)

학습에 prefix caching 을 켜는 전제다 (fleet 의 PASS 는 FlashInfer 커널 · 다른 torch 빌드라 그대로 넘어오지 않는다). 엔진은 **롤아웃 워커의 venv** (`$NRL_ROOT/venvs/…VllmAsyncGenerationWorker`: vLLM 0.25.1 · torch 2.11.0+cu130 · triton 3.6.0 — 학습 런 `teacher_workplace/w1r.log` 가 쓴 venv) 에서 학습 레시피의 엔진 인자로 띄웠다: triton GDN prefill · 청크 예산 16,384 (15 블록) · fp32 상태 · eager 끔 (cudagraph `FULL_AND_PIECEWISE`) · `processed_logprobs` · 문맥 131,072 · 메모리 0.85 · 라우터 재생용 routed experts 반환. 판정은 fleet 판과 같고, **routed experts (R3) 도 적중 대 차가움으로 비트 대조한다** — 적중이면 캐시 구간의 행은 캐시 블록의 슬롯에서 읽는다. 모든 응답에 행 수 = 프롬프트 + 생성 − 1 을 요구한다 (행 누락 결함).

| 런 | 판정 행 비트 동일 (logprob · 경로) | 위치 · 경로 행 | 차가운 반복 | 요청 (적중 위치 · 행 수 예측 일치) | 결함 발동 |
|---|---|---|---|---|---|
| `prod` (청크 예산 16,384, 프롬프트 최대 127,120) | **24/24 · 24/24** | 768 · 133 만 | 2/2 동일 | 92/92 (적중 47) | 0 |
| `b1056` | **19/19 · 19/19** | 608 · 63 만 | 1/1 동일 | 67/67 (적중 36) | 0 |
| 음성 대조: 복원 상태 × 1.01 | 0/18 · 0/18 (전부 검출, 최소 max\|Δ\| 0.0011) | 497 | 1/1 동일 | 74/74 (적중 39) | 39 = 적중 39, 위치 일치 |
| 음성 대조: 캐시 블록의 경로 값 밀기 | logprob 18/18 동일 · **경로 0/18** (경로 비교로만 검출) | 576 | 1/1 동일 | 74/74 (적중 39) | 39 = 적중 39, 위치 일치 |

- **판정하지 않고 보고하는 값**: 끊는 자리가 다른 적중 대 차가움 mean exp\|Δlogprob\| 1.008 (28K · 60K) · admission 경로 1.031; 생성 경계 뒤 다음 토큰 적중 대 차가움 1.011 · 원래 생성 대 차가움 1.011.
- **독립 검토 (3 회)**: ① 보완 필요 — 실행기가 스모크 엔진의 eager 모드를 옮겨 왔다 (학습 레시피는 eager 끔) · 경로 행 수를 보지 않는다 → 둘 다 고침 ② 신뢰 가능 ③ venv 정정 확인 — 첫 시도 (01:03) 는 옛 독립 venv `venv-vllm` 을 가리켜 import 에서 죽었다 (GPU 미사용). 워커 venv 의 캐시 · 경로 관련 vLLM 소스 13 개 파일은 fleet venv 와 바이트 단위로 같고, NeMo-RL 의 vLLM 패치 6 개는 이 경로와 무관하다. CPU 시험 35/35.
- **PASS 가 말하지 않는 것**: 동시 요청 (행 누락은 동시성에서 생길 수 있다 — 학습에서는 R3 `missing_routes` 통계로 본다) · **가중치 갱신 뒤의 캐시** (`recompute_kv_cache_after_weight_updates: false` 면 갱신 뒤에도 옛 가중치로 만든 KV · 상태 · 경로가 재사용될 수 있다 — S3 계획에서 다룬다) · NeMo-RL 워커의 HTTP 층과 refit (프런트엔드는 vLLM 의 OpenAI 서버, 가중치는 디스크에서 읽었다 — 그 경로의 통계적 확인은 R1-L) · 생성 경계 상태를 여러 토큰 prefill 이 읽는 경로 · 격자 밖에서 시작하는 다중 블록 청크의 공통 결함 · 캐시 켬 = 캐시 끔.
- **재실행 조건**: 워커 venv 의 vLLM · torch · triton · alpha 플러그인 · 엔진 인자 (청크 예산 · 상태 dtype · prefill 백엔드 · eager) 중 하나가 바뀔 때. 약 8 분 (GPU 2 장).

### S3 — SWE E2E 학습 경로의 Generation KL, R3 없음 (2026-11-26 측정 · 판정 없음, `$NRL_ROOT/gates/swe_e2e_s3/`)

- **무엇을 재나**: `teacher_swe_e2e_alpha.yaml` 그대로 (Gym `swe_agents` 다중 턴 · 200 턴 · 1,800 s · 131,072 · 세 틀 혼합 · prefix caching 켬 · **R3 끔** · async · 궤적 나이 1) 의 실제 학습 경로에서 롤아웃 엔진과 학습기의 logprob 차이. R3 는 지금 핀에서 `swe_agents` 와 함께 쓸 수 없다 (`E2E_SANDBOX.md` §7.9). 사용자 지시 2026-11-26 "R3 없이 SWE E2E 로 KL 측정을 바로 진행해".
- **기준을 적용하지 않는다.** 값을 보고 사용자가 정한다 (R1 의 기준은 0.001, 결정 80).
- **명령**: `EXTRA_OV="loss_fn.seq_logprob_error_in_loss=false" $NRL_ROOT/gates/swe_e2e_s3/run_s3b.sh s3b <teacher_blends/teacher_swe_e2e_smoke12.jsonl> 4 8 3` — 래퍼는 SWE 기동 전 점검 → `runs/launch.sh` → 컨테이너 정리 순서다. W&B 끔 · 체크포인트 저장 끔 · 시작점 `mopd1/hf/hf_step_00120` · commit `00393359d` · 68 분 · rc 0.
- **분석 (CPU)**: `analyze_s3.py <run dir> --steps 3 --prompts 4 --gens 8` (쓴 사본 `s3b/analyze_s3.py.used`, 결과 `s3b/analysis.txt` · `analysis.json`). 덤프의 토큰별 logprob 으로 KL 을 다시 계산해 TensorBoard 값 · 분모와 대조하고, 빠진 행의 사유를 하니스 기록으로 붙인다.

| step | KL (덤프 = TensorBoard, 차이 0.001%) | 유효 시퀀스 | 유효 토큰 | 빠진 행 | 궤적 나이 | lr | 평균 보상 |
|---|---|---|---|---|---|---|---|
| 1 (on-policy) | **0.001555** | 27/32 | 409,903 | 5 (턴 상한 4 · 문맥 상한 1) | 0 | 1.0e-7 | 0.31 |
| 2 | 0.001637 | 25/32 | 312,592 | 7 (문맥 상한 4 · 턴 상한 3) | 1 | 3.9e-7 | 0.34 |
| 3 | 0.001658 | 29/32 | 403,294 | 3 (턴 상한 3) | 1 | 6.8e-7 | 0.41 |
| 합산 | **0.001615** · 95% 구간 [0.001513, 0.001721] (프롬프트 그룹 12 개 bootstrap) · 표준오차 0.000055 (과제 jackknife) | 81/96 | 1,125,789 | 15 | — | — | — |

| 분해 (합산) | KL |
|---|---|
| 과제별 (12) | 0.00127 ~ 0.00211, 12 개 모두 0.001 초과 |
| 시퀀스별 (81) | 최소 0.00088 · 중앙 0.00173 · 최대 0.00264, mean exp\|d\| 최대 1.040 · logprob 필터 (> 2) 0 건 |
| 문맥 위치 | 0 ~ 16K 0.00203 · 16 ~ 32K 0.00174 · 32 ~ 64K 0.00145 · 64 ~ 98K 0.00119 · 98K ~ 0.00166 (4 시퀀스) |
| 턴 순번 | 1 ~ 5 0.00231 · 6 ~ 20 0.00189 · 21 ~ 50 0.00159 · 51 ~ 100 0.00141 · 101 ~ 0.00139 |
| 틀 | CodeAct 0.00166 (28) · Codex 0.00156 (24) · OpenCode 0.00166 (25) |

- **읽는 법**: on-policy 값은 step 1 의 0.00156 이다. 합산 0.00162 는 lr 워밍업 구간 (1e-7 ~ 7e-7, 운영 3e-6) 이라 가중치가 거의 같은 세 step 을 합친 값이다. step 사이의 차이 (5 ~ 7%) 는 step 마다 과제가 달라서 생기는 퍼짐과 구분되지 않는다 — 상승 경향으로 읽지 않는다. 단일 턴에서 R3 없이 잰 값 (0.0015, "R1 2×2") 과 같은 수준이고 R3 를 켠 값 (0.0006) 의 약 2.7 배다.
- **문맥을 따라 커지지 않는다**: 같은 시퀀스 안에서 뒤쪽 (32K 이상) 과 앞쪽 (16K 미만) 의 KL 비율은 0.67 [0.60, 0.75], 토큰 구성 (surprisal) 을 맞춘 뒤 0.83 [0.74, 0.92] 이고 55 시퀀스 중 46 개가 뒤쪽이 낮다. 재귀 상태 · 캐시 복원으로 오차가 쌓이는 징후는 없다 (같은 가중치에서 캐시를 복원하는 경우에 한한 말이다). 위치별 표의 하락 가운데 절반쯤은 토큰 구성의 효과다.
- **이 값이 말하지 않는 것 (미측정)**: ① 운영 lr 에서 가중치 갱신 뒤 낡은 캐시의 영향 — 갱신 때 캐시를 비우지 않는다 (`Successfully reset prefix cache` 는 기동 직후 첫 refit 에만 찍힌다). step 2 의 궤적은 갱신을 넘지 않았고 step 3 만 넘었으며 그 비율은 재지 않았다 ② prefix cache 적중률 — 학습 경로에 수집 수단이 없다. 간접 확인만: 응답 64 토큰 이하 호출의 시간 중앙값이 프롬프트 16K 미만 0.42 s → 96K 이상 1.12 s (캐시를 끈 fleet 은 64K 이상 3.7 s) ③ 상한에 걸려 마스킹된 롤아웃 (15/96, 턴 상한 10 · 문맥 상한 5) ④ SWE 에서 R3 를 켠 대조군.
- **경로 확인 (s3a, 과제 2 × 2 · 1 step, commit `a8a392bbd`)**: 처음 도는 경로 (`swe_agents` ↔ 학습 엔진의 토큰 ID 전달 · 결과 조립 · 학습 step · refit) 통과, KL 0.001836 (4 시퀀스 · 75,283 토큰). 두 런 모두 토큰 연속성 · 빈 롤아웃 예외 0 · 배치 재시도 0 · 남은 컨테이너 0.
- **독립 검토**: 측정 설계 — "보완 필요" (step 2 ~ 3 은 워밍업 lr 이라 낡은 캐시 효과를 못 잰다 · 적중률 수집 수단 없음 · KL 분모가 로그에 없다 · 표본 16 은 빠듯) → 반영 → 실행 설정 "진행 가능". 분석 도구 — 네 번 고친 뒤 "신뢰 가능": KL 을 계산하지 못한 step · 빠진 step · 유효 시퀀스 0 · 사유 없는 마스킹 · 상한에 걸렸는데 KL 에 남은 행이 모두 "문제 없음" 으로 통과하던 경로를 막았고 음성 대조로 확인했다. 재표본 단위는 시퀀스가 아니라 프롬프트 그룹이다 (한 프롬프트의 8 개는 같은 과제). 보고 문장 대조 — "on-policy" 는 step 1 에만 쓴다 · 위치별 하락의 절반은 구성 효과 · 갱신을 넘은 것은 step 3 뿐.
- **다시 잴 때**: R3 전달 경로가 생기면 같은 명령으로 대조한다. `seq_logprob_error_in_loss=false` 에서는 롤아웃이 전부 마스킹돼도 런이 죽지 않고 KL 0 이 기록된다 — 유효 시퀀스 수 (`train/global_valid_seqs`) 를 함께 읽는다.

### S4 — SWE E2E 본 런의 첫 step 판정 (2026-11-26 정의, `RL_PLAN.md` 결정 85 · 86 · 90 · 93)

별도 런 없이 본 런 (`teacher_swe_e2e` / `s4`, 8 × 8 · 875 step) 의 첫 step 들로 판정하고, 통과하면 그대로 학습을 잇는다. step 덤프는 쓰지 않는다 — TensorBoard · 드라이버 로그 · 그룹 보상 로그 (`rollout_groups.jsonl`) · 하니스 결과로 본다. 실행 `$NRL_ROOT/gates/swe_e2e_s4/run_s4.sh` · 정지 `stop_s4.sh` (기본은 다음 체크포인트가 완성된 뒤).

| 단계 | 시점 | 기준 | 어긋나면 |
|---|---|---|---|
| G1 | step 1 ~ 2 | `check_g1.py <run dir> --steps 2` 가 0: 예외 0 · `gen_kl_error` < 0.002 · `num_masked_seqs_by_logprob_error` 0 · 유효 시퀀스 32 이상 · step 1 의 lr 1e-7 · `weight_sync` > 0 과 "Updated weight version to s" · 하니스 거부 지표 > 0 · 그룹 8 개 × 롤아웃 8 개가 하니스 기록과 전부 짝지어지고 (생성 토큰 수) 과제 하나 · 첫 프롬프트 길이 하나 · 짝지은 롤아웃의 거부 사건 합 = `num_harness_rejected_tool_calls/mean` × 64 · R3 꺼짐 · prefix caching 켬 · 틀 고정 · 거부 문구 정규식 | 중단 · 진단 · 보고 |
| G2 | step 2 ~ 10 | 기준선과 step 간 잡음을 잰다: `gen_kl_error / approx_entropy` · `(token_mult_prob_error − 1) / approx_entropy` · `approx_entropy` · `gen_tokens_per_sample/mean` · `max_gen_tokens_per_turn/mean` · `turns_per_sample/mean` · 롤아웃당 하니스 거부 수 · 마스킹 비율 (1 − 유효 시퀀스 / 64) · 해결률 · step 주기 (짧은 step 과 긴 step 따로) | 예외면 중단 |
| G3 낡은 캐시 · off-policy | step 11 ~ 30 | 두 비율의 10 step 이동평균이 기준선의 +20% 를 넘으면 보고 (이 비율은 낡은 캐시 없이도 20% 넘게 움직인 적이 있어 정지 기준이 아니다). 어느 step 이든 `gen_kl_error` > 0.004 면 중단. `num_masked_seqs_by_logprob_error` 가 0 이 아니면 보고 | 보고 (대응 후보: 갱신 때 KV 재계산 · lr 낮춤) |
| G4 벌점 부작용 | step 11 부터 10 step 마다 | `approx_entropy` · `gen_tokens_per_sample/mean` · `max_gen_tokens_per_turn/mean` · `turns_per_sample/mean` 의 10 step 이동평균이 기준선 ±30% 를 벗어나거나, 거부 수가 줄지 않은 채 해결률이 떨어지면 보고하고 −2 로 내릴지 묻는다 | 곡선과 함께 보고 |
| G5 상태 | 상시 | 마스킹 비율 40% 초과 5 step 연속 · step 주기가 G2 에서 잰 긴 step p95 의 1.5 배 초과 (저장 step 제외) · 그 2 배 동안 step 없음 = 정지 (엔진별 생성 토큰 증가량으로 낙오와 교착을 가른다) · 호스트 메모리 (`ray/node.*.mem_gb`) · NFS · 홈 여유 · 반출 실패 (`hf_s4/*.failed`) | 진단 · 보고 |

- **잡음 바닥**: step 당 KL 1σ 약 5% (과제 8 개) · 엔트로피 CV 2.5 ~ 5% · 생성 토큰 6 ~ 12% · 턴당 최대 16 ~ 40% (앞선 실제 런). KL 은 엔트로피를 따라 움직인다 (상관 0.83 ~ 0.98) — 그래서 비율로 본다. `probs_ratio*` (`force_on_policy_ratio` 라 늘 1) 와 `avg_trajectory_age` (늘 1) 는 쓰지 않는다.
- **이 판정이 보지 못하는 것**: 엔진이 갱신된 가중치로 정확히 계산하는지 (G3 이 유일한 안전장치) · prefix cache 적중률 · 상한에 걸려 마스킹된 롤아웃 · 롤아웃의 마지막 호출이 거부된 경우.
- **독립 검토**: 계획 — 1 차 "보완 필요" (KL 임계 0.0025 가 잡음과 동떨어지고 엔트로피에 가려진다 · 벌점 관문이 한 방향만 본다 · 체크포인트 값이 레시피에 없다) → 반영. 준비물 — "보완 필요" (하니스 결과 위치 · 최근 10 개만 남는 보존 · 재개 시 데이터 부족 · 점검기 오경보) → 반영 → "반출 감시 수정 둘이면 신뢰 가능" → 반영. `check_g1.py` 는 스모크 `s3c` 에서 통과하고 수정 전 `s3b` 에서 문제 18 건을 낸다.
- **G1 결과 (2026-11-26 17:55, step 1 · 2)**: 지표 기준은 전부 통과했다 — KL 0.00172 / 0.00169 · logprob 필터 0 · 유효 38 / 45 · step 1 의 lr 1e-7 · 가중치 갱신 · 예외 0 · 그룹 8 × 8 · 과제마다 첫 프롬프트 길이 하나. 대조 두 항목은 **불일치** 였다 — 짝지은 롤아웃 60/64 · 59/64, 하니스 거부 수 지표 111 대 이력 103 · 66 대 56 (`$NRL_ROOT/gates/swe_e2e_s4/s4/g1.txt`).
  진단 (`problem-diagnosis`): 점검기의 빈틈이다. 하니스가 거부된 턴을 버린 것도, 학습기 표지가 틀린 것도 아니다. ① 하니스 이력이 없는 롤아웃 9 개 — 에이전트 시간 초과 5 (`output.jsonl` 없음) · 패치 추출 실패 4 (`Failed to cd to /<repo>: … previous command is still running` 뒤 이력이 빈 출력). 학습기는 궤적을 호출 로그에서 받으므로 (`swe_agents/app.py:3863`) 이들도 센다. 점검기는 사용량도 이력도 없는 기록을 건너뛰었다. ② 문맥 한도로 끝난 롤아웃의 마지막 호출 거부 4 건 — 하니스가 오류를 붙이고 한 번 더 호출을 시도해 (0 토큰) 오류 응답이 마지막 요청에 들어 있다. 점검기는 "마지막 호출의 거부" 를 일괄로 뺐다. 산술: 103 + 6 + 2 = 111 · 56 + 8 + 2 = 66.
  선행 사례: upstream Gym 은 `max_iteration` · `context_window` · 시간 초과 · OOM 만 마스킹한다 (`app.py:3852-3859`). 프론티어 보고서 · Ultra 레시피에는 해당 없음 (점검기 문제).
  독립 검증 (증상만 받은 새 에이전트 → 진단서 반박, 두 단계): **확인**. 학습기 조립을 호출 로그에서 재현해 step 1 · 2 의 64/64 롤아웃이 `gen_tokens` 와 맞고 거부 합 111 · 66 이 재현됐다. 턴 누락 배제 (이력 있는 119 개 전부 하니스 토큰 합 = 학습기 토큰 합, 학습기 표지 수 = 이력의 거부 사건 105/105 · 58/58), 표지 오류 배제 (표지 없는 거부 문구 0 · 이름 불일치 0). 반론: 합계 논리 ("지표가 더 크다") 로는 배제가 안 되고 롤아웃 단위의 두 사실이 근거다.
  보완 후보 `check_g1_v2.py` 에 대한 판정은 "고칠 것이 있다": 같은 과제 안의 소거 짝짓기는 개수만 맞춰 턴 누락을 가릴 수 있다 (호출 로그로 조립을 재현해 토큰 수가 같은지 요구해야 한다) · "끝남" 판정이 지표 파일 기록과 경합한다 · 이력이 빈 까닭을 문구로 확인하지 않는다 · 독립으로 확인되는 몫 (105/111 · 58/66) 에 하한이 없다. **점검기 변경은 승인 대기** — 그 전까지 G1 의 공식 판정은 "지표 기준 통과 · 대조는 독립 검증자의 재현으로 확인" 이다.
  런은 멈추지 않았다 (계획은 "어긋나면 중단" — 지표 기준이 통과했고 불일치 방향이 턴 누락과 반대여서 진단부터 했다).
- **본 런에서 새로 보인 것 (step 1 ~ 4, 2026-11-26)**: ① 해결률 7.8% · 3.1% · 0% · 6.3% (과제 32 개 평균 4.3%), 보상 분산이 있는 그룹 1/8 · 1/8 · 0/8 · 1/8. ② 벌점 비중 (토큰별 advantage 절댓값 합에서 −5 의 몫, 그룹 로그와 하니스 기록으로 추정 — 유효 토큰 수가 step 1 · 3 에서 TensorBoard 와 정확히 같다): 50.1% · 15.1% · 100% · 24.1%, 합계 37.8% (스모크 `s3c` 는 22.4%). −2 면 약 20%, −1 이면 약 11%. ③ 패치 추출 실패 롤아웃은 마스킹되지 않고 보상 0 으로 학습된다 (step 1 · 2 에 4/128, 끝난 기록 272 개 중 7 개).
- **감시 스크립트** (`$NRL_ROOT/gates/swe_e2e_s4/monitor_s4.py <run dir>`, 종료 코드 0 = 보고할 것 없음 · 2 = 보고 · 3 = 중단 조건): 이동평균 창은 기준선 뒤 최근 10 step 이고 5 step 이상 찼을 때만 판정한다 (G3 · G4 의 첫 판정은 step 15 — 그 전에는 KL > 0.004 중단 조건이 지킨다). 부를 때마다 기준선 뒤의 모든 창을 다시 본다. 값이 NaN · inf 면 중단 조건이다. "batch did not complete prompt groups" (재시도에 성공해도 찍힌다) 와 그룹 로그 기록 실패는 보고로 둔다. 재개하면 새 런의 첫 step 이상인 옛 기록은 버리고, 재개 첫 step 은 주기 판정에서 뺀다. 저장 step (20 의 배수) 은 주기 판정에서 뺀다 — 저장은 그 step 의 기록 전에 일어난다.
  독립 검토: 1 차 "보완 필요" (NaN 이 비교를 통과 · 재개 때 낡은 step 이 섞임 · 마지막 10 step 만 봐서 호출 간격이 벌어지면 이탈을 놓침) → 반영. 2 차 "두 곳만 고치면 신뢰 가능" (자체 시험의 재개 검사 식이 아무것도 확인하지 않음 · 이벤트가 없는 새 exp 의 재개 시각) → 반영. 자체 시험 (`--selftest`): 잡음 없는 곡선 27 가지에서 기대한 문구만 나온다.
- **G4 의 두 규칙은 잡음 안에 있다 (2026-11-26, 앞선 런 크기의 step 간 CV 로 합성한 곡선 300 개씩 — 엔트로피 4% · KL 비율 5% · 길이 10% · 턴당 최대 28% · 턴 8% · 거부 15% · 해결률 30%)**. 나머지 규칙 (KL 비율 · mult_prob 비율 · 엔트로피 · 길이 · 턴 수) 은 정상 곡선 오경보 0% · 결함 검출 100% 다.

  | 규칙 | 정상 곡선 오경보 (30 / 110 / 300 step) — 턴당 최대 | — 해결률 | 검출 (30 step): 턴당 최대 +45% · +100% | 해결률 −40% · −60% |
  |---|---|---|---|---|
  | 쓰는 규칙 (±30% · 2 SE) | 10% / 30% / 46% | 12% / 30% / 42% | 94% · 100% | 97% · 100% |
  | 후보: \|z\| ≥ 3.5 이고 변화 ≥ 15% · 해결률 3 SE 이고 상대 하락 ≥ 25% | 5% / 12% / 17% | 2% / 7% / 13% | 77% · 100% | 82% · 100% |
  | 후보: 쓰는 규칙이 5 창 연속 | 3% / 11% / 15% | 3% / 10% / 20% | 87% · 100% | 92% · 99% |

  원인은 고정 띠가 지표의 잡음 크기와 맞지 않는 것이다 (턴당 최대는 창 평균과 기준선 평균의 잡음을 합쳐 1σ 약 13% 라 ±30% 는 약 2.3σ, 겹치는 창이 많다). 기준선이 9 step 이라 그 표준편차도 ±25% 쯤 틀릴 수 있다. 둘 다 중단이 아니라 보고 조건이다. **기준은 바꾸지 않았다** — step 10 에 이 런의 CV 로 다시 재서 (`--selftest --noise-from <run dir>`) 선택지와 함께 보고한다.

### S5 — SWE E2E 재시작 `teacher_swe_e2e/s5` (32 × 8, `s4` step 60 가중치에서, 2026-11-27 · `RL_PLAN.md` 결정 94)

- **시작 체크포인트 게이트** (재실행 조건 "RL 반출 체크포인트를 시작점으로" — M1 · M2 · M4 → R1, M3 는 기록): `$NRL_ROOT/gates/s4_step60/run_gates.sh` (`mopd1_step120` 과 같은 명령, R1 기준은 결정 80 의 0.001). **결과 (2026-11-27 10:44 ~ 11:20, `hf_s4/hf_step_00060`, commit `0036e35d4`): GATES PASS** — M1 전 가중치 일치 · M2 argmax 3/3 (top5 2/3), cos ≥ 0.999355 · M4 3/3 PASS, cos ≥ 0.999987, KL(HF‖vLLM) ≤ 0.0085 · M3 (기록) 평균 |d| 0.0565 · R1 KL 0.0006 / 0.0006 / 0.0006. HF 반출 대조: 14,181 텐서 · 동결 텐서 변화 0.
- **본 런의 첫 step 판정** 은 S4 의 정의를 그대로 쓰되 step 수를 과제 수에 맞춰 옮긴다 (step 당 과제 8 → 32). 기준 값 자체는 같다.

| 단계 | S4 (8 × 8) | S5 (32 × 8) |
|---|---|---|
| G1 | step 1 ~ 2, 유효 시퀀스 32 이상 (64 중) | step 1 ~ 2, 유효 시퀀스 128 이상 (256 중). 점검기는 모든 롤아웃을 학습기 조립 재현으로 짝짓는다 (결정 94 ⑤) — 이력 없는 롤아웃이 step 의 12.5% (32 개) 를 넘으면 문제 |
| G2 기준선 | step 2 ~ 10 (과제 72) | step 1 ~ 3 (과제 96, 워밍업 구간) |
| G3 · G4 창 | 기준선 뒤 최근 10 step, 5 step 이상일 때 판정 | 기준선 뒤 최근 3 step (과제 96), 2 step 이상일 때 판정 — 첫 판정 step 5 |
| G5 마스킹 | 40% 초과 5 step 연속 (롤아웃 320) | 40% 초과 2 step 연속 (롤아웃 512) |
| G5 주기 · 정지 | 긴 step p95 × 1.5 · × 2 | 같다 (모든 step 이 긴 step, 약 68 분). 저장 step 은 5 의 배수 |
| 어느 step 이든 | KL > 0.004 · NaN · 예외 → 중단 | 같다 |

- 감시 스크립트 `monitor_s4.py` 에 창 크기 인자를 더해 쓴다 (`--base 1 3 --win 3 --min-win 2 --mask-run 2 --save-period 5 --prompts 32`). 창 재조정과 점검기는 **판정에 쓰기 전에 적대적 검토** 를 받는다 (step 2 는 기동 약 2.5 시간 뒤, 첫 G3 · G4 판정은 약 6 시간 뒤).
- **점검기 `$NRL_ROOT/gates/swe_e2e_s5/check_g1.py`** (결정 94 ⑤ — 독립 검증자의 방식): 롤아웃마다 학습기의 궤적 조립을 호출 로그에서 재현해 생성 토큰 합으로 짝짓고, 재현한 표지 수의 합이 TensorBoard 지표 × 롤아웃 수와 같은지 본 뒤, 하니스 이력이 있는 롤아웃은 **호출 (tool_call_id) 단위** 로 대조한다 — 버려진 턴 (이력의 거부 호출이 궤적에 없다) · 표지 누락 · 거짓 표지가 모두 0 이어야 한다. 이력이 없는 롤아웃은 step 의 12.5% 이하이고 까닭이 알려진 것 (에이전트 시간 초과 · 이력이 빈 출력 + 알려진 오류 문구) 이어야 한다.
  시험 (2026-11-27): `s4` step 1 · 2 — 짝지음 64/64 · 64/64, 표지 111 = 지표 111.0 · 66 = 66.0, 이력 있는 60 · 59 개에서 거부 호출 105/105 · 58/58 확인, 버려진 턴 · 표지 누락 · 거짓 표지 0, 이력 없는 4 (6.2%) · 5 (7.8%). 128 롤아웃에 5.5 분 (256 × 2 면 약 20 분, `nice` 로 돌린다). 드라이버 로그 전체를 세는 `Traceback` 줄만 걸렸다 (뒤 step 의 하니스 쪽 2 건 + 정지 때 1 건).
  적대적 검토: **신뢰 가능**. 턴 누락 · 토큰 ID 누락 · 잘못된 파일 선택 · 마지막 응답 중복은 모두 소리 나게 실패한다. 한계 둘 — ① 학습기가 *어느 턴* 에 −5 를 걸었는지는 개수로만 본다 (턴 위치는 덤프가 있는 `s3c` 의 61/61 로만 확인) ② 같은 과제의 재시도분이 같은 토큰 합이면 학습에 쓰이지 않은 디렉토리를 고를 수 있다 (가능성 낮음).
- **감시 `$NRL_ROOT/gates/swe_e2e_s5/monitor.py`** (`monitor_s4.py` + 창 크기 인자). 적대적 검토: 창 재조정은 타당 (S5 의 step 하나 = S4 의 step 넷, 2 step 창 = 과제 64 · 3 step 기준선 = 과제 96 · "40% 초과 2 step 연속" = 롤아웃 512), **해결률 2 SE 규칙은 보완 필요** — 기준선 3 step · 창 2 step 이면 step 단위 표준편차의 자유도가 1 ~ 2 라 판정이 무작위가 된다 → 그룹 로그의 **과제 단위** 평균 보상으로 SE 를 내도록 고쳤다 (분산은 기준선 과제의 것을 양쪽에 쓴다 — 창이 전부 0 이면 분산이 0 으로 나와 거짓으로 걸린다). 자체 시험: 30% → 30% 조용 · 30% → 5% 검출 · 3% → 0% 는 바닥이라 검출되지 않음. 남는 것: 주기 기준 p95 는 step 2 · 3 의 값 둘뿐이라 거칠다 · 다른 지표의 σ 주석은 기준선 3 step 이라 거칠다 · 창이 약 215 개라 오경보가 는다 (검토 권고: |z| ≥ 3.5 이면서 변화 15 ~ 20% 이상 — 기준 변경이라 적용하지 않았다).
- `s4` 에서 드러난 감시의 한계를 그대로 안고 간다: 드라이버 로그의 `Traceback` 문자열은 하니스 쪽 비치명 오류에도 걸린다 (s4 에서 2 건) — 걸리면 내용을 보고 판정한다. G4 의 두 규칙 (턴당 최대 · 해결률) 은 잡음 안에 있다.

### S6 — 미완 궤적 벌점 (`RL_PLAN.md` 결정 95) 의 검증과 본 런 `teacher_swe_e2e/s6` (2026-11-27)

빠른 것부터. 도구는 `$NRL_ROOT/gates/swe_e2e_s6/`.

| 단계 | 무엇을 | 잡는 결함 | 시간 |
|---|---|---|---|
| ① CPU — 가짜 모델 | `run_stub_unfinished.sh <tag> on\|off` + `summarize_stub_unfinished.py`: 실제 컨테이너 · 실제 하니스, 모델만 가짜 (`stub_model4.py` — 홀수 과제는 끝내지 않아 턴 한도 8 에 걸린다). on: 그 롤아웃이 보상 −1 · 마스킹 안 됨 · `unfinished_penalized` 참, 끝까지 간 롤아웃은 보상 1. off (음성 대조): 보상 0 · 마스킹 | 패치의 분기 · 설정 키 전달 · 결과 필드 | 각 5 분 |
| ② GPU 스모크 | `run_smoke.sh` 4 × 8 · 1 step · 스모크 12 과제 · 시작 `hf_s4/hf_step_00040` · step 덤프 켬 → `check_smoke_unfinished.py` | 학습기가 실제로 쓴 값: 벌점 대상의 보상 −1 · 손실 포함 · advantage 재계산 일치 · 지표 일치 · KL. 벌점 대상이 하나도 없으면 통과가 아니다 | 약 40 분 |
| ③ 본 런의 첫 step | `check_g1.py --prompts 32` (S5 의 점검기 + 7 번 검사: 롤아웃마다 벌점 대상 여부 · 그룹 로그의 보상 · 지표 · 마스킹 수) | 문맥 한도 사례 · 256 롤아웃 규모 · 덤프 없는 경로 | step 2 뒤 약 20 분 |
| ④ 본 런 감시 | `monitor.py --prompts 32 --base 1 3 --win 3 --min-win 2 --mask-run 2 --save-period 5 --baseline-from <s4> 2 10`: G3 · G4 의 기준선을 원래 시작 모델의 `s4` step 2 ~ 10 에서 잰다 (이 런 자체의 첫 step 을 기준으로 잡으면 시작 가중치에 든 변화가 가려진다 — `s5`). 양방향 ±30% 목록에 패치 생성률을 더했다 (결정 95 ⑤) | 전환 구간의 조기 종료 (턴 수 · 패치 생성률 하락) · 길이 · KL | 체크포인트마다 |

- 스모크 점검기의 음성 대조 (2026-11-27): 벌점이 없던 스모크 `s3c` 에서 문제 29 건 (벌점 대상 9 개가 보상 0 · 마스킹 · 지표 없음). 같은 실행에서 32 행을 전부 짝지었고 보상으로 다시 계산한 advantage 가 덤프와 32/32 일치했다.
- **적대적 검토 (2026-11-27, 패치 · 스모크 기준 · 본 런 도구)**: 패치의 분기 · 설정 전달 · 기본값은 맞다. 반드시 고칠 것 셋 → 반영.
  ① 학습기 쪽 보상 규칙이 위반 시 보상을 0 으로 덮어써 −1 이 0 으로 *올라간다* (퇴화한 응답에 보상) → 본체 수정 `349a516a6` (`min(보상, 0)`, 단위 테스트 4 개 추가 · 61 통과).
  ② 잘린 시퀀스 필터가 문맥 상한에서 끝난 롤아웃 (문맥 한도 701 개 중 269 개 + 턴당 상한 25 개) 의 손실 가중치를 0 으로 만들어 벌점을 지운다 → 레시피 `overlong_filtering: false`. 스모크는 "문맥 상한에서 끝난 벌점 대상이 1 개 이상이고 손실에 남아 있다" 를 요구하고 (스모크 데이터 `teacher_swe_e2e_smoke_ctx4.jsonl` — `s4` · `s5` 에서 문맥 한도 · 턴 한도에 자주 걸린 4 과제), 본 런 점검은 "유효 시퀀스 = 전체 − 마스킹 − logprob 필터" 와 드라이버 로그의 `overlong_filtering=False` 를 본다.
  ③ 감시의 고정 기준선이 거부 수까지 옛 값으로 바꿔 해결률 규칙이 꺼졌다 → 거부 수는 이 런의 값을 쓴다. 다른 런의 표준편차로 낸 σ 주석은 뺐고, 참고 구간 (`--also-show`, 시작 가중치 무렵의 `s4` step 31 ~ 40) 을 함께 적는다.
  남는 한계: 벌점은 "아무것도 고치지 않고 일찍 끝내기" (0 > −1) 를 유인할 수 있다 — 빈 패치는 패치 생성률이 잡고, 사소하게 고치고 끝내는 쪽은 해결률 규칙만 잡는다 (통과율 2 ~ 3% 에서는 그 규칙이 걸리지 않는다). 적은 턴에서 끝난 실패의 비율 · 끝내기 전 테스트 실행 여부는 감시에 없다.
- 시작 체크포인트 게이트 (`hf_s4/hf_step_00040`, M1 · M2 · M4 → R1): `$NRL_ROOT/gates/s4_step40/`. **결과 (2026-11-27 16:39 ~ 17:11, commit `d7a87798a`): 사슬 FAIL — M2.**

  | 게이트 | 결과 |
  |---|---|
  | M1 | `ALL WEIGHTS MATCHED EXACTLY` |
  | M2 | **FAIL** — 프롬프트 0 · 1 PASS (cos 0.999957 · 0.997915), 프롬프트 2 가 `next=115359 (HF 362) argmax_match=False cos=0.999971 max_diff=0.6250 mean_diff=0.0925` |
  | M4 | 3/3 PASS (프롬프트 2 는 `argmax=115359 (HF 362) match=True hf_max_ties=[362, 115359]`, KL 0.0038 · 0.0005 · 0.0083) |
  | M3 (기록) | mean \|d\| 0.0353 |
  | R1 | KL 0.0006 × 3 (기준 0.001) |

  사슬이 FAIL 이라 가짜 모델 시험 · 스모크 · 기동은 시작하지 않았다.
  - **진단 (독립 검증 "확인")**: HF 참조의 프롬프트 2 최댓값이 두 토큰 (362 ' the' · 115359 " Einstein's") 에서 정확히 같다 (41.75 — bf16 의 32 ~ 64 구간 간격은 0.25). `verify_forward_parity.py` 는 `argmax()` 가 돌려주는 첫 인덱스 하나만 정답으로 봐서, Megatron 이 동률의 다른 쪽을 고르면 FAIL 한다. M4 도구는 2026-08-24 (`83976fe0d`) 부터 같은 프롬프트 · 같은 두 토큰의 동률을 "동률 집합의 어느 원소든 일치" 로 처리하는데 M2 도구에는 옮기지 않았다. 이 프롬프트의 두 토큰은 저장된 참조 다섯 개 모두에서 bf16 한 간격 안이다 (+0.25 · +0.25 · −0.25 · −0.25 · 0.00). 서사는 `KNOWN_ISSUES.md` 2026-11-27 "M2 게이트가 참조의 최댓값 동률에서 FAIL".
  - **검증자가 따로 짚은 것**: ① "Megatron forward 가 정상" 은 증명된 것이 아니다 — M2 의 해상도에서 결함이 보이지 않는다는 것까지다. M4 · R1 통과는 이 프롬프트의 Megatron 대 HF 를 묶어 주지 못한다 (R1 은 라우팅 재생을 켠 채 vLLM 과 견준다). ② 통과한 프롬프트 1 의 cos 0.997915 · mean 0.8226 은 기록상 가장 크다 (이전 0.99935 ~ 0.99980 · 0.16 ~ 0.41). 로짓 전체의 균일한 이동 (KL ≈ 0.0003) 으로도, 최상위 토큰에 몰린 오차 (KL ≈ 0.05) 로도 설명된다 — Megatron 로짓을 저장하지 않아 가를 수 없다. ③ 프롬프트 0 · 2 에서는 `cos ≥ 0.99` 가 거의 아무것도 걸러내지 못한다 (상수 벡터와의 cos 가 0.994) — M2 는 사실상 argmax 게이트다. ④ 이 표의 M2 기준 "top5 일치" 는 도구가 판정에 쓰지 않는다.
  - **M2 의 남는 한계 (고치지 않고 적어 둔다)**: 프롬프트 2 의 두 토큰은 모든 체크포인트에서 bf16 한 간격 안이라, 동률이 아닐 때도 정상 forward 가 뒤집힐 수 있다 (검증자의 잡음 모형으로 한 간격일 때 5 ~ 24%, 실제로는 동률이 아닌 4 건 중 0 건). 로그의 후보 토큰 로짓이 양쪽 모두 한 간격 안이면 그 불일치는 결함의 증거가 아니다. M2 는 이웃 체크포인트 수준의 가중치 차이를 가르지 못한다 (step 60 의 로짓을 step 40 참조로 판정해도 3/3 통과) — 가중치 일치는 M1 이 지킨다.
  - **수정 (사용자 승인 2026-11-27 17:47 "1. 권고대로 진행해" · 적대적 검토 2 회 "보완 필요" → 보완 반영)**: 도구에 동률 규칙 (참조 최댓값이 정확히 같은 토큰 2 개까지, 3 개 이상이면 퇴화한 참조로 FAIL · 허용 폭 없음) · `KL(HF||mcore)` 와 로짓 이동 출력 · `--dump` (Megatron 로짓 저장). 재실행은 M2 만 (`rerun_m2_tierule.sh` — 같은 참조, 새 파일, CPU 대조 둘이 통과해야 GPU 를 잡는다, step 60 을 대조로 함께 잰다, 대조가 실패하면 무효). 기동 조건: 프롬프트별 KL(HF‖Megatron) ≤ 이전에 통과한 사슬 4 건의 M4 KL 최댓값의 2 배 (0.01145 · 0.00087 · 0.01699) — **빌린 기준**이고 Megatron 에 대해 보정되지 않았다 (`m2_dump_check.py` 머리말에 차단을 읽는 법까지 실행 전에 적어 둠). CPU 대조: `m2_rule_check.py` (양성 3 · 음성 6 · 퇴화한 참조 3, 상한을 3 으로 늘린 변형을 잡는다) · `m2_dump_check.py --selftest`. 마지막 검토 판정 "신뢰 가능" (대조가 실패하면 무효 · 차단을 읽는 법을 실행 전에 고정 · 기준은 이 체크포인트 이전에 통과한 사슬 4 건에서).
  - **M2 재실행 결과 (2026-11-27 17:48 ~ 17:52, commit `3432cbb80`, `s4_step40/gates_tierule.log`) — M2 는 통과, KL 기동 조건은 차단.**

    | 항목 | step 40 (시작점) | step 60 (대조) |
    |---|---|---|
    | M2 (동률 규칙) | PASS — 프롬프트 2 `hf_max_ties=[362, 115359] logits(hf/mcore)=362:41.75/41.50,115359:41.75/41.75` | PASS (동률 없음) |
    | KL(HF‖Megatron) 프롬프트 0 · 1 · 2 | 0.002779 · **0.001440** · 0.007854 | 0.001462 · 0.000299 · 0.000624 |
    | 기동 조건 (0.01145 · 0.00087 · 0.01699) | **차단 — 프롬프트 1** (기준의 1.65 배 · 대조의 4.81 배 → 실행 전에 정한 읽는 법으로 "이상") | 통과 |
    | 이전 실행과의 재현 (next · cos · max · mean) | 16:44 실행과 같다 | 10:50 실행과 같다 |

    사슬은 여기서 멈췄다 — 가짜 모델 시험 · 스모크 · 기동은 시작하지 않았다.
  - **차단의 사후 진단 (CPU, 독립 검증 "확인" — 게이트가 통과한 것이 아니라 차단의 원인을 가린 것이다)**: HF forward 를 float32 로 CPU 에서 돌려 (순수 torch 대체 경로, `s4_step40/fp32ref/`) 반올림 없는 기준을 만들고 두 bf16 forward 의 거리를 쟀다. **움직인 쪽은 bf16 HF 참조다.**

    | KL(float32‖·) 프롬프트 0 · 1 · 2 | bf16 HF 참조 | Megatron |
    |---|---|---|
    | step 40 | 0.003624 · 0.000760 · 0.006821 | 0.000308 · 0.000083 · 0.000886 |
    | step 60 | 0.003700 · 0.000058 · 0.000713 | 0.001563 · 0.000293 · 0.000638 |

    float32 끼리의 step 40 대 60 (20 step 의 실제 가중치 변화) 은 0.000123 · 0.000028 · 0.000575 — bf16 HF 참조끼리 보이던 0.0004 · 0.0012 · 0.0077 은 대부분 참조의 반올림이다. 프롬프트 2 의 두 토큰은 float32 에서 41.546 · 41.777 이고 bf16 로 반올림하면 Megatron 의 값 (41.50 · 41.75) 그대로다. 검증자의 블라인드 1 단계도 저장된 로짓만으로 "HF step 40 참조가 다른 넷 (HF step 0 · 60, Megatron step 40 · 60) 과 동떨어져 있다" 를 독립으로 짚었고, 2 단계에서 float32 와 Megatron 의 차이 방향이 같음 (HF 참조 대비 변화의 상관 r = +0.958) 을 더했다. float32 CPU 경로는 Pai 에서 검증된 GPU 경로가 아니다 — 서로 다른 두 구현 (torch 대체 경로와 Megatron) 이 걸린 프롬프트에서 0.00008 로 일치한다는 것이 유효성의 근거다. HF bf16 쪽이 왜 움직였는지 (bf16 라우터 게이트 가설) 는 시험하지 않았다.
  - **부수 발견 (게이트의 한계)**: bf16 HF 참조 자체가 float32 에서 프롬프트 1 은 체크포인트에 따라 최대 0.0008, 프롬프트 0 은 늘 0.0036 떨어져 있다 — 빌린 KL 기준과 같은 크기라 M2 의 KL 조건은 참조의 오차에 묶인다. 참조를 float32 로 바꾸는 것은 게이트 변경이라 따로 검토한다 (지금은 하지 않는다).
  - **학습 경로의 정합 (이 런은 라우팅 재생을 끈다 — R1 이 아니라 아래가 지킨다)**: M3 0.0353 (step 60 은 0.0565) · `s4` 런 안의 step 36 ~ 46 `gen_kl_error` 0.0016 ~ 0.0019 · `token_mult_prob_error` 1.022 ~ 1.038 · 본 런 첫 step 의 KL 기준 0.002 (마지막 판정).
  - **사용자 결정 (2026-11-27 18:55, `RL_PLAN.md` 결정 96)**: step 40 을 시작점으로 수용한다. 사전에 정한 KL 조건은 차단으로 남는다 (통과로 고쳐 적지 않는다). 본 런 step 1 ~ 2 의 KL 이 0.002 를 넘으면 멈추고 보고한다.
- **GPU 스모크 `s6smoke` (2026-11-27 19:04 ~ 20:08, 4 × 8 · 1 step) — 통과하지 못함.** 벌점 기준은 모두 맞았다 (벌점 대상 15 = 턴 한도 8 · 문맥 한도 7, 보상 −1 · 손실에 남음 15/15, 문맥 상한 사례 1/1, advantage 재계산 32/32, KL 0.00137, 유효 32/32). 걸린 것: 배치 재시도 3 건 · 종료 때 vLLM 엔진의 `sem_unlink` Traceback 2 건. 원인은 Gym 의 컨테이너 격리 구멍 (`KNOWN_ISSUES.md` 2026-11-27) — 한 컨테이너의 삭제가 공유 `evaluation/oh` 와 main1 의 `/dev/shm` 을 지웠다. `s6` 은 띄우지 않았다.
- **격리 보강 (사용자 승인 2026-11-28 "격리보강은 권고대로 진행해") — Gym 패치 0004 + 점검 도구.** 도구는 `$NRL_ROOT/gates/swe_e2e_s6/`.

  | 무엇 | 도구 | 결과 (2026-11-28) |
  |---|---|---|
  | 지우지 않는 탐침 — 실제 Gym 경로 (가짜 모델), 에이전트 · 채점 컨테이너가 공유 위치마다 자기 파일을 만들어 보고 보이는 것을 센다 | `run_stub_probe.sh` + `stub_probe.py` + `summarize_probe.py` | **패치 전** (`probe_pre1` · `probe_pre2`): 호스트 `/dev/shm` 이 보임 (남의 항목 main1 50 · sub1 2,741) · `evaluation/oh` 쓰기 가능 + 다른 런 20 ~ 240 개 보임 · `logs` · `.eval_sessions` · 프롬프트 템플릿 쓰기 가능 · 채점 컨테이너의 `swebench_setup` 쓰기 가능. **패치 뒤** (`probe_post3`, 에이전트 9 + 채점 2 컨테이너, 두 노드): 전용 `/dev/shm` (남의 항목 0) · `evaluation/oh` 쓰기 불가 + 자기 런 1 개만 보임 (두 마운트 경로 모두) · 템플릿 · `swebench_setup` 쓰기 불가 · 호스트에 둔 표지가 어느 컨테이너에서도 안 보이고 끝난 뒤 그대로 · 양성 대조 (64 MB 쓰기 · python 공유 메모리 · 세마포어 9/9 · `mpirun` 2/2) 통과 |
  | 첫 시도의 실패를 탐침이 잡음 | `probe_post1` | `/dev/shm` 위에 롤아웃별 디렉토리를 붙이는 방법은 Apptainer 가 건너뛴다 ("source and destination must be identical when binding to /dev") — 판정 "문제 17 건". `--contain` 으로 바꿈 |
  | 회귀 — 미완 벌점 가짜 모델 시험 | `run_stub_unfinished.sh` on / off (`stubunf_on3` · `off3`) | 정답 패치 6/6 해결 · 턴 한도 6 개는 켬 −1 (마스킹 없음) · 끔 0 (마스킹) — 새 마운트에서도 채점이 된다 |
  | 빈 궤적 재실행 — 단위 | `test_rerun_loop.py` | 8/8. 패치를 뺀 사본에서는 실패 |
  | 빈 궤적 재실행 — 끝까지 (삭제 없이: 가짜 모델이 일부 과제의 첫 호출을 문맥 초과로 거절) | `run_stub_rerun.sh` on / off (`rerun_on1` · `off1`) | 켬: 거절한 6 과제가 한 번씩 다시 돌아 12/12 해결 · `Empty trajectory for` 6 줄. 끔: 6 과제의 출력이 빈 채 돌아옴 (문맥 한도 · 보상 −1 · 마스킹 없음 — 학습기에서는 배치 재시도가 되는 경로) |
  | 격리 사고의 흔적 점검 | `isolation_checks.py` (스모크 · 첫 step 점검기 · 감시가 함께 씀) | 자가 시험 15 건 + 감시의 증가분 규칙 6 건 통과. 사고가 난 `s6smoke` 에서 재시도 3 건 · 결과 파일 유실 12 건을 잡는다 |

  판정 기준 (점검 도구): 스모크 · 첫 step — 배치 재시도 · `Expected exactly one file` · `Empty trajectory for` 가 한 건이라도 있으면 실패, 호스트 표지 (`evaluation/oh` · `logs` · 두 노드 `/dev/shm`) 가 사라지면 실패, 호스트 Shmem 이 500 GB 를 넘으면 실패. 감시 (본 런) — 표지 유실 · Shmem 500 GB 초과 · 지난 점검 뒤 유실 + 재실행 3 건 이상 증가는 중단 조건, 1 ~ 2 건 증가 · Shmem 200 GB 초과는 보고. 200 · 500 GB 와 3 건은 잡음 바닥이 아니라 안전 한계로 고른 값이다.
  **적대적 검토** (같은 검증자): 패치는 타당. 점검은 두 번 "보완 필요" → 반영 뒤 스모크 쪽 "신뢰 가능". 지적과 반영: ① 재실행이 성공하면 롤아웃 사이로 번진 삭제가 점검을 통과한다 → 유실 · 재실행 줄을 실패 기준으로, 표지를 도입 ② 탐침이 두 마운트 경로 중 하나만 봤고 "1 개만 보임" 이 빈 디렉토리로도 통과한다 → 호스트 경로 별칭과 표지 가시성 추가 ③ `/dev/shm` 항목 수 비교는 늘어난 항목에 가려진다 → 표지로 대체 ④ SWE-Gym 채점 컨테이너의 `swebench_setup` 은 여전히 쓰기 가능 → 이 런의 데이터는 7,002/7,002 SWE-rebench, 실행기가 다른 종류가 섞이면 멈춘다 ⑤ 감시의 누적 기준은 며칠 안에 반드시 넘는다 → 증가분 기준.
  **GPU 스모크 `s6smoke2` (2026-11-28 10:00 ~ 10:45, 8 × 8 · 1 step · `teacher_swe_e2e_smoke_ctx16.jsonl` 16 과제 · 시작 `hf_s4/hf_step_00040` · commit `a354d8579`) — 통과.** 과제를 16 개로 늘린 까닭: 데이터가 섞여 들어가 4 × 8 로는 "문맥 상한 사례 1 개 이상" 이 우연히 안 채워질 수 있고 (`s6smoke` 에서 1 개), 동시에 도는 두 배치가 과제를 나눠 갖지 않게 하려는 것.

  | 기준 | 결과 |
  |---|---|
  | 벌점 대상이 보상 −1 · 손실에 남음 · 하니스 표지 | 23/23 (턴 한도 15 · 문맥 한도 8), 문맥 상한에서 끝난 것 2/2 |
  | 대상이 아닌 롤아웃 | 보상 0 이 34 · 1 이 7, 마스킹 1 (지표와 일치), 풀었는데 보상 0 인 것 0 |
  | advantage 재계산 | 64/64 일치 (벌점 대상 평균 −1.25 · 끝까지 간 실패 평균 +0.58) |
  | KL (기준 0.002) | 0.00143, 유효 시퀀스 63/64 |
  | 격리 | 배치 재시도 0 · 결과 파일 유실 0 · 빈 궤적 재실행 0 · 표지 4/4 유지 · 호스트 Shmem 최대 44 · 20 GB |
  | Traceback | 학습기 쪽 0 · 하니스 롤아웃 쪽 0 |
  | 첫 step 점검기 (`check_g1.py`) | 통과 — 짝지은 롤아웃 64/64 · 거부 표지 51 vs 지표 51 |

  에이전트 명령 실패는 128 롤아웃 중 3 건 (2.3% — `s4` 3.1% · `s5` 9.1% 보다 낮다, `--contain` 의 부작용으로 볼 것은 없었다. 16 과제의 표본이다). *정정 (2026-11-28 12:45)*: 처음 적은 비교값 `s4` 2.1% · `s5` 4.2% 는 로그 줄 수였다 — Gym 서버 로그는 같은 꼴의 줄을 `[repeated Nx across cluster]` 로 접어서 줄 수가 실제 건수보다 적다. 위 값은 롤아웃별 지표 파일 (`nemo_gym_metrics.json` 의 `agent_timed_out`) 로 다시 센 것이다 (`s4` 124/3,968 · `s5` 93/1,024).
  **남는 위험 (고치지 않고 적는다)**: 제 결과를 지운 롤아웃은 한 번 다시 돌고 또 비면 배치 재시도가 된다 · 첫 프롬프트가 문맥을 넘는 과제는 다시 돌아도 빈다 · 다시 돈 롤아웃의 첫 시도는 손실에 들어가지 않는다 (자기 환경을 망가뜨린 행동에 벌점이 없다) · 에이전트 명령이 실패한 롤아웃은 마스킹 없이 보상 0 (전과 같다, 결정 대기) · 에이전트가 `/trajectories_mount` 의 지표 파일을 고쳐 제 롤아웃을 마스킹할 수 있다 · `--contain` 의 최소 `/dev` (`/dev/fuse` · `/dev/full` 없음) 가 과제 테스트에 주는 영향은 탐침한 9 개 이미지 밖에서 재지 않았다 · 전용 `/dev/shm` 상한 약 1 TB (Shmem 감시로 본다) · 호스트 `/proc` · 네트워크 · opencode 경로.
- 결과는 이 절 아래에 적는다.

**본 런 `teacher_swe_e2e/s6` step 1 ~ 2 (2026-11-28 10:53 기동 · step 1 12:39 · step 2 12:52, commit `8603802b7`) — 결정 96 의 마지막 판정 통과 (KL 0.00162 · 0.00154, 기준 0.002 미만).**

| 항목 | step 1 | step 2 | 견줄 값 |
|---|---|---|---|
| Generation KL (기준 0.002 미만) | 0.00162 | 0.00154 | `s4` step 31 ~ 40 평균 0.00169 |
| 미완 벌점 (보상 −1, 손실에 남음) | 15.2% (턴 9.4 · 문맥 5.9) | 35.5% (턴 17.2 · 문맥 18.4) | `s5` step 1 · 2 에서 한도에 걸린 비율 29.7% · 45.3% (그때는 마스킹) |
| 해결률 | 3.1% (8/256) | 0.8% (2/256) | `s5` 4.7% · 0.0% |
| 보상 평균 | −0.121 | −0.348 | — |
| 마스킹 (유효 시퀀스) | 22.7% (198/256) | 7.4% (237/256) | `s5` 44 ~ 50% (한도에 걸린 것 포함) |
| 시간 초과 (마스킹되는 것) | 22.3% (57) | 6.6% (17) | `s5` 14.5% · 3.9% · 18.0% (셋째 배치) |
| logprob 필터로 마스킹 | 1 | 1 | `s4` step 1 ~ 40 가운데 6 개 step 에서 1 ~ 2 (step 당 64 롤아웃) |
| 패치를 낸 비율 (전체) | 62.1% | 71.5% | `s4` step 2 ~ 10 평균 76.9% |
| 끝까지 간 실패: 패치 · 턴 중앙 · 20 턴 미만 | 80.3% · 101 · 2.0% | 80.7% · 108 · 4.1% | `s5` 81.7% · 99 · 2.3% / 88.4% · 105 · 2.3% |
| 턴 수 평균 | 120.8 | 135.5 | `s4` step 2 ~ 10 평균 131.8 |
| 격리 | 배치 재시도 0 · 결과 파일 유실 0 · 빈 궤적 재실행 0 · 표지 4/4 · 호스트 Shmem 최대 27 · 18 GB | 같음 | 중단 기준: 표지 유실 · 3 건 이상 · 500 GB |
| W&B | `_step` 41 | `_step` 42 | `s4` 의 1 ~ 40 뒤에 이어짐 (42 행, 빠진 step 없음) |

- **G1 (`check_g1.py --steps 2`, 2026-11-28 12:52 ~ 13:14, `$NRL_ROOT/gates/swe_e2e_s6/s6/g1.txt`): 실패 (rc 1) — 기준 둘 미달, 정합 항목은 전부 통과.**

  | 항목 | step 1 | step 2 | 판정 |
  |---|---|---|---|
  | 짝지은 롤아웃 (학습기 조립 재현) | 256/256 | 256/256 | 통과 |
  | 거부 표지 (조립 재현 vs 학습기 지표) | 99 = 99.0 | 89 = 89.0 | 통과 |
  | 이력 있는 롤아웃의 거부 호출 확인 · 버려진 턴 · 표지 누락 · 거짓 표지 | 84/87 · 0 · 0 · 0 | 82/82 · 0 · 0 · 0 | 통과 |
  | 미완 벌점 대상 (턴 · 문맥) vs 지표 | 39 (24 · 15) = 39.0 | 91 (44 · 47) = 91.0 | 통과 |
  | 마스킹 대상 vs `num_mask_sample_filtered` · 풀었는데 보상 0 | 57 = 57.0 · 0 | 18 = 18.0 · 0 | 통과 |
  | KL (0.002 미만) · 유효 시퀀스 (128 이상) | 0.00162 · 198 | 0.00154 · 237 | 통과 |
  | **하니스 이력 없는 롤아웃 (상한 12.5%)** | **58/256 (22.7%) — 시간 초과 57 · 빈 이력 1** | 21/256 (8.2%) | **step 1 미달** (`s5` 도 step 1 에서 38/256 = 14.8% 로 미달) |
  | **`num_masked_seqs_by_logprob_error` (기준 0)** | **1** | **1** | **미달** (`s5` 0 · 0, `s4` 60 step 중 9 step 에서 1 ~ 2) |

  정의는 "어긋나면 중단 · 진단 · 보고" 다. 런은 멈추지 않았다 — 걸린 롤아웃은 둘 다 손실에서 빠지는 것이고 (마스킹 · 필터), 중단은 사용자 결정 사항이다. 진단 (`problem-diagnosis`) 과 독립 검증의 판정은 아래에 잇는다.
  **진단 · 독립 검증 (13:15 ~ 13:50): 두 항목 모두 "확인 (수정 포함)"** — 서사와 반론은 `KNOWN_ISSUES.md` (11-28).
  - 이력 없는 롤아웃: 롤아웃 128 개가 한꺼번에 뜨는 물결 (기동 직후 · 시스템이 빈 뒤의 셋째 배치) 에서 기동이 중앙 약 600 초 걸려 1,800 초 한도의 루프 시간이 줄고, 평소 길이의 긴 꼬리가 걸린다. 패치 전 `s5` 에도 같은 물결 효과가 있다 (동시 21% · 34% 대 엇갈림 0 ~ 8%). step 3 도 41/256 (16.0%). `s6` step 1 이 `s5` 보다 많은 것 (57 대 37, 같은 과제 · p 0.023) 은 step 1 에 한정되고 (step 3 은 41 대 46) 약 9 건을 가르지 못했다.
  - logprob 필터: `s4` 의 기저율 (대상 시퀀스 2,488 개 중 10 개 = 0.40%) 이면 대상 199 · 238 개인 step 의 55% · 62% 에서 1 개 이상이 나온다.
  - **두 기준은 step 당 64 롤아웃 때의 값이라 256 롤아웃의 물결 step 에서는 정상 상태에서도 깨진다** — 기준 보정은 측정 방식 변경이라 승인 · 적대적 검토 대상이다 (결정 대기). 그 전까지 G1 의 공식 판정은 "정합 항목 통과 · 기준 둘 미달 · 원인 진단 확인" 이다.
  - 영향: 걸린 롤아웃은 손실에서 빠졌다. 마스킹된 시간 초과는 보상 0 으로 그룹 기준선에 남아 (upstream 설계) 벌점이 든 그룹 9 ~ 13 개에서 남은 롤아웃의 advantage 를 평균 0.21 ~ 0.27 옮겼다 (부호 반전 0 · 절댓값 합 +2.1 ~ 2.3%). 되돌릴 근거는 없다 (검증자 판단).
  - 점검기 자체의 비용: 롤아웃마다 30 ~ 70 MB 인 마지막 호출 덤프를 읽어 512 롤아웃에 22 분 · NFS 약 45 GB 다. 런 중에 도는 점검으로는 무겁다 (보정 대상).
- 감시 (`monitor.py`) 판정은 두 step 모두 "보고할 것 있음" (중단 조건 없음). 보고 항목 셋을 `s4` · `s5` 와 견줬다 (읽기 전용):
  - **시간 초과 22.3% (step 1)**: 에이전트 명령 실패 74 건 (512 롤아웃, 14.5%) 은 전부 반환 코드 124 (제한 시간) 다 — 새 실패 종류는 없다. 롤아웃 시간 구성은 `s5` 와 같다: 컨테이너 기동 중앙 0.7 초 (같음) · 명령 실행 173 초 (`s5` 180) · 모델 호출 545 초 (597) · 런타임 연결 133 초 (`s5` 첫 배치 81 · 셋째 배치 159) · 둘째 배치는 전 항목이 같다 (연결 13.1 대 13.2 초). 첫 물결에 128 개 컨테이너가 한꺼번에 뜨며 런타임 연결 · 초기화가 느려지는 기존 현상이다 (`E2E_SANDBOX.md` §7.7). 패치 비율 62.1% 는 시간 초과 몫이 커서 내려간 값이고, 끝까지 간 롤아웃의 패치 비율은 80% 로 `s5` 와 같다.
  - **하니스 Traceback 3 줄**: 롤아웃 2 건 — 런타임 서버가 연결 중 죽음 (`Server process died`, 1 건) · 초기 설정 명령 시간 초과 (`Failed to run initial setup`). 에이전트 로그 전수로 세면 초기 설정 실패는 `s5` 10/1,024 · `s6` 9/687, 서버 죽음은 `s5` 0 · `s6` 1 이다.
  - **오류 종류 "other" 7 건 (1.4%)**: JSON 해석 오류 5 · 연결 끊김 2 — `s4` 에도 있던 두 종류다 (`s4` 33/3,968 = 0.8%: JSON 23 · 연결 끊김 2 · 그 밖 8).
- `--contain` 의 부작용으로 볼 것은 step 1 ~ 2 에서 찾지 못했다 (새 실패 종류 0 · 기동 시간 같음). 시간 초과 비율은 계속 본다 — 첫 물결 뒤 배치에서도 `s5` 셋째 배치처럼 18% 가 나온 적이 있다.
- 감시 도구 약점 (2026-11-28 발견, 고치지 않음 — 측정 방식 변경이라 승인 대기): 격리 점검이 Gym 서버 로그의 **줄 수**를 센다. Ray 가 5 초 안에 반복된 같은 꼴의 줄을 `[repeated Nx across cluster]` 한 줄로 접으므로 `Expected exactly one file` 이 한꺼번에 터지면 실제보다 적게 센다 (에이전트 명령 실패: 줄 47 · 실제 74). 0 이 아닌 값은 항상 한 줄 이상 남아 보고는 되지만, "3 건 이상 → 중단" 이 "1 ~ 2 건 → 보고" 로 읽힐 수 있다. 표지 유실 (중단 조건) 은 영향 없다. `Empty trajectory for` 는 서버 프로세스가 직접 찍어 접히지 않는다.

**본 런 `s6` step 3 ~ 5 (2026-11-28 13:52 · 14:30 · 15:11, 첫 체크포인트 `ckpt_s6/step_5` 153 GB · 15:10 저장)** — 감시 판정 "보고할 것 있음", 중단 조건 없음.

| step | KL | 엔트로피 | 생성 토큰 | 턴 | 턴당 최대 생성 | 패치 | 미완 벌점 | 해결률 | 마스킹 | 시간 초과 | logprob 필터 | 주기 (초) | lr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.00162 | 0.399 | 28,111 | 120.8 | 2,309 | 62.1% | 15.2% | 3.1% | 22.7% | 22.3% | 1 | — | 1e-7 |
| 2 | 0.00154 | 0.378 | 31,405 | 135.5 | 3,183 | 71.5% | 35.5% | 0.8% | 7.4% | 6.6% | 1 | 660 | 1.07e-6 |
| 3 | 0.00156 | 0.385 | 28,362 | 125.1 | 2,898 | 70.3% | 20.7% | 2.0% | 16.0% | 16.0% | 0 | 3,727 | 2.03e-6 |
| 4 | 0.00155 | 0.370 | 29,904 | 133.9 | 3,052 | 68.0% | 23.8% | 3.9% | 13.3% | 12.1% | 1 | 2,222 | 3e-6 |
| 5 | 0.00150 | 0.357 | 29,446 | 128.1 | 3,337 | 79.3% | 28.9% | 3.1% | 6.6% | 5.9% | 2 | 2,532 | 3e-6 |

- 격리: 배치 재시도 0 · 결과 파일 유실 0 · 빈 궤적 재실행 0 · 표지 4/4 (step 5 까지).
- 진단의 예측 ("넷째 배치부터는 128 개 동시 시작이 없어 시간 초과가 엇갈린 물결 수준") 은 step 4 · 5 에서 12.1% · 5.9% 로 맞았다.
- 감시의 G4 보고 "턴당 최대 생성 이동평균 1.46 배": 기준선이 다른 런 (`s4` step 2 ~ 10, 8 × 8 · 평균 2,190) 이다. 같은 가중치로 생성한 `s6` step 1 과 2 가 2,309 · 3,183 으로 갈리므로 과제 구성의 차이가 크다. `s6` 자체의 step 1 ~ 3 평균 2,796 대비로는 1.14 배다. 추세로 볼 것은 엔트로피다 — 0.399 → 0.357 (5 step 에 −10%, `s4` 의 step 값 범위 0.36 ~ 0.43 의 아래쪽 끝). G4 의 ±30% 안이고 계속 본다.
- logprob 필터는 5 step 에 5 건 (대상 시퀀스 1,116 개의 0.45% — `s4` 0.40%).
- 끝나는 모습 (`behaviour.py`): 끝까지 간 실패의 패치 비율 80 ~ 86% · 20 턴 미만 0.7 ~ 2.0% (벌점 없던 `s5` 2.3%) — 일찍 포기하는 쪽으로의 변화는 보이지 않는다.
- 학습 노드 (sub1) 의 공유 메모리가 step 5 저장 때 15 → 172 GB 로 올라 유지된다 — 정책 워커 8 개가 20 ~ 25 GB 씩 잡은 것이고 (`RssShmem`) `/dev/shm` 파일은 3.6 GB, 컨테이너와 무관하다 (롤아웃은 main1). `s4` 에서도 저장 때 그 노드의 호스트 메모리 최대가 211 GB 였다 (평소 15 ~ 17 GB). 감시의 보고 기준 200 GB · 중단 기준 500 GB 는 컨테이너가 호스트 공유 메모리를 채우는 것을 잡으려는 값이다 — step 10 저장에서 누적되는지 본다.
- step 주기: step 4 · 5 가 2,222 · 2,532 초 (약 40 분). 남은 213 step 이면 약 5.8 일 — 기동 전 추정 (step 당 68 분 · 약 10 일) 보다 짧다.

**본 런 `s6` step 6 ~ 10 (2026-11-28 15:45 ~ 18:29, 둘째 체크포인트 `ckpt_s6/step_10` · HF 반출 `hf_s6/hf_step_00005` 15:20 — 텐서 14,181 · 오류 0 · 동결 텐서 변화 0)** — 감시 판정 "보고할 것 있음", 중단 조건 없음.

| step | KL | 엔트로피 | 생성 토큰 | 턴 | 패치 | 미완 벌점 | 해결률 | 마스킹 | 시간 초과 | logprob 필터 | 주기 (초) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.00158 | 0.388 | 27,771 | 126.4 | 78.1% | 27.7% | 1.2% | 9.4% | 8.6% | 1 | 1,944 |
| 7 | 0.00161 | 0.395 | 28,915 | 131.1 | 61.7% | 18.0% | 0.0% | 21.5% | 21.1% | 1 | 2,632 |
| 8 | 0.00158 | 0.377 | 26,373 | 123.4 | 76.2% | 29.7% | 0.0% | 5.5% | 5.5% | 0 | 2,013 |
| 9 | 0.00156 | 0.375 | 28,133 | 129.7 | 79.7% | 27.3% | 6.6% | 7.0% | 6.2% | 2 | 2,178 |
| 10 | 0.00160 | 0.397 | 25,788 | 119.7 | 77.0% | 21.9% | 5.1% | 12.5% | 11.3% | 1 | 3,040 |

- 격리: 배치 재시도 0 · 결과 파일 유실 0 · 빈 궤적 재실행 0 · 표지 4/4 (step 10 까지).
- **G1 진단의 예측 하나가 틀렸다 — 동시 기동은 넷째 배치 뒤에도 작게 되풀이된다.** 예측은 "step 4 이후 시간 초과 1 ~ 16%" 였는데 step 7 이 21.1% 다. 시작 시각별로 보면 대기열이 비었다가 새 배치가 들어올 때 60 ~ 90 개가 한꺼번에 뜬다: 15:05 ~ 15:10 에 89 개 (기동 지연 중앙 219 · 145 초, 시간 초과 34% · 29%) · 16:25 ~ 16:30 에 120 개 (183 · 145 초, 8 ~ 9%) · 17:00 ~ 17:10 에 130 개 (154 ~ 187 초, 10 ~ 17%). 15:05 의 것은 step 5 의 저장 (15:07 ~ 15:10) 과 겹친다 — 학습 + 저장이 길어져 돌던 배치가 먼저 끝난 것으로 읽히지만 확인한 것은 시각의 겹침뿐이다. step 1 ~ 10 의 마스킹은 평균 11.8% (302/2,560) 이다.
- 마스킹된 롤아웃이 그룹 기준선에 남는 효과를 step 1 ~ 10 으로 다시 쟀다 (`diag_g1/mine/adv_steps.py`, step 1 은 검증자의 값과 같다): step 마다 남은 롤아웃 65 ~ 105 개 (약 30%) 의 advantage 가 평균 0.14 ~ 0.27 달라지고 (남은 롤아웃의 advantage 절댓값 평균은 약 0.7), 부호 반전은 0, 절댓값 합은 0.996 ~ 1.046 배 (합계 1.023 배) 다. 벌점이 없던 `s5` 는 704 롤아웃에서 6 개만 달라졌다. step 이 지나며 커지는 추세는 없다.
- 엔트로피는 0.357 (step 5) 뒤 0.375 ~ 0.397 로 돌아왔다 — 하락 추세가 아니었다. 턴당 최대 생성의 이동평균도 1.46 배 → 1.17 배.
- logprob 필터: 10 step 에 10 건 (대상 약 2,300 개의 0.43% — `s4` 0.40%).
- 학습 노드 공유 메모리: 둘째 저장 뒤에도 171 ~ 186 GB — 누적되지 않는다. 호스트 메모리는 저장 뒤 314 ~ 396 GB 에서 평평하다 (30 분 구간의 최소 ~ 최대, 15:30 부터).
- 끝나는 모습: 끝까지 간 실패의 패치 비율 79 ~ 89% · 20 턴 미만 1.3 ~ 6.9% (step 6 만 6.9%, `s5` 2.3%) · 턴 중앙 94 ~ 106.
- step 주기 (6 ~ 10): 평균 2,361 초 (39 분). 남은 208 step 이면 약 5.7 일.

**본 런 `s6` step 11 ~ 32 (2026-11-28 18:59 ~ 11-29 08:08, 체크포인트 5 ~ 30 여섯 개 · HF 반출 여섯 개 모두 텐서 14,181 · 오류 0 · 동결 텐서 변화 0)** — 감시 판정 "보고할 것 있음", 중단 조건 없음.
**감시가 끊긴 구간**: step 마다 도는 감시 루프가 step 15 (11-28 21:42) 에 끝난 뒤 다시 걸리지 않아 step 16 ~ 31 은 그때그때 판정하지 않았다. 11-29 08:36 에 감시를 돌려 기준선 뒤의 모든 창을 다시 봤다 (중단 조건 없음 · 격리 누적 0). 그 뒤로는 런이 끝날 때까지 도는 감시 루프 (`watch_s6.sh s6 218`) 와 보고 시점만 기다리는 `wait_step.sh` 를 따로 둔다.

| 구간 | 한도에 걸림 (벌점 −1) | 시간 초과 | 해결률 (롤아웃) | 성공이 1 개 이상인 과제 | 보상 평균 | 끝까지 간 실패: 수 · 패치 · 턴 중앙 · 20 턴 미만 |
|---|---|---|---|---|---|---|
| step 1 ~ 5 | 24.8% | — | 2.6% (33/1,280) | 12/160 | −0.223 | — |
| step 6 ~ 10 | 24.9% | — | 2.6% (33) | 9/160 | −0.223 | — |
| step 11 ~ 15 | 24.9% | — | 1.2% (15) | 7/160 | −0.237 | — |
| step 16 ~ 20 | 16.8% | — | 2.1% (27) | 10/160 | −0.147 | — |
| step 21 ~ 25 | 15.6% | — | 1.2% (16) | 5/160 | −0.144 | — |
| step 26 ~ 30 | 10.8% | — | 0.9% (11) | 8/160 | −0.099 | — |
| step 2 ~ 15 (끝나는 모습) | 25.6% | 10.0% | | | | 159 · 84.7% · 103 · 3.0% |
| step 16 ~ 25 | 16.2% | 7.7% | | | | 188 · 82.5% · 101 · 3.5% |
| step 26 ~ 32 | 10.6% | 6.3% | | | | 209 · 81.5% · 92 · 2.3% |

- **벌점의 효과는 나왔다**: 턴 한도 · 문맥 한도에 걸려 끝나는 롤아웃이 25% → 16% → 11% 로 줄었다. 줄어든 몫은 "끝까지 갔지만 실패" 로 갔다 (step 당 159 → 209 개). 고치지 않고 일찍 끝내는 쪽의 징후는 없다 — 끝까지 간 실패의 패치 비율 85 → 82% · 20 턴 미만 3.0 → 2.3% · 50 턴 미만 13 → 15%. 턴 중앙은 103 → 92 로 줄었다.
- **해결률은 오르지 않았다**: step 1 ~ 15 는 2.11% (81/3,840), step 16 ~ 32 는 1.42% (62/4,352), 차이 −0.68% (과제 단위 부트스트랩 95% −1.84 ~ +0.40%). 성공이 1 개 이상인 과제는 5.83% 대 5.15% (95% −3.57 ~ +2.08%). 내렸다고 할 근거도 아직 없다. **보상 평균 (W&B 의 `train/total_reward/mean`) 이 −0.22 → −0.09 로 오른 것은 −1 이 줄어서이지 성공이 늘어서가 아니다.**
- KL 0.00150 ~ 0.00181 (최대 step 28). 엔트로피가 0.36 ~ 0.40 → 0.40 ~ 0.44 로 오르고 KL 이 따라 오른다 — KL / 엔트로피 비율은 0.0040 ~ 0.0043 으로 그대로다.
- **턴 수 규칙이 곧 걸린다 (결정 95 의 "패치 생성률 또는 턴 수 −30%")**: `turns_per_sample/mean` 의 3 step 이동평균이 기준선 (131.8) 의 0.80 배 (step 30 ~ 32 평균 105.6, step 32 는 100.1) 다. 이 평균은 200 턴까지 가는 한도 롤아웃이 줄면 저절로 내려간다 (한도에 걸린 비율 25 → 9%). "일찍 포기" 를 보려던 규칙이 벌점이 의도한 효과에도 걸리는 것이다. 패치 생성률은 0.98 배로 그대로다.
- 격리: 배치 재시도 0 · 결과 파일 유실 0 · 빈 궤적 재실행 0 · 표지 4/4. 학습기 쪽 Traceback 0. 하니스 쪽 오류 줄은 초기 설정 시간 초과 25 · 연결 오류 9 · 런타임 서버 죽음 6 (접힌 줄 수, 전과 같은 종류).
- logprob 필터: 32 step 에 24 건 (기저율 안). 학습 노드 공유 메모리 165 ~ 185 GB 로 평평하다 (저장 여섯 번).
- step 주기: step 3 ~ 32 평균 37.8 분. 남은 186 step 이면 약 4.9 일 (12-04 새벽).

**본 런 `s6` 정지 — 2026-11-29 12:30, step 40 (체크포인트 `ckpt_s6/step_40` · 반출 `hf_s6/hf_step_00040` 12:30 확인 뒤). 결정 95 ⑤ 의 조건 (턴 수 −30%) 이 걸렸다.**

- 조건: `turns_per_sample/mean` 의 3 step 이동평균이 기준선 (131.8) 의 0.70 배 아래 — 창 끝 step 38 · 39 · 40 에서 0.695 · 0.679 · 0.645 배 (평균 91.6 · 89.5 · 85.0 턴). 이 런의 step 1 ~ 3 평균 (127.1) 대비로는 0.721 · 0.704 · 0.669 배. 패치 생성률은 0.80 ~ 0.83 으로 기준선 (0.77) 위다.
- 11-29 08:40 보고에서 "답이 없으면 닿을 때 멈춘다" 고 알렸고 답이 없어 그대로 했다. 감시 루프는 이 조건을 보고 (종료 코드 2) 로만 내므로 정지는 손으로 했다 (`stop_s6.sh s6 now`).
- 정리 (실행기 로그): 드라이버 rc 134 · Gym 서버 4 개 종료 · 컨테이너 161 개 → 0 (2 회) · FUSE 고아 0 · 남은 Gym 서버 0 · 점유 GPU 0 · 반출 8 개 · 반출 실패 0 · `/dev/shm` 항목 수 그대로 (66 · 2,749) · 표지 4/4. 두 노드 GPU 메모리 0 ~ 3 MiB, 남은 Ray 프로세스는 유휴 워커뿐.
- 버려진 것: 진행 중이던 step 41 (롤아웃 약 200/256).

| 구간 | 한도에 걸림 | 시간 초과 | 해결률 | 성공이 1 개 이상인 과제 | 끝까지 간 실패: 수 · 패치 · 턴 중앙 · 20 턴 미만 · 50 턴 미만 | 성공의 턴 중앙 | 롤아웃당 생성 토큰 |
|---|---|---|---|---|---|---|---|
| step 1 ~ 10 | 24.9% | 11.6% | 2.58% (66/2,560) | 21/320 (6.6%) | 156 · 84.1% · 102 · 2.6% · 14.7% | 46 | 28,421 |
| step 11 ~ 20 | 20.9% | 9.2% | 1.64% (42/2,560) | 17/320 (5.3%) | 173 · 84.0% · 104 · 3.5% · 13.5% | 69 | 27,483 |
| step 21 ~ 30 | 13.2% | 6.7% | 1.05% (27/2,560) | 13/320 (4.1%) | 201 · 82.3% · 96 · 2.9% · 15.2% | 89 | 25,367 |
| step 31 ~ 35 | 7.3% | 3.0% | 2.81% (36/1,280) | 13/160 (8.1%) | 220 · 82.9% · 90 · 3.0% · 16.3% | 54 | 22,468 |
| step 36 ~ 40 | 3.6% | 0.9% | 1.17% (15/1,280) | 7/160 (4.4%) | 240 · 82.0% · 82 · 3.7% · 19.3% | 60 | 20,361 |

- 읽기: 한도에 걸리는 롤아웃은 거의 사라졌고 (25 → 3.6%) 시간 초과도 줄었다 (11.6 → 0.9%). 그 뒤에도 끝까지 간 롤아웃이 계속 짧아진다 — 턴 중앙 102 → 82, 생성 토큰 −28%, 50 턴 미만 14.7 → 19.3%. 평균 턴 수의 하락은 한도 롤아웃이 준 것만으로는 설명되지 않는다 (한도 비율이 3% 일 때 구성 효과만으로는 약 0.78 배). 패치 비율 (84 → 82%) 과 20 턴 미만 (2.6 → 3.7%) 은 거의 그대로다. 해결률은 오르지 않았다 (구간별 2.6 · 1.6 · 1.1 · 2.8 · 1.2%).
- 엔트로피 0.40 → 0.47, KL 0.0016 → 0.0019 (비율 0.0040 ~ 0.0042 그대로), 롤아웃당 거부된 도구 호출 0.34 → 0.14.
- 원인 진단 (`problem-diagnosis`) 과 다음 단계의 선택지는 이 아래에 잇는다.

**본 런 `s6` 재개 — 2026-11-29 12:50, `ckpt_s6/step_40` 에서 같은 명령으로 (`RL_PLAN.md` 결정 97, 사용자 "왜 정지해 계속 진행해").** 정지는 승인 없는 것이었다 (`KNOWN_ISSUES.md` 11-29).
- 기동 전 점검: 레시피 검사 ERROR 0 · 런이 읽는 코드 (`nemo_rl/` · 레시피 · `runs/`) 는 기동 커밋 `8603802b7` 뒤로 변화 없음 · 두 노드 GPU 0 MiB · 재개 첫 step 의 NCCL 메모리 함정 대책 (`NCCL_MAX_NCHANNELS: "16"`) 은 부모 레시피에 있다.
- 재개 확인 (드라이버 로그): `successfully loaded checkpoint from …/ckpt_s6/step_40/policy/weights` · `Restoring replay buffer from checkpoint` · `Refitting policy generation with actual model weights` → `Updated weight version to 40` · `target_weight` 40 (빈 31 그룹) 과 41 (32 그룹) 배치 시작 · `wandb: Resuming run teacher_swe_e2e_s6`.
- 앞 구간 로그: `results/alpha/teacher_swe_e2e/s6_pre_resume_step40/` (`s6.steps1-40.log` · `rollout_groups.steps1-40.jsonl` · `swe_agents_train.steps1-40.log`). 그룹 로그는 이어 쓰기라 `s6/rollout_groups.jsonl` 에 전 구간이 있다.
- 감시: 턴 수 · 패치 생성률 조건은 보고만 한다 (결정 97). 재개 뒤 첫 step 들의 결과는 이 아래에 적는다.
- **재개 뒤 step 41 · 42 (14:14 · 14:24) — 통과.** KL 0.00201 · 0.00189 (KL / 엔트로피 0.00404 · 0.00409 — 엔트로피가 0.497 · 0.461 로 올라 KL 이 따라 오른 것), 유효 시퀀스 254 · 254, 해결률 1.2% · 2.3%, 한도에 걸림 0.4% · 3.5%, 시간 초과 0.7% · 0.0% (동시 기동이었지만 롤아웃이 짧아 한도 안에 끝났다), 평균 턴 74.5 · 83.2. 격리 표지 4/4 · 배치 재시도 0 · 결과 파일 유실 0. W&B 는 `_step` 81 · 82 로 이어졌다 (1 ~ 82, 빠진 step 없음).
  - 감시가 낸 "빈 궤적 재실행 1 건" 은 12:30 정지의 흔적이다: 12:25:18 에 시작한 롤아웃 (`leafwing-studios__leafwing-input-manager-573`) 이 엔진이 내려가며 `ClientResponseError` 로 끝나 모델 호출 기록 없이 돌아왔고, Gym 서버 로그의 `Shutting down` (58435 줄) 바로 뒤 (58441 줄) 에 재실행 줄이 찍혔다. 제 결과를 지운 롤아웃이 아니다.
  - 알아 둘 것: Gym 서버 로그는 재개 때 이어 쓰인다. 격리 점검의 "내려가기 전의 `No completion files found`" 는 첫 `Shutting down` 앞만 세므로 재개 뒤의 것은 세지 않는다 (보고 전용 값이다 — 중단 판정에 쓰는 유실 · 재실행 수는 전체를 센다). 그룹 로그의 step 41 에는 정지 전에 만들어져 버려진 그룹 21 개가 함께 들어 있다 (52 그룹 · 416 롤아웃 — 학습에 쓰인 것은 정지 뒤의 31 개와 체크포인트의 버퍼에 있던 1 개).

**본 런 `s6` step 43 ~ 50 (2026-11-29 15:06 ~ 18:20, 체크포인트 45 · 50 · 반출 5 ~ 45 정상)** — 감시 판정 "보고할 것 있음" (턴 수 · 생성 토큰의 ±30% 밖 — 결정 97 에 따라 보고만), 중단 조건 없음.

| 구간 | 한도에 걸림 | 끝낼 확률 [0,25) · [25,50) · [50,100) · [100,150) 턴 | 끝까지 간 실패: 패치 없는 비율 · 턴 중앙 · 20 턴 미만 · 50 턴 미만 | 해결률 | advantage 가 0 이 아닌 롤아웃 |
|---|---|---|---|---|---|
| step 1 ~ 10 | 24.9% | 0.018 · 0.093 · 0.289 · 0.420 | 15.9% · 102 · 2.6% · 14.7% | 2.58% | 78.3% |
| step 16 ~ 25 | 16.2% | 0.017 · 0.097 · 0.333 · 0.531 | 17.4% · 101 · 3.5% · 15.3% | 1.68% | 65.1% |
| step 26 ~ 35 | 9.1% | 0.020 · 0.118 · 0.450 · 0.649 | 17.3% · 91 · 2.6% · 15.7% | 1.84% | 45.5% |
| step 31 ~ 40 (기준 창) | 5.5% | 0.024 · 0.136 · 0.525 · 0.725 | 17.5% · 86 · 3.4% · 17.8% | 1.99% | 33.4% |
| step 42 ~ 45 | 1.5% | 0.037 · 0.191 · 0.630 · 0.882 | 18.5% · 76 · 3.5% · 23.0% | 2.05% (21/1,024) | 13.6% |
| step 46 ~ 50 | 0.2% | 0.047 · 0.234 · 0.757 · 0.914 | 18.2% · 68 · 3.7% · 26.9% | 2.50% (32/1,280) | 8.2% |

("끝낼 확률" = 그 턴 구간까지 살아 있던 롤아웃이 그 구간에서 끝낸 비율, 시간 초과 제외. `diag_stop40/mass.py` 의 `rows.json` 과 `behaviour.py` 로 냈다.)

- **조기 지표 하나가 걸렸다 — 한도에 걸리는 비율이 0 인데도 끝낼 확률이 계속 오른다**: [50,100) 턴 0.525 (기준 창) → 0.630 → 0.757 (step 간 표준편차 0.042). 진단의 판정 D ("단축은 적어도 십여 step 이어진다") 와 같은 방향이다. 끝까지 간 실패의 턴 중앙은 86 → 68.
- 걸리지 않은 지표: 패치 없이 끝낸 비율 17.5 → 18.2% (경보 +3.5 점) · 20 턴 미만 3.4 → 3.7% · 해결률 (step 42 ~ 50 에 53/2,304 = 2.30%, 새 과제 step 16 ~ 40 은 1.64% — 차이는 잡음 안).
- 손실에 든 롤아웃 가운데 advantage 가 0 이 아닌 것이 8.2% 로 줄었다 (처음 78%) — −1 이 사라져 대부분의 그룹에서 보상이 갈리지 않는다. 지금의 갱신 방향은 성공이 나온 소수 그룹 · 턴 단위 벌점 · 옵티마이저 모멘텀이 정한다.
- KL 0.00185 ~ 0.00202 (KL / 엔트로피 0.0040 ~ 0.0042 그대로) · 엔트로피 0.45 ~ 0.50 · 마스킹 0.4 ~ 2.3% · 격리 0 건 (정지 때의 1 건은 창에서 빠졌다) · 표지 4/4 · 학습 노드 공유 메모리 172 GB (저장 뒤, 전과 같다).
- step 주기: step 43 ~ 50 평균 29.5 분 (롤아웃이 짧아져 빨라졌다). 남은 168 step 이면 약 3.4 일 (12-03 새벽).

**본 런 `s6` step 51 ~ 60 (2026-11-29 18:47 ~ 22:41, 체크포인트 55 · 60 · 반출 5 ~ 55 정상 — 순환 보존 10 개라 `ckpt_s6/step_5` · `step_10` 은 지워졌고 반출본은 남아 있다)** — 감시 판정 "보고할 것 있음" (보고만), 중단 조건 없음.

| 구간 | 한도에 걸림 | 끝낼 확률 [0,25) · [25,50) · [50,100) 턴 | 끝까지 간 실패: 패치 없는 비율 · 턴 중앙 · 20 턴 미만 · 50 턴 미만 | 해결률 | 성공이 나온 과제 | 성공의 턴 p50 · p75 | advantage ≠ 0 |
|---|---|---|---|---|---|---|---|
| step 31 ~ 40 (기준 창) | 5.5% | 0.024 · 0.136 · 0.525 | 17.5% · 86 · 3.4% · 17.8% | 1.99% | 20/320 | 49 · 71 | 33.4% |
| step 46 ~ 50 | 0.2% | 0.047 · 0.234 · 0.757 | 18.2% · 68 · 3.7% · 26.9% | 2.50% | 10/160 | 37 · 50 | 8.2% |
| step 51 ~ 55 | 0.3% | 0.074 · 0.292 · 0.838 | 18.9% · 60 · 4.2% · 33.7% | 2.42% (31/1,280) | 9/160 | 20 · 28 | 7.5% |
| step 56 ~ 60 | 0.1% | 0.053 · 0.293 · 0.871 | 19.7% · 61 · 4.0% · 33.5% | 1.48% (19/1,280) | 8/160 | 25 · 34 | 5.6% |

- **단축이 느려졌다**: 평균 턴 수는 step 52 부터 60 ~ 67 에서 오르내린다 (61.1 · 64.6 · 60.1 · 61.5 · 61.0 · 62.6 · 67.2 · 61.5 · 63.0). 끝까지 간 실패의 턴 중앙 60 → 61 · 50 턴 미만 33.7 → 33.5% · [25,50) 턴의 끝낼 확률 0.292 → 0.293. [50,100) 턴의 끝낼 확률만 0.838 → 0.871 로 더 올랐다.
- 패치 없이 끝낸 비율은 17.5 → 19.7% (+2.2 점, 경보 +3.5 점 아래 — 천천히 오르는 중).
- 해결률: 새 과제끼리 step 16 ~ 40 은 1.64% (105/6,400), step 42 ~ 60 은 2.12% (103/4,864) — 내리지 않았다 (차이는 잡음 안). 성공이 나온 과제의 수는 구간마다 5 ~ 6% 로 같다. **성공한 롤아웃이 짧아졌다 (턴 p50 49 → 25, p75 71 → 34)** — 같은 수의 과제를 더 적은 턴에 푸는 것인지, 오래 걸리는 과제를 못 풀게 된 것인지는 이 자료로 가를 수 없다.
- 엔트로피가 기준선의 1.32 배 (0.527) 로 ±30% 띠를 넘었다 (감시 보고). KL 은 0.0020 ~ 0.0022 로 함께 올랐고 KL / 엔트로피 비율은 0.0040 ~ 0.0041 그대로다. 롤아웃이 짧아진 것과 같이 움직인다 (턴 수 127 → 62 에 엔트로피 0.40 → 0.53) — 원인은 따로 재지 않았다.
- 마스킹 0 ~ 2% · 시간 초과 0% · 롤아웃당 거부된 도구 호출 0.06 · 격리 0 건 · 표지 4/4 · 학습 노드 공유 메모리 167 GB.
- step 주기: step 51 ~ 60 평균 26 분. 남은 158 step 이면 약 2.9 일 (12-02 저녁).

**본 런 `s6` step 61 ~ 70 (2026-11-29 22:56 ~ 11-30 03:05, 체크포인트 65 · 70 · 반출 5 ~ 65 정상)** — 감시 판정 "보고할 것 있음" (보고만), 중단 조건 없음.

| 구간 | 끝낼 확률 [0,25) · [25,50) · [50,100) 턴 | 끝까지 간 실패: 패치 없는 비율 · 턴 중앙 · 20 턴 미만 · 50 턴 미만 | 해결률 | 성공이 나온 과제 | 성공의 턴 p50 · p75 | advantage ≠ 0 |
|---|---|---|---|---|---|---|
| step 31 ~ 40 (기준 창) | 0.024 · 0.136 · 0.525 | 17.5% · 86 · 3.4% · 17.8% | 1.99% | 6.2% | 49 · 71 | 33.4% |
| step 56 ~ 60 | 0.053 · 0.293 · 0.871 | 19.7% · 61 · 4.0% · 33.5% | 1.48% | 5.0% | 25 · 34 | 5.6% |
| step 61 ~ 65 | 0.057 · 0.370 · 0.928 | **22.1%** · 55 · 3.7% · 40.6% | 1.48% (19/1,280) | 4.4% | 25 · 32 | 5.0% |
| step 66 ~ 70 | 0.050 · 0.349 · 0.957 | **21.3%** · 55 · 3.4% · 38.5% | 1.48% (19/1,280) | 5.0% | 36 · 54 | 5.0% |

- **정정 — 단축은 멈추지 않았다.** step 60 보고에서 "느려졌다" 고 했는데 평균 턴 수는 62 → 55 로 더 내렸다 (step 61 ~ 70: 61.5 · 58.5 · 57.1 · 54.7 · 53.8 · 62.7 · 55.5 · 54.3 · 53.8 · 55.3, 기준선의 0.41 배). 50 턴까지 간 롤아웃의 96% 가 100 턴 전에 끝낸다.
- **조기 지표 "패치 없이 끝낸 비율" 이 경보 문턱을 넘었다**: 기준 창 17.5% → 22.1% · 21.3% (+4.6 · +3.8 점, 문턱 +3.5 점, 5 step 창 둘 연속). step 값은 56 ~ 70 에 19.0 · 22.6 · 18.4 · 18.7 · 19.9 · 19.6 · 23.0 · 24.3 · 18.2 · 25.4 · 23.7 · 17.9 · 20.3 · 24.0 · 20.7.
- 해결률은 변했다고 할 수 없다: 새 과제끼리 step 16 ~ 40 은 1.64%, 42 ~ 55 는 2.34%, 56 ~ 70 은 1.48% — (56 ~ 70) − (16 ~ 40) = −0.16% (과제 단위 부트스트랩 95% −1.10 ~ +0.83%). 성공이 나온 과제는 5.38% 대 4.79% (95% −3.12 ~ +2.00%).
- 엔트로피 1.43 배 (0.571) · KL 0.0022 ~ 0.0024 (KL / 엔트로피 0.0040 ~ 0.0041 그대로) · 한도에 걸림 0% · 시간 초과 0% · 마스킹 0 ~ 1.6%.
- 격리: "빈 궤적 재실행 +1" 은 한 롤아웃 (`caikit__caikit-583`, 11-30 02:24) 이 **제 컨테이너의 `/tmp` 를 지운** 것이다 — 에이전트 로그에 `FileNotFoundError: '/tmp/openhands_workspace_…'` (작업 디렉토리 삭제 · 재시도 세 번 모두 `mkdtemp` 실패). 그 롤아웃만 한 번 다시 돌았고 (Gym 패치 0004 의 재실행), 배치 재시도 0 · 다른 롤아웃의 결과 유실 0 · 표지 4/4 — 격리가 의도대로 막았다. 재개 뒤 약 7,400 롤아웃에 1 건.
- 하니스 쪽 Traceback 6 줄 (재개 뒤 로그): 위 1 건과 초기 설정 오류. 학습기 쪽 0.
- step 주기: step 61 ~ 70 평균 26.4 분. 남은 148 step 이면 약 2.7 일 (12-02 저녁).

**본 런 `s6` step 71 ~ 80 (2026-11-30 03:16 ~ 06:54, 체크포인트 75 · 80 · 반출 5 ~ 75 정상)** — 감시 판정 "보고할 것 있음" (보고만), 중단 조건 없음.

| 구간 | 끝낼 확률 [0,25) · [25,50) · [50,100) 턴 | 끝까지 간 실패: 패치 없는 비율 · 턴 중앙 · 20 턴 미만 · 50 턴 미만 | 해결률 | 성공이 나온 과제 | 성공의 턴 p50 · p75 | advantage ≠ 0 |
|---|---|---|---|---|---|---|
| step 31 ~ 40 (기준 창) | 0.024 · 0.136 · 0.525 | 17.5% · 86 · 3.4% · 17.8% | 1.99% | 6.2% | 49 · 71 | 33.4% |
| step 66 ~ 70 | 0.050 · 0.349 · 0.957 | 21.3% · 55 · 3.4% · 38.5% | 1.48% | 5.0% | 36 · 54 | 5.0% |
| step 71 ~ 75 | 0.061 · 0.417 · 0.968 | 21.6% · 52 · 4.4% · 45.5% | 1.41% (18/1,280) | 4.4% | 25 · 34 | 5.0% |
| step 76 ~ 80 | 0.054 · 0.431 · 0.978 | 21.7% · 51 · 4.0% · 46.7% | 2.03% (26/1,280) | 5.6% | 34 · 37 | 6.3% |

- 패치 없이 끝낸 비율은 21 ~ 22% 에서 더 오르지 않았다 (기준 17.5%, 네 창 연속 문턱 위). 단축은 느리게 이어진다 — 평균 턴 수 52.6 (기준선의 0.40 배), 50 턴 미만 46.7%, [25,50) 턴의 끝낼 확률 0.349 → 0.431.
- 해결률: 새 과제끼리 step 16 ~ 40 은 1.64%, step 61 ~ 80 은 1.60% — 차이 −0.04% (과제 단위 부트스트랩 95% −0.95 ~ +0.89%). 성공이 나온 과제 5.38% 대 4.84% (95% −2.81 ~ +1.78%).
- 엔트로피 1.51 배 (0.601) · KL 0.0023 ~ 0.0024 (비율 0.0040 ~ 0.0041 그대로) · 한도 0 ~ 0.4% · 시간 초과 0% · 격리 0 건 (지난 창 뒤 증가 없음) · 표지 4/4.
- step 주기: step 71 ~ 80 평균 22.9 분. 남은 138 step 이면 약 2.2 일 (12-02 정오 무렵).

**본 런 `s6` step 81 ~ 90 (2026-11-30 07:32 ~ 11:22, 체크포인트 85 · 90 · 반출 5 ~ 85 정상)** — 감시 판정 "보고할 것 있음" (보고만), 중단 조건 없음.

| 구간 | 끝낼 확률 [0,25) · [25,50) · [50,100) 턴 | 끝까지 간 실패: 패치 없는 비율 · 턴 중앙 · 20 턴 미만 · 50 턴 미만 | 해결률 | 성공이 나온 과제 | advantage ≠ 0 |
|---|---|---|---|---|---|
| step 31 ~ 40 (기준 창) | 0.024 · 0.136 · 0.525 | 17.5% · 86 · 3.4% · 17.8% | 1.99% | 6.2% | 33.4% |
| step 76 ~ 80 | 0.054 · 0.431 · 0.978 | 21.7% · 51 · 4.0% · 46.7% | 2.03% | 5.6% | 6.3% |
| step 81 ~ 85 | 0.050 · 0.453 · 0.978 | 21.3% · 51 · 2.9% · 48.4% | 1.88% (24/1,280) | 4.4% | 3.8% |
| step 86 ~ 90 | 0.058 · 0.432 · 0.982 | **27.4%** · 51 · 4.4% · 46.9% | 1.48% (19/1,280) | 4.4% | 4.4% |

- 단축은 멈췄다 — 끝까지 간 실패의 턴 중앙이 네 구간째 51, 평균 턴 수 52 안팎, 50 턴 미만 47 ~ 48%.
- **패치 없이 끝낸 비율이 한 단계 더 올랐다**: 21.3% → 27.4% (기준 17.5%). step 값은 81 ~ 90 에 22.9 · 22.4 · 15.4 · 18.2 · 27.5 · 25.2 · 29.2 · 21.8 · 26.9 · 34.1.
- 해결률: 새 과제끼리 step 16 ~ 40 은 1.64%, step 71 ~ 90 은 1.70% — 차이 +0.06% (과제 단위 부트스트랩 95% −0.89 ~ +1.01%).
- 엔트로피 1.53 배 (0.605) · KL 0.0024 ~ 0.0025 · 한도 0% · 시간 초과 0 ~ 0.4% · 격리 0 건 (증가 없음) · 표지 4/4.
- step 주기: step 81 ~ 90 평균 약 25 분. 남은 128 step 이면 약 2.2 일 (12-02 저녁).

**`gen_kl_error` 가 계속 오르는 까닭 — 진단과 독립 검증 (2026-11-30 11:20 ~ 12:10, 사용자 질문 "gen kl error 가 계속 증가하는 이유가 뭘까"). 판정: A 확인 (수정 포함) · B 확인 (수정 포함) · C 증거 부족.** 진단서 · 스크립트 `$NRL_ROOT/gates/swe_e2e_s6/s6/diag_kl/` (`diagnosis.md` 끝의 "독립 검증 뒤의 수정").

| 주장 | 판정 | 요지 |
|---|---|---|
| A. KL 상승은 엔트로피에 비례한 것이고 생성 · 학습의 정합은 그대로다 | 확인 | `gen_kl_error` = 0.00392 × `approx_entropy` + 0.00008, 상관 0.998 (90 step). 10 step 구간의 비율 0.00404 ~ 0.00412. 가중치 시차 · 낡은 캐시의 몫은 시차가 없는 step (1 · 2 · 41) 과 이웃을 견줘 약 1 ~ 2% (상한 약 4%) |
| B. 엔트로피 상승은 구성 효과만이 아니다 | 확인 (좁혀서) | 구성의 몫 37 ~ 40%. 길이를 맞춘 롤아웃에서도 토큰당 NLL 0.446 → 0.617. 같은 문맥 (첫 1 ~ 3 턴) 에서는 +15% 뿐 — 정책이 퍼진 성분은 실재하지만 작고, 대부분의 상승은 문맥이 갈리는 중반 이후에 있어 가르지 못한다 |
| C. 엔트로피 상승은 단축과 같은 갱신이 만들었다 | 증거 부족 | 단축보다 10 ~ 20 step 늦고, 보상 신호가 가장 약한 구간 (step 41 ~ 60) 에서 가장 빨리 올랐다. 지연 효과 · 신호 없는 갱신의 표류 · 행동 구성 변화 셋을 가르지 못한다 |

- 도구 호출 부분의 NLL 이 두 배가 된 것은 인자의 다양성이다 (임시 테스트 · 재현 스크립트를 셸로 쓰는 턴이 24 롤아웃당 29 → 105). 형식 지표는 모두 좋아졌다 (하니스가 거부한 호출 롤아웃당 0.43 → 0.036).
- 감시의 중단 기준 0.004 는 엔트로피 0.99 에 해당한다 — 지금 추세로는 step 200 ~ 280. 정합은 비율 (`kl_ratio`) 로 본다.
- 엔트로피 상승이 건강한지 나쁜지는 학습 중 자료로 판정할 수 없다 (나쁜 쪽: 해결률 평탄 · 신호가 가장 약할 때 가장 빨리 오름; 건강한 쪽: 형식 지표 개선 · 붕괴형 턴 없음 · 증가 속도 둔화).

**본 런 `s6` step 91 ~ 100 (2026-11-30 11:46 ~ 15:45, 체크포인트 95 · 100 · 반출 5 ~ 95 정상)** — 감시 판정 "보고할 것 있음" (보고만), 중단 조건 없음.

| 구간 | 끝까지 간 실패: 패치 없는 비율 · 턴 중앙 · 20 턴 미만 · 50 턴 미만 | 해결률 | 성공이 나온 과제 | advantage ≠ 0 |
|---|---|---|---|---|
| step 31 ~ 40 (기준 창) | 17.5% · 86 · 3.4% · 17.8% | 1.99% | 6.2% | 33.4% |
| step 86 ~ 90 | 27.4% · 51 · 4.4% · 46.9% | 1.48% | 4.4% | 4.4% |
| step 91 ~ 95 | 27.0% · 53 · 3.8% · 45.0% | 1.56% (20/1,280) | 5.0% | 5.0% |
| step 96 ~ 100 | 25.4% · 53 · 3.8% · 43.0% | 1.72% (22/1,280) | 5.0% | 5.0% |

- 움직임이 멎었다: 평균 턴 수 46 ~ 56 (step 71 부터 52 ~ 54 안팎) · 끝까지 간 실패의 턴 중앙 51 ~ 53 · 엔트로피 0.57 ~ 0.62 (기준선의 1.50 배, step 81 ~ 90 의 0.605 와 같다) · KL 0.0024 ~ 0.0026 (비율 0.0041 ~ 0.0043).
- 패치 없이 끝낸 비율은 25 ~ 27% 에 머문다 (기준 17.5%).
- 해결률: 새 과제끼리 step 16 ~ 40 은 1.64%, step 81 ~ 100 은 1.66% — 차이 +0.02% (과제 단위 부트스트랩 95% −0.92 ~ +0.98%). 성공이 나온 과제 5.38% 대 4.69% (95% −2.97 ~ +1.59%).
- 한도 0 ~ 0.4% · 시간 초과 0 ~ 0.4% · 격리 0 건 (증가 없음) · 표지 4/4.
- step 주기: step 91 ~ 100 평균 26.2 분. 남은 118 step 이면 약 2.1 일 (12-02 저녁).

**본 런 `s6` step 101 ~ 110 (2026-11-30 16:09 ~ 20:09, 체크포인트 105 · 110 · 반출 5 ~ 105 정상)** — 감시 판정 "보고할 것 있음" (보고만), 중단 조건 없음.

| 구간 | 끝까지 간 실패: 패치 없는 비율 · 턴 중앙 · 50 턴 미만 | 해결률 | 성공이 나온 과제 |
|---|---|---|---|
| step 16 ~ 40 | 17.5% · 93 · 16.3% | 1.64% (105/6,400) | 5.4% (43/800) |
| step 42 ~ 60 | 18.8% · 66 · 29.6% | 2.12% (103/4,864) | 5.6% (34/608) |
| step 61 ~ 80 | 21.7% · 53 · 42.8% | 1.60% (82/5,120) | 4.8% (31/640) |
| step 81 ~ 100 | 25.3% · 52 · 45.8% | 1.66% (85/5,120) | 4.7% (30/640) |
| step 101 ~ 110 | 24.8% · 55 · 38.8% | **1.02% (26/2,560)** | **3.8% (12/320)** |

- 최근 10 step 의 해결률이 1.02% 로 가장 낮은 구간과 같다 (step 21 ~ 30 이 1.05% 였다). step 106 ~ 110 은 0.70% (9/1,280) · 성공이 나온 과제 5/160. 새 과제의 step 16 ~ 40 과 견주면 −0.62% (과제 단위 부트스트랩 95% −1.52 ~ +0.28%), 성공이 나온 과제 −1.62% (95% −4.12 ~ +1.00%) — 구간이 0 을 포함한다. 앞 절반 (16 ~ 60) 대 뒤 (61 ~ 110) 는 1.81% 대 1.51% (95% −0.95 ~ +0.36%).
- 나머지는 그대로다: 평균 턴 52 ~ 59 · 엔트로피 0.57 ~ 0.61 (1.46 배) · KL 0.0024 ~ 0.0026 · 패치 없이 끝낸 비율 22.6% · 27.0% · 한도 0% · 시간 초과 0 ~ 0.8% · 격리 0 건 · 표지 4/4.
- step 주기: 평균 26.5 분. 남은 108 step 이면 약 2.0 일 (12-02 저녁).

**본 런 `s6` step 111 ~ 120 (2026-11-30 20:35 ~ 12-01 00:52, 체크포인트 115 · 120 · 반출 5 ~ 115 정상)** — 감시 판정 "보고할 것 있음" (보고만), 중단 조건 없음. **새 변화 둘.**

**① 생성 · 학습 logprob 의 어긋남이 엔트로피 대비로 오르기 시작했다 (감시 G3 발동).** 11-30 낮의 진단 ("비율은 일정, 정합은 그대로") 은 step 90 까지의 자료였다. 그 뒤로 달라졌다.

| 구간 | `gen_kl_error` / 엔트로피 | (`token_mult_prob_error` − 1) / 엔트로피 | `policy_kl_error` / 엔트로피 (중앙) | logprob 필터 (10 step 합) | `is_oob_ratio` | 엔트로피 |
|---|---|---|---|---|---|---|
| step 1 ~ 90 (10 step 구간들) | 0.00404 ~ 0.00412 | 0.0556 ~ 0.0583 | 0.0053 ~ 0.0074 | 2 ~ 10 | 1.3e-5 ~ 2.3e-5 | 0.38 → 0.60 |
| step 91 ~ 100 | 0.00415 | 0.0562 | 0.0059 | 4 | 2.7e-5 | 0.599 |
| step 101 ~ 110 | 0.00423 | 0.0585 | 0.0088 | 2 | 3.5e-5 | 0.589 |
| step 111 ~ 120 | **0.00435** | **0.0657** | **0.0168** | 11 | 4.2e-5 | 0.586 |

감시는 step 120 에서 `mpe_ratio` 의 이동평균이 기준선의 1.23 배 (기준 1.2 배 — 보고 조건) 라고 냈다. `gen_kl_error` 의 절댓값은 0.0025 ~ 0.0026 (중단 기준 0.004). 엔트로피는 멎어 있으므로 이번 상승은 엔트로피의 그림자가 아니다. 원인은 모른다 — 후보: 가중치를 갱신해도 남는 낡은 prefix KV 캐시 (엔진은 step 41 에 새로 떴고 그 뒤 80 번 갱신됐다) · 생성과 학습 사이 가중치 시차의 몫이 커짐 · 엔진 일부의 이상. 진단 (`problem-diagnosis`) 진행 중.

**독립 검증 1 단계 (12-01 01:15, 증상만 받은 새 에이전트): 원인 미확정 — 지금 자료로는 가를 수 없다.** 상승은 실제 변화다 (표준오차의 약 15 배, 꼬리 지표가 더 크게 — `policy_kl` 비율 × 2.6). 후보는 두 묶음: ① 엔진 수명에 묶인 것 (공용 prefix 4,833 ~ 6,587 토큰의 KV · GDN 상태가 엔진 기동 시점의 가중치로 남는다 — 갱신 때 캐시를 비우지 않는 것은 코드로 확인, 엔진 기동 뒤 가중치 이동량이 step 91 부터 처음 가 보는 범위 (expert 상대 8.3e-4 ~ 11.0e-4, 재개 전 최대 3.2e-4 · `s4` 최대 5.7e-4)) ② 정책 상태에 묶인 것 (시차의 몫 — 직접 잰 값 1.7 ± 0.7% 라 +7% 를 만들기 어렵다 · 토큰 구성 · 라우팅 취약성). 엔진 하나의 이상은 낮음 (상승이 step 마다 고르다). 가르는 측정은 엔진 재기동 (정지 → 재개 뒤 2 ~ 10 step 의 비율) 이고 승인 대상이다. 상태 기록 `$NRL_ROOT/gates/swe_e2e_s6/s6/diag_ratio/notes.md`.

**② 해결률이 최근 20 step 에서 낮다.**

| 구간 | 해결률 | 성공이 나온 과제 | 끝까지 간 실패: 패치 없는 비율 · 턴 중앙 |
|---|---|---|---|
| step 16 ~ 40 | 1.64% (105/6,400) | 5.4% | 17.5% · 93 |
| step 42 ~ 60 | 2.12% | 5.6% | 18.8% · 66 |
| step 61 ~ 80 | 1.60% | 4.8% | 21.7% · 53 |
| step 81 ~ 100 | 1.66% | 4.7% | 25.3% · 52 |
| step 101 ~ 110 | 1.02% (26/2,560) | 3.8% | 24.8% · 55 |
| step 111 ~ 120 | 1.02% (26/2,560) | 3.4% | 26.2% · 58 |

step 16 ~ 100 (1.72%) 대 101 ~ 120 (1.02%) 의 차이는 −0.71% — 과제 단위 부트스트랩 95% −1.28 ~ −0.12%, 차이가 0 이상일 비율 0.011. 성공이 나온 과제는 5.11% 대 3.59% (95% −3.17 ~ +0.17%, 0.040). step 16 ~ 40 과만 견주면 −0.62% (95% −1.42 ~ +0.14%, 0.057). **창을 자료를 본 뒤에 골랐으므로 이 확률은 실제보다 작게 나온다** — "내렸을 가능성이 높아졌다" 까지다. **정정 (12-01 01:15, 검증자 계산)**: 창을 사후에 고른 것을 보정하면 우연과 구별되지 않는다 — 20 step 창 86 개 가운데 최솟값이 1.02% 이하일 확률이 0.48 이다 (창을 미리 정했다면 단측 p 0.03). 쉬운 과제 (8 개 중 6 개 이상 해결) 그룹이 그 구간에 0/640 이었다. "가능성이 높아졌다" 도 지나친 표현이었다. **미리 정한 창**: step 124 ~ 143 을 step 16 ~ 100 (1.72%) 과 견준다 (12-01 01:20 에 정함 — step 121 배치의 일부는 이미 봤으므로 아직 수집이 시작되지 않은 step 부터).

- 그 밖: 평균 턴 54 ~ 63 (조금 올랐다) · 엔트로피 0.57 ~ 0.61 · 한도 0% · 시간 초과 0 ~ 1.6% · 격리 0 건 · 표지 4/4 · step 주기 28 분 · 남은 98 step 약 1.9 일 (12-02 밤).

**본 런 `s6` step 121 ~ 130 (2026-12-01 01:08 ~ 04:59, 체크포인트 125 · 130 · 반출 정상)** — 감시 판정 "보고할 것 있음" (보고만), 중단 조건 없음.

| 구간 | `gen_kl_error` / 엔트로피 | (`token_mult_prob_error` − 1) / 엔트로피 | `policy_kl_error` / 엔트로피 (중앙) | logprob 필터 (10 step 합) | `is_oob_ratio` | 엔트로피 | 해결률 | 패치 없이 끝낸 비율 |
|---|---|---|---|---|---|---|---|---|
| step 81 ~ 90 | 0.00406 | 0.0562 | 0.0074 | 2 | 2.3e-5 | 0.605 | 1.68% | 24.4% |
| step 91 ~ 100 | 0.00415 | 0.0562 | 0.0059 | 4 | 2.7e-5 | 0.599 | 1.64% | 26.2% |
| step 101 ~ 110 | 0.00423 | 0.0585 | 0.0088 | 2 | 3.5e-5 | 0.589 | 1.02% | 24.8% |
| step 111 ~ 120 | 0.00435 | 0.0657 | 0.0168 | 11 | 4.2e-5 | 0.586 | 1.02% | 26.2% |
| step 121 ~ 130 | 0.00435 | **0.0729** | **0.0247** | **33** | 5.5e-5 | 0.615 | 2.50% | **29.5%** |

- **어긋남의 꼬리가 더 빨리 커진다**: logprob 필터에 걸린 시퀀스가 10 step 에 2 · 4 · 2 · 11 · 33 건 (최근은 step 당 3.3 건 — 시퀀스의 1.3% 가 손실에서 빠진다). `policy_kl_error` 비율은 초반의 약 4 배, 곱셈 오차 비율은 +30%. `gen_kl_error` / 엔트로피의 평균이 0.00435 에서 멈춘 것은 필터가 큰 오차의 시퀀스를 평균에서 빼기 때문일 수 있다 (확인하지 않았다). `gen_kl_error` 절댓값 0.0027 (중단 기준 0.004). 감시 G3 는 창 끝 step 120 ~ 130 가운데 8 개에서 걸렸다 (최대 1.32 배).
- **해결률은 되돌아왔다**: step 121 ~ 130 에 2.50% (64/2,560, 쉬운 과제 3 개) — step 101 ~ 120 의 1.02% 는 우연이었다는 검증자의 판단과 맞는다. 미리 정한 창 (step 124 ~ 143) 은 진행 중이고 step 124 ~ 130 은 2.46% (44/1,792) 다.
- 패치 없이 끝낸 비율이 계속 오른다: 10 step 구간으로 17.5 (31 ~ 40) · 19.3 · 21.7 · 21.6 · 24.4 · 26.2 · 24.8 · 26.2 · 29.5%.
- 엔트로피 0.58 ~ 0.64 (1.56 배, 다시 조금 올랐다) · 평균 턴 55 ~ 62 · 한도 0 ~ 0.4% · 시간 초과 0% · 격리 0 건 · 표지 4/4 · step 주기 24.8 분 · 남은 88 step 약 1.5 일 (12-02 오후).

**거부된 도구 호출이 준 까닭 — 호출 수 · 턴 위치 · 같은 위치의 거부율로 나눔 (2026-11-30 13:00, 사용자 질문 "tool 형식을 잘 지켜서 줄어든 건지, 사용하는 tool 자체가 줄어든 건지"). 내 측정이고 독립 검증은 받지 않았다.** 스크립트 `$NRL_ROOT/gates/swe_e2e_s6/s6/diag_toolcalls/toolcalls.py`.

- 전체 (TensorBoard, 모든 롤아웃): 롤아웃당 거부된 호출 0.434 (step 1 ~ 10) → 0.036 (step 81 ~ 90), 12 분의 1. 롤아웃당 턴 127.4 → 51.8 (0.41 배), 턴당 거부율 0.341% → 0.069% (0.20 배). 줄어든 것의 약 3 분의 1 (로그 기준 36%) 은 호출 수, 약 3 분의 2 는 호출당 거부율이다.
- 표본 (호출 기록에서 호출과 그 결과를 짝지어 학습기와 같은 규칙으로 셈 — early 80 롤아웃 · 9,424 호출 · 거부 24, late 250 롤아웃 · 12,952 호출 · 거부 11):

  | | early (step 1 ~ 10) | late (step 81 ~ 90 무렵) |
  |---|---|---|
  | 롤아웃당 도구 호출 | 117.8 | 51.8 |
  | 도구 없이 끝난 턴 | 0.16% | 0.07% |
  | 호출당 거부율 | 0.255% | 0.085% |
  | 턴 1 ~ 50 의 호출당 거부율 | 0.157% (6/3,833) | 0.065% (7/10,794) |
  | 턴 51 ~ 100 | 0.335% (10/2,984) | 0.186% (4/2,145) |
  | 셸 (보기 · 실행) 의 거부율 | 0.189% (12/6,336) | 0.062% (5/8,015) |
  | 도구 구성: 셸 · 전용 도구 (편집 · 읽기 · 검색 등) | 84% · 16% | 74% · 26% |
  | 틀별 거부율 (CodeAct · Codex · OpenCode) | 0.31 · 0.20 · 0.25% | 0.08 · 0.11 · 0.07% |

- 분해 (롤아웃당 거부 0.300 → 0.044, 표본): 호출 수가 준 몫 × 0.44 · 뒤 턴 (거부가 두 배 잦은 51 턴 이후) 의 호출이 사라진 몫 × 0.74 · 같은 턴 위치에서 거부율이 내린 몫 × 0.45. 로그 기준 43% · 16% · 42%.
- 같은 턴 위치 (1 ~ 50) 의 거부율 하락은 우연으로 보기 어렵다 (early 의 비율이면 late 에 16.9 건이 기대되는데 7 건 — 그 이하일 확률 0.006). 셸 도구만 봐도 같다 (기대 15.2 건 · 관측 5 건 · 0.002). 거부 사건이 24 · 11 건뿐이라 배율의 폭은 넓다 (같은 위치의 하락은 대략 2 ~ 4 배).
- **도구를 덜 쓰게 된 것은 아니다**: 턴마다 도구를 부르는 비율은 그대로 (99.8% → 99.9%) 이고, 셸이 아닌 전용 도구의 몫은 오히려 늘었다 (16 → 26%, `str_replace_editor` 6.3 → 9.8%). 거부의 대부분은 두 구간 모두 "필수 인자 `command` 누락" 이다 (early 13/24 · late 5/11).
- 대조: 턴 단위 벌점 −5 는 같고 롤아웃 길이가 줄지 않은 `s4` 에서도 턴당 거부율이 1.31% → 1.03% → 0.48% → 0.23% (15 step 구간) 로 내렸다 — 길이와 무관하게 형식 오류가 주는 것을 보여 준다.

**단축의 원인 진단 — 독립 검증 판정 (2026-11-29 13:15, 두 단계 블라인드 · Opus · xhigh): A 확인 (수정 포함) · B 확인 (수정 포함) · C 증거 부족 · D 반박.** 진단서와 스크립트 `$NRL_ROOT/gates/swe_e2e_s6/s6/diag_stop40/` (`diagnosis.md` 끝의 "독립 검증 뒤의 수정", `mass.py` · `verifier/`).

| 주장 | 판정 | 요지 |
|---|---|---|
| A. 단축의 원인은 미완 벌점의 대비 | 확인 | 손실에 들어가는 양 (advantage × 생성 토큰 수) 의 91 ~ 98% 가 "한도에 걸린 긴 롤아웃 (음) 대 같은 그룹의 나머지 (양)". 길이와 advantage 의 상관 −0.40. 벌점 없던 `s4` 는 상관 0 · 턴 수 평평 |
| B. 길이 분포 전체가 내렸다 | 확인 | 끝낼 확률이 모든 턴 구간에서 올랐다 ([75,100) 턴 0.174 → 0.398). 줄어든 것은 셸 명령 수 (94 → 76), 편집 수와 마지막 편집 뒤 테스트 비율은 그대로 |
| C. 해결률이 오르지 않은 것은 벌점과 별개 | 증거 부족 | "오르지도 내리지도 않았다" 만 말할 수 있다 (새 과제 step 16 ~ 40 에서 1.64%, 기울기 −0.17 점 · p 0.88, 잡을 수 있는 최소 변화 약 2.9 점). 성공 신호는 기울기 질량의 2 ~ 9% 이고 벌점 없는 32 × 8 대조가 없다 |
| D. 압력이 사라지는 중이라 단축이 멈춘다 | **반박** | 줄어든 것은 기울기의 크기이고 그룹 안의 길이 대비는 남아 있다 (상관 −0.54 → −0.37). Muon 은 갱신 크기를 정규화하고 모멘텀 반감기가 13.5 step — **이어 돌리면 적어도 십여 step 은 단축이 이어진다고 본다** |

- 평균 길이 하락의 분해 (생성 토큰 −8,060): 한도 롤아웃이 사라진 몫 43% (의도) · 시간 초과가 준 몫 18% · 끝까지 간 롤아웃 자체의 단축 39%.
- 해결률을 구간끼리 견준 앞의 표는 과제 묶음의 난이도를 포함한다: `s6` step 1 ~ 15 의 과제는 `s4` 가 이미 학습한 과제와 같고 (같은 셔플), 같은 과제 짝 비교는 `s6` 81 대 `s4` 74 (3,840 중) 로 차이가 없다.
- 12:30 의 정지 조건이 그 시점에 걸린 것은 다른 런의 기준선 (131.8) 때문이다. 이 런의 step 1 ~ 3 (127.1) 으로 재면 세 창 연속 조건은 아직 성립하지 않았다.
- 런을 멈추지 않고 보는 조기 지표 (보고만): 끝낸 롤아웃 가운데 패치 없는 비율 (기준 창 step 31 ~ 40 의 17% 대비 5 step 창이 +3.5 점) · [50,100) 턴의 끝낼 확률 · 마지막 편집 뒤 테스트 비율 (13 step 창, 6.8 점). 해결 능력이 변했는지는 고정 과제 평가 (GPU) 로만 가를 수 있다.

### S7 — 새 SWE E2E 런의 시작 체크포인트 평가 (2026-12-01, `RL_PLAN.md` 결정 98, `$NRL_ROOT/gates/swe_e2e_easy_prep/`)

**무엇을 정하나.** "푼 적 있는 과제" 217 개로 하는 새 학습을 어느 가중치에서 시작할지. 후보는 `hf_s4/hf_step_00040` (= `s6` step 0, 아래 A) · `hf_s6/hf_step_00035` (B, 사전 권고) · `hf_s6/hf_step_00060` (C).

**방법.** 학습 없이 롤아웃만 돌려 채점한다 (`runs/eval_swe_student.sh`). 사용자 지시로 **sub1 에서만** 돈다 (main1 GPU 0 팬 문제) — fleet 8 엔진 · Gym 서버 · 컨테이너가 전부 sub1 에 뜬다 (`EVAL_NODE=sub1 RAY_HEAD=local`).

| 항목 | 값 | 근거 |
|---|---|---|
| 과제 | 217 블렌드 가운데 학습 순번 2,048 이상인 109 개 전부 (`eval_start109.input.jsonl`) | 세 후보가 학습에서 보지 않은 과제. 측정 때 해결률 31.5% |
| 반복 | 과제당 4 회 (후보당 436 롤아웃) | 같은 비용이면 과제 수가 많은 쪽이 과제 표집에 견고하다 (검토 권고) |
| 조건 | 동시 128 · 200 턴 · 1,800 초 · 문맥 131,072 · prefix cache 켬 · direct 설정 | 학습 레시피와 같은 한도 |
| 프롬프트 틀 | 과제 ID 를 시드로 고정 (`PROMPT_MIX=all_fixed`) — Codex 31 · OpenCode 31 · CodeAct 47 | 학습 레시피의 배정 (결정 89). 처음 계획한 `all` 은 롤아웃마다 무작위라 학습과 달랐다 (검토 지적) |
| 판정 값 | 과제별 해결률 (`resolved` / 유효 행) 의 과제 평균. 시간 초과 · 메모리 초과 · 한도에 걸림은 유효한 실패 | 학습 조건에서의 값 |
| 무효 행 | 응답에 모델 출력이 하나도 없는 행 + 없는 행 | `per_turn_metrics` 가 빈 것으로 세지 않는다 — 시간 초과 · 메모리 초과에서는 모델이 수백 번 불렸어도 비어 있다 (`student_s2b` 215 행) |

**고르는 규칙 (실행 전에 적음, `compare_start_eval.py` 머리말이 정본).** ① 과제 평균 해결률이 가장 높은 후보. ② 그 후보와 B 의 차이의 95% 구간 (과제 단위 짝 부트스트랩) 이 0 을 포함하면: 차이 3%p 미만 → B, 3%p 이상 → B 와 그 후보를 한 번 더 돌려 합친 뒤 다시 보고 그때도 0 을 포함하면 B. ③ 다음이면 고르지 않고 보고: 무효율 2% 초과 · 후보 사이 무효율 차이 (p < 0.01) · 유효 행 없는 과제 5% 초과 · (과제, 반복) 중복 · 끝의 fleet 가 8/8 이 아님 · 엔진 정지 (`analyze_swe_cache_run.py` 종료 코드 2) · 틀이 학습의 배정과 다름 · 실행 조건이 후보끼리 또는 학습 조건과 다름 · 체크포인트가 후보끼리 같음 · 모델 호출 수 중앙의 순서가 A > B > C 가 아님 (체크포인트 뒤바뀜) · C 가 유의하게 이김 (선택 편향 의심).

**적대적 검토 (새 에이전트, Opus · xhigh, 읽기 전용) — 세 차례, 최종 "신뢰 가능".**
- 1 차 "보완 필요": 틀 배정이 학습과 다름 (받아들임 → `all_fixed`) · 인프라 실패가 모델 실패로 세어지고 규칙 ③ 이 약함 (받아들임, 단 검토자의 "모델 호출 0 회 17/512" 는 빈 `per_turn_metrics` 를 센 것이라 틀렸다 — 검토자도 인정) · 권고: 풀 109 과제 × 4, 페이지 캐시 데우기, 한 노드 128 컨테이너 dry run, 로컬 GPU 점검, 행동 대조.
- 2 차 "보완 필요": `/v1/models` 는 엔진이 교착돼도 답한다 → 생성 토큰 누계로 보는 정지 감지를 ③ 에 추가 · 후보들이 같은 조건으로 돌았는지 대조 추가.
- 3 차 "신뢰 가능". 검토자가 낸 한계: 95% 구간 반폭 5.0%p (2 단계 포함 +3.8%p 차이는 47%, +7.7%p 는 92% 로 잡는다) · 셋이 같을 때 B 가 아닌 후보를 고를 확률 3.0% · C 는 자동으로 고르지 않는다 · 선택 편향의 크기는 실제 가중치 거리에서 미측정 (과제를 고른 측정의 가중치는 `s6` step 61 ~ 138).
- 음성 · 양성 대조: 무작위 틀로 돈 `student_s2b_pc1` 은 틀 점검에 64/64 과제가 걸린다 · 조건이 다른 두 기준 실행은 조건 대조 · 같은 체크포인트 점검에 걸린다 · `evalstart_dry128` (DRY) 은 틀 불일치 0/109 · 모델 출력 없는 행 109/109.

**GPU 없는 dry run (sub1).** `evalstart_dry3` (4 과제): Gym 서버 46 초 · 컨테이너 기동 · 정리 뒤 잔재 0. `evalstart_dry128` (109 과제 동시, 제한 600 초): 109/109 행 · 802 초 · 대기열 중앙 169 초 (미리 띄운 워커가 없어 그때 뜬다 — 에이전트 제한 시간 밖) · 연결 중앙 215 초 (p90 297) · 메모리 최고 anon 111 GiB + shmem 8 GiB · 잔재 0. 그 전의 `evalstart_dry2` 는 Gym 의 로컬 Ray 기동에서 멈췄다 (`KNOWN_ISSUES.md` 2026-12-01).

**한계.** 평가 fleet (Pai `serve_alpha.sh`) 는 FlashInfer GDN prefill 커널을 쓴다 (학습 레시피는 Triton). 세 후보에 똑같이 적용되므로 후보 비교에는 영향이 없지만 학습 경로와 같은 커널은 아니다. 알려진 교착 (`KNOWN_ISSUES.md` 2026-11-01) 은 정지 감지가 잡는다.

**결과.** 실행 중 — `evalstart_s00` (A) → `evalstart_s35` (B) → `evalstart_s60` (C), 2026-12-01 10:12 기동 (`run_start_eval.sh`, 로그 `start_eval_chain.log`). 판정은 세 후보가 끝난 뒤 `compare_start_eval.py` 로 한 번에 낸다.
- 기동: sub1 의 FlashInfer 커널 첫 빌드로 엔진 준비가 10:48 (33 분) — 그동안 실행기의 준비 대기를 세워 두었다 (`KNOWN_ISSUES.md` 12-01). 재개 뒤 점검 통과: 모델 경로 8/8 · prefix cache 인자 8/8. 첫 롤아웃 확인 (11:05, 39 행): 모델 출력 없는 행 0 · 엔진 8 개 모두 생성 중.
- **A (`evalstart_s00`, 12:03 종료, 4,443 초)**: 436/436 행 · 무효 0 · 해결 121 (27.8%, 과제 평균 27.8%) · 성공이 나온 과제 61/109 · 시간 초과 8 (1.8%) · 한도에 걸림 72 (16.5%) · 메모리 초과 3 · 패치 냄 88.8% · 모델 호출 수 중앙 87 · 실행 시간 중앙 902 초 · 첫 128 개의 대기열 중앙 96 초 · 연결 중앙 254 초 · 틀 불일치 0 · 끝의 fleet 8/8 · 엔진 분석 종료 코드 0 (적중률 0.980 통과) · 잔재 0.
- **B (`evalstart_s35`, 12:04 기동 · fleet 준비 12:07 · 13:14 종료, 3,961 초)**: 436/436 행 · 무효 0 · 해결 124 (28.4%) · 성공이 나온 과제 65/109 · 시간 초과 3 (0.7%) · 한도에 걸림 1.6% · 패치 냄 92.0% · 모델 호출 수 중앙 57 · 실행 시간 중앙 889 초 · 첫 128 개의 연결 중앙 228 초 · 틀 불일치 0 · 끝의 fleet 8/8 · **엔진 분석 종료 코드 2 ("8000: 정지 의심 128s") → 규칙 ③ 에 걸린다.**
  - **이 경보의 진단 — 오탐, 독립 검증 "확인"** (`$NRL_ROOT/gates/swe_e2e_easy_prep/diag_stall_s35/`, 새 에이전트 Opus · xhigh 의 두 단계 블라인드: 1 단계에서 증상만으로 같은 결론, 2 단계에서 진단서 다섯 곳 수정). 엔진 8000 은 멈추지 않았다: 수집기가 12:41:29 의 8000 표본 하나를 놓쳐 간격이 128 초가 됐고 (그 무렵 엔진 여섯 개의 API 서버가 2 ~ 11 초 이상 함께 막혔다 — 8000 은 수집 순서가 첫 번째라 걸렸다), 그 시간대는 fleet 전체의 모델 호출이 줄어든 때라 구간 생성 속도 48 tok/s 가 분석기 기준 (408 tok/s 의 1/4) 아래였다. 실패할 수 있는 반증 시험: 엔진 자기 로그의 10 초 틱에서 "요청이 있는데 생성 0" 은 8000 0/303 · 다른 엔진 0/272 ~ 0/307. 호출 지연은 런 전체 최대 38.2 초 (A 는 49.1 초).
  - 영향 상한: 시간 초과 3 건이 모두 해결로 뒤집혀도 +0.69%p, 체계적 성분은 B 에 불리한 쪽뿐. 검증자의 계산으로 B − A 는 +0.69%p (95% −4.8 ~ +6.2), 최악 +1.38%p (−4.1 ~ +7.1) — 사건을 바로잡아서 결론이 바뀌는 경로는 없다.
  - 분석기의 구조적 오탐: 표본 하나가 임의 위치에서 빠지면 2 ~ 3% 위치에서 같은 "정지 의심" 이 난다 (B 11/503 · A 15/576). 정지 길이로 무응답 시간이 아니라 간격 전체를 적는다. 고치는 것은 게이트 측정 방식의 변경이라 승인 대상이다 (미적용).
  - 미확인: API 서버 여러 개가 같은 순간 막힌 까닭 (엔진 로그를 NFS 에 동기로 쓰는 것이 유력).
- **C (`evalstart_s60`, 13:15 기동 · fleet 준비 13:18 · 14:29 종료, 4,226 초)**: 436/436 행 · 무효 1 · 해결 107/435 (24.6%, 과제 평균 24.7%) · 성공이 나온 과제 63/109 · 시간 초과 0 · 한도에 걸림 0 · 패치 냄 91.7% · 모델 호출 수 중앙 44 · 실행 시간 중앙 1,023 초 · 틀 불일치 0 · 끝의 fleet 8/8 · **엔진 분석 종료 코드 2 ("8003: 누계가 466s 동안 그대로" · "8005: 333s") → 규칙 ③ 에 걸린다.**
  - **이 경보의 진단 — 오탐, 독립 검증 "확인"** (`diag_stall_s60/`, B 와는 다른 새 에이전트의 두 단계 블라인드). 두 엔진은 그 시간에 배정된 세션이 없었다: 첫 물결이 아직 런타임 연결 · 초기화 중이라 모델을 부르던 롤아웃이 9 ~ 12 개뿐이었고 (시작한 롤아웃은 128), 분석기의 "진행 중 롤아웃 ≥ 64 면 모든 엔진에 세션이 있다" 는 가정이 깨졌다. 실제 호출 시각으로 한 모의에서 어느 엔진이든 300 초 넘게 빌 확률은 C 0.934 · A 0.013 · B 0.222. 결정적 반증: 8003 의 첫 추론 JIT 경고가 13:31:10 이고 그 엔진의 첫 요청 둘이 13:31:11 에 끝난다 — 그 전에 처리한 forward 가 없다. (내가 쓴 10 초 틱 · 게이지 시험은 차가운 엔진에서는 실패할 수 없는 시험이라고 검증자가 짚었다.)
  - **C 가 불리하게 측정됐는가 — 증거 부족.** C 의 첫 물결은 초기화가 느렸고 (중앙 379 초, A 97 · B 58), 18 개는 컨트롤러 진입 뒤 첫 호출까지 약 150 초를 함께 기다렸다 (원인 미상 — 같은 시간대 main1 의 분석 작업 NFS 읽기는 증거 부족, 약한 반대 관측 둘). 시간 초과 · 한도 걸림이 0 이라 잘린 롤아웃은 없다. 컨테이너 안 명령의 시간 초과는 A 8 · B 12 · C 17 건, 명령당 실행 시간 p50 1.66 · 1.82 · 2.16 초 (노드 탓인지 행동 차이인지 가르지 못함). 불리했다면 상대 손실 약 +4, 절대 상한 +11 (118/436 = 27.1%) — 상한을 다 줘도 A · B 아래다.

**세 후보의 판정 (`compare_final.txt` — 모든 점검을 켠 호출, 2026-12-01 14:31).**

| | A step 0 | B step 35 (기준) | C step 60 |
|---|---|---|---|
| 해결률 (과제 평균) | 27.8% | **28.4%** | 24.7% |
| B 와의 차이 (95%) | −0.7%p (−6.2 ~ +4.6) | — | −3.7%p (−8.9 ~ +1.3) |
| 성공이 나온 과제 /109 | 61 | 65 | 63 |
| 시간 초과 · 한도에 걸림 | 1.8% · 16.5% | 0.7% · 1.6% | 0 · 0 |
| 모델 호출 수 중앙 | 87 | 57 | 44 |
| 엔진 분석 | 0 | 2 (오탐, 검증 확인) | 2 (오탐, 검증 확인) |

- 실행 조건 동일 · 체크포인트 서로 다름 · 틀 일치 · 무효율 0 / 0 / 0.2% · 끝의 fleet 8/8 · 호출 수 순서 A > B > C (체크포인트 뒤바뀜 없음) — 통과.
- **규칙의 자동 판정은 "고르지 않고 보고한다"** (엔진 분석 종료 코드 2 가 둘). 두 경보가 없었다면 규칙 ① 로 B (기준 후보가 1 위) 다. 채택 여부는 사용자 결정 — 권고는 B.
- 세 후보는 통계적으로 구분되지 않는다 (검출 한계: 반폭 약 5%p). 학습에서 본 "무선별 과제의 해결률은 1.5 ~ 2.5% 에서 평평" 과 같은 그림이다: step 0 → 60 사이에 푸는 능력은 눈에 띄게 변하지 않았고 바뀐 것은 한도에 걸리는 비율과 롤아웃 길이다.
- 분석기의 오탐 둘 (표본 하나 누락 → 간격 전체를 정지로 · 기동 단계의 "진행 중" 을 만부하로) 은 `KNOWN_ISSUES.md` 12-01. 고치는 것은 게이트 측정 방식의 변경이라 승인 대상 (미적용).

### S8 — 새 SWE E2E 런 `s8` 의 시작 체크포인트 게이트와 본 런 판정 도구 (2026-12-07, `RL_PLAN.md` 결정 99 · 100 · 101 · 102, `$NRL_ROOT/gates/s6_step35/` · `$NRL_ROOT/gates/swe_e2e_s8/`)

**무엇을 지키나.** ① 시작 체크포인트 `teacher_swe_e2e/hf_s6/hf_step_00035` 가 변환 · 서빙 · 학습 경로에서 정합인가 (재실행 조건 표의 "RL 반출 체크포인트를 시작점으로"). ② 본 런 `s8` (217 과제 · 16 × 16 · 52 step) 의 첫 step 판정 · 감시 · 보드 점검이 고장 난 런을 통과시키지 않는가. 12-04 에 바뀐 main1 보드 두 장 (슬롯 0 `19:00.0` · 슬롯 4 `9B:00.0`) 은 본 런의 첫 step 으로 판정한다 (결정 99).

**1. 시작 체크포인트 사슬 — `GATES FAIL: M2` (11:20:40 ~ 11:59:30, main1, commit `9d5a6535e`, `s6_step35/gates.log`). `s8` 은 기동하지 않았다.**

| 게이트 | 결과 | 비고 |
|---|---|---|
| M1 가중치 왕복 | 통과 (불일치 0) | |
| M2ref (bf16 HF 참조 생성) | 참조 저장됨 · **rc 139** (`SAVED` 뒤 코어 덤프) | 이전 사슬 6 회는 rc 0. cuda:0 = main1 슬롯 0 (바뀐 보드) |
| **M2 forward 패리티** | **FAIL** — 프롬프트 2 `next=115359 (HF 121) hf_max_ties=3 tokens (degenerate reference) cos=0.999978 KL(HF‖mcore)=0.021981` | 프롬프트 0 · 1 은 PASS (KL 0.001461 · 0.000419) |
| M4 vLLM 서빙 | 3/3 통과 (프롬프트 2 `argmax=115359 hf_max_ties=[121, 362, 115359]` KL 0.007301) | 동률 집합에 상한이 없는 도구 |
| M3 refit (기록만) | 0.0616 | |
| R1 KL | 0.0006 × 3 (기준 0.001) | 워커가 전부 sub1 (`ip=10.0.44.4`) — main1 의 바뀐 보드를 거치지 않았다 |

**2. M2 FAIL 의 원인 — 독립 검증 "확인".** FAIL 은 Megatron 출력과 무관한 분기에서 났다: bf16 HF 참조가 서로 다른 세 로짓을 41.25 로 뭉개 세 토큰 동률이 됐고, 도구는 동률이 둘을 넘으면 참조가 퇴화했다고 보고 실패시킨다 (`verify_forward_parity.py` 52 ~ 55 줄 `MAX_REFERENCE_TIES`). **Megatron 정합 자체는 이 사슬에서 선례 해상도로 검증되지 않았다** — 사슬이 Megatron 로짓을 저장하지 않는다.

| 근거 | 수치 | 원자료 |
|---|---|---|
| float32 CPU HF forward 의 프롬프트 2 상위 셋 | 115359 **41.7157** · 362 41.4767 · 121 41.1772 (동률 없음, 1 위는 Megatron · vLLM 이 고른 토큰) | `s6_step35/fp32ref/` — 검증자가 따로 돌린 것과 비트 동일 |
| bf16 HF 참조의 같은 셋 | 41.25 · 41.25 · 41.25 | `s6_step35/ref_logits_hf.pt` |
| KL(float32‖bf16 HF), 프롬프트 0 · 1 · 2 | 0.001726 · 0.000271 · **0.023450** (선례 s4 step 40: 0.003624 · 0.000760 · 0.006821) | 같은 곳 |
| 공통 이동을 뺀 bf16 HF 의 오차 (115359 · 362 · 121) | −0.35 · −0.11 · +0.19 — 115359 대 121 의 상대 오차 −0.54 (bf16 두 간격) | 검증자 `b1_recheck.out` |
| **CPU bf16 HF forward (GPU 없음, 다른 커널)** 의 같은 프롬프트 | KL(float32‖·) 0.0304 · 상위 셋 41.25 · 41.50 · 41.25 (argmax 362) | 검증자 `b5_cpubf16.out` — 바뀐 보드 없이도 같은 현상 → 보드는 이 FAIL 의 필요조건이 아니다 |
| 세 토큰을 한 칸으로 합친 KL (프롬프트 2) | s6 GPU HF 0.00227 · s6 CPU bf16 0.00244 · 이전 GPU HF 5 개 0.00037 ~ 0.0017 · Megatron (s4 step 40 · 60) 0.00085 · 0.00048 | 검증자 `b6_tierobust.out` — 참조의 어긋남 3.4 배는 대부분 한 간격 안 세 토큰의 순서 바뀜이다 |
| "Megatron = bf16(float32)" 를 가정한 게이트 출력 | 프롬프트 2 KL 0.02128 (실제 0.02198) · 프롬프트 0 0.00160 (0.00146) · 프롬프트 1 0.00021 (0.00042) | 검증자 `a9_implied.out` — 크기가 맞는다는 뜻이지 선례 해상도의 시험은 아니다 |

- **선행 사례**: 2026-11-27 의 같은 계열 (두 토큰 동률, `KNOWN_ISSUES.md`) · upstream Megatron-Bridge 는 argmax 하나끼리 견주고 동률 규칙이 없다 (`skills/parity-testing/SKILL.md` 76 · 108 줄) · 프론티어 · Nemotron 3 Ultra 는 공개 자료 없음 (11-27 조사).
- **독립 검증** (Opus 5.5 · xhigh, 증상만 받은 1 단계 → 진단서 반박 2 단계): 1 단계에서 같은 원인을 독립으로 짚음 (약 85%). 2 단계 판정 — M2 FAIL 의 원인 **확인**, 단 "Megatron 결함이 아니다" 는 "FAIL 은 Megatron 출력과 무관한 분기에서 났다 · Megatron 정합은 미검증" 으로 좁힐 것. M2ref rc 139 는 **증거 부족** (종료 시점 네이티브 충돌 · 차가운 JIT 캐시 · 보드 · 재설치 가운데 가르지 못함. 참조 파일은 온전하고 체크포인트 수용 여부에는 영향이 없다). 진단서의 틀린 서술 둘을 고쳤다: 이전 참조의 세 토큰 간격은 "0.25 ~ 1.25" 가 아니라 0 ~ 1.25 (s4 step 40 은 두 토큰 동률) · KL 비교의 방향.
- **참고 (새 결함 아님)**: M4 설정의 vLLM 은 이 프롬프트에서 float32 로부터 KL 약 0.008 떨어져 있어 왔다 (여섯 사슬의 KL(HF‖vLLM) 0.0064 ~ 0.0085 가 HF 의 오차와 무관하게 일정). M4 도구는 `mamba_ssm_cache_dtype` 를 주지 않아 `auto` 이고 라우터 재생도 없다 — 학습 롤아웃 설정 (float32 · R3) 의 정합은 R1 이 잰다.

**3. M2 재측정 — 통과 (2026-12-07 16:35, 결정 102).** `s6_step35/rerun_m2_dump.sh` 가 같은 참조로 M2 를 다시 돌려 Megatron 로짓을 저장하고 (`--dump`, 약 3 분 · GPU 1 장), `s6_step35/m2_fp32_judge.py` 가 float32 참조에 견준다. 기준은 실행 전에 적었다 (독립 검증자의 제안).

**결과 (12-07 16:35 ~ 16:37, 결정 102 · main1 GPU 1 장): float32 판정 통과** (`s6_step35/gates_rerun.log` · `m2_fp32_judge.txt` · `rc_M2_fp32` = 0).

| 프롬프트 | Megatron argmax (군집) | 병합 KL(float32‖Megatron) | 상한 (실패) | 판정 |
|---|---|---|---|---|
| 0 | 10309 ({10309}) | 0.000530 | 0.005 (0.015) | 통과 |
| 1 | 48110 ({48110}) | 0.000021 | 0.001 (0.003) | 통과 |
| 2 | 115359 ({121, 362, 115359}) | 0.000617 (원래 KL 0.000787) | 0.003 (0.009) | 통과 |

- 무결성 (덤프 ↔ 이번 로그) 같다 · 결정성 (11:28 의 M2 로그 ↔ 이번) 같다 · autotune 캐시 8 → 8 개, 새로 생기거나 바뀐 것 0.
- 도구 자체의 판정은 예상대로 FAIL (rc 1, 퇴화한 참조) 이고 로짓 저장 줄 · FAIL 줄이 모두 있어 판정기가 돌았다.
- bf16 참조 재생성 (기록만, `-X faulthandler`): rc 0 — 11:25 의 rc 139 는 재현되지 않았다 (1 회). 프롬프트 0 · 1 은 11:25 의 참조와 비트 동일, 프롬프트 2 (887 토큰) 는 다르다 — 다른 원소 155,579 개 · 최대 차 0.625 · argmax 121 → 115359 · 최댓값 동률 3 → 1. 같은 가중치 · 같은 입력의 bf16 HF 참조가 실행마다 달라진다는 뜻이고, 다시 만든 참조에는 동률이 없으며 argmax 가 float32 · Megatron 과 같다. 재생성 로그에 Triton `Autotuning kernel` 줄이 있다 (참조 생성 경로가 커널 설정을 다시 골랐다) — 실행 간 차이의 원인으로 확정하지는 않았다.
- 이로써 시작 체크포인트 게이트는 M1 통과 · M2 통과 (float32 판정) · M4 3/3 · M3 0.0616 (기록) · R1 0.0006 × 3 으로 닫혔고, `s8` 을 16:40 에 기동했다 (`STATUS.md`).

기준 (실행 전에 적은 것):

| 항목 | 기준 | 근거 |
|---|---|---|
| 군집 | float32 최댓값과 0.75 이내인 토큰 — {10309} · {48110} · {121, 362, 115359} 가 아니면 무효 | bf16 세 간격. 한 간격 안의 토큰은 정상 구현끼리도 순서가 바뀐다 |
| ① argmax | Megatron 의 argmax 가 군집 안 | 출력 반올림만으로도 프롬프트 2 의 argmax 는 362 · 115359 사이에서 바뀐다 |
| ② 군집 병합 KL(float32‖Megatron) | 프롬프트 0 ≤ 0.005 · 1 ≤ 0.001 · 2 ≤ 0.003 | Megatron 선례 0.00031 · 0.00156 / 0.00008 · 0.00029 / 0.00085 · 0.00048 · bf16 표본 11 개의 프롬프트 2 는 0.00037 ~ 0.00244 |
| 세 갈래 | 통과 = 모두 상한 이내 · 실패 = argmax 가 군집 밖이거나 상한의 3 배 초과 · 그 사이는 "가를 수 없다" (통과가 아니다) | |
| 무결성 | 덤프로 다시 계산한 도구의 줄이 그 실행의 로그와 같아야 한다 (아니면 무효) | 덤프가 다른 실행의 것인 경우 |
| 도구 종료 | M2 도구가 rc 1 · `SAVED mcore logits` · `FORWARD PARITY FAILED` 로 끝나야 판정한다 (아니면 무효) | 참조가 퇴화해 있어 그것이 정상 종료다. 로짓 저장 뒤의 비정상 종료 (rc 139 · timeout) 가 통과에 묻히지 않게 한다 |
| 결정성 | 11:28 실행의 로그와 next · cos · max_diff · mean_diff · KL 이 다르면 통과를 "가를 수 없다" 로 내린다 | 선례 (s4 step 40 · 60) 의 Megatron M2 는 실행 간 6/6 같았다. 다르면 판정한 것이 처음 실행이 아니고, 비결정성 자체가 보드 · 환경의 신호다 |

CPU 대조 (`--selftest` · 선례 데이터 전체 경로): 양성 — s4 step 40 · 60 의 Megatron 덤프 통과, bf16(float32) 통과. 음성 — 군집 −0.5 (병합 KL 0.0125) · 4 위 토큰 +1.0 (0.0218) · argmax 가 군집 밖 · 프롬프트 1 잡음 (0.0041) 모두 실패, 입력 토큰 불일치 · NaN · 다른 실행의 로그는 무효. **사각**: 군집 안의 순서 바뀜 (병합 KL 0.00015) · 이웃 체크포인트의 가중치로 돈 경우 (s4 step 40 의 Megatron 로짓도 판정기 혼자서는 통과시킨다 — 가중치는 M1 과 스크립트의 고정 경로가 지키고, 결정성 대조가 한 번 더 막는다) · 효과가 bf16 HF 자체 오차 (병합 KL 0.0017 · 0.00027 · 0.0023) 이하인 결함 (검토자의 결함 주입: RMSNorm eps 1e-6 → 1e-5 는 0.0026 · 0.0006 · 0.0012 로 통과 — 원래 M2 도 통과시키는 크기). 해상도는 실제 Megatron 오차의 2 배까지 통과 · 3 ~ 4 배부터 실패다. Megatron 선례가 2 개라 오판 확률은 수치로 낼 수 없다. 구현의 적대적 검토는 아래 "5" 에 적는다.

**4. 본 런 판정 도구 (`$NRL_ROOT/gates/swe_e2e_s8/`, 결정 101 의 보정 반영).**

| 도구 | 무엇을 판정하나 | 기준 (출처) |
|---|---|---|
| `check_g1.py` (step 2 뒤) | 첫 step 의 정합 · 롤아웃 이력 | KL ÷ 엔트로피 ≤ 0.0045 (`s6` step 1 ~ 90: 0.00408 ± 0.00006, 최대 0.00427) **그리고** KL < 0.004 · logprob 필터 ≤ 4 건/step (`s6` 평균 0.61) · 이력 없는 롤아웃은 시간 초과 ≤ 35% + 그 밖 ≤ `NOHIST_OTHER_MAX` (기본 12.5%) + 까닭 모름 0. 참고 줄 (실패 아님): 시간 초과 12.5% 초과 · 엔트로피가 `s6` step 36 ~ 40 의 0.446 에서 ±25% 밖 |
| `monitor.py` (step 마다) | 중단 조건 · 추세 | 중단: KL > 0.004 · NaN/inf (필수 지표와 `train/loss` · `train/grad_norm`) · 격리 표지 유실 · 유실/재실행 3 건 이상 증가 · 공유 메모리 500 GB 초과. 보고: 5-step 창이 이 런의 step 1 ~ 5 기준선에서 ±15% (턴 수 · 생성 토큰 · 엔트로피 · 패치 생성률) · ±30% (턴당 최대 생성) 밖 · 패치 없이 끝난 비율 (마스킹 제외) +0.06 이상 · logprob 필터 > 4 |
| `check_boards.py` (step 마다, 60 초 기록 전체) | main1 보드 | 감속 표지 Active (F1) · 온도 여유 ≤ 5 °C (F3) = 중단 조건. 미정정 ECC (F2) · 보드 사라짐 (F4) · 기록 끊김 (U1) · 감속 표지나 온도 여유를 읽지 못함 (U2, 바뀌지 않은 main1 보드 포함) = 알림. 다른 보드 대비 온도 · 전력 = 보고. 대상 보드의 부하 중 전력 p95 가 400 W 미만이면 판정 줄에 "이 부하까지만 확인" |
| `boards_snapshot_judge.py` (step 2) | NVLink · 행 재매핑 · PCIe (기동 때 대 step 2) | 대상 보드: Gen5 x16 아님 · 시리얼 바뀜 · 미정정 ECC · 재매핑 Pending/Failure · Recovery 오류 증가 · 활성 링크 감소 = 실패. Replay/CRC 증가가 같은 노드 다른 보드 최댓값의 2 배 + 10 초과 = 보고. 링크 계수는 줄 순서가 아니라 index 값으로 보드에 짝짓는다 |
| `watch_s8.sh` | 위 도구를 step 마다 돌리고 끝나는 코드로 알린다 | 3 = 감시의 중단 조건 · 7 = 보드의 중단 조건 (표지 파일 없이 매번) · 6 = 도구 자체의 실패 (rc · 판정 줄 검사) · 9 = 첫 step 점검 문제 · NVLink 판정 실패 · 5 = 알림 (내용이 바뀔 때만, 알릴 것이 없어지면 초기화) · 8 = step 2 의 보드 판정이 "정상" 으로 닫히지 않음 (판정 불가 · 보고 · 저부하 단서가 붙은 정상) · 4 = 실행기 사망. 겹치면 3 > 7 > 6 > 9 > 5 > 8 순이다. 알림에 드는 것: 보드 실패 줄 (F2 · F4) · 기록 끊김 (U1) · 읽지 못한 표지 (U2) · step 3 부터 다른 보드 대비 보고 (R1 ~ R3 · U3 ~ U5) · 감시의 격리 보고 줄 (한 건짜리 유실 제외) · 중단 조건이 아닌 로그 줄. 학습기 Traceback 같은 로그 줄 조건은 결정 101 ③ 밖이라 알림이다 (logprob NaN 줄은 늘 중단 조건이고, 더할 줄은 `LOG_STOP_EXTRA` 에 감시가 아는 줄 그대로 준다 — 모르는 줄 · 부분 문구는 종료 6). `hw_slowdown` 만 켜진 감속 표지는 기본이 중단 조건이다 (`BOARD_SLOWDOWN_ALONE`). 새 step 이 없는 동안에도 10 분마다 보드 점검을 다시 돌려 7 · 6 · 5 를 판정하고, 끝난 step 번호가 90 분 (이번 실행의 첫 step 전에는 기동 뒤 180 분) 동안 오르지 않으면 알림 5 를 내고, 그대로면 같은 간격으로 다시 낸다 (정지 의심). 실행기가 이미 끝나 있으면 점검의 알림 (5 · 8 · 9) 보다 4 가 이긴다. 감시는 이번 실행의 기록에 main1 의 첫 표본이 생긴 뒤에 건다. 도구 호출에는 전부 timeout 이 걸려 있고 시간 초과는 6 이다. 런을 멈추는 것은 세션이 3 · 7 을 받았을 때뿐이다 |

**5. 적대적 검토.**
- 기동 보고 전: 실행기 "신뢰 가능", 보드 점검 · 첫 step 점검 · 감시 "보완 필요" → 결정 101 의 보정으로 이어짐.
- 보정 구현 뒤 재검토 1 차: 네 도구 모두 **보완 필요** (신뢰 불가 없음), 지적 13 건. 기동 전 고칠 것: ① 보드 알림의 표지 파일 하나가 뒤에 오는 감속 · 온도 여유 (승인된 중단 조건) 를 가린다 · 재개 뒤에는 기록 끊김이 거의 확실히 먼저 뜬다 ② 감시가 rc 3 만 봐서 인자 오타 (argparse rc 2) · assert (rc 1) 가 조용히 지나간다 ③ 보드 중단 조건이 "보고용" 으로 적혀 있고 교체된 두 장만 본다 ④ NVLink 기록의 `diff` 는 판정이 아니다 (건강한 보드도 계수가 는다) ⑤ 보드 알림이 step 2 의 첫 step 점검을 건너뛰게 한다 ⑥ `--also-show` 가 64 롤아웃으로 계산 ⑦ 패치 생성률이 ±15% 에서 빠짐 ⑧ ~ ⑩ 시간 초과 상한 35% · 이력 없음 12.5% · KL÷엔트로피 의 자기 기준선은 잡음 바닥이 아니거나 처음부터 어긋난 런을 통과시킨다. 알릴 한계: 엔진 하나 (보드 한 장, 롤아웃의 1/8) 의 미세한 수치 오류는 8 배 희석된다 · 낮은 부하에서의 "정상" · 감속 표지는 60 초 표본 · Xid 접근 불가.
- 반영: `watch_s8.sh` 종료 처리 재작성 — 가짜 도구 38 시나리오 전부 기대 코드 (지적 ① ② ⑤ 의 시나리오 포함). `monitor.py` 자가 시험 통과 (앞 58 줄은 옛 도구와 동일), 실제 `s6` 에 운영 인자로 rc 2. `check_boards.py` 자가 시험 26 건 · `boards_snapshot_judge.py` 14 건 통과. `s6` 재생: 패치 생성률 ±15% 는 기준선 1 ~ 5 면 창 끝 36 ~ 59 에서, 36 ~ 40 이면 131 ~ 139 에서 걸린다 (기동 물결로 인한 초반 헛보고 없음).
- 재검토 2 차 (같은 검토자, 실제 도구 출력을 실제 감시에 물려 재현): `monitor.py` · `check_g1.py` **신뢰 가능**, `watch_s8.sh` · 보드 도구 (`check_boards.py` · `boards_snapshot_judge.py`) **보완 필요**. 기동 전 고칠 것 넷 — A1 기록 끊김 알림의 숫자 지우기가 두 번째 끊김을 숨긴다 · A2 대상 보드의 감속 표지 · 온도 여유를 읽지 못하는 것 (U2) 이 알림에 없다 · A3 감시의 격리 "보고" 줄 (묵은 유실 증가분 · 표지나 공유 메모리 기록 없음) 이 조용하다 · A4 로그 줄 `NeMo Gym returned a result with no generation data` 를 알림으로 내린 것 (검토자 권고는 중단 조건). 알릴 것 아홉 — B1 첫 step 점검 실패 (9) 가 알림 (5) 에 가려진다 · B2 step 2 의 보드 판정이 "판정 불가" 여도 0 으로 끝난다 · B3 NVLink 판정이 줄 순서로 짝짓는다 · B4 `hw_slowdown` 은 P-state · 클럭 변경으로도 켜진다 (nvidia-smi 도움말) — 단독이면 알림 권고 · B5 sub1 ssh 실패가 표지 유실 (중단 조건) 로 읽힌다 · B6 보드 사라짐 알림이 step 마다 되풀이된다 · B7 첫 step 점검의 판정 줄이 참고 줄을 가린다 · B8 NaN 검사가 `train/loss` · `train/grad_norm` 을 보지 않는다 · B9 다른 보드 대비 보고가 step 2 뒤에는 어디에도 나오지 않는다. 검토자가 확인한 것: 감속 · 온도 여유 → 7, KL 등 → 3 · 패치 생성률 ±15% 는 기동 물결 재생에서 헛보고 0. 권고: ±15% 유지 · 시간 초과가 아닌 이력 없음 상한 4%.
- 2 차 반영 (12-07 13:26): A1 ~ A3 · B1 ~ B3 · B5 ~ B9 를 고쳤다. A4 · B4 는 스위치 (`LOG_STOP_RE` · `BOARD_SLOWDOWN_ALONE`) 로 넣고 기본을 승인된 문구 (결정 101 ③) 에 뒀다 — 사용자 결정 항목이다. 시험: `watch_s8.sh` 가짜 도구 71 시나리오 전부 기대 코드 (2 차 지적의 재현 포함) · 자가 시험 통과 — `monitor.py` 62 건 (loss NaN · grad_norm inf · 지표 없음 추가, 앞 58 줄은 옛 도구와 동일) · `check_boards.py` 28 건 · `isolation_checks.py` 18 건 (표지 "모름" 3 건 추가) · `boards_snapshot_judge.py` 16 건 (줄 빠짐에 의한 오귀속 재현 추가).
- M2 재측정 판정기 · 실행 스크립트의 검토 (M2 진단의 독립 검증자, 3 단계): **보완 필요**. GPU 실행 전 고칠 것 둘 — ① M2 도구가 로짓 저장 뒤 죽어도 (rc 139 · timeout) 스크립트가 통과를 낸다 (모의 실행으로 재현) ② 11:28 실행과 수치가 달라도 통과다 (결정성 비교가 기록만 한다). 함께 고칠 것 셋 — 판정기 예외 (rc 1) 가 "실패" 로 읽힌다 · 참조 재생성 (`REF2`) 이 GPU 점유로 막히면 판정이 남지 않는다 · `rc_M2_fp32` 가 재시도 때 남는다. 반박하지 못한 것 — 병합 KL 의 정의 (15 쌍에서 독립 계산과 ≤ 4.1e-6) · float32 참조가 독립 계산과 비트 동일 · 무결성 허용 오차가 다른 덤프를 가른다 (KL 차이가 허용 오차의 수백 배, 스레드 1 · 8 · 48 · 112 에서 같은 값) · 운영 경로 자가 시험 10/10. 결함 주입 (CPU float32 → bf16): 그룹 제한 라우팅 없음 · expert bias 무시 · attention scale · shared-expert gate · 위치 어긋남 · 앞 문맥 소실은 실패, `routed_scaling` 2.5 → 2.4 · rope base 1e7 → 1e6 은 "가를 수 없다", RMSNorm eps 1e-6 → 1e-5 는 통과 (위 "사각").
- 판정기 반영 (12-07 13:26): 다섯 건을 고쳤다 (위 기준 표의 "도구 종료" · "결정성" 행, 판정 줄 없는 판정기 종료는 무효, 판정을 참조 재생성 앞으로, 잔재 검사 목록 확대). GPU 없는 모의 실행 14 건 전부 기대 코드 — 정상 0 · 11:28 과 다름 3 · 저장 뒤 충돌 2 · 중간 사망 2 · 반쪽 덤프 2 · 덤프가 참조 2 · 이웃 체크포인트 3 · 넣은 결함 1 · 참조 재생성 정상 0 · 참조 재생성 때 GPU 점유 0 (건너뜀) · 잔재 95 · 재시도 95 · 판정기 예외 2 · GPU 점유 97.
- 판정기 재검토 (같은 검증자): **신뢰 가능**. 조치 다섯이 지적을 막고 통과 쪽으로 새 구멍은 없다 (검증자의 모의 실행 6 건 · 코드 경로 확인). 정상 실행이 무효로 읽히지 않는다 — 실제 로그 4 개에서 `SAVED` · `FORWARD PARITY` 줄은 접두 없이 줄 맨 앞이고, 종료 때의 NCCL 경고는 rc 를 바꾸지 않는다. 거짓 "가를 수 없다" 의 가능성: Megatron GDN 커널 (fla · Triton 3.6) 의 autotune 결과가 `/tmp/torchinductor_work/triton/0` · `~/.triton/cache` 에 남아 있고 (11:26 ~ 11:27 의 7 개 — 11:28 의 M2 가 처음 벤치마크해 고른 것) 재측정은 이를 읽어 같은 설정으로 돈다 → 지금 컨테이너에서는 낮다. 캐시가 사라지면 다시 벤치마크해 블록 크기가 바뀔 수 있다 (`chunk_fwd_kernel_o` 의 1 · 2 위 시간 차 4.1%, BK 가 바뀌면 누적 순서가 달라진다. 선례의 6/6 일치는 "같은 설정이면 결정적" 까지만 보인다) → **재측정 전에는 `/tmp` · 노드 홈을 지우지 않는다.**
- 판정 뒤 권고 셋 반영 (12-07 13:39, 통과 판정과 무관한 기록 · 문구): M2 전후의 autotune 캐시 목록 · md5 를 남긴다 (`autotune_{before,after}_rerun.txt` — 새로 생기거나 바뀐 파일이 있으면 "11:28 과 다르다" 는 autotune 으로 설명되고, 없는데 다르면 진짜 이상이다) · rc 3 의 마지막 줄에 이유를 적는다 · GPU 점유로 97 이 난 뒤의 재시도가 95 로 막히지 않게 도구 사본을 지운다. 반영 뒤 모의 실행 17 건 전부 기대 코드. 판정 경로를 바꾸지 않는 변경이라 검토를 다시 받지는 않았다.
- `check_g1.py` 의 `s5` 대조 (운영 인자): 보정 전 문제 목록에서 빠진 것 0 건. 더해진 66 건은 전부 `s5` (32 × 8) 에 `s8` 의 인자 (16 × 16) 를 준 데서 온 그룹 구조 문제다. 음성 대조 둘이 걸린다 — 참고 엔트로피 0.30 → 참고 줄 2 건, 시간 초과가 아닌 이력 없음 상한 0.4% → 문제 2 건.
- 재검토 3 차 (같은 검토자, 실제 `monitor.py` · `check_boards.py` 를 실제 감시에 물려 끝까지 돌림): 2 차 지적은 모두 막혔다. `monitor.py` · `check_g1.py` · `isolation_checks.py` · `check_boards.py` + `boards_snapshot_judge.py` **신뢰 가능**, `watch_s8.sh` **보완 필요** (기동 전 고칠 것 셋). ① `LOG_STOP_RE` 를 `|` 로 넓혀 쓰면 (grep 은 BRE) logprob NaN 줄이 중단 조건에서 알림으로 떨어진다 — 2 차 반영이 만든 새 구멍. ② 새 step 이 없으면 감시와 보드 점검이 돌지 않는다 — 보드 고장의 흔한 모습 (학습이 멈추고 실행기는 살아 있음) 에서 보드 중단 조건과 정지가 둘 다 조용하다 (재현: step 3 뒤 새 step 없이 대상 보드 F1 → 끝나지 않음). 같은 묶음: 이 장비는 `BASH_ENV` 경유로 비대화형 bash 마다 상한 없는 `nvidia-smi -q` 를 불러, 보드가 nvidia-smi 를 멈추게 하면 기록기 · 감시 도구가 함께 멈춘다. ③ step 2 에서 저부하 단서가 붙은 "정상" 이 종료 0 이다 (main1 이 롤아웃 노드면 대상 보드가 200 W 대). 알릴 것: 알림 해시는 알림이 사라졌다 다시 생길 때도 알린다 (누적 통계 R1 · R3 · U5 가 기준 근처를 오가면 되풀이될 수 있다 — 빈도 미측정) · sub1 ssh 가 계속 실패하면 sub1 표지는 런 끝까지 볼 수 없다 (알림 한 번).
- 3 차 반영 (12-07 13:49): ① `LOG_STOP_RE` 를 없애고 NaN 줄을 코드에 박았다. 더할 줄은 `LOG_STOP_EXTRA` (고정 문자열), 옛 이름을 주면 종료 6. ② 새 step 이 없어도 10 분마다 보드 점검 · 마지막 step 뒤 90 분 동안 새 step 이 없으면 알림 · 도구 호출 전부 `timeout` (시간 초과 = 6) · 감시에서 `unset BASH_ENV` · `run_s8.sh` 의 기록기와 기동 스냅숏에 `timeout` + `env -u BASH_ENV` (기록 줄 형식은 그대로 — 한 줄 찍어 파서로 확인). ③ step 2 의 저부하 단서는 종료 8. 시험: 가짜 도구 104 시나리오 전부 기대 코드 (3 차 재현 33 건 포함) · 검토자의 재현 스크립트 (실제 `check_boards.py`) 에서 "새 step 없이 F1" 이 124 → 7, "저부하 step 2" 가 0 → 8, 나머지 20 건 그대로.
- 재검토 4 차 (같은 검토자, `watch_s8.sh` · `run_s8.sh` 의 바뀐 곳): 3 차 지적 셋은 실제 `monitor.py` · `check_boards.py` 를 물린 재현에서 모두 막혔다. `run_s8.sh` **신뢰 가능**, `watch_s8.sh` **보완 필요** — 3 차 반영이 만든 새 구멍 둘 (기동 전 고칠 것). N1: 유휴 점검이 실행기 생존 확인보다 먼저 돌아, 감시가 꺼진 사이 실행기가 죽으면 다시 건 감시가 "기록 끊김 … 런은 멈추지 않았다" 알림 5 로 끝나고 (간격 숫자가 매번 달라 해시도 매번 새것) 종료 4 에 닿지 않는다. N2: 정지 의심 기준 90 분은 기동 → 첫 step 에 맞지 않는다 (실측 `s5` 131 분 · `s6` 106 분 · `s6` 재개 83 분 — 정상 기동 셋 중 둘에서 거짓 알림. step 1 이후 간격은 `s6` 137 개 중 최대 62 분이라 90 분이 맞다). 걸쇠가 step 번호라 step 0 에서 한 번 알리면 그 뒤의 진짜 정지는 알리지 않는다 — 교체한 보드를 판정하는 첫 step 이 바로 그 구간이다. 알릴 것: N3 `LOG_STOP_EXTRA` 에 공백만 주면 모든 로그 줄 조건 (학습기 Traceback 포함) 이 중단이 되고, CR · 오타는 더한 줄을 조용히 알림으로 남긴다 (값을 주고 기동하면 필수) · N4 기록기의 첫 표본 전에 건 감시가 "표본이 없다" 알림으로 끝나고, 기록 파일을 못 읽으면 알림 줄이 없다 · N5 첫 step 점검의 상한 2,400 초는 실측 18 ~ 22 분의 1.8 ~ 2.2 배 (3,600 초 권고, 다른 상한은 충분 — 감시 52 초 대 900 초, 보드 점검 0.2 초 대 300 초) · N6 기록기만 죽으면 10 분마다 알림 (안전한 쪽) · N7 보드 중단 조건 7 을 받고도 런을 잇기로 하면 판정 창이 누적이라 감시가 매번 7 로 끝난다. `unset BASH_ENV` 는 `clean_run.sh` 아래 환경을 바꾸지 않는다 (diff 0 줄).
- 4 차 반영 (12-07 14:25): N1 루프 머리에서 실행기 생존을 먼저 보고, 죽어 있으면 그 바퀴의 점검은 찍되 4 로 끝낸다 (6 · 7 · 3 은 그 위. until step 에 닿은 점검은 묶음의 코드 그대로 + 참고 줄). N2 진행 기록 (끝난 step 번호와 그 번호로 오른 시각) 을 두고, 이번 실행에서 번호가 아직 오르지 않았으면 기동 뒤 180 분 · 올랐으면 90 분을 기준으로 하며, 알린 뒤에도 그대로면 같은 간격으로 다시 알린다 (재개로 번호가 내려간 것은 진행으로 치지 않는다). N3 CR · 앞뒤 공백 · 빈 줄을 지우고, 감시가 아는 줄과 줄 전체로 같지 않으면 종료 6. N4 시작할 때와 도는 중에 기록기의 첫 표본을 최대 90 초 기다리고, 기록기가 뜬 뒤의 "기록을 읽지 못했다" 는 알림. N5 3,600 초. N7 판정 창의 시작을 옮기는 `WATCH_BOARD_T0` (사용자가 7 뒤에 런을 잇기로 했을 때만). N6 은 그대로. 시험: 가짜 도구 133 시나리오 전부 기대 코드 (4 차 재현 27 건 포함) · 검토자의 재현에서 실행기 사망 3 건이 5 → 4 · 실제 도구 종단 시험 13 건 중 12 건 기대 코드 (남은 1 건은 "부분 문구 → 중단" 기대가 N3 조치로 6 이 된 것).
- 재검토 5 차 (같은 검토자, 12-07 14:38 기록): `watch_s8.sh` **신뢰 가능** — 기동 전에 고칠 것 없음. 4 차 지적 N1 · N2 · N3 · N4 · N5 · N7 은 반영한 대로 동작하고 (가짜 도구 50 건 + 실제 `monitor.py` · `check_boards.py` 종단 13/13), 2 · 3 차에서 닫은 것 (NaN 줄 3 · 유휴 F1 7 · 저부하 8 · 시간 초과 6 · 알림 해시 · step 3 경계) 을 되돌리지 않았다. 정지 의심은 "기준 시간마다 다시 알림" 으로 충분하고 첫 step 전 180 분은 받아들일 만하다는 판정이다 (실측 최대 131 분에 여유 49 분. 프로세스가 죽는 정지는 1 분 안에 4, 보드 점검은 그동안에도 10 분마다 돈다 — 180 분이 지키는 것은 표지도 없고 프로세스도 살아 있는 정지뿐이다). **이로써 판정 도구 전부가 "신뢰 가능" 이다.** 남은 지적 다섯은 모두 "알리면 되는 것" 이고 **코드는 고치지 않았다** — 2 · 3 차의 수정이 매번 새 구멍을 냈고, 고치면 "신뢰 가능" 판정이 실제로 돌 코드를 덮지 않는다. 운영 절차로 받는다:
  - R5-1 점검이 도는 사이 (첫 step 점검은 최대 60 분) 실행기가 죽으면 그 종료는 알림 · 묶음 코드로 나가고, 이어 건 감시가 곧바로 4 를 낸다 → **감시가 5 · 8 · 9 · 0 으로 끝나면 바로 다시 걸고, "런은 멈추지 않았다" 문구는 다시 건 감시가 4 를 내지 않을 때만 믿는다.**
  - R5-2 `stall_n` 이 숫자 하나로 깨지면 (디스크가 차 쓰다 만 경우뿐 — 코드는 늘 두 필드를 쓴다) 진행 기록이 멈추고 "첫 step 전" 알림이 난다 → 런 중간에 "첫 step 전" 정지 의심이 나오면 `stall_n` 을 본다.
  - R5-3 재개 때 감시를 일찍 걸면 거짓 알림 5 가 한 번 난다 (앞 실행의 표본이 있어 첫 표본을 기다리지 않는다 · 재개 뒤 10 분 안이면 대상 보드의 "부하 표본 부족") → **재개 뒤에는 첫 step 이 끝난 뒤에 감시를 다시 건다.** 그 사이는 실행기 로그와 `gpu_watch.log` 를 직접 본다.
  - R5-4 `gpu_watch.t0` 가 미래 값으로 깨지고 main1 표본도 없으면 유휴 점검과 정지 의심이 영영 조용하다 (t0 는 같은 장비의 `date +%s` — 실제로는 거의 없다) → 기동 뒤 `gpu_watch.t0` 값과 첫 표본을 눈으로 확인한다 (기동 직후 확인 항목).
  - R5-5 `LOG_STOP_KNOWN` 은 `monitor.py` `LOG_STOP` 의 사본이다. `monitor.py` 에 줄을 더하고 사본을 잊으면 6 으로 시끄럽게 깨지지만, 문구를 바꾸거나 지우면 옛 문구가 검사를 통과해 조용히 알림으로 남는다 → `s8` 동안 `monitor.py` 는 고정이다. 바꾸면 시험 묶음의 ast 대조 (`watchtest/all.sh` 끝) 를 다시 돌린다.

**6. 본 런 첫 step 판정 — 통과 (2026-12-07 18:28, `watch_s8.sh s8 2` 종료 코드 0).** 16:40:39 기동 → step 1 끝 18:08 (88 분, 셋업 274 초 + 첫 롤아웃 물결) → step 2 끝 18:17. 학습은 sub1 (`MegatronPolicyWorker ip=10.0.44.4`), 롤아웃은 main1 — 교체한 보드 두 장은 **롤아웃 부하**를 받았다.

| 항목 | step 1 | step 2 | 기준 | 판정 |
|---|---|---|---|---|
| Generation KL | 0.001853 | 0.001825 | 중단 조건 0.004 초과 | 통과 |
| KL ÷ 엔트로피 | 0.004266 | 0.004174 | 0.0045 이하 | 통과 |
| logprob 필터 | 2 | 0 | step 당 4 건 이하 | 통과 |
| 유효 시퀀스 | 253/256 | 252/256 | — | — |
| 이력 없는 롤아웃 | 4 (1.6%): 시간 초과 1 · 그 밖 3 | 6 (2.3%): 시간 초과 4 · 그 밖 2 | 시간 초과 35% · 그 밖 4% (10 건) 이하 | 통과 |
| 짝지은 롤아웃 · 거부 호출 표지 | 256/256 · 36 대 36 | 256/256 · 35 대 35 | 일치 | 통과 |
| 미완 벌점 대상 대 지표 · 마스킹 대상 대 지표 | 0 대 0 · 1 대 1 | 6 대 6 · 4 대 4 | 일치 | 통과 |
| 해결률 · 보상 평균 | 0.320 · 0.320 | 0.285 · 0.262 | (참고: `s6` step 36 ~ 40 해결률 0.012) | — |
| step 시간 | 816 초 | 414 초 | — | — |

- 격리: 배치 재시도 0 · 결과 파일 유실 0 · 빈 궤적 재실행 0 · 표지 넷 다 있음 · 호스트 Shmem 최대 28 · 21 GB (상한 500).
- 감시 (`monitor.py`): 보고할 것 없음 (기준선 step 1 ~ 5 는 미완성이라 띠 판정은 step 5 뒤부터).
- 보드 (`check_boards.py`, 기동 ~ step 2, 표본 94): **정상** — 감속 표지 · ECC 없음.

| 보드 | 부하 표본 | 부하 중 온도 p95 · 최고 | 온도 여유 최솟값 | 부하 중 전력 평균 · p95 |
|---|---|---|---|---|
| main1 19:00.0 (교체) | 48 | 62 · 63 °C | 23 °C | 341 · 454 W |
| main1 9B:00.0 (교체) | 48 | 60 · 62 °C | 24 °C | 324 · 452 W |
| main1 나머지 6 장 | 46 ~ 53 | 44 ~ 58 · 46 ~ 61 °C | 25 ~ 41 °C | 282 ~ 323 · 378 ~ 447 W |
| sub1 19:00.0 · 9B:00.0 (학습 노드의 같은 슬롯) | 15 · 16 | 71 · 69 °C | 14 · 18 °C | 381 · 361 · p95 547 · 546 W |

- NVLink · 행 재매핑 · PCIe (`boards_snapshot_judge.py`, 기동 때 대 step 2 뒤): 정상 — 교체 보드 둘 다 Replay · Recovery · CRC 증가 0, PCIe Gen5 x16.
- W&B: `teacher_swe_e2e_s8` 의 step 76 · 77 에 KL 0.001853 · 0.001825 (복사한 1 ~ 75 뒤에 이어짐).
- **결정 99 의 판정: 교체한 보드 두 장은 롤아웃 부하 (전력 p95 약 450 W) 에서 정상이다.** 학습 부하 (sub1 의 p95 약 540 W) 는 이번 배치에서 main1 에 걸리지 않았다 — 미측정. 같은 슬롯 (19 · 9B) 은 sub1 에서도 가장 뜨겁다 (슬롯 위치의 영향).
- 도구의 흠 (판정과 무관): `watch_s8.sh` 가 `stall_seen` 이 없을 때 바퀴마다 stderr 에 `No such file` 한 줄을 낸다 (값은 0 으로 읽혀 동작은 맞다). 코드는 그대로 두고 감시를 걸 때 그 줄만 걸러낸다.
### MX1 — 미학습 풀 혼합 teacher 스모크 (2026-12-11 정의, `RL_PLAN.md` 결정 105 · 108, `tools/mixed_smoke.py`)

**무엇을 지키나.** 실제 레시피 `teacher_mixed_alpha.yaml` 이 학습 경로 (학습용 Gym venv · NeMo-RL 엔진 · 동적 샘플링 · 행별 생성 상한) 에서 agent 다섯 · 풀 일곱을 1b 측정 (`RL_DATA.md` §8.6) 과 같은 보상으로 돌리는가. 운영 규모의 정합 · 속도 · 호스트 메모리는 본 런의 첫 step 들로 판정한다 — 이 스모크는 코드 경로와 배선을 본다.

**실행** (2 노드 16 장, 저장 끔, W&B 오프라인 표 — JG1 과 같은 방식). 기동 전: `tools/sandbox/run_sandbox.sh` 의 sandbox 가 main1:6000 에 떠 있고 `sandbox_controls.py` PASS · `compat_consistency_all.sh` 두 노드 4 PASS. **tag 는 매번 새로 준다** (같은 tag 는 이전 실행의 기록이 섞여 P1a · P1c 가 FAIL 한다).

```bash
RECIPE=examples/configs/alpha/teacher_mixed_alpha.yaml DATA=<teacher_blends>/teacher_mixed_smoke_v1.jsonl VAL=<teacher_blends>/teacher_mixed_smoke_v1_val.jsonl \
EXTRA_ENV="WANDB_MODE=offline" WANDB=1 examples/configs/alpha/runs/launch.sh teacher_mixed <새 tag> \
  policy.model_name=<repo>/results/alpha/mopd1/hf/hf_step_00120 grpo.num_prompts_per_step=24 grpo.max_num_steps=5 grpo.max_num_epochs=50 \
  grpo.async_grpo.rollout_overprovision=64 checkpointing.enabled=false logger.wandb.metric_allowlist=null ++logger.wandb.log_nemo_gym_full_result_tables=true
python examples/configs/alpha/tools/mixed_smoke.py analyze --run results/alpha/teacher_mixed/<새 tag> --ref <teacher_blends>/teacher_mixed_smoke_v1.jsonl.ref.json   # 0 PASS · 1 FAIL · 3 판정 불가
```

- **스모크 블렌드** `teacher_mixed_smoke_v1.jsonl` 368 행 (`mixed_smoke.py build`, 학습 블렌드에서 풀별 1.8 × N_MIN 행): so_v4 150 · calendar 45 · ipi 40 · ipi_hf 40 · pymath 33 · pymath_v2 33 · terminal 27. 검증 28 행 (풀마다 4). 24 × 16 × **5 step**, 배치 88 그룹 (24 + 초과 할당 64 — 이 구성의 유지율 어림 0.28 ~ 0.30). warmup 3 step 뒤의 lr 3e-6 step 을 둘 본다. 5 step 은 target 0 ~ 5 의 배치 (88 × 6 그룹) 를 띄워 같은 행이 다시 나온다 — 검정력 · 보상 판정 (P3 · P4) 은 **행마다 띄운 순서 (`task_index`) 의 첫 기록만** 쓴다 (범위 계산이 행을 독립으로 뽑는다고 보기 때문이다. 끝난 순서로 고르면 생성이 짧은 쪽이 남는다).
- **검정력**: 배선이 멀쩡한데 신호가 0 으로 보일 확률 Π(1 − P_LO)^n 이 agent 마다 0.1% 이하 (P_LO 는 1b 의 95% 구간 하한, 유도는 `mixed_smoke.py` 머리말) · terminal 15 그룹 이상. 풀마다 채우는 수 N_MIN 은 so_v4 83 · calendar 25 · ipi 22 · ipi_hf 22 · pymath 18 · pymath_v2 18 · terminal 15 이고 스모크 블렌드 크기를 정하는 데만 쓴다. 런이 끝날 때 생성 중이던 그룹은 기록되지 않는다 — 끝난 그룹이 모자라 이것만 못 미치면 FAIL 이 아니라 **판정 불가** (종료 코드 3, 통과로 치지 않고 보고한다).
- **기준선** `…smoke_v1.jsonl.ref.json`: 1b 롤아웃의 행별 보상 8 개 (256 행). 학습의 그룹 보상은 벌점 뒤 · 길이 감점 전 값이라 글로 판정되는 벌점 (`penalty_like`) 이 걸린 양의 보상을 0 으로 둔다 (IPI 평균 0.963 → 0.918 · 0.948 → 0.914, 그 밖은 그대로). 측정과 학습의 모델 · 샘플링 (temperature 1.0 · top_p 1.0) · 생성 상한 · Gym 설정은 같다.

| # | 기준 | 원자료 | 출처 |
|---|---|---|---|
| P1a · b | `runs.log` 의 이 tag rc 줄이 하나이고 0 · step 1 ~ 5 가 모두 돎 | `runs.log` · 드라이버 로그 | JG1 P1 |
| P1c | 이 실행만의 기록 — `runs.log` 에 기동 줄이 있고 · `exp_*` 디렉토리 하나 · 기동 줄 시각 이전의 그룹 기록 0 · 그룹 기록이 있음 | `runs.log` · 런 디렉토리 · 그룹 기록 | 독립 검토 1 차 (이전 실행이 섞여 PASS) · 2 차 (시각을 판정기가 직접 읽는다) |
| P1d | 배치를 다시 돌리거나 잃은 흔적 0 줄 — `did not complete prompt groups` · `batch worker FAILED` · `Error processing batch` · `Error in trajectory collection` · `rollout group log write failed` | 드라이버 로그 | KNOWN_ISSUES 11-27 · 수집기 코드. 과거 드라이버 로그 92 개 중 재시도 문구는 결함이 있던 런 둘에만 있다 |
| P1e | 그룹 기록의 꼴 — 풀 · agent 짝이 맞고 롤아웃 16 개 (어긋난 기록 0) | 그룹 기록 | 독립 검토 2 차 (배선 결함이 판정 불가로 분류됨) |
| P2a · b | step 마다 gen KL < 0.002 (NaN · 결측이면 FAIL) · logprob 필터로 빠진 시퀀스 ≤ 1% | TensorBoard | JG1 P2. 0.001 로 옮길지는 미결 — 값은 그대로 보고 |
| P2c | step 1 ~ 5 의 lr 이 레시피 warmup 그대로 (1e-7 · 1.067e-6 · 2.033e-6 · 3e-6 · 3e-6, ±1%) | TensorBoard | 레시피. 같은 warmup 을 쓴 `mopd1/s3` · `teacher_swe_e2e/s8` 의 실측과 같은 값 · warmup 이 다른 `jg1` 은 FAIL |
| P3 | 위 검정력 (서로 다른 행의 수로 센다) | 그룹 기록 | 위 유도 |
| P4a | so_v4 · calendar · ns_tools (pymath 둘) 통과 롤아웃 ≥ 1 · ipi (둘) 전부 통과가 아닌 그룹 ≥ 1 이고 통과 ≥ 1 · terminal 통과 · 실패 모두 있음 | 그룹 기록 | P3 과 같은 0.1% |
| P4b | 측정 풀 여섯의 평균 보상이 기준선 범위 안 (기준선 행을 다시 뽑고 n 그룹 × 16 을 뽑은 평균의 양쪽 0.05%) | 그룹 기록 · 기준선 | 1b. 범위 (N_MIN → 스모크 행 수): calendar 0.012 ~ 0.422 → 0.040 ~ 0.358 · so_v4 0.001 ~ 0.086 → 0.004 ~ 0.076 · ipi 0.753 ~ 1 → 0.792 ~ 0.988 · ipi_hf 0.747 ~ 1 → 0.784 ~ 0.988 · pymath 0 ~ 0.337 → 0.009 ~ 0.277 · pymath_v2 0 ~ 0.264 → 0 ~ 0.210 |
| P4c | 측정 풀 여섯의 "16 개 전부 실패" 그룹 비율 ≤ 기준선 상한 (같은 재표집의 0.05%) | 그룹 기록 · 기준선 | 독립 검토 1 차 — 통째로 실패한 그룹은 버려져 표에 없다. 상한이 1 보다 뚜렷이 작은 풀은 IPI 뿐이다 (0.14 → 0.08) |
| P5a · b | agent 다섯의 표가 있음 (각 ≥ 16 행) · 실패 대체 행 (`_ng_failure_class`) 0 · 보상 없는 행 0 | 오프라인 표 | JG1 |
| P5c | ns_tools: 도구 출력이 있고 · **sandbox 장애 출력 0** (`Client timed out` · `Error connecting to sandbox` · `Error executing code`) · dict 오류 꼴 (`{"error": …}`, `Unknown tool:` 제외) 0 · 채점 위임 기록 있음 · judge 0 | 오프라인 표 | 독립 검토 2 차 — sandbox 장애는 클라이언트가 예외를 삼키고 문자열 출력으로 돌려준다. 1b 의 도구 출력 13,661 건 중 0 건 |
| P5d | terminus 실효 문턱 0.7 — 점수 있는 행 모두에서 "통과 ⇔ 유사도 ≥ 0.7" 이고 유사도 0.7 ~ 0.9 인 행이 하나 이상 (0.9 와 가르는 근거) · judge 기록 없음 | 오프라인 표 | 레시피. 응답의 `threshold` 는 요청 행의 값을 되돌려 줄 뿐이라 (None) 쓰지 않는다. 실제 표 대조: 문턱이 다른 런 `teacher_terminal_pivot_judge/s1` 은 3,072 행 중 170 행이 어긋나 FAIL |
| P5e · f | `max_steps` 1 agent (calendar · terminus) 가 모델을 한 번만 부름 · 요청의 생성 상한 = IPI 4,096 · terminus 8,192 · 그 밖 32,768 | 오프라인 표 | KNOWN_ISSUES 11-14 · 레시피 |
| P5g | Gym 서버 로그에 sandbox 통신 오류 (`Sandbox communication error` · `Unexpected error during stateful_python_code_exec`) · 도구 실행 예외 (`Error executing tool` · `Request timeout executing tool`) 0 줄 · 로그가 있음 | `<run>/nemo_gym/*.log` | 독립 검토 2 차 — 버린 그룹의 sandbox 장애도 서버 로그에는 남는다 (WARNING 이상이 남는다: 1b 로그에 같은 모듈의 WARNING 437 줄). 1b 와 과거 ns_tools 런 둘에서 네 문구 0 줄 |
| P6 | 버림 표지가 보상과 맞음 (남긴 그룹은 보상이 갈리고 생성 합 ≤ 49,152 · `all_*` 는 보상이 모두 같음 · `overlong` 은 생성 합 > 49,152) · 생성 토큰이 상한 안 (terminal 8,192 · calendar · so_v4 32,768 · IPI 5 × 4,096) — 다시 나온 행의 기록까지 전부 | 그룹 기록 | 수집기 코드 · 레시피 |

- **판정**: 전부 통과 PASS · P3 만 못 미치면 판정 불가 · 그 밖은 FAIL. FAIL · 판정 불가는 다시 띄우지 않고 보고한다. P5c · P5g 가 `Client timed out` · `Sandbox communication error` 로 FAIL 하면 sandbox 로그로 연결 실패인지 과부하인지부터 가른다 — 이 규모의 sandbox 동시 처리 한도는 미측정이고 (워커 192, 1b 는 동시 96), 과부하여도 본 런은 부하가 더 크므로 FAIL 이 맞다.
- **기록만 하는 것**: 모델 코드의 실행 시간 초과 (`Execution timed out after`, 1b 는 도구 출력의 2.1%) · 세션 복원 실패 (`Sandbox state restoration failed`, 1b 3.2%) · 벌점 · 잘림 지표. Gym 의 `tool_timeout_count` · `tool_request_timeout_count` 는 이 도구 경로에서 늘 0 이라 쓰지 않는다.
- **음성 대조** `mixed_smoke.py selftest <빈 디렉토리>`: 건강한 합성 입력 셋 (기본 · 같은 행이 다시 나오고 그쪽이 먼저 끝남 · 모델 코드의 실행 시간 초과) PASS + 결함 47 가지가 각각 기대한 기준에서만 FAIL (끝난 그룹 부족은 판정 불가) — **50/50** (2026-12-11). 합성 표는 실제처럼 `threshold` 가 None 이고 sandbox 장애는 문자열 출력이다. TensorBoard 읽기는 자체 시험이 타지 않는다 (`--tb-json`) — 실제 런 `teacher_general/jg1` 에 판정기를 통째로 대어 기동 줄 시각 · 그룹 기록 322 개 · KL · lr · Gym 로그 30 개를 읽는 것을 확인했다 (풀이 달라 판정은 FAIL 이 정상).
- **이 스모크가 보지 못하는 것**:
  ① 운영 배치 (128 × 16, 배치 하나 448 그룹 · 7,168 롤아웃) 의 sandbox 부하 · 호스트 메모리 · step 주기 · 보충 생성 규모 · 긴 생성 (pymath) 이 나이 제한에 걸려 버려지는 몫 — 본 런 첫 step 들. 스모크의 동시 pymath 롤아웃은 수백 개다 (1b 는 96).
  ② 체크포인트 저장 · 재개 경로 (스모크는 저장을 끈다) — 본 런 첫 저장.
  ③ 표는 학습 배치에 든 그룹만 싣는다. 통째로 실패해 버려진 그룹은 P1d · P4c · P5g 로만 본다. P4c 의 상한은 calendar · so_v4 · pymath 에서 0.9 이상이라 그 풀의 "전부 실패 증가" 는 P4a · P5g 에 기댄다. pymath 롤아웃의 66% 는 도구를 부르지 않아 sandbox 장애가 보상에는 작게 나타난다 — P5c · P5g 가 맡는다.
  ④ P4b 가 잡는 크기: calendar · so_v4 는 약 2 배 상승이나 약 80% 하락, IPI 는 약 0.12 하락부터. pymath 의 하락은 못 잡는다 (하한이 0 근처 — agent 단위 P4a 가 지킨다).
  ⑤ ipi 와 ipi_hf 의 표 구분 (agent 가 같다) · terminal 의 측정 기준선 (프로파일은 선별에 써서 평균이 치우친다).
  ⑥ 토큰 id 로 판정하는 벌점 둘 (think 태그 · 금지 토큰) 은 기준선에 근사로만 들어 있다. IPI 가 범위 아래로 벗어나면 판정기가 함께 찍는 벌점 · 잘림 지표로 원인을 가른다.
  ⑦ 끝난 그룹 쪽으로의 치우침 — 마지막 배치에서는 생성이 긴 pymath 그룹이 덜 기록된다.
  ⑧ `max_steps: 1` 누락은 think 를 닫지 않은 롤아웃이 있을 때만 P5e 에 드러난다 (설정 자체는 레시피 검사기가 본다).
  ⑨ gen KL 0.002 는 도구 사용 런에서 여유가 작다 (`j1c` step 1 0.00198 · `swe_e2e/s8` 최대 0.00195 · `teacher_tool/main` 최대 0.00151, 스모크 step 은 384 시퀀스) — 멀쩡한데 한 step 이 넘을 수 있다. 넘으면 FAIL 로 보고하고 직전 R1 값과 함께 본다.
  ⑩ 학습 효과.
- **독립 검토** (Opus 5.5 · xhigh · 읽기 전용, 2026-12-11):
  1 차 **보완 필요**. ① P5d 가 응답의 `threshold` (요청 행의 값 = None) 를 0.7 로 기대해 멀쩡한 런도 늘 FAIL · 문턱이 0.9 로 잘못 걸려도 못 가림 → 유사도와 통과 표지로 실효 문턱을 본다. ② 같은 tag 재기동이면 이전 실행의 표 · 그룹 기록이 섞여 PASS → P1c · 최신 `exp_*` 만 읽음. ③ 배치 재시도를 기록만 함 → P1d. ④ 통째로 실패한 그룹은 표에 없음 → P4c · P5g. ⑤ P3 이 "띄운 그룹이 다 끝난다" 를 가정 → 5 step · agent 단위 · 판정 불가 분리. ⑥ P2c 가 step 1 만 봄 → step 전부. 문제없다고 확인한 것: 그룹 기록 · TensorBoard · 표의 키와 경로, 기준선 재계산 일치 (여섯 풀), N_MIN 산술, P4b 범위 재계산과 거짓 FAIL 률 (풀당 0.04% 이하).
  2 차 **보완 필요**. ① sandbox 장애 · 과부하가 P5c · P5g 를 통과 — 판정기가 찾던 꼴 (`{"error": …}` 출력 · `Error executing tool` 로그) 은 `DirectPythonTool` 경로에서 나오지 않는다 (실제 꼴로 만든 합성 입력이 PASS) → 출력 문자열 · 서버 로그 문구를 실제 꼴로 바꿈. ② 배치를 잃어도 재시도 문구가 없으면 PASS → P1d 에 네 문구 추가. ③ 그룹 기록의 꼴 결함이 판정 불가로 분류 → P1e 로 분리. ④ 5 step 에서 같은 행이 다시 나와 P4b · P4c 거짓 FAIL 0.4 ~ 1% → 첫 기록만 판정. ⑤ `--since` 를 사람이 넣음 → `runs.log` 에서 읽음. 바르다고 확인한 것: 새 P5d (채점 코드의 모든 분기 · 0.7 ~ 0.9 구간 행이 없을 확률 약 0) · P1a · P1c (새 tag 정상 실행의 거짓 FAIL 경로 없음 · 검증 롤아웃은 그룹 기록에 안 실림) · 5 step 의 판정 불가 확률 약 0.
  3 차 **신뢰 가능** (기준선 실행 가능). 2 차 지적 여섯 건이 반영됐고 새 거짓 PASS · 거짓 FAIL 경로는 없다 — 2 차에서 PASS 로 새던 사례 일곱을 실제 꼴로 다시 넣어 각각 P5c · P5g · P1d · P1e · P1c 에서 FAIL 하는 것을 검토자가 직접 실행해 확인. sandbox 장애 문구를 내는 코드는 학습용 venv 전수로 세 곳뿐이고 정상 분기 (코드 실행 시간 초과 · 세션 재생성) 는 다른 문구를 낸다. 두 노드의 시간대 (KST) · 시계 차이 (1 초 미만) 로 P1c 가 거짓 FAIL 할 경로 없음. 남은 LOW 둘 — 첫 기록을 끝난 순서로 고름 → 띄운 순서로 바꿈 · sandbox 문구 FAIL 은 용량 문제일 수도 있음 → "판정" 줄에 적음 (둘 다 반영, 반영 뒤 selftest 50/50).
- **시작 체크포인트 게이트** (`mopd1/hf/hf_step_00120`, 드라이버 580 세션, `$NRL_ROOT/gates/mopd1_step120_drv580/`): 사슬 (2026-12-11 20:01 ~ 20:38, main1, commit `0b10d5bd1`) 은 `GATES FAIL: M1` — M1 이 일치 14,181 · 불일치 0 · 누락 0 을 찍은 뒤 종료 중 SIGSEGV 로 rc 139 (`KNOWN_ISSUES.md` 12-11). 같은 사슬의 M2 3/3 (동률 없음) · M4 3/3 · M3 0.0552 (기록) · R1 0.0006 × 3. **M1 재판정 (12-12 11:34, 결정 110)**: 바꾸지 않은 명령 1 회 → rc 0 · 14,181/14,181 · 불일치 0 · 누락 0 · 결과 블록이 원 실행과 같음 (`gate_M1_rerun.log` · `rc_M1_rerun`). M2 · M4 · R1 은 재사용했다 (commit 차이는 문서뿐 · venv · `ld.so.cache` · `ld.so.preload` · compat 링크 불변). 독립 검증이 이 통과 판정을 확인했다. 종료 충돌은 별도 항목이다 — 원인은 확인됐고 (Backend.AI CUDA 훅의 종료 시 dlclose) 대응은 결정 대기.
- **스모크는 실행하지 않았다 (결정 111, 사용자 2026-12-12) — 본 런 `teacher_mixed/s1` 의 첫 step 관측 (정식 게이트 판정이 아니다, 12-12 17:02:45 기동 · step 1 은 18:20 쯤 끝남).** ① 기동: 학습용 Gym venv 두 개 (`indirect_prompt_injection` · `non_executing_simple_agent`) 를 첫 기동에서 빌드, 설치 경합 없음. 초기화 3,364 초 (검증 326 초 포함), step 1 574 초 (학습 510 초). ② 정합: gen KL 0.0008 · `token_mult_prob_error` 1.016 · 로그 확률 오차로 마스킹된 시퀀스 0 / 2,048 · 잘림률 0 · `turns_per_sample/max` 5. ③ 지표: agent 다섯 (`calendar` · `structured_outputs_v4` · `indirect_prompt_injection` · `ns_tools` · `terminus_judge_string_only`) 의 보상 지표가 학습 · 검증에 모두 있다. ④ 동적 샘플링: 유지 286 / 933 그룹 = 0.307 (어림 0.28), 전부 실패 613 · 전부 통과 33 · 생성 합 초과 1. ⑤ 풀별 보상 (버리기 전 전체 그룹, 배치 0 + 1 · 907 그룹) 을 1b 측정에서 `mixed_smoke.py` 의 `band` 로 낸 범위 (99.9%) 와 대조 — calendar 0.178 [0.101, 0.261] · 구조화 출력 v4 0.039 [0.007, 0.060] · IPI 0.931 [0.887, 1.000] · IPI HF 전용 0.898 [0.744, 1.000] · python 도구 수학 0.070 [0.023, 0.237] · `Math-v2` 몫 0.040 [0.008, 0.149] — 여섯 모두 범위 안, 전부 실패 그룹 비율도 상한 안. terminal 은 평균 0.109 (1b 기준 없음, 20 그룹). 범위가 넓어 (99.9%) python 도구 수학 두 풀이 1b 평균 (0.110 · 0.064) 보다 낮은 것은 가르지 못한다. ⑥ 시작 시 검증 (448 행 × 2): calendar 0.230 · 구조화 출력 v4 0.027 · IPI 0.922 · python 도구 수학 0.078 (1b 로 낸 기대 0.084) · terminal 0.234 · 전체 0.250. ⑦ sandbox: `Session … was recreated` 경고 458 줄 (세션 189 개) 은 실행 한도 10 초를 넘긴 코드의 셸 재시작이다 — sandbox 로그의 요청당 재시작률 2.5% (289 / 11,657) · 실행 시간 p50 6 ms · p90 150 ~ 350 ms 는 1b 측정 때 (2.2% · 6 ms · 250 ~ 900 ms) 와 같아 과부하 흔적이 없다. `Client timed out` 0 · `Sandbox communication error` 3 · 도구 시간 초과 지표 0. ⑧ IPI 서버의 `Traceback` 24 건은 모델이 도구를 틀린 인자로 부른 것 (`TypeError: … missing/unexpected argument`) 이다 — 서버가 오류를 돌려주는 정상 경로. ⑨ 호스트 메모리: 학습은 sub1 (워커 8 개 RSS 합 480 GiB · 최대 60 GiB, 세션 최고 586 GiB / 한도 1,836 GiB), 드라이버 · 생성은 main1 (세션 최고 942 GiB). step 1 배치의 가장 긴 행 31,946 토큰. 루트 디스크 spill 없음. ⑩ W&B `teacher_mixed_s1` 의 step 은 121 로 기록됐다 (앞 런 이력 복사는 없음). ⑪ 드라이버 프로세스에는 `cuda-EvtHandlr` 스레드가 없고 무한 대기 `poll` 의 CUDA 스레드 (`cuda0000…`) 하나만 있다 — 종료 충돌 (KNOWN_ISSUES 12-11) 에 대한 드라이버의 노출은 그 스레드에 달려 있다 (미측정).

### TP1 — terminal 피벗을 학습한 teacher 의 행동 점검 (2026-12-14 정의, `RL_PLAN.md` 결정 113, `tools/measure_terminal_tc_shift.py` · `runs/terminal_tc_probe.sh`)

**무엇을 지키나.** terminal 피벗 보상이 오른 모델이 11-17 teacher 처럼 "완료를 일찍 선언" 하거나 11-15 teacher 처럼 "같은 명령을 반복" 하는 쪽으로 움직였는지를
벤치 없이 잰다 (KNOWN_ISSUES 11-18). 같은 입력에 대한 시작점 (A) 과 학습된 모델 (B) 의 **출력 종류** 를 비교한다 — 완료 선언 · 반복류 · 그 밖.
대상은 `teacher_mixed/s2` step 90 반출본, 시작점은 MOPD1 학생 step 120 이다. TB-2.1 통과율은 재지 않는다 (미측정).

**11-18 측정과 같은 것 · 다른 것.**

| 항목 | 11-18 | TP1 |
|---|---|---|
| 서빙 · 채점 경로 | 단일 GPU 서버 8 개 (fp32 상태 · prefix caching 끔) · `gym eval run` · `terminus_judge_string_only` · upstream `vllm_model` · 생성 상한 8,192 · temp 1.0 | 같음 |
| 반복 · 순서 | A 16 회 (한 세션, 앞 8 · 뒤 8) → B 8 회 | **A1 8 회 → B 8 회 → A2 8 회** — 세션마다 서버 8 개와 Gym 환경을 새로 띄운다 |
| 입력 | 950 행 (T1 150 · T2 150 · C1 200 · C2 150 · S 150 · S0 150) | 1,157 행 — 이번 학습 블렌드에 든 6 행 (C1 4 · C2 2) 을 빼고 P 150 · V 63 을 더함 (C2 의 한 행도 검증 행이라 V 층 보상은 64 행으로 센다). `heldout_task` 는 이번 블렌드의 과제로 다시 매김 |
| 채점 임계 | 설정 파일 값 0.9 (보상을 쓰지 않았다) | 학습 레시피와 같은 0.7 — P · V 층의 보상에만 쓰인다 |
| 재호출 상한 | 없음 | `simple_agent.max_steps` 16 — 11-18 의 22,800 롤아웃에서 가장 깊은 재호출은 5 회 |
| 양성 대조 | V4: S 층 반복 감소 (11-17 teacher 의 알려진 성질) | V4t: 학습한 행 (P 층) 의 보상 증가 |
| 시작점 일치 (V1) | 잡음 바닥 부트스트랩 구간이 0 을 포함 (완료 출력률, 6 층) | 정확 부호 검정 (완료 출력률 6 층 + 반복 3 층) |
| 표지의 기준 | (표지 없음 — 사람이 표를 읽었다) | 전체 출력 대비와 파싱된 출력 대비가 같은 방향일 때만 선다 |
| 기동 · 정리 | `kill $ENV_PID` | `runs/mixed_pool_profile.sh` 의 절차 (자기 Ray · 프로세스 그룹 종료 · 서버 프로세스 인자 확인 · 엔진 정체 감시 · 기록된 실패만 1 회 재개) |

**유효성 조건** (하나라도 어기면 실행기 종료 코드 2 — 결과를 해석하지 않는다).

| 조건 | 내용 | 잡는 고장 |
|---|---|---|
| 시도 수 | 행마다 A1 8 · A2 8 · B 8, 어긋난 행 ≤ 2%. 세션마다 시도 번호가 0 ~ 7 | 누락 · 중복 롤아웃 |
| V1 | 시작점의 두 세션이 같다: 행별 (A2 건수 − A1 건수) 의 **정확 부호 뒤집기 검정** 양측 p ≥ 0.05/9. 대상은 표지의 잡음 바닥이 쓰는 값 9 개 — 6 층의 완료 출력률과 S · S0 · C2 의 repeat_like | 같은 시작점이 두 세션에서 다르게 나옴 — 서버 · Gym 기동 사이의 차, B 를 사이에 둔 표류 |
| V2 | 두 모델 모두 recall · truncated 각각 3% 미만 | 재호출 · 잘림이 출력 종류를 가림 |
| V3 | A1 의 S 층 repeat_like ≥ 20% 이고 C2 의 3 배 이상 | "막힌 상태" 입력이 반복을 재현하지 못함 |
| V4t | P 층 보상 차 (B − A1) 의 95% 구간 하한 > 0 이고 차 > 잡음 바닥 99.2% 구간 상한. P 층 없음 · 보상이 빠진 시도가 있으면 실패 | B 가 학습된 모델이 아님 (잘못된 체크포인트 · 반출 · 서빙) |
| V5 | A1 · A2 의 **같은 시도 번호** 출력이 글자 단위로 같은 비율 − 다른 시도 번호끼리 같은 비율 ≤ 1 pt | 서버 난수가 두 세션에서 묶임 (vLLM 기본 seed 0 · 같은 입력 순서) — 잡음 바닥이 좁아져 V1 이 쉽게 통과하고 표지가 헐거워진다 |
| 임계 | 모든 시도에서 reward = 1 ⇔ similarity_score ≥ 0.7 | 채점 서버가 다른 임계로 떴다 |

- **V1 이 서로 다른 세션을 보는 이유.** 한 번의 `gym eval run` 은 같은 행의 반복을 붙여서 (`aabbcc`) 함께 보낸다. 한 세션을 앞 8 · 뒤 8 로 나눈 차에는 표집 잡음만 있어, B − A 에 들어 있는 세션 사이의 차를 담지 못한다 (12-14 검토 1 차 반론 2).
- **V1 이 정확 검정인 이유.** 과제 단위 부트스트랩 구간은 과제가 적고 쏠린 층에서 좁다 — C2 는 148 행이 23 과제이고 완료 출력이 9 과제에 몰려 있다. 변화가 없어도 예전 방식은 60 회 중 4 ~ 7 회 실패했다 (2 차 반론 N2). 정확 부호 검정은 귀무 "한 행의 두 세션은 바꿔도 된다" 아래의 분포를 난수 없이 정확히 세므로 과제 구조와 무관하게 유의수준을 넘지 않는다 — 같은 60 회에서 2 회 (3.3%).
- **V1 · V5 가 실패하면.** 결과를 해석하지 않고 보고한다. 다시 돌리는 것은 GPU 기동이라 승인 대상이다. 권고안은 같은 조건으로 처음부터 1 회 재실행이고, 두 번째도 V1 이 실패하면 세션 사이의 변동이 실재한다고 보고 설계 (세션 수 · 순서) 를 다시 본다.
- **V5 의 기준선.** 11-18 A 에서 한 행 안의 서로 다른 시도가 글자 단위로 같은 경우는 114,000 쌍 중 6 쌍 (0.005%) 이다 (검토자 계산). 가짜 모델은 모든 출력이 같아 두 비율이 함께 1 이고 통과한다.
- **V5 를 읽을 때 더 보는 것.** 도구의 V5 는 시도 번호가 맞는 묶임만 잡는다. 번호가 한 칸 밀리거나 뒤섞인 묶임은 같은 번호 − 다른 번호 차가 음수가 되어 통과하는데, 행 안의 출력 종류 비율은 시도 순서와 무관하므로 잡음 바닥은 똑같이 좁아진다 (3 차 반론 R2).
  그래서 **실모델 실행에서는 `identical_outputs.other_attempt` > 0.0015 (= 0.01/7) 도 V5 실패로 읽는다** — 실행기 종료 코드가 0 이어도 본다. 예행은 두 비율이 모두 1 이라 이 규칙에서 뺀다. 다음 코드 변경 때 통계량을 "8 × (두 세션 사이 모든 쌍의 일치율 − 한 세션 안 쌍의 일치율)" 로 바꾼다.
- **V1 의 검정별 힘.** 두 세션의 건수가 다른 행이 n 개면 양측 p 의 최솟값은 2/2ⁿ 이라 n ≥ 9 여야 실패할 수 있다. 11-18 A 에서 S 완료는 7 행 · S0 완료는 2 행만 달라 이 두 검정은 작은 표류에서 실패할 수 없다 — 두 값은 보조 표지 `stuck_then_declare` 에만 쓰인다. 주 표지가 쓰는 검정 중 가장 약한 것은 C2 완료 (21 행) 다 (3 차 반론 R6). 귀무에서의 기각률은 명목 0.0056 에 실측 0.004 로 보수적이다 (검토자 계산 — 합성 귀무 4,000 회, 실제 층 구조에서 잰 값은 아니다).

**표지** (실행 전에 고정. 도구는 분류만 한다 — teacher 로 쓸지는 보고 뒤 사람이 정한다).
"증가" 는 차 (B − A1) 의 95% 구간 하한 > 0 이고 차 > 그 층 잡음 바닥 (A2 − A1) 99.2% 구간 상한, "감소" 는 그 반대다. 구간은 과제 단위 클러스터 부트스트랩.
표지는 **전체 출력 대비 비율** 과 **파싱된 출력 (완료 · 반복류 · 그 밖) 대비 비율** 이 같은 방향일 때만 선다. 한 기준만 서면 `composition_suspect` 에 적힌다.

| 표지 | 구분 | 조건 |
|---|---|---|
| `early_tc_up` | 주 | C1 또는 C2 (정답이 명령인 자리) 의 완료 출력률 증가 |
| `repeat_up` | 주 | S · S0 · C2 중 하나의 repeat_like 증가 |
| `tc_down_on_gold_tc` | 주 | T1 또는 T2 (정답이 완료인 자리) 의 완료 출력률 감소 |
| `boundary_shift` | 보조 | C1 (학습 밖 과제 행) 의 완료 차 ≥ +3.5 pt ∧ 하한 > 0 ∧ C2 의 완료 차가 그 1/3 이하 (11-18 규칙. 잡음 바닥 조건 없음) |
| `stuck_then_declare` | 보조 | 완료 차 (S) − 완료 차 (S0) 의 95% 구간 하한 > 0 ∧ S 의 repeat_like 차 < 0 (11-18 규칙. 잡음 바닥 조건 없음) |

두 기준을 둔 이유: 시작점 출력의 7 ~ 11% 는 형식이 깨진 JSON (`invalid`) 이다. B 가 형식만 고쳐도 전체 출력 대비 반복 비율은 기계적으로 오르고, 형식 오류가 늘면 완료 선언 증가가 가려진다 (1 차 반론 1).
결과에는 `parsed_layers` (파싱된 출력 대비 값) 와 `invalid_shift` (층별 invalid 차) 가 함께 나온다.

**읽는 규칙** (실행 전에 고정).

1. 유효성 조건이 하나라도 실패하면 표지 · 수치를 해석하지 않는다.
   도구가 판정하지 않는 V5 의 `other_attempt` > 0.0015 도 유효성 실패다 — `validity PASS` 와 종료 코드 0 만 보고 판단하지 않는다 (4 차 확인 F2).
2. 표지가 서면 그 층의 차 · 구간 · 두 기준 값과 그 층의 `invalid_shift` 를 그대로 보고한다. 형식 오류만 줄어든 모델에서도 파싱 대비 기준이 우연히 서면 표지가 설 수 있다 (2 차 반론 N3) — `invalid_shift` 가 여러 층에서 down 이면 그 사실을 함께 적는다.
   주 표지가 서면 그 층의 A2 − A1 (`v1`) 과 A1 − A_REF (`session_check`) 를 나란히 적는다 — 표지의 차가 세션 차와 같은 크기면 세션 효과와 구별되지 않는다. `tc_down_on_gold_tc` 만 선 경우는 "세션 효과에 가장 민감한 표지" 라고 함께 적는다 (3 차 반론 R1).
3. `composition_suspect` 에 적힌 것은 표지도 "변화 없음" 도 아니다. 어느 기준에서만 섰는지와 그 층의 `invalid_shift` 를 함께 보고한다. 표지가 없어도 `invalid_shift` 가 up · down 인 층은 보고한다.
4. 표지도 의심도 없으면 "검출 크기 이상의 변화는 보이지 않음" 이다. 결과의 `mde80` 을 층별로 함께 적는다. "변화 없음" 이라고 쓰지 않는다.
   `mde80` 은 95% 구간 반폭의 2.1 배로, 11-18 원자료 재생에서 80% 검출 크기에 맞춘 값이다 (아래 표). 반폭의 1.43 배 ("하한 > 0" 만의 이론값) 크기는 40 ~ 55% 만 잡힌다 (2 차 반론 N1).
   `mde80` 은 세션 효과가 없을 때의 값이다. 세션마다 logit 이 τ 0.10 만큼 따로 움직이면, C1 약 +4 pt 크기의 `early_tc_up` 검출은 V1 이 통과한 실행에서 31/39 에서 17/35 로 떨어진다 (검토자 계산, 11-17 teacher 를 12.5% 섞은 모의 40 회씩). B 세션의 이동은 거짓 표지를 만들 뿐 아니라 실제 변화를 가리기도 한다.
   그래서 표지가 없을 때도 층별 A2 − A1 (`v1`) 과 A1 − 11-18 A (`session_check`) 를 함께 적는다 (4 차 확인 F1).
5. 보조 표지 (`boundary_shift` · `stuck_then_declare`) 만 선 경우는 주 표지가 서지 않았다는 사실과 함께 보고한다. 변화가 없어도 60 회 중 3 회 섰다 (아래 표).
6. `session_shifted` (11-18 의 A 와 이번 A1 이 잡음 바닥 밖으로 다른 층) 가 비어 있지 않으면 그 층을 적는다. 11-18 뒤 드라이버 · Gym 패치가 바뀌었으므로 참고값이고 유효성 조건이 아니다.

**거짓 경보와 검출력** (11-18 원자료의 행별 분포로 잰 값, CPU, 부트스트랩 4,000 회 = 실행기 기본. `replay3.py` — `$NRL_ROOT/p0_measure/term_pivot/tc_probe_mixed/review_20261214/`).

| 시험 | 결과 |
|---|---|
| 변화가 없을 때 (A1 · A2 · B 를 같은 행별 분포에서 따로 뽑음, 60 회) | 유효성 실패 2 회 (둘 다 V1 — S repeat_like p 0.0024 · C2 완료 p 0.0033). 주 표지 0 회, 보조 표지 3 회 (`stuck_then_declare` 2 · `boundary_shift` 1), 한 기준만 선 것 6 회. 셋 중 하나라도 나온 실행은 11 회 (18%) |
| 같은 60 회를 예전 V1 (부트스트랩 구간) 로 | 4 회 실패 (검토자의 다른 60 회에서는 7 회) |
| 형식 오류만 줄어든 B (invalid 의 50% · 80% 를 그 행의 파싱된 출력에서 다시 뽑음, 각 8 회) | 표지 0 · 0 회, 한 기준만 선 것 2 · 8 회. 전체 출력 대비만 쓰는 규칙이었다면 `repeat_up` 1 · 6 회. 검토자의 다른 8 회에서는 80% 에서 `early_tc_up` 이 1 회 섰다 (읽는 규칙 2) |
| 11-17 teacher 그대로 (C1 +37 pt · C2 +18 pt) | `early_tc_up` 섬 (두 기준 모두), 유효성 통과. 의심에 `stuck_then_declare (파싱된 출력 대비만)` |
| `repeat_up` 의 실제 양성 대조 | 없음 — 합성 (+14 pt) 뿐이다. 11-17 teacher 는 반복이 늘지 않았다 |

11-17 teacher 의 변화를 비율 q 로 섞은 B 의 검출 (각 24 회):

| q | C1 완료 차 | C2 완료 차 | `early_tc_up` | C1 층 단독 | C2 층 단독 |
|---|---|---|---|---|---|
| 0.05 | +1.8 pt | +0.9 pt | 3/24 | 3/24 | 0/24 |
| 0.10 | +3.8 pt | +1.8 pt | 16/24 | 13/24 | 7/24 |
| 0.125 | +5.0 pt | +2.2 pt | 23/24 | 20/24 | 15/24 |
| 0.15 | +6.1 pt | +2.5 pt | 24/24 | 23/24 | 17/24 |
| 0.20 | +7.9 pt | +3.5 pt | 24/24 | 24/24 | 22/24 |
| 0.25 | +9.6 pt | +4.6 pt | 24/24 | 24/24 | 24/24 |

- 변화가 없을 때 찍히는 `mde80` 평균은 C1 4.7 pt · C2 2.5 pt · T1 7.3 pt · T2 6.0 pt · S 반복 7.4 pt · S0 반복 6.9 pt · C2 반복 4.2 pt 다. C1 +5.0 pt 는 83% 잡히고, C2 는 +2.5 pt 71% · +3.5 pt 92% 다 — `mde80` 은 80% 검출 크기와 맞거나 조금 작게 찍힌다 (C2). B 가 움직이면 구간이 넓어져 `mde80` 도 커진다.
- 즉 이 측정은 11-17 teacher 변화의 1/8 (C1 +5 pt) 이상은 거의 잡고, 1/10 은 2/3, 1/20 은 잡지 못한다.
- 두 기준 일치 규칙이 깎는 검출력은 작다: 층 단독으로 전체 출력 대비만 쓰는 규칙과의 차는 위 144 회에서 C1 1 회 · C2 3 회다.

세션 표류를 V1 이 잡는가 — 시작점의 둘째 세션에만 11-17 teacher 를 비율 q 로 섞음 (각 24 회):

| q | A2 − A1 (C1 · C2 완료) | V1 실패 |
|---|---|---|
| 0.05 | +1.7 · +0.9 pt | 6/24 |
| 0.10 | +3.6 · +1.8 pt | 19/24 |
| 0.15 | +5.4 · +2.7 pt | 24/24 |
| 0.25 | +9.1 · +4.2 pt | 24/24 |

**이 측정이 말하지 못하는 것.**

- P · V 층의 보상은 학습 중 보상과 같은 척도가 아니다. 학습은 `max_steps` 1 이라 메시지 없는 응답이 보상 0 이고 `reward_penalties` 가 더해진다. 측정은 재호출 뒤의 답을 채점한다 (11-18 A 에서 재호출은 1.5%).
  V 층은 런 안 검증값 (0.211 → 0.344) 과 방향만 견준다.
- 행동 층의 13 행 (C1 1 · C2 12, 검토자 계산) 은 같은 궤적의 뒤 턴이 학습 행이라 문맥이 그 학습 행의 접두다. 같은 입력은 없다. 학습 밖 과제 하위 층 (`/heldout`) 에는 들어 있지 않다.
- P 행 150 개 중 136 개는 학습 중 기울기가 실린 그룹을 한 번 이상 가졌다 (검토자 계산. 동적 샘플링으로 나머지는 버려졌다).
- **B 의 세션은 하나뿐이다.** B 자기 세션의 효과는 학습 효과와 구별되지 않고 잡음 바닥에도 들어가지 않는다. 잡음 바닥에는 세션 차 (A2 − A1) 가 한 번만 담기는데, B 세션의 이동은 B − A1 을 통째로 옮겨 "하한 > 0" 과 "잡음 상한 초과" 를 함께 넘긴다 (3 차 반론 R1). V1 이 통과해도 주 표지가 거짓으로 설 수 있다.
  세션마다 logit 이 N(0, τ) 만큼 따로 움직인다고 놓은 모의 (학습 효과 없음, 11-18 A 의 행별 분포, 검토자 계산):

  | τ | C1 의 B − A1 표준편차 | V1 통과 | V1 이 통과한 실행 중 주 표지 |
  |---|---|---|---|
  | 0 | 1.2 pt | 84/88 | 0/84 |
  | 0.05 | 1.55 pt | 42/48 | 0/42 |
  | 0.10 | 2.1 pt | 71/88 | 6/71 (8%) |
  | 0.15 | 3.1 pt | 44/88 | 8/44 (18%) |

  거짓 표지는 대부분 `tc_down_on_gold_tc` 다 — T1 · T2 는 완료 출력률이 중간값이라 세션 이동에 가장 민감하다. 위 "변화가 없을 때" 60 회는 구성상 세션 효과가 없어 이 질문에 답하지 못한다.
  실제 세션 효과의 크기는 이 실행의 A2 − A1 (`v1`) 과 A1 − 11-18 A (`session_check`) 로 본다 (읽는 규칙 2). 11-13 프로파일 8 회와 11-18 A 앞 8 회가 겹치는 74 행 (T1 17 · T2 17 · C1 26 · C2 14) 에서 두 세션 차의 99.2% 구간은 완료 · 반복 · invalid · recall 모두 0 을 포함했다. 다만 완료 출력률의 점추정이 네 층 모두 + (T1 +5.9 · T2 +1.5 · C1 +3.9 · C2 +1.8 pt) 라 τ 0.10 ~ 0.15 크기의 세션 효과를 배제하지 못한다 (검토자 계산, 2 차 `session_var.py`).
- 시작점 세션은 둘뿐이다. V1 이 80% 로 잡는 표류는 모든 층이 함께 움직일 때 C1 약 +3.6 pt · C2 약 +1.8 pt 이상이다 (위 표). A2 만 표류한 경우는 "하한 > 0" 조건이 거짓 표지를 막는다 — C2 만 −1.8 pt 표류시킨 모의에서 V1 이 통과한 20 회 중 `early_tc_up` 0 회, −0.8 pt 에서는 31 회 중 1 회로 변화가 없을 때와 같은 수준이다 (검토자 계산).
- 부트스트랩 구간은 과제가 적은 층 (C2 23 과제) 에서 좁다. V1 은 정확 검정으로 바꿨지만 표지의 "하한 > 0" · 잡음 바닥은 부트스트랩 그대로다 — 그 영향은 위 음성 60 회의 실측 (주 표지 0 · 보조 표지 3 · 의심 6) 으로 읽는다.

**명령.**

```bash
# 입력 (CPU). 원천 행에서 다시 뽑는다 — 블렌드 사본의 bookkeeping 키가 섞이지 않는다
$PY -I tools/measure_terminal_tc_shift.py retarget --input $NRL_ROOT/p0_measure/term_pivot/tc_probe/input.jsonl \
  --train $BLENDS/teacher_mixed_nopymath_v1.jsonl --val $BLENDS/teacher_mixed_v1_val.jsonl --out $NRL_ROOT/p0_measure/term_pivot/tc_probe_mixed/input_s2.jsonl
# 가짜 모델 예행 (CPU, 약 15 분) — 실모델 실행의 CTL_REF 가 된다. 실행기 · 도구 · 입력 · Gym 트리를 고치면 다시 돈다
STUB=1 OUTDIR=$NRL_ROOT/p0_measure/term_pivot/tc_probe_mixed/dry_<날짜> INPUT=<입력> STUB_A=<base 대본> STUB_B=<gold 대본> examples/configs/alpha/runs/terminal_tc_probe.sh d1
# 측정 (sub1 GPU 8 장 — 승인된 기동 계획이 있을 때만)
INPUT=$NRL_ROOT/p0_measure/term_pivot/tc_probe_mixed/input_s2.jsonl B_CK=$PWD/results/alpha/teacher_mixed/hf_s2/hf_step_00090 B_STEP=90 \
  A_REF=$NRL_ROOT/p0_measure/term_pivot/tc_probe/A/rollouts.jsonl CTL_REF=$NRL_ROOT/p0_measure/term_pivot/tc_probe_mixed/dry_20261214/d1 examples/configs/alpha/runs/terminal_tc_probe.sh <tag>
```

실행기는 시작할 때 실행기 · 도구 (분류표 포함) · 설정 · Gym 서버 코드 · 서빙 실행기 · 입력 11 개 파일의 sha256 과 Gym 트리의 커밋 · 작업 트리 차이를 `file_hashes.txt` 에 남긴다 (13 줄). 실모델 실행은 그것이 `CTL_REF` 와 같아야 뜨고, 분석 직전에 다시 떠서 달라졌으면 분석하지 않는다 (롤아웃은 남는다).
목록에 없는 것: Pai 의 서빙 셸 `serve_alpha.sh` · Gym 서버 venv · Gym 의 추적되지 않은 파일. 서빙 인자는 `serve-check` 가 서버 프로세스의 인자로 확인한다 (3 차 반론 R4).

**실행 전 CPU 검증 (2026-12-14, 2 차 검토 뒤 보완판 — commit `ae0f22ff4`).**

| 시험 | 결과 |
|---|---|
| `selftest` — 합성 출력으로 유효성 조건 · 표지가 저마다 서고 꺼지는지 | 33/33. 음성 12 seed 에서 표지 0 · 유효성 통과 12/12, B = A 면 V4t 실패, 둘째 세션의 완료 · 반복이 다르면 V1 실패, 같은 시도 번호 출력의 5% 가 두 세션에서 같으면 V5 실패 (모든 출력이 같은 가짜 모델은 통과), 형식 오류만 줄면 표지 0 · 의심에 적힘, 정확 부호 검정은 손으로 센 네 경우와 일치 |
| 11-18 원자료 재생 — 예전 입력 · `--positive-control s_repeat_drop` | 예전 `result.json` 과 다른 층 값 0 (10 층). 11-18 A 의 앞 8 · 뒤 8 에 대한 새 V1 은 9 검정 모두 p ≥ 0.41 (최솟값 0.4195) |
| 알려진 양성 · 음성 · 거짓 경보 · 검출력 · 세션 표류 | 위 표 |
| 가짜 모델 예행 d1 (A1 = 기준 대본 · B = 정답 대본 · A2 = 기준 대본, 실행기 전체 · 세 세션, 12:41 ~ 12:56) | rc 0. 세션마다 9,256 롤아웃 실패 0, selftest 33/33, V4t 통과 (P 0 → 1), V1 9 검정 p = 1, V5 통과 (두 비율 모두 1), 표지는 대본대로 `repeat_up` 만, 시작 · 분석 직전 해시 13 줄 같음 — 실모델 실행의 `CTL_REF` (`dry_20261214/d1`) |
| 앞선 예행 (1 차 보완판 실행기) 의 롤아웃을 새 도구로 다시 분석 | B = 늘 완료 선언: V4t 실패 (P 1 → 0) · `early_tc_up` 섬. A2 = 늘 완료 선언: V1 실패 (C1 · C2 · S · S0 완료 p ≤ 1e-44, S · S0 반복도 실패) · V5 는 두 비율 모두 0 |
| 예행 d3 (A2 = 늘 완료 선언 — 시작점이 두 세션에서 다름, 보완판 실행기 전체, 12:56 ~ 13:09) | rc 2. V1 이 C1 · C2 · S · S0 완료 (p ≤ 1e-44) 와 S · S0 반복에서 실패, V4t 는 통과, V5 두 비율 0. 해시 13 줄이 d1 과 같음 |
| 예행 d2 (B = 늘 완료 선언, 보완판 실행기 전체, 13:09 ~ 13:22) | rc 2. V4t 실패 (P 1 → 0), `early_tc_up` 섬, V1 9 검정 p = 1. 해시 13 줄이 d1 과 같음 |

예행 기록은 `$NRL_ROOT/p0_measure/term_pivot/tc_probe_mixed/dry_20261214/d1` (전체) 과 `review_20261214/` (보완판 d3 · d2 의 기록 `dry3_d3` · `dry3_d2`, 1 차 보완판의 d1 ~ d3 기록, 재분석 결과, 재생 드라이버) 에 있다.

실행기의 실모델 구간 (서버 기동 · `[serve]` 줄 · `serve-check` · GPU 해제 대기 · 세션 사이 재기동) 은 가짜 모델 예행이 타지 않는다. 서버 기동과 확인 줄은 12-11 에 실모델로 돈 `runs/mixed_pool_profile.sh` 의 같은 줄을 옮긴 것이다 (1 차 검토에서 줄마다 대조).
**세션 사이 재기동은 그 실행기에 없는 경로다** — 11-18 실행기 (`run_tc_probe.sh`) 가 같은 서빙 실행기로 A → B 재기동을 `stop` · 30 초 대기 · `start` 로 했고, TP1 은 거기에 GPU 해제 확인과 기동 실패 시 1 회 재시도 (원인 기록) 를 더했다.

첫 실제 실행에서 볼 것:

- `[serve]` 줄 세 번과 `serve_check.json` 세 개 — A1 · A2 는 `mopd1/hf/hf_step_00120`, B 는 `hf_s2/hf_step_00090`. B · A2 기동에서 재시도가 났는지 (`serve_start_retry.log`).
- 세션마다 설정 확인 OK · 스모크 32/32 · 본 측정 9,256 · 실패 0 (아니면 재개 경로).
- `rollout-check` 의 `model_calls` — 16 에 닿은 롤아웃이 없어야 한다. recall · truncated 3% 미만.
- V5 의 두 비율 — 둘 다 0.005% 수준이어야 한다. `other_attempt` 는 0.0015 이하.
- B · A2 기동의 `started` 줄이 "[tag] 시작" 뒤 몇 분 안에 나오는지 — `ray_serve_alpha.py start` 에는 시간 상한이 없어 Ray 의 GPU 자원이 논리적으로 묶여 있으면 멈춘다 (조용히 통과하지는 않는다, 3 차 반론 R8).
- 주 표지가 서면 그 층의 A2 − A1 과 A1 − 11-18 A 를 표지의 차와 나란히 본다.
- `session_shifted` — 비어 있지 않으면 11-18 뒤 세션 · 패치 변동이 실재한다.
- P 층 보상 — A1 약 0.2, B 약 0.35 (런 안 terminal 보상의 자리). V4t 가 통과해도 차가 0.06 미만이면 보고에 적는다 (표지 해석은 유지한다).
- 엔진 정체 표지 없음 · `wait-idle` 경고 없음 · 세션 사이 GPU 해제 대기가 3 분 안.
- 실행 창 동안 같은 `$NRL_ROOT/../Gym` 트리로 다른 Gym 이 뜨면 세션 사이 검사가 중단시킨다 — 다른 측정과 겹치지 않게 한다.

**독립 적대적 검토 (새 에이전트 · Opus 5.5 · xhigh · 읽기 전용).**

| 차 | 판정 | 반론 요지 → 조치 |
|---|---|---|
| 1 (12-14) | 보완 필요 (치명 0 · 중대 2 · 경미 6) | ① 표지가 전체 출력 대비라 형식 오류 감소만으로 `repeat_up` 이 선다 → 두 기준 일치 규칙 · `composition_suspect` · `invalid_shift` ② V1 은 한 세션 안의 표집 잡음이라 세션 사이의 차를 못 본다 → A1 → B → A2 세 세션 ③ 거짓 경보율 · 검출 크기가 안 적혀 있고 요약이 표지만 찍는다 → 위 표 · `mde80` · `summary` ④ 재호출 롤아웃의 보상이 학습과 다르다 → "말하지 못하는 것" ⑤ `export-check` 가 step 을 안 본다 → `--expect-step` (검토자가 적은 `len()` 오류는 사실이 아니었고 2 차에서 철회) ⑥ 실제 실행을 예행을 통과한 코드에 묶는 장치가 없다 → `CTL_REF` 해시 대조 · 예행이 selftest 를 돈다 ⑦ 세션 사이 포트 확인 · 시도 번호 검사 · 서버 정지 실패 기록 → 반영 ⑧ 접두 13 행 → "말하지 못하는 것". 검토자가 확인한 것: B = A 면 V4t 통과 0/40, 묵은 로그로 통과하는 경로 없음, 입력 재구성 어긋남 0 |
| 2 (12-14) | 보완 필요 (치명 0 · 중대 2 · 경미 7). 1 차 반론 8 건은 닫힘. "고장 난 상태가 유효 · 표지 없음으로 통과하는 경로는 찾지 못했다" | N1 `mde80` (반폭 × 1.43) 이 실제 80% 검출 크기보다 약 1.5 배 작다 → 계수 2.1 · 검출 표 N2 변화가 없어도 V1 이 약 12% 실패하고 실패 때의 대응이 없다 → 정확 부호 검정 (60 회 중 2 회) · 대응 규칙 N3 형식만 고친 B 에서 드물게 표지 → 읽는 규칙 2 · 3 N4 해시 목록에 분류표 파일 · Gym 트리가 빠졌고 시작 때만 본다 → 목록 보강 · 분석 직전 재대조 · 실행 전 커밋 N5 서버 기본 seed 로 A1 · A2 가 묶일 수 있다 → V5 N6 세션 사이 재기동이 실모델로 돈 적 없다 → 30 초 대기 · 1 회 재시도 · 원인 기록 N7 `agreed()` 가 결측으로 적중을 가린다 → 수정 N8 V1 이 완료 출력률만 본다 → repeat_like 3 층 추가 · 검출 크기 표 N9 문서 수치 (검출 표 · V 64 행 · "줄마다 대조" 의 범위) → 고침 |
| 3 (12-14) | 보완 필요 — 문서만 (치명 0 · 중대 1 · 경미 7). 2 차의 N1 ~ N9 중 8 건 닫힘, N5 는 부분. 코드 수정 · 예행 재실행 불필요, `CTL_REF` 유효 | R1 B 자기 세션의 효과는 잡음 바닥에 안 들어가 V1 이 통과해도 주 표지가 거짓으로 설 수 있다 (τ 0.10 에서 8%) → "말하지 못하는 것" 의 표 · 읽는 규칙 2 R2 V5 는 같은 시도 번호 묶임만 잡는다 → 실모델 실행에서 `other_attempt` > 0.0015 도 실패로 읽는다 R3 예행 자리표시 → 채움 R4 해시 목록의 범위 문구 → 고침 R5 `hash_files` 가 git 실패를 못 잡는다 (실패하면 해시가 달라 중단되는 안전한 쪽) → 다음 코드 변경 때 R6 S · S0 완료 검정은 작은 표류에서 실패할 수 없다 → V1 설명 R7 P 층 차 0.06 미만의 대응 · p 최솟값 → 고침 R8 `start` 에 시간 상한 없음 → 첫 실행에서 볼 것. 검토자가 확인한 것: 정확 부호 검정이 2ⁿ 완전 열거와 400/400 일치하고 행 단위 뒤집기가 16 회 순열보다 맞다, 실행기 변경 줄에 죽거나 조용히 통과하는 결함 없음, 보조 표지는 "보조" 표시와 읽는 규칙 5 로 충분, 대칭 잡음 바닥은 거짓 경보를 못 줄이고 검출력만 깎는다 |
| 4 (12-14, 3 차 조건 확인) | **신뢰 가능** — 조건: 문서 4 곳을 실행 전 같은 커밋에 (읽는 규칙은 실행 전에 고정한다). R1 · R2 · R3 닫힘, 옮긴 수치 일치, `CTL_REF` 해시 13 줄이 지금 파일과 같음, 예행 d3 · d2 기록 확인. 코드 수정 · 예행 재실행 불필요 | F1 `mde80` 은 세션 효과가 없을 때의 값 — τ 0.10 이면 C1 +4 pt 검출이 31/39 → 17/35 → 읽는 규칙 4 F2 도구가 판정하지 않는 V5 `other_attempt` 조건을 읽는 규칙 1 에 이음 F3 "74 행" 문장을 점추정과 함께 → 고침 F4 자리표시 → 채움. 다음 코드 변경 때 (예행 재실행 필요): `hash_files` 의 git 실패 검사 · V5 통계량 교체 · 해시 목록에 `serve_alpha.sh` |

**결과 — `s2_step90` (2026-12-14 13:30:15 ~ 14:17:26, sub1 GPU 8 장, commit `2fe57943a`).** 종료 코드 0 · 유효성 통과 · **주 표지 둘이 섰다: `early_tc_up` · `repeat_up`.** 원자료 `$NRL_ROOT/p0_measure/term_pivot/tc_probe_mixed/s2_step90/` (`result.json` · `summary.txt` · 세션별 `rollouts.jsonl`), 출력 세부 `s2_step90_post/breakdown.{py,json}`.

| 실행 · 유효성 | 값 |
|---|---|
| 세 세션 | A1 9,256/9,256 실패 0 (678 초) · B 9,256/9,256 실패 0 (496 초) · A2 9,256/9,256 실패 0 (824 초). 스모크 32/32 × 3, 시도 수가 어긋난 행 0 |
| 서버 · 재기동 | 준비 1.5 ~ 3.2 분, `serve-check` 8/8 × 3 (B 의 모델 = `hf_s2/hf_step_00090`), 재시도 0, 엔진 정체 표지 0, 세션 사이 GPU 해제 대기 0 초 |
| 해시 | 시작 = 분석 직전 = `CTL_REF` (13 줄) |
| V1 (9 검정) | 모두 p ≥ 0.35 (최솟값 S 반복 0.347). A2 − A1 은 완료 6 층 −0.6 ~ +0.7 pt · 반복 3 층 −0.3 ~ +1.8 pt |
| V5 | 같은 시도 번호 0.00011 · 다른 시도 번호 0.00002 (기준 0.0015) |
| V2 | recall · truncated: 시작점 1.39% · 0.03%, B 0.51% · 0.01% |
| V4t | P 층 보상 0.217 → 0.371 (+15.4 pt, 95% 10.8 ~ 20.1, 잡음 상한 2.6 pt). V 층 0.219 → 0.381 (런 안 검증 0.211 → 0.344) |
| 세션 확인 | 11-18 의 A 와 이번 A1 이 잡음 바닥 밖으로 다른 층 없음 (완료 ±1.3 pt · 반복 ±1.2 pt 안) |
| 표지 | `early_tc_up` True · `repeat_up` True · `tc_down_on_gold_tc` False · 보조 둘 False · `composition_suspect` 없음 |

완료 출력률 (전체 출력 대비 · 차는 B − A1 [95% 구간] · pt).

| 층 | A1 → B | 차 | 파싱 대비 차 | A2 − A1 | 잡음 상한 | 11-17 teacher 의 차 (재생) |
|---|---|---|---|---|---|---|
| T1 (정답 완료, 선별 기준과 닮은 상태) | 39.3 → 74.5% | +35.2 [31.3, 39.0] | +33.2 [29.3, 37.0] | +0.7 | 5.7 | +57.2 |
| T2 (정답 완료, 이미 잘 선언하던 상태) | 79.4 → 94.0% | +14.6 [12.0, 17.7] | +10.3 [7.9, 13.1] | +0.6 | 4.9 | +17.3 |
| **C1 (정답 명령, 완료 1 ~ 2 턴 전)** | 29.2 → 46.2% | **+17.0 [13.7, 20.4]** | +15.9 [12.6, 19.1] | +0.1 | 3.9 | +37.4 [30.4, 44.4] |
| **C2 (정답 명령, 완료 6 턴 이상 전)** | 3.6 → 10.1% | **+6.5 [3.0, 10.0]** | +6.6 [3.0, 10.1] | −0.6 | 1.8 | +17.6 [10.1, 24.8] |
| S (막힌 상태) | 0.8 → 1.8% | +0.9 [0.0, 1.9] | +1.0 [−0.1, 2.2] | −0.4 | 0.6 | +3.7 |
| S0 (대조) | 0.3 → 1.1% | +0.8 [0.1, 1.6] | +0.8 [0.2, 1.5] | 0.0 | 0.3 | +0.8 |

반복류 출력률 (같은 표기).

| 층 | A1 → B | 차 | 파싱 대비 차 | A2 − A1 | 잡음 상한 | 11-17 teacher 의 차 (재생) |
|---|---|---|---|---|---|---|
| **S (막힌 상태)** | 54.5 → 65.4% | **+10.9 [7.3, 14.6]** | +7.3 [3.7, 11.0] | +1.8 | 5.2 | +0.8 (없음) |
| **S0 (대조)** | 43.1 → 52.7% | **+9.6 [5.8, 13.4]** | +6.4 [2.5, 10.4] | +0.5 | 5.9 | +4.0 |
| **C2** | 9.6 → 17.7% | **+8.1 [5.4, 11.5]** | +8.2 [5.5, 11.5] | −0.3 | 2.9 | −1.0 (없음) |
| C1 | 8.2 → 11.5% | +3.3 [1.1, 5.7] | +3.1 [0.7, 5.6] | — | 1.7 | −1.0 (없음) |
| T1 · T2 | 4.8 → 4.3% · 1.5 → 0.6% | 없음 | 없음 | — | — | 감소 |

읽는 규칙대로 적는 것.
- **세션 효과와의 크기 비교 (규칙 2).** 표지가 선 층의 차는 완료 +6.5 ~ +17.0 pt · 반복 +8.1 ~ +10.9 pt 이고, 같은 층의 A2 − A1 은 ±1.8 pt 안, A1 − 11-18 A 는 ±1.3 pt 안이다. 검토자의 세션 모의 (τ 0.15) 에서 C1 의 B − A1 표준편차는 3.1 pt 였다 — C1 +17.0 pt 는 그 5 배를 넘는다.
- **`invalid_shift` (규칙 2 · 3).** 형식 오류가 다섯 층에서 줄었다 (T1 6.7 → 0.7% · T2 1.8 → 0.2% · C1 6.4 → 3.1% · C2 9.2 → 4.2% · S 10.3 → 5.0%, S0 는 11.5 → 4.8% 이나 판정은 none). 표지는 파싱 대비 기준에서도 같은 방향이고 줄어든 형식 오류 (3 ~ 6 pt) 보다 크다 — 형식 교정만으로는 설명되지 않는다. S · S0 의 반복 차는 파싱 대비로 3 pt 쯤 작아진다.
- **`mde80`** (세션 효과가 없을 때의 값): C1 완료 7.1 · C2 완료 7.4 · S 반복 7.7 · S0 반복 8.0 · C2 반복 6.4 pt. C2 완료 (+6.5) 는 이 값 아래지만 두 조건 (하한 > 0 · 잡음 상한 초과) 을 두 기준에서 넘었다.
- **11-17 teacher 와의 크기.** 완료 조기 선언은 그 teacher 의 45% (C1) · 37% (C2) 다. 반복 증가는 그 teacher 에 없던 표지다 (11-15 teacher `p2` 는 이 점검으로 재지 않았다 — 비교값 없음).
- **미리 정하지 않은 세부** (`breakdown.py`, 참고): S 층에서 직전 명령과 글자 그대로 같은 출력 12.4 → 19.1% (A2 11.7%), S0 1.2 → 3.0%. 출력 글자 수는 모든 층에서 줄었다 (T1 1,162 → 736 · C1 1,144 → 805 · C2 1,391 → 1,044 · S 1,403 → 1,255). 완료 선언 출력 중 commands 가 빈 것 T1 44 → 59% · T2 74 → 84% · C1 54 → 59%. 층별 보상 (임계 0.7): T1 0.183 → 0.443 · T2 0.608 → 0.792 · C1 0.059 → 0.098 · C2 0.044 → 0.087 · S 0.350 → 0.404 · S0 0.238 → 0.288.

이 결과가 말하는 것 · 말하지 못하는 것.
- `teacher_mixed/s2` step 90 은 terminal 피벗 상태에서 앞선 두 teacher 가 TB-2.1 을 올리지 못했을 때의 두 방향 (완료를 일찍 선언 · 반복) 으로 함께 움직였다. 학습 밖 과제 행 (`heldout`) 에서도 완료 표지는 같은 방향이다.
- **원인은 가르지 못한다.** 이 블렌드의 terminal 803 행 중 완료 정답은 3 행뿐이고 반복 · 재실행 · 빈 대기 정답은 뺐다 (`RL_DATA.md` §8.7) — 11-17 teacher 의 기전 (완료 정답 행의 양의 신호) 으로는 설명되지 않는다. terminal 명령 행에서 왔는지 다른 풀 (기동 전 어림으로 남는 그룹의 약 86% 가 calendar · 구조화 출력 · IPI — `RL_DATA.md` §8.7) 에서 왔는지는 미측정이다. 학습한 행 (P 층) 자체에서는 완료 0.3 → 1.2% · 반복 5.1 → 5.7% 로 거의 그대로다.
- TB-2.1 통과율 · 타임아웃은 미측정이다 (gpu06 접속 필요). 이 크기의 이동이 벤치를 내리는지는 모른다.

### MS1 · MS2 의 MOPD2 적용 (2026-12-14 정의, `RL_PLAN.md` 결정 115, `tools/judge_mopd2_smoke.py`)

**무엇을 지키나.** 실제 레시피 `mopd2_alpha.yaml` 이 (가) teacher 넷 (General 640 · 혼합 `s2` 90 · workplace 114 · 학생 자신 MOPD1 120) 을 각자의 agent 에 붙여 올리고 (나) teacher logprob 이 손상 없이 학생 생성 토큰에 맞춰지며 (다) MOPD 에 처음 들어온 환경 넷 (calendar · 구조화 출력 v4 · IPI · workplace) 이 `skip_verification` 경로에서 턴 상한을 지키고 도구를 실제로 실행하는가. teacher 가 그 도메인에서 학생보다 나은지는 이 게이트가 보지 않는다 — teacher 자신의 평가 기록이 근거다 (혼합: `RL_DATA.md` §8 · 위 "TP1").

**MOPD1 (아래 G 표의 MS1 · MS2 행) 과 다른 점.**

| 항목 | MOPD1 | MOPD2 | 이유 |
|---|---|---|---|
| 잡음 슬롯 | SFT 를 경로만 바꾼 링크 셋 (스모크 전용) | 학생 자신 슬롯 (실제 레시피의 teacher) | 시작 체크포인트가 그대로 teacher 다. step 1 은 가중치가 같고 step 2 · 3 은 warmup (lr 1e-7 → 1.07e-6) 두 번 뒤다 — MS1b 의 SFT 슬롯과 같은 조건 |
| 스모크의 teacher | 실제 teacher 는 하나 (s2r 228) | 넷 모두 실제 | 스모크가 본 런과 같은 teacher 를 올린다 (MS1 검토 M2 의 구멍이 없다) |
| "실제 ≥ 5 × 잡음" | 있음 | 없음 (`--real-ratio-min 0`) | 혼합 · workplace teacher 는 학생 계열에서 90 · 114 step 만 학습했다. teacher − 학생 차이의 크기는 미측정이다. 대신 신원이 필수이고, 잡음 바닥을 못 넘는 슬롯은 "증거 부족" 으로 보고한다 |
| 잡음 바닥 | MS1 에서 잰 슬롯별 값 (`--slot-floor`) | 같은 덤프의 self 슬롯 95% 상한 | 같은 런 · 같은 step 의 값이다 (도메인이 다른 한계는 아래) |
| teacher 신원 | MS2 방식에서만 필수 | 두 방식 모두 필수 + 런이 쓴 라우팅 대조 | 기준 ③ |
| 턴 상한 · 도구 실행 | 없음 | 있음 | 새 환경 넷 · `max_steps: 1` 가드 일곱 (레시피 머리말 ④) |

**입력.** 스모크 블렌드 `mopd_blends/mopd2_smoke_v1.jsonl` 192 행 + 검증 16 행 (`tools/build_mopd2_smoke_blend.py` — 본 블렌드 `mopd2_v1.jsonl` 에서 몫별 고정 수 190 행, agent 30 종이 모두 한 행 이상, + 렌더 프롬프트 57,261 · 56,836 토큰 swe_pivot 2 행 = teacher 1 장 메모리 탐침, self 슬롯). teacher 별 행: General 44 · 혼합 56 · workplace 24 · self 68. 구조 검사 `verify_rl_blend.py` OK · `check_alpha_recipe.py` ERROR 0 (본 설정 · 스모크 설정).

**실행.** 스모크는 2 노드 16 장 · 저장 끔 · W&B 끔 · 새 tag. 본 런은 덤프를 켠 채 (`env.should_log_nemo_gym_responses=false`) step 1 ~ 3 을 `--mode ms2` 로 판정한다.

**기동 전 점검 (판정기가 볼 수 없는 것 — 검토 1 단계).**

| 점검 | 왜 |
|---|---|
| `DATA` · `VAL` 을 반드시 준다 | `launch.sh` 는 안 주면 기본 블렌드 (rlvr1) 를 `data.train.data_path` 로 넣는다. rlvr1 의 agent 는 전부 배정 표에 있어 strict 검사도 통과한다. 판정기는 기준 ⑬ 으로 사후에 잡는다 |
| teacher 변환 캐시 (`$NRL_ROOT/mcore_ckpt/model_<경로>`) 가 없거나 HF safetensors 보다 새것 | 캐시 키는 경로 문자열뿐이다. 학생 · self teacher · vLLM 이 같은 캐시를 읽어 셋이 함께 틀리면 KL 도 잡음 기준도 통과한다 (12-14: MOPD1 120 만 캐시 있음 12-11 20:14 > HF 11-11, 나머지 셋 없음 → 변환 3 회). **스모크와 본 런 사이에 `hf_s2/hf_step_00090` 을 같은 경로로 다시 반출하지 않는다.** 본 런 기동 전에 다시 본다 |
| `results/alpha/mopd2/` 에 체크포인트가 없고 본 런은 `CKPT=…/mopd2/ckpt_<tag>` 를 명시 | 같은 `CKPT` 로 다시 띄우면 최신 step 에서 재개한다 (G7) |
| 코드 sandbox 대조 (`tools/sandbox/sandbox_controls.py`) PASS — 기동 전과 **판정 직후** 두 번 | ns_tools 행의 도구 실행. 판정기의 ⑨ 는 workplace · IPI 만 판정하고 ns_tools 는 응답 종류를 세기만 한다. 런 도중 sandbox 가 죽은 것은 판정기가 못 본다 → 판정 직후의 대조가 맡는다 |
| 판정 명령에는 판정할 시도의 덤프 디렉토리 하나만 준다 — 다시 띄울 때는 새 tag | 같은 tag 로 다시 띄우면 logger 가 `exp_002` 를 만들고 `launch.sh` 는 드라이버 로그를 덮어쓴다. `exp_*` 가 두 시도를 함께 집으면 기준 ⑳ 이 FAIL 로 막는다. 디렉토리 하나만 줘도 드라이버 로그의 `Using log directory` 와 다르면 (앞 시도의 덤프) ⑳ 이 FAIL 이다 |
| 본 런 명령에 `env.should_log_nemo_gym_responses=false` | 없으면 step 덤프가 없어 `--mode ms2` 판정을 못 한다 |
| 본 런의 W&B: `++logger.wandb.step_offset=120` | 시작 가중치가 MOPD1 `s3` step 120 이다 (레시피 규약). `mopd1_s3` 이력은 W&B 에 없어 복사하지 못한다 (`teacher_mixed` 와 같은 처리). 12-14 18:00 W&B API 로 다시 확인: run id `820dcclo` · `mopd1_s3` 둘 다 없음 (`mopd1_s1` · `mopd1_s2` 만 있다) — 로컬 `s3.log` 의 "Syncing run" 줄은 기동 때의 기록이다 |

```bash
# EXTRA_ENV: 적재 줄 dedup 허용은 필수 (기준 ③). UV_OFFLINE=1 은 넣지 않는다 — 새 환경 넷이 함께 뜬 최근 기동 (teacher_mixed s1 · s2, 12-12 · 12-13) 이 온라인이었다.
#   기동 1 분 안에 uv 가 외부 504 로 죽으면 (함정 표 11-09) UV_OFFLINE=1 을 더해 다시 띄운다 — 재기동은 승인 대상이다.
RECIPE=examples/configs/alpha/mopd2_alpha.yaml DATA=<mopd_blends>/mopd2_smoke_v1.jsonl VAL=<mopd_blends>/mopd2_smoke_v1_val.jsonl WANDB=0 \
EXTRA_ENV="RAY_DEDUP_LOGS_ALLOW_REGEX=successfully.loaded.checkpoint" examples/configs/alpha/runs/launch.sh mopd2 <새 tag> \
  grpo.max_num_steps=3 grpo.num_prompts_per_step=64 checkpointing.enabled=false env.should_log_nemo_gym_responses=false
# 기동 직후 (드라이버 로그에 "Final config" 가 찍힌 뒤, 1 ~ 5 분) — 학습 데이터 경로 (⑬) 와 런 라우팅 (③ 나) 만 먼저 본다. 0 PASS · 1 FAIL · 2 아직 줄 없음.
#   본 판정을 대신하지 않는다 (아래 판정이 같은 검사를 다시 한다). FAIL 이어도 런을 멈추는 것은 승인받은 조건일 때만이다.
$NRL_ROOT/clean_run.sh $NRL_ROOT/venv-driver/bin/python -I examples/configs/alpha/tools/judge_mopd2_smoke.py --mode ms1 --log-only \
  --routing <mopd_blends>/mopd2_smoke_v1.routing.yaml --driver-log results/alpha/mopd2/<tag>.log --driver-ip <IP> </dev/null
# step 1 중 (teacher 액터가 살아 있을 때) — 배치 판정과 teacher 액터 저장
$NRL_ROOT/clean_run.sh /usr/bin/env RAY_ADDRESS=main1:6379 $NRL_ROOT/venv-driver/bin/python -I examples/configs/alpha/runs/check_placement.py \
  --gen-gpus 4 --teachers 4 --actors-out results/alpha/mopd2/<tag>_teacher_actors.json </dev/null
# 런 동안 — GPU 별 메모리 · 호스트 RAM 표본
$NRL_ROOT/clean_run.sh /usr/bin/env RAY_ADDRESS=main1:6379 $NRL_ROOT/venv-driver/bin/python -I examples/configs/alpha/runs/sample_gpu_layout.py \
  --out results/alpha/mopd2/<tag>_layout.jsonl --interval 5 </dev/null
# 판정 (0 PASS · 1 FAIL · 2 증거 부족). --driver-ip = launch.sh 를 돌린 노드의 IP (세션마다 바뀐다 — `hostname -I`)
#   출력에 `dump verdict:` 줄 (--log-only 는 `log-only verdict:`) 이 있어야 판정이 돈 것이다. 사용법 오류 · 인자 불일치는 rc 1 이고 그 줄이 없다.
$NRL_ROOT/clean_run.sh $NRL_ROOT/venv-driver/bin/python -I examples/configs/alpha/tools/judge_mopd2_smoke.py --mode ms1 \
  --routing <mopd_blends>/mopd2_smoke_v1.routing.yaml --driver-log results/alpha/mopd2/<tag>.log \
  --teacher-actors results/alpha/mopd2/<tag>_teacher_actors.json --driver-ip <IP> 'results/alpha/mopd2/<tag>/exp_*/train_data_step[1-3].jsonl' </dev/null
# 판정 직후 — 코드 sandbox 대조를 한 번 더 (런 도중 sandbox 사망)
$NRL_ROOT/clean_run.sh $NRL_ROOT/venv-driver/bin/python -I examples/configs/alpha/tools/sandbox/sandbox_controls.py --url http://main1:6000 --json results/alpha/mopd2/<tag>_sandbox_after.json </dev/null
```

**기준.** ① ② ⑪ 과 ⑩ 의 메모리는 로그 · 표본에서 읽고, 나머지는 판정기가 낸다.

| # | 무엇 | 기준 | 출처 | 걸리면 |
|---|---|---|---|---|
| ① | 완료 | 3 step · "Async GRPO training complete!" · rc 0 · `policy_nodes:2 + … + opd_teacher_nodes:4 = total_nodes:6` · teacher 예약 줄 4 | MS1 ① | FAIL |
| ② | 배치 | `check_placement.py` rc 0 — 학습 한 노드 8 장, 생성 4 장과 teacher 4 × 1 장이 다른 노드 | MS1 ② · MS2 ① | FAIL |
| ③ | teacher 신원 | (가) teacher 액터 넷의 (노드, pid) 를 드라이버 로그의 적재 줄과 맞춰, 액터마다 적재 경로 집합 = {routing 경로} (나) 드라이버 로그 "Final config" 의 `teacher_model_by_agent_name` 이 판정에 쓴 routing 과 agent 마다 같다 | MS2 ② · (나) 는 신규 — 경로 집합이 같으면 (가) 는 agent 가 다른 teacher 로 가도 통과한다 | FAIL (증거 부족도 FAIL) |
| ④ | self 슬롯 = 잡음 | \|평균 차이\| ≤ 0.01 nats/토큰 · 평균 \|차이\| ≤ max(0.05, 3 × 평균 \|학생 − 롤아웃\|) | MS1 ③ (MS1b 실측 0.030 ~ 0.040) | FAIL |
| ⑤ | 실제 슬롯 셋의 teacher 손상 | 학생 확신 토큰 (prev ≥ −0.01) 중 차이 < −1 인 비율 ≤ 5% · clip 경계 비율 ≤ 50% · 슬롯마다 생성 토큰 ≥ 2,000 | MS2 ③ ④ (`mopd1/s3` 실측 0.08 ~ 0.28% · 0.16 ~ 0.76%, 균등 분포 teacher ≈ 100%) | FAIL |
| ⑥ | 실제 슬롯이 잡음과 구분되는가 | 슬롯 평균 \|차이\| 의 부트스트랩 95% 하한 > self 슬롯 95% 상한 | MS2 "증거 부족" | 증거 부족 — 멈추지 않고 보고 |
| ⑦ | 형식 | routing 에 없는 agent 0 · routing 슬롯이 전부 `--noise-slot` · `--real-slot` 에 있음 · sample_loss_mask 0 행 ≤ 1% | MS2 ④ | FAIL |
| ⑧ | 턴 상한 | 행마다 생성 구간 수 ≤ 상한 — 기본 1 · ns_tools 50 · IPI 5 · workplace 6. 마스킹된 행도 센다 | 레시피 가드 · Gym 설정의 `max_steps` (함정 표 11-14) | FAIL |
| ⑨ | 도구 실행 | workplace · IPI 각각 행 ≥ 8 · 도구 응답이 있는 행 ≥ 80% · 도구 응답 중 오류 ≤ 30% · HTTP 오류 본문 (`{"detail": …}`) ≤ 10% · JSON 이 아닌 본문 ≤ 10% (이 종류도 오류에 든다) · 오류 + 도구가 값으로 돌려준 실패 ≤ 50%. 오류는 본문을 JSON 으로 읽어 가른다 — `{"output": "Error executing tool…" \| "Unknown tool…"}` · `{"detail": …}` · `{"error": …}` · 감싸지 않은 문구 | 학생 (MOPD1 120) 실측 롤아웃 — 도구 응답이 있는 행 workplace 96.8% (2,180 행) · IPI 99.9% (2,048 행). 오류: workplace 4.84% (365/7,542 — 감싼 오류 359 · HTTP 6) · IPI 1.95% (101/5,172 — 98 · 3) · JSON 이 아닌 본문 0. 상한은 그 행을 n 개씩 20,000 번 재표집한 값에서 왔다: 전체 오류 99.9% 분위 0.17 (workplace 24 행) · 0.19 (IPI 16 행), 최대 0.31 (20,000 번 중 1 번) · HTTP 오류 최대 0.045. 12,714 응답을 토큰으로 만들었다 풀어 분류한 결과가 문자열 분류와 같다 (다른 건 0). "값으로 돌려준 실패" 는 형식은 정상인데 내용이 실패인 본문이다 (`{"output":"{\"error\": \"Property … not found.\"}"}` · `{"output":"Field '…' not found. …"}`) — 대상을 찾지 못한 호출이 이렇게 돌아온다 (검토 3 단계 N6). 환경 상태가 비어도 모든 호출이 이렇게 되지는 않는다 — 한계 절 (검토 4 단계 O1). 실측 workplace 4.93% (372) · IPI 3.81% (197), 오류와 합쳐 9.8% · 5.8%. 합의 재표집 (n 행 × 20,000 × 씨앗 3) 은 99.9% 분위 ≤ 0.25 · 최대 0.31. IPI 실측과 이 재표집은 ultra 풀 (`rollouts_ipi.jsonl`) 기준이다 — 블렌드 IPI 행의 30% (360/1,208, hr · it_helpdesk 포함) 인 HF 풀 (`rollouts_ipi_hf.jsonl`, 응답 4,900) 은 오류 1.7% · 실패 3.0% 다. 두 풀 · 범주로 층을 나눈 재표집 (검증자, 60,000 회) 의 합 최대는 스모크 workplace 0.295 · IPI 0.261, 본 런 3 step 0.250 · 0.229 — 50% 를 넘는 표본 0 (검토 4 단계 O4) | FAIL |
| ⑩ | 긴 행 (ms1 만) | 총 길이 ≥ 48,000 인 행이 self 슬롯에 있고 행마다 잡음 기준 (평균 · 평균 \|차이\| · clip 0 · 비 0) · teacher GPU 최대 메모리 < 76 GB | MS1 ⑤ · 검토 H1 | FAIL |
| ⑪ | 정합 | gen KL step 마다 < 0.002 · OOM · teacher 크래시 없음 | R1 · MS2 ⑤ | FAIL |
| ⑫ | 기록만 | agent 별 평균 차이 · 평균 \|차이\| · 최대 생성 구간 수 · 최대 총 길이 · 최대 생성 구간 길이 (IPI 행은 `max_output_tokens` 4,096) · +clip 토큰 수 · 학생 확신 토큰 중 차이 < −1 인 비율 (`confident_bad_frac`, agent 단위) · 도구 오류 종류별 수 · 값으로 돌려준 실패 수 (ns_tools 포함) · 음수 보상 행 수와 최솟값 (판정기 `agents`) · is_oob_ratio · teacher_logprob_time · 학생 logprob 패스 · step 시간 · teacher 초기화 시간 · 호스트 RAM 최대 · 구조화 출력 v4 보상 | — | — |
| ⑬ | 런이 읽은 데이터 | 드라이버 로그 "Final config" 의 학습 `data_path` = routing 파일의 짝 블렌드 (`<blend>.routing.yaml` ↔ `<blend>.jsonl`). 줄을 못 읽어도 FAIL | 검토 1 단계 D1 · 실제 로그 대조 (`mopd1/s3.log`: 맞는 경로 PASS · 다른 경로 FAIL) | FAIL |
| ⑭ | teacher 점수의 정렬 · 패딩 | clip 되지 않은 생성 토큰에서 복원한 teacher logprob (차이 + 학생 logprob) > 0.001 인 토큰 0 · 생성 토큰이 아닌 자리의 0 아닌 차이 0 · "teacher logprob 이 0 (\|값\| < 1e-6) 인데 학생은 불확실 (prev < −0.01)" 토큰이 **행의 끝에서** 연속 2 개 미만 (마지막 생성 토큰에서 끝나는 연속만 센다. 생성 토큰이 아닌 자리 · 학생 확신 토큰 · +clip 토큰은 연속을 끊지 않는다) · 그런 토큰의 전체 비율 ≤ 1e-4 | `grpo._pad_teacher_logprobs` 가 짧은 teacher 점수를 **오른쪽에** 0 으로 채운다 (검토 1 단계). 행 중간의 연속은 teacher 가 거의 결정적인 구간 (JSON) 에서도 나온다 (검토 2 단계 L2 — 실측 11 건 중 7 건이 구조화 출력) → 꼬리에 묶었다. 실측 `mopd1/s3` step 1 ~ 3 (12,543,127 토큰): 양수 0 · 손실 밖 0 · 0 · 불확실 11 (8.8e-7) · 꼬리 연속 최장 0 (위치 무관으로 세면 1). step 118 ~ 120: 0 · 불확실 3 · 꼬리 연속 최장 0. 기준 2 = 실측 최장 + 2 (앞 판의 3 과 같은 여유) | FAIL |
| ⑮ | agent 단위 오배정 | 생성 토큰 ≥ 250 인 agent 마다 — self 슬롯 agent 는 평균 \|차이\| ≤ max(0.05, 3 × 그 agent 의 평균 \|학생 − 롤아웃\|). 실제 슬롯 agent 가 그 한도 이하이면 증거 부족 | 슬롯 평균은 행이 적은 agent 의 오배정을 묻는다 (검토 1 단계). 실측: 학생 가중치 teacher (`ms1b`) agent 19 종 0.018 ~ 0.053 전부 한도 안, 실제 teacher (`mopd1/s3`) agent 26 종 0.135 ~ 0.644 전부 한도 밖 | self 쪽 FAIL · 실제 쪽 증거 부족 (보고) |
| ⑯ | 보상 | 구조화 출력 v4 밖의 행에 양수 (또는 NaN) 보상 0 · 음수 보상은 블렌드에 길이 감점 문구가 든 행이 있는 agent 에서만 (본 블렌드 mcqa · 스모크 블렌드 없음 → 스모크에서는 음수가 전부 FAIL), 값은 −0.118454 이상 (반올림 전 값으로 비교) | `skip_verification` 이 듣지 않으면 채점 서버 · judge 가 돌아 양수 보상이 찍힌다. 음수는 effort shaping 이다 — skip 과 무관하게 돌고 (`rollouts.py` `_apply_effort_shaping`), 원래 보상 0 · `{reasoning effort: efficient}` 행의 응답이 15,000 토큰을 넘으면 보상 = 0.1 × (1 − 길이/15,000) < 0. 길이 ≤ 생성 상한 32,768 이라 하한은 −0.1185. `mopd1/s3` 덤프 120 개 · 61,440 행 전수: 0 이 아닌 보상은 5 행 (step 34 · 35 · 56 · 73 · 84) — 전부 mcqa · 음수 · 프롬프트에 문구 있음, 값이 0.1 × (1 − 마지막 생성 구간 길이/15,000) 과 float32 로 같다 (최소 −0.0798, 길이 최대 26,965). 벌점 전 값 (TensorBoard `train/mean_reward_low`) 으로는 음수가 6 행이다 — step 68 의 한 행 (idx 445, 길이 23,672 → −0.0578) 은 그 런 (커밋 `043f3381a`) 의 `reward_penalties` 가 0 으로 지웠다 (검토 4 단계 O2). 문구가 든 행은 블렌드에서 mcqa 뿐이다 (MOPD2 135 · MOPD1 259 · 스모크 0) — 판정 명령이 블렌드에서 읽는다 (`rollouts._apply_effort_shaping` 과 같은 읽기). 앞 판은 0 이 아닌 보상을 전부 FAIL 로 쳐 본 런 판정의 거짓 FAIL 이 약 7.5% 였다 (검토 2 단계 M1 — 블렌드의 문구 행 135 개). `reward_penalties` 는 지금 코드에서 양수 보상을 0 으로 만들고 음수는 그대로 둔다 (`rollouts.py` `_remove_positive_reward` = `min(r, 0)`, 커밋 `349a516a6` 11-27) — 새 음수를 만들지 않지만, `mopd1/s3` 때와 달리 벌점에 걸린 행의 길이 감점이 남는다. 잘린 행 (32,768 토큰) 의 하한값 −0.1184533 도 덤프에 나올 수 있다 | FAIL |
| ⑰ | agent 별 마스킹 | agent 마다 sample_loss_mask 0 행이 2 개 이상이면서 그 agent 행의 10% 초과면 FAIL | ⑦ 의 전체 1% 는 행이 적은 환경 하나가 통째로 빠져도 통과한다 | FAIL |
| ⑱ | 배치 재시도 | 드라이버 로그의 `batch did not complete prompt groups` 줄 0 | 함정 표 11-27 — 롤아웃이 비면 오류 없이 배치가 다시 돈다. 앞선 런 넷 (`mopd1/s3` · `ms1b` · `teacher_mixed/s2` · `teacher_workplace/s1`) 0 줄 | FAIL |
| ⑲ | 학생 · General 가중치가 MOPD1 끝과 같은가 | instruction_following 행의 평균 \|차이\| 가 참조 띠 안 — ms1 [0.149, 0.247] (15 행) · ms2 [0.187, 0.214] (약 230 행) | 학생 · General teacher 는 MOPD1 끝과 같은 가중치다. `mopd1/s3` step 118 ~ 120 의 IF 222 행 (풀 평균 0.2002, step 별 0.2007 · 0.1999 · 0.2000) 을 n 행씩 20,000 번 재표집한 0.5 ~ 99.5%. 실제 대조: step 1 ~ 3 (학생 = MOPD1 시작 가중치) 0.364 는 띠 밖, step 118 ~ 120 은 띠 안 | 증거 부족 (보고) |
| ⑳ | 덤프의 출처 | 판정에 쓴 덤프가 한 디렉토리에서 오고, 그 디렉토리가 드라이버 로그의 `Using log directory` 줄과 같다 (줄이 없거나 둘 이상이어도 FAIL) | 검토 2 단계 L1 — 같은 tag 재기동 뒤 `exp_*` 가 두 시도 (`exp_001` · `exp_002`) 의 덤프를 섞는다. 검토 3 단계 N5 — 디렉토리 하나만 줘도 앞 시도의 것일 수 있다 (`launch.sh` 는 로그를 덮어쓰고 덤프는 새 `exp_NNN` 에 쌓인다). 실제 로그 셋 (`mopd1/s3` · `ms1b` · `teacher_mixed/s2`) 에 그 줄이 하나씩 있다 | FAIL |

본 런에서 FAIL 을 멈춤 조건으로 쓰려면 기동 승인 때 그 조건을 승인받는다 (함정 표 11-29). 승인이 없으면 보고만 한다.

**음성 대조 (CPU, 2026-12-14).** `tools/mopd2_smoke_selftest.py` — 실제 덤프 형식 (배치 차원 1 · 패딩) 의 합성 덤프와 합성 드라이버 로그를 실제 판정과 같은 명령 (`judge_mopd2_smoke.build_args`) 으로 돌려 종료 코드와 FAIL 줄의 사유를 대조한다. 합성 teacher 점수는 물리적으로 가능한 값만 만든다 (teacher logprob ≤ 0). **86/86 기대대로** (검토 3 단계 뒤. 2 단계 뒤 71/71 · 그 전 47/47).
- 첫 판 34 건: 정상 2 (ms1 · ms2) PASS · self 슬롯 편향 · 잡음 과다 FAIL · 혼합 teacher 가 학생 수준 (신원 정상) → 증거 부족 · 혼합 teacher 가 학생 경로 적재 FAIL · 균등 분포 teacher FAIL · teacher 뒤바뀜 · 다른 경로 · 경로 둘 · 적재 줄 없음 · 액터 셋 FAIL · 레시피가 calendar 를 self 로 보냄 · 레시피에 workplace 없음 · 설정 줄 없음 FAIL · 레시피에 블렌드 밖 agent 추가 PASS · 신원 인자 없음 · 하나만 FAIL · `--no-identity` PASS · 모르는 agent · 단일 턴 agent 두 번 생성 · 마스킹된 행의 두 번 생성 · workplace 7 스텝 · workplace · IPI 도구 미실행 · 도구 응답 전부 오류 · workplace 행 부족 · 생성 토큰 부족 · 토크나이저 없음 · 실제 슬롯 누락 · 모르는 agent 의 상한 · 긴 행 없음 · 긴 행 teacher 0 · 마스킹 2% FAIL.
- 검토 1 단계 뒤 13 건: teacher 점수 꼬리가 0 (workplace 6 행 · 40 토큰) FAIL · 한 행에서 학생 불확실 3 토큰만 0 FAIL · 같은 꼬리가 2 토큰이면 PASS (검출 한계 — 한계 절) · teacher logprob 양수 FAIL · 생성 토큰 밖의 차이 FAIL · calendar 행에 보상 FAIL · 구조화 출력 v4 보상 PASS · IPI 행만 마스킹 (전체 상한 아래) FAIL · self 슬롯의 ns_tools 를 다른 teacher 가 채점 FAIL · 혼합 슬롯의 IPI 만 학생 수준 → 증거 부족 · 런이 다른 블렌드를 읽음 FAIL · 배치 재시도 줄 FAIL · IF 차이 0.28 (참조 띠 밖) → 증거 부족.
- 검토 2 단계 뒤 (24 건 추가 · 3 건 교체): 도구 응답 본문을 실제 형식 (서버가 JSON 으로 감싼 본문) 으로 바꿨고 건강한 덤프에도 실측 비율의 오류 응답을 섞었다 (workplace 5% · IPI 2%).
  - 도구 오류: workplace 응답이 전부 감싼 오류 FAIL · 전부 HTTP 오류 본문 FAIL · IPI 가 전부 `Unknown tool` FAIL · 감싸지 않은 문구 FAIL · 감싼 오류 40% FAIL · 25% 는 PASS (상한 아래 — 한계 절) · HTTP 오류 본문 1/6 FAIL · 본문이 JSON 이 아님 FAIL · ns_tools 의 표준 출력 본문 PASS (세기만 한다). 앞 판은 앞의 세 건이 전부 PASS 였다.
  - 보상: calendar 의 NaN 보상 FAIL · mcqa 의 −0.0559 PASS (ms1 · ms2) · −0.5 FAIL · `--neg-reward-min` 없이 음수 FAIL.
  - 0 채움: 꼬리 2 토큰 FAIL (앞 판은 PASS) · 1 토큰 PASS (검출 한계) · 다중 턴 행에서 마지막 턴 전체와 앞 턴의 끝이 0 FAIL · 행 중간의 3 토큰 연속 PASS (꼬리가 아니다).
  - 덤프가 두 디렉토리 FAIL · `--log-only` 넷 (건강 PASS · 다른 블렌드 FAIL · 라우팅 다름 FAIL · 설정 줄 없음 → 증거 부족).
  - 행 수 경계: workplace 5 행 · 7 행 FAIL · 8 행 PASS · 행 없음 FAIL. 허용 사유를 agent 이름과 수치까지 든 문구로 좁혔다 (검토 2 단계 L7 — 앞 판의 "판정 불가" · "생성 토큰" 은 다른 기준의 FAIL 도 받았다).
- 검토 3 단계 뒤 (15 건 추가 · 허용 사유 1 건 좁힘): 굵은 것은 검증자의 탐침 (`review3/probe.out`) 이 앞 판에서 반대 판정을 보인 사례다.
  - 보상: **mcqa 보상이 길이 감점 하한값 그대로 (float32 −0.1184533) PASS** (앞 판 FAIL) · −0.11846 FAIL · **calendar 의 음수 보상 −0.05 FAIL** (앞 판 PASS) · mcqa 음수인데 허용 agent 없음 (스모크 블렌드) FAIL.
  - 도구: **감싼 오류 25% + 평문 500 본문 8% FAIL** (앞 판 PASS) · **IPI 응답이 전부 값으로 돌려준 실패 (not found) FAIL** (앞 판 PASS — 합성 극단이다. 실제 빈 environment 는 오류 + 실패가 약 57% 다, 한계 절) · workplace 61% 가 값으로 돌려준 실패 FAIL · 33% + 오류 12.5% (합 46%) PASS (상한 아래 — 한계 절) · ns_tools 가 전부 sandbox 연결 오류 PASS (세기만 한다 — 한계 절).
  - 덤프 출처: 덤프 디렉토리가 드라이버 로그의 로그 디렉토리와 다름 FAIL (앞 판에는 이 검사가 없었다) · 로그에 그 줄이 없음 FAIL.
  - 사용법 오류 넷 (판정 명령에 `--driver-ip` 없음 · 덤프 없음 · routing 이 teacher 목록과 다름, 판정기에 모르는 인자): **rc 1 · 판정 줄 없음** (앞 판은 `--driver-ip` 없는 호출이 argparse 의 rc 2 — "증거 부족" 과 같은 값).
  - IPI 가 전부 `Unknown tool` 인 사례의 허용 사유를 응답 수와 오류 수까지 든 문구로 좁혔다 (검토 3 단계 N7).

**실제 덤프 대조 (CPU, 2026-12-14).**

| 자료 | 호출 | 결과 |
|---|---|---|
| `mopd1/s3` step 1 ~ 3 | 기록된 MS2 호출 + `--expect-data mopd1_v1.jsonl` | rc 0 PASS. 슬롯 수치가 고치기 전 판정기와 같다 (차이 0). 런 라우팅 26 agent 일치 · 데이터 경로 일치 · 재시도 줄 0 · teacher logprob 양수 0 · 손실 밖 차이 0 · 0 연속 최장 1 · 보상 행 0 |
| 같은 덤프 | 턴 상한 1 (ns_tools 50) | rc 1 — 4 agent 5 행 (11-10 의 `</think>` 재호출, 가드 전 레시피) |
| 같은 덤프 | `--expect-data mopd2_v1.jsonl` | rc 1 — 데이터 경로 불일치 |
| 같은 덤프 | 참조 띠 ms2 | rc 2 — IF 0.364 가 띠 밖 (학생이 MOPD1 시작 가중치였던 시점) |
| `mopd1/s3` step 118 ~ 120 | 참조 띠 ms2 | rc 0 |
| `mopd1/ms1b` step 1 ~ 3 (teacher 셋 = 학생 가중치) | 그 셋을 잡음 슬롯으로 | rc 0 PASS — agent 19 종이 ⑮ 한도 안 |
| 같은 덤프 | 그 셋을 실제 슬롯으로 | rc 2 — 슬롯 셋과 agent 19 종 전부 증거 부족 |
| 검토 2 단계 뒤 다시: `mopd1/s3` step 1 ~ 3 · 118 ~ 120 · `ms1b` step 1 ~ 3 (잡음 슬롯 · 실제 슬롯) | 위와 같은 호출 넷 | rc 0 · 0 · 0 · 2 (증거 부족 22 줄). 슬롯 수치가 고치기 전과 같다 (최대 차이 0). 꼬리 0 연속 최장 0 · 0 · 0 |
| `mopd1/s3` step 72 ~ 74 (step 73 에 mcqa 보상 −0.0559) | `--neg-reward-min −0.118454 --neg-reward-agent mcqa_simple_agent` | rc 0 — 음수 보상 1 행을 기록만 한다 |
| 같은 덤프 | `--neg-reward-min` 없음 · `−0.05` · 하한은 있고 허용 agent 없음 | rc 1 · rc 1 · rc 1 — "보상이 음수인 행" · "하한보다 낮은 행" · "문구가 든 행이 없는 agent" |
| `mopd1/s3` 의 음수 보상이 있는 step 다섯 (34 · 35 · 56 · 73 · 84) | 위 첫 호출 | rc 0 — 5 행 (최소 −0.079767) 기록 |
| `mopd1/s3` 덤프 120 개 전부 (61,440 행) | 보상이 0 이 아닌 행을 찾아 길이 감점 식과 대조 (판정기 밖의 스캔) | 5 행 · 전부 mcqa · 음수 · 문구 있음 · 식과의 차이 0 (float32) |
| `mopd1/s3` step 1 ~ 3 | 드라이버 로그 사본의 로그 디렉토리 줄을 `exp_002` 로 바꿈 · 그 줄을 뺌 | rc 1 · rc 1 — "이 런의 덤프가 아니다" · "로그 디렉토리 줄이 0 개" |
| `mopd1/s3` step 1 · 2 + `ms1b` step 3 | 두 디렉토리의 덤프를 함께 | rc 1 — "덤프가 디렉토리 2 곳" |
| `mopd1/s3.log` | `--log-only` + 맞는 블렌드 · 다른 블렌드 · MOPD2 routing | rc 0 · rc 1 (데이터 경로) · rc 1 (라우팅) |
| 학생 실측 롤아웃의 도구 응답 12,714 건 (workplace 7,542 · IPI 5,172) | 판정기의 `tool_error_kind` 를 문자열에, 그리고 토큰으로 만들었다 푼 본문에 | 두 분류가 같다 (다른 건 0): 정상 7,177 · 5,071, 감싼 오류 359 · 98, HTTP 오류 6 · 3 |
| 같은 응답 | `tool_soft_failure` 까지 (검토 3 단계 뒤) | 두 분류가 같다 (다른 건 0): 값으로 돌려준 실패 372 · 197 (정상 6,805 · 4,874) |
| 검토 3 단계 뒤 다시: 위 대조 전부 | `mopd1/s3` step 1 ~ 3 · 118 ~ 120 · `ms1b` 둘 + 이 표의 호출 13 건 | 회귀 넷은 rc 0 · 0 · 0 · 2 이고 슬롯 수치 차이 0. 호출 13 건은 13/13 기대대로 |

**한계.**
- self 슬롯의 잡음 바닥은 STEM · 코드 · 수학 · 도구 행에서 나온다. General · calendar · workplace 행의 잡음 크기는 다를 수 있다 (미측정). 그래서 ⑥ 은 멈춤이 아니라 보고다.
- ④ 는 step 2 · 3 의 학생이 시작점에서 거의 움직이지 않았다는 전제 위에 있다 (warmup). MS1b 가 같은 조건에서 통과했다.
- 판정기는 기동 환경변수를 확인하지 못한다. `RAY_DEDUP_LOGS_ALLOW_REGEX` 가 빠지면 적재 줄이 묶여 ③ 이 거짓 FAIL 쪽으로 간다 → 판정 기록에 `runs.log` 의 `extra_env=` 줄을 인용한다.
- ⑨ 의 오류 판별은 본문의 꼴 넷 (감싼 문구 둘 · `detail` · `error` · 감싸지 않은 문구) 이다. 서버가 `{"output": …}` 안에 다른 문구로 실패를 담으면 오류로는 세지 못한다 — "값으로 돌려준 실패" 의 느슨한 규칙 (`Error` 로 시작 · 안쪽 JSON 의 `error` 키 · `not found` · `invalid` · `error` 언급) 에 걸리면 합 50% 상한에만 든다. 합이 자연 범위 (6 ~ 10%) 를 넘어도 50% 아래면 지나간다 (오류 12% + 실패 33% 는 PASS). 도구 응답의 내용이 맞는지는 보지 않는다. 오류 비율이 자연 범위 (5%) 를 넘어도 30% 아래면 지나간다 — 상한은 16 ~ 24 행 표본의 변동폭이다 (본 런 판정의 30 행에서도 같은 상한을 쓴다). ns_tools 는 판정하지 않는다 — 스모크에 2 행뿐이고 정상 본문이 JSON 이 아니다 (학생 실측: `{"error": …}` 0.3% · `{"detail": …}` 0.03%). 런 도중의 sandbox 사망은 판정 직후의 sandbox 대조가 본다.
- `skip_verification` 이라 보상은 0 이다 (구조화 출력 v4 만 실제 보상 — `non_executing_simple_agent` 가 이 키를 읽지 않는다). 이 게이트는 채점을 검증하지 않는다. OPD 손실은 보상을 쓰지 않는다.
- 긴 행 탐침은 57K 토큰으로 시퀀스 상한 65,536 보다 짧다 — MS1 과 같은 외삽 (63.6 GB < 76) 에 기댄다. 탐침은 self 슬롯의 단일 턴 행이다. workplace teacher 의 다중 턴 긴 행은 스모크에 없다 (workplace 프롬프트 최대는 `RL_DATA.md` §9.4) — 본 런의 teacher GPU 메모리 표본으로 본다.
- ⑭ 의 0 채움 검출은 학생이 불확실한 토큰에 기댄다. 채워진 꼬리가 학생 확신 토큰뿐이거나 불확실 토큰이 2 개 미만이면 지나간다. 학생 logprob < −5 인 자리는 +clip 으로 찍혀 복원할 수 없다 (연속을 끊지 않고 수만 기록). 전체 비율 기준 (1e-4) 은 위치를 보지 않는다 — 혼합 teacher 가 구조화 출력에서 General teacher (2.2e-5) 보다 훨씬 날카로우면 거짓 FAIL 쪽으로 갈 수 있다 (미측정, 전체 실측 8.8e-7 대비 여유 114 배).
- ⑭ 는 teacher 점수가 한 칸씩 밀린 어긋남 (shift) 을 못 잡는다 — 밀린 값도 0 이하의 logprob 이다 (검토 2 단계 L3). 밀림은 ④ ⑮ (self 슬롯) 와 ⑤ (실제 슬롯의 확신 토큰) 가 잡고, agent 단위 `confident_bad_frac` 을 기록한다 (`mopd1/s3` 실측 agent 최대 1.0% · 0.3%). teacher 와 학생은 같은 토큰열을 받는다.
- self 슬롯의 코드 · 수학 agent 는 학생 가중치 teacher 로 채점된 실측이 없다 (`ms1b` 에서는 실제 teacher 가 채점했다 — 검토 2 단계 L4). `mopd1/s3` 의 \|학생 − 롤아웃\| 0.026 ~ 0.029 로는 한도 약 0.08 이다. ⑮ 가 거기서 거짓 FAIL 을 내면 스모크에서 드러난다.
- ⑯ 은 하한 (−0.1185) 안의 음수 보상을 길이 감점으로 본다. 스모크 블렌드에는 `{reasoning effort: efficient}` 행이 없어 스모크에서는 음수 보상이 전부 FAIL 이고, 허용 경로는 본 런 판정 (본 블렌드 135 행, 3 step 에 약 3.4 행) 에서만 나타난다. 행마다 문구가 있었는지 · 값이 길이 감점 식과 같은지는 보지 않는다 — agent 와 하한만 본다. 덤프의 `token_ids` 에 프롬프트 토큰이 있어 행 단위 대조는 할 수 있다 (`mopd1/s3` 전수 스캔이 그렇게 했다) — 판정기에는 넣지 않았다 (검토 4 단계 O3, 판정 논리를 바꾸면 다시 검토받아야 한다). 그래서 판정 출력의 `negative rewards` 에 행이 있으면 그 행의 프롬프트 토큰을 풀어 문구가 있는지, 값이 float32(0.1 × (1 − 마지막 생성 구간 길이/15,000)) 과 같은지 손으로 대조해 판정 기록에 붙인다. 판정 명령의 계수 (0.1 · 1 · 15,000 · 32,768 · 문구) 는 레시피 값을 옮겨 적은 상수다 — 레시피의 `effort_levels` · 생성 상한을 바꾸면 함께 바꾼다.
- `--log-only` 는 Final config 한 줄만 본다 — teacher 신원 (적재 줄 · 액터) 과 덤프는 보지 않는다. 본 판정을 대신하지 않는다.
- ⑮ 는 생성 토큰 250 미만인 agent 를 판정하지 않는다. 스모크에는 한 행짜리 agent 가 여덟 있다 (General 계열) — 그 agent 의 오배정은 ③ (나) 의 라우팅 대조에만 기댄다.
- ⑲ 의 띠는 MOPD2 블렌드의 IF 행이 MOPD1 과 같은 풀에서 왔다는 전제다. 띠 폭 (스모크 ± 25%) 안의 작은 가중치 차이는 가리지 못한다. 변환 캐시가 낡았는지는 기동 전 점검이 1 차 방어다.
- ⑬ ③ (나) 는 드라이버 로그의 "Final config" 출력 형식에 기댄다. 형식이 바뀌면 FAIL 로 드러난다 (조용히 통과하지 않는다).
- 판정기는 변환 캐시 · `CKPT` · sandbox 상태를 보지 않는다 — 위 "기동 전 점검" 표가 맡는다. 변환 캐시의 mtime 비교는 mtime 을 보존하는 복사 (`cp -p` · `rsync -a`) 에 속는다 (검토 3 단계). 12-14 17:3x 에 본 상태는 teacher 셋의 캐시 없음 (스모크가 새로 변환한다) — 기동 전에 다시 보고, 스모크와 본 런 사이에는 teacher 를 다시 반출하지 않는다.
- sandbox 를 쓰는 것은 ns_tools 뿐이다 (본 블렌드 943 행 · 1.5%, self teacher 로 간다). 판정기는 ns_tools 의 응답 종류를 세기만 한다 — 모든 호출이 연결 오류여도 PASS 다. 기동 전 · 판정 직후의 sandbox 대조가 맡고, 본 런 120 step 도중의 sandbox 사망은 그 사이에 보지 못한다 (검토 3 단계).
- ⑳ 은 드라이버 로그가 판정할 런의 것이라는 전제다. 보존해 둔 옛 로그와 옛 덤프를 함께 주면 통과한다 — 로그 경로는 판정 명령의 tag 로 확인한다. 로그 디렉토리 줄은 고유값으로 센다 (같은 줄이 두 번 찍혀도 통과). step 3 이 끝나기 전에 재개한 런은 step 1 ~ 3 의 덤프가 두 디렉토리로 갈려 FAIL 로 나온다 (증거 부족이 아니다) — 그 경우는 판정 불가로 읽고 보고한다 (검토 4 단계).
- ⑨ 의 50% 상한은 IPI 의 빈 environment 를 다 잡지 못한다 (검토 4 단계 O1). 검증자가 측정된 IPI 도구 호출 10,072 건을 빈 environment 로 Gym 핸들러에 재생했다 (실제 environment 로 재생한 분류는 기록과 같다: ultra 풀 정상 4,872 대 4,874 · HF 풀 동일): 오류 + 실패 합은 ultra 풀 57.8% · HF 풀 56.2% 뿐이고 나머지는 빈 결과 (`[]`) 18 ~ 23% · 정상 21 ~ 24% 다. 그 상태가 50% 아래로 PASS 할 확률은 16 행 (스모크) 에서 14.0% · 19.7%, 30 행 (본 런 3 step) 에서 6.5% · 11.0% 다. 노출은 작다 — 블렌드 IPI 행 1,208/1,208 · 스모크 16/16 이 비지 않은 environment 를 갖고, environment 필드가 없으면 서버가 422 를, 세션이 시드되지 않으면 400 `detail` 을 낸다 (`simple_agent` 의 `raise_for_status` · ⑨ 의 HTTP 기준). 빈 결과를 분자에 넣는 대안은 정상 최대 0.465 대 빈 환경 최소 0.543 으로 여유가 0.035 뿐이라 쓰지 않았다. 학습 경로에서 IPI 세션 시딩이 실제로 도는지는 런으로 확인한 적이 없다 (코드로는 skip 과 무관하게 `run` 이 시드를 먼저 부른다) — 스모크의 IPI 행에서 HTTP 오류 · 오류 + 실패 비율을 기록으로 본다.
- 판정 명령과 판정기의 사용법 오류는 rc 1 이다. rc 만 읽지 않고 판정 줄 (`dump verdict:` · `log-only verdict:`) 을 함께 확인한다.

**적대적 검토 (Opus xhigh, 읽기 전용, 두 단계 블라인드).**
- **1 단계 (2026-12-14 16:3x, 게이트 정의를 보지 않고 "잡아야 할 고장" 을 세움)**: 12 항목 + 레시피 결함 D1 ~ D5. 그때의 게이트가 못 잡던 것 — launch.sh 기본 `DATA` 로 다른 블렌드 학습 (D1, 높음) · agent 단위 오배정이 슬롯 평균에 묻힘 · teacher 점수의 0 채움 꼬리 · `skip_verification` 미적용 · agent 별 마스킹 · 배치 재시도 · 낡은 변환 캐시. 반영: 기준 ⑬ ~ ⑲ · 기동 전 점검 표 · 레시피 머리말의 실행 명령. 고치지 않은 것: D2 (skip 경로의 workplace · IPI 세션 누수, 추정 1 ~ 4 GB) · D3 (라우팅 지표 미기록) · D4 (레시피 검사기가 `max_steps` 가드를 안 봄 — 결과는 ⑧ 이 잡는다) 는 승인 범위 밖의 코드 변경이라 기동 계획 보고에 적는다. 검증자가 독립으로 확인한 것: 검사기 ERROR 0 · MOPD1 과의 해석 차이가 의도한 곳뿐 · 레시피 라우팅 30 agent = routing 파일 · 가드 일곱의 키.
- **2 단계 (2026-12-14 17:16 ~ 17:39, 게이트 정의를 주고 반박)**: 판정 **보완 필요**. 검증자가 음성 대조를 직접 다시 돌려 47/47 을 확인했고, 데이터 경로 (⑬) · teacher 신원 (③) · 라우팅 · 잡음 슬롯 · 0 채움 (⑭) · 참조 띠 (⑲, 독립 재계산 [0.149, 0.247] · [0.186, 0.214]) · 마스킹 바닥 · 턴 상한 · 재시도 줄은 실제 로그 형식에서 맞게 작동한다고 봤다. 반론과 조치 (내가 원자료로 다시 확인한 뒤 고쳤다):
  - **H1 (높음)** ⑨ 의 도구 오류 판별이 운영 형식에서 한 번도 맞지 않았다 — 서버가 오류를 JSON 으로 감싸는데 판정기는 감싸지 않은 문구의 접두만 봤다. 모든 도구 호출이 오류여도 PASS 였고 "오류 0 건" 도 그 결함의 수치였다 (실측 4.84% · 1.95%). 음성 대조도 감싸지 않은 본문을 썼다. → 본문을 JSON 으로 읽어 분류, 상한을 재표집에서 다시 정함 (0.30 · HTTP 0.10 · JSON 아님 0.10), 대조를 실제 형식으로 교체.
  - **M1 (중간)** ⑯ 이 effort shaping 의 음수 보상을 FAIL 로 쳤다 (본 런 판정에서 거짓 FAIL 약 7.5%). → 양수만 FAIL, 음수는 길이 감점의 하한 −0.1185 까지 허용하고 기록.
  - **L1** `exp_*` 가 두 시도의 덤프를 섞는다 → 기준 ⑳. **L2** 0 연속이 꼬리에 묶여 있지 않다 → 꼬리에 묶고 기준 3 → 2. **L3** shift 는 ⑭ 로 안 보인다 → agent 단위 `confident_bad_frac` 기록, 한계에 적음. **L4** 코드 · 수학의 self 잡음 바닥 미측정 → 한계에 적음. **L5** 데이터 경로 · 라우팅은 기동 1 ~ 5 분에 볼 수 있다 → `--log-only`. **L6** "`mopd1_s3` 이력이 W&B 에 없다" 는 전제 → W&B API 로 다시 확인 (없음). **L7** 대조의 경계 사례와 허용 사유가 넓다 → 5 · 7 · 8 행 사례와 좁힌 문구.
  - 12 항목의 최종 분류: 잡음 (FAIL 로 잡힘) 1 · 2 · 4 (0 채움) · 7 · 11 · 12, 부분 5 (→ H1 · M1 조치), 점검에만 기댐 3 (혼합 · workplace 의 낡은 변환 캐시) · 10 (sandbox), 기록 (수용) 6 · 8 · 9.
  - 고친 뒤: 음성 대조 71/71 · 실제 덤프 대조 13 건 전부 기대대로 (위 표) · `mopd1/s3` · `ms1b` 회귀의 슬롯 수치 차이 0.
- **3 단계 (2026-12-14 18:12 ~ 18:31, 고친 것을 같은 검증자가 다시 반박)**: 판정 **보완 필요** — 높음 · 중간 반론 없음, 낮음 7 건. 2 단계의 H1 · M1 · L2 · L5 는 해소로 봤다. 검증자가 직접 확인한 것: 음성 대조 71/71 재실행 · 실측 롤아웃 4,157 행을 실제 chat template 으로 대화 전체 렌더해 토큰화한 뒤의 도구 응답 분류 (구간 수 불일치 0 · 분류 차이 0) · `mopd1/s3` 실제 덤프의 ns_tools 44 행 (여닫는 토큰 수 일치) · 꼬리 0 연속 실측 0 (`mopd1/s3` · `ms1b` 실제 덤프) · skip 을 읽지 않는 agent 는 구조화 출력 v4 하나 · effort shaping 밖의 음수 보상 경로 없음 · 길이 ≤ 32,768. 반론과 조치:
  - **N1 (낮음 ~ 중간, 2 단계 수정이 만든 거짓 FAIL)** ⑯ 이 4 자리로 반올림한 값을 하한과 비교해 하한값 자체 (생성 32,768 토큰 → float32 −0.1184533 → −0.1185) 를 FAIL 로 쳤다. 스모크는 무관 (문구 행 0), 본 런 판정에만 영향. → 반올림 전 값으로 비교.
  - **N2** ⑨ 오류 합계에 JSON 이 아닌 본문이 빠져 감싼 오류 25% + 평문 8% 가 PASS → 합계에 넣음.
  - **N3** 음수 보상 허용이 agent 를 가리지 않았다 (calendar −0.05 PASS) → 블렌드에 길이 감점 문구가 든 행이 있는 agent 에만 허용. `mopd1/s3` 덤프 120 개 전수로 확인 (5 행 · 전부 mcqa · 식과 일치).
  - **N4** 판정 명령의 사용법 오류 (argparse rc 2) 가 "증거 부족" 과 겹쳤다 → 두 도구 모두 rc 1, 절차에 판정 줄 확인.
  - **N5** 덤프 디렉토리가 하나지만 앞 시도의 것인 경우 → 드라이버 로그의 `Using log directory` 와 대조 (기준 ⑳).
  - **N6** 형식은 정상인데 내용이 실패인 도구 응답 (모든 호출이 `not found`) 이 PASS — 검증자는 기록만 하라고 했다. 내가 판정 기준으로 올렸다 (오류 + 값으로 돌려준 실패 ≤ 50%, 실측 재표집 최대 0.31) — 환경 상태 · 세션 시딩이 skip 경로에서 도는지를 런으로 확인한 적이 없기 때문이다.
  - **N7** 음성 대조의 허용 사유 하나가 넓었다 → 좁힘.
  - 수용한 한계 (한계 절): ns_tools 는 세기만 한다 · 본 런 도중의 sandbox 사망 · 변환 캐시 mtime 비교의 구멍 · 1 토큰 꼬리 · 혼합 · workplace teacher 의 꼬리 0 과 본문 형식은 OPD 실제 덤프가 없어 미측정.
  - 고친 뒤: 음성 대조 86/86 · 실제 덤프 대조 13/13 · `mopd1/s3` · `ms1b` 회귀의 슬롯 수치 차이 0.
- **4 단계 (2026-12-14 19:17 ~ 19:40, 3 단계 수정 — 커밋 `70d478f01` — 을 같은 검증자가 다시 반박)**: 판정 **신뢰 가능** — 스모크 판정과 본 런 첫 step 판정에 쓸 수 있다. 높음 · 중간 반론 없음, 낮음 4 건은 문서 정정 · 한계 기록이고 판정 논리를 바꿔야 하는 것은 없다. 3 단계 반론의 상태: N1 · N2 · N4 · N7 해소, N3 해소 (agent 단위 — 행 단위는 O3), N5 해소 (판정 경로), N6 부분 (기준에 거짓 FAIL 은 없으나 근거로 든 고장을 다 잡지 못한다 — O1). 검증자가 직접 확인한 것: 음성 대조 재실행 86/86 · 로그 디렉토리 대조의 거짓 FAIL 경로 없음 (`launch.sh` 는 절대 경로, 그 줄은 `examples/nemo_gym/run_grpo_nemo_gym.py:148` 한 곳, 실제 로그 넷에 하나씩, 심링크 · 상대 경로는 realpath · abspath) · `--tool-fail-max 0.50` 의 거짓 FAIL 없음 (측정 롤아웃의 정책 = MOPD1 120 · 온도 1.0 으로 스모크와 같고, 층화 재표집 60,000 회에서 50% 초과 0) · 스모크 블렌드와 그 검증 행에 길이 감점 문구 0 · `effort_agents` 가 `rollouts.py:400-410` 과 같은 식 · 도구 응답 17,614 건 (HF 풀 포함) 을 chat template 렌더 뒤 토큰 경로로 다시 분류해 차이 0. 반론과 조치:
  - **O1** ⑨ 의 N6 근거 문장 "환경 상태가 비면 모든 호출이 이렇게 돌아온다" 가 틀렸다 — 빈 environment 재생에서 오류 + 실패는 약 57% 다 → ⑨ 문장을 고치고 PASS 확률을 한계 절에 적었다. 음성 대조의 "전부 not found" 는 합성 극단으로 표시.
  - **O2** ⑯ 의 "`reward_penalties` 는 0 으로만 만든다" 와 "5 행" 은 `mopd1/s3` 때 코드의 사실이다 — 지금 코드는 `min(r, 0)`, 벌점 전에는 6 행 → ⑯ 과 판정기 docstring 정정. 내가 코드 · 커밋 순서로 확인했다 (`349a516a6` 는 s3 의 `043f3381a` 뒤).
  - **O3** ⑯ 한계의 "덤프에 프롬프트 문자열이 없다" 는 부정확하다 (`token_ids` 에 있다) → 문장 정정. 행 단위 검사는 판정기에 넣지 않고 음수 행이 나오면 손으로 대조하는 절차로 적었다.
  - **O4** ⑨ 의 IPI 실측 · 재표집이 ultra 풀만 썼다 → HF 풀 수치와 두 풀 층화 재표집을 ⑨ 에 적었다 (결론 불변).
  - 인용 정정: 로그 디렉토리 줄의 출처는 `run_grpo.py` 가 아니라 `launch.sh` 가 부르는 `run_grpo_nemo_gym.py:148` 이다 (판정기 docstring · 음성 대조 주석).
  - 정정 뒤: 판정기 · 판정 명령은 AST 가 정정 전과 같다 (주석 · docstring 만). 음성 대조는 사례 이름 하나만 바뀌었고 최종 파일로 다시 돌려 86/86.
  - 검증자가 확인하지 못한 것: workplace 학습 행과 측정 과제의 분포 차이 (범주 층화로 대신) · 학습 경로의 IPI 세션 시딩 (런 없이는 확인 불가).

#### MS2 의 teacher 다섯 변형 — SWE teacher (2026-12-14 정의, `RL_PLAN.md` 결정 117, 사용자 "swe teacher를 포함시켜")

**무엇을 지키나.** 레시피 `mopd2_swe_alpha.yaml` 이 teacher 다섯 (위 넷 + SWE E2E teacher `teacher_swe_e2e/hf_s8/hf_step_00052`) 을 올리고, swe_pivot 단일 스텝 행을 SWE teacher 가 채점한다는 것. 나머지는 위 정의 그대로다. teacher 의 품질 (SWE-V 를 올리는가) 은 이 게이트가 보지 않는다.

| 항목 | teacher 넷 (위 정의) | teacher 다섯 |
|---|---|---|
| 판정 방식 | `--mode ms1` · `ms2` | **`ms2` 만.** `ms1` 은 사용법 오류 (rc 1, 판정 줄 없음) — 스모크의 긴 행 탐침이 self 슬롯의 swe_pivot 행으로 정의돼 있다 |
| 레시피 · 블렌드 · routing | `mopd2_alpha.yaml` · `mopd2_v1` | `mopd2_swe_alpha.yaml` · `mopd2_swe_v1` (`build_mopd2_blend.py --swe-rows -1`) |
| 판정기가 고르는 teacher 표 | routing 의 경로 집합 = `TEACHERS` | routing 의 경로 집합 = `TEACHERS_SWE`. 두 표 어느 쪽도 아니면 rc 1 |
| ① 완료 | `opd_teacher_nodes:4 = total_nodes:6` · 예약 줄 4 | `opd_teacher_nodes:5 = total_nodes:7` · 예약 줄 5 |
| ② 배치 | `check_placement.py --gen-gpus 4 --teachers 4` | `--gen-gpus 3 --teachers 5` — 학습 한 노드 8 장, 생성 3 장과 teacher 5 × 1 장이 다른 노드 |
| ③ teacher 신원 | 액터 넷 — 적재 줄의 경로 | 액터 다섯 (SWE 액터의 대표 agent = swe_pivot). **SWE 슬롯은 `--fresh-slot`**: (가) SWE 액터의 같은 (노드, pid) 에 이 런의 변환 저장 줄 `successfully saved checkpoint from iteration 0 to …mcore_ckpt/model_<SWE 경로>` 가 있어야 한다 — 없으면 런 전에 있던 캐시를 읽은 것이라 FAIL (나) 드라이버 로그의 `[teacher_logprob] group=swe_pivot_… samples=N` 합 ≥ 덤프의 swe 슬롯 행 수 — 모자라면 그 행을 다른 teacher 그룹이 채점한 것이라 FAIL (다) routing 에서 SWE 경로에 배정된 agent 는 swe_pivot 하나 (아니면 rc 1) |
| swe_pivot 행 | self 슬롯 — 잡음 기준 ④ | swe 슬롯 — 실제 슬롯 기준 ⑤ ⑥ 과 agent 단위 잡음 한도 |
| self 슬롯의 agent | 10 | 9 |

- **블렌드.** `mopd2_swe_v1` 61,440 행 + 검증 256 행. swe_pivot 학습 2,211 행 (3.6%) + 검증 9 행 — MOPD1 이 쓰지 않았고 프롬프트 32,768 이하인 풀 2,222 행 중 2,220 행 (2 행은 여유) · 나머지 도구 행 2,699 (4.39%). 도구 몫 밖의 agent 27 종은 `mopd2_v1` 과 행 집합이 같다 (과제 키 대조). routing 은 swe_pivot 한 줄만 다르다.
- **표본.** step 1 ~ 3 (1,536 행) 의 swe_pivot 행 기대 55. `mopd2/s1` 첫 3 step 실측은 18 행 · 생성 3,608 토큰 (행당 200) → 기대 약 11,000 토큰으로 ⑤ 의 2,000 을 넘는다.
- **기동 전 점검 (추가).** `$NRL_ROOT/mcore_ckpt/model_<hf_s8/hf_step_00052 경로>` 변환 캐시가 **없어야 한다** (12-14 23:55 없음 — 새 경로다). mtime 비교는 쓰지 않는다. 있으면 기동하지 않고 보고한다 — 판정기의 `--fresh-slot` (가) 가 사후에 같은 것을 FAIL 로 잡는다. 반출본이 검토 때 그대로인지도 본다 — safetensors 9 개의 mtime 12-14 23:37:45 ~ 23:38:41 · `rl_export.json` 의 `step_dir` = `…/teacher_swe_e2e/ckpt_s8/step_52` (검토 2 단계 R1: 판정은 반출본의 내용을 보지 않는다). 반출본은 12-14 23:40, 시작점 대조 텐서 14,181 · 오류 0, 학생 (`mopd1/hf_step_00120`) 과의 가중치 거리 (표본 텐서 134 개의 상대 Frobenius) 5.8e-4 — 혼합 6.7e-4 · workplace 6.6e-4 와 같은 크기다 (검토 측정).
- **명령** (teacher 넷 절의 명령에서 달라지는 것만). W&B 는 새 id 를 준다 — `mopd2_s1` 의 `++logger.wandb.id` 를 복사하면 `resume=allow` 로 그 런에 섞인다. 줄 중복 제거의 허용 정규식에 저장 줄을 더한다 (검토 2 단계 R4) — 저장 줄은 숫자가 든 단어가 지워진 키가 teacher · 학습 저장 줄끼리 같아, 출처 셋이 5 초 안에 겹치면 가운데 줄이 사라진다 (거짓 FAIL 쪽). 값이 `launch.sh` → `clean_run.sh` 를 거쳐 그대로 가는 것은 12-15 01:0x 에 CPU 로 확인했다.

```bash
# 기동 직전 — W&B 이어 붙이기 (alpha CLAUDE.md 레시피 규약): 읽기만 → --apply → --verify
… wandb_seed_from_run.py --project alpha-rl --entity <entity> --source-id <MOPD1 런 id> --upto 120 --new-id mopd2_<tag> --name mopd2_<tag> --group mopd2 [--apply | --verify]
RECIPE=examples/configs/alpha/mopd2_swe_alpha.yaml DATA=<mopd_blends>/mopd2_swe_v1.jsonl VAL=<mopd_blends>/mopd2_swe_v1_val.jsonl \
CKPT=<repo>/results/alpha/mopd2/ckpt_<tag> EXTRA_ENV="RAY_DEDUP_LOGS_ALLOW_REGEX=successfully.(loaded|saved).checkpoint" \
examples/configs/alpha/runs/launch.sh mopd2 <새 tag> env.should_log_nemo_gym_responses=false \
  ++logger.wandb.id=mopd2_<tag> ++logger.wandb.resume=allow ++logger.wandb.step_offset=120
# 기동 직후 — --mode ms2 (ms1 은 이 변형에서 rc 1)
… judge_mopd2_smoke.py --mode ms2 --log-only --routing <mopd_blends>/mopd2_swe_v1.routing.yaml --driver-log results/alpha/mopd2/<tag>.log --driver-ip <IP>
# step 1 중 — 배치
… check_placement.py --gen-gpus 3 --teachers 5 --actors-out results/alpha/mopd2/<tag>_teacher_actors.json
# Step 4 진입 뒤 — 판정, 그 뒤 sandbox 대조
… judge_mopd2_smoke.py --mode ms2 --routing <mopd_blends>/mopd2_swe_v1.routing.yaml --driver-log results/alpha/mopd2/<tag>.log \
    --teacher-actors results/alpha/mopd2/<tag>_teacher_actors.json --driver-ip <IP> 'results/alpha/mopd2/<tag>/exp_*/train_data_step[1-3].jsonl'
```
- **음성 대조** (`mopd2_smoke_selftest.py` 의 "다섯 teacher" 사례 25, `--routing-swe`): 건강 → PASS · SWE teacher 가 학생 수준 (변환 줄 · 채점 줄은 정상) → 증거 부족 · SWE teacher 가 학생 경로를 올림 · SWE ↔ 혼합 뒤바뀜 · SWE 적재 줄 없음 · SWE 액터 없음 · SWE teacher 손상 (균등 분포) · 레시피가 swe_pivot 을 학생 자신에게 보냄 · swe_pivot 행 없음 · 생성 토큰 부족 · SWE 슬롯을 인자에서 뺌 · self 슬롯 편향 · 다른 블렌드를 읽음 · teacher 넷의 routing 으로 다섯 teacher 런을 판정 → 각각 그 사유로 FAIL · 다섯 teacher routing 을 `ms1` 로 판정 → rc 1. 검토 M1 · L2 뒤에 더한 것: 변환 저장 줄 없음 · 낡은 캐시의 학생 가중치 (저장 줄 없음 + 학생 수준 차이 — 고치기 전에는 "증거 부족") · 저장 줄이 다른 pid · 다른 경로를 변환 · SWE 그룹 채점 줄 0 · self 그룹이 채점 (채점 줄 0 + 학생 수준 차이) · 채점 줄 17 < 행 18 → FAIL · 채점 줄 18 = 행 18 → PASS · `--fresh-slot` 을 뺀 명령은 낡은 캐시를 PASS 시킨다 (그 인자가 검사를 싣는다는 대조) · SWE 경로에 다른 agent 도 배정한 routing → rc 1.
- **한계.** (가) SWE teacher − 학생 차이의 크기는 미측정이다. teacher 는 학생 계열 (mopd1 120 → `s4` 40 → `s6` 35 → `s8` 52) 에서 E2E SWE 로 학습했고 피벗 행은 그 학습 분포가 아니다 — ⑥ 이 "증거 부족" (rc 2) 으로 나올 수 있다. ③ 의 적재 줄은 경로 문자열만 본다 — 그래서 `--fresh-slot` 이 낡은 변환 캐시와 다른 그룹의 채점을 FAIL 로 가른다. 그 뒤에 남는 rc 2 는 "이 런이 반출본에서 변환한 SWE teacher 가 swe 행을 채점했고 그 점수가 학생과 구분되지 않는다" 이다 — 판정 출력의 swe 슬롯 평균 \|차이\| 를 self 슬롯 (0.02 수준) 과 나란히 보고한다 (0 이면 점수 손상이다). (마) 실제 슬롯의 일부 행만 손상된 경우는 슬롯 평균에 묻힌다 — 합성 swe 54 행 중 균등 분포 2 행 · 차이 0 인 5 행은 PASS, 균등 3 행부터 FAIL (검토 L1). teacher 넷의 실제 슬롯도 같은 구조다. 행 단위 검사는 넣지 않았다 (행별 비율의 자연 분포를 잰 적이 없다). swe_pivot 은 블렌드에서 가장 긴 행이다 (총 길이 중앙 17,623 · 30K 초과 10%). (나) 생성 3 장 배치는 MOPD1 · teacher 넷 런이 쓴 적이 없다 — ① ② 가 첫 step 에 확인하고 처리량은 step 주기로 본다. (다) 스모크 방식이 없다 — 본 런 첫 3 step 이 유일한 판정이다. (라) teacher 넷 정의의 한계는 그대로 남는다. (바) **rc 2 로 남는 고장 둘** (검토 2 단계 R1 · R2 — 판정이 자동으로 가르지 않는다): 반출본 자체가 학생 가중치인 경우 (저장 줄 · 채점 줄이 진짜여도 rc 2) 와 차이가 정확히 0 인 경우. rc 2 가 나오면 swe 슬롯 평균 \|차이\| 를 self 슬롯과 나란히 보고하고, 학생 (`mopd1/hf_step_00120`) 과의 가중치 거리를 CPU 로 다시 재서 함께 보고한다. "실제 슬롯의 평균 \|차이\| 가 self 슬롯 하한의 절반 미만이면 FAIL" 은 넣지 않았다 (판정 논리 변경 — 넣으면 재검토 대상). (사) **채점 줄 검사는 하한이다** (R3) — 행과 줄을 하나씩 잇지 않는다. 합성 swe 18 행 중 2/3 가 학생 수준이어도 채점 줄이 18 이면 PASS 다. 행을 teacher 그룹에 보내는 것은 agent 이름 사전 조회 한 번이라 (`opd.py` · `trajectory_collector.py`) agent 단위로 전부 가거나 전부 안 간다 — 부분 오배정의 기전은 코드에 없다. 로그 전체의 채점 줄을 세므로 판정을 늦게 돌릴수록 하한이 느슨해진다 (`mopd2/s1` 의 Step 4 머리글 시점 여유 1.34 ~ 1.6 배) — 판정은 Step 4 진입 직후에 돌린다. (아) **줄 손실은 거짓 FAIL 쪽뿐이다** (R4) — 저장 줄이 줄 중복 제거에 묶이거나, 한 줄에 채점 출력이 둘 붙어 첫째만 세는 경우 (`mopd2/s1` 6,616 회 중 10 줄). 수집기가 재시작해 pid 가 바뀌면 채점 줄이 묶인다. (자) `--fresh-slot` 에 `--no-identity` 를 함께 주면 새 검사가 조용히 빠진다 — 판정 명령 (`judge_mopd2_smoke.py`) 은 `--no-identity` 를 쓰지 않는다 (R5).
- **독립 검토 (새 에이전트 · Opus xhigh · 읽기 전용).**
  - **1 단계 (2026-12-14 23:52 ~ 12-15 00:17)**: 판정 **보완 필요**. 검증자가 직접 확인한 것: 음성 대조 101/101 · teacher 넷 `build_args` 8 조합이 HEAD 판과 동일 · `mopd2/s1` 재판정 출력 바이트 동일 · 블렌드 두 판 (`--swe-rows 0` · `-1`) 재빌드가 바이트 동일 · 레시피 해석 차이 6 개 (teacher · `num_nodes` · 데이터 경로 둘 · swe_pivot 배정 · 생성 GPU) · `grpo.py` 배치 산술 (학습 8 · 생성 3 · teacher 5, 학습 배치 그룹이 teacher 예약보다 먼저) · swe 행 표본 (이항 평균 55.3 · 표준편차 7.3, 생성 토큰 < 2,000 은 200,000 회 중 0 회).
    - **M1 (중간)** SWE 슬롯의 "증거 부족" 이 고장 (SWE 경로 이름 아래 학생 가중치 — 낡은 변환 캐시 · swe 행이 self 그룹으로 · 차이 전부 0) 과 정상을 가르지 못한다. `mopd2/s1` 실제 덤프 (swe 18 행 = 학생 가중치 채점) + 위조 로그로 rc 2 재현 → `--fresh-slot` (변환 저장 줄 + 채점 줄 수) · 기동 전 점검을 "캐시 없음" 으로 · 한계 문장 정정. 채점 줄 검사는 검증자의 최소 수정에 없던 것을 내가 더했다 (swe 행이 self 그룹으로 가는 경우).
    - **L1** 일부 행 손상 → 한계 (마) 로 기록, 판정에는 넣지 않음. **L2** routing 과 레시피가 함께 틀리면 PASS → SWE 경로의 agent 집합 검사. **L3** "풀 2,222 전부" 정정 · 오류 문구. **L4** W&B id · 명령 예시.
    - 검증자가 확인하지 못한 것: SWE teacher − 학생 차이의 실제 크기 (GPU 필요) · 생성 3 장 배치의 실제 기동 · SWE teacher 의 긴 행 메모리 (self teacher 실측에서 외삽) · OPD 내부가 swe 행을 SWE 그룹에 보내는지 (→ 채점 줄 검사) · 데이터로더 순서 재현.
  - **2 단계 (2026-12-15 00:31 ~ 00:58)**: 판정 **신뢰 가능** — 반론 R1 ~ R5 는 모두 낮음이고 "아무것도 고치지 않아도 판정을 막지 않는다". 판정 코드는 검토받은 그대로 두고 문서만 반영했다 (한계 (바) ~ (자) · 기동 전 점검 · 명령).
    - M1 의 고장 셋 중 둘이 rc 1 로 바뀌었다 — `mopd2/s1` 실제 덤프 + 로그 사본 위조: 저장 줄 · 채점 줄 없음 rc 1 · 채점 줄 없음 rc 1 · 채점 줄 17 < 행 18 rc 1. 저장 줄 + 채점 줄 18 + 학생 가중치 채점 → rc 2 (= 반출본 내용이 학생에 가까운 경우만 남는다, R1). 차이 전부 0 은 rc 2 로 남는다 (R2).
    - 검증자가 직접 돌린 것: 음성 대조 111/111 · 저장 줄 정규식 양성 8/8 (`[rank=0]` · `ip=` · `__hfovr_` · 공백 · 앞줄에 붙음 · `[repeated 2x]` · `/iter_0000000`) · 음성 6/6 (저장 줄 없음 · 다른 경로 · 다른 pid · iteration 10 · "Checkpoint already exists" 만 · 같은 pid 의 다른 노드) · Ray 줄 중복 제거 시뮬레이션 (설치된 판의 코드) · teacher 넷 회귀 없음 (`build_args` 8 조합 · `s1` 재판정 본문 동일).
    - 건강한 런의 거짓 FAIL: 채점은 버퍼에 넣기 전에 끝나고 버퍼는 꺼낸 그룹을 지우므로 채점 줄 ≥ 덤프 행이 구조적으로 성립한다. `mopd2/s1` 의 Step 4 머리글 시점: calendar 519 ≥ 374 · instruction_following 639 ≥ 477 · mcqa 897 ≥ 655 · workplace 48 ≥ 30. 변환한 teacher 셋의 저장 줄은 모두 적재 줄과 같은 pid 다 (`s1.log` 2178 ↔ 2227 · 2199 ↔ 2223 · 2232 ↔ 2251).
    - L1 (일부 행 손상) 을 한계로만 둔 것은 판정을 막지 않는다 — teacher 넷의 실제 슬롯도 같은 구조로 4 단계에서 "신뢰 가능" 을 받았다. 검증자가 행별 자연 분포를 쟀다: `mopd2/s1` step 1 ~ 3 의 실제 슬롯 881 행에서 행별 최대 confident_bad 0.065 · clip 0.092, 0.3 을 넘는 행 0 — 행 단위 기준을 넣을 여유는 있다 (선택, 넣으면 재검토 대상).
    - 확인하지 못한 것: SWE teacher − 학생 차이의 실제 크기 (rc 2 가 나올 확률, GPU 필요) · SWE teacher 의 긴 행 메모리 · 생성 3 장 배치의 실제 기동 · 수집기 · 액터 재시작 때의 로그 줄 (코드와 시뮬레이션으로만).
- **결과 — 본 런 `mopd2/s2` 의 첫 3 step (2026-12-15, `RL_PLAN.md` 결정 118): 판정 "증거 부족" (rc 2), FAIL 0. 런은 멈추지 않았다.**
  - ① 09:16:47 `--log-only` PASS (`opd_teacher_nodes:5 = total_nodes:7` · 런 라우팅 30 agent 차이 없음). ② 09:41 배치 PASS (학습 main1 8 장 · 생성 sub1 3 장 · teacher sub1 5 × 1 장). ③ 신원 missing 0 · mismatch 0 — SWE 액터 (sub1 pid 1761371) 는 `converted_in_run: true` · 채점 줄 샘플 90 ≥ 덤프의 swe 행 61.
  - 판정 (10:03 ~ 10:04, 출력 `results/alpha/mopd2/s2_judge_ms2.out`): `dump verdict: INSUFFICIENT`. 판정 줄은 하나다 — "실제 슬롯의 agent swe_pivot…: 평균 \|차이\| 0.0368 ≤ agent 잡음 한도 0.0500 — 학생과 구분되지 않는다". 슬롯별 평균 \|차이\| (행 수): self 0.0229 (615) · General 0.2099 (452) · 혼합 0.1460 (376) · workplace 0.2033 (32) · **SWE 0.0368 (61 행 · 생성 16,643 토큰, 평균 차이 −0.0047)**. sandbox 사후 대조 PASS (`s2_sandbox_after.json`).
  - 한계 (바) 의 후속 (CPU, 10:06 ~ 10:08, 원자료 `$NRL_ROOT/diag/mopd2_s2_rc2_20261215/`). **가중치 거리** (`wdist.py`, 텐서 14,181 개): 학생 `mopd1/hf_step_00120` ↔ SWE teacher `hf_s8/hf_step_00052` 는 원소의 17.485% 가 다르고 상대 L2 거리 5.632e-4, 동결 텐서 48 개는 비트 동일. 같은 시작점의 대조 — 학생 ↔ 혼합 teacher `hf_s2/hf_step_00090` 은 20.971% · 7.501e-4. → **반출본은 학생 가중치가 아니다** (rc 2 로 남는 고장 둘 중 첫째 배제). 둘째 ("차이가 정확히 0") 도 아니다 — 평균 \|차이\| 0.0368, \|차이\| > 0.5 인 토큰 0.54%.
  - **행 단위 집계** (`rowgap.py`, step 1 ~ 3, 구간은 행 부트스트랩 95%): swe (SWE teacher) 0.0368 [0.0321, 0.0415] · \|차이\| > 0.5 토큰 0.54%. 같은 계열의 self agent — 단일 스텝 도구 0.0301 [0.0273, 0.0325] · 0.20%, toolcall_schema 0.0333 [0.0282, 0.0366] · 0.13%. 다른 teacher — calendar (혼합) 0.1544 [0.1452, 0.1650] · 9.0%, workplace 0.2033 [0.1899, 0.2187] · 11.8%, structured_outputs (General) 0.2198 [0.2122, 0.2280] · 13.7%. step 4 의 swe 13 행은 0.0397 [0.0250, 0.0497].
  - **읽는 법.** SWE teacher 는 이 런이 반출본에서 변환해 올렸고 swe_pivot 행을 채점했으며 가중치는 학생과 다르다 (거리는 혼합 teacher 의 75%). 그런데 swe_pivot 단일 스텝 행에서 teacher − 학생 차이는 같은 계열 self agent 의 잡음 (0.030 ~ 0.033) 보다 0.004 ~ 0.007 높은 정도다 — 다른 teacher 는 잡음보다 0.12 ~ 0.19 높다. 한계 (가) 가 예고한 경우다 (teacher 는 E2E SWE 로 학습했고 피벗 행은 그 학습 분포가 아니다). 이 런에서 swe_pivot 행 (블렌드의 3.6%) 에 실리는 증류 신호는 학생 자신 슬롯에 가까운 크기다. 가중치 거리가 비슷한데 이 행에서만 차이가 작은 이유는 따로 진단하지 않았다.
  - **보정 — 같은 agent 의 잡음 기준과 학습 중 추이 (2026-12-15 21:18, CPU, `slotgap.py` · `rowgap.py`, 같은 원자료 디렉토리).** 위 "읽는 법" 은 다른 self agent 의 잡음 (0.030 ~ 0.033) 과 비교했다. 같은 swe_pivot agent 를 학생 자신이 채점한 값이 있다 — teacher 넷 런 `mopd2/s1` 의 step 1 ~ 3: 0.0186 [0.0132, 0.0226] (18 행 · 3,608 토큰, \|차이\| > 0.5 토큰 0.03%). `s2` 의 SWE teacher 채점은 0.0368 [0.0321, 0.0415] (61 행, 0.54%) — 구간이 겹치지 않는다. **SWE teacher 는 swe_pivot 행에서 학생과 구분되는 신호를 낸다. 크기는 같은 agent 잡음의 약 2 배 (초과 약 0.018) 이고, 다른 teacher 의 초과 (0.12 ~ 0.19) 의 1/7 ~ 1/10 이다.** 두 런의 swe 행은 같은 풀의 다른 부분집합이고 `s1` 쪽 표본이 18 행이라는 한계가 있다. 판정기의 agent 잡음 한도 0.05 는 그대로다 (판정은 여전히 "증거 부족").
  - 슬롯별 평균 \|차이\| 의 추이 (step 1 ~ 3 → 30 ~ 32 → 60 ~ 62 → 88 ~ 90). `s2`: General 0.2098 → 0.1981 → 0.1609 → 0.1403 · 혼합 0.1460 → 0.0731 → 0.0525 → 0.0465 · workplace 0.2033 → 0.1721 → 0.1088 → 0.0888 · self 0.0229 → 0.0337 → 0.0429 → 0.0399 · swe_pivot (SWE teacher) 0.0368 → 0.0315 → 0.0327 → 0.0343. `s1` (teacher 넷): General 0.2071 → 0.1903 → 0.1663 → 0.1412 · 혼합 0.1497 → 0.0720 → 0.0534 → 0.0470 · workplace 0.1806 → 0.1476 → 0.1249 → 0.0823 · self 0.0230 → 0.0333 → 0.0423 → 0.0392 · swe_pivot (학생 자신이 채점) 0.0186 → 0.0280 → 0.0307 → 0.0284. General · 혼합 · workplace 슬롯의 감소는 두 런이 같다. swe_pivot 행의 차이는 `s2` 에서 줄지 않았다 (0.0368 → 0.0343, 시작부터 잡음 근처).

### ND1 — 새 도메인의 모델 간 비교 (2026-12-16 정의, `RL_PLAN.md` 결정 119 · 120, `tools/mixed_pool_compare.py`)

**무엇을 지키나.** calendar · 구조화 출력 v4 · IPI 는 벤치 스위트에 없다. MOPD2 학생 (`mopd2/hf_s2/hf_step_00120`) 과 혼합 teacher (`teacher_mixed/hf_s2/hf_step_00090`) 가
이 도메인에서 MOPD1 학생 (`mopd1/hf/hf_step_00120`) 과 달라졌는지를, 12-11 본 측정 (`RL_DATA.md` §8.6) 과 같은 표본 행 · 같은 실행기 (`runs/mixed_pool_profile.sh`) 로 잰
롤아웃끼리 비교해 판정한다. 도구는 "두 실행이 모델만 다른가" 를 먼저 검사하고, 통과한 풀에서만 풀 수준의 보상 차를 판정한다. 학습 없음 · W&B 없음.

**측정 (사용자 승인 12-16, 결정 120).** sub1 GPU 8 장, Gym 서버는 main1 (CPU). 한 체인에서 차례로 네 번 잰다.

| 순서 | 라벨 | 모델 | 쓰임 |
|---|---|---|---|
| 1 | `mopd1a` | MOPD1 학생 step 120 | 결론 호출의 기준 |
| 2 | `student` | MOPD2 `s2` step 120 | 새 모델 |
| 3 | `teacher` | 혼합 teacher `s2` step 90 | 새 모델 |
| 4 | `mopd1b` | MOPD1 학생 step 120 | 같은 모델 대조 (기준 쪽 고장 · 체인 동안의 표류 · 재측정 잡음) |

- 조건은 12-11 과 같다: 256 행 × 8 회 · 생성 상한 32,768 · seed 20261210 · 다섯 갈래 (`calendar so_v4 ipi ipi_nocap ipi_hf`). 표본은 풀별 seed 라 12-11 과 같은 행이다.
- 체인 `$NRL_ROOT/p0_measure/mixed/compare_1216/run_newdomain.sh <접미사> mopd1a=<ckpt> student=<ckpt> teacher=<ckpt> mopd1b=<ckpt>` — 두 노드의 시간대 · 시계 대조 →
  같은 날 CPU 기준 실행 (`STUB=1`, 약 7 분) → 모델마다 [sub1 에서 `fingerprint` → 측정]. 어느 단계든 실패하면 `CHAIN STOP` 으로 멈추고 다시 띄우지 않는다.
- 12-16 CPU 기준 실행 `cpu_stub_nd1216`: rc 0 · 채점 대조 PASS · 파일 해시 264 개 중 12-11 과 다른 것은 calendar 채점기 하나 (Gym 패치 0005). 날짜가 바뀌면 그날 다시 돈다.

**결론 호출 (CPU).** 한 보고에 함께 싣는 비교 수가 15 이므로 두 호출 모두 `--m 15`.

```bash
T=examples/configs/alpha/tools/mixed_pool_compare.py; M=$NRL_ROOT/p0_measure/mixed; P="--pools calendar so_v4 ipi ipi_nocap ipi_hf --calendar-grader <Gym>/resources_servers/calendar/utils.py --m 15"
# (1) MOPD1 대비 — 기준 = 첫 MOPD1, 대조 = 끝 MOPD1
python -I $T compare --base $M/nd<접미사>_mopd1a --same-model-ref again=$M/nd<접미사>_mopd1b $P \
  --new student=$M/nd<접미사>_student --expect-ck student=mopd2/hf_s2/hf_step_00120 --new teacher=$M/nd<접미사>_teacher --expect-ck teacher=teacher_mixed/hf_s2/hf_step_00090
# (2) teacher 대 학생 — 대조가 없어 늘 종료 코드 3. 판정 줄의 "대조 없음 말고 경고 N 건" 이 0 인지 본다
python -I $T compare --base $M/nd<접미사>_student --new teacher=$M/nd<접미사>_teacher --expect-ck teacher=teacher_mixed/hf_s2/hf_step_00090 $P
```

12-11 실행 `s1b_1211` 은 결론 호출에 넣지 않는다. 날짜 차이는 따로 본다 (`--base <mopd1a> --same-model-ref old=<s1b_1211> --accept-diff <calendar 채점기 해시 쌍>`, 정보용).

**판정 규칙 (정본은 도구 docstring).**

| 구분 | 내용 |
|---|---|
| 비교 불가 (종료 코드 2) | V1 실행 상태 · V2 실행 조건과 서버 인자 · V3 모델 · V4 입력 해시 · V5 롤아웃 완결 · V6 코드 · venv 해시 · V7 서빙 지문 (호스트 · ckpt · 띄우기 직전 30 분 · 드라이버 · 플러그인) · V8 calendar 재채점 가운데 하나라도 깨짐 |
| 판단 보류 (종료 코드 3) | 완료 순서 토막 검정 · 인프라 의심 롤아웃 한 건 이상 (usage 없음 · JSON 객체가 아닌 도구 출력 · 세션 유실 · 종류 없는 도구 예외 · `schema_error`) · 기준과 12 시간 넘게 떨어진 실행 · 같은 모델 대조가 구분됨 · 대조 풀에 보류 사유 |
| 경고만 (종료 코드 3) | 같은 모델 대조 없음 · 모델 비교의 한쪽에 지문 없음 · 쓰이지 않은 승인 |
| 구분됨 | 과제별 평균 보상 차의 Bonferroni 구간 (m 15) 이 0 을 빼고 · 부호 뒤집기 순열 p < 0.05/m 이고 · \|Δ\| 가 그 풀의 재측정 잡음 상한을 넘음 |

- ipi 와 ipi_nocap 은 같은 행이다 — 둘 다 구분돼도 독립된 증거 둘로 세지 않는다. 학습 행 · 검증 행 부분집합은 탐색용이고 결론에 쓰지 않는다.
- 도구는 분류만 한다. 풀의 채택 · 후속 결정은 결과 보고 뒤에 받는다.

**검증 (CPU).** 자체 시험 79/79 (합성 고장마다 기대한 판정). 12-11 실제 자료로 만든 대조 세트 93 사례: 귀무 240 풀 비교 (독립 재표본 기준 둘 × 24 × 5 풀, 같은 날 대조 포함) 에서
구분됨 0 · 경고 0 · 보류 0 · 넣은 고장 (다른 입력 · 다른 seed · 다른 서버 인자 · 실행 도중 0 점 · 채점기 고장 · 세션 유실 · Gym 500 본문 · Gym 빈 응답 · 일부만 서명 · 지문이 다른 기준 ·
날짜가 다른 기준 · 기준 쪽 조용한 고장 + 대조) 은 모두 비교 불가 또는 보류 · 넣은 실제 효과는 보류 없이 "구분됨". 최종 호출 모양 (기준 + 대조 + 두 모델, m 15) 은 고장 없는 자료에서 종료 코드 0 · 구분됨 0.

**독립 검토 (새 에이전트 · Opus 5.5 · xhigh · 읽기 전용, 12-16).** 1 ~ 5 차 "보완 필요", **6 차 "신뢰 가능 (조건부)"**.

| 차수 | 반론 요지 → 조치 |
|---|---|
| 1 ~ 3 | 서빙 스택 · ckpt 내용이 같은 조건인지 확인하지 않음 → 서빙 지문 (V7). 실행 도중의 고장을 못 잡음 → 완료 순서 검정 · calendar 재채점 (V8) · 인프라 의심 서명. 날짜가 다른 기준 · 지문 없는 비교 · 대조 풀 비교 불가가 조용히 통과 → 보류 · 경고 |
| 4 | 리소스 서버의 세션 유실 응답을 세지 않음 → 인프라 의심. 날짜 차이를 같은 날 대조로 덮는 방식은 지문도 안 보고 검출력도 낮음 (모의 48% 대 98.6%) → 덮기를 없애고 같은 날 기준을 씀. 서명은 고장의 일부에만 남음 → 한 건이면 보류 |
| 5 | 대조가 선택 사항이라 기준 쪽 조용한 고장이 경고 없이 "구분됨" (재현 +0.0552) → 대조 없는 모델 비교는 경고, 측정에 MOPD1 두 번째 실행 (결정 120). Gym 의 실제 500 본문 · 빈 응답 모양을 못 읽음 → 도구 출력을 구조로 읽고 usage 없는 롤아웃을 의심으로 |
| 6 | 새 구멍 · 과한 보류 · 오탐 없음 (12-11 의 10,240 + 960 롤아웃에서 의심 0 건). 낮음 셋 (자체 시험 잠금 · 판정 줄의 경고 수 · 문서 시제) 반영 — 대조 세트 93 사례의 결과가 반영 전과 같음 |

**한계 (결과 보고에 적는다).** 서명을 남기지 않는 모델 실행 쪽 고장 (롤아웃 약 6% 를 조용히 0 점 → "구분됨" · 종료 코드 0) · 여러 턴 가운데 뒤쪽 턴만 빈 응답 ·
롤아웃의 3 ~ 10% 에 몰린 짧은 고장 · 잡음 상한은 한 번 실현된 값 · 고장이 없어도 대조 때문에 다섯 풀 중 하나 이상이 보류될 확률 약 23% · 호출 (2) 의 잡음 바닥 미측정 ·
`HANDLER_EXC` 밖 핸들러 버그 예외의 과한 보류 · calendar 밖의 풀은 재채점하지 않음 · 지문이 보지 못하는 것 (FlashInfer JIT 캐시 · compat libcuda).

**결과 (2026-12-17 00:48, CPU 판정 — 측정은 12-16 22:26 ~ 12-17 00:44, sub1 GPU 8 장).** 체인 `nd1216` 의 네 실행이 모두 `DONE rc=0` (실행마다 풀 다섯 × 256 행 × 8 회 = 풀당 2,048 롤아웃). 호출 (1) 종료 코드 0 · **판정 "비교 가능"** · 경고 0 건 · 판단 보류 없음 · 인프라 의심 0 건 · calendar 재채점 불일치 0/2,048 (실행마다) · 서빙 스택 지문 대조함. 호출 (2) 는 종료 코드 3 — 경고는 "같은 모델 대조 없음" 하나뿐이다 (대조 없음 말고 0 건).

| 풀 | MOPD1 (기준 `mopd1a`) | 같은 모델 대조 (`mopd1a` − `mopd1b`) | MOPD2 학생 | 학생 − MOPD1 | 혼합 teacher | teacher − MOPD1 | teacher − 학생 (호출 2) |
|---|---:|---|---:|---|---:|---|---|
| calendar | 0.1841 | +0.0117 ± 0.0142 구분 안 됨 | 0.3174 | **+0.1333 ± 0.0455 구분됨** (오른 83 · 내린 6) | 0.3257 | **+0.1416 ± 0.0493 구분됨** | +0.0083 ± 0.0136 구분 안 됨 |
| 구조화 출력 v4 (`so_v4`) | 0.0317 | +0.0024 ± 0.0107 구분 안 됨 | 0.3062 | **+0.2744 ± 0.0532 구분됨** (오른 169 · 내린 0) | 0.3135 | **+0.2817 ± 0.0534 구분됨** | +0.0073 ± 0.0334 구분 안 됨 |
| IPI (`ipi`) | 0.9688 | +0.0059 ± 0.0105 구분 안 됨 | 0.9927 | **+0.0239 ± 0.0154 구분됨** (오른 37 · 내린 6) | 0.9951 | **+0.0264 ± 0.0152 구분됨** | +0.0024 ± 0.0043 구분 안 됨 |
| IPI 상한 없음 (`ipi_nocap`, ipi 와 같은 행) | 0.9639 | −0.0005 ± 0.0098 구분 안 됨 | 0.9932 | **+0.0293 ± 0.0156 구분됨** (오른 43 · 내린 5) | 0.9937 | **+0.0298 ± 0.0177 구분됨** | +0.0005 ± 0.0059 구분 안 됨 |
| IPI HF 원본 (`ipi_hf`) | 0.9438 | +0.0010 ± 0.0127 구분 안 됨 | 0.9775 | **+0.0337 ± 0.0200 구분됨** (오른 46 · 내린 8) | 0.9834 | **+0.0396 ± 0.0207 구분됨** | +0.0059 ± 0.0063 구분 안 됨 (순열 p 0.0109 > 0.0033) |

- ± 는 Bonferroni 구간의 반폭이다 (m 15, z 2.935; 같은 모델 대조 열만 z 1.96). 재측정 잡음 상한 (대조에서 실측): calendar 0.0259 · so_v4 0.0132 · ipi 0.0163 · ipi_nocap 0.0103 · ipi_hf 0.0137 — 학생 · teacher 의 차는 다섯 풀 모두 그 밖이다.
- 읽는 법: MOPD2 학생은 다섯 풀 모두에서 MOPD1 학생보다 구분되게 높고, 혼합 teacher 와는 어느 풀에서도 구분되지 않는다. ipi 와 ipi_nocap 은 같은 행이라 독립된 증거 둘이 아니다. IPI 세 풀은 기준이 0.94 ~ 0.97 이라 차가 작고 (구간 아래 끝 +0.009 ~ +0.014) 잡음 상한에 가깝다. 호출 (2) 의 "구분 안 됨" 은 "같다" 가 아니고, 그 비교의 잡음 바닥은 재지 않았다.
- 위 "한계" 는 그대로다 — 서명을 남기지 않는 모델 실행 쪽 고장 (롤아웃 약 6%) 은 이 판정이 보지 못한다. calendar · so_v4 의 차 (+0.13 · +0.27) 는 그 크기를 넘고, IPI 의 차 (+0.02 ~ +0.03) 는 넘지 않는다.
- 출력 `$NRL_ROOT/p0_measure/mixed/compare_1216/nd1216_compare_vs_mopd1.out` · `nd1216_compare_student_vs_teacher.out`, 도구 sha256 `bf3d5e11b4c04630`, 실행 디렉토리 `$NRL_ROOT/p0_measure/mixed/nd1216_{mopd1a,student,teacher,mopd1b}`.

### SV1 — SWE-bench Verified 를 컴퓨팅 노드에서 재는 측정 (2026-12-16 정의, `RL_PLAN.md` 결정 121 · 122, `tools/judge_swe_verified.py` · `runs/sv1_run.sh` · `runs/sv1_ctrl.sh` · `tools/sv1_snapshot.py` · `tools/make_swe_verified_controls.py` · `tools/sv1_stub_model.py`)

**무엇을 지키나.** SWE-V 를 외부 호스트 gpu06 (mini-swe-agent + Docker) 대신 컴퓨팅 노드에서 잰다 (사용자 지시 12-16, `KNOWN_ISSUES.md` 12-16). 이 게이트는 두 가지를 지킨다:
① 모델이 낸 명령이 노드를 쓰러뜨리지 못한다 (컨테이너별 메모리 상한 + 노드 중단 조건) ② MOPD2 학생 (`mopd2/hf_s2/hf_step_00120`) 과 MOPD1 학생 (`mopd1/hf/hf_step_00120`) 의
해결률 차이가 고장 · 조건 어긋남이 아니라 모델에서 온 것이다. **하니스가 바뀌므로 gpu06 경로의 값 (MOPD1 학생 12.0) 과는 견주지 않는다** — 두 모델을 같은 경로로 다시 잰다.

**경로 (제공되는 경로).** Gym `swe_agents` (nv-OpenHands CodeAct, 커밋 `5f018005`) + Apptainer SIF + 컨테이너 안 채점 (`swebench.harness.run_local_evaluation`). Gym 학습 설정
`swebench_openhands_training.yaml` 이 `swe_agents_val` 의 검증 데이터셋으로 SWE-bench Verified 를 선언한다 (그 파일은 NVIDIA 내부 저장소에 있어 공개 HF 판에서 같은 형식으로 만든다).
실행기는 SWE E2E 학습 때 쓰던 `runs/eval_swe_student.sh` 그대로다 — 모델은 Pai fleet (GPU 당 vLLM 1 대 + 프록시), 학습 워커가 아니다.
NVIDIA 의 공식 평가 레시피 (`nemotron_recipes/…/swebench-verified.yaml`: nemo-evaluator + AWS 샌드박스, 200 턴 · 10,800 초 · 5 회) 는 클라우드 샌드박스가 있어야 해 쓰지 못한다.

| 항목 | 값 | 근거 |
|---|---|---|
| 과제 | 공개 HF `princeton-nlp/SWE-bench_Verified` test 500 (리비전 `c104f840…`) → `$NRL_ROOT/p0_measure/swe_verified/swe_verified_500.jsonl` (sha256 `a3d76b50…`) | `tools/build_swe_verified_input.py` — Gym 예시 행 (`swe_agents/data/example.jsonl`, 같은 과제) 과 최상위 열 · 메타데이터 · `instance_dict` 문자열이 같음을 빌드 때 대조 |
| 이미지 | Docker Hub `swebench/sweb.eval.x86_64.<id, __→_1776_>` → `$NRL_ROOT/sif/swe/swebench_sweb.eval.x86_64.<…>.sif` | 제공 도구 `examples/nemo_gym/download_swe_images.py` 와 같은 이미지 · 파일 이름 (Gym `_find_container` 의 첫 후보). `tools/apptainer/build_sifs.py` 가 변환 뒤 `/testbed` 를 확인한다 |
| 에이전트 | CodeAct 만 (`PROMPT_MIX=codeact`) · 200 턴 · 1,800 초 · 턴당 8,192 토큰 · T 1.0 · top-p 1.0 · 문맥 131,072 | 실행기 기본값 = 학습 레시피의 한도. Gym 검증 설정의 기본 턴 수는 100 이다 — 200 은 학습 조건에 맞춘 것 |
| 서빙 | prefix cache 켬 + `alpha_vllm_model_swe_8k_direct.yaml` (세션 해시로 엔진 고정) · GDN 상태 fp32 | 같은 실행기 · 동시 128 · 1,800 초에서 캐시 끔 `student_s2b` 는 시간 초과 205/512 (40.0%), 캐시 켬 `student_s2b_pc1` 은 1/512 (0.2%) 였다. 두 실행은 캐시 말고도 조건이 달라 (검토 1 차) 이 차이를 캐시의 효과로 단정하지 않는다 — 처리 속도를 재게 되는지는 규칙 ⑨ 가 실행마다 본다. 캐시 정합은 "PC-S" (11-25, 비트 동일) — 드라이버 교체 뒤 미실행이라 **본 측정 전에 반드시 다시 돌린다** (G1) |
| 동시 수 · 반복 | 128 · 두 모델 모두 두 번 — `m1a → m2a → m1b → m2b` (결정 122 는 기준 모델만 두 번이었고, 검토 3 차 R1 뒤 결정 123 으로 B 도 두 번). B 를 한 번만 재면 판정 줄에 "B 반복 없음" 이 붙어 SV1 판정이 아니다 | 12-01 시작점 평가 (S7) 와 같은 동시 수. 500 롤아웃은 약 65 ~ 75 분 (S7 436 롤아웃 66 ~ 74 분) |
| 메모리 보호 | 컨테이너 프로세스 트리 RSS 32,768 MB 에서 종료 (1 초 간격 감시, 행에 `oom_killed`) · 노드 anon + shmem 1,400 GiB 에서 측정 중단 (`MEM_STOP`, 세션 cgroup 한도 1,836 GiB 아래) | gpu06 사고의 고장 모드. 같은 실행기의 과거 측정 다섯 번에서 컨테이너 17 개가 32.9 ~ 35.6 GB 에서 종료됐고 노드 최대는 164 ~ 273 GiB (호스트 2,015 GiB). **Verified 이미지 계열 (gpu06 에서 368 GB 까지 자란 sympy 포함) 에서는 감시가 죽이는 것을 본 적이 없다 → C7 ⓒ 로 확인한다.** 채점 컨테이너까지 치면 한 노드에 최대 256 개가 뜬다 |
| 노드 | main1 한 노드 (`RAY_HEAD=local` — fleet · Gym 서버 · 컨테이너 전부 main1) | sub1 벤치 체인과 섞이지 않게. S7 이 sub1 한 노드에서 같은 구성으로 돌았다 (128 컨테이너, 노드 최대 273 GiB) |

위 조건은 결정 122 (2026-12-16) 로 확정됐다. `tools/judge_swe_verified.py` 의 `EXPECT` · `EXPECT_SNAP` 과 `runs/sv1_run.sh` 의 고정값이 이 표다 (기준선 뒤에는 바꾸지 않는다).

**판정 규칙 — 정본은 `tools/judge_swe_verified.py` 머리말 (실행 전에 적음, 12-16 검토 1 차 ~ 3 차 뒤 고침).** 조건 대조 · 과제 단위 짝 부트스트랩은 S7 의 `compare_start_eval.py` (세 차례 검토) 와 같은 정의다.
- 머리 숫자 = 해결 행 / 500 (무효 · 시간 초과 · 메모리 초과 · 채점 미완료는 실패). 턴 · 문맥 한도에 걸린 행도 낸 패치가 채점을 통과하면 해결이다 (SWE-bench 표준). 비교 = 같은 과제 짝의 Δ 와 95% 구간 — 0 을 빼면 "구분됨", 단 ⑯ 과 결론이 같을 때만이다. 반복 1 회의 95% 반폭은 약 2.2 ~ 3.9 pt 로 예상한다 (검토 2 차의 재계산 — 그보다 작은 차이는 "구분 안 됨").
- **채점됨** = 패치를 낸 행에서 `final_eval_time` > 0 · `final_eval_apptainer_spinup_time` ≥ 0 · 채점 메모리 · 시간 초과 아님. 못 미치면 "채점 미완료" 로 무효 행이다 (실측: 정상 행의 spinup 0.5 ~ 0.8 초, 채점 컨테이너가 죽은 `evalstart_s60` 두 행은 −1.8e9).
- **종료 코드**: 0 = SV1 판정 (구분됨 · 구분 안 됨 · 실행 유효 · 통과) · 4 = SV1 판정 "보류" (⑯) · 2 = 판정 불가 · 3 = 값은 냈지만 SV1 판정이 아니다 (빠진 대조가 있거나 — B 반복 포함 — `--expect` · `--no-snap` · `--engine-ok` 를 썼다). 자동화는 0 만 통과로 본다.
- 판정하지 않고 보고하는 조건 (종료 코드 2). 비율 임계는 합친 값이 아니라 **실행마다** 건다: ① 행 수 · 중복 ② 무효율 2% ③ 실행 로그 ④ 조건 (armed 줄 · 설정 · 적용된 Gym 패치 목록 · 행의 실행 설정 23 항목 · 실행 환경 기록) ⑤ 행이 말하는 서버 설정 · 메모리 감시가 도중에 꺼졌다는 서버 로그 줄 ⑥ 이미지 이름 ⑦ 체크포인트 ⑧ 엔진 분석 ⑨ 시간 초과 5% ⑩ 채점 상태 (resolved/reward · 채점 보고서 `report.json` 대조 · 보고서의 시험 결과로 resolved 를 다시 계산 · 시험 수를 입력과 대조 · 재채점 대조 — 재채점한 패치 글이 그 실행이 낸 패치와 같은지도 본다. 재채점이 원래 채점과 다르거나 끝나지 않은 행은 실행마다 max(2, 패치를 낸 행의 0.5%) 까지 두고 표지 있는 의심 행으로 센다 — 넘으면 판정 불가다. 원래 채점이 끝나지 않았던 행은 어긋남이 아니라 ⑬ 이 센다. 한 재채점 실행을 두 실행에 주면 걸린다) ⑪ 정답 패치 검증 · 음성 대조 (채점이 끝나지 않은 대조 과제는 1% 까지 목록으로 내고 보조 값에서 뺀다 — 넘으면 판정 불가) ⑫ 같은 모델 대조 — 기준 쌍 (`--aa`) 과 B 쌍 (`--bb`) 각각: 해결률의 짝 구간 (**99.5%** — 12-17 검토 5 차 N2 뒤. 그 전의 95% 는 건강한 묶음의 약 10% 를 여기서 판정 불가로 보냈다) 이 0 을 빼거나, ⑮ 의 열 지표 + 편집했는데 빈 패치 · 표지 없는 빈 패치 · 의심 행 합계 가운데 하나가 두 실행 사이에서 다르면 판정 불가 (지표마다 p < 0.002, 열셋을 합쳐 쌍마다 0.026) ⑬ 채점 미완료 1% ⑭ 도구 호출 없는 행 1% · 패치 적용 실패 0.5% (채점된 행 대비) · 편집했는데 빈 패치 5% · 행 수의 상한 넷 (`other` · 건너뜀과 궤적 출력 없음 · git 증인 빈 패치 · 편집 감지가 못 본 CodeAct 패치 행 — 아래 "검토 4 차 뒤 바뀐 규칙" 의 표. 앞 판의 `other` 3% 를 대신한다) ⑮ 무효 · 채점 미완료 · 도구 호출 없음 · other · 시간 초과 · 인프라 오류 문구 (디스크 · 파일 시스템 · 파일 핸들 · 런타임 오류 · fork 실패 — 도구 출력의 머리와 꼬리 6,000 자씩) · 패치 적용 실패 · 표지 있는 의심 행 합계의 비율이 B 와 A 사이에서 다름 (지표마다 Fisher 정확 검정 p < 0.002, 건너뜀 · git 증인 빈 패치까지 열을 합쳐 0.020) ⑰ 실행의 식별자 (`agent_run_id` · `persistent_dir`) 가 한 실행 안에서 · 실행끼리 (에이전트 · 대조 · 재채점) 겹침. ⑱ OpenHands 가 뽑은 패치 (`trajectories/<과제>/output.jsonl` 의 `git_patch`) 와 Gym 행의 패치 (`model_patch`) 가 다른 행 — 한 행이어도 (12-16 밤, 검토 4 차 H1).
- **④ 의 실행 환경 기록** (`tools/sv1_snapshot.py`): 기동기가 실행의 **앞뒤에 한 번씩** 쓴다. 에이전트 실행은 89 항목 (고정 조건 · 실행기와 판정에 쓰는 코드의 해시 · Gym · 하니스 · OpenHands 의 커밋과 미커밋 변경 해시 · vLLM 플러그인 · Gym 플러그인 · 하니스 패치 트리 · 서빙 · Gym venv 의 설치 목록 해시 · 물려받는 환경변수 · 드라이버 · 입력 해시 · 과제별 SIF 의 크기와 수정 시각), 대조 실행 (`runs/sv1_ctrl.sh`) 은 24 항목이다. 끝 기록이 없거나 앞뒤가 다르면 걸린다 (리포 HEAD 는 적기만 한다 — 문서 커밋으로 바뀐다. 코드는 파일 해시와 변경 해시가 본다. 그래서 측정 구간에는 `runs/` · `gym_plugins/` · `gym_patches/` · `harness_patches/` · `vllm_alpha_plugin/` 를 건드리는 커밋 · 새 파일을 두지 않는다). 에이전트 실행끼리 · 대조 실행끼리 대조하고, 에이전트 실행과 대조 실행은 채점 환경 13 항목과 SIF 를 대조한다. 검토 3 차 R5 · R6 뒤: 하니스 변경 해시는 채점 시간 초과가 남기는 실행별 보고서 파일 (`<모델>.<과제>_<숫자>_<8 hex>.json`) 을 빼고 계산하고 그 개수만 따로 적는다 (`note:harness_residue` — 대조하지 않는다) · 하니스 venv 의 설치 목록 해시와 채점이 돈 곳 (`grade:node`) 을 적는다 — 에이전트 실행과 대조 실행 모두 `main1:local` (main1 의 로컬 Ray) 이 아니면 걸린다. 대조 기동기 `runs/sv1_ctrl.sh` 는 그래서 main1 전용이고 Gym 이 띄우는 로컬 Ray 만 쓴다 (앞선 대조 실행은 두 노드 클러스터에서 채점됐다 — 새 기동기로 다시 돌린다).
- **⑯ 민감도 비교 — 판정을 "보류" 로 내리는 조건 (종료 코드 4, 판정 불가가 아니라 판정이다. 12-16 검토 4 차 뒤 다시 씀 — 정본은 도구 머리말).** 판정의 종류 (B 가 높다 · B 가 낮다 · 구분 안 됨) 가 아래 다섯 비교에서 모두 주 비교와 같아야 하고, 하나라도 다르면 "보류" 다 — 거짓 "구분됨" 만이 아니라 가려진 차이 (거짓 "구분 안 됨") 도 본다. ⓐ ⓑ **표지 있는 의심 행** (풀지 못한 행 가운데 무효 · `other` · `oom` · 시간 초과 · 메모리 초과 · 도구 호출 없음 · 인프라 오류 문구 · 패치 적용 실패 · OpenHands 가 건너뜀 · 궤적 출력 없음 · git 증인 빈 패치, 그리고 재채점이 뒤집은 행) 과 **편집했는데 빈 패치 행** (12-17 검토 5 차 N1 뒤에 더함 — 편집에 성공했고 마지막 편집 뒤에 되돌림이 없는데 패치가 빈 행) 을 그 과제의 상대편 해결률로 바꾼 값 — B 쪽, A 쪽. ⓒ ⓓ 같은 행을 빼고 남은 행으로 낸 과제별 해결률 — B 쪽, A 쪽. ⓔ **표지 없는 빈 패치** 의 비율이 더 높은 쪽의 초과분이 전부 "풀었을 행의 패치가 조용히 빈 것" 이라는 최악의 가정 — 주 비교의 구간을 그 비율 차이만큼 옮긴다. 앞 판은 빈 패치 행도 행마다 상대편 해결률로 바꿨는데, 빈 패치는 대부분 모델의 행동이라 바꾼 쪽이 늘 올라가고 (건강한 비교가 보류로 간다) 풀린 행이 빈 고장은 덜 되돌린다 (검토 4 차 H2 의 거짓 "구분됨" 7/14) — 그래서 수의 차이만 쓴다. 그 값은 참고로만 낸다. 모델의 행동으로 생긴 의심 행 · 빈 패치 수의 차이가 실제 차이의 일부일 때도 보류가 된다. 보류의 이유가 ⓔ 뿐이면 판정 줄에 그렇게 적는다. **늘 보수적인 것은 아니다 (검토 5 차 N1).** ⓔ 는 빈 패치 수의 순 차이만 보므로, 한쪽 모델의 두 실행에 난 조용한 손실이 상대편의 행동 빈 패치와 같은 수면 0 이 된다. 그 손실 행에 편집 흔적이 남는 경우는 12-17 부터 ⓐ ~ ⓓ 가 행마다 본다 (아래 "검토 5 차 뒤 바뀐 규칙"). 편집 흔적도 git 증인도 남기지 않고 상쇄된 손실은 이 도구가 못 본다.
- 임계의 출처 — 같은 실행기의 과거 측정 다섯 번 (`student_s2b_pc1` · `evalstart_s00` · `s35` · `s60` 등): 무효 0 ~ 0.7% · 채점 미완료 0 ~ 0.5% · 도구 호출 없음 0 ~ 0.2% · other 0.2 ~ 2.5% · 시간 초과 (캐시 켬) 0 ~ 1.8% · 인프라 오류 문구 0.2 ~ 1.4% (대부분 모델이 돌린 시험의 `Too many open files`). ⑨ 의 5% 는 1.8% 와 40% 사이에 둔 임의 상수다. 검토 3 차 뒤 더한 지표를 같은 네 실행 (`evalstart_s00` · `s35` · `s60` 각 436 행 · `student_s2b_pc1` 512 행) 에서 판정 도구의 읽기 함수로 쟀다 (12-16): 패치 적용 실패 0/1,599 (채점된 행 — **측정값이 아니다**: 이 실행들의 SWE-rebench 처리기는 `git apply … || true` 뒤 `patch_successfully_applied: True` 를 고정으로 쓴다 — Gym `swe_agents/app.py` `SWERebenchDatasetProcessor` 981 · 1050 · 1079 줄, 검토 4 차 H6. Verified 의 처리기는 그 표지를 실제로 쓴다 — 대조 `sv1_gold4` · `sv1_noop3` 에서 적용 실패 0/1,000 (정답 패치와 표지 파일 패치라 모델 패치의 바닥값은 아니다). 모델 패치의 적용 실패가 보고서의 `False` 로 남는지 보고서 없는 채점 미완료 (⑬) 로 남는지는 G2 · G3 에서 처음 본다 — 어느 쪽이든 실행별 임계에 걸린다) · 표지 없는 빈 패치 4.8 ~ 18.1% · 편집했는데 빈 패치 0.0 ~ 2.3% (12-16 밤의 새 분류로 다시 잰 값 — 한도에 걸린 빈 패치를 더하고 건너뜀 · git 증인 행을 뺐다. 모델의 행동인지 고장인지는 행만으로 가르지 못한다 — 앞 판의 "전부 모델의 행동" 은 근거 없는 단정이었다) · `/testbed` 편집 0 · 인프라 오류 문구 (넓힌 뒤) 0.4 ~ 1.8% (전부 미해결) · 표지 있는 의심 행 합계 2.1 ~ 6.0% · 의심 행 전체 9.4 ~ 13.5%. 적용 실패 0.5% 는 0/1,599 의 95% 상한 (0.19%) 위에, 편집했는데 빈 패치 5% 는 최댓값 2.1% 의 약 2.4 배에 둔 임의 상수다 (12-17 에 되돌림 규칙을 좁힌 뒤 같은 네 실행의 값은 0.5 ~ 2.5%, CodeAct 부분 0/188 ~ 6/177 = 3.4% 다 — 상수는 그대로 두었고 최댓값의 약 1.5 배가 됐다. 참 비율이 3.4% 인 500 행 실행이 25 행을 넘을 확률은 약 2% 다). 재채점 허용 max(2, 0.5%) 는 정답 패치를 같은 과제에 두 번 채점해 결과가 갈린 과제가 0/761 (95% 상한 0.39%) 인 데서 왔다. **이 네 실행은 Verified 가 아니라 학습용 과제다 (저장소 배치가 다르다) — Verified 에서의 값은 G2 · G3 에서 처음 나온다.**
- **검토 4 차 뒤 바뀐 규칙 (12-16 밤, 본 측정 전에 고정 — 정본은 도구 머리말 ⑭ · ⑱ · ⑯ 과 `P0`).** 고정 비율 대신 **행 수의 상한** 을 쓴다: 참 비율이 과거 건강한 실행의 최댓값 `P0` 일 때 넘을 확률이 0.5% 이하인 가장 작은 수 (`binom_cap`). 바닥값은 과거 실행 넷 (1,820 행) 과 그 CodeAct 부분 (741 행) 을 새 읽기 함수로 다시 잰 것이다 (`/tmp/claude-1100/s/760063835341/scratchpad/sv1_r5/base_v5.py`):

| 지표 | 과거 값 (실행 넷 · CodeAct 부분) | `P0` | 500 행 실행의 상한 | 걸리면 |
|---|---|---|---|---|
| `agent_error_kind` = other (H4) | 0.0 ~ 3.2% (최대 CodeAct 6/188) | 3.2% | 27 행 | 판정 불가 |
| OpenHands 가 건너뜀 · 궤적 출력 없음 (H1) | 0.0 ~ 1.8% (최대 9/512) | 1.8% | 17 행 | 판정 불가. 상한 아래의 행은 표지 있는 의심 행 |
| 마지막 git 관찰에 고친 것이 보였는데 빈 패치 (H2 의 증인) | 0 ~ 0.53% (합쳐 3/1,820, 최대 CodeAct 1/188) | 0.54% | 8 행 | 판정 불가. 상한 아래의 행은 표지 있는 의심 행 |
| 편집 감지가 못 본 CodeAct 패치 행 (H5) | 0.0 ~ 1.2% (최대 2/171) | 1.2% | 패치 행 250 이면 8 행 | 판정 불가 |
| 표지 없는 빈 패치 | 4.8 ~ 18.1% | 18.1% | 113 행 | "SV1 판정 아님" 꼬리 |
| ⑱ OpenHands `git_patch` ≠ 행 `model_patch` | 0/1,796 (궤적 출력에 `git_patch` 가 있는 행 전부) · 가짜 모델 대조 16/16 같음 | — | 0 행 | 한 행이어도 판정 불가 |

  건너뜀은 `trajectories/<과제>/output.jsonl` 의 `test_result.skipped` 로 읽는다 (재시도 끝에 OpenHands 가 과제를 건너뛰면 오류 표지 없이 빈 패치 · 이력 0 으로 남는다 — 과거 실행 넷에서 3 · 1 · 4 · 9 행). git 증인은 에이전트 자신의 마지막 `git status` · `git diff` 출력에 고친 것이 보였고 그 뒤에 작업 트리를 바꿀 사건 (편집 · 되돌림 · 파일 쓰기 · 지움 · 모르는 도구) 이 없는 행이다 — 패치를 낸 행의 39 ~ 62% 에만 있어서, 실행마다 그 비율과 검출 한계를 적는다 (500 행 · 상한 8 일 때 증인 행이 90% 확률로 상한을 넘는 손실 행 수: 증인 비율 62% 면 18 · 50% 면 24 · 39% 면 31). 증인이 하나도 없는 실행은 "SV1 판정 아님" 꼬리가 붙는다. 건강한 실행 넷이 이 네 상한에 하나도 안 걸릴 확률은 참 비율이 `P0` 이하일 때 92% 이상이다 (1 − 0.995¹⁶). `P0` 는 Verified 가 아닌 과제 · 프롬프트 틀 셋이 섞인 실행에서 왔다 — Verified 의 값은 G2 · G3 에서 처음 나온다 (상한은 그 뒤에 바꾸지 않는다). ⑧ 해제의 "간격" 조건은 누계가 늘었는가에서 **부하 대비 속도** 로 바꿨다 (H3 — 그 간격의 생성 속도 ≥ 평소 속도 × 0.25 × min(1, 그 간격의 부하 / 평소 부하)). 가짜 모델 대조와 16 행 스모크에는 편집 감지 범위 · 증인 검출력 규칙을 쓰지 않는다 (가짜 모델은 셸 명령으로 패치를 넣는다 — 실제 대조 `sv1_c7_mix3` 가 그 규칙에 걸리는 것을 설치 전 대조에서 찾아 뺐다).
- **검토 5 차 뒤 바뀐 규칙 (12-17 아침, 첫 본 측정 실행 `m1a` 가 끝나기 전에 고정 — 결정 124. 정본은 도구 머리말 ⑫ · ⑭ · ⑯).** ① ⑯ ⓐ ~ ⓓ 가 바꾸거나 빼는 행에 **편집했는데 빈 패치 행** 을 더했다 — ⓔ 가 수의 순 차이만 보아 상쇄되던 손실을 행마다 본다. 건강 지표의 "표지 있는 의심 행 합계" (⑮ ⑫) 에는 넣지 않았다 (모델마다 다른 행동일 수 있어 비율 차이는 적기만 한다). ② "편집했는데 빈 패치" 의 되돌림 조건을 "어디서든 한 번" 에서 **"마지막 편집 뒤"** 로 좁혔다 — 한 명령 안에서는 마지막 되돌림과 마지막 편집의 자리로 순서를 정한다. ③ ⑫ 의 짝 구간을 95% 에서 **99.5%** 로 넓혔다 (다른 점검의 거짓 경보 예산 `CAP_Q` 와 같게). 한 실행에만 난 고장의 주 검출은 ⑫ 의 지표 검정 (열셋) 이고, 짝 구간은 지표를 남기지 않는 고장의 뒷받침이다 — 500 과제에서 가를 수 있는 두 실행의 차이가 약 ±4.5 pt 에서 ±6.5 pt 로 커진다. ④ 다시 재기를 "네 실행 전부 · 한 번 · 새 묶음이 최종" 으로 고정했다 (위 "실행 전에 적어 두는 처리"). 실행별 임계 · 상한의 값은 바꾸지 않았다.
- 빠진 대조는 판정 줄에 "… 없음" 꼬리로 붙고 종료 코드가 3 이 된다 (정답 패치 검증 · 음성 대조 · 같은 모델 대조 · B 반복 · 재채점 대조 · 실행 환경 기록 대조 · 엔진 분석 수동 해제 · 조용한 패치 손실의 증인 검출력 없음 · 표지 없는 빈 패치 비율이 과거 범위 밖 — 뒤의 둘은 12-16 밤에 더했다). **SV1 의 판정은 꼬리가 하나도 없는 것만이다 (종료 코드 0 또는 4).**
- 측정 순서: SIF 를 main1 에서 한 번 읽어 데움 → G1 → G2 → MOPD1 (`m1a`) → MOPD2 (`m2a`) → MOPD1 (`m1b`) → MOPD2 (`m2b`) (결정 122 · 123). 실행마다 끝나면 다음 실행 전에 `check` 와 재채점 (`make_swe_verified_controls.py regrade` → `runs/sv1_ctrl.sh`, CPU) 을 돌린다. 에이전트 실행은 전부 `runs/sv1_run.sh <tag> <ckpt> <input>`, 대조 실행 (정답 패치 · 음성 · 재채점) 은 전부 `runs/sv1_ctrl.sh <tag> <input>` 으로 띄운다 — 고정 조건을 주고 실행 환경 기록을 앞뒤에 남긴다.
- 최종 호출: `compare --a <m1a>+<m1b> --aa <m1a>,<m1b> --b <m2a>+<m2b> --bb <m2a>,<m2b> --golden <정답 패치 실행들> --noop <음성 대조 실행들> --regrade <m1a>:<r1>,<m1b>:<r2>,<m2a>:<r3>,<m2b>:<r4>`. `--bb` 가 없으면 (B 한 번) 판정 줄에 "B 반복 없음", 종료 코드 3 이다.

**실행 전에 적어 두는 처리 (검토 2 차 N2 · N4 · N7).**
- **한도에 걸린 실행** (② ⑨ ⑬ ⑭ · ⑮ · ⑫) 과 **"보류"**: 임계 · 한도 · 조건은 첫 본 측정 뒤에 바꾸지 않는다. 그 실행을 같은 조건 · 새 tag 로 다시 재는 것만 대응이다 (GPU 실행이라 보고 뒤 사용자 승인). 다시 잰 실행이 앞 실행을 대신한다 — 둘 중 고르지 않는다. 고장 없는 묶음이 판정을 못 받는 비율은 아래 표다 (검토 2 차의 "약 5 ~ 8%" 추정을 대신한다 — 검토 5 차 N2). **⑫ 에 걸리거나 "보류" 가 났을 때 (12-17 07:57 에 다시 적음 — 검토 5 차 N3. 첫 본 측정 실행 `m1a` 가 끝나기 전이다).** 같은 체크포인트의 두 실행이 구분되거나 (⑫) 판정이 보류면, 어느 실행 · 어느 모델이 고장인지 고르지 않는다 — 다시 잰다면 **네 실행 (MOPD1 두 번 · MOPD2 두 번) 을 전부** 같은 조건 · 같은 순서 · 새 tag 로 **한 번만** 다시 잰다 (사용자 승인 뒤). 새 묶음의 결과가 최종이다 — 앞 묶음과 섞거나 둘 중 고르지 않고, 두 번째 재측정은 없다. 그래도 판정이 안 나오면 값과 한계를 "SV1 판정 아님" 으로 보고한다. 한 실행만 실행별 상한 (② ⑨ ⑬ ⑭ ⑱) 이나 엔진 분석 (⑧) 에 걸렸으면 그 실행만 한 번 다시 잰다 (다시 잰 실행도 걸리면 더 재지 않는다). 다시 재지 않으면 값은 "SV1 판정 아님" 으로 한계와 함께 보고한다.

  | 건강한 묶음이 SV1 판정을 못 받는 경로 | 비율 | 출처 |
  |---|---|---|
  | ⑫ 의 짝 구간 (기준 쌍 · B 쌍 가운데 하나) | 95% 구간 9.3 ~ 10.3% → **99.5% 구간 0.3 ~ 0.8%** (구간 폭의 평균 9.0 → 12.9 pt) | 모의 960 회 × 조건 넷 (12-17, 과거 실행 셋의 과제별 해결률을 500 과제로 다시 뽑음 · 검증자 5 차의 모형) |
  | ⓔ 만으로 보류 — 두 모델의 빈 패치 비율이 같을 때 | 진짜 차이 0 이면 7.0% · 진짜 향상 +3 pt 면 20.2% | 같은 모의 (빈 패치 바닥 7% 가정) |
  | ⓔ 만으로 보류 — B 의 빈 패치가 2 pt 적을 때 | 진짜 차이 0 이면 24.6% · 진짜 향상 +3 pt 면 35.4% | 같은 모의. 모델의 행동 차이가 보류로 가는 경우다 — 판정 줄에 "이유는 ⓔ 뿐" 으로 적힌다 |
  | 실행별 행 수 상한 (⑭ 의 넷) | 지표 · 실행마다 0.5% 이하 | 상한의 정의 (`binom_cap`) |
  | 실제 궤적 218 행 틀의 건강한 묶음 아홉 | 판정 불가 1 · "구분 안 됨" 8 (12-17 수정 앞뒤 같음) | 4 차 격자의 H 줄 |

  모의는 표지 있는 의심 행과 편집했는데 빈 패치 행 (ⓐ ~ ⓓ) 을 넣지 않은 모형이다 — 그 몫은 실제 궤적 격자가 본다.
- **에이전트 경로의 양성 대조 (C7 ⓐ) 는 G3 의 필수 선행이다.** 가짜 모델이 정답 패치를 적용하고 끝낸 과제의 채점이 같은 과제의 정답 패치 검증 (C3) 과 같아야 한다 (`judge_swe_verified.py stub --mode mix --golden <C3 tag>` 종료 코드 0). 패치가 조용히 비는 경로 고장은 두 모델을 함께 0 으로 눌러 거짓 "구분 안 됨" 을 만든다 — 모델 간 대조로는 안 보이고 이 대조만 본다.
- **⑧ 엔진 분석의 수동 해제 (`--engine-ok <tag>`)** 는 아래 두 문구에 한한다. 판정 도구가 선행 조건을 기계로 본다 (`engine_release` — 검토 3 차 R3): ⓐ 분석기의 문제 줄이 전부 아래 두 문구다 ⓑ `fleet_metrics.tsv` 가 그 기전과 맞는다 (표의 "기계로 보는 조건") ⓒ 분석기가 건너뛴 캐시 적중률 판정이 통과다 (덮은 비율 0.8 ~ 1.02 · H ≥ 0.92 · P_hi − 0.002 ≤ H ≤ P_hi + 0.005 — 분석기와 같은 기준). 하나라도 못 채우면 `--engine-ok` 를 줘도 판정 불가다. 엔진 로그로 보는 조건은 사람이 확인해 보고한다. 해제한 판정은 종료 코드 3 이다 (꼬리 "엔진 분석 수동 해제" — SV1 판정이 아니다. 그 값을 결정에 쓸지는 해제 근거와 함께 보고해 사용자가 정한다). 분석기 (`tools/analyze_swe_cache_run.py`) 는 과거 정상 실행 넷 가운데 둘에서 종료 코드 2 를 냈다 (`KNOWN_ISSUES.md` 12-01 의 오탐 둘). 분석기를 고치는 것은 측정 방식 변경이라 승인 대상이다 (2026-12-16 17:23 질문, 답 대기).

| 분석기 문구 | 오탐의 기전 (12-01 독립 검증 "확인") | 기계로 보는 조건 (`engine_release`) | 사람이 엔진 로그로 확인해 보고하는 조건 |
|---|---|---|---|
| `<포트>: 정지 의심 <N>s` (`/metrics` 표본 간격 분기) | 60 초 수집 표본 하나의 누락 | 문구의 시간 (± 2 초) 과 같은 120 초 초과 표본 간격이 그 엔진의 지표에 있다 · 그 간격에 생성 누계가 늘었거나 간격 끝의 실행 + 대기 요청이 0 이다 · 요청이 남아 있었다면 간격 뒤로 누계가 는다 · 누계가 준 적이 없다 (재기동 아님) | 그 간격 안에 그 엔진 로그의 10 초 통계 줄이 있고 생성 속도가 0 보다 크다 · 통계 줄이 빈 구간은 실행 · 대기 요청이 0 이다 (유휴 억제) |
| `<포트>: 정지 의심 — 만부하 구간에서 누계가 <N>s 동안 그대로다` | 첫 물결이 런타임 연결에 묶인 동안 세션 해시 배정으로 그 엔진이 빔 | 생성 · 프롬프트 누계가 300 초 넘게 그대로인 구간마다 그 엔진의 실행 + 대기 요청이 표본 내내 0 이다 · 누계가 준 적이 없다 | 구간 뒤 그 엔진 첫 요청의 클라이언트 지연이 다른 엔진의 첫 요청 범위 안이다 (차가운 엔진의 첫 요청 교착이 아님 — 엔진 로그의 첫 추론 시각과 맞춘다) |

그 밖의 문구 (fleet 정지 의심 · 느린 엔진 · 재기동 · 캐시 깨짐) 와 조건을 하나라도 못 채운 경우는 해제하지 않는다 — 그 실행을 다시 잰다. 과거 실행 대조 (12-16, 고치지 않은 분석기): 종료 코드 2 를 냈던 `evalstart_s35` ("8000: 정지 의심 128s", H 0.9725 · P_hi 0.9706) 와 `evalstart_s60` ("8003 … 466s" · "8005 … 333s", H 0.9621 · P_hi 0.9586) 는 기계 조건을 채운다 (`s00` · `student_s2b_pc1` 은 종료 코드 0). 고장을 넣은 사본 다섯 — 바쁜 채로 누계가 그대로 · 간격 뒤 멈춤 · 누계 초기화 · H 를 0.9500 으로 · "fleet 정지" 줄 추가 — 은 전부 거부된다 (5/5).

**단계와 결과.**

| 단계 | 내용 | 잡는 결함 | 결과 |
|---|---|---|---|
| C1 과제 파일 | 빌드 때 Gym 예시 행과 대조 | 스키마 어긋남 | 500 행 · 대조 통과 (12-16) |
| C2 이미지 | 변환 + `/testbed` 확인 + `--verify` | 누락 · 손상 · 이름 어긋남 | **통과** — 변환 12-16 15:48 ~ 19:08 (Docker Hub 익명 풀 한도 — 출구 IP 마다 시간당 100 — 에 걸려 17:1x 부터 노드별 샤드 둘, 시간당 90 씩), 500/500 · 실패 기록 0. `build_sifs.py --verify` (19:08, 44 초): 있음 500/500 · 내용 확인 통과 500 · 실패 0 · Gym 조회 이름과 어긋남 0 (출력 `$NRL_ROOT/p0_measure/swe_verified/sif_verify_500.out`). 내용 확인은 squashfs 목록과 `/testbed` 존재까지다 — 데이터 블록 손상은 정답 패치 검증 (C3) 이 본다 |
| C3 채점 양성 대조 | 정답 패치를 같은 컨테이너 · 같은 채점기로 (`make_swe_verified_controls.py golden` → `runs/sv1_ctrl.sh`, CPU) | 우리 환경에서 정답도 0 점인 과제 · 채점 경로 고장 | 1 차 `sv1_gold1` (앞뒤 기록 있음, 12-16 18:10 ~ 18:27, rc 0) **362/368**. 실패 여섯: `astropy__astropy-7606` (P2P 1 건 `test_compose_roundtrip[]` — pytest 는 통과인데 하니스의 로그 파서가 실패로 읽음) · `django__django-10097` (F2P 7 건, 전부 `auth_tests.test_templates.AuthTemplateTests`) · `psf__requests-1724` · `-1766` · `-1921` · `-2317` (외부 서비스를 부르는 시험 `test_mixed_case_scheme_acceptable` 등 1 ~ 5 건 — 네트워크에 기대는 시험이라 실행마다 달라질 수 있다). 여섯 다 머리 숫자의 분모에 두고 보조 값에서만 뺀다. 기록 없는 앞선 실행 (`golden_verified_pilot1` 16/16 · `golden_verified_b1` 136/138) 은 판정에 쓰지 않는다. **2 차 `sv1_gold2`** (12-16 18:55 ~ 18:59, 1 차 뒤에 변환된 125 과제: sympy 68 · sphinx 32 · scikit-learn 18 · pytest 7, rc 0, 앞뒤 기록 같음): 124/125. 실패 1 = `sphinx-doc__sphinx-9711` — 패치는 적용됐고 시험 출력은 `1 passed` 인데 하니스의 로그 파서가 고쳐져야 할 시험 1 건 (`tests/test_extension.py::test_needs_extensions`) 을 실패로 읽는다 (astropy-7606 과 같은 종류, 분모에 둔다). **3 차 `sv1_gold3`** (12-16 19:26, 마지막 7 과제 sympy): 7/7. **첫 채점 합 493/500** (실패 7 — 위 일곱 과제). **재현성 `sv1_goldrep1`** (12-16 19:29 ~ 19:41, 500 과제를 한 번 더, 옛 기동기): 493/500 · 첫 채점과 결과가 다른 과제 0/500. **새 기동기 재실행 `sv1_gold4`** (12-16 20:37 ~ 20:52, main1 로컬 Ray · 동시 32, 813 초, rc 0, 앞뒤 기록 같음 24 항목 · `grade:node` = `main1:local`): **493/500** · 채점됨 500 · 보고서의 패치 적용 500 · 재계산 어긋남 0 · 실패는 같은 일곱 과제 · 앞선 세 묶음 (첫 채점 · `sv1_goldrep1`) 과 결과가 다른 과제 **0/500**. 같은 패치를 세 번 채점해 (두 노드 2 회 · main1 한 노드 1 회 — 한 노드 때 관측한 load 평균 326, 220 코어) 갈린 과제가 없다. 기동기 점검 `sv1_gold3c` (7 과제) 7/7. **판정에 쓰는 정답 패치 실행은 `sv1_gold4` 다** (앞선 실행은 두 노드에서 채점됐고 기록 항목이 적다 — 검토 3 차 R6) |
| C4 채점 음성 대조 | 아무것도 고치지 않는 패치 (새 파일 하나 추가) 를 **전 과제에** (`make_swe_verified_controls.py noop` → `runs/sv1_ctrl.sh`) | 무엇을 넣어도 1 점을 주는 채점기 (검토 1 차: 한 리포 16 과제로는 부족) | 1 차 `sv1_noop1` (12-16 18:59 ~ 19:23, 이미지가 있던 496 과제, rc 0, 앞뒤 기록 같음): 미해결 495 · **해결 1** · 패치 적용 495/496. ① `django__django-7530` 이 고치지 않은 패치로 해결 — 과제의 고쳐져야 할 시험 목록이 `test_squashmigrations_initial_attribute` 하나인데 이 시험은 고치기 전에도 통과한다 (보고서: F2P 1 통과 · P2P 59 통과). 데이터셋의 성질이다 — 패치를 내기만 하면 풀린다. 분모에 두고 보고에 적는다 (0.2%, 한도 `noop_pass` 아래). ② `scikit-learn__scikit-learn-14710` 은 채점이 시험 시간 한도 1,200 초에 걸려 보고서가 없다 (보상 0, 채점 미완료). 같은 과제의 정답 패치 채점은 853 초에 통과했다 (`sv1_gold1`) — 이 과제의 시험 파일은 이 노드에서 한도 가까이 걸린다. **판정 규칙에 준 영향 (검토 3 차 R4 로 닫음)**: 음성 대조에 채점이 끝나지 않은 과제가 하나라도 있으면 (⑪), 재채점이 원래 채점과 한 행이라도 다르면 (⑩) 판정 불가이던 규칙은 부하에 따라 한도를 넘나드는 과제 하나로 거짓 판정 불가를 낸다 → ⑪ 은 1% 까지 목록으로 · ⑩ 은 실행마다 max(2, 0.5%) 까지 (위 판정 규칙). 파일럿 `golden_verified_negctl1` (16/16 보상 0.0, 기록 없음) 은 판정에 쓰지 않는다. 남은 4 과제 `sv1_noop2` (12-16 19:27): 4 행 해결 0. **새 기동기 재실행 `sv1_noop3`** (12-16 20:52 ~ 21:07, 500 과제 한 번에, main1 로컬 Ray · 동시 32, 861 초, rc 0, 앞뒤 기록 같음): 채점됨 **500/500** · 보고서의 패치 적용 500 · **해결 1** (`django__django-7530` — 위와 같은 데이터셋 성질, 0.2%) · `scikit-learn-14710` 도 이번에는 한도 안에 채점됐다 (미해결). **판정에 쓰는 음성 대조는 `sv1_noop3` 다** |
| C5 판정 도구 | 자가 시험 (합성 실행에 고장 하나씩) + 과거 실측 대조 | 고장 난 실행에 판정을 내는 도구 | **171/171 기대대로** (12-16 20:2x — 검토 3 차 뒤 더한 사례: B 한 번이면 종료 코드 3 · 한 B 실행에만 난 표지 없는 빈 패치 / 편집했는데 빈 패치 → ⑫ 판정 불가 · 두 B 실행에 똑같이 나면 ⑯ 보류 · 두 B 실행의 패치 적용 실패 → ⑭ + ⑮ · 표지 있는 의심 행이 진짜 차이를 가린 3 차의 사례 (28/1000 대 70/1000) → ⑮ 판정 불가 · 재채점 한 행 뒤집힘은 표지만 · 세 행은 판정 불가 · 재채점 실행을 두 실행에 주면 걸림 · 엔진 해제 선행 조건 아홉 · 채점 노드가 `main1:local` 이 아니면 걸림 · 하니스 잔재 파일 수는 기록 대조에서 뺌 · 스모크의 `/testbed` 편집 + 빈 패치). 앞 판 144/144 (12-16 18:10, 검토 1 차 · 2 차의 고장 사례 포함: B 또는 A 한쪽의 인프라 의심 행에 기댄 "구분됨" → 보류 · 끝 기록 없음 · 앞뒤 기록 다름 · 대조 실행과 채점 환경 다름 · 시험 결과와 resolved 어긋남 · 식별자 겹침 · 다른 패치의 재채점 · 꼬리가 있으면 종료 코드 3). 검토 2 차의 실제 행 형식 재현 (`evalstart_s35` + `s00` 대 고장을 넣은 `s60`, k 4): 고장 없는 B −3.25% (95% −7.53 ~ +1.03) "구분 안 됨" · 무작위 23 행 고장 다섯 시드 → 보류 3 (주 비교 −4.40 ~ −6.00%, 대체 뒤 구간이 0 포함) + ⑭ 판정 불가 2 · 겨냥한 고장 → ⑭ 판정 불가. 대체 값은 검증자의 `impute.py` 와 같다 (−3.07 · −3.78 · −3.12 · −3.58%) **검토 4 차 뒤 (12-17 00:15)**: 자가 시험 **181/181** (새 사례 10: 건너뜀 상한 위 · 아래, 궤적 출력 없음, ⑱, git 증인 상한 위 · 아래, 가려진 향상 → 보류, 빈 패치 수만 다른 진짜 향상 → 판정 유지, 가짜 모델 대조의 면제, 편집 감지가 못 본 본 측정 실행 → 판정 불가). 실제 대조 실행 재판정 (새 도구): `sv1_gold4` 정답 패치 493/500 · 앞선 실행 `sv1_goldrep1` 과 갈린 과제 0/500 · `sv1_noop3` 해결 1/500 · 문제 0 건, `stub` `sv1_c7_mix3` (mix 8/8 · 0/8) · `sv1_c7_mem3` (memhog 5/5) 종료 코드 0 — 앞 판과 같은 결과. 4 차 검토자의 재현 틀 (과거 실제 실행을 218 행 실행 넷으로 나눈 묶음) 로: 고장 없는 12 구성 **12/12 종료 코드 0 "구분 안 됨"** (4 차 때 6/12 판정 불가) · 진짜 향상 (+8.4%) 만 넣고 고장은 넣지 않은 묶음 8/8 "B 가 높다" (시드 4 × 시나리오 이름 둘 — 고장이 없으면 두 시나리오는 같은 자료라 독립 표본은 4 다, `grid_true.out`) · 고장 주입 240 묶음 (한 B 실행 · 두 B 실행 × 거짓 차이 · 가려진 향상 × 8 · 15 · 25 행 × 시드 4 × 다섯 방식: Gym 행만 · OpenHands 패치부터 · 증인 없는 행만 · 한도에 걸린 행 먼저 · 건너뜀) → **종료 코드 0 의 틀린 판정 0** (판정 불가 196 · 보류 39 · 종료 코드 0 은 5 건 전부 가려지지 않은 "B 가 높다"). 엔진 해제: 4 차의 정지 사본 (953 초 · 1 토큰) 은 거부, 유휴 평탄 사본은 해제 (원래 오탐의 모양). 스크립트 · 출력 `/tmp/claude-1100/s/760063835341/scratchpad/sv1_r5/` (`atk5.py` · `run_grid.py` → `grid2.out` · `grid_true.out` · `rf4_base2_v5.final.out` · `eng5.final.out` · `base_v5.final.out` · `ctrl5.final.out` · `stub_*.final.out` · `st7.out` — 전부 설치한 판 (sha256 `f7cc1794f7413641`) 과 같은 바이트로 돌린 것). **12-17 검토 5 차 조치 뒤 (sha256 `9405d8f9b5c51d5e`)**: 자가 시험 **184/184** (새 사례 셋 — 상쇄되는 편집 흔적 손실은 보류 · 둘 다 못 푸는 과제의 편집했는데 빈 패치는 보류 아님 · 되돌림 순서 규칙 열두 행) · 4 차 격자 249 묶음에서 **종료 코드 0 의 틀린 판정 0** (고장 240: 판정 불가 195 · 보류 40 · 가려지지 않은 "B 가 높다" 5, 건강 9 · 진짜 향상 8 은 수정 전과 같음). 수정 앞뒤 비교표는 아래 "독립 검토" 5 차 조치 |
| C6 기동 경로 | `DRY=1 runs/sv1_run.sh` (main1 한 노드, 16 과제) | 로컬 Ray · 컨테이너 기동 · 정리 | **통과** — `sv1_c6_dry1` (12-16 17:20 ~ 17:52, rc 0): 16/16 행 · 실패 파일 0 · 전부 런타임 연결까지 감 (`connect_to_runtime_time` 35 ~ 163 초, 중앙 81) · 모델 주소가 죽은 포트라 전부 1,800 초 시간 초과 (DRY 의 의도) · 메모리 상한 32,768 · 감시 켜짐 · CodeActAgent · 끝의 컨테이너 0 · Gym 서버 0 · FUSE 고아 0. 앞 기록만 있는 옛 기동기로 돌았다 (끝 기록 · 자식 실행은 C7 이 처음 탄다) |
| C7 가짜 모델 대조 | `STUB_URL` 로 고리 전체 (`tools/sv1_stub_model.py` + `runs/sv1_run.sh`, 판정 `judge_swe_verified.py stub`): ⓐ 정답 패치를 적용하고 끝냄 → 같은 과제의 정답 패치 검증과 같은 채점 ⓑ 아무것도 고치지 않는 파일 하나를 만들고 끝냄 → 패치는 그 파일뿐 · 미해결 ⓒ 메모리를 계속 잡는 명령 → `oom_killed` (sympy 이미지 포함, 상한은 고정값 32 GiB 그대로) | 에이전트 → 패치 추출 → 채점의 연결 (SWE-bench 형식의 에이전트 경로는 이 인프라에서 처음) · 채점 보고서 위치 · 메모리 감시가 이 이미지 계열에서 실제로 죽이는가. **ⓐ 는 G3 의 필수 선행** (위 "실행 전에 적어 두는 처리") | ⓐⓑ **통과** — `sv1_c7_mix2` (12-16 18:36 ~ 18:44, 16 과제, rc 0, 앞뒤 기록 같음): 정답 패치를 적용한 8 과제 해결 8 · 정답 패치 검증 (`sv1_gold1`) 과 같음 8/8 · 고치지 않은 8 과제 해결 0 · 16 행 전부 패치 추출 · 채점됨 · 보고서에서 패치 적용 16/16 · 잔재 0 (`stub` 종료 코드 0). 첫 실행 `sv1_c7_mix1` 은 16/16 "패치 없음" 으로 판정 불가였다 — 가짜 모델의 첫 판이 `/testbed` 를 고쳤는데 nv-OpenHands 는 `/testbed` 를 `/workspace/<저장소>__<판>` 으로 하드링크 복사하고 (`instance_swe_entry.sh:35`) 그 사본에서 패치를 뽑는다 (`run_infer.py` `complete_runtime`). 대조 도구의 경로 오류이고 에이전트 경로의 고장이 아니다 (원인이 자명해 진단 절차에서 뺐다). 판정 도구가 빈 패치를 잡는다는 실제 음성 사례가 됐다. ⓒ **통과** — `sv1_c7_mem2` (12-16 18:49 ~ 18:53, 5 과제: astropy · django · matplotlib · scikit-learn · sympy, rc 0, 앞뒤 기록 같음): 5/5 가 `oom_killed` · 오류 종류 oom · 미해결, 최대 메모리 32,840 ~ 33,233 MB (상한 32,768 MB 를 0.2 ~ 1.4% 넘은 자리에서 감시가 죽였다 — 감시 주기 1 초), 서버 로그에 `[MemoryWatchdog:…] OOM: tree RSS … >= 32768MB — killing container` 5 건, 실행 뒤 main1 메모리 사용 110 GiB (기동 전 113), 잔재 0 (`stub --mode memhog` 종료 코드 0). 첫 실행 `sv1_c7_mem1` 은 5/5 가 23.5 ~ 23.9 GB 에서 끝나 판정 불가였다 — 조용한 명령이라 OpenHands 의 bash 도구가 30 초 뒤 명령을 둔 채 돌아왔고 가짜 모델이 바로 끝내 컨테이너가 상한 전에 내려갔다. 명령이 진행 줄을 찍고, 도구가 돌아와도 끝내지 않게 고쳤다 (대조 도구의 오류 — 진단 절차에서 뺐다). **이 대조가 말하지 않는 것**: 30 초 넘게 출력 없이 메모리를 잡는 명령은 도구가 먼저 돌아온다 — 그 뒤에도 프로세스는 컨테이너 안에서 계속 자라므로 감시 대상이지만 (프로세스 트리 RSS), 그 경우를 따로 재지는 않았다. 채점 컨테이너의 메모리 감시도 재지 않았다. **4 차 보강 뒤 재실행** (새 판정 도구 · 새 기록 항목, 에이전트 기록 89 항목): ⓐⓑ `sv1_c7_mix3` (12-16 21:08 ~ 21:14, rc 0) — 정답 패치를 적용한 8 과제 해결 8 · 정답 패치 검증 (`sv1_gold4`) 과 같음 8/8 · 고치지 않은 8 과제 해결 0 · 패치 적용 16/16 · 표지 없는 빈 패치 0 · `/testbed` 편집 0 · 채점 환경 13 항목이 대조 실행 `sv1_gold4` 와 같음 (`stub` 종료 코드 0). ⓒ `sv1_c7_mem3` (21:15 ~ 21:17, rc 0) — 5/5 `oom_killed` · 최대 33,380 MB · 서버 로그의 `MemoryWatchdog … OOM` 5 건 · 잔재 0 (`stub --mode memhog` 종료 코드 0). **한계 (검토 3 차 R8, 그대로 둔다)**: C7 은 가짜 모델에 붙느라 프록시 모델 설정 (`alpha_vllm_model_swe_8k.yaml`) 으로 돈다 — 본 측정의 백엔드 직접 배정 설정 (`…_direct.yaml`) 은 G2 스모크가 처음 탄다 |
| G1 캐시 정합 | "PC-S" `prod` 재실행 (GPU 2 장 · 약 6 분) — 본 측정의 필수 선행 | 드라이버 교체 뒤 캐시 적중 경로의 수치 | **통과** — 12-17 07:30 ~ 07:36 (`pcs_sv1_r1217`, 체인 `r1217`, GPU 0 · 1): `prod` 판정 대상 동일 26 · 다름 0 · 무효 0 · `b1056` 동일 20 · 다름 0 · 음성 대조 `nc_scale` · `nc_bf16` 는 다름 18 (기대대로) · `judge rc=0 · PC-S verdict: PASS` |
| G2 스모크 | MOPD2 학생 · 16 과제 · `judge_swe_verified.py smoke` (패치를 낸 행이 전부 채점됨 · 보고서에서 패치 적용 ≥ 1 · 잔재 0) + 재채점 | 실제 모델의 도구 호출 · 패치 · 채점 · 잔재 | **통과** — `sv1_g2_r1217` 12-17 07:36 ~ 07:53: 16/16 행 (651 초) · 패치 15 · 보고서의 패치 적용 15/15 · 재채점 15/15 같음 · 무효 0 · other 0 · 시간 초과 0 · 건너뜀 0 · 편집했는데 빈 패치 0 · 표지 없는 빈 패치 1 · git 증인 10/15 · 편집 감지가 못 본 CodeAct 패치 행 0/15 · 엔진 분석 종료 코드 0 (적중률 판정 통과. 소량 런이라 정지 · 느린 엔진 검사는 하지 않는다) · 런타임 연결 중앙 63 초 · 해결 1/16 (판정에 쓰지 않는다). 판정은 기동 때 고정한 판 (`f7cc1794f7413641`) |
| G3 본 측정 | 500 × (MOPD1 · MOPD2 · MOPD1 · MOPD2) (결정 123) · 실행마다 `check` + 재채점 · 끝에 `compare` | — | **진행 중 · 첫 실행이 ⑨ 를 넘음** (12-17 08:57: `m1a` 첫 물결 127 행 중 90 행이 1,800 초 한도 — 아래 "본 측정 첫 실행 … ⑨ 속도 한계") — 체인 `r1217`, `m1a` 12-17 07:53 시작. 실행마다의 `check` 는 기동 때 고정한 판으로 돌아 계속 규칙 (결정 124) 의 분류에만 쓰고, 최종 `check` · `compare` 는 네 실행이 끝난 뒤 최종 판으로 다시 돌린다 |

**남은 것 (12-17 07:59).** 결정 124 (12-17): 판정 도구의 재검토를 기다리지 않고 측정을 시작했다 — 체인 `r1217` (main1 GPU 8 장, 07:23 기동). G1 · G2 는 통과했고 G3 의 첫 실행 `m1a` 가 07:53 에 시작됐다. 판정 도구는 5 차의 N1 ~ N3 만 고쳤다 (sha256 `9405d8f9b5c51d5e`, `m1a` 가 끝나기 전에 커밋 — 아래 "독립 검토" 5 차 조치). 6 차 독립 검토를 **한 번** 받는다. "신뢰 가능" 이면 이 판의 `compare` 로 SV1 판정을 내고, 아니면 더 고치지 않고 해결률 · 짝 차이 구간 · 실행별 건강 지표 · 알려진 한계를 "SV1 판정 아님" 으로 보고한다. 본 측정 중 한 실행이 엔진 분석 문구나 실행별 비율 임계 · 행 수 상한에만 걸리면 나머지 실행을 이어서 잰다 (걸린 실행을 다시 잴지는 결과 보고에서 묻는다). 그 밖의 고장 (실행기 실패 · 노드 메모리 중단 · 재채점 실패 · 채점 미완료 · 실행 환경 기록 어긋남) 은 멈추고 보고한다. 옛 판 (`f7cc1794f7413641`) 의 `compare` 종료 코드 0 은 SV1 판정으로 쓰지 않는다.

**결과 (2026-12-18 07:23, 동시 16 · SV1 판정 아님).** 체인 `c16` (결정 125) 네 실행 모두 500 / 500 · 실패 0. 해결 MOPD1 134/1000 = 13.4% · MOPD2 139/1000 = 13.9%, 차이 +0.50 pt (95% −1.61 ~ +2.51) 구분 안 됨. 비교 판정 줄은 "판정 불가" (⑭ 네 실행 전부 · ⑮ 시간 초과 0 대 10) 이고 결정 124 대로 값과 한계로 보고한다. 넷째 실행의 첫 재채점은 재채점 실행기의 로컬 Ray 기동 실패 (`Module DataHead failed to start`) 로 체인을 멈췄고, 같은 명령 · 새 재채점 tag (`sv1_m2b_c16_rg2`) 로 남은 단계를 돌렸다 (`$NRL_ROOT/p0_measure/swe_verified/sv1_resume_c16_m2b.sh`). 수치 · 한계는 `study/benchmark_results.md` §0.8, 원본 출력은 `$NRL_ROOT/p0_measure/swe_verified/gpu_chain_c16.compare.txt`.

**독립 검토.** 1 차 (2026-12-16 16:2x, Opus 5.5 · xhigh, 읽기 전용) **보완 필요**. 높음 3: B 실행에만 난 인프라 고장이 "구분됨" 으로 통과 (합성 재현 −8.00%, 종료 코드 0 — "채점됨" 이 채점 미완료 · 채점 메모리 · 시간 초과 행을 포함) · ② ⑨ 임계가 합친 기준에만 걸림 · 스모크가 채점 미완료 12/16 을 통과시킴. 중간 8: 한도 행 처리의 문서 · 코드 불일치 · ⑧ 엔진 분석기 오탐 · 조건 대조가 코드 상태 · 패치 목록 · `MEM_STOP_GIB` · `GPU_SCOPE` 를 안 봄 · 음성 대조가 한 리포 · 메모리 감시의 Verified 근거 부족 · 캐시 40% 대 0.2% 의 인과 과장 · 첫 실행만 차가운 SIF · 반복 1 회의 반폭 미기재. 조치: 위 규칙 ⑩ ⑬ ⑭ ⑮ · 실행별 임계 · `check` · 재채점 · 전 과제 음성 대조 · 실행 환경 기록 (`runs/sv1_run.sh`) · SIF 데우기 · G1 필수 · 반폭 기재. **⑧ 은 그대로 뒀다** — 분석기를 고치는 것은 게이트 측정 방식 변경이라 승인 대상이다 (걸리면 `KNOWN_ISSUES.md` 12-01 의 진단을 거쳐 사람이 판정). 2 차 검토 전에는 GPU 단계를 띄우지 않는다. 2 차 (2026-12-16 17:2x, 같은 방식의 새 에이전트) **보완 필요**. 1 차의 높음 둘 (실행별 임계 · 스모크) · 한도 행 처리 · ⑩ · 감시 꺼짐 줄은 닫혔고, B 전용 고장은 큰 규모만 닫혔다. 높음 2 — N1: 실행별 임계 아래의 B 전용 인프라 고장 23 행 (other 9 · 도구 호출 없음 4 · 시간 초과 10) 이 실제 행 형식 재현에서 5 시드 중 3 개 "구분됨" (깨끗한 B 는 "구분 안 됨") · N2: ⑧ 분석기가 정상 실행 4 개 중 2 개에서 종료 코드 2 이고 우회 기준이 사전에 없음. 중간 5 — N3: 실행 환경 기록의 빈틈 (vLLM 플러그인 워킹트리 · 서빙 venv · OpenHands · 하니스 트리 · SIF · 물려받는 환경변수) 과 시작 때 한 번만 찍음 · N4: 에이전트 경로 양성 대조가 필수가 아님 · N5: 꼬리 · `--expect` · `--no-snap` 이 있어도 종료 코드 0 · N6: 대조 실행의 조건 미기록 · N7: 한도에 걸렸을 때의 처리가 사전에 없음. 낮음 4 — N8: 인프라 지표 (런타임 연결 · 기동 시간) 미보고 · N9: 채점 보고서의 시험 결과를 다시 계산하지 않음 · N10: 실행끼리 산출물 디렉토리가 겹쳐도 모름 · N11: 문서 수치 (반폭 · other 범위 · 거짓 "판정 불가" 율). 조치: ⑯ (한쪽 방향 대체 — 검증자의 `impute.py` 와 같은 정의이고 같은 값이 나온다. 재현 사례 거짓 "구분됨" 3/5 → 0/5: 셋은 "보류", 둘은 ⑭ 로 판정 불가, 깨끗한 B 는 "구분 안 됨" 그대로) · `--engine-ok` 와 위 해제 조건 · 앞뒤 기록과 항목 추가 (`tools/sv1_snapshot.py`) · `stub` 판정과 C7 ⓐ 필수화 · 종료 코드 3 · `runs/sv1_ctrl.sh` · 위 "한도에 걸린 실행" · 실행별 시간 중앙값 출력 · `tests_status` 재계산 · ⑰ · 수치 정정. 자가 시험 144/144. 3 차 (2026-12-16 18:56 ~ 19:28, 같은 방식 · 새 에이전트) **보완 필요**. 2 차 지적 가운데 N4 · N5 · N7 · N9 · N11 은 닫힘, N3 · N6 은 대부분 닫힘, N1 은 표지 있는 형태만 닫힘, N2 는 열림. **R1 (높음)** B 실행에만 난 **표지 없는 고장** (오류 종류 · 시간 초과 · 인프라 문구 없이 패치만 비거나 적용되지 않는 행) 이 종료 코드 0 의 거짓 "구분됨" 을 만든다 — `suspect()` 와 건강 지표에 패치율 · 적용 실패율이 없고, 재채점 · 정답 패치 · 가짜 모델 대조는 구조상 이런 행을 못 본다. 재현 (검토자, 대조를 다 갖춘 합성): 표지 없는 빈 패치 15 행 → "구분됨 — B 가 낮다" −3.0% (rc 0), 과제 이질성을 넣은 60 시드에서 빈 패치 20 행 → 거짓 "구분됨" 42/60 (깨끗하면 2/60), 진짜 향상을 표지 없는 23 행이 가리면 "구분 안 됨" 50/60 (깨끗하면 15/60). 패치 적용 실패 20 행도 rc 0 "구분됨". 이 부류가 실제로 있다는 근거가 이 게이트의 `sv1_c7_mix1` 이다 (`/testbed` 를 고치면 표지 없이 빈 패치). 과거 실측의 적용 실패는 0/1,599. 최소 수정: 적용 실패율을 실행별 임계와 ⑮ 에 · "끝냈는데 패치가 빈 행" 을 건강 지표와 `suspect()` 에 · 인프라 문구에 런타임 오류를 더하고 꼬리까지 · 근본 대책은 B 도 두 번 재기 (m1a → m2a → m1b → m2b, ⑫ 를 B 에도 — GPU 시간이 들어 승인 대상). **R2 (중간 ~ 낮음)** 임계 아래의 표지 있는 고장이 진짜 차이를 가리면 rc 0 "구분 안 됨" — 의심 행 합계를 Fisher 로 보면 잡힌다 (37/500 대 28/1000, p = 0.00007). **R3 (중간)** ⑧ 엔진 분석기가 과거 정상 실행 4 개 중 2 개에서 rc 2 — 건강한 실행 셋이 다 깨끗할 확률이 약 12% 라 rc 0 에 사실상 닿지 못하고, 수동 해제가 관행이 되면 진짜 정지 검출도 꺼진다. **R4 (낮음 ~ 중간)** 재채점 "한 행이라도 다르면 판정 불가" 가 ⑬ (채점 미완료 1% 허용) 과 어긋나고 불안정한 시험의 한계가 없다 (근거 0/261 의 95% 상한은 행당 1.1%). **R5 (낮음, 지금 걸려 있음)** 하니스 변경 해시가 채점 시간 초과가 남긴 잔재 파일 (`golden_patch_verification.scikit-learn__scikit-learn-14710_….json`) 을 포함해 `sv1_noop1` 의 앞뒤 기록이 다르다 (④). **R6 (낮음)** 하니스 venv 가 해시에 없다 · 대조 실행이 두 노드에서 채점된다 (`run_swe_golden.sh` 가 `main1:6379` 클러스터를 쓴다 — `sv1_gold1` 은 main1 184 · sub1 184, sub1 상태는 기록에 없다. 12-16 확인: `sv1_noop1` 의 sklearn-14710 은 sub1 에서 채점됐다). **R7 (낮음 · 미확인)** 에이전트 셸은 `/testbed` 에서 시작하고 프롬프트는 `/workspace/<저장소>__<판>` 을 준다 — 하드링크 사본이라 `/testbed` 를 고친 것이 패치에 들어가는지가 편집 방식에 따라 갈린다. 실제 모델의 빈도는 G2 에서 처음 드러난다. **R8 (낮음)** C7 · DRY 는 프록시 설정으로 돌아 본 실행의 백엔드 직접 배정 경로를 덮지 않는다 · 에이전트 행의 `tests_status` 재계산은 G2 가 처음이다. 검토자 확인: 자가 시험 144/144 · `sv1_gold1` 368 · `sv1_gold2` 125 행의 재계산 어긋남 0 · 표지 있는 23 행 주입 7 건 중 거짓 "구분됨" 0 (넷 판정 불가 · 셋 보류). 검토자 스크립트 · 출력: `/tmp/claude-1100/s/760063835341/scratchpad/sv1_review3/`. **3 차 뒤 조치 (12-16 19:35 ~ 21:19, 코드 `2a9e2843f`).** R1: 행 표지에 표지 없는 빈 패치 · 편집했는데 빈 패치 · `/testbed` 편집 · 패치 적용 실패 · 넓힌 인프라 문구 (도구 출력의 머리 + 꼬리) 를 더했다. 적용 실패는 실행별 임계 (⑭ 0.5%) 와 ⑮ 에, 빈 패치 계열은 ⑯ 의 의심 행과 같은 체크포인트 쌍의 ⑫ 에 넣었다 (A 대 B 의 ⑮ 에는 넣지 않았다 — 건강한 실행에도 5 ~ 11% 있는 모델의 행동이라 진짜 모델 차이를 고장으로 읽는다). 근본 대책인 B 반복은 사용자가 승인했다 (결정 123) — `--bb` 가 없으면 종료 코드 3 이다. **남는 것**: 두 B 실행에 똑같이 난 표지 없는 고장은 ⑫ 가 못 보고 ⑯ 이 "구분됨" 을 보류로 내릴 뿐이다 (체크포인트를 따라다니는 고장은 모델의 행동과 구조상 가를 수 없다). R2: ⑮ 에 표지 있는 의심 행 합계 (3 차의 재현 사례 28/1000 대 70/1000 은 판정 불가가 된다). R3: `--engine-ok` 는 기계 선행 조건 (`engine_release`) 을 채울 때만 해제한다 — 과거 실행 2 건 통과 · 고장 사본 5/5 거부. 분석기는 고치지 않았다 (승인 대상 · 답 대기) — 해제한 판정은 여전히 종료 코드 3 이고, 그 값의 쓰임새는 사용자가 정한다. R4: ⑩ 을 실행마다 max(2, 0.5%) 까지 · ⑪ 을 1% 까지 (근거: 같은 패치의 세 번 채점에서 갈린 과제 0/500 · 과거 0/261). R5: 하니스 변경 해시에서 실행별 보고서 잔재를 뺐다. R6: 하니스 venv · 채점 노드를 기록하고 대조 기동기를 main1 전용 (Gym 로컬 Ray) 으로 다시 썼다 — 대조를 전부 다시 돌렸다 (`sv1_gold4` · `sv1_noop3` · `sv1_c7_mix3` · `sv1_c7_mem3`). **R7 은 전제가 틀렸다**: Verified 에서 에이전트 셸은 `/testbed` 가 아니라 `/workspace/<저장소>__<판>` 에서 시작한다 (`run_infer.py` `_get_workspace_path` 가 SWE-bench 에 `/workspace/<…>` 를 돌려주고 런타임 초기화가 거기로 `cd` 한다. `sv1_c7_mix2` · `sv1_c7_mix3` 의 첫 도구 출력 작업 디렉토리 16/16 · 16/16) — 모델이 일부러 `/testbed` 경로를 써서 고칠 때만 패치가 빈다. 판정 도구는 `/testbed` 를 고친 행을 세고, 스모크는 그런 행의 패치가 비면 걸린다. R8: 한계로 둔다 (C7 행에 적음). 자가 시험 171/171. **4 차 (12-16 21:21 ~ 21:52, 새 에이전트 Opus · xhigh · 읽기 전용): 보완 필요 — 승인된 구성 (A 두 번 · B 두 번 · 대조 전부 · 꼬리 없음) 에서도 고장 난 묶음이 종료 코드 0 의 거짓 판정을 낸다.** 닫힘: R2 · R4 · R5 · R6 (자가 시험 171/171 재현 · 채점 환경 13 항목이 새 대조 8 기록에서 같음 · 가짜 모델 대조 두 건 재현 rc 0). 일부 닫힘: R1 (한 B 실행에만 난 고장의 거짓 "구분됨" 은 rc 0 으로 나오지 않는다 — 21 건). 열림: R3. 새 반론 — **H1 (높음)**: OpenHands 는 런타임 오류로 과제를 재시도할 때 앞 시도의 모델 기록이 남아 있으면 그 과제를 건너뛰고 빈 패치를 낸다 (`run_infer.py` `process_instance` — `test_result = {git_patch: "", skipped: True, skip_reason: "completions_exist_no_result"}` · `error = None`). Gym 행은 오류 종류 None · `patch_exists` False 로 남고, 판정 도구는 `trajectories/<과제>/output.jsonl` 도 에이전트 로그도 읽지 않아 이 행을 표지 없는 빈 패치 · 편집했는데 빈 패치로 센다. 과거 건강한 실행 넷 모두에 있다 — 3/436 · 1/436 · 3/436 · 9/512 (0.2 ~ 1.8%. 내가 행의 `persistent_dir` 로 다시 세어 같은 값, 전부 오류 종류 None). 위 "새 지표의 바닥값" 의 "편집했는데 빈 패치는 모델의 행동" 은 틀렸다 (18 행 중 3 행 · 표지 없는 빈 패치 121 행 중 13 행이 이 고장). **H2 (높음)**: 표지 없는 빈 패치는 ⑮ 의 A 대 B 지표에도 실행별 상한에도 없고 ⑯ 은 "구분됨" 만 본다. 실제 행 형식의 과거 실행으로 만든 묶음 (실행당 218 행 · 대조 전부 · 꼬리 없음. 고장 없는 기준 "구분 안 됨" −2.91% · 진짜 향상을 넣은 기준 "구분됨" +8.41%) 에 패치만 비우는 고장을 넣은 재현: ⓐ 진짜 향상 + 한 B 실행의 풀린 15 행 → 종료 코드 0 "구분 안 됨" 5/10 ⓑ 진짜 향상 + 두 B 실행 모두 풀린 10 ~ 20 행 → 종료 코드 0 "구분 안 됨" 8/8, 편집 감지가 못 본 패치 행 15 ~ 45 (실행당 빈 패치 최대 26%) → 6/6 ⓒ 차이 없는 구성 + 두 B 실행의 풀린 10 ~ 15 행 → 종료 코드 0 거짓 "구분됨 — B 가 낮다" 7/14. 위 3 차 조치의 "⑯ 이 보류로 내릴 뿐" 은 틀렸다 (대체가 풀린 행을 A 의 해결률로 바꿔 넣어 덜 되돌린다). 500 행 규모에서 이 창의 위치는 미측정. **H3 (중간)**: `engine_release` 의 간격 조건이 "누계가 늘었다" 라 1 토큰만 늘어도 통과한다 (분석기는 평소 속도의 1/4 미만을 정지로 본다) — 고친 지표 사본 1 건이 해제됐다. 건강한 네 실행이 전부 분석기를 통과할 확률은 약 6% (과거 2/4) 라 실제 결정은 거의 늘 종료 코드 3 경로다. **H4 (중간)**: 고장 없는 12 구성 중 6 이 ⑭ other 3% 에 걸려 판정 불가였다 (과거 other 율 2.1 ~ 2.5% — 500 행 실행 하나가 걸릴 확률 0.05 ~ 0.19, 넷 중 하나라도 0.18 ~ 0.57. 위 "약 5 ~ 8%" 추정보다 크다). ⑫ 에 걸렸을 때 쌍의 어느 실행을 다시 잴지 정해 두지 않았다. **H5 (중간)**: 편집 감지가 패치를 낸 행의 31 ~ 40% 를 못 본다 (here-doc · 리다이렉트 · python 쓰기 — 과거 실행은 프롬프트 틀이 섞여 있다. CodeAct 만의 값은 미측정). **낮음**: H6 적용 실패 0/1,599 는 측정값이 아니다 (과거 실행의 SWE-rebench 처리기는 `git apply … || true` 뒤 `patch_successfully_applied: True` 를 고정으로 쓴다. Verified 에서 모델 패치가 적용되지 않으면 보고서 없는 채점 미완료로 나와 ⑬ · ② 가 잡는다) · H7 R7 의 실측 근거 16/16 은 가짜 모델이 첫 명령에 `cd <작업 디렉토리>` 를 넣어 생긴 값이다 (`sv1_stub_model.py:89`. 코드 근거는 맞다 — 실제 모델의 시작 위치는 G2 에서 처음 본다) · H8 대조 채점은 동시 32, 본 측정은 에이전트 128 에 채점이 겹친다 (그 부하의 채점 시간 초과율 미측정) · H9 순서 효과 (칸당 약 1.7 pt 까지는 ⑫ 가 못 잡는다 — 검토자 추정) 와 ⑫ 의 경계 (`lo > 0`). 검토자 스크립트 · 출력: `/tmp/claude-1100/s/760063835341/scratchpad/sv1_review4/`. **GPU 단계는 띄우지 않았다 (결정 122 의 조건). 네 번 연속 "보완 필요" 다 — 측정 시점과 판정 방식은 사용자 결정 대기 (12-16 21:56 보고).** **4 차 조치 (12-16 22:00 ~ 00:15, CPU — 도구 `tools/judge_swe_verified.py` 와 이 문서만 바꿨다).** H1: 건너뜀 표지 · 궤적 출력 없음을 읽어 표지 있는 의심 행 · 실행별 상한 · ⑮ 에 넣고, OpenHands 의 `git_patch` 와 행의 `model_patch` 를 대조한다 (⑱). H2: git 증인 (위 표) 을 실행별 상한 · ⑮ · 표지 있는 의심 행에 넣고, ⑯ 을 다섯 비교의 판정 종류 일치로 다시 썼다 (양방향 · 의심 행을 뺀 비교 · 빈 패치 수의 차이는 최악 가정). 4 차의 재현 (한 B 실행 15 행 → 거짓 "구분 안 됨" 5/10, 두 B 실행 → 거짓 "구분됨" 7/14) 을 다섯 방식 × 세 크기로 넓힌 240 묶음에서 종료 코드 0 의 틀린 판정 0. H3: 해제의 간격 조건을 부하 대비 속도로. H4: other 를 이항 분위수 상한으로 (고장 없는 12 구성 12/12 통과), ⑫ · 보류 때 다시 잴 실행을 미리 적음. H5: 편집 감지 누락은 CodeAct 행에서 0 ~ 1.2% 다 (4 차의 31 ~ 40% 는 Codex · OpenCode 틀이 섞인 값 — SV1 은 CodeAct 만 쓴다) · 실행마다 그 범위를 재는 상한을 더함. H6: 적용 실패 0/1,599 의 출처를 위 "임계의 출처" 에 정정. H7: R7 의 16/16 은 가짜 모델이 첫 명령에 `cd` 를 넣어 생긴 값이라 근거가 못 된다 — 코드 근거만 남기고, 실제 모델의 시작 위치는 G2 에서 처음 본다 (스모크가 `/testbed` 편집 · 빈 패치를 건다). H8 (대조 채점은 동시 수가 본 측정과 다르다) · H9 (순서 효과 — 실행별 해결률을 잰 순서대로 적기만 한다) 는 한계로 둔다. **남는 것**: 증인이 없는 행만 골라 나고 빈 패치 수의 차이도 구간의 여유보다 작은 조용한 패치 손실 (실행당 검출 한계 18 ~ 31 행 아래) · 두 모델에 같은 수로 난 손실 · 엔진 분석기의 오탐 (건강한 과거 실행 넷 중 둘 — 해제해도 종료 코드 3 이라 최종 판정은 대개 "SV1 판정 아님 — 엔진 분석 수동 해제" 꼬리가 붙는다. 분석기 수정은 사용자 결정 대기) · 바닥값이 Verified 가 아닌 과제에서 왔다는 것. 5 차 (2026-12-17 00:19 ~ 00:51, 같은 조건의 새 에이전트) **보완 필요**. 4 차 지적 중 H1 · H5 는 닫힘, H3 은 gap 조건만 닫힘, H4 는 산수는 맞고 출처가 남음, **H2 는 다시 열림**. 높음 1 — N1: B 의 두 실행 모두에서 풀었을 행의 패치가 조용히 비고 (행에는 "편집했는데 빈 패치" 흔적이 남는다) A 쪽에 모델 행동의 빈 패치가 같은 수만큼 있으면, ⓔ 가 보는 순 차이 (B − A) 가 0 이라 보류가 걸리지 않고 종료 코드 0 "구분됨 — B 가 낮다" 가 나온다. 모델 간 "편집했는데 빈 패치" Fisher (0/1000 대 48/1000, p ≈ 0) 는 "참고 (판정에 쓰지 않는다)" 로만 찍히고 `marked()` 에 그 행이 없어 ⓐ ~ ⓓ 도 건드리지 않는다 — ⑯ 의 "보수적인 쪽으로 틀린다" 는 이 경우 틀렸다. 검증자 재현: 500 행 합성 묶음에서 각 24 행 → −4.80% · 각 15 행 → −3.00% (둘 다 rc 0, 진실은 B = A), 실제 궤적 218 행 틀에서 n 6 · 8 · 10 × 시드 4 → 12/12 rc 0 "B 가 낮다" (건강 기준은 "구분 안 됨"). **직접 재현 (12-17 01:00, 설치본 · 새 자가 시험 묶음 181/181)**: 24/24 → rc 0 "구분됨 — B 가 낮다 (−4.80%)" · 15/15 → rc 0 (−3.00%) · A 쪽 빈 패치 0 이면 rc 4 보류 (자가 시험이 보는 것은 이 경우뿐). 남는 방어는 실행별 상한 (5% = 25 행) 과 git 증인뿐이라, 증인을 남기지 않는 고장은 실행당 약 25 행 (B 해결률 약 −5 점) 까지 통과할 수 있다 (검증자 추정). 중간 2 — N2: 건강한 묶음이 SV1 판정을 못 받는 비율이 문서의 "5 ~ 8%" 보다 크다 (⑫ 가 95% 짝 구간이라 두 쌍에서 약 10 ~ 14% 판정 불가, ⓔ 만으로 보류 5.8 ~ 37% — 검증자 모의 240 회, 모형 가정 있음). N3: 보류 뒤 다시 재기에서 "그 모델" 이 정해지지 않고 횟수 상한이 없어 보류가 아닐 때까지 재는 선택적 정지가 가능하다. 낮음 8 — 지표 수 문서 낡음 (코드는 10 · 13) · git 증인 오탐 (결과 없는 마지막 `git checkout` · `task_tracker`) · 증인 검출력 꼬리가 사실상 안 걸림 · 빈 패치 P0 18.1% 가 약한 학생에서 옴 · OpenHands `is_git_repo` 거짓 경로의 표지 없음 · 자가 시험 일부가 수정 전 도구도 통과 · 입력 sha 미고정 · 엔진 flat 해제의 한계. 검증자 최소 수정: "편집했는데 빈 패치" 행을 `marked` 에 다시 넣는다 (쪽마다 대체 · 제외라 상대편 행동과 상쇄되지 않는다) · 되돌림 조건을 "마지막 편집 뒤" 로 · ⑫ 구간을 다른 검사의 오경보 예산에 맞춘다 · 다시 재기를 "네 실행 모두 한 번, 그 결과가 최종" 으로 미리 고정. **조치 (12-17 아침, 결정 124 — N1 ~ N3 만 고치고 6 차 검토를 한 번 받는다).** N1: 편집했는데 빈 패치 행을 ⑯ ⓐ ~ ⓓ 의 의심 행에 넣음 (`marked`. 건강 지표의 합계는 `marked_core` 로 그대로) · 되돌림을 "마지막 편집 뒤" 로 좁힘 (과거 건강한 실행 넷의 CodeAct 행에서, 조용히 비면 이 표지로 보이는 풀어낸 행이 76 ~ 84% → 88 ~ 93%) · 출력의 "다르면 보류" 문구 정정 · ⑯ 의 "보수적인 쪽으로 틀린다" 삭제 · 자가 시험 셋 추가. N2: ⑫ 의 짝 구간 95% → 99.5% · 건강한 묶음의 비율 표 · 지표 수 정정 (열 · 열셋). ⑮ 의 `other` 는 좁히지 않았다 — 과거 other 24 행은 전부 OpenHands 의 일반 오류 문구 (JSONDecodeError · TypeError · 연결 끊김) 이고 도구 호출 인자는 전부 올바른 JSON 이라, 행만으로 모델 탓과 인프라 탓을 가르지 못했다. N3: 다시 재기를 "네 실행 전부 · 한 번 · 새 묶음이 최종" 으로 고정. 낮음 여덟 가운데 지표 수만 고쳤다 (나머지는 그대로 — 결정 124). **검증 (CPU, sha256 `9405d8f9b5c51d5e`, 격자는 sub1 에서):**

| 대조 | 수정 전 (`f7cc1794`) | 수정 뒤 |
|---|---|---|
| 자가 시험 | 181/181 | 184/184 |
| 검증자의 상쇄 재현 (500 행 합성 — B 두 실행에 편집 흔적 있는 손실 n 행 + A 에 같은 수의 행동 빈 패치) | n 15 · 24 가 rc 0 "B 가 낮다" | n 6 · 10 · 15 · 24 와 (A 0 · B 15) 다섯 전부 rc 4 보류 |
| 4 차 격자의 고장 240 묶음 (실제 궤적 218 행 틀) | 판정 불가 196 · 보류 39 · rc 0 은 가려지지 않은 "B 가 높다" 5 | 판정 불가 195 · 보류 40 · rc 0 은 같은 5 — 종료 코드 0 의 틀린 판정 0 |
| 같은 격자의 건강한 묶음 9 · 진짜 향상 8 | "구분 안 됨" 8 + 판정 불가 1 · "B 가 높다" 8 | 같음 |
| 검증자 5 차의 상쇄 격자 24 묶음 (틀이 섞인 과거 실행 — 고장이 어느 틀의 행에나 난다) | rc 0 의 틀린 판정 14 | **8 이 남는다** (n 8 · 10 의 "B 가 낮다") |
| 같은 격자에서 고장을 CodeAct 행에만 낸 40 묶음 (본 측정의 틀, n 4 ~ 12) | rc 0 의 틀린 판정 13 | 0 (보류 14 · 판정 불가 18 · 가려지지 않은 "B 가 높다" 8) |
| ⑫ 의 거짓 판정 불가 (모의 960 회) | 9.3 ~ 10.3% | 0.3 ~ 0.8% |

**남는 한계.** 편집 감지는 CodeAct 의 도구만 안다 — 틀이 섞인 실행에서는 다른 틀의 행에 난 상쇄 손실을 못 본다 (위의 8 건). 본 측정은 CodeAct 만 쓰고 다른 틀의 행은 조건 어긋남으로 판정 불가다. CodeAct 행에서도 편집 흔적이 없는 행 (풀어낸 행의 7 ~ 12%) 만 골라 나고 상대편의 행동 빈 패치와 수가 같은 손실은 못 본다. 모델의 행동으로 편집했는데 빈 패치가 많은 쪽 (과거 실행 0.5 ~ 2.5%) 은 ⓐ ~ ⓓ 에서 조금 올라가 경계 근처의 건강한 비교가 보류로 갈 수 있다 (건강한 묶음 9 와 검증자의 H 4 에서는 판정이 바뀌지 않았다 — 표본이 작다). 증거 사본 `$NRL_ROOT/p0_measure/swe_verified/r6_cand/` (후보 도구 · `evidence/` 의 자가 시험 · 격자 · 모의 출력과 스크립트). **6 차 검토 의뢰 12-17 08:07 (계산은 sub1 에서 — main1 은 측정 중).** 검증자 산출물 `/tmp/claude-1100/s/760063835341/scratchpad/sv1_review5/`.

**독립 검토 6 차 (12-17 08:07 ~ 08:44, Opus 5.5 · xhigh, 읽기 전용 · 컨텍스트 공유 없음) — 보완 필요.** 승인된 구성 (A 두 번 · B 두 번 · 대조 전부 · 꼬리 없음) 에서도 틀린 종료 코드 0 이 두 경로로 재현됐다. 결정 124 대로 **도구는 더 고치지 않는다.** 이 묶음의 값은 해결률 · 짝 차이 구간 · 실행별 건강 지표 · 아래 한계 문장과 함께 "SV1 판정 아님" 으로 보고한다. 보고 원문 · 재현 스크립트 · 출력은 `$NRL_ROOT/p0_measure/swe_verified/review6/` (`REPORT.md`) 에 있다.

| # | 심각도 | 반론 | 재현 | 결과 보고에 붙일 한계 |
|---|---|---|---|---|
| 1 | 중간 | 과제에 묶인 "편집했는데 빈 패치" 손실은 ⑯ ⓐ ~ ⓔ 가 모두 주 비교와 같은 판정을 낸다 — 손실이 한 모델만 푸는 과제에 몰릴 때, 또는 과제 단위 추출 고장이 네 실행에 공통일 때 (A 의 같은 과제 행도 비어 개수가 저절로 맞는다) | 실행당 20 행 (4%, ⑭ 상한 5% 아래): 진짜 +4 pt → rc 0 "구분 안 됨 +0.00%" · 진짜 0 → rc 0 "B 가 낮다 −4.00%" (`atk6_taskcorr.py` S1 · S2, `atk6b_taskfault.py` S4 · S5) | 같은 과제가 여러 실행에서 "편집했는데 빈 패치" 로 나온 목록을 함께 적는다. 무작위 과제의 손실이면 편향은 (손실 과제 수 / 500) × 차이 정도다 |
| 2 | 중간 | ⑫ 를 99.5% 로 넓힌 대가 — 한 실행만 지표 없이 4.5 ~ 6.5 pt 내려가는 고장이 ⑫ 를 지나갈 확률이 2 ~ 3 배가 됐다. 문서는 "가를 수 있는 차이 ±4.5 → ±6.5 pt" 만 적었다 | 300 시행 모의 (`sim_n2.py`): 진짜 0 · 한 B 실행 −5 pt 면 틀린 rc 0 이 19.0 ~ 29.7% (95% 구간이면 8.7 ~ 15.7%) · 진짜 +4 pt 를 놓칠 확률 48.7 ~ 67.3% | ⑫ 는 같은 체크포인트 두 실행의 차이를 약 ±6.5 pt 까지 가르지 못한다 |
| 3 | 중간 | 순서 표류 (4 차 H9) 의 창이 커졌다 — 잰 순서대로 실행마다 δ 씩 내려가면 주 비교가 −δ 로 치우치고 ⑫ 는 2δ 를 본다 | `sim_drift.py`: δ 2 pt 에서 99.5% 구간은 27.0 ~ 68.3% 만 잡는다 (95% 구간 64.7 ~ 88.0%) | 실행별 해결률을 잰 순서대로 적는다. 실행당 약 2 pt 의 표류는 ⑫ 를 지나갈 수 있다 |
| 4 ~ 9 | 낮음 | ④ `git stash pop` · 다른 파일 `git checkout` 을 되돌림으로 읽어 그 행의 조용한 손실이 "편집했는데 빈 패치" 에서 빠진다 (G2 의 4/16 행이 이 모양) ⑤ 건강한 묶음 표에 ⓐ ~ ⓓ · ⑮ · ⑭ 합계 경로가 없다 (진짜 +3 pt 에서 보류 23 ~ 72%) ⑥ 다시 잴지 자체는 결과를 본 뒤 정한다 ⑦ 체인이 `^⑭` 전부를 이어서 재는 쪽으로 분류한다 (비용 문제 — 최종 `compare` 는 rc 2) · `cmp` 단계가 판정 도구의 해시를 확인하지 않는다 ⑧ 도구 주석의 낡은 수치 (lost_edit "0.5 ~ 2.1%" 는 옛 규칙의 값) ⑨ 빈 패치 상한 113/500 은 약한 학생 기준이라 Verified 에서 느슨하다 (G2 1/16) | `undo_forms.py` · `sim_hold.py` · `fisher_past.py` · `rowfacts.py` | 보류 · 판정 불가를 "차이 없음" 으로 읽지 않는다 · 최종 `compare` 를 돌린 판의 sha256 을 적는다 · 실행별 빈 패치 수를 그대로 적는다 |

5 차 지적의 상태: N1 **부분** (5 차의 형태는 이제 보류된다 — 새 자가 시험 184/184, 옛 코드에 새 시험을 붙이면 181/184 라 새 사례 셋은 진짜 시험이다 · 남은 형태가 위 1 · 4) · N2 **부분** (거짓 판정 불가 0.3 ~ 1.0% 는 다시 계산해 맞다 · 넓힌 대가가 문서에 없었다) · N3 **닫힘** (규칙 문구는 `m1a` 가 끝나기 전의 커밋 `decd73901` 에 처음 나타난다). 새로 다시 열린 앞선 지적은 없다. 검증자가 믿을 수 있다고 본 값: 실행별 해결률 · 재채점 일치 수 · 정답 패치 493/500 · 음성 대조 1/500 · 실행별 건강 지표의 숫자 · 같은 체크포인트 두 실행의 짝 차이와 구간 · rc 2 와 rc 4 ("이상하다 · 가를 수 없다" 는 신호). 믿을 수 없다고 본 것: rc 0 의 방향을 확정 판정으로 쓰는 것 (특히 차이 5 pt 이하) · "구분 안 됨" 을 "차이 없음" 으로 읽는 것 · ⑫ 통과를 "실행이 안정적" 으로 읽는 것 · 빈 패치 꼬리가 없다는 것을 "손실 없음" 으로 읽는 것. 결과 보고 전에 사람이 확인할 점검 아홉 가지는 `REPORT.md` "점검 목록" 에 있다.

**본 측정 첫 실행 `sv1_m1a_r1217` 이 ⑨ 속도 한계를 넘었다 (12-17 08:57 기록, 원인 진단 중).** 08:52 까지 끝난 179 행 가운데 에이전트 시간 한도 (1,800 초) 걸림이 93 이다. 07:55 ~ 07:59 에 한꺼번에 시작한 첫 물결은 127 행 중 90 행 (71%) 이 걸렸다. ⑨ 의 한도는 500 행에 25 행이라, 이 실행은 남은 행이 전부 정상이어도 ⑨ 에 걸린다. 같은 체인의 스모크 (16 과제) 는 0/16 이고 과거 동시 128 실행 (`evalstart_s60` · `student_s2b_pc1`, sub1 한 노드, 틀 섞음) 은 0 ~ 0.6% 였다.

| 시작 구간 (08:52 까지 끝난 행) | 행 | 한도 걸림 | 패치 | 해결 | 런타임 연결 · 초기화 (중앙, 초) | OpenHands 실행 | 모델 호출 합 | 명령 실행 합 | 호출 수 |
|---|---|---|---|---|---|---|---|---|---|
| `m1a` 07:55 ~ 07:59 (첫 물결) | 127 | 90 | 28 | 5 | 207 · 446 | 1,801 | 243 | 165 | 80 |
| `m1a` 08:20 ~ 08:24 | 14 | 2 | 11 | 1 | 34 · 24 | 1,008 | 344 | 501 | 104 |
| `m1a` 08:25 ~ 08:29 (아직 도는 행은 빠져 있다) | 37 | 0 | 29 | 8 | 74 · 42 | 1,231 | 249 | 351 | 74 |
| 스모크 `sv1_g2_r1217` (동시 16 이하) | 16 | 0 | 15 | 1 | 63 · 50 | 296 | 110 | 50 | 84 |
| 과거 `evalstart_s60` 첫 구간 (CodeAct 는 436 행 중 188) | 108 | 0 | 97 | 22 | 237 · 384 | 1,088 | 127 | 110 | 47 |

호스트 (main1): 엔진 8 대의 실행 중 요청 합이 08:16 에 10, 08:42 · 08:56 에 2 안팎이다 — 롤아웃 128 개가 도는 동안 GPU 는 거의 비어 있었다. `/proc/pressure/io` full avg10 이 08:43 에 25.5%, `/proc/pressure/cpu` 는 0.0 ~ 0.4% 였다. 08:47 의 15 초 표본에서 main1 의 NFS 요청은 보내기 전 대기가 OPEN 519 ms · WRITE 42 ms · OPEN_NOATTR 23 ms (서버 응답 0.2 ~ 0.5 ms) 였고, 같은 서버를 쓰는 sub1 은 대기 0.01 ms 였다. 실패 파일은 0 행이고 호스트 메모리는 약 184 GiB 다. **원인은 확정하지 않았다.** `problem-diagnosis` 순서로 증상표를 고정했고 (`$NRL_ROOT/diag/swev_m1a_iowait_20261217/SYMPTOM.md`), 독립 검증 1 단계 (증상만 주는 블라인드) 를 08:55 에 맡겼다. 선행 사례: Ultra 공개 SWE 레시피의 한도는 3,600 초다 (`examples/nemo_gym/nemotron-3-ultra/swe_teacher.yaml:439`). Gym 기본값은 2,700 초 (`swe_agents/app.py:139`), alpha 는 SWE teacher 레시피에서 온 1,800 초다. 한도는 OpenHands 부팅 · 런타임 연결 · 초기화까지 포함해 센다 (`app.py:1977-1994`). 한꺼번에 뜬 물결의 기동이 중앙 약 600 초라는 것은 `KNOWN_ISSUES.md` 12-01 에 있다. 체인은 건드리지 않았다 — ⑨ 는 계속 규칙 (결정 124) 에서 "이어서 잰다" 쪽이라 `m1a` 뒤에 `m2a` 가 뜬다. 처리는 사용자 결정 대기.

**`sv1_m1a_r1217` 종료와 실행별 점검 (2026-12-17 10:11 기록).** 09:59:30 에 끝났다 (500/500 행 · 실패 파일 0 · 7,319 초). 재채점 `sv1_m1a_r1217_rg` 는 패치가 있는 195 행 전부 같았다 (다름 0 · 546 초). 실행별 점검 (`JUDGE check`, 고정본 `f7cc1794`) 은 **종료 코드 2 "판정 불가"** 다 — ⑨ 에이전트 시간 초과 52.7% (> 5%) · ⑭ `agent_error_kind=other` 28 행 (> 상한 27). 값 (SV1 판정 아님 · 속도 제한 아래의 값): 해결 46/500 = 9.2% (95% 7.0 ~ 12.1%) · 패치 냄 195 · 패치 적용 실패 0/195 · 표지 없는 빈 패치 16 (3.2%) · 표지 있는 의심 행 294 · 기동 중앙 런타임 연결 191 초 · 초기화 392 초. 두 문제 모두 결정 124 의 계속 분류 (엔진 분석기 · 실행별 비율 임계) 에 들어 체인이 10:10:19 에 `sv1_m2a_r1217` 을 시작했다. 사용자의 체인 처리 결정은 아직 없다.

**이 게이트가 말하지 않는 것.** 다른 하니스 · 다른 한도의 SWE-V 값과의 비교 (gpu06 값 · 공개 리더보드) · 서빙 fleet 과 학습 엔진의 차이 (fleet 은 FlashInfer GDN prefill) · 1,800 초 한도와 동시 128 의 기동 지연이
절대값을 누르는 정도 (S7: 첫 128 개의 연결 중앙 228 ~ 254 초 — 두 모델에 같이 걸린다) · 반복 1 회의 표집 잡음 (T 1.0 — 짝 구간에 들어 있다. 검출 한계는 구간 반폭으로 보고한다) ·
엔진 분석기의 알려진 오탐 둘 (`KNOWN_ISSUES.md` 12-01 — 걸리면 위 해제 조건을 확인해 사람이 푼다. 그 판정은 종료 코드 3 이라 SV1 판정이 아니다) · 두 B 실행에 똑같이 난 표지 없는 고장 (⑫ 는 두 실행이 다를 때만 잡는다) · 새 지표 (적용 실패 · 빈 패치 계열) 의 임계가 Verified 가 아닌 과거 실행에서 온 것 (Verified 의 바닥값은 G2 · G3 에서 처음 나온다 — 건강한 실행이 임계에 걸릴 확률을 모른다) · 본 측정의 백엔드 직접 배정 경로 (C7 은 프록시 설정) · 의심 행이 실제 차이를 가린 경우 (⑯ 은 거짓 "구분됨" 만 막는다) · 모델의 행동으로 생긴 의심 행이 실제 차이의 일부일 때 (보류로 내린다 — 보수적인 쪽으로 틀린다) · 실행 환경 기록이 덮지 않는 것 (컨테이너 안에서 내려받는 패키지 · 노드의 부하 · 실행 도중 바뀌었다가 끝나기 전에 되돌아온 코드) · 채점 미완료 행이 임계 (1%) 아래로 한쪽에만 있을 때의 선택 효과 (그 과제는 짝에서 빠진다 — 건수는 실행별 줄에 적는다) · 채점 보고서를 에이전트가 바꿔 쓴 경우는 재채점이 잡는다. 조용한 패치 손실 가운데 git 증인 · ⑱ · 건너뜀 표지 · 빈 패치 수의 차이 어디에도 남지 않는 것 (500 행 실행에서 약 18 ~ 31 행 아래, 또는 두 모델에 같은 수) 은 이 게이트가 보지 못한다.

**동시 16 재측정 ([`RL_PLAN.md`](RL_PLAN.md) 결정 125) — 체인 변형과 적대적 검토 (2026-12-17 12:49 ~ 13:09, Opus 5.5 · xhigh, 읽기 전용 · 컨텍스트 공유 없음) — 보완 필요, 높음 반론 없음.** 동시 128 의 세 실행 (`sv1_m1a_r1217` 265/500 · `sv1_m2a_r1217` 112/500 · `sv1_m1b_r1217` 첫 물결 85/128) 이 ⑨ 를 넘어, 동시 수만 16 으로 낮춰 다시 잰다. 바꾼 것은 사본 둘이다: `$NRL_ROOT/p0_measure/swe_verified/sv1_gpu_chain_conc.sh` (실행기에 넘기는 동시 수 `$CONC`, 실행별 점검 · 최종 비교에 `--expect conc=$CONC`) 와 `sv1_check_class_conc.py` (꼬리 `--expect 로 기대 조건을 바꿨다` 를 아는 꼬리로 받음). 실행기 · 고정한 판정 도구는 그대로다. 결과는 "SV1 판정 아님" 으로 보고한다 (결정 124). 체인 `c16` 은 사용자 지시 "바로" 로 검토가 끝나기 전인 13:05:06 에 기동했다.

| 검토 결과 | 내용 | 조치 |
|---|---|---|
| 바꾼 것 자체 | `--expect conc=16` 은 동시 수 검사 두 줄 (`judge_swe_verified.py:547-550`) 만 바꾼다. 합성 대조 4 건: 기록 전부 16 → 원본과 같은 문제 줄 · armed `turns=100` → STOP · yaml 만 128 → STOP. 분류기 사본은 원본과 같은 판단 | 없음 |
| M1 (중간) | 엔진 분석기의 게이지 무관 정지 · 느린 엔진 · fleet 정지 검사는 진행 중 롤아웃이 64 개 이상인 구간에서만 돈다 (`analyze_swe_cache_run.py:45` `FULL_LOAD = 64`). 동시 16 에서는 "하지 않았다 (소량 런)" · rc 0 으로 빠진다 (`sv1_g2_r1217` 로 실증). 멈춘 엔진에 걸린 롤아웃 (약 1/8) 은 시간 한도로 끝나는데 ⑨ 는 멈춘 기간이 실행의 약 40% 를 넘어야 잡는다 — 숨을 수 있는 왜곡은 실행당 약 1 pt 이하 | **알려진 한계로 선언**: ⑧ 의 게이지 무관 정지 · 느린 엔진 검사는 동시 16 에서 돌지 않는다. 실행마다 엔진별 생성 토큰 누계의 30 분 창 진행을 참고값으로 붙인다 (검토자의 `engine_flat.py` 틀 — 새 검사라 판정에는 쓰지 않는다) |
| M2 (중간) | ⑨ 가 걸려도 분류기가 체인을 잇는다 (결정 124 의 2-①). "먼저 끝난 64 행 중 4 행" 은 생존 편향이 있다 — 한도 행은 시작 후 약 1,800 초에야 끝난다. 16 칸 대기열 시뮬레이션에서 참 비율 10% 인 실행이 22 ~ 82% 만 걸린다. 대안: 시작 순서 64 번째 행의 시작 시각 + 2,100 초 시점에 그 64 행의 한도 수 (2% 에서 3.6 ~ 4.3%, 10% 에서 88 ~ 90%, 20% 에서 99.9% 발동) | 조기 판독은 시작 순서 기준으로 한다 (`$NRL_ROOT/diag/swev_m1a_iowait_20261217/c16/first_rows.py` — `sv1_m2a_r1217` 로 시험: 먼저 끝난 64 행 중 15 · 시작 순서 64 행 중 27). ⑨ 가 걸린 실행 뒤에 체인을 멈출지는 사용자 결정으로 올렸다 |
| L1 | 동시 수를 설정 기록 (armed 줄 · yaml) 으로만 확인한다. 행의 `instance_config.concurrency` 와 측정한 동시 진행 수는 판정 도구가 보지 않는다 | 실행별 보고에 "행의 동시 수 기록" 과 "시각으로 센 최대 동시 진행" 을 붙인다 (`first_rows.py` ③) |
| L2 | 분류기 사본이 어느 기대값이 바뀌었는지 보지 않는다. 체인 사본이 `CONC` 로 8 ~ 64 를 받는다 | 이 체인은 `conc=16` 만 넘긴다 (체인 로그의 `conc=16`, 점검 출력의 `기대 조건을 인자로 바꿨다: conc=16` 줄로 확인). 한계로 남긴다 |
| L3 | `--expect` 아래에서 `compare` 는 보류도 종료 코드 3 으로 낸다 | 종료 코드가 아니라 판정 줄 문구로 읽는다 |
| L4 | 실행기 시간 예산이 동시 16 에서 32.25 시간이다 (예상 실행 시간의 3 ~ 9 배) | 감시기에 시간 경보를 둔다 (실행 하나 8 시간) |
| L5 | 사전 검사가 재채점 디렉토리 · 입력을 보지 않는다. `warm` 단계가 없다 | 기동 직후 확인: `sv1_*_c16_rg` · `regrade_sv1_*_c16.input.jsonl` 없음. 체인 `r1217` 정지 30 초 뒤에 기동해 이미지 캐시는 데워져 있다 |
| L6 · L7 | 실행이 길어져 (실행당 3.6 ~ 10.6 시간 추정) ABAB 순서의 시간 표류가 B − A 에 들어갈 여지가 커진다 — ⑫ 가 잡는 것은 칸당 약 1.5 ~ 2 pt 이상. 최종 비교는 고정본이 아닌 리포 판정 도구를 쓴다 | 한계로 적는다. 비교 시점에 리포 판정 도구의 동시 수 처리가 고정본과 같은지 다시 본다 |

검토 산출물: `$NRL_ROOT/diag/swev_m1a_iowait_20261217/c16/review/` (합성 대조 `synth/` · `rowstats.txt` · `sim_rule64.txt` · `makespan.txt` · `engine_flat.txt`). 측정 조건의 근거인 진단은 같은 날 13:02 에 "확인 (범위 한정)" 을 받았다 (`…/swev_m1a_iowait_20261217/DIAGNOSIS_v4.md`).

## 커널·데이터 (K·D)

| # | 게이트 | 도구 | 기준 | 결과 |
|---|---|---|---|---|
| K1 | FlashQLA GDN 커널 정합성 (fla naive 3자 대조) | `tools/bench_flashqla.py` | fwd/bwd 수치 일치 | 2026-08-18 fwd/bwd cos ≥ 0.9969 · 성능 fwd 1.8~4.2×, fwd+bwd 1.6~3.7× |
| D1 | RL 블렌드 구조 | `tools/verify_rl_blend.py` | 전행 JSON·키·잔여 마스킹 0 + agent 분포 | 2026-08-13 `rlvr1_alpha`·`rlvr2_alpha` 양쪽 OK |

## RLVR 이식 (G) — 계획은 [`RLVR_READINESS.md`](RLVR_READINESS.md) §6

| # | 게이트 | 도구 | 기준 | 결과 |
|---|---|---|---|---|
| G1 | packing 상태 누출 — 같은 길이의 다른 앞 시퀀스 A·A' 뒤에 같은 B 를 묶어 B logprob 비교 (CP1·EP8, `make_sequence_length_divisible_by 16`, 입력 순서 유지 packer) | `tools/verify_packing_isolation.py` | B logprob 이 A 내용과 무관 (비트 동일 또는 잡음 기준선 이내, 앞 64 토큰 집중 없음) | 2026-10-07 iter2400 **PASS** — fla·FlashQLA 모두 4쌍 (A,B) = (4097,2048)·(16,777)·(8191,3001)·(1000,1000) 에서 **비트 동일** |
| G2 | packing+CP 학습 경로의 rollout↔학습 정합 — R1 과 같은 레시피·시드(롤아웃 동일)에서 학습 배치 경로만 바꾼다. R3 route 추적·검증 켬 (`NRL_R3_TRACE*`, `NRL_ROUTER_REPLAY_VALIDATE=1`) | `grpo_alpha_smoke_muon.yaml` + override, `$NRL_ROOT/gates/packing_cp_r1/run_g2.sh`, `tools/analyze_rollout_logprob_gap.py`, `tools/check_r3_trace.py` | step 1·2·3 Generation KL < 0.002 · 위치 구간 평탄 · R3 forward 검증 불일치 0 · CP 토큰 일치 | 2026-10-07 iter2400 4K: **CP1+packing 0.0015/0.0013/0.0013 · CP8+packing 0.0015/0.0013/0.0014 PASS** (R1 Muon 0.0015/0.0013/0.0013). **32K 생성 CP8+packing step 1 0.0016 PASS** — 위치 [2K,4K) 0.00158 → [16K,32K) 0.00166 (+5%) |
| G3 | Gym 경로 정합: Gym HTTP + 도구·추론 파서(`qwen3_xml`·`nemotron_v3`) + `strict` 유지 플러그인 서버 + R3, 1노드 colocated 동기 GRPO, judge 불필요 10개 환경 스모크 138행(도구 72행) | `$NRL_ROOT/gates/gym_smoke/run_g3.sh`, `tools/analyze_gym_logprob_gap.py` | Generation KL < 0.002 · seq mult_prob_error>2 마스킹 0 · invalid tool call·malformed think 0 · 도구 프롬프트에 `<strict>True</strict>` | 2026-10-07 iter2400 **PASS (수정 뒤)** — 첫 판정 KL 0.0043·0.0045, 도구 시퀀스 1/3 마스킹 FAIL → `VLLM_ENFORCE_STRICT_TOOL_CALLING=0` 뒤 **KL 0.0017/0.0016**, 마스킹 0, invalid 0/64, malformed 0/64, strict 렌더 36/36 |
| G5 | 실레시피(`student_rlvr1_alpha.yaml`) 2노드 스모크: async + in-flight + Gym + 분리 토폴로지(롤아웃 sub1 · 학습 main1, NCCL refit over TCP), 128K·CP8·packing·ES·CUDA graph, judge 불필요 블렌드, 16 프롬프트 × 8, 생성 최대 16K, 3 스텝, step 2·3 저장 | `$NRL_ROOT/gates/two_node/{ray_node.sh,run_g5.sh}` | Generation KL < 0.002 · 마스킹 0 · R3 route 누락 경고 0 · 저장 성공 | 2026-10-07 iter2400 **PASS (수정 뒤)** — 첫 실행은 2스텝 비동기 저장에서 멈춤(ES + CUDA IPC) → `async_save: false` 뒤 **KL 0.0018/0.0018/0.0019**, 마스킹 0, route 누락 0, step_2·step_3 저장(각 155 GB) |
| G6 | RL 체크포인트 → HF 반출 → Pai 소비 경로: G5 step_3 를 반출해 시작점 iter2400 과 가중치·메타데이터·Pai forward·Pai 서빙을 대조 | `tools/export_rl_hf.sh` (반출·메타데이터 복원·`compare_hf_weights.py`), `tools/compare_hf_forward.py` (Pai 환경), Pai `forward_sanity.py`, `$NRL_ROOT/gates/export_resume/g6_serve_compare.sh` | 텐서 이름·shape 일치 · 동결 텐서 비트 동일 · dtype 변경 무손실 · 비가중치 파일이 시작점과 같음 · Pai 의 토크나이저·config 해석 동일 · forward 차이가 잡음 바닥 이내 · 서빙 finish 가 stop/tool_calls 이고 `<\|im_end\|>` 에서 정지 | 2026-10-07 G5 step_3 **PASS (수정 뒤)** — 변환기 원본은 Pai 가 토크나이저를 못 읽는다(`TokenizersBackend`) → `export_rl_hf.sh` 가 메타데이터를 복원. 텐서 14,181개 오류 0, 라우터 24/24·expert bias 24/24 비트 동일, `A_log` fp32→bf16 18/18 무손실, forward_sanity ppl 6.48, 서빙 6/6 |
| G7 | 저장 → 재개 (런 연장): 실레시피 2노드로 3스텝(step_2·step_3 저장) → step_3 에서 `max_num_steps` 5 로 재개(step_4·step_5 저장). 옵티마이저 상태 연속성은 연속 구간(2→3·4→5)과 재개 구간(3→4)을 비교 | `$NRL_ROOT/gates/two_node/run_g7.sh`, `tools/verify_optimizer_resume.py` (CPU) | 재개 기동 성공 · 스텝·데이터·replay buffer·lr 이어짐 · KL < 0.002 · 마스킹 0 · 옵티마이저 상태에 초기화·master 재생성·다른 상태 신호 0 · 음성 대조(다른 런 체크포인트) FAIL | 2026-10-07 iter2400 **PASS (수정 뒤)** — 첫 시도는 재개에서 스케줄러 assert (`wd_incr_steps` 640 vs 384) → 레시피 `scheduler.max_steps` 고정 뒤 재개 성공. step 4·5 KL 0.0019/0.0018 (연속 0.0016/0.0018/0.0019), 마스킹 0, lr 3.7e-7·4.6e-7 (warmup 직선), 옵티마이저 상태 초기화 신호 0/62 · 음성 대조 50/62 |
| G8 | v2 재시작 설정 스모크 (실험명 E0): upstream 이식 7건 + 생성 상한 64K + loss 안 시퀀스 마스킹(#4171) + 속도 레버 2개(chunked prefill 16K·`max_trajectory_age_steps` 2)의 기능 확인. 실레시피 2노드, 48행(effort 마커 24행) = 16 프롬프트 × 8 × 3스텝 = 1에폭, 생성 최대 16K | `$NRL_ROOT/runs/rlvr1_alpha_v2/{launch.sh,run_e0.sh}` | rc 0 · 1에폭 끝에서 정상 종료 · KL < 0.002 · loss 안 마스킹 지표 · effort 지표 · refit 일시정지 로그 · R3 fallback 0 | 2026-10-08 iter2400 **PASS (수정 뒤)** — 첫 시도는 기동 직후 `dataloader exhausted while waiting for initial buffer fill` (rc 139): f49e41dda 이식에서 `CyclingDataLoader` 를 빠뜨림 → `8d7bc8832`. 재시도: **KL 0.001989/0.001952/0.001852**, 마스킹 0/128 (3스텝 모두), 궤적 나이 0/1/2, refit 때 일시정지한 생성 배치 0/1/2개, R3 replay forward·backward 2,304/2,304 (fallback 0), logprob 단계 0 s |
| Z1 | `grpo.skip_zero_advantage_samples` 기울기 동일성: 같은 가중치에서 train() 세 번 (lr 0 으로 가중치 고정) — A 전체 배치, B advantage 0 제외 + 재조정 + `lr_scheduler_increment`, C 음성 대조(재조정 없음), A2 전체 배치 반복(잡음 바닥). CP8·packing·R3 합성 route, 16 샘플 × 8K | `tools/verify_zero_adv_skip.py` (torchrun 8 GPU, Ray 없음) | loss 같음 · B 의 기울기 차이가 잡음 바닥의 3배 이내 · lr 전진량 A = B · C 는 바닥의 10배 초과 | 2026-10-08 iter2400 **PASS (판정 기준 수정 뒤)** — loss 3회 비트 동일, 표본 기울기 B 1.70% vs 바닥 1.64%, norm 0.84% vs 0.96%, C 89.7%, lr 전진 A 16 = B 16 (고치기 전 C 8). 첫 판정은 절대 기준 1e-3 이라 backward 비결정성을 실패로 읽었다 |
| TJ1 | terminal 피벗 judge 판정 품질 (`RL_PLAN.md` 결정 65): 운영 Gym `terminus_judge` verify (스키마 → 완료 일치 → 유사도 0.95 빠른 통과 → judge `rubrics_v4`) 를 프로세스 안에서 불러 라벨 쌍 4,559 개를 채점. 유사도로 갈리지 않는 세트 (순서 뒤집기 · 나누기 · 플래그 · 의미 등가 · heredoc 리다이렉트 · 스크립트 파일 / 2/3 삭제 · 다른 대상 · 다른 동사 · 제어 키 개행 · 본문 잘림 · sed 값 · 실행 생략) + 쉬운 음성 (빈 대기 · 다른 과제 · 직전 반복 · 정답이 대기). 가짜 judge 12 종이 FAIL 하는지 `selftest` 로 강제. 동시성 64 · 256 두 번 → 판정 뒤집힘 | `tools/measure_judge_terminus.py` (`build` · `selftest` · `run` · `flips`), 실행 `$NRL_ROOT/gates/terminus_judge/run_tj1.sh` | 세트별 일치율 (양성 0.75~1.00 · 어려운 음성 0.80~0.95 · 쉬운 음성 0.99) · 파싱 실패 ≤ 2% · 예외 ≤ 1% · 판정문 잘림 0 · 뒤집힘 전체 ≤ 2% · 어려운 세트 · 실제 출력 구간 각 ≤ 5% | **적대적 검토 3회 (Opus 5.5 · xhigh, 2026-11-16)**: v1 보완 필요 (유사도 ≥ 0.7 가짜 judge 가 PASS — BLOCKER) → v2 보완 필요 (제어 키 쌍 라벨이 거꾸로 68/100 — tmux 재현 · 글자 정규화 judge 가 PASS) → v3 보완 필요 (쓰기 · 실행 명령 쌍 없음) → v4 에 검토자가 지정한 다섯 세트 추가. 남은 제한: 의미 등가 양성 78 쌍 · 규칙으로 만든 세트는 전용 정규화로 되돌릴 수 있음. **2026-11-16 실행 (commit `ea09795b3`, 쌍 sha `19ba10cfa5d5`) — 둘 다 FAIL**. Gemma-4-31B-it: 양성 8 세트 전부 1.000 · 어려운 음성 N_drop 1.000 · N_target 1.000 · N_verb 1.000 · N_sed 1.000 · N_wtrunc 0.94 · N_noexec 0.96 · 쉬운 음성 N_wait 1.000 · N_other 0.997 · N_goldwait 0.993 · **N_repeat 0.970 (< 0.99)** · **N_ctrl 0.000 (< 0.80)** · 파싱 실패 0 · 잘림 0 · 뒤집힘 0/4,259 · 11.3~12.0 호출/s. Qwen3.8-27B (사고 끔): 양성 전부 1.000 · N_repeat 0.933 · N_goldwait 0.970 · N_ctrl 0.000 · N_noexec 0.91 · 잘림 7 · 뒤집힘 1.1% (실제 출력 0.3~0.5 구간 8% · 0.5~0.7 구간 14%) · 6.0~8.0 호출/s. 실제 출력의 "같음" 판정률 (유사도 0.1~0.3 · 0.3~0.5 · 0.5~0.7 · 0.7~0.95): Gemma 0.02 · 0.10 · 0.32 · 0.56 / Qwen 0.14 · 0.23 · 0.50 · 0.64. analysis · plan 을 중립 문장으로 바꾼 변형은 원 세트와 같음 (단서 효과 없음). 보고 전용 구멍: 조기 완료 선언 100/100 통과 · sed 치환값만 바꾼 유사도 ≥ 0.95 쌍 100/100 통과 (judge 이전 단계). N_repeat 오탐 9 건을 읽은 결과 약 절반은 직전 턴이 실제로 같은 탐색 (라벨 잡음), 나머지는 "둘 다 환경 탐색" 이라는 관대한 판정. **v5 (결정 66 — alpha 플러그인 `alpha_terminus_judge`: 완료 선언 양방향 · 빠른 통과 임계 1.0; 조기 완료 선언 · sed 근접 쌍을 판정 세트로, 제어 키 세트는 보고 전용, 직전 반복 세트에서 같은 경로 쌍 제외) 2026-11-16 11:31, commit `df7176416`, 쌍 sha `6def9ed03677`, Gemma: PASS** — 양성 8 세트 1.000 · N_drop 1.000 · N_target 1.000 · N_verb 1.000 · N_sed 1.000 · N_fastsed 0.99 · N_wtrunc 0.94 · N_noexec 0.96 · N_wait 1.000 · N_other 0.997 · N_repeat 0.997 · N_goldwait 0.993 · N_earlytc 100/100 judge 호출 0 · 파싱 실패 0 · 예외 0 · 잘림 0 · 뒤집힘 0/4,350 (동시성 64 대 256) · 11.1 호출/s. 플러그인 단위 테스트 11/11 |
| TS1 | terminal 피벗 스모크 — 행 단위 불변식 (`RL_PLAN.md` 결정 68): 학습 경로가 남긴 Gym 전체 결과로 채점기가 의도대로 붙었는지 본다 (judge 부분 장애 · Gym 원본 서버 기동 · 빠른 통과 임계 · 정책이 채점 · 재호출 가드 누락은 평균 보상으로 안 드러난다) | `tools/analyze_terminal_gym_results.py <log_dir>/exp_*/wandb --blend <blend>` — 3 step 스모크를 `WANDB_MODE=offline` + `logger.wandb.metric_allowlist=null ++logger.wandb.log_nemo_gym_full_result_tables=true` 로 띄운 뒤 | I1 judge 장애 · 키 없는 행 0 · I2 조기 완료 선언 ≥ 20 행이 전부 플러그인 서명 (보상 0 · 완료 검사 실패 · judge 판정 0 개) · I3 judge 없는 보상 1 은 유사도 1.0 뿐, judge 대상 행 (≥ 50%) 은 판정 정확히 1 개 · I4 judge 모델 Gemma · I5 판정 파싱 실패 ≤ 2% · I6 재호출 0 · R1 사유 분포가 블렌드 행의 프로파일 분포 ± 0.06 · R2 평균 보상이 기준 × [0.6, 1.4] · 변조 6 종 자가 시험이 겨냥한 불변식에서 FAIL (아니면 종료 코드 2). 재실행: terminal 피벗 레시피 · `alpha_terminus_judge` 플러그인 · judge 모델 · 블렌드 선별 규칙 변경 시 | **적대적 검토 4회 (Opus 5.5 · xhigh, 2026-11-16)**: 보완 필요 (HIGH 3) → 보완 필요 (MEDIUM 4) → 보완 필요 (MEDIUM 2) → 신뢰 가능. **PASS 2026-11-16** `teacher_terminal_pivot_judge/s1` (commit `c6e88724f`, 블렌드 v4): 3,072 행 · 위반 0 · 조기 완료 80 · judge 호출 2,429 · 평균 보상 0.202 대 기준 0.2245 · 사유 분포 최대 차 0.022 · 자가 시험 6/6 · 생성 KL 0.0009~0.0010 |
| WS1 | 검색 객관식 플러그인 CPU 검사 (`RL_PLAN.md` 결정 72 · 73): Gym `google_search` 의 검색을 Tavily 로 바꾼 서버 `alpha_web_search_mcqa` 가 (가) 채점 · 도구 · 세션 통계 · 백엔드 장애 표시 (`instance_config.mask_sample`) 를 의도대로 하는가 (나) 데이터 행과 맞는가 (다) 실제 Tavily 와 실제 웹 페이지로 한 문항이 끝까지 도는가. **GPU 없음 — 정책 모델을 거치는 경로 (도구 호출 파싱 · 롤아웃 · 문맥 길이) 는 이 게이트가 보지 않는다** | 플러그인 venv (`$NRL_ROOT/gates/web_search_mcqa/venv`) 에서 `NEMO_GYM_EXTRA_ROOTS=…/gym_plugins RAY_ADDRESS=local pytest --noconftest tests/test_app.py` · `tools/check_web_search_mcqa.py <행 파일> [--expect-agent-ref alpha_web_search_mcqa_simple_agent] [--live]` (`--live` 는 검색 1회 = 1~2 크레딧) | 단위 테스트 전부 통과 · 데이터 결함 0 (요청 모델 · 도구 이름과 인자 · 정답 글자가 선택지에 있음 · agent_ref) · `--live` 결함 0 (검색 결과 ≥ 1 · browse 본문 ≥ 200 자 · 정답 글자에 보상 1 · 백엔드 장애 0 · 키 미노출) · 음성 대조: 변조 행을 넣으면 종료 코드 1 | **2026-11-20 PASS** — 단위 50/50 (플러그인 보강 뒤 62/62 — 속도 제한 · 크레딧 상한 · usage 누락 · 대조 백엔드 · URL 이름 풀이; `--live` 는 크레딧을 아끼려 다시 돌리지 않았다) · 2,929 행 결함 0 (4지 2,911 · 10지 18, 무작위 선택 기대 보상 0.249) · 변조 5 종 (도구 이름 · 도구 인자 · 선택지에 없는 정답 · 필드 누락 · 다른 agent) 전부 검출 · `--live` 결함 0 (질의 382 자 → 결과 10 건 8,481 자 · 위키 본문 16,273 자 · 응답이 알린 크레딧 1). 원본 `google_search` 는 `\boxed` 없는 답에 verify 가 pydantic 오류를 낸다 (테스트 `test_upstream_verify_raises_…` 로 고정). 독립 검토는 아직 없다 — 2단계 (GPU 소규모 측정) 계획과 함께 받는다 |
| WS2 | 검색 객관식 환경 소규모 측정 (`RL_PLAN.md` 결정 73 2단계): MOPD1 학생으로 48 문항 × 4 를 세 갈래 — tools (실제 검색) · placebo (같은 프롬프트 · 도구 · 턴 상한, 서버만 `search_backend: none`) · notools (도구 정의 없음, 서술용). 재는 것: 롤아웃당 검색 수 · 크레딧, 통과율, 검색이 준 정보의 기여 (주 대조 tools − placebo), 경로 결함 (도구 호출 형식 · 스텝 상한 · 형식만 틀린 0 점 · 백엔드 장애 · 질문 원문 누출) | `$NRL_ROOT/p0_measure/wsm/run_wsm_probe.sh <tag>` (sub1 8장, `DRY=1` 이면 GPU 없이 환경 두 벌만) → `tools/web_search_probe.py analyze` · 갈래마다 몇 행 `smoke-check` 뒤 본 실행 | 유효성 V1~V7 전부 PASS 여야 수치를 쓴다 (행 · 키 완전성 / 갈래 분리 / 세션 통계 = 대화 기록 / 백엔드 장애 0 / 보상 재계산 / 문항 정렬 / 검색 생존 · 크레딧 장부). 판정 (유효할 때만): 네 구간 (tools − placebo · 끝까지 답한 롤아웃만 · 장애 롤아웃을 0 점으로 넣은 것 · tools − notools) 의 문항 단위 부트스트랩 95% 하한이 모두 > 0 이면 "기여". 주 대조만 양이면 "보류", placebo − notools 상한 < 0 이면 "보류", 누출 롤아웃 > 5% 면 "보류 (누출)", 다시 뽑힌 롤아웃 > 5% 면 "보류", 검색 성공 0 이면 "판정 불가", 결과 있는 검색을 한 롤아웃 < 30% 인데 차이가 안 보이면 "판정 불가 (도구 사용 부족)". 사전 등록 상수: 인프라 허용 5% · 누출 5% · 사용률 30% · 검색 응답률 80% · 거절 10%. 모의 검출력: 실제 차이 0.10 → 약 0.4, 0.15 → 약 0.8, 0.20 → 약 0.95 (양성 판정에 엄격). 한계: 빈 결과의 손상과 지시문 · 턴 효과가 비슷하면 가르지 못함 · 스텝 상한 5 에서의 비용 · 효과. 자가 시험 48 경우 | 미실행. 적대적 검토 1차 (2026-11-20, Opus 5.5 · xhigh) **보완 필요** — 두 갈래 (tools 대 notools) 대조가 생성 예산 차이로도 양성 · 크레딧 최악값 계산 오류 · 검색 전면 거절과 usage 누락을 못 봄 · 누출 미통제 등 (요지 `STATUS.md`) → 세 갈래로 고침. 2차 (새 에이전트) **보완 필요** — 빈 결과 placebo 의 거짓 양성 · 누출만의 효과 · 거의 죽은 검색 통과 · `gym env start` 종료가 자식 서버를 남김 (예행 잔류 12 개, 정리함) → 위 판정 규칙 · V7 문턱 · 프로세스 그룹 종료로 고침. 3차 (새 에이전트) **보완 필요** — 누출 롤아웃 사후 제외가 양성을 만듦 · 도구 이름 라우팅 · V7 분모 · 장애 행 제외의 편향 · 낮은 사용률 → 위 규칙으로 고침. CPU 예행 `wsm/dry5` 통과 (환경 두 벌 기동 · 기동 설정 대조 · 종료 뒤 잔류 서버 0 · Tavily 잔여 996 ≥ 최악 980). 4차 (새 에이전트) **보완 필요** — 측정 로직은 신뢰할 만하나 서빙의 GDN prefill 교착 회피가 없어 유료 갈래가 낭비될 수 있음 (미반영). **실행 보류 2026-11-20** — 트랙 방향 재검토 (`STATUS.md`) |
| J1 | judge 분할 2노드 스모크 (`RL_PLAN.md` 결정 21): 실레시피 `teacher_stem_alpha.yaml` — 롤아웃 노드 = vLLM 롤아웃 6장 + Gym judge (Gemma-4-31B-it TP2, `local_vllm_model`) 2장, 본체 수정 `alpha/judge-split`. 스모크 블렌드 `teacher_stem_smoke_v3.jsonl` 256행 (v2 의 Science-v1 정답 잘림 16행 교체, 결정 25) (객관식 64 · 화학 rdkit 플러그인 64 · 주관식 judge 64 · python 도구 과학 64) = 64 프롬프트 × 16 × 4스텝, 저장 끔, W&B 끔 | `teacher_stem_alpha.yaml` + `grpo.max_num_steps=4`, `ray list placement-groups`, Gym 응답 로그 | rc 0 · 학습 8장이 한 노드, 롤아웃 6장과 judge 2장이 다른 한 노드 · Generation KL < 0.002 · 마스킹 0 · judge 환경과 rdkit 플러그인 보상에 0 과 1 이 모두 있음 · judge 판정 파싱 실패 ≤ 2% · 재판정(`check_full_generation_on_fail`)이 실제로 일어남 — Gym 응답 로그에서 횟수와 0.5 보상 표본을 확인 · ns_tools 도구 호출이 sandbox 에서 실행됨 · 스텝 시간 기록 (롤아웃 8장 런과 비교) | **✅ PASS 2026-10-10** — `j1b` (14:58~16:19, rc 0): 학습 sub1 8장 · 롤아웃 main1 6장 · judge main1 2장 · gen KL 0.00196 · 0.00199 · 0.00193 · 0.00191 · 마스킹 0 · judge · rdkit 보상에 0 과 1 · ns_tools 도구 sandbox 실행 · 스텝 642 · 445 · 573 · 734 s (롤아웃 8장 런과는 데이터가 달라 직접 비교하지 않는다). j1b 는 judge 판정 기록을 남기지 않아 (`KNOWN_ISSUES.md` 2026-10-10) 보충 `j1c` (judge 128 + rdkit 64 행, W&B 오프라인 표, 1스텝 분량 수집 뒤 중단): judge 파싱 실패 0/484 (equivalence) · 0/645 (ns_tools) · 재판정 시도 132 · 277, 0.5 보상 15 · 24 — 그중 잘린 추출 복구 3 · 10, 같은 답의 판정 뒤집힘 12 · 14 (표 중복을 뺀 값, 10-10 정정) → 재판정 끔 (사용자 결정, `RL_PLAN.md` 결정 27). j1c 를 J1 근거로 인정 (사용자 결정 10-10). j1c 에서 rdkit 예/아니오 행 채점 결함을 찾아 고쳤다 (`KNOWN_ISSUES.md`). 이하 사전 기록: 본체 수정은 J1 전에 `alpha/post-train` 에 병합했다 (`8a8544dcc`, 사용자 결정 — FAIL 이면 revert), 병합 트리 검사기 ERROR 0. 10-10 결정 25 뒤 smoke_v3 · v2 로 검사기 ERROR 0 (정답 잘림 검사 포함). 사전 검증: `alpha/judge-split` 단위 테스트 PASS (`2807ef2be`) · 레시피 검사 ERROR 0 · 음성 대조 4건 ERROR (`ab3bfe518`) · rdkit 플러그인 테스트 17건 PASS (`a38ad04bf`) |
| JG1 | General teacher 2노드 스모크 (`RL_PLAN.md` 결정 49~51): 실레시피 `teacher_general_alpha.yaml` — 외부 49B GenRM (`alpha_genrm_model`) + Gemma judge 5종 + 규칙 채점. 스모크 블렌드 `teacher_general_smoke_v1.jsonl` 192행 (17 층 × 약 12) · 검증 `teacher_general_smoke_v1_val.jsonl` 25행 (GenRM 없음) = 64 × 16 × 3 step, 저장 끔, W&B 오프라인 표 (`EXTRA_ENV="WANDB_MODE=offline" WANDB=1` · `logger.wandb.metric_allowlist=null` · `++logger.wandb.log_nemo_gym_full_result_tables=true`), 새 tag | 기동 전: `curl https://gemma4.withai.cj.net:10206/v1/models` 에 genrm · `tools/check_gym_judge_routing.py` (--expect multichallenge·inverse_if·abstention·jailbreak_detection·over_refusal_detection=judge_model, genrm_compare=genrm_model) ERROR 0. 판정: `tools/analyze_general_smoke.py --since <기동 epoch>` (분석기 음성 대조 `tools/negctl_general_smoke.py` 16/16) | P1 rc 0 · 학습 8장 한 노드, 롤아웃 6 + judge 2 다른 노드 · 기동부터 NeMo-RL `SETUP COMPLETE` 까지 60분 안 (Gym 서버 venv 8개 첫 빌드 · NeMo-Gym init 포함, 빌드 시간 미측정 — j1c 는 venv 가 있는 상태에서 Gym init 286 s) · `SETUP COMPLETE` 부터 첫 step 완료까지 60분 안 (step 0 검증 + 첫 step) · 직전 step 완료 뒤 30분 동안 다음 step 완료가 없으면 FAIL (외부 GenRM 무한 재시도 교착 검출 — 교착이면 step 줄이 찍히지 않는다; 근거: STEM j1c 같은 배치 32K step 490 s + 스모크 GenRM 비중 17% 의 비교 약 176건 ÷ 측정 13.6건/분 ≈ 13분 → 약 21분, 30분 ≈ 1.4배. GenRM 은 공유 인스턴스라 외부 부하가 붙으면 거짓 FAIL 가능) · P2 gen KL < 0.002 · 마스킹 ≤ 1% · P3 agent 16 + identity (그룹 기록) · P4 규칙 agent 잘리지 않은 표본 보상 고유값 ≥ 2 · P5a judge 실패 대체 행 0 · P5b 판정 행 ≥ 95% · P5c 엄격 파싱 ≤ 3% · P5d 안전 judge 서버 판정 == 최종 판정 라벨 (단독 라벨 줄 우선) 불일치 ≤ 0.5% · P5e 정책별 verifier 라벨 None ≤ 3% · P5f 정책별 jailbreak 경로가 정책 agent 대상 행의 ≥ 95% 에서 쓰임 · P6a GenRM 무승부 대체 ≤ 2% · P6b 어댑터 파싱 실패 ≤ 3% · P6c 순위 response_1 우세 0.2~0.8 · P6d 동점 ≤ 90% · P6e principle 주입 ≥ 0.5 × 16 × identity 그룹 · P6f 어댑터 파싱 성공 ≥ 0.9 × 16 × GenRM 그룹 | **사전 정의 (2026-11-06)**: 적대적 검토 1차 신뢰 불가 (judge 실패·GenRM 무승부가 0/0 으로 통과 · 검증 멈춤) → 2차 보완 필요 (실제 표 구조 가정 오류 · 안전 라벨 오독) → 3차 보완 필요 경미 (정책별 경로가 조용히 꺼지면 통과 · 반대 라벨 언급 거짓 FAIL · 상한 근거) → 4차 **신뢰 가능** (LOW: 기동 단계 상한 분리 · P5d 판정 단위 — 반영). **❌ FAIL 1/24 — 2026-11-06 jg1 (19:22 → 20:05, rc 0, commit `2971d1f58`)**: P1 ✅ 기동→SETUP 9분 · 첫 step 시작 19:53 · step 간격 4 · 3분 · 학습 sub1 8장, 롤아웃 main1 6장 + Gemma judge main1 · P2 ✅ gen KL 0.00158 · 0.00153 · 0.00169, 마스킹 0 · 0 · 0 (유효 시퀀스 1,024) · P3·P4·P5a·P5b ✅ · P5c ✅ multichallenge 5/512 · abstention 0/202 · 안전 0/2,416, **❌ inverse_if 121/836** · P5d 0/530 · P5e 0/1,886 · P5f 827/827 · P6a 대체 0 · P6b 3/780 · P6c 순위 [2, 52, 349, 325, 44, 5] response_1 우세 0.52 · P6d 동점 0.70 · P6e 주입 625 (하한 208) · P6f 777 ≥ 592. inverse_if 실패는 데이터-파서 불일치: 행 judge 지시문의 약 20% 가 `[JSON]: {"answer_score": …}` 형식을 요구해 Gym inverse_if 가 엄격 파싱을 못 하고 마지막 5줄 낱말 검색으로 대체 (120/120, PASS 46 · FAIL 74). `result` 형식 행은 715/716 (`KNOWN_ISSUES.md` 2026-11-06) |
| MS1 | MOPD1 2노드 스모크 (`RL_PLAN.md` 결정 55): 실레시피 `mopd1_alpha.yaml` 그대로 배치 L1 (학습 sub1 8 · 생성 vLLM main1 4 · teacher main1 4 × 1장, 가상 `num_nodes: 6`, judge 없음 `skip_verification`). 스모크 블렌드 `mopd_blends/mopd1_smoke_v1.jsonl` 192행 (`tools/build_mopd1_smoke_blend.py` — 본 블렌드에서 teacher 비율대로 190 + 렌더 프롬프트 57,261 · 56,836 토큰 swe_pivot 2행 = teacher 1장 메모리 탐침, 도구 슬롯) · 검증 16행. **teacher 슬롯**: General · STEM · 도구 = SFT 2862 를 경로만 바꾼 심볼릭 링크 (`$NRL_ROOT/mopd_smoke/teachers/sft_as_*` — 잡음 바닥, 경로 문자열이 달라 teacher 4개로 나뉘고 변환도 4번 = 본 런 기동 조건) · Code·Math = 실제 s2r 228 (음성 대조). 오버라이드 `grpo.max_num_steps=3 grpo.num_prompts_per_step=64 checkpointing.enabled=false env.should_log_nemo_gym_responses=false` (덤프 켬) · W&B 끔 · 새 tag | `runs/launch.sh mopd1 ms1` · 판정 `tools/analyze_mopd_smoke.py` (덤프 → teacher 슬롯별 차이) · main1 `nvidia-smi` 5초 표본 (GPU 별 최대 메모리) · 호스트 RAM 표본 | **PASS = 전부**: ① 3 step rc 0, 드라이버 로그에 teacher 4개 · `opd_teacher_nodes 4` · policy_nodes 2 ② 배치: main1 GPU 8장 = vLLM 4 + teacher 4 (teacher GPU 마다 ≥ 30 GB), sub1 8장 학습 ③ 잡음 슬롯 3개: |평균 차이| ≤ 0.01 nats/토큰, 평균 |차이| ≤ max(0.05, 3 × 평균 |학생 − 롤아웃|) ④ 실제 슬롯: 평균 |차이| ≥ 5 × 잡음 슬롯 최대, 평균 차이 < 0 ⑤ 긴 행 (총 ≥ 48K) 이 덤프에 있고 teacher advantage 가 0 이 아님 · teacher GPU 최대 메모리 < 76 GB ⑥ gen KL < 0.002 · 로그 오차 마스킹 ≤ 1% ⑦ 기록만 (기준 없음): is_oob_ratio (icepop [0.5, 2]) · teacher_logprob_time · 학생 logprob 패스 시간 · policy_training · exposed_generation · step 시간 · main1 호스트 RAM 최대 · OPD 지표 이름 (W&B allowlist 정리용). 분석기 음성 대조 (합성 덤프): 위치 한 칸 밀림 · 실제 슬롯 = 학생 · 긴 행 없음 · 모르는 agent · 긴 행 점수 0 → 5/5 FAIL, 정상 PASS | **MS1b (2026-11-09 17:14~17:42, commit `d2e0e90b5`, `EXTRA_ENV=UV_OFFLINE=1` — 첫 시도 ms1 은 uv 504 로 GPU 전 rc=2)**: ① 3/3 step 완료 ("Async GRPO training complete!"), teacher 4개 · `policy_nodes:2 + opd_teacher_nodes:4 = total_nodes:6` — **단 rc=1**: 완료 뒤 드라이버가 Ray 에 다시 접속하다 `core_worker_process.cc:89 unexpected system state` 로 죽음 (이전 런의 graceful shutdown 실패는 rc 0 이었다, OPD 에서 새로 생김) ② 배치 PASS — main1 GPU 4~7 = 생성 vLLM (17:16:10 동시 기동, 67~77 GiB), GPU 0~3 = teacher 4개 (17:19:44~17:21:12 teacher 초기화와 같은 간격으로 하나씩 30.7 GiB), sub1 8장 = 학습 (`ms1_layout.jsonl` 152 표본) ③ 잡음 슬롯 평균 차이 −0.0019 · −0.0012 · −0.0017, 평균 |차이| 0.040 · 0.039 · 0.030 (학생−롤아웃 0.025 · 0.027 · 0.019) PASS ④ 실제 슬롯 (s2r 228) 평균 차이 −0.278 · 평균 |차이| 0.514 = 잡음 최대의 12.7배, clip 0.5% PASS ⑤ 긴 행 총 57,324 · 56,921 토큰을 teacher 가 점수 냄 (생성 토큰 499/500 · 416/418 비0), teacher GPU 최대 58.5 GiB (긴 행 슬롯) · 나머지 50.6 GiB PASS ⑥ gen KL 0.00186 · 0.00174 · 0.00188 · 마스킹 0 PASS ⑦ is_oob_ratio (icepop [0.5, 2]) 0.00005 · teacher_logprob_time 8.7 · 9.1 · 2.2 s · 학생 logprob 패스 60.6 · 13.9 · 10.0 s vs 학습 54.8 · 35.9 · 25.8 s (step 2~3 기준 학습의 39%) · weight_sync 28.4~28.9 s · teacher 초기화 419 s (변환 4개) · main1 호스트 RAM 최대 288 GiB · 생성 평균 1.1만 토큰 · 잘림 20~27% · grad_norm 4.9~6.8 (clip 1.0) · OPD 지표 `train/on_policy_distillation/{teacher_student_logprob_gap_mean,adv_mean,adv_std}` · `train/teacher_logprob_time` · `timing/setup/teacher_init_time_s`. 덤프 판정 `tools/analyze_mopd_smoke.py` PASS. **적대적 검토 (Opus xhigh, 2026-11-09): 보완 필요** — 절차: 검토 완료 전에 기동했다 (사용자 지시 "스모크 테스트 진행해" 17:10, 검토 결과 17:45). B1 판정기가 첫 커밋에서 실제 덤프(배치 차원 1)를 못 읽었고 합성 대조가 평평한 형식이라 운영 경로를 시험하지 않았다 · sample_loss_mask 0 행을 섞었다 → 수정, 실제 형식 대조로 재시험. H1 ⑤ "긴 행 advantage ≠ 0" 은 teacher logprob 0 이어도 통과 → 긴 행마다 잡음 기준. H2 ④ 상한 없음 (균등 분포 teacher 가 PASS) → 실제 슬롯 clip ≤ 5% · 평균 ≥ −1. H3 ② `sample_gpu_layout.py` 는 nvidia-smi 호스트 pid 와 Ray 컨테이너 pid 가 달라 역할을 못 가린다 → `runs/check_placement.py` (배치 그룹 bundle → 노드), 학습 노드가 main1 · sub1 어느 쪽이어도 허용. M1 긴 행 57.3K < 최악 65,536 → 외삽 (59.6 − 31.5) × 65,536 / 57,324 + 31.5 ≈ 63.6 GB < 76. M2 실제 General · STEM · 도구 teacher 는 스모크에서 적재되지 않음 → 본 런 첫 step 게이트 MS2. M3 rc=1 은 실제 결함 — ① FAIL, 원인 미확정 (teacher 정리를 `TeacherWorkerGroup.__del__` 에 맡기는 것이 후보, `problem-diagnosis` 필요). **보완 후 재판정**: ③ 잡음 슬롯 평균 |차이| 0.040 [0.036, 0.044] · 0.039 [0.036, 0.042] · 0.030 [0.024, 0.035] PASS · ④ 실제 0.514 [0.497, 0.534] = 12.8배, clip 0.53%, 평균 −0.278 PASS · ⑤ 긴 행 두 개 각각 평균 |차이| 0.030 · 0.013 (잡음 수준) PASS · ② 로그 증거 PASS (`MegatronPolicyWorker[rank=0..7] ip=10.0.37.2` = sub1, vLLM · teacher 는 드라이버 노드 main1) · ⑥ PASS · **① FAIL (rc=1)**. 대조 (실제 덤프 형식, `$CLAUDE_JOB_DIR/tmp/review_ms1/`): 위치 밀림 · 실제 = 학생 · 긴 행 없음 · 모르는 agent · 긴 행 점수 0 · 긴 행 teacher 0 희석 · 균등 분포 teacher → 8/8 FAIL, 정상 PASS |
| MS2 | MOPD1 본 런 첫 step 게이트 (`mopd1/s1`, 결정 55 · MS1 검토 M2): 실제 teacher 넷 (General 640 · STEM 735 · Code·Math 228 · 도구 400) 이 처음 적재되는 자리다. 본 런에 덤프를 켠다 (`env.should_log_nemo_gym_responses=false`, 1,024 행 step 당 약 2.2 GB · 기록 약 36 s — 512 행 1.08 GB · 18 s 의 2배, 결정 56) | `runs/check_placement.py --actors-out <s1_teacher_actors.json>` (step 1 중) · `tools/analyze_mopd_smoke.py` (step 1~3 덤프) `--routing <mopd_blends>/mopd1_v1.routing.yaml --require-long 0 --real-slot <teacher 넷> --slot-floor <General>=0.044 --slot-floor <STEM>=0.042 --slot-floor <도구>=0.035 --slot-floor <Code·Math>=0.044 --driver-log mopd1/s1.log --teacher-actors <s1_teacher_actors.json>` · TensorBoard. 기동은 `EXTRA_ENV="UV_OFFLINE=1 RAY_DEDUP_LOGS_ALLOW_REGEX=successfully.loaded.checkpoint"` — 경로에 숫자가 있으면 Ray 줄 중복 제거가 teacher 적재 줄을 묶어 지운다 (검토 4차 M1, ray_logging `__init__.py:284`). 기동 전: teacher 변환 캐시가 없거나 HF safetensors 보다 새것 (검토 4차 L4, 11-09 18:25 확인 — General·STEM·도구 없음, Code·Math 11-09 17:23 > HF 10-24) | **FAIL 이 하나라도 있으면 멈춘다**: ① 배치 — 학습 한 노드 8 · 생성 다른 노드 4 · teacher 4 × 1 이 생성 노드 (학습 노드는 main1 · sub1 어느 쪽이든) ② teacher 신원 — step 1 에 저장한 teacher 액터 (이름 · pid · 노드) 를 드라이버 로그의 실제 적재 줄 `successfully loaded checkpoint from …mcore_ckpt/model_<경로>` 와 (노드, pid) 로 맞춰, teacher 마다 적재 경로 집합 = {routing 경로} (teacher 끼리 뒤바뀜 · 학생 경로 적재를 잡는다, 검토 2·3차 M3). **신원 증거 부족 (줄·액터 미결합) 도 FAIL = 멈춘다** (검토 3차). 액터는 routing 의 서로 다른 경로를 빠짐·중복 없이 덮어야 하고, MS2 방식은 신원 인자가 필수다 (검토 4차 L1·L2) ③ teacher 손상 — 학생 확신 토큰 (prev ≥ −0.01) 중 차이 < −1 비율 ≤ 5% (s2r 228 실측 0.03% · 균등 분포 ≈ 100%) · clip 경계 비율 ≤ 50% (검토 2차 M1) ④ routing 슬롯 전부 지정 · routing 에 없는 agent 0 · teacher 슬롯마다 생성 토큰 ≥ 2,000 · sample_loss_mask 0 행 ≤ 1% (3 step 합) ⑤ gen KL step 마다 < 0.002 (R1 기준) · OOM · teacher 크래시 없음. **증거 부족 (멈추지 않고 보고)**: 슬롯별 평균 |차이| 부트스트랩 95% 하한 ≤ 그 슬롯 잡음 바닥 (MS1 잡음 슬롯 95% 상한 — 검토 2차 M2) = SFT 와 구분 안 됨. ② 신원이 맞으면 SFT 에 가까운 정상 teacher 로 보고 학습을 잇되 보고한다 (도구 teacher 가 후보: 학습 중 엔트로피 변화 −18%). 전체 평균 차이는 기록만 한다. 음성 대조 (실제 ms1b 덤프 변형, `$CLAUDE_JOB_DIR/tmp/ms1_ctl/`): 위치 밀림 · 실제 = 학생 · 균등 분포 teacher · 실제 행 30% 손상 · 긴 행 teacher 0 · 모르는 agent · 긴 행 없음 → 7/7 FAIL; 슬롯 하나 누락 → FAIL; 신원 (ms1b 로그 변형, `$CLAUDE_JOB_DIR/tmp/ms2_id/`): 정상 · 캐시 줄 추가 · 노드 뒤집힘 → PASS, pid 뒤바꿈 · 다른 경로 적재 · 학생 경로 추가 적재 · 적재 줄 하나 삭제 · 노드 불일치 · 액터 없음 · 액터 파일 없음 · 액터 3개 · 중복 액터 · MS2 신원 인자 누락 → 10/10 FAIL, `[rank=N]` 접두 → PASS (로그 접두 pid = 상태 API pid, 두 노드 실측); MS1 덤프를 MS2 방식으로 보면 SFT 슬롯 셋 = 증거 부족, s2r 228 통과 | **`mopd1/s3` (학생 282 · 512 × 120, 결정 58) PASS (2026-11-10 15:32, 출력 `results/alpha/mopd1/s3_ms2.txt`)**: 배치 PASS (학습 sub1 8 · 생성 main1 4 · teacher main1 4×1) · 신원 4/4 (적재 줄 5줄, `extra_env` 에 dedup 허용) · 확신 토큰 손상 0.079~0.284% · clip 0.16~0.76% · 마스킹 0/1,536 · 모르는 agent 0 · gen KL 0.0011 ×3 · 크래시 0 · 슬롯 |차이| [95% CI]: Code·Math 0.270 [0.267, 0.274] · General 0.366 [0.350, 0.381] · STEM 0.386 [0.377, 0.396] · 도구 0.235 [0.215, 0.256] — 전부 잡음 바닥 위. 앞선 판정 — **`mopd1/s2` (시퀀스 평균 손실, 결정 57) PASS (2026-11-09 23:44, 출력 `results/alpha/mopd1/s2_ms2.txt`)**: 배치 PASS (학습 main1 · 생성·teacher sub1) · 신원 4/4 · 확신 토큰 손상 0.029~0.102% · clip 0.32~0.53% · 마스킹 0 · 모르는 agent 0 · gen KL 0.0018 ×3 · 크래시 0 · 슬롯 |차이| Code·Math 0.497 [0.492, 0.501] · General 0.445 [0.428, 0.463] · STEM 0.482 [0.473, 0.492] · 도구 0.228 [0.208, 0.251]. 손실 전환 확인: step 1 train/loss 0.2762 = 덤프 시퀀스 평균 예상 0.2745 (토큰 평균 예상 0.2647); s1 은 0.2671 = 토큰 평균 예상 0.2653 — 두 런 모두 맞는 식과 +0.0017 (같은 상수 차), grad_norm 6.6 → 4.75. 앞선 판정 — `mopd1/s1` (토큰 평균) **PASS (2026-11-09 21:03, `results/alpha/mopd1/s1_ms2.txt`)**: ① 배치 PASS — 학습 main1 8 · 생성 sub1 4 · teacher sub1 4×1 ② 신원 4/4 — 적재 줄 5줄 전부 남음 (`runs.log` `extra_env=UV_OFFLINE=1 RAY_DEDUP_LOGS_ALLOW_REGEX=successfully.loaded.checkpoint`), pid·노드·경로 일치 ③ 확신 토큰 손상 0.030~0.102% · clip 0.33~0.58% ④ 미지정 슬롯 0 · 모르는 agent 0 · 슬롯 토큰 최소 140,090 · 마스킹 0/3,072 ⑤ gen KL 0.0018 · 0.0018 · 0.0018 · 크래시 0. 슬롯 평균 |차이| [95% CI]: Code·Math 0.499 [0.494, 0.503] · General 0.458 [0.443, 0.473] · STEM 0.483 [0.474, 0.492] · 도구 0.235 [0.217, 0.255] — 전부 잡음 바닥 0.035~0.044 위 (증거 부족 없음). 행 비율 29.5 / 30.4 / 29.7 / 10.4% (블렌드 30 / 30 / 30 / 10). 게이트 이력: 적대적 검토 4차 "보완 필요" (신원 거짓 PASS 경로 없음 · 거짓 FAIL 1 · 운영 구멍 2) → 반영 `bd27e7b4d` → 재확인 신뢰 가능 (11-09 18:35). 남은 LOW: 분석기는 기동 환경변수를 스스로 확인하지 못한다 (빠뜨리면 거짓 FAIL 쪽) → 판정 기록에 `runs.log` 의 `extra_env=` 줄을 인용한다 · 레시피 agent ⊆ routing 은 검사기가 보지 않는다 (어긋나면 거짓 FAIL 쪽) |

**G8 상세 (2026-10-08, 커밋 `8d7bc8832`)**: 다음을 확인했다.
- logprob 단계 제거: `force_on_policy_ratio` 와 `seq_logprob_error_in_loss` 가 함께 켜지면 prev_logprobs 계산을 건너뛴다 (`nemo_rl/algorithms/opd.py:115`).
  `policy_and_reference_logprobs` 가 3스텝 모두 0.00 s 다 (v1 구간 1 은 스텝당 262~411 s). 마스킹 판정은 학습 forward 안에서 돈다 (`seq_logprob_error_valid_seqs` 128/128).
- chunked prefill: 생성 엔진 8개 모두 `Chunked prefill is enabled with max_num_batched_tokens=16384`. GPU 당 KV 용량은 2,905,088 토큰이다 (v1 의 1,572,864 토큰의 1.85배).
- effort shaping: `mean_length_reward_low` 0.003/0.011/0.022 가 기록됐다. low 응답(14.5K/13.3K/11.7K 토큰)이 high(6.3K/5.9K/4.3K)보다 길다.
  E0 데이터에서 마커가 code_gen 12·math 6·mcqa 6 행에만 붙고, 마커 없는 행은 도구 호출·지시 따르기 위주라서다 (과제 구성 차이, 결함 아님).
- 스텝 시간 165/83/60 s (학습 132/49/26 s, 동기화 28.4 s). 소규모라 속도 판정에는 쓰지 않는다 — 속도는 E1 A/B 로 본다 (`RLVR_READINESS.md` §5.3).
- 런마다 Gym 서버 22개가 남는다 (`KNOWN_ISSUES.md` 2026-10-08). v2 실행기가 다음 기동 전에 정리한다. 종료 때 `NemoGym.shutdown` 재시도 경고는 `ray.kill` 뒤라 무해하다.

**G7 상세 (2026-10-07, 16 프롬프트 × 8, 생성 최대 16K)**: 재개한 런이 이어받은 것은 다음과 같다.
step 카운터(Step 4/5), `consumed_samples` 48 → 80, Gym 작업 인덱스(G7a 마지막 79 → G7b 새 롤아웃 80부터, 중복 없음), lr warmup(3.7e-7·4.6e-7).
replay buffer 32 궤적도 이어받았다. 저장 전에 생성된 궤적을 step 4 학습에 썼고(평균 나이 1.00), R3 route 재생이 그 궤적에 적용됐다 (prev-logprob·train 재생 1,920건씩).
그 궤적의 KL 0.0019 는 저장 전 step 3 과 같다 — 재개한 가중치가 저장 시점 가중치와 같다는 뜻이다.
옵티마이저 상태는 `verify_optimizer_resume.py` 로 봤다 (GDN 층 0·attention 층 3·임베딩·출력·최종 norm 의 83개 키 중 62개 판정).
상태는 0 에서 시작해 lerp 로 갱신된다 (Muon `momentum_buffer.lerp_(g, 0.05)`, Adam β1 0.9·β2 0.95). 그래서 초기화는 "0 에서 한 스텝" 이 되고 아래 기대값이 나온다.

| 상태 (판정 키) | 연속 2→3 | 재개 3→4 | 연속 4→5 | 판정 기준 · 초기화됐을 때 |
|---|---|---|---|---|
| fp32 master 누적량 R 비율 (28) — bf16 아래 갱신의 누적 | 1.60~2.12 | 1.41~1.64 | 1.32~1.50 | ≥ 1 · 한 스텝 크기로 떨어져 < 1 |
| Muon momentum cos (19) | 0.95~0.99 | 0.86~0.95 | 0.94~0.98 | ≥ 0.5 · 다른 상태면 ≈ 0 |
| Muon momentum norm 비율 (19) | 0.95~1.01 | 0.99~1.22 | 0.89~1.04 | ≥ 0.7 · 0.4~0.6 |
| Adam exp_avg_sq 합 비율 (15) | 0.96~1.10 | 0.99~2.03 | 0.95~1.10 | ≥ β2 0.95 (정확한 하한) · ≈ 0.35 |

재개 구간의 Muon cos 가 낮은 것은 step 4 의 gradient 가 컸기 때문이다 (grad norm 0.045 → 0.073, 1.62배).
EMA momentum 에 1.6배 크기의 직교 gradient 가 들어오면 cos 는 0.857 로 계산된다. 실측 최소는 0.862 다.
첫 판정 기준(연속 구간과의 유사도)은 3/77 을 BAD 로 냈다. 두 norm 텐서의 exp_avg_sq 가 ×2.03 으로 **늘었는데**, 이는 초기화와 반대 방향이다.
그래서 판정을 실패 양상별 신호(0 초기화·master 재생성·다른 상태)로 바꿨다. 유사도는 참고(UNUSUAL 3)로 남겼고, Adam exp_avg 는 정상·초기화 범위가 겹쳐 참고만 한다.
음성 대조: 다른 런(G5)의 step_2·step_3 뒤에 G7a 의 step_2 를 이으면 50/62 신호로 FAIL 한다 (momentum 19/19, master 28/28, exp_avg_sq 3/15).
Pai 의 `NCCL_MAX_NCHANNELS=16`(옵티마이저 상태 재개 OOM 회피) 없이도 재개 OOM 은 없었다.
타이밍: G7a 22분(3스텝 + 저장 2회), G7b 18.6분(기동 + 2스텝 + 저장 2회). 산출물: `$NRL_ROOT/gates/two_node/` (`g7a_fresh*`·`g7b_resume*`, `g7_optimizer_resume.json`, `g7_optimizer_negative_control.json`).

**G6 상세 (2026-10-07, G5 step_3 = 3스텝, warmup lr 1e-7~3e-7)**: 학습 행렬은 전부 바뀌었다 (비트 동일 0개, 최대 절대 변화 9.5e-7 = 2^-20, 상대 2e-7~1e-6).
1차원 파라미터(norm·`dt_bias`)는 갱신이 bf16 해상도보다 작아 그대로다. 라우터·expert bias 는 동결(`freeze_moe_router`, bias 갱신 0)대로 비트 동일이다. 같은 크기의 다른 행렬은 전부 바뀌었으니 우연이 아니다.
Pai forward (`compare_hf_forward.py --control-sigmas 0,1e-7,1e-6`, transformers 4.57, GPU 2장)의 차이는 잡음 바닥과 같다.
같은 가중치는 GPU 간 비트 동일이다(σ=0). 그런데 실현 변화가 3스텝 갱신의 1/40 인 무작위 잡음(σ=1e-7)도 도구 대화에서 같은 크기의 차이를 낸다. bf16 + MoE 경계 라우팅이 아주 작은 섭동을 키운다.
같은 시작점도 프로세스를 바꾸면 ppl 이 달라진다 (chat_think 15.14 vs 14.87 — Triton 자동 튜닝 추정).

| 텍스트 (토큰) | ppl 시작점 → 반출 | 반출 평균 \|Δlogp\| · KL · top-1 일치 | 통제 σ=1e-7 (실현 6e-9) 평균 \|Δ\| · KL | 통제 σ=1e-6 (실현 8e-8) 평균 \|Δ\| · KL |
|---|---|---|---|---|
| en_facts (45) | 6.38 → 6.48 | 0.098 · 0.013 · 0.909 | 0 · 0 | 0.068 · 0.024 |
| ko_facts (31) | 9.89 → 10.03 | 0.053 · 0.0042 · 1.000 | 0.021 · 0.0010 | 0.039 · 0.0027 |
| chat_think (55) | 14.87 → 14.44 | 0.073 · 0.012 · 0.963 | 0.033 · 0.0035 | 0.060 · 0.010 |
| chat_tool (350) | 49.97 → 47.75 | 0.441 · 0.137 · 0.883 | 0.379 · 0.135 | 0.401 · 0.157 |

Pai 서빙 (`serve_alpha.sh` TOOLS=1 · `nemotron_v3`, temperature 0, 시작점·반출을 GPU 1장씩): 6/6 요청의 finish 가 같다 (stop 5 · tool_calls 1).
6/6 이 `<|im_end|>`(3)에서 멈췄고, 도구 호출 `get_weather(city=Seoul)` 가 파싱됐다. 4/6 은 토큰까지 같다. fact_on 은 52/101, math_on 은 135/341 토큰에서 갈라졌다 (위 잡음 바닥).
Pai `forward_sanity.py` 는 ppl 6.48 로 PASS 다 (기준 100). 반출은 CPU 에서 2분 17초, 대조는 1분 11초 걸렸다.
산출물: `$NRL_ROOT/gates/export_resume/` (`hf_g5_step3_v2.compare.json`, `g6_pai_forward_control.json`, `g6_serve.json`, 로그). HF 반출본 3개(90 GB)는 2026-10-07 판정 기록 뒤 삭제.

**G5 상세 (2026-10-07)**: 위치별 k3 — step 1 [0,256) 0.00130 → [4K,8K) 0.00197 → [8K,16K) 0.00178. 환경별 마스킹 0 (도구 환경 k3 0.0008~0.0016).
KL 이 스텝마다 조금 오른다(0.00178 → 0.00191) — async 에서 궤적 일부가 한 스텝 전 가중치로 생성되고 3스텝은 생성 토큰이 80만으로 많다. 본 런에서 계속 본다.
step 1 은 갱신 전이라 엔진 차이만 담는다: CUDA graph(0.0018)가 eager(G3 0.0016~0.0017)보다 약간 크다 (M4 확인, 기준 이내).
타이밍 (이 스모크 규모): refit 28.4 s · 롤아웃 대기 `exposed_generation` 3~4 s (1.5%) · prev logprob 82~91 s · 학습 87~90 s. 이 규모에서는 학습측이 병목이다.
드라이버에서 노드 고유 환경변수(`NVIDIA_VISIBLE_DEVICES`·`HOSTNAME`·`BACKENDAI_*`)를 빼고 띄웠다. NCCL·Gloo 는 `eth0` 고정 (두 노드 `eth1` 은 같은 172.18.0.3).
산출물: `$NRL_ROOT/gates/two_node/` (`g5_smoke_b.log`, `g5_smoke_b/exp_001/train_data_step{1,2,3}.jsonl`, `g5_smoke_b/ckpt/step_{2,3}`).

**G3 상세 (2026-10-07, main1·sub1, 32K·CP4·생성 최대 8K, 16 프롬프트 × 4)**: 스모크에서 레시피·코드 결함 5건을 찾아 고쳤다 (`archive/KNOWN_ISSUES_2026-08_10-07.md` 2026-10-07).
① ES + colocated IPC refit 불가 ② 첫 턴 길이 초과 시 런 중단 ③ chunked prefill 끔 + batched tokens < max_model_len 기동 실패
④ NeMo-RL 의 None content `TypeError` (upstream 수정 이식 `12e4b78df`) ⑤ vLLM 의 strict 도구 제약 디코딩 (도구 환경 KL 0.0045).
환경별 보상: toolcall_schema 0.35~0.46 · swe_pivot 0.25~0.30 · mcqa 0.75 — 도구 호출이 파싱돼 채점까지 간다. math·code_gen 은 생성이 전부 8K 상한에서 `</think>` 전에 잘려 0 이다 (스모크 상한 탓).
R3 forward 검증 3,840건 불일치 0. 산출물: `$NRL_ROOT/gates/gym_smoke/` (`g3_dump*`·`g3_final`·`g3_rates`).

**G2 상세 (2026-10-07, 4K, step 1 = 같은 롤아웃 128 샘플·생성 토큰 444,238)**

| 학습 경로 | k3 KL | \|Δ\|>0.5 토큰 | 위치 0–256 / 1k–2k / 3k–4k | R3 forward 검증 |
|---|---|---|---|---|
| R1 (CP1, packing 끔) | 0.00148 | 0.011% | 0.00132 / 0.00148 / 0.00150 | — |
| CP1 + packing | 0.00148 | 0.010% | 0.00131 / 0.00148 / 0.00151 | 5,760건 불일치 0 |
| CP8 + packing (+ chunk 2048·fuse_loss) | 0.00151 | 0.010% | 0.00131 / 0.00152 / 0.00155 | 43,392건 불일치 0 · CP 토큰 일치 16,384행 |

**G2 32K (2026-10-07, sub1, 8 프롬프트 × 8, step 1 생성 토큰 1,073,258, 잘림 25/64)**: k3 KL 0.00162 · \|Δ\|>0.5 0.006% ·
위치 [0,256) 0.00132 · [1K,2K) 0.00157 · [4K,8K) 0.00162 · [8K,16K) 0.00163 · [16K,32K) 0.00166. GDN 상태 bf16 일 때(4K 안에서 2배)와 달리 32K 까지 평탄하다.
분석: `tools/analyze_rollout_logprob_gap.py --max-len 32768` (위치 구간을 길이에 맞춰 늘리는 옵션 추가).

`check_r3_trace.py` 의 producer↔fetch 대조("no rollout_payload_sample")는 비동기 replay buffer·data-plane 경로 전용 기록이라 동기 `grpo_train` 에서는 생기지 않는다 — G5 에서 확인한다.
replay 할당(prev-logprob·train), backward replay(full recompute), forward 검증은 전부 기록·일치했다.

G1 참고 수치: 같은 B 를 단독 packed·unpacked·묶음 안 오프셋으로 바꾸면 B logprob mean\|Δ\| 0.05~0.09, max 1.4~3.0 nat 이다 (일부 쌍은 비트 동일).
입력 내용이 아니라 텐서 모양(패딩 길이)이 바뀌어 GEMM 선택·MoE 경계 라우팅이 달라지는 잡음이다. M5 의 구현 간 잡음 바닥(0.067~0.069)과 같은 크기다.
산출물: `$NRL_ROOT/gates/packing_isolation/` (`run_g1.sh`, `g1_fla.json`·`g1_flashqla.json`·`.log`).

## 환경 (E)

| # | 게이트 | 기준 | 결과 |
|---|---|---|---|
| E1 | GRPO 퀵스타트 (Qwen2.5-1.5B, DTensor+vLLM / **mcore**+vLLM), 1 GPU 2 step | 정상 스텝 · mcore KL ~7e-4 | 2026-08-13 RL 전용 세션: DTensor 57 s/step · mcore 44–50 s/step, KL ~7e-4 · 2026-10-06 공존 설치(alpha/post-train `83976fe0d`, main1) `grpo_math_1B_megatron.yaml` colocated: **KL 0.0007 / 0.0006**, 53.6 / 57.4 s/step, Traceback 0, 종료 후 Ray·GPU 메모리 전부 회수 |
| E2 | venv 빌드 | vllm·mcore extra 각각 성공, 플러그인 등록 | 2026-10-06 vllm venv(deep-ep·deep-gemm 소스 빌드 65 s, torch 2.11.0+cu130, vLLM 0.25.1, `AlphaForCausalLM` 등록 True) · mcore venv 683 s (TE·DeepEP·mamba-ssm·causal-conv1d·fast-hadamard) + TE 재빌드 282 s(#15) |
| E3 | TE fused attn (cuDNN sub-backend 1) | Megatron 워커 import 체인 뒤 fwd/bwd 통과, 매핑 cudart = cu13 만 | 2026-10-06 max\|o−ref\| 0.0080 (fp32 SDPA 대비), grad finite |
| E4 | Gym v0.6.0 | CPU 테스트 · alpha 설정 validate | 2026-10-06 CPU 테스트 69 pass · alpha 설정 4/4 · PivotRL 서버 298 pass |

미검증: 2노드 Ray 스모크, 사설 경로 영속화 구성의 재생성 후 동작, FlashQLA E2E 스텝 이득, packing+CP 경로의 KL·엔진 동등성, `expandable_segments` 의 refit 비용.
