# alpha post-training recipes

alpha_v2 (15.08B hybrid GatedDeltaNet+MoE, `model_type: "alpha"`) post-training on NeMo-RL.
Nemotron-3-Ultra 레시피(이 리포 `examples/nemo_gym/nemotron-3-ultra/`, 구 `ultra-v3` 브랜치 `examples/configs/ultra/`)를 참조 원형으로 삼는다.

| 보려는 것 | 문서 |
|---|---|
| 지금 상태 · 다음 할 일 · 열린 결정 | [`docs/STATUS.md`](docs/STATUS.md) |
| 지침 (모델 불변량 · 레시피 규약 · 함정 표) | [`CLAUDE.md`](CLAUDE.md) |
| 문서 색인 | [`docs/README.md`](docs/README.md) |
| 검증 게이트 | [`docs/GATES.md`](docs/GATES.md) |

## 레시피

| 파일 | 단계 | 비고 |
|---|---|---|
| `grpo_alpha_smoke.yaml` | 8-GPU 1노드 GRPO 드라이런 + KL 게이트(R1). **alpha RL 기본값 포함** — vLLM GDN 재귀 상태 fp32(`generation.vllm_kwargs.mamba_ssm_cache_dtype`) + R3(`router_replay`) + 멀티턴 경계 `<\|im_end\|>`(`generation.vllm_cfg.turn_end_token_id: 3`). 이후 alpha 레시피는 이 파일을 상속 | 게이트 결과 `docs/GATES.md` R1·R3 |
| `grpo_alpha_smoke_muon.yaml` | 위 + Muon(`dist_muon`, SFT 동역학 정렬: nesterov · extra_scale 0.2 · beta2 0.95 · 필수 off 4개) | 게이트 결과 R1·R2 |
| `student_rlvr1_alpha.yaml` | RLVR 1단계 골격 (GRPO + Gym, 최대 128K, 2노드). Ultra `student_rlvr1` + alpha 기본값 + 위험 가드 | 결정 D1~D7·16·17 반영 (생성 상한 64K·loss 안 마스킹). 게이트 G1~G3·G5~G8 PASS, E1 레버(chunked prefill·age 2) 채택. 1단계 학습 전 차단 과제(GenRM·judge·sandbox·code_gen 긴 응답)와 rollout 속도 작업 진행 중 (`docs/STATUS.md`) |
| `teacher_tool_alpha.yaml` | 1차 도구 사용 warm-up teacher — Gym 단일 스텝 도구 호출 3종, 400 스텝, Muon lr 3e-6 | 결정 19·20·22. 2026-10-10 완료, teacher 체크포인트는 τ³ 로 고른다 (`docs/STATUS.md`) |
| `teacher_swe_pivot_alpha.yaml` | agentic teacher 단계의 SWE 피벗 teacher 파일럿 — Gym `swe_pivot` 단일 스텝, 고유 피벗 3,850 × 2 에폭 = 120 스텝, Muon lr 3e-6. 블렌드는 `tools/build_swe_pivot_blend.py` | 결정 59 · 61 · 64. 2026-11-13 완주, SWE-V 8.4 (시작점 12.0) 로 폐기 |
| `teacher_terminal_pivot_judge_alpha.yaml` | terminal 피벗 teacher, 논문 방식 보상 — Gym `terminus_judge` (유사도 0.95 + Gemma judge, 롤아웃 6장 + judge 2장). judge 게이트는 `tools/measure_judge_terminus.py` (TJ1) | 결정 65. 2026-11-16 초안 (블렌드 · 스텝 미정), 기동 전 |
| `teacher_terminal_pivot_alpha.yaml` | agentic teacher 단계의 terminal 피벗 teacher — Gym `terminus_judge_string_only` (유사도 임계 0.7), 프로파일링으로 거른 6,424 행 × 2 에폭 = 200 스텝. 블렌드는 `tools/build_terminal_pivot_blend.py` | 결정 62 · 63. `p2` 2026-11-15 완주, TB-2.1 하락으로 채택 안 함 (결정 65) |
| `teacher_stem_alpha.yaml` | 1차 STEM teacher — 롤아웃 6장 + Gemma judge 2장 (`grpo.py` 부분 노드 배치), 820 스텝, lr 5e-6 | 결정 18·19·21·23·24. 2026-10-14 완료 (`hf/hf_step_00735`), 마지막 25 step 은 256 배치 |
| `teacher_codemath_alpha.yaml` | 1차 Code·Math teacher 1단계 (32K) — code_gen + math-verify, judge 없음 → 롤아웃 8장, 64 배치 282 스텝 2 에폭, lr 5e-6, `rollout_overprovision: 4` (결정 31) | 결정 30·32·33. 블렌드 `teacher_codemath_s1_v1.jsonl` 9,028 (`tools/build_codemath_stage1_blend.py`). 2단계(48K)는 1단계 로그로 블렌드를 다시 뽑는다 |
| `teacher_codemath_s2_alpha.yaml` | Code·Math 2단계 (32K) — 1단계 결과 `hf_step_00282` 시작, P0-4 난이도 지도의 학습 구간(1~7/8)만 · code 1~2/8 두 번, 175 step (1 에폭), held-out 검증 20 step 마다, 프롬프트별 롤아웃 기록 (결정 38) |
| `teacher_codemath_s3_alpha.yaml` | Code·Math 3단계 (48K) — 2단계 결과 `hf_step_00175` 시작, 전체 후보 53,418행을 DAPO 동적 샘플링(`drop_zero_std_groups`)으로, 프롬프트 256 · 초과 할당 250 · 궤적 나이 1, 데이터 한 바퀴 115 step 씩 블렌드 갱신 (결정 39) |
| `teacher_mixed_alpha.yaml` | 미학습 풀 혼합 teacher — MOPD1 학생 `hf_step_00120` 시작, calendar · 구조화 출력 v4 · IPI · python 도구 수학 · terminal 피벗 23,890 행을 DAPO 동적 샘플링으로, 128 × 16 · 초과 할당 320 · 궤적 나이 1 · lr 3e-6 · 두 바퀴 약 106 step (결정 105 · 108). 블렌드 `tools/build_mixed_blend.py`, 스모크 `tools/mixed_smoke.py` (`docs/GATES.md` "MX1"). 런 `s2` (결정 112) 는 python 도구 수학을 뺀 `teacher_mixed_nopymath_v1` 20,325 행 · `grpo.max_num_steps=90`. calendar 채점기 패치 (Gym 패치 0005) 의 검증은 `tools/calendar_extract_difftest.py` · `tools/calendar_server_stalltest.py` |
| `teacher_codemath_s3r2_alpha.yaml` | Code·Math 3단계 2바퀴 — 1바퀴 ckpt 재개, 롤아웃당 업데이트 4회(GBS 512, `force_on_policy_ratio` 끔, clip 0.2/0.28 활성), lr 3e-6, 갱신 블렌드 (결정 41) |
| `teacher_codemath_s3r2_resume_smoke.yaml` | 2바퀴 재개 스모크 (단계별 검증 ②) — 1바퀴 ckpt 하드링크 사본에서 2바퀴 레시피를 16 프롬프트 · GBS 64 로 1 step 학습·저장 (약 20분; 옵티마이저 로드·가드·logprob 패스·전역 배치 4개·지표 확인) |
| `student_rlvr2.yaml` | RLVR 2단계 | 미작성 |
| `teacher_codemath_s2r_b_alpha.yaml` | Code·Math 2단계 롤백 재개 (안 B) — **step 228 = Code·Math teacher** | 결정 42·48 |
| `teacher_codemath_code_alpha.yaml` · `teacher_codemath_code2_alpha.yaml` · `teacher_codemath_math_alpha.yaml` | s2r 228 에서 코드만 · 코드 라운드 2 · 수학만 이어 학습한 라운드 (MOPD1 teacher 로는 쓰지 않음) | 결정 44~47 |
| `teacher_general_alpha.yaml` | 1차 General (chat · IF) teacher — **step 640 = General teacher** | 결정 18·19·50~54 |
| `mopd1_alpha.yaml` | **MOPD1** — 학생 Code·Math 1단계 282 · teacher General 640 · STEM 735 · Code·Math 228 · 도구 400, 512 × 120 step · 시퀀스 평균 손실 · warmup 3 · lr 3e-6. 본 런 `mopd1/s3` (2026-11-10~11, 성공) | 결정 55~58 · `docs/GATES.md` MS1 · MS2 · 결과 `docs/study/benchmark_results.md` §0.5 |
| `mopd2_alpha.yaml` | **MOPD2** — 학생 MOPD1 120 · teacher General 640 · 혼합 `s2` 90 (calendar · 구조화 출력 v4 · IPI) · workplace 114 · 학생 자신 (STEM · 코드 · 수학 · 단일 스텝 도구), 학습 설정은 `mopd1_alpha.yaml` 상속. 블렌드 `mopd2_v1.jsonl` 61,440 행. 2026-12-14 CPU 준비 (미기동) | 결정 114 · 115 · `docs/GATES.md` "MS1 · MS2 의 MOPD2 적용" · `docs/RL_DATA.md` §9 |
| `mopd2_swe_alpha.yaml` | **MOPD2 teacher 다섯 변형** (결정 117) — `mopd2_alpha.yaml` 상속 + SWE teacher `teacher_swe_e2e` `s8` step 52 (swe_pivot 행 채점) · `cluster.num_nodes: 7` · 생성 3 장 + teacher 5 장. 블렌드 `mopd2_swe_v1.jsonl` 61,440 행 (swe_pivot 2,211 = 3.6%). 2026-12-15 CPU 준비 (미기동 — 기동은 승인 대상) | 결정 117 · `docs/GATES.md` "MS2 의 teacher 다섯 변형" |

## 디렉토리

| 경로 | 내용 |
|---|---|
| `vllm_alpha_plugin/` | vLLM 플러그인 패키지 (커밋 `599b58ac3`, pyproject 의 vllm extra + uv source 로 연결). `vllm.general_plugins` 엔트리포인트로 stock 0.25.1 휠에 `AlphaForCausalLM` 등록. qwen3_next 서브클래스 + 표준 RMSNorm 전면 교체(융합 QK-norm 커널은 zero-centered +1.0 하드코딩이라 비활성화) + FusedMoE DSV3 인자(`apply_routed_scale_to_output=False` 의도적) |
| `runs/launch.sh` | RLVR 런 실행기 (2026-10-08): `launch.sh <campaign> <tag> [override]`. 산출물은 리포 워크스페이스의 `results/alpha/<campaign>/` (gitignored: 로그 디렉토리·드라이버 로그·`runs.log`·`ckpt/`), wandb 는 RL 전용 프로젝트 `alpha-rl` (group = campaign). 기동 전: 살아 있는 런 액터 없음 확인(`runs/gpu_check.py` `NRL_RUN_ACTORS`) → 남은 Gym 서버 정리(`runs/gym_cleanup.py`, GPU 를 쥔 judge 포함) → GPU 점유 검사 (2026-10-10 순서 변경). 이전 런(v1·E0·E1·v2 구간 A)은 `$NRL_ROOT/runs/` 에 남아 있다. 레시피는 `RECIPE` (기본 `student_rlvr1_alpha.yaml`) |
| `tools/verify_*.py` | 검증 게이트 (`docs/GATES.md` M1·M2·M4·R2·R3·D1·G1·G7). `verify_chat_render_parity.py` 는 CPU 전용 렌더 패리티(R3), `verify_packing_isolation.py` 는 packing 상태 누출(G1), `verify_optimizer_resume.py` 는 재개 전후 옵티마이저 상태 연속성(G7, CPU) |
| `tools/check_alpha_recipe.py` | 레시피 실행 전 검사 (CPU) — R3+router fusion·파서·Ultra token id·GBS 나눗셈·CP 패딩·eos 등 |
| `tools/engine_parity_*.py` | SFT 엔진(Pai)↔RL 엔진(NeMo-RL) forward·gradient 동등성 (M5). `_pai` 는 Pai 환경, `_nemorl` 은 NeMo-RL 워커 venv, `_hf` 는 제3 기준, `_compare` 가 판정 |
| `tools/measure_train_memory.py` | 학습 스텝 메모리·처리량 실측 (R4·R5) — Ray 없이 torchrun 으로 `MegatronPolicyWorkerImpl` 을 직접 만든다. recompute 변형·합성 R3 route·스텝당 마이크로배치 수 |
| `tools/measure_bf16_delivery.py` | 학습 체크포인트의 fp32 갱신이 bf16 가중치에 반영된 비율 (CPU, 시작점 HF 대비). 보상이 평탄할 때 lr 이 반올림 경계에 막혔는지 잰다 (`docs/KNOWN_ISSUES.md` 2026-10-08) |
| `tools/measure_judge_p04.py` | judge 검증 (P0-4) — 생산 Gym judge 코드(equivalence · math_with_judge)를 살아 있는 judge 서버에 그대로 호출해 양성·음성 쌍의 수용·거부율, 판정 파싱 실패, 처리량을 잰다. `gold_regex_defect` 는 정답이 자기 `output_regex` 에서 잘리는지 판정한다 (교체 도구 · 검사기 공용) |
| `tools/fix_stem_sci_regex.py` | STEM 블렌드의 Science-v1 정답 추출 결함 행(정답이 자기 `output_regex` 에서 잘림)을 같은 agent · 분야 · 정답 형식의 결함 없는 행으로 제자리 교체 — 벤치 오염 검사 · 교체 후 잘림 0 확인 (결정 25) |
| `tools/gen_hf_reference_logits.py` | M2·M4 의 HF 참조 로짓 생성 (Pai 환경 전용) |
| `tools/analyze_rollout_logprob_gap.py` | rollout-vs-train logprob 어긋남 분해 (CPU) — R1 진단 |
| `tools/analyze_vllm_request_trace.py` | vLLM 요청별 시각 기록(`NRL_VLLM_REQUEST_TRACE_DIR`) 분석 (CPU) — rollout 긴 꼬리를 대기·prefill·디코딩으로 분해, 긴 요청의 대기 비중·속도, 구간별 동시 실행 수 |
| `tools/analyze_dump_agent_stats.py` | 학습 데이터 덤프(`train_data_step*.jsonl`)의 agent 별 통계 (CPU) — 샘플 수·학습/생성 토큰 비중·잘림(요청별 상한·총 길이)·보상 > 0·advantage 0 비율 (`docs/RLVR_READINESS.md` §5.6) |
| `tools/analyze_gym_logprob_gap.py` | Gym 경로 logprob 어긋남을 시퀀스·환경·호출 구간별로 분해 (CPU) — G3 진단 |
| `tools/teacher_pool_index.py` · `tools/teacher_pool_build.py` | 1차 teacher Code·Math 후보 풀 — 원천 색인 → 문제 단위 중복 제거·정규 행 선택·벤치 오염 제거·사전 측정 목록 (CPU, `docs/RL_DATA.md` §5.6 P0-2) |
| `tools/filter_rl_blend.py` · `tools/measure_blend_prompt_lengths.py` | RL 블렌드 환경 필터(`--preset judge_free`, D1) · 첫 턴 프롬프트 길이 데이터 게이트 (`max_model_len` 초과 행은 런을 멈춘다) |
| `tools/export_rl_hf.sh` | **RL 체크포인트 → Pai 호환 HF 반출은 이것으로만** (G6). 변환 → 메타데이터 시작점 복사 → `compare_hf_weights.py` 대조. 변환기 출력 그대로는 Pai 가 토크나이저를 못 읽는다 |
| `tools/compare_hf_weights.py` · `tools/compare_hf_forward.py` | 반출 HF ↔ 시작점 대조: 텐서·동결·dtype (CPU) · Pai 환경 config·토크나이저·forward + 잡음 바닥 통제 (G6) |
| `tools/build_mopd1_blend.py` · `tools/build_mopd1_smoke_blend.py` | MOPD1 블렌드 (teacher RL 블렌드 재사용 30 / 30 / 15+15 / 10%, 중복 · teacher 검증셋 · 벤치 오염 제거, 프롬프트 32,768 상한) → `mopd1_v1.jsonl` + `.routing.yaml` · 스모크 블렌드 192 행 |
| `tools/build_mopd2_blend.py` · `tools/build_mopd2_smoke_blend.py` | MOPD2 블렌드 (결정 115 의 몫 — General 30 · calendar 10 · 구조화 출력 v4 13 · IPI · workplace 전부 · STEM 15 · 코드 10 · 수학 10 · 도구 8%, 1 차 도메인은 MOPD1 이 안 쓴 행) → `mopd2_v1.jsonl` + `.routing.yaml` (`--swe-rows -1` 은 도구 몫 안에서 swe_pivot 을 SWE teacher 슬롯으로 떼어 `mopd2_swe_v1`) · 스모크 블렌드 192 행 (agent 30 종 전부 + 긴 행 2) |
| `tools/analyze_mopd_smoke.py` | MOPD 게이트 MS1 · MS2 판정기 (CPU) — teacher 슬롯별 차이 · 잡음 바닥 · teacher 손상 · teacher 신원 (적재 줄 ↔ Ray 액터 · 런이 쓴 라우팅 ↔ routing 파일) · 턴 상한 · 도구 실행 (2026-12-14 추가) |
| `tools/judge_mopd2_smoke.py` · `tools/mopd2_smoke_selftest.py` | MOPD2 판정 명령 (슬롯 · 턴 상한 · 도구 기준을 한 곳에 고정해 `analyze_mopd_smoke.py` 를 부른다) · 그 명령의 음성 대조 111 건 (합성 덤프, CPU — teacher 넷 86 + 다섯 teacher 25). routing 이 SWE teacher 를 포함하면 `--mode ms2` 만 받고 SWE 슬롯에 `--fresh-slot` (이 런의 변환 저장 줄 + 채점 줄 수) 을 붙인다 |
| `tools/analyze_mopd_slots.py` | MOPD 덤프의 teacher 슬롯별 step 추이 (CPU) — 시퀀스 · 토큰 평균 차이 · 길이 · 잘림 · 손실 집계 기대값 |
| `tools/paired_bench_compare.py` | 같은 문항 짝지은 벤치 비교 (CPU) — Pai lm_eval 표본 · LCB 롤아웃, Bonferroni 구간 |
| `runs/check_placement.py` · `runs/sample_gpu_layout.py` | 런 중 배치 그룹 → 노드 · GPU 배치 판정 + teacher 액터 (pid · 노드) 저장 (MS2 ①②) · 노드별 GPU 메모리 표본 |
| `runs/eval_lcb.sh` · `tools/summarize_lcb.py` | LiveCodeBench v5 322 × 4 @32K (16 GPU, Gym code_gen 채점). 완료 판정은 `DONE` 이 아니라 `lcb_summary.json` 존재로 (KNOWN_ISSUES 11-11) |
| `tools/export_watch.sh` | 본 런 체크포인트를 N 스텝마다 `export_rl_hf.sh` 로 반출하는 감시 루프 (keep_top_k 가 지우기 전에) |
| `tools/wandb_seed_from_run.py` | 다른 런의 step N 가중치에서 시작하는 런의 W&B 곡선을 앞 런에 이어 붙인다 — 앞 런의 step 1 ~ N 이력을 새 W&B 런에 복사 (`--apply` 없으면 읽기만). 런은 `++logger.wandb.step_offset=N` 으로 띄운다 |
| `tools/analyze_gym_full_results.py` | Gym 전체 결과(오프라인 W&B 표)에서 judge 판정 파싱 실패율 · 재판정(`check_full_generation_on_fail`) 시도·성공 · rdkit 추출 실패를 센다 (CPU, J1). `should_log_nemo_gym_responses: true` 레시피는 덤프를 안 남기므로 게이트에서 `WANDB_MODE=offline` + 표 켬으로 남긴다 |
| `tools/analyze_reward_penalties.py` | Ultra reward_penalties 4종을 롤아웃에 오프라인으로 적용해 발동률·오탐(보상 > 0 이 0 으로 깎이는 수)을 잰다 (CPU) |
| `tools/bench_flashqla.py` | FlashQLA 벤치 3구성: fla-MHA / qla-MHA / qla-네이티브GQA (K1) |
| `tools/inject_identity_blend.py` | RL 블렌드 identity 주입 (`docs/RL_DATA.md` §2) |
| `gym_plugins/resources_servers/rdkit_chemistry/` | Gym 0.6.0 에 없는 Ultra rdkit 화학 행 채점 서버 (정수 정답 일치, 테스트 17건). STEM 레시피가 `NEMO_GYM_EXTRA_ROOTS` 로 싣는다 |
| `gym_plugins/resources_servers/alpha_web_search_mcqa/` · `tools/check_web_search_mcqa.py` | 검색 객관식 환경 — Gym `google_search` 의 검색 백엔드를 Tavily 로 (결정 72 · 73, 테스트 50건). 검색 백엔드 장애가 있던 롤아웃은 `mask_sample`. 사전 검사 도구는 데이터 행 ↔ 서버 정합과 실제 한 문항 (`--live`) 을 본다 (GATES WS1) |
| `gym_plugins/responses_api_models/alpha_vllm_model/` | Gym 정책 서버 플러그인 — 도구 정의의 `strict` 를 유지한다 (결정 13). `NEMO_GYM_EXTRA_ROOTS` 로 싣는다 |
| `docs/` | 문서 — 색인 [`docs/README.md`](docs/README.md) |
| `skills/alpha-rl/` | Claude Code skill — 작업 유형별 문서 지도. `.claude/skills/alpha-rl` 링크로 등록, upstream 훅의 "skill 먼저"를 받는다 |

## 이 디렉토리 밖의 alpha 구성 요소

| 구성 요소 | 위치 | 내용 |
|---|---|---|
| AlphaBridge (HF↔mcore) | `3rdparty/Megatron-Bridge-workspace/Megatron-Bridge`, fork 브랜치 `alpha/bridge` (`91b88c8f`, `bcc4e415`) | `src/megatron/bridge/models/alpha/` — 문자열 소스 등록(trust-remote-code), 24층 1:1 매핑, qwen3_next 클론 + 델타(표준 RMSNorm·DSV3 라우팅·expert_bias·MTP 제거). 포인터 규칙은 `.claude/rules/alpha-submodules.md` |
| FlashQLA GDN 커널 | `flash-qla==0.1.2` (mcore extra), 스왑은 브리지 fork 의 `alpha/__init__.py` 가 임포트 시 | Qwen 팀 TileLang 커널. 정합성은 fla naive 참조·확장 MHA 경로·15B 실모델 forward 패리티 3중으로 검증 (`docs/GATES.md` K1·M2) |
| vLLM in-tree 구현 (기록용) | `potatowarriors/vllm` 브랜치 `alpha/model` | upstream 기여용. NeMo-RL 통합은 플러그인 사용 |
| RL 데이터 | `/home/work/Datasets/LL_datasets/posttraining/RL/` | `docs/RL_DATA.md` |
| NFS 영속 설치·게이트 산출물 | `/home/work/vidsearch/tools/nemo_rl` (`$NRL_ROOT`) | `docs/SETUP.md` §1 |
