# alpha RL — Claude Code Guide

alpha_v2 (15.08B GatedDeltaNet + Attention + MoE 하이브리드, `model_type: "alpha"`) 의 RL 단계 허브다.
이 파일은 **지침만** 담는다. 상태는 [`docs/STATUS.md`](docs/STATUS.md), 문서 색인은 [`docs/README.md`](docs/README.md),
사고 서사는 [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md), 게이트는 [`docs/GATES.md`](docs/GATES.md).
작업 규칙은 `.claude/rules/alpha.md`(리포 고유)와 사용자 공통 원칙 `/home/work/vidsearch/.claude-config/CLAUDE.md`(승인·검증·git·보고). 새 사실은 docs 에 쓰고 여기에는 한 줄만 둔다.

## 모델 불변량 (RL 에 필요한 것만)

모델 상수의 정본은 `project_s/Pai-Megatron-Patch/examples/alpha/CLAUDE.md` "Baseline 수치" 표다.

| 항목 | 값 | RL 에서의 의미 |
|---|---|---|
| Total / Active params | 15.08B / 1.79B | — |
| 층 매핑 | HF 24층 = mcore 24 TransformerLayer (1:1) | Pai 내부의 48층 분할은 브리지와 무관 (`RL_PLAN.md` 결정 2) |
| TP / EP | **TP=1** (GDN 은 TP>1 미지원) / EP=8 (192 experts → 24/GPU) | 레시피에 그대로 |
| Norm | **표준 RMSNorm** (`w*x`) | Qwen3-Next 계열 코드는 zero-centered 기본 — 재사용 시 forward 만 조용히 깨짐 |
| Vocab (padded) | 163,968 | — |
| 종료 토큰 | `<\|im_end\|>` id 3 (chat 끝) · `<\|endoftext\|>` id 0 (EOD). HF `generation_config` eos = [3, 0] | 롤아웃 stop 조건 |
| Chat template | Pai `examples/alpha/tokenizer_v5/chat_template.jinja` (think·tool 규약은 Pai `docs/INTERLEAVED_THINKING.md`) | 보상·파서가 이 렌더를 가정 |
| 롤아웃 엔진 | **vLLM 플러그인만** — upstream mcore GDN 은 추론 미지원(`GDN does not support inference for now`) | mcore 네이티브 생성 백엔드 사용 불가. 학습측 logprob(teacher-forced)은 무관 |
| sequence packing | 스모크는 끔. **128K(CP>1)는 필수** | "GDN 이라 끔"은 과거 사정 — mcore GDN 은 cu_seqlens 로 상태를 리셋한다. alpha 실측은 G1·G2 (`docs/RLVR_READINESS.md` H2) |

## 레시피 규약 (모든 alpha GRPO 레시피)

- **`grpo_alpha_smoke.yaml` 을 상속한다** (`defaults:`). 여기에 alpha RL 기본값이 있다:
  `policy.generation.vllm_kwargs.mamba_ssm_cache_dtype: float32` + `policy.router_replay.enabled: true`. 둘을 끄면 R1 게이트 FAIL.
  `policy.generation.vllm_cfg.turn_end_token_id: 3` 을 끄면 Gym 멀티턴이 2번째 호출부터 깨진다 (R3).
- Gym 레시피는 `chat_template_kwargs: null`. Ultra 의 `truncate_history_thinking: false` 를 복사하지 않는다 (비도구 이력 reasoning 복원, R3).
  예외: 도구를 선언하지 않는 에이전트 환경 (Terminus-2 — 터미널 출력이 user 턴) 은 템플릿이 일반 대화로 봐서 이전 턴 사고를 자른다 → 그 레시피만 `truncate_history_thinking: false` 를 명시한다 (`docs/E2E_SANDBOX.md` §8).
- CP>1 은 sequence packing 필수, `use_fused_linear_logprobs` 와 비호환이다 → `logprob_chunk_size` + `fuse_loss` (+ `defer_fp32_logits: true`).
  packing 의 시퀀스 간 상태 격리는 G1 PASS(비트 동일). CP>1 경로의 수치는 미검증이다 — 장문맥 레시피 전에 R1 을 그 경로로 돌린다 (G2).
- **R3 를 켠 레시피에서 `moe_router_fusion` 금지.** mcore fused top-k 는 replay 전에 반환해 R3 가 에러 없이 꺼진다. Pai SFT 는 켰다 — 복사하지 않는다.
- **Gym 레시피는 `vllm_cfg.env_vars.VLLM_ENFORCE_STRICT_TOOL_CALLING: "0"` 필수.** 기본값이면 vLLM 이 `strict:true` 도구에 제약 디코딩을 걸어 롤아웃이 off-policy 가 된다 (G3).
- Ultra 의 `reward_penalties.token_ids`(2·12·13)는 Nemotron id 다 — alpha 에서는 `<|im_start|>`·`<tool_response>`·`</tool_response>`. alpha think 는 14·15.
- **레시피를 돌리기 전에 `tools/check_alpha_recipe.py <recipe>` 가 ERROR 0 이어야 한다** (H1·H3·H5·GBS·CP 패딩·eos 등 자동 검사).
- **W&B 에는 실제 학습 런만 올린다.** 스모크·게이트·속도 시험은 `WANDB=0`. 지표는 `logger.wandb.metric_allowlist`(부모 레시피)로 핵심만 보내고, 전체는 TensorBoard 에 남는다 (사용자 2026-10-08).
- **다른 런의 가중치에서 이어 시작하는 학습 런은 W&B 에서도 앞 런에 이어지게 한다** (사용자 2026-11-27, `s4` step 40 → `s6` 에서 정함).
  기동 직전에 `tools/wandb_seed_from_run.py --apply` 로 앞 런의 step 1 ~ N 을 새 W&B 런에 복사하고, 런은 `++logger.wandb.id=<새 id> ++logger.wandb.resume=allow ++logger.wandb.step_offset=N` 으로 띄운다 (재개 때도 같은 값). 첫 step 뒤 W&B 의 step 이 N + 1 인지 확인한다. step 당 프롬프트 수가 앞 런과 다르면 x 축 한 칸의 뜻이 달라진다 — 보고에 적는다.
- Pai·Ultra 노브를 옮길 때는 NeMo-RL 이 실제로 읽는지 확인한다. `megatron_cfg` 최상위의 모르는 키와 Ultra 의 loss 정규화 키 4개는 조용히 무시된다.
  위험 목록과 게이트 계획은 [`docs/RLVR_READINESS.md`](docs/RLVR_READINESS.md).
- `policy.megatron_cfg.env_vars` 에 `CUDNN_HOME`(Megatron 워커 venv 의 pip cuDNN 경로) 필수.
- 브리지·플러그인 수정 중에는 `megatron_cfg.force_reconvert_from_hf: true` (변환 캐시에 버전 검사 없음).
- FlashQLA 는 opt-in: `policy.megatron_cfg.env_vars` 에 `ALPHA_GDN_BACKEND: "flashqla"`. 실패 시 시끄럽게 중단, 무설정이면 fla.
- GPU 장수는 `cluster.gpus_per_node`·Ray 리소스로 제한한다. **`CUDA_VISIBLE_DEVICES` 금지** (원장 #19).
- 모델 입력은 Pai `evaluate.sh` 경로로 변환·검증된 HF 체크포인트(`hfmodel_*`)다. 새 ckpt 는 `GATES.md` 재실행 조건을 따른다.
- **RL 체크포인트 반출은 `tools/export_rl_hf.sh` 로만 한다.** 변환기 출력 그대로는 Pai(transformers 4.57)가 토크나이저를 못 읽는다 (G6).
- 저장하는 레시피는 `megatron_cfg.scheduler.max_steps` 를 둔다 (≥ 실효 train_iters). 없으면 스텝 수를 바꿔 재개할 때 스케줄러 assert 로 멈춘다 (G7).
- Muon(`dist_muon`): 필드명·기본값이 Pai SFT 와 다르다 — `muon_nesterov`(기본 False), `muon_extra_scale_factor`(기본 1.0 = SFT 의 5배)를
  명시한다. "필수 off" 4개를 끄지 않으면 셋업이 실패한다 (`grpo_alpha_smoke_muon.yaml` 헤더).
- **lr: 1차 teacher 레시피는 `megatron_cfg.optimizer.lr`·`min_lr` 를 5e-6 으로 덮어쓴다** (결정 23, 도구 사용 teacher 만 3e-6).
  부모 `student_rlvr1_alpha.yaml` 의 1e-6 은 bf16 가중치에 갱신의 12% 만 반영된다. 새 lr 런은 step 50 에서 `tools/measure_bf16_delivery.py` 로 잰다.

## Quick Commands

```bash
cd /home/work/vidsearch/repos/project_s/NeMo-RL      # NRL_ROOT=/home/work/vidsearch/tools/nemo_rl
$NRL_ROOT/clean_run.sh $NRL_ROOT/bin/uv run --locked python examples/run_grpo.py \
  --config examples/configs/alpha/<recipe>.yaml policy.model_name=<hfmodel_00NNNNN> logger.log_dir=<dir> </dev/null
python examples/configs/alpha/tools/analyze_rollout_logprob_gap.py <dir>/exp_*/train_data_step*.jsonl   # KL 분해, CPU
```

게이트 명령은 [`docs/GATES.md`](docs/GATES.md), 설치·복원은 [`docs/SETUP.md`](docs/SETUP.md), 디렉토리 지도는 [`README.md`](README.md).

## 함정 표 — Known Issues 한 줄 요약

서사는 [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) (2026-10-07 이전 항목과 원장 `#N` 은 [`docs/archive/KNOWN_ISSUES_2026-08_10-07.md`](docs/archive/KNOWN_ISSUES_2026-08_10-07.md)). 새 사고는 거기에 쓰고 여기엔 한 줄.

| 날짜 | 증상 | 원인 → 대응 |
|---|---|---|
| 12-17 | Gym `swe_agents` 측정에서 준비 (런타임 연결 · 초기화) 가 수백 초로 늘어 에이전트 시간 한도에 걸림 — git 프로세스가 상태 D · `nfs_set_open_stateid_locked` | 여러 프로세스가 NFS 위 같은 파일을 짧은 간격으로 열고 닫으면 NFSv4 클라이언트가 5 초 단위로 기다린다. 촉발 파일은 OpenHands 설치 트리의 miniforge git 시스템 설정 (경로가 바이너리에 박힘) → 동시 수를 낮춰도 재발한다. 확인은 `ps -eo pid,wchan:32,comm` 의 대기자 수와 `/proc/<pid>/syscall` 의 경로로 한다 (`docs/KNOWN_ISSUES.md` 12-17, 수정은 승인 대기) |
| 12-16 | 공용 외부 호스트 gpu06 이 전역 OOM 두 번 · load 714 로 응답 불능 — SWE-V (mini-swe-agent 워커 96 · Docker) 수행 중 | 인스턴스 컨테이너에 메모리 상한이 없어 모델이 낸 sympy 명령이 368 GB · 310 GB 까지 자랐다 (호스트 503 GiB). 기동 게이트 A3 은 디스크만 본다 → **평가는 컴퓨팅 노드에서만 돌린다 — gpu06 금지 (사용자 2026-12-16, 결정 121).** 모델이 낸 명령을 실행하는 평가는 컨테이너별 메모리 상한 (Gym `swe_agents` 의 `apptainer_memory_limit_mb` 감시) 과 노드 중단 조건 없이 돌리지 않는다 (`docs/KNOWN_ISSUES.md` 12-16) |
| 12-16 | LCB 가 `servers ready: 16/16` 뒤 롤아웃 0 건 · GPU 0% — Gym `16 model endpoint(s) never answered within 600s` | 리포 밖 `$NRL_ROOT/p0_measure/run_measure.sh` 에 옛 노드 주소 하드코딩 → 역할 이름 풀이로 교정. 세션을 다시 만든 뒤에는 리포 밖 스크립트의 `10.0.` 주소를 grep 한다. `gym eval run` 은 환경이 죽어도 끝나지 않는다 — `env_start.log` 로 본다. main1 첫 fleet 기동은 커널 빌드로 45 분 (한도 30 · 20 분) → 한 장으로 선빌드 (`docs/KNOWN_ISSUES.md` 12-16) |
| 12-12 | Gym 런이 오류 없이 멈춤 — 학습 GPU 0%, 한 풀의 그룹만 해소가 끊기고 그 풀 리소스 서버가 CPU 100% · 시스템 호출 0 | calendar 채점기 `extract_json_list` 정규식이 `]` 전에 막히는 JSON 목록에서 지수 시간 (객체당 약 2.2 배) 이고 `async verify` 안에서 동기로 돈다 — 서버는 한 프로세스, Gym · 학습기 어디에도 시간 한도가 없어 수집기의 target 예약을 거쳐 런 전체가 선다 (독립 검증 확인). 판별: `rollout_groups.jsonl` 의 풀별 마지막 해소 시각 · 서버 주 스레드의 `voluntary_ctxt_switches` 고정 · `/proc/net/tcp` 의 읽지 않은 바이트. 감시는 오류 문구 · step 번호만 보지 않는다 → Gym 패치 0005 (같은 결과 · 선형 시간, 12-13 고치기 전 실제 서버에서 재현 · 패치 뒤 0.005 초). 묶인 서버는 SIGTERM 에 안 죽는다 — `gym_cleanup.py` 뒤 cwd 로 잔류를 보고 pid 로 SIGKILL. 시간 한도가 없는 구조는 그대로다 (`docs/KNOWN_ISSUES.md` 12-12) |
| 12-11 | 단독 GPU 도구 (게이트 M1 등) 가 결과를 다 찍은 뒤 종료 중 SIGSEGV — `Caught signal 11 … address not mapped` 한 줄뿐, backtrace · 코어 없음, rc 139 | Backend.AI CUDA 훅 (`/etc/ld.so.preload`) 이 종료 때 compat libcuda 595 를 dlclose 로 내리고, 살아 있던 `cuda-EvtHandlr` 스레드가 `poll` 에서 돌아오다 죽는다 (12-12 독립 검증 확인, 이 세션 8 회 중 2 회). 결과는 유효하고 학습 도중에는 나지 않는다 → 12-11 건은 **바꾸지 않은 명령의 재실행 1 회** 로 판정 (결정 110), 앞으로의 대응은 결정 대기. 충돌 여부는 rc 가 아니라 로그의 `Caught signal` 줄로 본다 (UCX `freeze` 모드는 rc 0). `gdb -batch` 도 SIGSEGV 에 rc 0. `set -e` 스크립트 (`export_rl_hf.sh`) 는 변환 뒤 단계가 빠질 수 있다 (`docs/KNOWN_ISSUES.md` 12-11) |
| 12-10 | 세션 안 코드 sandbox 의 Lean 컴파일이 채점 한도 30 초를 넘는데 대조 시험은 통과 | SIF 를 바로 띄우면 FUSE 두 겹으로 초당 1.2 건에서 막힌다 → `tools/sandbox/run_sandbox.sh` 가 로컬 디스크에 풀어 띄운다. 대조는 "끝났는가" 가 아니라 "한도 안에 끝난 건수" 로 판정한다 (`sandbox_controls.py`). Lean 롤아웃의 동시 수는 48 이하 — 64 는 한도 초과 (`docs/KNOWN_ISSUES.md` 12-10 · `docs/RL_DATA.md` §8.4) |
| 12-10 | bindproc Apptainer 안에서 Lean 이 `failed to locate application` · 이 노드의 `ss … \| grep` 포트 확인은 늘 "비어 있음" | Lean 은 `/proc/<자기 pid>/exe` 로 자기 위치를 찾는데 바깥 `/proc` 에는 namespace 안 pid 가 없다 → 이미지의 `libprocself.so` preload 가 `/proc/self` 로 돌린다. `ss` 는 없다 → `/dev/tcp` 로 직접 붙어 본다 (`docs/KNOWN_ISSUES.md` 12-10) |
| 12-10 | Gym `proof_refinement_agent` (Lean) 의 교정 턴은 생성 상한 없이 간다 · HF `Indirect-Prompt-Injection-v1` 은 Gym 0.6.0 이 못 읽는다 · ARC transductive 는 프롬프트 예시처럼 숫자를 붙여 쓴 정답을 0 점 처리 | upstream · 공개 데이터의 성질이다. 교정 턴은 문맥 한도까지 생성한다 (학습 엔진도 자르지 않는다) → 상한이 필요하면 Lean 전용 모델 서버 인스턴스의 `sampling_overrides` (`runs/alpha_vllm_model_p0_leancap.yaml`). IPI 정규화 세 가지 · ARC 재채점은 `docs/RL_DATA.md` §8.4 "0 단계 실측" |
| 12-10 | `gym env start` 가 `Failed to install seed packages … RECORD file not found` 로 실패 (11-11 재발, pip 새 판이 나온 날) | 같은 `.venv` 를 쓰는 서버들이 시드 pip 를 동시에 갈아 끼운다. 한 번 실패하면 venv 가 맞춰져 다음 기동은 통과 → `runs/mixed_pool_profile.sh` 는 이 문구에 한해 두 번까지 다시 띄운다. GPU 측정 전에 같은 날 CPU 실행을 한 번 돌려 둔다 (`docs/KNOWN_ISSUES.md` 12-10) |
| 12-09 | 세션 재생성 뒤 첫 cuDNN 사용에서 SIGSEGV — 스택이 `libcudahook → libcuda.so.595 → 호스트 libnvidia-ptxjitcompiler(__cuda_CallJitEntryPoint)` | 호스트 드라이버 (580.196.11) 가 이미지 compat (575) 보다 새것이면 NGC shinit 이 `/usr/local/cuda/compat/lib` 링크를 만들지 않아 libcuda 595 와 JIT 580 이 섞인다 → compat 595 교체 뒤 `project_s/reboot_restore/compat_link_fix.sh` (링크 + `ldconfig`), GPU 를 잡기 전에 `compat_consistency_all.sh` 가 4 PASS 인지 본다. JIT 시험은 `CUDA_CACHE_DISABLE=1` (`docs/KNOWN_ISSUES.md` 12-09) |
| 12-09 | sub1 만 외부 이름이 안 풀림 (`127.0.0.11` 이 즉시 SERVFAIL), 내부 이름 · IP 접속은 정상 | sub1 물리 호스트의 systemd-resolved 상류 해석 실패 (도커 전달 · 사이트 DNS 는 정상) → 우회: `reboot_restore/logs/dns_sub1_20261209/apply_ns_fallback.sh apply` (둘째 nameserver, 세션 한정). 인프라 복구 뒤 `revert`. Node `dns.resolve*` · musl 컨테이너의 내부 이름은 우회로 풀리지 않는다 (`docs/KNOWN_ISSUES.md` 12-09) |
| 12-07 | GPU 없는 모의 실행 중 main1 에 bash 프로세스 약 14,000 개 (load 약 15) | PATH 앞에 둔 bash 가짜 `nvidia-smi` — `BASH_ENV=/etc/bash.bashrc` → `/etc/shinit_v2` 가 셸마다 `nvidia-smi` 를 불러 재귀한다 → PATH 를 덮는 가짜 실행 파일은 Python 으로 만들고, 검증 에이전트 지시문에 적는다 (`docs/KNOWN_ISSUES.md` 12-07) |
| 12-07 | 시작 체크포인트 게이트 M2 가 `hf_max_ties=3 tokens (degenerate reference)` 로 FAIL, 참조 생성은 저장 뒤 rc 139 | bf16 HF 참조가 float32 로는 서로 다른 세 로짓 (한 간격 안) 을 한 값으로 뭉갰다 — Megatron 출력과 무관한 분기다. CPU bf16 forward 도 같은 현상이라 보드 탓이 아니다 → float32 CPU 참조 (`gates/<ckpt>/fp32ref/`) 로 어느 쪽이 움직였는지 보고, Megatron 정합은 로짓 저장 재측정 + `m2_fp32_judge.py` 로 잰다 (`docs/GATES.md` "S8" · KNOWN_ISSUES 12-07) |
| 12-01 | `RAY_HEAD=local` (Gym 이 Ray 를 직접 띄움) 에서 `gym env start` 가 `ray.init()` 에서 돌아오지 않음 | Ray 2.56.1 은 첫 드라이버의 등록 응답을 미리 띄우는 워커 220 개가 전부 등록될 때까지 미룬다 — 60 초 안에 못 뜬 워커가 있으면 영영 멈춘다 → 실행기가 `RAY_prestart_worker_first_driver=0` 을 준다 (`docs/KNOWN_ISSUES.md` 12-01) |
| 12-01 | 새 노드 (컨테이너 재생성 뒤) 에서 Pai fleet 가 20 분 넘게 준비되지 않음 | FlashInfer `gdn_prefill_sm90` JIT 캐시가 노드 홈 `~/.cache/flashinfer` 에 있어 사라진다. 첫 빌드는 nvcc 65 개가 NFS venv 헤더 open 에서 경합해 15 ~ 30 분 → 실행기의 30 분 준비 한도 전에 끝나는지 본다 (`docs/KNOWN_ISSUES.md` 12-01) |
| 12-01 | SWE 롤아웃 결과에서 `per_turn_metrics` 가 빈 행을 "모델 호출 0 회" 로 셈 | 시간 초과 · 메모리 초과 · 비정상 종료 행은 모델이 수백 번 불렸어도 비어 있다 → 호출 여부 · 횟수는 `response.output` 의 항목으로 센다 (`docs/GATES.md` "S7") |
| 11-29 | 본 런을 승인 없이 멈춤 (`s6` step 40, 20 분 뒤 재개) | 결정 기록의 "보고" 조건을 보고에서 "멈추고 보고" 로 올려 적고, 사전 고지 + 무응답을 승인으로 취급 → **런 중단은 사용자가 그 조건에 멈춤을 승인했을 때만. 감시의 보고 조건은 보고만. 재개 전 드라이버 로그를 보존한다 (`launch.sh` 가 덮어쓴다)** (`KNOWN_ISSUES.md` 11-29 · `RL_PLAN.md` 결정 97) |
| 11-28 | SWE E2E 의 step 1 · 3 에서 시간 초과 16 ~ 22% (마스킹), 첫 step 점검의 "이력 없는 롤아웃 12.5%" 상한 초과 | 롤아웃 128 개가 한꺼번에 뜨면 (기동 직후 · 시스템이 빈 뒤의 배치) 기동이 중앙 약 600 초 — 1,800 초 한도에 포함돼 그 물결의 21 ~ 34% 가 시간 초과. 마스킹된 시간 초과는 보상 0 으로 그룹 기준선에 남는다. 건수 기준 (필터 0 · 12.5%) 은 step 당 64 롤아웃 때의 값 (`KNOWN_ISSUES.md` 11-28) |
| 11-27 | SWE 런에서 `NeMo-Gym batch did not complete prompt groups … retrying` 이 뜨고 배치가 통째로 다시 돎, 종료 때 vLLM 엔진이 `sem_unlink` FileNotFoundError | 한 에이전트 컨테이너의 삭제 명령이 모든 컨테이너가 함께 쓰는 `OpenHands/evaluation/oh` 와 호스트 `/dev/shm` 까지 지움 (Gym 의 공유 읽기 · 쓰기 마운트 + `mount dev`) → 빈 결과 → 학습기가 배치 전체 재시도 (오류는 안 찍힌다). 판별: 두 노드의 `/dev/shm` 항목 수 · Gym 서버 로그의 `No completion files found` · `Expected exactly one file`. 조치는 `docs/STATUS.md` (KNOWN_ISSUES 11-27) |
| 11-27 | 시작 체크포인트 게이트 M2 가 FAIL — 한 프롬프트의 다음 토큰이 HF 와 다름, cos 는 0.99997 | bf16 참조 로짓의 최댓값이 두 토큰에서 정확히 같고 도구가 `argmax` 의 첫 인덱스만 정답으로 봄 (M4 도구는 08-24 에 고쳤고 M2 로 옮기지 않았다) → 게이트 FAIL 로그의 후보 토큰 로짓을 먼저 본다. 수정 · 재실행 계획은 `docs/GATES.md` "S6" (KNOWN_ISSUES 11-27) |
| 11-27 | SWE E2E 본 런의 보상이 48 step 동안 1.8% 에서 오르지 않음 — 사전 측정은 7.4% · 보상이 갈린 과제 15.6% 였다 | 사전 측정 64 과제를 먼저 변환된 687 과제 묶음에서 뽑았고 그 묶음이 쉬웠다 (본 런에서 묶음 7.3% · 나머지 1.5%). 전체에서는 과제의 5.7% 만 성공이 나와 기울기의 56% 가 형식 벌점이다 → 학습 신호를 재는 표본은 **학습 데이터 전체에서 무작위로** 뽑고, 본 런 step 10 에서 사전 측정과 대조한다. 상속된 `reward_penalties` 는 다중 턴에서 성공 롤아웃의 11% 를 보상 0 으로 만든다 (`docs/KNOWN_ISSUES.md`) |
| 11-25 | sub1 의 SWE 롤아웃이 전부 초기 설정에서 `No space left on device`, 결과에는 모델 호출 0 · 오류 종류 없음 | Apptainer 가 실행 위치를 컨테이너에 붙인다 (Gym 옵션에 `cwd` 없음) · sub1 raylet 이 `/home/work` 에서 떠 호스트 홈 (49 GB) 이 과제 캐시로 가득 참 → `ray_cluster.sh` 가 raylet 을 새 빈 디렉토리 `/tmp/ray_cwd_<시각>` 에서 띄우고 Gym 패치 0002 가 `--no-mount … cwd` 를 더한다. 기동 전에 두 노드의 raylet cwd · 홈 여유를 본다 (KNOWN_ISSUES 11-25) |
| 11-26 | SWE 레시피 초안이 주석과 반대로 step 덤프를 씀 · `swe_agents` 롤아웃의 형식 틀린 도구 호출에 벌점이 안 걸림 | `env.should_log_nemo_gym_responses: true` 가 덤프를 **건너뛴다** (false 면 `train_data_step*.jsonl` 을 쓴다 — 32 행에 160 MB) · nv-OpenHands 가 검증에 실패한 응답과 오류 문구를 대화에서 빼고 다시 불러 그 생성이 학습 궤적에 없다 (호출의 1.1%, 같은 프롬프트 29 번 반복도 있음 — 진단 §7.11) → 본 런 레시피는 `true`, KL 덤프가 필요한 스모크만 `false` + `seq_logprob_error_in_loss=false`. KL 은 유효 시퀀스 수와 함께 읽는다 (`docs/E2E_SANDBOX.md` §7.10 · §7.11 · `docs/GATES.md` "S3") |
| 11-26 | 게이트용 서버가 import 에서 죽음 (`NamespaceTool`) — 옛 독립 venv `venv-vllm` 을 학습 엔진의 venv 로 잘못 짚음 | 학습 엔진 · 게이트 도구의 venv 는 Ray 워커 venv (`$NRL_ROOT/venvs/<역할>`) 다. 옛 독립 venv `venv-vllm` · `venv-mcore` 는 11-26 에 지웠다 (`docs/SETUP.md`). 엔진 인자는 스모크가 아니라 학습 레시피와 실제 학습 로그에서 옮긴다 — 스모크는 eager, 학습은 컴파일 모드 (GATES "PC-S — 학습 엔진 설정") |
| 11-25 | Gym `swe_agents` 에이전트의 첫 모델 호출이 422 (`extra_forbidden: aws_region_name`), 롤아웃이 마스킹 없는 보상 0 으로 끝남 | Gym 0.6.0 의 chat 요청 모델이 nv-OpenHands 가 늘 보내는 `aws_region_name` 을 모른다 · 도구 결과 `name` 도 거부하고, 결과 조립은 `defer_loading: None` 으로 500 (셋 다 upstream 이 뒤에 수정) → 결정 79: Gym 은 0.6.0 에 두고 이식 — `tools/apply_gym_patches.sh check` 가 0 이어야 하고 요청 정리는 alpha 플러그인이 한다. Gym 고정을 올리면 `uv lock` 이 안 풀린다 (vLLM 0.29 짝). GPU 를 잡기 전에 가짜 모델 시험 (`eval_swe_student.sh` `STUB_URL`) 으로 고리 전체를 돈다 (KNOWN_ISSUES 11-25) |
| 11-24 | Gym `swe_agents` 에이전트 컨테이너가 `create runtime` 뒤 300 초씩 멈추고 모델을 부르지 못함 (채점 전용 컨테이너는 정상) | `--cleanenv` 로 `USER` 가 비면 OpenHands 가 사용자 이름을 root 로 두고 셸을 `su root -` 로 연다 — uid 1100 컨테이너에서 실패. `USER` 를 넘기면 15 초에 기동 → `runs/ray_cluster.sh` 가 `APPTAINERENV_USER` 를 준다 (결정 77). 에이전트 경로는 정답 패치 검증이 타지 않는다 — GPU 전에 `eval_swe_student.sh` `DRY=1` 로 돌려 단계 표지 (`connect_to_runtime_time`) 를 본다 (KNOWN_ISSUES 11-24) |
| 11-20 | Apptainer 리허설에서 `strace -f` 추적이 FUSE 와 교착 (공용 서버에 프로세스 6개 · 11분) · seccomp 거부를 `strace --seccomp-bpf` 로 세어 "시도 없음" 으로 오판 | tracee 메모리 읽기가 멈춘 FUSE 데몬을 기다린다 · 다른 필터의 ERRNO 가 TRACE 보다 우선한다 → FUSE 를 쓰는 실행은 `strace -f` 로 통째로 추적하지 않고, 거부 집계는 양성 대조부터 (`docs/E2E_SANDBOX.md` §5) |
| 11-20 | τ³ retail 판정기를 Claude 로 바꾸면 사전 검사가 400, 고쳐도 NL 판정 대화의 약 5% 가 `infrastructure_error` 로 빠짐 | 하니스가 `temperature: 0` 을 보내고 (Claude 5.5 계열은 거부) 응답 전체를 `json.loads` 함 (판정 앞에 풀이 문장이 붙으면 실패, 모델 무관) → 판정기는 Sonnet 5.5 + `TAU2_LLM_NL_ASSERTIONS_EXTRA_ARGS='{"temperature":null}'` (결정 71). 파싱 실패 대응은 보류 — 인프라 오류가 0 이 아니면 그 대화를 열어 원인을 확인하고 보고한다 (KNOWN_ISSUES 11-20) |
| 11-19 | agentic teacher 를 피벗 단독 · LLM 시뮬레이션 E2E 로 8일 진행했으나 전부 기각 | 기준선이 그 능력을 어떤 환경 · 구성으로 학습했는지와 Gym 이 제공하는 환경을 먼저 조사하지 않음 (Ultra 는 혼합 블렌드의 단일 스텝 피벗 + 실행형 `workplace_assistant`, LLM 시뮬레이션은 데이터 생성용) → 새 환경 · 방식 설계 전에 `RL_DATA.md` §7 의 환경 표와 `examples/nemo_gym/` 레시피 · 기준선 보고서를 먼저 본다 (`.claude/rules/alpha.md`, KNOWN_ISSUES 11-19) |
| 11-18 | terminal 피벗 1 에폭 모델이 TB-2.1 에서 타임아웃 · 반복 · step 수가 함께 줄었는데 통과율은 그대로 | 완료 정답 행의 양의 신호로 완료 선언 문턱이 전역 하강 (완료 1~2 턴 전 선언 29 → 65%) — 반복 감소는 일찍 끝나서 생긴 구성 효과. 종료가 완료 선언 · 타임아웃뿐인 벤치의 행동 지표는 같은 step 구간끼리 비교하고, 피벗 블렌드는 `tools/measure_terminal_tc_shift.py` 로 완료 출력률을 잰다 (KNOWN_ISSUES 11-18) |
| 11-14 | Gym 단일 스텝 런의 step 이 간헐적으로 30~60분 — 1,024 중 마지막 1 샘플이 수십 분, `turns_per_sample/max` 100 이상 | `</think>` 를 닫지 않은 응답은 메시지가 없어 simple_agent 가 상한 없이 재호출하고 요청이 턴마다 커진다 → `simple_agent` 를 쓰는 agent 마다 `env.nemo_gym.<agent>.responses_api_agents.simple_agent.max_steps: 1`. 새 레시피는 최근 레시피의 가드와 대조하고 첫 step 에서 `turns_per_sample/max` = 1 을 확인 (KNOWN_ISSUES 11-14) |
| 11-11 | sub1 에서 돌린 에이전틱 벤치가 전부 BadRequestError, 게이트 A1~A5 는 PASS | 컨테이너 :8199 를 main1 의 묵은 역터널이 잡아 요청이 main1 fleet 로 감 (A2 는 fleet 식별을 안 봄) → 에이전틱은 터널이 가리키는 노드에서 돌리고, 다른 노드로 옮기기 전 두 노드의 `-R 8199` 프로세스를 확인 (Pai KNOWN_ISSUES 11-11 · `SFT_BENCHMARKS.md` §2.5) |
| 11-11 | LCB 측정이 `servers failed` 인데 실행기 로그는 `DONE` — Gym agent 둘이 같은 `simple_agent/.venv` 의 pip 시드 갱신을 동시에 해 충돌 | 재시도로 통과. 완료 판정은 `DONE` 이 아니라 `lcb_summary.json` 존재로 한다 (KNOWN_ISSUES 11-11) |
| 11-10 | MOPD 에서 teacher−학생 차이는 줄어도 natural_termination_rate 가 그대로 (0.73), Code·Math 학생 답 75% 가 32K 에서 잘림 | OPD 이점은 토큰별 즉시값이라 끝맺기 신호가 없다 — 잘린 행엔 `</think>` 표본 없음, 끝맺은 행에선 teacher 가 음의 이점 (더 검증하라). 같은 SFT 의 Code·Math RL 은 결과 보상으로 ~110 step 에 0.16 (KNOWN_ISSUES 11-10) |
| 11-10 | Gym 런 `gen_tokens_per_sample/max` 가 생성 상한 32,768 을 넘음 (최대 57,645) | 한 샘플에 생성 턴이 여러 개 — 도구 사용, 또는 `<think>` 를 닫지 않은 턴 뒤 Gym simple agent 가 모델을 다시 부름. 턴당 상한은 `max_gen_tokens_per_turn/max` (= 32,768) 로 확인한다 (KNOWN_ISSUES 11-10) |
| 11-09 | MOPD grad_norm 5~7 (GRPO 0.03~0.22 의 30~200배), 매 step clip 1.0 에 걸림 | 결함 아님 — OPD 이점이 모든 토큰에 있고 학생 logprob 과 상관해 공통 방향 신호가 토큰 평균으로 줄지 않는다. Muon·Adam 은 클립 계수에 불변. MOPD 에서는 grad_norm 대신 teacher−학생 차이 감소·entropy·is_oob 를 본다 (KNOWN_ISSUES 11-09) |
| 11-09 | MOPD 런이 "Async GRPO training complete!" 뒤 rc=1 — Ray 재접속 2회 뒤 `core_worker_process.cc:89` CHECK | 종료 절이 teacher 워커 그룹을 안 내려 종료 GC 의 `TeacherWorkerGroup.__del__` 가 내려간 Ray 를 부름 (upstream `89f5cdbdd` 와 같은 계열) → `TeacherWorkerGroup.shutdown` 에 `ray.is_initialized()` 가드 (`34ed1357b`), s3 rc 0 확인 (KNOWN_ISSUES 11-09) |
| 11-09 | 기동 1분 안에 rc=2 — `uv run --locked` 가 GitHub 릴리스 휠(flash-attn aarch64) 메타데이터 확인 중 504 | 외부 네트워크 → `EXTRA_ENV="UV_OFFLINE=1"` 로 캐시만 쓰고 재기동 (venv 가 이미 있을 때) |
| 11-08 | s2r 228·수학 685 AIME·HMMT 가 fp32 + prefix caching 켬(Pai 게이트 V2 미통과, 벤치 금지 조건)에서 측정됨 | `run_suite.sh` 기본 `PREFIX_CACHE=1` → Pai 스위트는 `PREFIX_CACHE=0` 으로 부르고 서버 로그 `prefix_cache=0 ssm_state=float32` 확인 |
| 10-13 | 256 프롬프트 런이 step 729 에서 죽음 — raylet `No space left on device` (`/tmp/ray/…/ray_spilled_objects`) 뒤 W&B 그림 로깅 예외 (`main2r6`) | 배치 4배로 궤적 객체가 main1 객체 저장소(`/dev/shm`, Pai 와 공유)를 넘쳐 루트 디스크로 spill (누적 555 GB) → 루트에 쌓인 Claude scratchpad 잔재 257 GB 와 합쳐 고갈. 큰 배치 런 전에 `df -h /` ≥ 300 GB 확인, 근본 대책은 클러스터 재기동 때 spill 경로 NFS (`KNOWN_ISSUES.md` 10-13) |
| 10-27 | 학습이 검증·refit 뒤 수십 분 멈추고 GPU 0%, 주 스레드 futex 대기, 저절로 풀림 (10-23 62분 · 10-27 27분) | 생성 코드의 SyntaxWarning 12만 줄이 Ray 로그로 드라이버 stdout 에 들어와 W&B 콘솔 캡처 백로그 (클라이언트 asyncio 전송 O(n²)) → 동기 `run.log` 대기. 판별은 로그의 SyntaxWarning 수와 W&B debug-internal `flowcontrol` (KNOWN_ISSUES 10-27). 대응 후보 `WANDB_CONSOLE=off` (`EXTRA_ENV`) |
| 10-20 | spill 경로를 NFS 로 돌리려고 `{session}/ray_spilled_objects` 심링크를 만들었으나 Ray 는 `ray_spilled_objects_<node_id>` 에 쓴다 — 효과 없음, 3단계 첫 step 에 루트로 1.1 TB spill | 심링크·spill 설정은 **노드 ID 접미사 이름**으로, 세션의 첫 spill 전에 (`external_storage.py` `DEFAULT_OBJECT_PREFIX_{node_id}`). 정석은 `ray start --system-config object_spilling_config` |
| 10-20 | 256 프롬프트 · 48K 런이 main1 호스트 RAM OOM (학습 워커 8개 × 150 GB) | CP8·EP8 = DP1 → 워커마다 전체 학습 배치(84 GB)를 호스트에 보유. 프롬프트 수 결정 전에 **배치 객체 크기(행 × 최대 길이 × 416 B) × CP 랭크 수** 를 계산하고 드라이버와 같은 노드인지 본다 (KNOWN_ISSUES 10-20) |
| 10-13 | 프롬프트 수(= GBS)를 바꿔 체크포인트 재개하면 (1) 학습 워커가 `OptimizerParamScheduler … warmup iterations do not match` 로 죽고 (2) 고치면 기동 직후 rc 0 으로 "already complete … effective limit 205 steps" (`main2r4`·`main2r5`) | (1) Bridge 가 warmup·decay 를 iters × GBS 샘플 수로 저장 → `++policy.megatron_cfg.scheduler.use_checkpoint_opt_param_scheduler=true` (lr 상수면 수치 영향 없음) (2) async 루프가 `max_num_steps` 를 `max_num_epochs × (행 수 // 프롬프트 수)` 로 자름 → `grpo.max_num_epochs` 를 올린다 (데이터로더 위치는 샘플 단위라 이어진다). rc 0 즉시 종료는 후속 자동화가 정상 종료로 오인한다 → 오케스트레이터는 최종 ckpt 존재를 확인한다 |
| 10-13 | async 런이 오류 없이 약 1시간 멈춤 — GPU 16장 전부 0%, 버퍼 191/192, 엔진 1개만 39초 주기 4초 버스트로 토큰이 느리게 늘다가 저절로 풀림 (`main2r3` step 647) | 리플레이 버퍼가 "현재 스텝용 그룹 64개 전부" 를 시간 제한 없이 요구해 낙오 궤적 1개가 전체를 세움 (`replay_buffer.py`). 낙오자가 느린 기전은 미확정. 판별은 엔진별 `generation_tokens` 차분 — 하나만 늘면 낙오, 전부 0 이면 교착. 대응 선택지는 `docs/KNOWN_ISSUES.md` 10-13 |
| 10-11 | 체크포인트 재개 뒤 **첫 학습 스텝**에서 학습 rank 하나가 NCCL `Cuda failure 2 'out of memory'` 로 죽음 (`main2r2` step 41, rank 2) — 새 런·이후 스텝은 무사 | 재개는 Muon 상태가 바로 올라와 바닥이 46~53 GB (새 런 30 GB) → 첫 all-reduce 때 지연 생성되는 NCCL 통신자(64채널) 버퍼 `cudaMalloc` 실패. Pai 07-15 와 같은 결함 → 레시피 `policy.megatron_cfg.env_vars.NCCL_MAX_NCHANNELS: "16"` (`f1321fe64`). 재개 런은 첫 스텝 통과를 확인한다 |
| 10-11 | async 런이 오류 없이 멈춤 — vLLM 엔진 하나만 GPU 100% (메모리 0%, 전력 유휴), 나머지 0%, 버퍼 정지 (10-08 · 10-10 · 10-11 세 번) | FlashInfer 0.6.13 (vLLM 0.25.1 고정) 의 SM90 GDN prefill JIT 커널 mbarrier 교착 (FlashInfer #3986 · #3329, 0.6.15.post1 수정) → 레시피 `vllm_kwargs.gdn_prefill_backend: triton`. 정체 감시는 로그 mtime 이 아니라 스텝 번호로 (드라이버가 대기 중 머리글을 반복 출력) |
| 10-10 | rdkit 예/아니오 행(`bool` · `presence`)의 맞는 답 `((No))` 가 0 점 | 정답은 1/0 인데 형식 예시가 정수라 모델이 단어로 답함 → 플러그인이 그 행만 yes/no 도 읽는다. 새 채점기는 실제 롤아웃 출력으로 재채점해 본다 (단위 테스트로는 안 드러났다) |
| 10-10 | judge 를 쓴 런 뒤 GPU 2장이 judge vLLM 에 잡힌 채 남아 다음 기동이 GPU 점유 검사에서 멈춤 · `should_log_nemo_gym_responses: true` 게이트는 judge 판정 기록을 남기지 않음 | judge vLLM 은 Gym 서버 소유 Ray 액터 → `launch.sh` 가 런 액터 0 일 때 Gym 정리 뒤 GPU 검사. 판정 기록은 `WANDB_MODE=offline` + 표 켬 → `tools/analyze_gym_full_results.py` |
| 10-10 | J1 이 Gym 기동에서 rc=1 — `ns_tools finished unexpectedly` (`sandbox_port` 정수), 같은 기동에서 judge Gym venv 의 `import vllm` 이 `libcudart.so.13` 실패 | Gym 서버 설정은 서버 venv 의 pydantic 이 검증한다 → 문자열 필드는 따옴표 (검사기 ERROR). `local_vllm_model` venv 는 `torch-backend=auto` 가 cu129 를 골라 vLLM(cu13)과 어긋난다 → `UV_TORCH_BACKEND=cu130` 으로 따로 빌드 (`docs/KNOWN_ISSUES.md` 2026-10-10) |
| 10-10 | STEM 블렌드 Science-v1 636행은 완벽한 답도 보상 0 이 대부분 (탐침 14/60) | 비탐욕 `output_regex` 가 정답 속 닫는 문자(괄호 · LaTeX `\)` · `]`)에서 끊고, Gym 설정 파일이 재판정을 끈다 → 교체(v2) (결정 25). 레시피 재판정은 J1 측정 뒤 끔 — 성공의 2/3 가 같은 답의 판정 뒤집힘 (결정 27). judge 블렌드는 `check_alpha_recipe.py <recipe> data.train.data_path=<blend>` 로 정답 잘림을 검사한다 |
| 10-08 | 도구 사용 teacher(lr 1e-6)가 42스텝 동안 보상 평탄 — 정합 지표·학습 경로는 정상 | 스텝당 갱신 2e-7 이 bf16 반올림 경계(6e-5)보다 작아 50스텝 누적의 12% 만 bf16 에 반영 → lr 3e-6 (결정 22). 보상이 평탄하면 `tools/measure_bf16_delivery.py` 로 반영률을 잰다 |
| 10-08 | STEM 블렌드의 rdkit 행은 Gym 0.6.0 에 서버가 없고, Science-v1 도구 행은 ns_tools 에 채점기(`verifier_type`)가 등록돼 있지 않음 | 둘 다 학습을 띄워야 드러난다 → rdkit alpha 플러그인 · 레시피 `ns_tools.verifiers` 등록. `check_alpha_recipe.py` 가 데이터의 agent·verifier_type 을 Gym 설정과 대조한다 (블렌드를 바꾸면 다시 돌린다) |
| 10-08 | 레시피에 `grpo.reward_shaping`(DAPO 길이 감점)을 켜도 효과 없음 · 10-15 켜면 진입 스크립트 가드로 기동 실패 | async 경로가 호출하지 않았다 → 본체 패치 `apply_async_reward_shaping` (학습 스텝, 결정 36, `a25f98be7`) + `examples/*run_grpo*.py` 의 async 가드 제거 (`2b069dbb6`). 확인은 `train/reward_shaping/penalized_rate` ≈ 잘림률 (`docs/KNOWN_ISSUES.md`) |
| 10-08 | alpha vLLM `--data-parallel-size 8` 이 NCCL 초기화에서 `double free` 로 죽음 | vLLM DP 모드 문제 (Pai 문서에 이미 있음) → Pai `serve_fleet.sh`(GPU 당 단일 서버 + lb_proxy)·`stop_fleet.sh`. 서빙·벤치 경로는 Pai `SFT_BENCHMARKS.md` §2.5~2.6 이 정본 |
| 10-08 | NeMo-Skills sandbox 빌드 `vedas==0.0.1` 없음 | PyPI 에서 사라짐 → `sandbox.lock` 에서 그 줄 제거, `GITHUB_CI=1` (gpu06 `alpha-eval`, `docs/RL_DATA.md` §5.9) |
| 10-08 | vLLM `speculative_config.method=ngram` 이 엔진 기동에서 `Numba needs NumPy 2.4 or less` 로 죽음 | CPU 제안기의 numba 가 venv NumPy 2.5 미지원 → `method=ngram_gpu` 사용 |
| 10-08 | 같은 배치·같은 가중치로 학습 스텝을 두 번 돌려도 기울기가 1~1.6% 어긋남 (Z1) | backward 비결정성(MoE·bf16) → 기울기 비교 게이트는 같은 배치 반복으로 잡음 바닥을 재고 그 배수로 판정 |
| 10-08 | Gym 런의 `truncation_rate` 가 0 인데 실제로는 생성 상한에서 12~17% 잘림 | 지표가 `max_model_len` 을 채운 샘플만 셈 → 요청별 출력 상한 잘림도 세게 수정 (`78568c330`) |
| 10-08 | v2 덤프로 KL 분석하면 k3 8559 같은 무의미한 값 | loss 안 마스킹 런은 prev_logprob 패스를 건너뛰어 덤프 `prev_logprobs` 가 0 → 분석 도구 2종이 건너뛴다. 위치별 KL 이 필요한 구간만 `seq_logprob_error_in_loss=false` |
| 10-08 | 첫 RLVR 런 7스텝이 오류 없이 6.5시간 멈춤 — in-flight 요청 67개가 vLLM 엔진 1개에서 진척 0 | 원인 후보(교차 스레드 AsyncLLM 사용·문맥 초과 무응답) upstream 수정 이식, v2 는 진척 없음 감시 |
| 10-08 | 런이 끝나도 Gym 서버(`python app.py`)가 남아 132개 누적 | 별도 Ray 작업이라 드라이버와 함께 안 죽음 → v2 `launch.sh` 가 기동 전 `gym_cleanup.py` 로 정리 |
| 11-20 | `gym env start` 를 `kill` (SIGTERM) 로 내리면 자식 서버 `python app.py` 가 고아로 남음 — CPU 예행 세 번에 12 개, 명령줄 패턴 확인은 0 개로 보임 | Gym 은 SIGINT 에만 자식을 내리고, 스크립트의 백그라운드 작업은 SIGINT 를 무시한다 → `setsid` 로 띄워 프로세스 그룹째 종료하고 잔류는 **cwd 로** 확인 (`p0_measure/wsm/run_wsm_probe.sh` `stop_env` · `gym_server_pids`). `run_wpa_profile.sh` · `run_tc_probe.sh` 도 같은 `kill $ENV_PID` 를 쓴다 |
| 10-08 | 첫 RLVR 런이 레시피와 다른 보상으로 학습 — async 경로에서 effort shaping 누락 등 upstream 결함 4건 | upstream 수정 이식(`alpha/perf-fixes`) 뒤 재시작. 큰 런 전에 분기점 이후 upstream `fix(` 커밋을 훑는다 |
| 10-08 | 클러스터 노드에서 돌린 NeMo-RL 단위 테스트가 운영 클러스터에 붙음 | conftest 의 autouse `init_ray_cluster` 가 세션마다 연결 (`RAY_ADDRESS` 무관) → 클러스터가 빌 때만 pytest, CPU 테스트는 `CUDA_VISIBLE_DEVICES=""`. Ray 없는 순수 함수 테스트는 `--noconftest` 로 클러스터에 안 붙는다. 모듈 안 fixture 가 Ray 액터를 만드는 파일(`test_grpo.py`)은 그래도 붙는다 (10-08 재발) → `RAY_ADDRESS=local RAY_TMPDIR=$(mktemp -d /tmp/rut.XXXX)` 로 격리, 상태 API 실패는 변경 전후 비교 |
| 10-07 | 런 연장 재개에서 `OptimizerParamScheduler ... total number of weight decay iterations do not match` (G7) | 스케줄 길이가 train_iters(= max_num_steps)를 따라감 → 레시피 `scheduler.max_steps: 100000` |
| 10-07 | RL 반출 HF 를 Pai 가 못 읽음 `Tokenizer class TokenizersBackend does not exist` (G6) | 변환기가 transformers 5.8 로 메타데이터를 다시 씀 → `tools/export_rl_hf.sh` 로만 반출 (메타데이터는 시작점 복사, 가중치 대조) |
| 10-07 | 2노드 학습이 2스텝째 저장에서 멈춤 (`pidfd_getfd` · writer 사망, G5) | ES 메모리의 CUDA IPC 를 비동기 writer 가 못 받음 → `megatron_cfg.checkpoint.async_save: false` |
| 10-07 | Gym 도구 환경 KL 0.0045, 도구 시퀀스 1/3 이 mult_prob_error > 2 (G3) | vLLM 이 `strict:true` 도구에 xgrammar 제약 디코딩 → `VLLM_ENFORCE_STRICT_TOOL_CALLING=0` (strict 렌더는 유지) → KL 0.0017 |
| 10-07 | vLLM 기동 실패 `max_num_batched_tokens ... smaller than max_model_len` · 첫 턴 프롬프트 > max_model_len 이면 런 중단 | chunked prefill 끔이면 batched tokens = 최대 길이 · 블렌드 프롬프트 길이 사전 측정(첫 런 최대 39.3K, 32K 초과 1,144행) |
| 10-07 | colocated refit `pidfd_getfd: Operation not permitted` (G3) | ES 메모리의 CUDA IPC 를 컨테이너(ptrace_scope 1·CAP_SYS_PTRACE 없음)가 막음 → colocated 런은 ES 끔, 128K 는 2노드 분리(NCCL refit) |
| 10-07 | R4 결과 JSON 의 loss 가 전부 NaN · 128K 처리량 "15K tok/s" | 하네스가 `loss` 키를 읽음(반환은 `global_loss`) · 워밍업 스텝을 잼 → 수정, 정상 상태 33.4K tok/s (R5) |
| 10-07 | 장문맥 학습 스텝 `Triton Error [CUDA]: out of memory` (rank 당 16K 토큰) | PyTorch 캐시 단편화(reserved−alloc 13.6 GB)가 Triton 할당을 막음 → `expandable_segments:True` 로 128K/CP8 OK. D6 결정: 2노드 레시피의 학습 워커에 켠다 |
| 10-07 | Gym 멀티턴 `AssertionError: EOS token #0 not found in template_token_ids` | 턴 경계를 EOS(0)로 찾음 → `vllm_cfg.turn_end_token_id: 3` (본체 패치) |
| 10-07 | Gym 경로 렌더가 SFT 와 다름 (도구 정의) | Gym 이 `strict` 를 지움 → 유지 결정, Gym 플러그인 서버(`gym_plugins/`)로 구현 (G3) · `description` None 은 데이터 게이트 |
| 10-07 | 엔진 동등성 gradient cos 0.98 에서 "불일치"로 보임 | MoE·bf16 포화 — 절대 임계 대신 HF·섭동 기준선과 비교 (M5). 하네스엔 SFT forward 플래그(router fp32 등)를 다 준다 |
| 10-07 | `clean_run.sh` 아래서 환경변수가 안 먹음 (#23) | whitelist `env -i` → `clean_run.sh /usr/bin/env VAR=값 <cmd>` |
| 10-07 | 바쁜 GPU 위에 게이트 기동 (#25) · 실행 중 import 코드 편집으로 잡 사망 (#26) | 런처에 기동 직전 GPU 점유 검사(1 GiB) · 실행 중인 잡이 import 하는 코드는 편집 금지 · `pkill -f`·`pgrep -f` 는 자기 셸까지 맞힌다(exit 144, 10-08 재발) → 이름으로 정리 (`stop_fleet.sh`·Ray actor 이름) |
| 10-06 | GRPO KL 게이트 FAIL 0.0042 — 오차가 생성 위치를 따라 커짐 (#21) | vLLM GDN 재귀 상태 bf16 누적 + MoE 경계 라우팅 뒤집힘 → 레시피 기본값 fp32 상태 + R3 → 0.0014. 10-21 배포·평가 서빙도 fp32 (Pai `SSM_STATE_DTYPE`) |
| 10-06 | GRPO 로그로 Muon 적용이 안 보임 | mcore 가 Muon 경로 로그를 기본 숨김 → `verify_muon_optimizer.py` (R2) 로 옵티마이저 직접 검사 |
| 10-06 | 워커 `invalid device ordinal` (#19) | Ray 가 물리 GPU 번호로 set_device → `CUDA_VISIBLE_DEVICES` 쓰지 않음 |
| 10-06 | 워커가 Pai Megatron-LM 을 import (#18) | Pai `PYTHONPATH`·`~/.bashrc`(stdin 소켓) 누출 → `clean_run.sh` + `</dev/null` |
| 10-06 | Ray 워커에서만 libcudart 12/13 이중 로드 (#17) | flashinfer 가 import 시 절대경로 선로딩 → `CUDA_LIB_PATH=$CUDA_HOME/targets/x86_64-linux/lib` |
| 10-06 | #15 뒤에도 fused attn libcudart 이중 로드 (#16) | cudnn-frontend shim 이 soname 둘 다 dlopen → `LD_LIBRARY_PATH` 맨 앞 차단 디렉토리(ldblock) |
| 10-06 | TE 가 cu12 에 링크됨 (#15) | NGC 전역 `CUDACXX` → `CUDACXX=$CUDA_HOME/bin/nvcc` + uv 캐시 checkout 의 `CMakeCache.txt` 삭제 후 재빌드 |
| 10-06 | `uv sync --extra vllm` deep-ep 빌드 실패 (#20) | vllm extra 도 nvcc 13 필요 → 사설 CUDA 13 툴킷 |
| 08-18 | fla 0.4.2 네이티브 GQA(Hk≠Hv) NaN (#14) | fla 버그. mcore 는 MHA 확장으로 우회 → 커널 직접 호출 시 반드시 확장 후 |
| 08-13 | 가중치 검증 통과인데 forward 전멸 | Qwen3-Next 계열 zero-centered RMSNorm 기본값 → 표준 RMSNorm, M1·M2 게이트 함께 |
| 08-13 | `run_config.yaml not found` (#11) | 크래시가 남긴 부분 변환 캐시 → `$NRL_MEGATRON_CHECKPOINT_DIR/model_*` 삭제, 수정 중엔 `force_reconvert_from_hf` |
| 08-13 | lock 에 vLLM fork 연결 시 flashinfer 충돌 (#10) | 오버라이드가 Gym 분기까지 전파 → fork 는 lock 에 넣지 않고 플러그인 |
| 08-13 | Ray 워커 venv `build_editable` 실패 (#9) | 신버전 uv 가 editable 메타데이터 소실 → uv 0.11.28 고정 |
| 08-13 | HOME 49G 포화 (#2·#13) | uv·HF 캐시 기본 경로가 루프 디바이스 → 캐시를 `/opt`·NFS 로 |
| 08-13 | `refit_verifier.py` KeyError (#12) | 도구가 설정 스키마보다 낡음 → 우리 수정 `1eca2f383` |
| 08-13 | `--extra mcore --extra vllm` 충돌 (#6) | 의도된 설계(역할별 venv) → extra 별로 sync |
| 08-13 | 드라이버 535·CUDA 13 빌드 연쇄 (#1·#3~#5·#7·#8) | RL 전용 세션 경로의 해법은 `setup_nemo_rl_env.sh` 에 인코딩. 공존 설치는 `SETUP.md` §1 |
| 08-13 | `from vllm import LLM` 실패 | lock 의 openai 2.6.1 과 vllm 0.25.1 tool_parsers 불일치 — NeMo-RL 실경로 무관, 이 import 로 스모크하지 않음 |

## 환경 불변량·운영 함정

- **uv 는 0.11.28 만.** lock 재생성도 이 버전으로 (`.claude/rules/alpha-submodules.md`).
- **NFS venv 는 느리다** — GRPO setup 371 s vs 로컬 156 s (사용자 결정 2026-10-06: 원본 NFS·venv 로컬).
- **`main1`·`sub1` 은 역할 이름이지 물리 호스트가 아니다.** 호스트는 GPU UUID 로 식별 (Pai `CLAUDE.md` 환경 불변량).
  git push 는 main1 에서 동작한다 (sub1 은 자격 없음). **main1 에서 `ssh sub1` 로 접속된다** (2026-11-10 확인, 같은 NFS 경로) — 예전 스크립트 주석의 "sub1 ssh 막힘" 은 틀렸다. 이 리포는 저장소 설정에 credential helper 가 없어
  `git -c credential.helper=store push origin alpha/post-train` 로 push 한다 (Pai 리포는 `.git/config` 에 `store` 설정, 2026-10-07 확인).
- 노드 간 InfiniBand 가 없다 (TCP ~9.1 Gbit/s). 2노드는 학습/롤아웃 분리 + async GRPO (`RL_PLAN.md` §3).
  **어느 노드가 학습·롤아웃을 맡는지는 Ray 가 기동마다 정한다** (v1·E0 학습 main1, E1a·E1b 학습 sub1). 로그의 워커 `ip=` 로 확인한다.
- Gym 은 CPU 전용이지만 Ray 를 띄운다. GPU 드라이버가 깨진 노드에서는 Backend.AI libcudahook 때문에 `ray.init()` 이 즉사한다.
- HOME(`/home/work`)은 49 GB 루프 볼륨이다. 큰 캐시·다운로드는 `/opt` 나 NFS 로.
- **비밀키**(HF·Gemini·Tavily)는 Pai `examples/alpha/.env`(gitignored). 묻지 말고 `set -a; source <그 파일>; set +a`. 값은 출력·커밋 금지.
