#!/bin/bash
# terminal 피벗을 학습한 모델의 행동 점검 (완료 선언 · 반복) — tools/measure_terminal_tc_shift.py 의 실행기. RL_PLAN.md 결정 113.
#   terminal_tc_probe.sh <tag>
# 측정 조건은 2026-11-18 실행기 (p0_measure/term_pivot/tc_probe/run_tc_probe.sh) 와 같다: 단일 GPU 서버 8 개 (ray_serve_alpha.py · fp32 상태 · prefix caching 끔),
#   gym eval run + terminus_judge_string_only · upstream vllm_model 서버 · 생성 상한 8,192 · temp 1.0 · top_p 1.0 (다시 부른 응답은 recall 로 센다).
# 다른 점 세 가지: 채점 임계를 학습 레시피와 같은 값 (THRESH, 기본 0.7) 으로 준다 — 출력 종류는 임계와 무관하고 P · V 층의 보상만 임계를 쓴다.
#   simple_agent 에 max_steps (MAX_STEPS, 기본 16) 를 건다 — 11-18 은 상한이 없었다. 메시지 없는 응답은 상한 없이 다시 불려 롤아웃 하나가 측정을 붙잡을 수 있다
#   (KNOWN_ISSUES 11-14). 11-18 의 22,800 롤아웃에서 가장 깊은 재호출은 5 회였다 — 16 은 그 어느 것도 바꾸지 않고, 상한에 닿은 롤아웃도 recall 로 세진다.
#   기동 · 정리 · 감시는 runs/mixed_pool_profile.sh 의 절차다 (Gym 자기 Ray · 프로세스 그룹 종료 · 시드 패키지 재시도 · 서버 프로세스 인자 확인 · 엔진 정체 감시).
# 순서: A1 (시작점, 8 회) → 서버 정지 → B (학습된 모델, 8 회) → 서버 정지 → A2 (시작점, 8 회) → 서버 정지 → 분석 (`--positive-control train_reward`).
#   세션마다 서버 8 개와 Gym 환경을 새로 띄우고 스모크 16 행 × 2 를 먼저 돈다. 시작점을 B 앞뒤의 서로 다른 기동에서 재므로 잡음 바닥 (A2 − A1) 에
#   세션 사이의 차가 들어간다 — 한 번의 `gym eval run` 안에서는 같은 행의 시도가 함께 돌아 표집 잡음만 보인다 (2026-12-14 검토).
#   STUB=1  가짜 모델 (GPU 없음) — 실행기 · Gym 경로 · 채점 · 분석을 CPU 로 끝까지 돈다. 대본은 A1 = STUB_A · B = STUB_B · A2 = STUB_A2 (없으면 STUB_A)
#           (`measure_terminal_tc_shift.py stub-script`). 먼저 도구의 `selftest` 를 돌려 `selftest.log` 에 남긴다.
#   STUB=0  NODE 의 GPU 8 장을 잡는다 — 승인된 기동 계획이 있을 때만 실행한다. CTL_REF=<같은 파일들로 rc 0 을 낸 STUB=1 실행 디렉토리> 가 필요하다:
#           그 실행의 `file_hashes.txt` (실행기 · 도구 · 설정 · Gym 서버 코드 · 입력) 가 지금과 같고 selftest 가 PASS 여야 띄운다.
# 환경변수: INPUT (필수, `retarget` 이 만든 입력) · B_CK (STUB=0 필수) · B_STEP (반출본의 기대 step) · A_CK · A_REF (예전 A 롤아웃 — 세션 간 재현 확인) · CTL_REF ·
#   NODE · CONC · THRESH · MAX_STEPS · EVAL_TIMEOUT · STALL_SECONDS · READY_TRIES · OUTDIR · STUB_PORT · STUB_A · STUB_B · STUB_A2
# 종료 코드: 0 유효성 조건 통과 · 2 유효성 조건 실패 (결과를 해석하지 않는다) · 1 중단
# 이 스크립트는 실행 중에 편집하지 않는다.
set -u
TAG=${1:?usage: terminal_tc_probe.sh <tag>}
NRL=/home/work/vidsearch/tools/nemo_rl
REPO=/home/work/vidsearch/repos/project_s/NeMo-RL
P=$NRL/p0_measure
STUB=${STUB:-0}; STUB_PORT=${STUB_PORT:-18999}
D=${OUTDIR:-$P/term_pivot/tc_probe_mixed}/$TAG
NODE=${NODE:-sub1}; IP=$(getent hosts "$NODE" | awk '{print $1}')
A_CK=${A_CK:-$REPO/results/alpha/mopd1/hf/hf_step_00120}; B_CK=${B_CK:-}
INPUT=${INPUT:?INPUT=<measure_terminal_tc_shift.py retarget 이 만든 입력>}
A_REF=${A_REF:-}
MAXLEN=131072; CONC=${CONC:-512}; THRESH=${THRESH:-0.7}; MAX_STEPS=${MAX_STEPS:-16}; EVAL_TIMEOUT=${EVAL_TIMEOUT:-5400}; STALL_SECONDS=${STALL_SECONDS:-600}
REPEATS=8   # 세션마다 8 회 — 분석이 이 수를 가정한다 (A1 · A2 로 잡음 바닥, B − A1 로 차)
GYM=/home/work/vidsearch/tools/Gym
TOOL=$REPO/examples/configs/alpha/tools/measure_terminal_tc_shift.py
MTOOL=$REPO/examples/configs/alpha/tools/mixed_pool_profile.py
MODEL_CFG=$REPO/examples/configs/alpha/runs/alpha_vllm_model_p0_8k.yaml
ENV_CFG=resources_servers/terminus_judge/configs/terminus_judge_string_only.yaml
PY=$NRL/venv-driver/bin/python
SERVER_DIRS="$GYM/resources_servers/terminus_judge $GYM/responses_api_agents/simple_agent $GYM/responses_api_models/vllm_model"
mkdir -p "$D" || exit 1
LOG=$D/run.log; STALL_FLAG=$D/engine_stall.json
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
abort() { log "ABORT: $*"; echo "ABORT: $*" > "$D/status"; exit 1; }
port_open() { (exec 3<>/dev/tcp/127.0.0.1/$1) 2>/dev/null; }   # 이 노드에는 ss 가 없다 — 직접 붙어 본다
gym_server_pids() {  # 이 측정이 쓰는 서버 디렉토리에서 도는 `python app.py` (명령줄로는 구별되지 않는다 — cwd 로 찾는다)
  local pid cwd d
  for pid in $(pgrep -f '^python app\.py$' 2>/dev/null); do
    cwd=$(readlink /proc/$pid/cwd 2>/dev/null) || continue
    for d in $SERVER_DIRS; do [ "$cwd" = "$d" ] && echo $pid; done
  done
}
stop_env() {  # gym env start 는 SIGINT 에만 자식 서버를 내린다 → 프로세스 그룹째로 내리고 남았는지 본다 (KNOWN_ISSUES 11-20)
  [ -n "${ENV_PGID:-}" ] || return 0
  local i left
  kill -INT -- -$ENV_PGID 2>/dev/null
  for i in $(seq 1 30); do pgrep -g $ENV_PGID > /dev/null || break; sleep 1; done
  pgrep -g $ENV_PGID > /dev/null && { kill -TERM -- -$ENV_PGID 2>/dev/null; sleep 5; }
  pgrep -g $ENV_PGID > /dev/null && { kill -KILL -- -$ENV_PGID 2>/dev/null; sleep 2; }
  wait ${ENV_PID:-} 2>/dev/null
  left="$(pgrep -g $ENV_PGID | tr '\n' ' ')$(gym_server_pids | tr '\n' ' ')"
  [ -z "${left// /}" ] && log "gym env 정리됨 (그룹 $ENV_PGID)" || log "경고: gym 프로세스가 남아 있다: $left"
  ENV_PID=; ENV_PGID=
  [ -n "${GYM_RAY_TMP:-}" ] && rm -rf "$GYM_RAY_TMP"
}
ray_py() { "$NRL/clean_run.sh" /usr/bin/env RAY_ADDRESS=main1:6379 "$PY" -I "$@" </dev/null 2>/dev/null; }
ray_py_err() { "$NRL/clean_run.sh" /usr/bin/env RAY_ADDRESS=main1:6379 "$PY" -I "$@" </dev/null; }  # stderr 를 버리지 않는다 — 기동 실패의 원인을 남긴다
stop_servers() {
  [ "${SERVERS_UP:-0}" = 1 ] || return 0
  ray_py "$P/ray_serve_alpha.py" stop $IP >> "$LOG" 2>&1 || log "경고: 서버 정지 명령이 실패했다 (ray_serve_alpha.py stop $IP) — $NODE GPU 가 풀렸는지 직접 확인한다"
  SERVERS_UP=0
}
stop_watch() { [ -n "${WATCH_PID:-}" ] && { kill $WATCH_PID 2>/dev/null; wait $WATCH_PID 2>/dev/null; WATCH_PID=; }; return 0; }
stop_all() {
  [ -n "${EVAL_PID:-}" ] && { kill $EVAL_PID 2>/dev/null; wait $EVAL_PID 2>/dev/null; EVAL_PID=; }
  stop_env
  stop_watch
  [ -n "${STUB_PID:-}" ] && { kill $STUB_PID 2>/dev/null; wait $STUB_PID 2>/dev/null; STUB_PID=; }
  stop_servers
}
on_node() { if [ "$NODE" = "$(hostname)" ] || [ "$IP" = "$(hostname -I | awk '{print $1}')" ]; then "$@"; else ssh -o ConnectTimeout=10 "$NODE" "$*"; fi; }

# --- 사전 검사 (GPU 를 잡기 전)
if [ -e "$D/A1" ] || [ -e "$D/A2" ] || [ -e "$D/B" ] || [ -e "$D/result.json" ]; then log "ABORT: $D 에 이미 결과가 있다 — 새 tag 를 쓴다"; exit 1; fi
stale=$(gym_server_pids | tr '\n' ' ')
[ -z "${stale// /}" ] || { log "ABORT: 같은 서버 디렉토리의 Gym 서버가 이미 떠 있다 (pid $stale)"; exit 1; }
port_open 11000 && { log "ABORT: Gym head 포트 11000 이 이미 쓰이고 있다"; exit 1; }
"$PY" -I "$TOOL" input-check "$INPUT" >> "$LOG" 2>&1 || { log "ABORT: 입력 검사 실패 ($INPUT)"; exit 1; }
ROWS=$(wc -l < "$INPUT")
trap stop_all EXIT
trap 'log "신호를 받음"; exit 1' INT TERM
log "armed: tag=$TAG stub=$STUB node=$NODE($IP) A=$A_CK B=${B_CK:-<stub>} input=$INPUT rows=$ROWS sessions=A1,B,A2 repeats=$REPEATS conc=$CONC thresh=$THRESH max_steps=$MAX_STEPS commit=$(git -C $REPO rev-parse --short HEAD) dirty=$(git -C $REPO status --porcelain -- examples/configs/alpha | wc -l)"
hash_files() {  # 결과를 바꿀 수 있는 파일 전부 — 실행기 · 도구 (분류표 포함) · 설정 · Gym 서버 · 서빙 실행기 · 입력, 그리고 Gym 트리의 커밋과 작업 트리 차이
  sha256sum "$REPO/examples/configs/alpha/runs/terminal_tc_probe.sh" "$TOOL" "$(dirname "$TOOL")/build_terminal_profile_table.py" "$MTOOL" "$MODEL_CFG" "$GYM/$ENV_CFG" \
    "$GYM/resources_servers/terminus_judge/app.py" "$GYM/responses_api_agents/simple_agent/app.py" "$GYM/responses_api_models/vllm_model/app.py" "$P/ray_serve_alpha.py" "$INPUT" || return 1
  echo "$(git -C "$GYM" rev-parse HEAD)  gym:HEAD" || return 1
  echo "$(git -C "$GYM" diff HEAD | sha256sum | cut -d' ' -f1)  gym:diff"
}
hash_files > "$D/file_hashes.txt" && [ "$(wc -l < "$D/file_hashes.txt")" = 13 ] || abort "파일 해시를 남기지 못했다"
if [ "$STUB" = 1 ]; then
  [ -f "${STUB_A:-}" ] && [ -f "${STUB_B:-}" ] && [ -f "${STUB_A2:-$STUB_A}" ] || abort "STUB=1 은 STUB_A · STUB_B 대본이 필요하다 (STUB_A2 는 선택)"
  "$PY" -I "$TOOL" selftest > "$D/selftest.log" 2>&1 || abort "도구의 selftest 가 실패했다 ($D/selftest.log)"
  log "selftest: $(tail -1 "$D/selftest.log" | cut -c1-120)"
  STUB_LOG=$D/stub_requests.jsonl; : > "$STUB_LOG"
  "$PY" -I "$MTOOL" stub-server --port $STUB_PORT --log "$STUB_LOG" > "$D/stub_server.log" 2>&1 < /dev/null &
  STUB_PID=$!
  for i in $(seq 1 20); do curl -s -m 2 http://127.0.0.1:$STUB_PORT/v1/models | grep -q '"alpha"' && break; sleep 0.5; done
  curl -s -m 2 http://127.0.0.1:$STUB_PORT/v1/models | grep -q '"alpha"' || abort "가짜 모델이 뜨지 않았다 ($D/stub_server.log)"
  URLS="http://127.0.0.1:$STUB_PORT/v1"; ENGINES="http://127.0.0.1:$STUB_PORT"
else
  [ -n "$IP" ] || abort "$NODE 의 주소를 풀지 못했다"
  [ -n "$B_CK" ] || abort "STUB=0 은 B_CK=<학습된 모델의 반출본> 이 필요하다"
  [ -f "$A_CK/config.json" ] && [ -f "$B_CK/config.json" ] || abort "체크포인트가 없다: $A_CK · $B_CK"
  [ "$(readlink -f "$A_CK")" != "$(readlink -f "$B_CK")" ] || abort "A 와 B 가 같은 체크포인트다"
  "$PY" -I "$TOOL" export-check --ckpt "$B_CK" --base "$A_CK" ${B_STEP:+--expect-step $B_STEP} >> "$LOG" 2>&1 || abort "B 의 반출 기록 확인 실패 (${B_CK%/}.compare.json · rl_export.json)"
  # 예행을 통과한 코드 · 입력 그대로인가 — 실모델 실행은 같은 파일들로 끝까지 돈 가짜 모델 실행 (rc 0, selftest PASS) 이 있어야 띄운다
  [ -n "${CTL_REF:-}" ] && [ -d "$CTL_REF" ] || abort "STUB=0 은 CTL_REF=<같은 파일들로 rc 0 을 낸 STUB=1 실행 디렉토리> 가 필요하다"
  grep -q '^DONE rc=0$' "$CTL_REF/status" 2>/dev/null || abort "CTL_REF 가 rc 0 으로 끝난 실행이 아니다 ($CTL_REF/status)"
  grep -q '^selftest: PASS' "$CTL_REF/selftest.log" 2>/dev/null || abort "CTL_REF 에 selftest PASS 기록이 없다 ($CTL_REF/selftest.log)"
  cmp -s "$CTL_REF/file_hashes.txt" "$D/file_hashes.txt" || abort "CTL_REF 뒤에 실행기 · 도구 · 설정 · 입력이 바뀌었다: $(diff "$CTL_REF/file_hashes.txt" "$D/file_hashes.txt" | grep '^>' | awk '{print $3}' | tr '\n' ' ')"
  log "CTL_REF 대조: 같은 파일 $(wc -l < "$D/file_hashes.txt") 개 · selftest PASS · rc 0 ($CTL_REF)"
  [ -z "$A_REF" ] || [ -f "$A_REF" ] || abort "A_REF 가 없다: $A_REF"
  URLS=""; ENGINES=""; for p in 8000 8001 8002 8003 8004 8005 8006 8007; do URLS="${URLS:+$URLS,}\"http://$IP:$p/v1\""; ENGINES="$ENGINES http://$IP:$p"; done
  URLS="[$URLS]"
fi

start_servers() {  # <체크포인트> <모델 디렉토리>
  local CK=$1 M=$2 busy ready i p ok SLOG
  busy=$(on_node nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) || abort "$NODE GPU 조회 실패"
  [ "$(echo "$busy" | wc -l)" = 8 ] || abort "$NODE GPU 8장이 보이지 않는다"
  [ "$(echo "$busy" | awk '$1>1024' | wc -l)" = 0 ] || abort "$NODE GPU 가 이미 쓰이고 있다"
  SERVERS_UP=1  # 기동이 일부만 성공해도 종료 때 내리도록 먼저 켠다
  if ! ray_py_err "$P/ray_serve_alpha.py" start $IP "$CK" $MAXLEN > "$M/serve_start.log" 2>&1; then
    # 직전 세션의 detached actor 이름이 아직 안 풀렸을 수 있다 (stop 은 ray.kill 뒤 기다리지 않는다) — 한 번만 다시 시도한다
    log "서버 기동 명령 실패 — 30 초 뒤 한 번 다시 시도: $(tail -3 "$M/serve_start.log" | tr '\n' ' ' | cut -c1-300)"
    sleep 30
    ray_py_err "$P/ray_serve_alpha.py" start $IP "$CK" $MAXLEN > "$M/serve_start_retry.log" 2>&1 || abort "ray_serve_alpha.py start 가 두 번 실패했다: $(tail -3 "$M/serve_start_retry.log" | tr '\n' ' ' | cut -c1-300)"
  fi
  grep -a '^started' "$M"/serve_start*.log >> "$LOG" 2>/dev/null
  ready=0
  for i in $(seq 1 ${READY_TRIES:-180}); do   # 45 분 — 세션을 다시 만든 뒤 첫 기동은 FlashInfer GDN 커널을 새로 빌드한다 (KNOWN_ISSUES 12-01)
    ready=0
    for p in 8000 8001 8002 8003 8004 8005 8006 8007; do curl -s -m 3 "http://$IP:$p/v1/models" 2>/dev/null | grep -q '"alpha"' && ready=$((ready+1)); done
    [ "$ready" -eq 8 ] && break
    sleep 15
  done
  log "servers ready: alpha $ready/8"
  [ "$ready" -eq 8 ] || abort "servers not ready"
  SLOG=$P/$(echo $IP | tr . _)_serve
  ok=$(grep -a -h -m1 "\[serve\]" ${SLOG}_800?.log | grep -c "ckpt=$CK .*prefix_cache=0 ssm_state=float32")
  grep -a -h -m1 "\[serve\]" ${SLOG}_8000.log | tee -a "$LOG"
  [ "$ok" = "8" ] || abort "서빙 설정 확인 실패 ($ok/8)"
  # 서버 프로세스의 인자 · 환경변수를 직접 본다 — 체크포인트 · 문맥 한도 · fp32 상태 · prefix caching 끔 · 파서
  on_node "$PY" -I "$MTOOL" serve-check --ports 8000 8001 8002 8003 8004 8005 8006 8007 --max-len "$MAXLEN" --ckpt "$CK" > "$M/serve_check.json" 2>> "$LOG" || abort "서버 프로세스 확인 실패 ($M/serve_check.json)"
  log "serve-check: 8/8 (ckpt · max_len $MAXLEN · fp32 상태 · prefix caching 끔)"
}

# --- Gym 환경 (자기 Ray · 운영 클러스터와 분리)
export PATH=/home/work/vidsearch/tools/bin:$PATH UV_CACHE_DIR=/home/work/vidsearch/tools/uv_cache UV_PYTHON_INSTALL_DIR=/home/work/vidsearch/tools/uv_python
export RAY_DEDUP_LOGS=0 RAY_ADDRESS=local RAY_prestart_worker_first_driver=0 RAY_enable_worker_prestart=0   # KNOWN_ISSUES 12-01
cd $GYM && source .venv/bin/activate || abort "Gym venv 를 켜지 못했다"
start_env() {  # <모델 디렉토리>
  local M=$1 attempt stale
  stale=$(gym_server_pids | tr '\n' ' ')   # 앞 세션의 서버가 남아 있으면 그 서버가 요청을 받는다
  [ -z "${stale// /}" ] || abort "앞 세션의 Gym 서버가 남아 있다 (pid $stale)"
  port_open 11000 && abort "Gym head 포트 11000 이 이미 쓰이고 있다 (앞 세션이 내려가지 않았다)"
  GYM_RAY_TMP=/tmp/gymlocal_ray_$$_$(basename $M); mkdir -p "$GYM_RAY_TMP"; export RAY_TMPDIR=$GYM_RAY_TMP
  ENV_UP=0
  for attempt in 1 2 3; do  # 시드 패키지 충돌 (KNOWN_ISSUES 11-11 · 12-10) 에 한해 두 번까지 다시 띄운다. 다른 이유의 실패는 바로 멈춘다
    setsid gym env start --config $ENV_CFG --config $MODEL_CFG "++policy_base_url=$URLS" ++policy_api_key=dummy ++policy_model_name=alpha \
      "++terminus_judge_string_only_resources_server.resources_servers.terminus_judge.string_similarity_threshold=$THRESH" \
      "++terminus_judge_string_only_simple_agent.responses_api_agents.simple_agent.max_steps=$MAX_STEPS" > $M/env_start_$attempt.log 2>&1 < /dev/null &
    ENV_PID=$!
    sleep 2
    ENV_PGID=$(ps -o pgid= -p $ENV_PID | tr -d ' ')
    [ -n "$ENV_PGID" ] && [ "$ENV_PGID" != "$(ps -o pgid= -p $$ | tr -d ' ')" ] || abort "gym env 가 별도 프로세스 그룹으로 뜨지 않았다 (정리할 수 없다)"
    if ./scripts/wait_for_servers.sh $ENV_PID 11000 1800 >> "$LOG" 2>&1; then ENV_UP=1; break; fi
    grep -q 'Failed to install seed packages' $M/env_start_$attempt.log || abort "gym servers failed ($M/env_start_$attempt.log)"
    log "gym env 기동 실패 (시도 $attempt/3) — venv 시드 패키지 충돌. 정리하고 다시 띄운다"
    stop_env
    port_open 11000 && abort "Gym head 포트 11000 이 정리 뒤에도 쓰이고 있다"
    GYM_RAY_TMP=/tmp/gymlocal_ray_$$_$(basename $M)_$attempt; mkdir -p "$GYM_RAY_TMP"; export RAY_TMPDIR=$GYM_RAY_TMP
  done
  [ "$ENV_UP" = 1 ] || abort "gym servers failed — 세 번 모두 venv 시드 패키지 충돌 ($M/env_start_*.log)"
  curl -s -m 10 http://127.0.0.1:11000/global_config_dict_yaml > $M/global_config.json || abort "head 서버 설정 조회 실패"
  python - $M/global_config.json "$THRESH" "$MAX_STEPS" >> "$LOG" 2>&1 <<'PY' || abort "기동된 설정이 의도와 다르다 ($M/global_config.json)"
import json, sys, yaml
raw = open(sys.argv[1]).read()
cfg = yaml.safe_load(json.loads(raw) if raw.lstrip().startswith('"') else raw)
rs = cfg["terminus_judge_string_only_resources_server"]["resources_servers"]["terminus_judge"]
ag = cfg["terminus_judge_string_only_simple_agent"]["responses_api_agents"]["simple_agent"]
models = cfg["policy_model"]["responses_api_models"]
m = models.get("vllm_model") or {}
bad = {}
if float(rs.get("string_similarity_threshold")) != float(sys.argv[2]): bad["string_similarity_threshold"] = rs.get("string_similarity_threshold")
if rs.get("enable_string_similarity") is not True or rs.get("enable_llm_judge") is not False: bad["grader"] = [rs.get("enable_string_similarity"), rs.get("enable_llm_judge")]
if sorted(models) != ["vllm_model"]: bad["model_server"] = sorted(models)
if m.get("sampling_overrides") != {"temperature": 1.0, "top_p": 1.0, "max_tokens": 8192}: bad["sampling_overrides"] = m.get("sampling_overrides")
for k, v in {"return_token_id_information": False, "uses_reasoning_parser": True, "chat_template_kwargs": None, "extra_body": None}.items():
    if m.get(k) != v: bad[k] = m.get(k)
if ag.get("max_steps") != int(sys.argv[3]): bad["max_steps"] = ag.get("max_steps")
if (ag.get("model_server") or {}).get("name") != "policy_model": bad["agent.model_server"] = ag.get("model_server")
if (ag.get("resources_server") or {}).get("name") != "terminus_judge_string_only_resources_server": bad["agent.resources_server"] = ag.get("resources_server")
print("config check:", "OK" if not bad else f"MISMATCH {bad}", "| threshold", rs.get("string_similarity_threshold"), "| max_steps", ag.get("max_steps"), "| sampling", m.get("sampling_overrides"), "| base_url", str(m.get("base_url"))[:120])
sys.exit(1 if bad else 0)
PY
}
run_eval() {  # <로그> <gym eval run 인자…>. 엔진 정체 표지가 서거나 감시가 죽으면 멈추고 125, 시간 상한이면 124.
  local logf=$1; shift
  timeout $EVAL_TIMEOUT gym eval run "$@" > $logf 2>&1 < /dev/null &
  EVAL_PID=$!
  while kill -0 $EVAL_PID 2>/dev/null; do
    if [ -f "$STALL_FLAG" ] || ! kill -0 "$WATCH_PID" 2>/dev/null; then
      [ -f "$STALL_FLAG" ] && log "엔진 정체: $(cat "$STALL_FLAG" | cut -c1-400)" || log "엔진 감시 프로세스가 죽었다"
      kill $EVAL_PID 2>/dev/null; wait $EVAL_PID 2>/dev/null; EVAL_PID=
      return 125
    fi
    sleep 2
  done
  wait $EVAL_PID; local rc=$?
  EVAL_PID=
  return $rc
}
run_model() {  # <A1|B|A2> <체크포인트> <가짜 모델 대본>
  local tag=$1 CK=$2 script=$3 M=$D/$1 want rc n fails t0 i busy
  mkdir -p $M/smoke; want=$(( ROWS * REPEATS ))
  log "[$tag] 시작: ckpt=$CK rows=$ROWS repeats=$REPEATS (기대 $want 롤아웃)"
  if [ "$STUB" = 1 ]; then
    curl -s -m 120 -H 'Content-Type: application/json' -d "{\"path\": \"$script\", \"tag\": \"$tag\"}" http://127.0.0.1:$STUB_PORT/admin/answers >> "$LOG" 2>&1 || abort "[$tag] 대본을 싣지 못했다"
    echo >> "$LOG"
  else
    start_servers "$CK" "$M"
  fi
  rm -f "$STALL_FLAG"
  "$PY" -I "$MTOOL" watch-engines --urls $ENGINES --log "$M/engine_metrics.jsonl" --flag "$STALL_FLAG" --stall-seconds "$STALL_SECONDS" --interval 30 > "$M/watch_engines.log" 2>&1 < /dev/null &
  WATCH_PID=$!
  start_env "$M"
  head -16 "$INPUT" > $M/smoke/input.jsonl
  t0=$(date +%s)
  run_eval $M/smoke/eval_run.log --no-serve --input $M/smoke/input.jsonl --output $M/smoke/rollouts.jsonl --num-repeats 2 --concurrency 32; rc=$?
  log "[$tag] smoke rc=$rc rollouts=$(wc -l < $M/smoke/rollouts.jsonl 2>/dev/null || echo 0)/32 seconds=$(( $(date +%s) - t0 ))"
  [ "$rc" = 0 ] || abort "[$tag] smoke 실패 rc=$rc ($M/smoke/eval_run.log)"
  "$PY" -I "$TOOL" rollout-check $M/smoke/rollouts.jsonl --expect-rows 32 --expect-repeats 2 >> "$LOG" 2>&1 || abort "[$tag] smoke 결과 검사 실패"
  t0=$(date +%s)
  run_eval $M/eval_run_1.log --no-serve --input "$INPUT" --output $M/rollouts.jsonl --num-repeats $REPEATS --concurrency $CONC; rc=$?
  n=$(wc -l < $M/rollouts.jsonl 2>/dev/null || echo 0); fails=$(wc -l < $M/rollouts_failures.jsonl 2>/dev/null || echo 0)
  log "[$tag] eval rc=$rc rollouts=$n/$want failures=$fails seconds=$(( $(date +%s) - t0 ))"
  [ "$rc" = 125 ] && abort "[$tag] 엔진 정체 또는 감시 중단"
  [ "$rc" = 124 ] && abort "[$tag] 시간 상한 ${EVAL_TIMEOUT}s — 재개하지 않는다 (기록 $n/$want)"
  if [ "$n" != "$want" ]; then  # 기록된 실패만 한 번 다시 돌린다. 기록 없이 사라진 롤아웃이 있거나 실패가 2% 를 넘으면 멈춘다
    [ "$fails" -ge "$(( want - n ))" ] || abort "[$tag] 누락 $(( want - n )) 행 중 실패 기록은 $fails 줄 — 기록 없는 누락"
    [ "$(( fails * 50 ))" -le "$want" ] || abort "[$tag] 실패 기록 $fails 줄 > 2%"
    cp $M/rollouts_failures.jsonl $M/rollouts_failures_first.jsonl
    run_eval $M/eval_run_2.log --no-serve --resume --input "$INPUT" --output $M/rollouts.jsonl --num-repeats $REPEATS --concurrency $CONC; rc=$?
    n=$(wc -l < $M/rollouts.jsonl 2>/dev/null || echo 0)
    log "[$tag] resume rc=$rc rollouts=$n/$want (처음 실패 $fails 건을 다시 뽑았다)"
  fi
  [ "$rc" = 0 ] && [ "$n" = "$want" ] || abort "[$tag] eval 실패 rc=$rc 행 $n ≠ $want"
  "$PY" -I "$TOOL" rollout-check $M/rollouts.jsonl --expect-rows $want --expect-repeats $REPEATS --allow-failures >> "$LOG" 2>&1 || abort "[$tag] 결과 검사 실패"
  stop_env
  [ "$STUB" = 1 ] || "$PY" -I "$MTOOL" wait-idle --urls $ENGINES --quiet-seconds 0 --timeout 300 >> "$LOG" 2>&1 || log "[$tag] 경고: 측정이 끝난 뒤에도 엔진에 요청이 남아 있다"
  stop_watch
  if [ "$STUB" = 0 ]; then
    stop_servers
    for i in $(seq 1 36); do  # 다음 모델을 띄우기 전에 GPU 가 풀렸는지 본다 (3 분)
      busy=$(on_node nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1024' | wc -l)
      [ "$busy" = 0 ] && break
      sleep 5
    done
    [ "$busy" = 0 ] || abort "[$tag] 서버를 내린 뒤에도 $NODE GPU ${busy}장이 잡혀 있다"
    sleep 30  # 11-18 실행기와 같은 간격 — 다음 세션이 같은 actor 이름으로 뜬다
  fi
  log "[$tag] 끝"
}
run_model A1 "$A_CK" "${STUB_A:-}"
run_model B "${B_CK:-stub}" "${STUB_B:-}"
run_model A2 "$A_CK" "${STUB_A2:-${STUB_A:-}}"
hash_files > "$D/file_hashes_end.txt" || abort "분석 전 파일 해시를 남기지 못했다"
cmp -s "$D/file_hashes.txt" "$D/file_hashes_end.txt" || abort "측정 중에 실행기 · 도구 · 설정 · 입력이 바뀌었다: $(diff "$D/file_hashes.txt" "$D/file_hashes_end.txt" | grep '^>' | awk '{print $3}' | tr '\n' ' ') — 롤아웃은 남아 있다 (분석은 CPU 로 다시 돌릴 수 있다)"
REF=(); [ -n "$A_REF" ] && REF=(--a-ref "$A_REF")
"$PY" -I "$TOOL" analyze --a "$D/A1/rollouts.jsonl" --a2 "$D/A2/rollouts.jsonl" --b "$D/B/rollouts.jsonl" --input "$INPUT" --out "$D/result.json" \
  --positive-control train_reward --threshold "$THRESH" "${REF[@]}" > "$D/analyze.log" 2>&1
ARC=$?
if [ "$ARC" = 0 ] && [ -s "$D/result.json" ]; then RC=0
elif [ "$ARC" = 1 ] && [ -s "$D/result.json" ]; then RC=2
else abort "분석이 결과를 내지 못했다 rc=$ARC ($D/analyze.log)"; fi
"$PY" -I "$TOOL" summary "$D/result.json" > "$D/summary.txt" 2>&1 || abort "결과 요약을 만들지 못했다 ($D/summary.txt)"
log "분석 요약 ($D/summary.txt):"
cut -c1-400 "$D/summary.txt" | tee -a "$LOG"
echo "DONE rc=$RC" > "$D/status"
log "DONE rc=$RC (0 유효성 통과 · 2 유효성 조건 실패 — 결과를 해석하지 않는다)"
exit $RC
