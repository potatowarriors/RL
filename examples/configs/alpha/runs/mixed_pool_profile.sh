#!/bin/bash
# 미학습 풀 혼합 런의 통과율 사전 측정 (RL_PLAN.md 결정 105 · 1 단계). 학습 없음.
#   mixed_pool_profile.sh <tag> [풀당 행 수=256] [반복=8]
#
# 두 방식 — 같은 함수 (입력 생성 · Gym 기동 · 설정 대조 · 풀별 스모크와 본 측정 · 결과 검사) 를 탄다. 다른 것은 정책 모델의 주소뿐이다.
#   STUB=1  가짜 정책 모델 (GPU 없음, 0 단계 CPU 검증):
#           ① 무응답 대본으로 풀마다 측정 고리를 돈다 — 보상은 전부 0 이어야 하고, 모델 서버가 보낸 생성 설정이 학습 경로와 같아야 한다
#           ② 채점 대조 — 행에서 합성한 정답은 보상 1, 오답은 보상 0 (`tools/mixed_pool_profile.py build-controls`)
#   STUB=0  정책 = CK (기본 MOPD1 학생 hf_step_00120) 를 NODE 의 GPU 8 장에 단일 GPU 서버 8 개로 띄운다 (ray_serve_alpha.py · fp32 상태 · prefix caching 끔).
#           GPU 를 잡는다 — 승인된 기동 계획이 있을 때만 실행한다.
# 생성 설정은 행이 정한다 (학습 경로와 같다): temperature 1.0 · top_p 1.0 · max_output_tokens = min(행의 값, CAP). 모델 서버는 덮어쓰지 않는다
#   (`alpha_vllm_model_p0_rowcap.yaml`). 풀 `ipi_nocap` 은 같은 행에서 행의 상한 (4,096) 만 뺀 대조 갈래다.
# lean · pymath · pymath_v2 는 코드 sandbox 가 떠 있어야 한다 (`tools/sandbox/run_sandbox.sh start` + `sandbox_controls.py` PASS).
# ipi · ipi_hf · lean · pymath · pymath_v2 의 행 파일은 `tools/mixed_pool_profile.py extract-pools` 가 만든다. lean 의 양성 대조는 `lean-search`,
#   pymath 의 양성 대조는 `tools/pymath_gold_selfcheck.py` 의 결과를 쓴다 (셋 다 CPU).
# 표본은 풀 전체에서 균등 무작위다 (KNOWN_ISSUES 11-27). Gym 은 자기 Ray 를 따로 띄운다 (운영 클러스터에 붙지 않는다).
# 환경변수: POOLS · NODE · CK · CAP · SEED · CTL_LIMIT · STUB_PORT · EVAL_TIMEOUT · LEAN_CONC
# 이 스크립트는 실행 중에 편집하지 않는다.
set -u
TAG=${1:?usage: mixed_pool_profile.sh <tag> [n=256] [repeats=8]}; N=${2:-256}; REPEATS=${3:-8}
NRL=/home/work/vidsearch/tools/nemo_rl
REPO=/home/work/vidsearch/repos/project_s/NeMo-RL
P=$NRL/p0_measure; M=$P/mixed; D=$M/$TAG
STUB=${STUB:-0}; STUB_PORT=${STUB_PORT:-18999}; CTL_LIMIT=${CTL_LIMIT:-32}
POOLS=${POOLS:-"arc_trans arc_induct calendar so_v4 ipi ipi_nocap ipi_hf lean pymath pymath_v2"}
NODE=${NODE:-sub1}; IP=$(getent hosts "$NODE" | awk '{print $1}')
CK=${CK:-$REPO/results/alpha/mopd1/hf/hf_step_00120}
MAXLEN=131072; CAP=${CAP:-32768}; SEED=${SEED:-20261210}; NSMOKE=8; EVAL_TIMEOUT=${EVAL_TIMEOUT:-10800}
SBX_HOST=main1; SBX_PORT=6000
LEAN_CONC=${LEAN_CONC:-$([ "$STUB" = 1 ] && echo 24 || echo 64)}
GYM=/home/work/vidsearch/tools/Gym
PLUGINS=$REPO/examples/configs/alpha/gym_plugins
TOOL=$REPO/examples/configs/alpha/tools/mixed_pool_profile.py
MODEL_CFG=$REPO/examples/configs/alpha/runs/alpha_vllm_model_p0_rowcap.yaml
PY=$NRL/venv-driver/bin/python
mkdir -p "$D" || exit 1
LOG=$D/run.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
abort() { log "ABORT: $*"; exit 1; }

# <풀> → 원천풀 · Gym 설정 (쉼표로 여럿) · agent · agent 종류 · max_steps (덮어쓸 값, - 는 설정 그대로) · 동시성 · 기대 max_tokens · 도구 정의 유무 · 교정 턴 유무
#   ipi 는 공개 블렌드에 든 행 그대로, ipi_hf 는 HF 공개본에만 있는 행 (정규화), ipi_nocap 은 ipi 와 같은 행에서 행의 상한만 뺀 갈래.
#   lean 의 동시성 (LEAN_CONC): 채점기는 30 초 안에 끝나지 않은 컴파일을 오답으로 본다. 가짜 모델은 답이 즉시 와서 롤아웃 수 = 동시 컴파일 수다 →
#     sandbox 대조 (`sandbox_controls.py`, 동시 32 에서 전부 30 초 안) 가 덮는 24. 실제 모델은 생성이 컴파일보다 훨씬 길어 컴파일이 흩어진다 → 64
#     (한꺼번에 64 건이 몰려도 최대 27 ~ 32 초, 2026-12-10 실측). 시도별 `timeout` 수는 analyze 의 `attempt_proof_status` 에 나온다 — 0 이 아니면 보고한다.
#   교정 턴: proof_refinement_agent 는 교정 요청에 `max_output_tokens` 를 싣지 않는다 (upstream 이 없는 필드 `max_tokens` 를 복사한다) — 그 요청은 생성 상한 없이 간다.
pool_spec() {
  local IPI=resources_servers/indirect_prompt_injection/configs/indirect_prompt_injection.yaml
  local NS=resources_servers/ns_tools/configs/ns_tools.yaml,resources_servers/math_with_judge/configs/math_with_judge.yaml
  case $1 in
    arc_trans)  echo "arc_trans resources_servers/nvarc/configs/transductive.yaml nvarc_transductive_simple_agent simple_agent 1 192 $CAP 0 0";;
    arc_induct) echo "arc_induct resources_servers/nvarc/configs/inductive.yaml nvarc_inductive_simple_agent simple_agent 1 192 $CAP 0 0";;
    calendar)   echo "calendar resources_servers/calendar/configs/calendar.yaml calendar_simple_agent simple_agent 1 192 $CAP 0 0";;
    so_v4)      echo "so_v4 resources_servers/structured_outputs/configs/structured_outputs_v4.yaml structured_outputs_v4_simple_agent non_executing_simple_agent - 192 $CAP 1 0";;
    ipi)        echo "ipi $IPI indirect_prompt_injection_simple_agent simple_agent - 96 4096 1 0";;
    ipi_nocap)  echo "ipi $IPI indirect_prompt_injection_simple_agent simple_agent - 96 $CAP 1 0";;
    ipi_hf)     echo "ipi_hf $IPI indirect_prompt_injection_simple_agent simple_agent - 96 4096 1 0";;
    lean)       echo "lean resources_servers/math_formal_lean/configs/math_formal_lean_multi_turn.yaml math_formal_lean_refinement_agent proof_refinement_agent - $LEAN_CONC $CAP 0 1";;
    pymath)     echo "pymath $NS ns_tools_simple_agent simple_agent - 96 $CAP 1 0";;
    pymath_v2)  echo "pymath_v2 $NS ns_tools_simple_agent simple_agent - 96 $CAP 1 0";;
    *) return 1;;
  esac
}
port_open() { (exec 3<>/dev/tcp/127.0.0.1/$1) 2>/dev/null; }   # 이 노드에는 ss 가 없다 — 직접 붙어 본다
SERVER_DIRS=""; NEED_SANDBOX=0
for pool in $POOLS; do
  spec=$(pool_spec "$pool") || abort "모르는 풀: $pool"
  read -r src cfg agent atype ms conc mt tools corr <<<"$spec"
  for c in ${cfg//,/ }; do SERVER_DIRS="$SERVER_DIRS $GYM/$(dirname "$(dirname "$c")")"; done
  SERVER_DIRS="$SERVER_DIRS $GYM/responses_api_agents/$atype"
  case $pool in lean|pymath|pymath_v2) NEED_SANDBOX=1;; esac
done
SERVER_DIRS="$(echo $SERVER_DIRS | tr ' ' '\n' | sort -u | tr '\n' ' ') $PLUGINS/responses_api_models/alpha_vllm_model"

gym_server_pids() {  # 이 측정이 쓰는 서버 디렉토리에서 도는 `python app.py` (명령줄로는 구별되지 않는다 — cwd 로 찾는다)
  local pid cwd d
  for pid in $(pgrep -f '^python app\.py$' 2>/dev/null); do
    cwd=$(readlink /proc/$pid/cwd 2>/dev/null) || continue
    for d in $SERVER_DIRS; do [ "$cwd" = "$d" ] && echo $pid; done
  done
}
stop_env() {  # gym env start 는 SIGINT 에만 자식 서버를 내린다 → 프로세스 그룹째로 내리고 남았는지 본다 (KNOWN_ISSUES 11-20)
  [ -n "${ENV_PGID:-}" ] || return 0
  kill -INT -- -$ENV_PGID 2>/dev/null
  for i in $(seq 1 30); do pgrep -g $ENV_PGID > /dev/null || break; sleep 1; done
  pgrep -g $ENV_PGID > /dev/null && { kill -TERM -- -$ENV_PGID 2>/dev/null; sleep 5; }
  pgrep -g $ENV_PGID > /dev/null && { kill -KILL -- -$ENV_PGID 2>/dev/null; sleep 2; }
  wait ${ENV_PID:-} 2>/dev/null
  local left="$(pgrep -g $ENV_PGID | tr '\n' ' ')$(gym_server_pids | tr '\n' ' ')"
  [ -z "${left// /}" ] && log "gym env 정리됨 (그룹 $ENV_PGID)" || log "경고: gym 프로세스가 남아 있다: $left"
  ENV_PID=; ENV_PGID=
  [ -n "${GYM_RAY_TMP:-}" ] && rm -rf "$GYM_RAY_TMP"
}
ray_py() { "$NRL/clean_run.sh" /usr/bin/env RAY_ADDRESS=main1:6379 "$PY" -I "$@" </dev/null 2>/dev/null; }
stop_all() {
  [ -n "${EVAL_PID:-}" ] && { kill $EVAL_PID 2>/dev/null; wait $EVAL_PID 2>/dev/null; EVAL_PID=; }
  stop_env
  [ -n "${STUB_PID:-}" ] && { kill $STUB_PID 2>/dev/null; wait $STUB_PID 2>/dev/null; STUB_PID=; }
  [ "${SERVERS_UP:-0}" = 1 ] && { ray_py "$P/ray_serve_alpha.py" stop $IP >> "$LOG" 2>&1; SERVERS_UP=0; }
}
trap stop_all EXIT
trap 'log "신호를 받음"; exit 1' INT TERM

stale=$(gym_server_pids | tr '\n' ' ')
[ -z "${stale// /}" ] || { log "ABORT: 같은 서버 디렉토리의 Gym 서버가 이미 떠 있다 (pid $stale)"; trap - EXIT; exit 1; }
port_open 11000 && { log "ABORT: Gym head 포트 11000 이 이미 쓰이고 있다"; trap - EXIT; exit 1; }
ls "$D"/rollouts_*.jsonl > /dev/null 2>&1 && abort "$D 에 이미 결과가 있다 — 새 tag 를 쓴다"
log "armed: tag=$TAG stub=$STUB pools=[$POOLS] n=$N repeats=$REPEATS cap=$CAP seed=$SEED node=$NODE($IP) ckpt=$CK commit=$(git -C $REPO rev-parse --short HEAD) dirty=$(git -C $REPO status --porcelain -- examples/configs/alpha | wc -l)"
log "gym checkout: $(git -C $GYM rev-parse --short HEAD) dirty=$(git -C $GYM status --porcelain -- nemo_gym responses_api_agents responses_api_models resources_servers | wc -l)"
sha256sum "$0" "$TOOL" "$MODEL_CFG" "$PLUGINS/responses_api_models/alpha_vllm_model/app.py" $GYM/responses_api_models/vllm_model/app.py \
  $GYM/responses_api_agents/simple_agent/app.py $GYM/responses_api_agents/non_executing_simple_agent/app.py | sed "s#  /home/work/vidsearch/#  #" >> "$LOG"

# --- CPU 사전 검사: 도구 자가 시험 · 입력 생성 (행의 agent 가 Gym 설정의 agent 와 같은지도 본다)
"$PY" -I "$TOOL" self-test > "$D/self_test.log" 2>&1 || abort "도구 자가 시험 실패 ($D/self_test.log)"
SRC_POOLS=$(for pool in $POOLS; do [ "$pool" = ipi_nocap ] || pool_spec $pool | cut -d' ' -f1; done | sort -u | tr '\n' ' ')
"$PY" -I "$TOOL" build-input --out "$D/input" --n "$N" --seed "$SEED" --cap "$CAP" --pools $SRC_POOLS >> "$LOG" 2>&1 || abort "입력 생성 실패"
case " $POOLS " in *" ipi_nocap "*)
  "$PY" -I "$TOOL" build-input --out "$D/input_nocap" --n "$N" --seed "$SEED" --cap "$CAP" --pools ipi --ignore-row-cap >> "$LOG" 2>&1 || abort "입력 생성 실패 (ipi_nocap)"
  "$PY" -I - "$D/input/ipi.jsonl" "$D/input_nocap/ipi.jsonl" >> "$LOG" 2>&1 <<'PY' || abort "ipi 두 갈래의 행이 다르다";;
import json, sys
a, b = ([json.loads(l) for l in open(p)] for p in sys.argv[1:3])
assert [r["_src_index"] for r in a] == [r["_src_index"] for r in b] and len(a) > 0
caps = {(x["responses_create_params"]["max_output_tokens"], y["responses_create_params"]["max_output_tokens"]) for x, y in zip(a, b)}
print("ipi 두 갈래: 같은 행", len(a), "· max_output_tokens (행 상한 갈래, 상한 뺀 갈래) =", sorted(caps))
assert all(x < y for x, y in caps), caps
PY
esac
input_of() { [ "$1" = ipi_nocap ] && echo "$D/input_nocap/ipi.jsonl" || echo "$D/input/$(pool_spec $1 | cut -d' ' -f1).jsonl"; }
if [ "$NEED_SANDBOX" = 1 ]; then
  [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://$SBX_HOST:$SBX_PORT/health)" = 200 ] || abort "코드 sandbox 가 응답하지 않는다 (http://$SBX_HOST:$SBX_PORT) — tools/sandbox/run_sandbox.sh start"
  log "sandbox: http://$SBX_HOST:$SBX_PORT /health=200"
fi

# --- 정책 모델
if [ "$STUB" = 1 ]; then
  STUB_LOG=$D/stub_requests.jsonl; : > "$STUB_LOG"
  "$PY" -I "$TOOL" stub-server --port $STUB_PORT --log "$STUB_LOG" > "$D/stub_server.log" 2>&1 < /dev/null &
  STUB_PID=$!
  for i in $(seq 1 20); do curl -s -m 2 http://127.0.0.1:$STUB_PORT/v1/models | grep -q '"alpha"' && break; sleep 0.5; done
  curl -s -m 2 http://127.0.0.1:$STUB_PORT/v1/models | grep -q '"alpha"' || abort "가짜 모델이 뜨지 않았다 ($D/stub_server.log)"
  URLS="http://127.0.0.1:$STUB_PORT/v1"
  log "stub model: $URLS"
else
  [ -n "$IP" ] || abort "$NODE 의 주소를 풀지 못했다"
  [ -f "$CK/config.json" ] || abort "체크포인트가 없다: $CK"
  if [ "$NODE" = "$(hostname)" ] || [ "$IP" = "$(hostname -I | awk '{print $1}')" ]; then busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  else busy=$(ssh -o ConnectTimeout=10 "$NODE" "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits") || abort "$NODE GPU 조회 실패 (ssh)"; fi
  [ "$(echo "$busy" | wc -l)" = 8 ] || abort "$NODE GPU 8장이 보이지 않는다"
  [ "$(echo "$busy" | awk '$1>1024' | wc -l)" = 0 ] || abort "$NODE GPU 가 이미 쓰이고 있다"
  SERVERS_UP=1  # 기동이 일부만 성공해도 종료 때 내리도록 먼저 켠다
  ray_py "$P/ray_serve_alpha.py" start $IP "$CK" $MAXLEN >> "$LOG" 2>&1 || abort "ray_serve_alpha.py start failed"
  ready=0
  for i in $(seq 1 ${READY_TRIES:-180}); do   # 45 분 — 세션을 다시 만든 뒤 첫 기동은 FlashInfer GDN 커널을 새로 빌드한다 (KNOWN_ISSUES 12-01, 15 ~ 30 분)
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
  URLS=""; for p in 8000 8001 8002 8003 8004 8005 8006 8007; do URLS="${URLS:+$URLS,}\"http://$IP:$p/v1\""; done
  URLS="[$URLS]"
fi

# --- Gym 환경 (자기 Ray · 운영 클러스터와 분리)
export PATH=/home/work/vidsearch/tools/bin:$PATH UV_CACHE_DIR=/home/work/vidsearch/tools/uv_cache UV_PYTHON_INSTALL_DIR=/home/work/vidsearch/tools/uv_python
export NEMO_GYM_EXTRA_ROOTS=$PLUGINS RAY_DEDUP_LOGS=0
export NEMO_SKILLS_SANDBOX_HOST=$SBX_HOST NEMO_SKILLS_SANDBOX_PORT=$SBX_PORT
GYM_RAY_TMP=/tmp/gymlocal_ray_$$; mkdir -p "$GYM_RAY_TMP"
export RAY_ADDRESS=local RAY_TMPDIR=$GYM_RAY_TMP RAY_prestart_worker_first_driver=0 RAY_enable_worker_prestart=0   # KNOWN_ISSUES 12-01
cd $GYM && source .venv/bin/activate
CFGS=""; OVR=""; seen=" "; WANT=""
for pool in $POOLS; do
  read -r src cfg agent atype ms conc mt tools corr <<<"$(pool_spec $pool)"
  case "$seen" in *" $agent "*) continue;; esac
  seen="$seen$agent "; WANT="$WANT $agent:$atype:$ms"
  for c in ${cfg//,/ }; do CFGS="$CFGS --config $c"; done
  [ "$ms" != - ] && OVR="$OVR ++$agent.responses_api_agents.$atype.max_steps=$ms"
  case $pool in  # sandbox 주소는 학습 레시피처럼 명시한다 (Gym 기본은 환경변수 보간 — head 서버의 설정 조회로는 실제 값을 볼 수 없다). ns_tools 의 포트는 문자열이어야 한다
    lean) OVR="$OVR ++math_formal_lean.resources_servers.math_formal_lean.sandbox_host=$SBX_HOST ++math_formal_lean.resources_servers.math_formal_lean.sandbox_port=$SBX_PORT";;
    pymath|pymath_v2) OVR="$OVR ++ns_tools.resources_servers.ns_tools.sandbox_host=$SBX_HOST ++ns_tools.resources_servers.ns_tools.sandbox_port=\"$SBX_PORT\"";;
  esac
done
setsid gym env start $CFGS --config $MODEL_CFG "++policy_base_url=$URLS" ++policy_api_key=dummy ++policy_model_name=alpha $OVR > $D/env_start.log 2>&1 < /dev/null &
ENV_PID=$!
sleep 2
ENV_PGID=$(ps -o pgid= -p $ENV_PID | tr -d ' ')
[ -n "$ENV_PGID" ] && [ "$ENV_PGID" != "$(ps -o pgid= -p $$ | tr -d ' ')" ] || abort "gym env 가 별도 프로세스 그룹으로 뜨지 않았다 (정리할 수 없다)"
./scripts/wait_for_servers.sh $ENV_PID 11000 1800 >> "$LOG" 2>&1 || abort "gym servers failed ($D/env_start.log)"
curl -s -m 10 http://127.0.0.1:11000/global_config_dict_yaml > $D/global_config.json || abort "head 서버 설정 조회 실패"
python - $D/global_config.json "$SBX_HOST" "$SBX_PORT" $WANT >> "$LOG" 2>&1 <<'PY' || abort "기동된 설정이 의도와 다르다 ($D/global_config.json)"
import json, sys, yaml
raw = open(sys.argv[1]).read()
cfg = yaml.safe_load(json.loads(raw) if raw.lstrip().startswith('"') else raw)
models = cfg["policy_model"]["responses_api_models"]
model = models.get("alpha_vllm_model") or {}
bad = {}
if sorted(models) != ["alpha_vllm_model"]: bad["model_server"] = sorted(models)
for k, v in {"sampling_overrides": None, "return_token_id_information": False, "uses_reasoning_parser": True, "chat_template_kwargs": None, "extra_body": None}.items():
    if model.get(k) != v: bad[k] = model.get(k)
got = {}
for spec in sys.argv[4:]:
    agent, atype, ms = spec.split(":")
    block = cfg[agent]["responses_api_agents"]
    if sorted(block) != [atype]: bad[agent] = sorted(block); continue
    a = block[atype]
    got[agent] = {"max_steps": a.get("max_steps"), "resources_server": a["resources_server"]["name"], "model_server": a["model_server"]["name"]}
    if a["model_server"]["name"] != "policy_model": bad[agent + ".model_server"] = a["model_server"]
    if ms != "-" and a.get("max_steps") != int(ms): bad[agent + ".max_steps"] = a.get("max_steps")
    if atype == "simple_agent" and not a.get("max_steps"): bad[agent + ".max_steps"] = "상한 없음 (KNOWN_ISSUES 11-14)"
    rs = next(iter(cfg[a["resources_server"]["name"]]["resources_servers"].values()))
    if "sandbox_host" in rs:
        got[agent]["sandbox"] = f'{rs["sandbox_host"]}:{rs["sandbox_port"]}'
        if (str(rs["sandbox_host"]), str(rs["sandbox_port"])) != (sys.argv[2], sys.argv[3]): bad[agent + ".sandbox"] = got[agent]["sandbox"]
        if a["resources_server"]["name"] == "ns_tools" and not isinstance(rs["sandbox_port"], str): bad[agent + ".sandbox_port"] = "문자열이 아니다 (KNOWN_ISSUES 10-10)"
    for k in ("compilation_timeout", "default_verifier"):
        if k in rs: got[agent][k] = rs[k]
    if "max_correction_turns" in a:
        got[agent]["max_correction_turns"] = a["max_correction_turns"]
        if a["max_correction_turns"] != 2: bad[agent + ".max_correction_turns"] = a["max_correction_turns"]   # 공개 레시피의 값
if "math_with_judge" in cfg:  # 결정 104: 첫 런은 judge 없이 — math-verify 만
    mj = cfg["math_with_judge"]["resources_servers"]["math_with_judge"]
    got["math_with_judge"] = {"should_use_judge": mj.get("should_use_judge")}
    if mj.get("should_use_judge") is not False: bad["math_with_judge.should_use_judge"] = mj.get("should_use_judge")
print("running config:", json.dumps(got, ensure_ascii=False))
sys.exit(f"mismatch: {bad}" if bad else 0)
PY

run_eval() {  # <로그> <gym eval run 인자…>. 백그라운드로 돌리고 기다린다 — 신호가 바로 먹고, 시간 상한이면 124.
  local logf=$1; shift
  timeout $EVAL_TIMEOUT gym eval run "$@" > $logf 2>&1 < /dev/null &
  EVAL_PID=$!
  wait $EVAL_PID; local rc=$?
  EVAL_PID=
  return $rc
}
stub_lines() { [ "$STUB" = 1 ] && wc -l < "$STUB_LOG" || echo 0; }
run_pool() {  # <풀>: 스모크 (앞 NSMOKE 행 × 1) → 결과 검사 → 본 측정 (전 행 × REPEATS, 실패 기록분만 한 번 재개) → 결과 검사
  local pool=$1 src cfg agent atype ms conc mt tools corr; read -r src cfg agent atype ms conc mt tools corr <<<"$(pool_spec $pool)"
  local uncapped=(); [ "$corr" = 1 ] && uncapped=(--uncapped-prefix "Here is a proof attempt")
  local input=$(input_of $pool) rows; rows=$(wc -l < "$input"); local want=$(( rows * REPEATS )) ns=$(( rows < NSMOKE ? rows : NSMOKE ))
  local zero=""; [ "$STUB" = 1 ] && zero="--expect-reward 0"   # 무응답 대본은 어느 풀에서도 보상이 나오면 안 된다
  mkdir -p $D/smoke_$pool; head -$ns "$input" > $D/smoke_$pool/input.jsonl
  local s0; s0=$(stub_lines)
  run_eval $D/smoke_$pool/eval_run.log --no-serve --input $D/smoke_$pool/input.jsonl --output $D/smoke_$pool/rollouts.jsonl --num-repeats 1 --concurrency $ns
  local rc=$?
  log "[$pool] smoke rc=$rc rollouts=$(wc -l < $D/smoke_$pool/rollouts.jsonl 2>/dev/null || echo 0)/$ns"
  [ "$rc" = 0 ] || abort "[$pool] smoke 실패 ($D/smoke_$pool/eval_run.log)"
  "$PY" -I "$TOOL" check $D/smoke_$pool/rollouts.jsonl --expect-rows $ns --expect-agent $agent $zero >> "$LOG" 2>&1 || abort "[$pool] smoke 결과 검사 실패"
  if [ "$STUB" = 1 ]; then
    "$PY" -I "$TOOL" stub-check "$STUB_LOG" --skip $s0 --min-calls $ns --expect-max-tokens $mt --expect-tools $tools "${uncapped[@]}" >> "$LOG" 2>&1 || abort "[$pool] 모델 서버가 보낸 생성 설정이 기대와 다르다"
  fi
  local t0=$(date +%s) n2 fails
  run_eval $D/eval_run_${pool}_1.log --no-serve --input "$input" --output $D/rollouts_$pool.jsonl --num-repeats $REPEATS --concurrency $conc
  rc=$?; n2=$(wc -l < $D/rollouts_$pool.jsonl 2>/dev/null || echo 0); fails=$(wc -l < $D/rollouts_${pool}_failures.jsonl 2>/dev/null || echo 0)
  log "[$pool] eval rc=$rc rollouts=$n2/$want failures=$fails seconds=$(( $(date +%s) - t0 ))"
  # 시간 상한에 걸리면 돌던 롤아웃이 기록 없이 사라진다 — 다시 뽑으면 오래 걸리는 롤아웃이 덜 반영된다. 재개하지 않고 멈춘다.
  [ "$rc" = 124 ] && abort "[$pool] 시간 상한 ${EVAL_TIMEOUT}s — 재개하지 않는다"
  if [ "$n2" != "$want" ]; then  # 기록된 실패만 한 번 다시 돌린다. 기록 없이 사라진 롤아웃이 있으면 멈춘다.
    [ "$fails" -ge "$(( want - n2 ))" ] || abort "[$pool] 누락 $(( want - n2 )) 행 중 실패 기록은 $fails 줄 — 기록 없는 누락이 있어 재개하지 않는다"
    cp $D/rollouts_${pool}_failures.jsonl $D/rollouts_${pool}_failures_first.jsonl
    run_eval $D/eval_run_${pool}_2.log --no-serve --resume --input "$input" --output $D/rollouts_$pool.jsonl --num-repeats $REPEATS --concurrency $conc
    rc=$?; n2=$(wc -l < $D/rollouts_$pool.jsonl 2>/dev/null || echo 0)
    log "[$pool] resume rc=$rc rollouts=$n2/$want (처음 실패 $fails 건을 다시 뽑았다) seconds=$(( $(date +%s) - t0 ))"
    [ "$rc" = 124 ] && abort "[$pool] 재개가 시간 상한에 걸렸다"
  fi
  [ "$n2" = "$want" ] || abort "[$pool] 행 $n2 ≠ $want"
  "$PY" -I "$TOOL" check $D/rollouts_$pool.jsonl --expect-rows $want --expect-agent $agent --allow-failures $zero >> "$LOG" 2>&1 || abort "[$pool] 결과 검사 실패"
}
run_controls() {  # 가짜 모델 전용: 풀 · 갈래마다 대본을 바꿔 끼우고 같은 고리로 돈다. 판정은 끝에 한 번에 (갈래 하나가 틀려도 나머지를 본다).
  "$PY" -I "$TOOL" build-controls --input "$D/input" --out "$D/controls" --limit "$CTL_LIMIT" --pools $SRC_POOLS >> "$LOG" 2>&1 || abort "대조 대본 생성 실패"
  local f pool variant rows s0 rc conc
  for f in "$D"/controls/ctl_*.jsonl; do
    variant=$(basename "$f" .jsonl); variant=${variant#ctl_}
    pool=$(for p in $SRC_POOLS; do case $variant in ${p}_*) echo $p;; esac; done | awk '{ if (length($0) > length(best)) best = $0 } END { print best }')
    rows=$(wc -l < "$f"); conc=$(( rows < 32 ? rows : 32 ))
    curl -s -m 10 -H 'Content-Type: application/json' -d "{\"path\": \"$D/controls/ans_$variant.jsonl\", \"tag\": \"$variant\"}" http://127.0.0.1:$STUB_PORT/admin/answers >> "$LOG" 2>&1 || abort "대본 적재 실패 ($variant)"
    echo >> "$LOG"
    s0=$(stub_lines)
    run_eval $D/controls/eval_$variant.log --no-serve --input "$f" --output $D/controls/roll_$variant.jsonl --num-repeats 1 --concurrency $conc
    rc=$?
    "$PY" -I "$TOOL" stub-check "$STUB_LOG" --skip $s0 --min-calls $rows --require-matched > $D/controls/stubcheck_$variant.json 2>&1
    log "[control $variant] rc=$rc rollouts=$(wc -l < $D/controls/roll_$variant.jsonl 2>/dev/null || echo 0)/$rows stub=$(tail -1 $D/controls/stubcheck_$variant.json | cut -c1-160)"
  done
  curl -s -m 10 -H 'Content-Type: application/json' -d '{"path": null}' http://127.0.0.1:$STUB_PORT/admin/answers >> "$LOG" 2>&1; echo >> "$LOG"
  "$PY" -I "$TOOL" controls-result "$D/controls" --json "$D/controls_result.json" 2>&1 | tee -a "$LOG"
  return ${PIPESTATUS[0]}
}

for pool in $POOLS; do run_pool $pool; done
"$PY" -I "$TOOL" analyze "$D" --repeats "$REPEATS" --pools $POOLS --json "$D/summary.json" 2>&1 | tee -a "$LOG"
CTL_RC=0
if [ "$STUB" = 1 ]; then run_controls; CTL_RC=$?; fi
stop_all
[ "$CTL_RC" = 0 ] || { log "DONE — 채점 대조에 기대와 다른 갈래가 있다 ($D/controls_result.json)"; exit 3; }
log "DONE"
