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
# 측정값이 모델 탓이 아닌 이유로 낮아지는 것을 막는 장치 (2026-12-10 독립 검토 반영):
#   - STUB=0 은 `CTL_REF=<STUB=1 실행 tag>` 가 필요하다 — 그 실행의 채점 대조가 전부 통과했고, 채점기 · agent · 모델 서버 · 도구 파일의 해시가 지금과 같아야 한다.
#   - sandbox 를 쓰는 풀의 앞뒤로 sandbox 대조 (`sandbox_controls.py`, 풀의 실제 증명을 LEAN_CONC 로 동시 컴파일) 를 돈다.
#   - Lean 은 시간 초과 · 오류로 끝난 시도를 끝난 뒤 동시 1 로 다시 컴파일한다 (`lean_timeout_recheck.py`).
#   - 엔진마다 생성 토큰 진척을 감시한다 — 요청을 잡은 채 STALL_SECONDS 동안 토큰이 늘지 않으면 측정을 멈춘다 (KNOWN_ISSUES 11-01 · 10-11 교착).
#   - 풀 하나의 실패 · 시간 상한은 다른 풀을 막지 않는다. 분석은 끝난 풀만 대상으로 돈다.
#   - 풀이 끝날 때마다 엔진이 비었는지 본다 (실패한 풀의 남은 롤아웃이 다음 풀에 섞이지 않게). Lean 재확인에는 시간 상한이 있다.
#   - STUB=0 은 서버 venv 의 상태 (설치 패키지 · 복사 설치된 Gym 코드) 와 추출한 풀 데이터도 기준 실행과 같아야 한다. Lean 교정 턴 상한 (LEAN_CORR_CAP) 은 명시한다.
# 환경변수: POOLS · NODE · CK · CAP · SEED · CTL_LIMIT · STUB_PORT · EVAL_TIMEOUT · LEAN_TIMEOUT · LEAN_CONC · LEAN_N · LEAN_CORR_CAP · CTL_REF · STALL_SECONDS · IDLE_TIMEOUT · RECHECK_TIMEOUT
# 종료 코드: 0 정상 · 1 중단 · 3 채점 대조 불일치 · 4 인프라 표지 (sandbox 대조 실패 · Lean 부하 탓 시간 초과 · 도구 요청 시간 초과 …) · 5 실패한 풀 또는 엔진 정체
# 이 스크립트는 실행 중에 편집하지 않는다.
set -u
TAG=${1:?usage: mixed_pool_profile.sh <tag> [n=256] [repeats=8]}; N=${2:-256}; REPEATS=${3:-8}
NRL=/home/work/vidsearch/tools/nemo_rl
REPO=/home/work/vidsearch/repos/project_s/NeMo-RL
P=$NRL/p0_measure; M=$P/mixed; D=$M/$TAG
STUB=${STUB:-0}; STUB_PORT=${STUB_PORT:-18999}; CTL_LIMIT=${CTL_LIMIT:-32}
POOLS=${POOLS:-"arc_trans arc_induct calendar so_v4 ipi ipi_nocap ipi_hf pymath pymath_v2 lean"}   # lean 은 맨 뒤 — 가장 오래 걸리고 시간 상한에 걸려도 다른 풀이 끝나 있다
NODE=${NODE:-sub1}; IP=$(getent hosts "$NODE" | awk '{print $1}')
CK=${CK:-$REPO/results/alpha/mopd1/hf/hf_step_00120}
MAXLEN=131072; CAP=${CAP:-32768}; SEED=${SEED:-20261210}; NSMOKE=8; EVAL_TIMEOUT=${EVAL_TIMEOUT:-10800}; LEAN_TIMEOUT=${LEAN_TIMEOUT:-$EVAL_TIMEOUT}
SBX_HOST=main1; SBX_PORT=6000
LEAN_CONC=${LEAN_CONC:-$([ "$STUB" = 1 ] && echo 24 || echo 48)}
LEAN_N=${LEAN_N:-}                      # lean 의 표본 행 수 (비우면 N)
# Lean 교정 턴의 생성 상한은 측정 조건이다 (upstream 은 상한 없이 보낸다) — 실제 모델 측정에서는 기본값에 기대지 않고 명시한다. 학습 레시피가 같은 구성을 써야 값이 옮겨진다.
case " $POOLS " in *" lean "*) [ "$STUB" = 1 ] || [ -n "${LEAN_CORR_CAP:-}" ] || { echo "STUB=0 에서 lean 을 재려면 LEAN_CORR_CAP 을 명시한다 (1: 교정 턴도 CAP 에서 자른다 · 0: upstream 그대로 — 상한 없음)"; exit 1; };; esac
LEAN_CORR_CAP=${LEAN_CORR_CAP:-1}       # 1: Lean 은 생성 상한을 고정한 모델 서버 인스턴스를 쓴다 (교정 턴도 CAP) · 0: upstream 그대로 (교정 턴 상한 없음)
case "$LEAN_CORR_CAP" in 0|1) ;; *) echo "LEAN_CORR_CAP 은 0 또는 1 이다 (받은 값: $LEAN_CORR_CAP)"; exit 1;; esac   # 다른 값은 상한 없는 경로로 재고 기록만 달라진다
CTL_REF=${CTL_REF:-}; STALL_SECONDS=${STALL_SECONDS:-600}
GYM=/home/work/vidsearch/tools/Gym
PLUGINS=$REPO/examples/configs/alpha/gym_plugins
TOOL=$REPO/examples/configs/alpha/tools/mixed_pool_profile.py
MODEL_CFG=$REPO/examples/configs/alpha/runs/alpha_vllm_model_p0_rowcap.yaml
LEAN_CFG=$REPO/examples/configs/alpha/runs/alpha_vllm_model_p0_leancap.yaml
RECHECK=$REPO/examples/configs/alpha/tools/lean_timeout_recheck.py
SBX_CTL=$REPO/examples/configs/alpha/tools/sandbox/sandbox_controls.py
SELF=$REPO/examples/configs/alpha/runs/mixed_pool_profile.sh
UV=/home/work/vidsearch/tools/bin/uv
PY=$NRL/venv-driver/bin/python
[ "$(readlink -f "$0")" = "$SELF" ] || { echo "이 스크립트는 $SELF 로만 실행한다 (해시 대조)"; exit 1; }
mkdir -p "$D" || exit 1
STALL_FLAG=$D/engine_stall.json
LOG=$D/run.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
abort() { log "ABORT: $*"; exit 1; }

# <풀> → 원천풀 · Gym 설정 (쉼표로 여럿) · agent · agent 종류 · max_steps (덮어쓸 값, - 는 설정 그대로) · 동시성 · 기대 max_tokens · 도구 정의 유무 · 교정 턴 유무
#   ipi 는 공개 블렌드에 든 행 그대로, ipi_hf 는 HF 공개본에만 있는 행 (정규화), ipi_nocap 은 ipi 와 같은 행에서 행의 상한만 뺀 갈래.
#   lean 의 동시성 (LEAN_CONC): 채점기는 30 초 안에 끝나지 않은 컴파일을 오답으로 본다. 롤아웃 동시 수 = 한꺼번에 몰릴 수 있는 컴파일 수의 상한이다.
#     풀의 실제 증명을 한꺼번에 컴파일한 실측 (2026-12-10, `$NRL/sandbox/controls/lean_real_c*_20261210*.json`): 동시 32 · 48 은 전부 30 초 안,
#     동시 64 는 192 건 중 2 건이 넘었다 → 실제 모델 48, 가짜 모델 (답이 즉시 와 롤아웃 수 = 동시 컴파일 수) 24. 측정 앞뒤의 sandbox 대조가 이 동시 수로 다시 확인한다.
#   교정 턴: proof_refinement_agent 는 교정 요청에 `max_output_tokens` 를 싣지 않는다 (upstream 이 없는 필드 `max_tokens` 를 복사한다) — 그 요청은 생성 상한 없이 간다
#     (문맥 한도 131,072 까지). LEAN_CORR_CAP=1 이면 Lean agent 만 `alpha_vllm_model_p0_leancap.yaml` 의 `policy_model_lean` 을 쓴다 — 모든 요청에 max_tokens = CAP.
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
  [ -n "${WATCH_PID:-}" ] && { kill $WATCH_PID 2>/dev/null; wait $WATCH_PID 2>/dev/null; WATCH_PID=; }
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
# 측정 결과를 정하는 파일 전부의 해시 — 실행기 · 도구 · 모델 서버 설정 · 플러그인 · Gym 본체 · agent · 채점기 · 그 설정 · 추출한 풀 데이터 (POOLS 와 무관하게 같은 목록).
SERVER_DIRS="$PLUGINS/responses_api_models/alpha_vllm_model $GYM/responses_api_agents/simple_agent $GYM/responses_api_agents/non_executing_simple_agent
  $GYM/responses_api_agents/proof_refinement_agent $GYM/resources_servers/nvarc $GYM/resources_servers/calendar $GYM/resources_servers/structured_outputs
  $GYM/resources_servers/indirect_prompt_injection $GYM/resources_servers/ns_tools $GYM/resources_servers/math_with_judge $GYM/resources_servers/math_formal_lean"
{ echo "$SELF" "$TOOL" "$RECHECK" "$SBX_CTL" "$MODEL_CFG" "$LEAN_CFG" | tr ' ' '\n'
  find "$M/pools" -maxdepth 1 -type f
  find $SERVER_DIRS $GYM/nemo_gym $GYM/responses_api_models/vllm_model \
       \( -name .venv -o -name tests -o -name data -o -name __pycache__ \) -prune -o -type f \( -name '*.py' -o -name '*.yaml' \) -print
} | sort -u | xargs sha256sum | sed "s#  /home/work/vidsearch/#  #" > "$D/file_hashes.txt"
# 서버 venv 가 실제로 쓰는 것. checkout 의 해시만으로는 도는 코드가 같다고 못 한다 — alpha 모델 서버의 venv 는 Gym 을 site-packages 에 복사 설치해 쓴다
# (2 회차 독립 검토: 그 사본의 `openai_utils.py` 가 checkout 과 다르다). venv 마다 설치된 패키지 목록 (시드 도구 pip · setuptools · wheel 은 뺀다 — 기동 때마다 바뀔 수 있다)
# 과 복사 설치된 Gym 코드의 해시를 적는다. 기동이 venv 를 맞춘 뒤에 잰다.
venv_state() {
  local d v fr
  for d in $GYM $SERVER_DIRS; do   # $GYM: head 서버 · 롤아웃 수집이 도는 본체 venv (코드는 checkout 해시가 덮는다 — 여기서는 패키지 목록)
    v=$d/.venv
    [ -x "$v/bin/python" ] || { echo "novenv  ${d#/home/work/vidsearch/}"; continue; }
    fr=$("$UV" pip freeze -p "$v/bin/python" 2>/dev/null | grep -v -i -E '^(pip|setuptools|wheel)==')
    if [ -n "$fr" ]; then echo "$(echo "$fr" | sha256sum | cut -d' ' -f1)  freeze:${d#/home/work/vidsearch/}"; else echo "FREEZE-FAILED  freeze:${d#/home/work/vidsearch/}"; fi
    find "$v"/lib/python*/site-packages/nemo_gym "$v"/lib/python*/site-packages/responses_api_models "$v"/lib/python*/site-packages/resources_servers \
         "$v"/lib/python*/site-packages/responses_api_agents -name __pycache__ -prune -o -type f \( -name '*.py' -o -name '*.yaml' \) -print 2>/dev/null \
      | sort | xargs -r sha256sum | sed "s#  /home/work/vidsearch/#  #"
  done
}
log "file hashes: $(wc -l < "$D/file_hashes.txt") files, digest $(sha256sum < "$D/file_hashes.txt" | cut -c1-16) ($D/file_hashes.txt)"
printf '{"stub": %s, "pools": "%s", "cap": %s, "lean_corr_cap": %s, "lean_conc": %s, "n": %s, "repeats": %s}\n' "$STUB" "$POOLS" "$CAP" "$LEAN_CORR_CAP" "$LEAN_CONC" "$N" "$REPEATS" > "$D/run_params.json"
if [ "$STUB" = 0 ]; then  # 실제 모델 측정은 같은 파일로 돈 채점 대조 (STUB=1) 가 통과한 뒤에만
  [ -n "$CTL_REF" ] || abort "STUB=0 은 CTL_REF=<STUB=1 실행 tag> 가 필요하다"
  venv_state > "$D/venv_state.txt"   # GPU 를 잡기 전에 한 번 (기준 실행과 다르면 여기서 멈춘다), 기동 뒤에 다시 한 번
  "$PY" -I "$TOOL" ref-check --ref "$M/$CTL_REF" --cur "$D" --pools $POOLS >> "$LOG" 2>&1 || abort "기준 실행 $CTL_REF 이 이 측정의 근거가 되지 못한다 ($LOG)"
fi

# --- CPU 사전 검사: 도구 자가 시험 · 입력 생성 (행의 agent 가 Gym 설정의 agent 와 같은지도 본다)
"$PY" -I "$TOOL" self-test > "$D/self_test.log" 2>&1 || abort "도구 자가 시험 실패 ($D/self_test.log)"
SRC_POOLS=$(for pool in $POOLS; do [ "$pool" = ipi_nocap ] || pool_spec $pool | cut -d' ' -f1; done | sort -u | tr '\n' ' ')
"$PY" -I "$TOOL" build-input --out "$D/input" --n "$N" --seed "$SEED" --cap "$CAP" ${LEAN_N:+--n-override lean=$LEAN_N} --pools $SRC_POOLS >> "$LOG" 2>&1 || abort "입력 생성 실패"
case " $POOLS " in *" lean "*) if [ "$LEAN_CORR_CAP" = 1 ]; then  # 모델 서버가 모든 요청의 상한을 CAP 으로 고정한다 → 첫 턴의 행 상한이 CAP 이 아니면 측정이 행과 달라진다
  "$PY" -I - "$D/input/lean.jsonl" "$CAP" >> "$LOG" 2>&1 <<'PY' || abort "lean 행의 생성 상한이 CAP 과 다르다 — LEAN_CORR_CAP=1 을 쓸 수 없다"
import collections, json, sys
caps = collections.Counter(json.loads(l)["responses_create_params"].get("max_output_tokens") for l in open(sys.argv[1]))
print("lean 행의 max_output_tokens:", dict(caps))
sys.exit(0 if set(caps) == {int(sys.argv[2])} else 1)
PY
fi;; esac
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

CANARY_CONC=$(( LEAN_CONC > 32 ? LEAN_CONC : 32 ))
sandbox_canary() {  # <pre|post>: python 실행 · 처리량 · Lean 실제 증명의 동시 컴파일 (측정의 동시 수 이상) — 정답 1 / 오답 0 과 30 초 한도
  "$PY" -I "$SBX_CTL" --url "http://$SBX_HOST:$SBX_PORT" --json "$D/sandbox_canary_$1.json" --lean-proofs "$M/pools" --lean-concurrency "$CANARY_CONC" > "$D/sandbox_canary_$1.log" 2>&1 < /dev/null
  local rc=$?
  log "sandbox 대조 [$1] rc=$rc lean 동시 $CANARY_CONC — $(grep -a '^RESULT:' "$D/sandbox_canary_$1.log" | tail -1 | cut -c1-200)"
  return $rc
}

# --- 정책 모델
if [ "$STUB" = 1 ]; then
  STUB_LOG=$D/stub_requests.jsonl; : > "$STUB_LOG"
  "$PY" -I "$TOOL" stub-server --port $STUB_PORT --log "$STUB_LOG" > "$D/stub_server.log" 2>&1 < /dev/null &
  STUB_PID=$!
  for i in $(seq 1 20); do curl -s -m 2 http://127.0.0.1:$STUB_PORT/v1/models | grep -q '"alpha"' && break; sleep 0.5; done
  curl -s -m 2 http://127.0.0.1:$STUB_PORT/v1/models | grep -q '"alpha"' || abort "가짜 모델이 뜨지 않았다 ($D/stub_server.log)"
  URLS="http://127.0.0.1:$STUB_PORT/v1"; ENGINES="http://127.0.0.1:$STUB_PORT"
  log "stub model: $URLS"
else
  [ -n "$IP" ] || abort "$NODE 의 주소를 풀지 못했다"
  [ -f "$CK/config.json" ] || abort "체크포인트가 없다: $CK"
  on_node() { if [ "$NODE" = "$(hostname)" ] || [ "$IP" = "$(hostname -I | awk '{print $1}')" ]; then "$@"; else ssh -o ConnectTimeout=10 "$NODE" "$*"; fi; }
  busy=$(on_node nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) || abort "$NODE GPU 조회 실패"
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
  # 서버 프로세스의 인자 · 환경변수를 직접 본다 — strict 도구 제약 디코딩 끔 · 도구 · 추론 파서 · 문맥 한도 · fp32 상태 · prefix caching 끔 · 체크포인트
  on_node "$PY" -I "$TOOL" serve-check --ports 8000 8001 8002 8003 8004 8005 8006 8007 --max-len "$MAXLEN" --ckpt "$CK" > "$D/serve_check.json" 2>> "$LOG" || abort "서버 프로세스 확인 실패 ($D/serve_check.json)"
  log "serve-check: 8/8 (도구 파서 · 추론 파서 · strict 제약 디코딩 끔 · max_len $MAXLEN · fp32 상태 · prefix caching 끔)"
  URLS=""; ENGINES=""; for p in 8000 8001 8002 8003 8004 8005 8006 8007; do URLS="${URLS:+$URLS,}\"http://$IP:$p/v1\""; ENGINES="$ENGINES http://$IP:$p"; done
  URLS="[$URLS]"
fi
# 엔진별 생성 토큰 진척 감시 — 요청을 잡은 채 STALL_SECONDS 동안 토큰이 늘지 않으면 표지 파일을 쓴다 (`run_eval` 이 보고 멈춘다). 지표 기록은 처리량 자료로도 쓴다.
rm -f "$STALL_FLAG"
"$PY" -I "$TOOL" watch-engines --urls $ENGINES --log "$D/engine_metrics.jsonl" --flag "$STALL_FLAG" --stall-seconds "$STALL_SECONDS" --interval 30 > "$D/watch_engines.log" 2>&1 < /dev/null &
WATCH_PID=$!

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
  mdl=policy_model; [ "$pool" = lean ] && [ "$LEAN_CORR_CAP" = 1 ] && mdl=policy_model_lean
  seen="$seen$agent "; WANT="$WANT $agent:$atype:$ms:$mdl"
  for c in ${cfg//,/ }; do CFGS="$CFGS --config $c"; done
  [ "$ms" != - ] && OVR="$OVR ++$agent.responses_api_agents.$atype.max_steps=$ms"
  case $pool in  # sandbox 주소는 학습 레시피처럼 명시한다 (Gym 기본은 환경변수 보간 — head 서버의 설정 조회로는 실제 값을 볼 수 없다). ns_tools 의 포트는 문자열이어야 한다
    lean) OVR="$OVR ++math_formal_lean.resources_servers.math_formal_lean.sandbox_host=$SBX_HOST ++math_formal_lean.resources_servers.math_formal_lean.sandbox_port=$SBX_PORT"
      [ "$LEAN_CORR_CAP" = 1 ] && { CFGS="$CFGS --config $LEAN_CFG"
        OVR="$OVR ++policy_model_lean.responses_api_models.alpha_vllm_model.sampling_overrides.max_tokens=$CAP ++$agent.responses_api_agents.$atype.model_server.name=policy_model_lean"; };;
    pymath|pymath_v2) OVR="$OVR ++ns_tools.resources_servers.ns_tools.sandbox_host=$SBX_HOST ++ns_tools.resources_servers.ns_tools.sandbox_port=\"$SBX_PORT\"";;
  esac
done
# Gym 서버는 기동 때마다 자기 `.venv` 의 시드 패키지 (pip) 를 맞춘다. 같은 디렉토리를 쓰는 서버 여럿이 새 pip 판으로 동시에 갈아 끼우면 충돌한다
# (`Failed to install seed packages … RECORD file not found`, KNOWN_ISSUES 11-11 · 12-10). 한 번 실패하면 venv 가 새 판으로 맞춰져 다음 기동은 통과한다 →
# 이 문구로 실패한 때에 한해 두 번까지 다시 띄운다. 다른 이유의 실패는 바로 멈춘다.
ENV_UP=0
for attempt in 1 2 3; do
  if [ "$STUB" = 1 ] && [ "${TEST_ENV_FAIL_ONCE:-0}" = 1 ] && [ "$attempt" = 1 ]; then  # 재시도 경로의 시험용 — 가짜 모델 실행에서만 듣는다
    setsid bash -c 'echo "(test) error: Failed to install seed packages into virtual environment"; sleep 4; exit 1' > $D/env_start_$attempt.log 2>&1 < /dev/null &
  else
    setsid gym env start $CFGS --config $MODEL_CFG "++policy_base_url=$URLS" ++policy_api_key=dummy ++policy_model_name=alpha $OVR > $D/env_start_$attempt.log 2>&1 < /dev/null &
  fi
  ENV_PID=$!
  sleep 2
  ENV_PGID=$(ps -o pgid= -p $ENV_PID | tr -d ' ')
  [ -n "$ENV_PGID" ] && [ "$ENV_PGID" != "$(ps -o pgid= -p $$ | tr -d ' ')" ] || abort "gym env 가 별도 프로세스 그룹으로 뜨지 않았다 (정리할 수 없다)"
  if ./scripts/wait_for_servers.sh $ENV_PID 11000 1800 >> "$LOG" 2>&1; then ENV_UP=1; break; fi
  grep -q 'Failed to install seed packages' $D/env_start_$attempt.log || abort "gym servers failed ($D/env_start_$attempt.log)"
  log "gym env 기동 실패 (시도 $attempt/3) — venv 시드 패키지 충돌 $(grep -c 'Failed to install seed packages' $D/env_start_$attempt.log) 건. 정리하고 다시 띄운다"
  stop_env
  port_open 11000 && abort "Gym head 포트 11000 이 정리 뒤에도 쓰이고 있다"
  GYM_RAY_TMP=/tmp/gymlocal_ray_$$_$attempt; mkdir -p "$GYM_RAY_TMP"; export RAY_TMPDIR=$GYM_RAY_TMP
done
[ "$ENV_UP" = 1 ] || abort "gym servers failed — 세 번 모두 venv 시드 패키지 충돌 ($D/env_start_*.log)"
ln -sf env_start_$attempt.log $D/env_start.log
curl -s -m 10 http://127.0.0.1:11000/global_config_dict_yaml > $D/global_config.json || abort "head 서버 설정 조회 실패"
python - $D/global_config.json "$SBX_HOST" "$SBX_PORT" "$CAP" $WANT >> "$LOG" 2>&1 <<'PY' || abort "기동된 설정이 의도와 다르다 ($D/global_config.json)"
import json, sys, yaml
raw = open(sys.argv[1]).read()
cfg = yaml.safe_load(json.loads(raw) if raw.lstrip().startswith('"') else raw)
models = cfg["policy_model"]["responses_api_models"]
model = models.get("alpha_vllm_model") or {}
bad = {}
if sorted(models) != ["alpha_vllm_model"]: bad["model_server"] = sorted(models)
for k, v in {"sampling_overrides": None, "return_token_id_information": False, "uses_reasoning_parser": True, "chat_template_kwargs": None, "extra_body": None}.items():
    if model.get(k) != v: bad[k] = model.get(k)
specs = [x.split(":") for x in sys.argv[5:]]
if any(m == "policy_model_lean" for *_, m in specs):  # Lean 전용 인스턴스: 생성 상한 고정만 다르고 나머지는 policy_model 과 같아야 한다
    lm = (cfg.get("policy_model_lean") or {}).get("responses_api_models") or {}
    lean_model = lm.get("alpha_vllm_model") or {}
    if sorted(lm) != ["alpha_vllm_model"]: bad["policy_model_lean"] = sorted(lm)
    if lean_model.get("sampling_overrides") != {"max_tokens": int(sys.argv[4])}: bad["policy_model_lean.sampling_overrides"] = lean_model.get("sampling_overrides")
    for k in ("entrypoint", "base_url", "api_key", "model", "return_token_id_information", "uses_reasoning_parser", "uses_interleaved_reasoning", "chat_template_kwargs", "extra_body"):
        if lean_model.get(k) != model.get(k): bad["policy_model_lean." + k] = lean_model.get(k)
elif "policy_model_lean" in cfg: bad["policy_model_lean"] = "쓰지 않는데 설정에 있다"
got = {}
for agent, atype, ms, want_model in specs:
    block = cfg[agent]["responses_api_agents"]
    if sorted(block) != [atype]: bad[agent] = sorted(block); continue
    a = block[atype]
    got[agent] = {"max_steps": a.get("max_steps"), "resources_server": a["resources_server"]["name"], "model_server": a["model_server"]["name"]}
    if a["model_server"]["name"] != want_model: bad[agent + ".model_server"] = a["model_server"]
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
# 서버 venv 상태 — 기동이 venv 를 맞춘 뒤의 값. 실제 모델 측정이면 기준 실행의 값과 같아야 한다
if [ "$STUB" = 1 ]; then venv_state > "$D/venv_state.txt"; VS=$D/venv_state.txt
else
  venv_state > "$D/venv_state_post.txt"; VS=$D/venv_state_post.txt
  cmp -s "$VS" "$M/$CTL_REF/venv_state.txt" || abort "기동 뒤 서버 venv 상태가 기준 실행 $CTL_REF 과 다르다 ($VS)"
fi
grep -q -E '^(novenv|FREEZE-FAILED)' "$VS" && abort "서버 venv 상태를 읽지 못했다 ($VS)"
[ "$(grep -c '  freeze:' "$VS")" = 12 ] || abort "서버 venv 12 개의 패키지 목록이 다 있지 않다 ($VS)"
log "venv state: $(wc -l < "$VS") 줄 (venv $(grep -c '  freeze:' "$VS") 개), digest $(sha256sum < "$VS" | cut -c1-16)"

run_eval() {  # <로그> <gym eval run 인자…>. 백그라운드로 돌리고 기다린다 — 신호가 바로 먹고, 시간 상한이면 124.
  # 엔진 정체 표지가 서거나 감시가 죽으면 측정을 멈추고 125 를 돌려준다 (Gym 클라이언트에는 전체 시간 제한이 없어 멈춘 엔진을 시간 상한까지 기다린다).
  local logf=$1; shift
  timeout ${POOL_TIMEOUT:-$EVAL_TIMEOUT} gym eval run "$@" > $logf 2>&1 < /dev/null &
  EVAL_PID=$!
  while kill -0 $EVAL_PID 2>/dev/null; do
    if [ -f "$STALL_FLAG" ] || ! kill -0 "$WATCH_PID" 2>/dev/null; then
      [ -f "$STALL_FLAG" ] && log "엔진 정체: $(cat "$STALL_FLAG" | cut -c1-400)" || log "엔진 감시 프로세스가 죽었다 ($D/watch_engines.log)"
      kill $EVAL_PID 2>/dev/null; wait $EVAL_PID 2>/dev/null; EVAL_PID=
      return 125
    fi
    sleep 2
  done
  wait $EVAL_PID; local rc=$?
  EVAL_PID=
  return $rc
}
POOL_FAILS=""
pool_fail() { log "POOL FAIL [$1]: $2"; POOL_FAILS="$POOL_FAILS $1"; printf '%s\t%s\n' "$1" "$2" >> "$D/pool_failures.tsv"; }
stub_lines() { [ "$STUB" = 1 ] && wc -l < "$STUB_LOG" || echo 0; }
run_pool() {  # <풀>: 스모크 (앞 NSMOKE 행 × 1) → 결과 검사 → 본 측정 (전 행 × REPEATS, 실패 기록분만 한 번 재개) → 결과 검사. 실패하면 그 풀만 접는다 (1), 엔진 정체는 125.
  local pool=$1 src cfg agent atype ms conc mt tools corr; read -r src cfg agent atype ms conc mt tools corr <<<"$(pool_spec $pool)"
  local corr_args=(); [ "$corr" = 1 ] && { corr_args=(--uncapped-prefix "Here is a proof attempt"); [ "$LEAN_CORR_CAP" = 1 ] && corr_args+=(--correction-max-tokens "$CAP"); }
  local input=$(input_of $pool) rows; rows=$(wc -l < "$input"); local want=$(( rows * REPEATS )) ns=$(( rows < NSMOKE ? rows : NSMOKE ))
  local zero=""; [ "$STUB" = 1 ] && zero="--expect-reward 0"   # 무응답 대본은 어느 풀에서도 보상이 나오면 안 된다
  POOL_TIMEOUT=$EVAL_TIMEOUT; [ "$pool" = lean ] && POOL_TIMEOUT=$LEAN_TIMEOUT
  mkdir -p $D/smoke_$pool; head -$ns "$input" > $D/smoke_$pool/input.jsonl
  local s0 t0; s0=$(stub_lines); t0=$(date +%s)
  run_eval $D/smoke_$pool/eval_run.log --no-serve --input $D/smoke_$pool/input.jsonl --output $D/smoke_$pool/rollouts.jsonl --num-repeats 1 --concurrency $ns
  local rc=$? ssec=$(( $(date +%s) - t0 ))
  log "[$pool] smoke rc=$rc rollouts=$(wc -l < $D/smoke_$pool/rollouts.jsonl 2>/dev/null || echo 0)/$ns seconds=$ssec"
  [ "$rc" = 125 ] && return 125
  [ "$rc" = 0 ] || { pool_fail $pool "smoke 실패 rc=$rc ($D/smoke_$pool/eval_run.log)"; return 1; }
  "$PY" -I "$TOOL" check $D/smoke_$pool/rollouts.jsonl --expect-rows $ns --expect-agent $agent $zero >> "$LOG" 2>&1 || { pool_fail $pool "smoke 결과 검사 실패"; return 1; }
  if [ "$STUB" = 1 ]; then
    local tf=(); [ "$tools" = 1 ] && tf=(--tools-from $D/smoke_$pool/input.jsonl)
    "$PY" -I "$TOOL" stub-check "$STUB_LOG" --skip $s0 --min-calls $ns --expect-max-tokens $mt --expect-tools $tools "${tf[@]}" "${corr_args[@]}" >> "$LOG" 2>&1 \
      || { pool_fail $pool "모델 서버가 보낸 생성 설정 · 도구 정의가 기대와 다르다"; return 1; }
  fi
  log "[$pool] 규모 어림: $("$PY" -I "$TOOL" eta $D/smoke_$pool/rollouts.jsonl --seconds $ssec --rollouts $want --concurrency $conc 2>&1 | tail -1 | cut -c1-600) · 시간 상한 ${POOL_TIMEOUT}s"
  local n2 fails; t0=$(date +%s)
  run_eval $D/eval_run_${pool}_1.log --no-serve --input "$input" --output $D/rollouts_$pool.jsonl --num-repeats $REPEATS --concurrency $conc
  rc=$?; n2=$(wc -l < $D/rollouts_$pool.jsonl 2>/dev/null || echo 0); fails=$(wc -l < $D/rollouts_${pool}_failures.jsonl 2>/dev/null || echo 0)
  log "[$pool] eval rc=$rc rollouts=$n2/$want failures=$fails seconds=$(( $(date +%s) - t0 ))"
  [ "$rc" = 125 ] && return 125
  # 시간 상한에 걸리면 돌던 롤아웃이 기록 없이 사라진다 — 다시 뽑으면 오래 걸리는 롤아웃이 덜 반영된다. 재개하지 않고 이 풀을 접는다 (부분 결과는 분석에 넣지 않는다).
  [ "$rc" = 124 ] && { pool_fail $pool "시간 상한 ${POOL_TIMEOUT}s — 재개하지 않는다 (기록 $n2/$want)"; return 1; }
  if [ "$n2" != "$want" ]; then  # 기록된 실패만 한 번 다시 돌린다. 기록 없이 사라진 롤아웃이 있으면 접는다.
    [ "$fails" -ge "$(( want - n2 ))" ] || { pool_fail $pool "누락 $(( want - n2 )) 행 중 실패 기록은 $fails 줄 — 기록 없는 누락이 있어 재개하지 않는다"; return 1; }
    cp $D/rollouts_${pool}_failures.jsonl $D/rollouts_${pool}_failures_first.jsonl
    run_eval $D/eval_run_${pool}_2.log --no-serve --resume --input "$input" --output $D/rollouts_$pool.jsonl --num-repeats $REPEATS --concurrency $conc
    rc=$?; n2=$(wc -l < $D/rollouts_$pool.jsonl 2>/dev/null || echo 0)
    log "[$pool] resume rc=$rc rollouts=$n2/$want (처음 실패 $fails 건을 다시 뽑았다) seconds=$(( $(date +%s) - t0 ))"
    [ "$rc" = 125 ] && return 125
    [ "$rc" = 124 ] && { pool_fail $pool "재개가 시간 상한에 걸렸다"; return 1; }
  fi
  [ "$n2" = "$want" ] || { pool_fail $pool "행 $n2 ≠ $want"; return 1; }
  "$PY" -I "$TOOL" check $D/rollouts_$pool.jsonl --expect-rows $want --expect-agent $agent --allow-failures $zero >> "$LOG" 2>&1 || { pool_fail $pool "결과 검사 실패"; return 1; }
  if [ "$corr" = 1 ]; then  # Lean: 시간 초과 · 오류로 끝난 시도를 부하 없이 (동시 1) 다시 컴파일한다 — 다음 풀이 sandbox 를 쓰기 전에 끝낸다
    timeout ${RECHECK_TIMEOUT:-7200} $GYM/resources_servers/math_formal_lean/.venv/bin/python -I "$RECHECK" --gym $GYM --rollouts $D/rollouts_$pool.jsonl --input "$input" \
      --out $D/lean_recheck_$pool.json --host $SBX_HOST --port $SBX_PORT > $D/lean_recheck_$pool.log 2>&1 < /dev/null
    local rcr=$?
    if [ "$rcr" = 124 ]; then  # 결과 파일이 없으면 분석이 "재확인 없음" 표지를 세운다 (모델 답으로 설명되지 않는 시도가 있을 때) — 수치는 내되 그대로 쓰지 않는다
      rm -f $D/lean_recheck_$pool.json
      log "[$pool] Lean 재확인이 시간 상한 ${RECHECK_TIMEOUT:-7200}s 에 걸렸다 — 재확인 없이 둔다 ($(grep -a -m1 '재확인 대상' $D/lean_recheck_$pool.log | cut -c1-200))"
    elif [ "$rcr" != 0 ]; then pool_fail $pool "Lean 재확인 실패 ($D/lean_recheck_$pool.log)"; return 1
    else log "[$pool] Lean 재확인: $(tail -1 $D/lean_recheck_$pool.log | cut -c1-500)"; fi
  fi
  return 0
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
  "$PY" -I "$TOOL" controls-result "$D/controls" --json "$D/controls_result.json" --pools $SRC_POOLS 2>&1 | tee -a "$LOG"
  return ${PIPESTATUS[0]}
}

OK_POOLS=""; STALLED=0; INFRA=0; CANARY_PRE=; CANARY_POST=none
for pool in $POOLS; do
  case $pool in lean|pymath|pymath_v2)  # sandbox 를 쓰는 풀: 첫 풀 앞에서 sandbox 대조. 실패하면 sandbox 풀은 재지 않는다
    [ -n "$CANARY_PRE" ] || { sandbox_canary pre; CANARY_PRE=$?; }
    [ "$CANARY_PRE" = 0 ] || { pool_fail $pool "sandbox 대조 (사전) 실패 ($D/sandbox_canary_pre.log)"; INFRA=1; continue; };;
  esac
  run_pool $pool; rc=$?
  [ "$rc" = 125 ] && { STALLED=1; pool_fail $pool "엔진 정체 또는 감시 중단 — 남은 풀을 재지 않는다"; break; }
  [ "$rc" = 0 ] && OK_POOLS="$OK_POOLS $pool"
  # 다음 풀 전에 엔진이 비었는지 본다. 실패한 풀은 agent 서버에 돌던 롤아웃이 남아 다음 풀의 엔진 · sandbox 부하에 섞일 수 있다 —
  # 여러 턴 사이의 빈 틈 (채점 · 컴파일 30 초) 을 넘기도록 45 초 연속으로 비어야 한다. 비지 않으면 남은 풀을 재지 않는다.
  quiet=0; [ "$rc" = 0 ] || quiet=45
  "$PY" -I "$TOOL" wait-idle --urls $ENGINES --quiet-seconds $quiet --timeout ${IDLE_TIMEOUT:-900} >> "$LOG" 2>&1 \
    || { STALLED=1; pool_fail "after_$pool" "풀이 끝난 뒤에도 엔진에 요청이 남아 있다 (${IDLE_TIMEOUT:-900}s) — 남은 풀을 재지 않는다"; break; }
done
if [ "$CANARY_PRE" = 0 ] && [ "$STALLED" = 0 ]; then  # sandbox 풀이 도는 동안 sandbox 가 나빠지지 않았는지 — 실패하면 그 풀들의 수치는 그대로 쓰지 않는다
  sandbox_canary post; CANARY_POST=$?
  [ "$CANARY_POST" = 0 ] || { INFRA=1; log "sandbox 대조 (사후) 실패 — lean · pymath 의 수치는 그대로 쓰지 않는다 ($D/sandbox_canary_post.log)"; }
fi
if [ -n "${OK_POOLS// /}" ]; then
  "$PY" -I "$TOOL" analyze "$D" --repeats "$REPEATS" --group 16 --pools $OK_POOLS --json "$D/summary.json" --strict-infra --canary-post "$CANARY_POST" 2>&1 | tee -a "$LOG"
  ARC=${PIPESTATUS[0]}
  [ -s "$D/summary.json" ] || ARC=1
  case $ARC in 0) ;; 4) INFRA=1;; *) pool_fail analyze "분석 실패 rc=$ARC";; esac
else
  log "끝난 풀이 없어 분석하지 않는다"
fi
CTL_RC=none   # 채점 대조는 가짜 모델 실행에서만, 정체가 없을 때만 돈다 — 돌지 않은 것을 0 으로 적지 않는다
if [ "$STUB" = 1 ] && [ "$STALLED" = 0 ]; then run_controls; CTL_RC=$?; fi
stop_all
RC=0
[ "$CTL_RC" = 0 ] || [ "$CTL_RC" = none ] || { RC=3; log "채점 대조에 기대와 다른 갈래가 있다 ($D/controls_result.json)"; }
[ "$INFRA" = 0 ] || { RC=4; log "인프라 표지가 있다 — 위 INFRA 줄 · sandbox 대조 로그를 본다"; }
[ -z "${POOL_FAILS// /}" ] || { RC=5; log "실패한 풀:$POOL_FAILS ($D/pool_failures.tsv)"; }
echo "DONE rc=$RC" > "$D/status"
# 종료 코드는 하나만 남는다 (5 > 4 > 3) — 셋을 다 적어 둔다. controls_rc 는 숫자이고, 채점 대조가 돌지 않았으면 null 이다
CTL_JSON=$CTL_RC; [ "$CTL_RC" = none ] && CTL_JSON=null
printf '{"rc": %s, "controls_rc": %s, "infra": %s, "stalled": %s, "failed_pools": "%s", "ok_pools": "%s", "canary_pre": "%s", "canary_post": "%s"}\n' \
  "$RC" "$CTL_JSON" "$INFRA" "$STALLED" "${POOL_FAILS# }" "${OK_POOLS# }" "${CANARY_PRE:-none}" "$CANARY_POST" > "$D/status_detail.json"
log "DONE rc=$RC (채점 대조 rc=$CTL_RC · 인프라 표지 $INFRA · 정체 $STALLED · 실패한 풀 [${POOL_FAILS# }]) — 끝난 풀:$OK_POOLS"
exit $RC
