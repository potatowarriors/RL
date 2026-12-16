#!/bin/bash
# SV1 — 대조 실행 (정답 패치 검증 · 음성 대조 · 재채점) 의 기동기 (2026-12-16, docs/GATES.md "SV1", 검토 2 차 N6 · 3 차 R6).
# Gym `swe_agents` 의 정답 패치 검증 (`verify_golden_patch=true`) 으로 입력의 패치를 채점한다. 에이전트 컨테이너를 건너뛰고 채점 컨테이너만 띄운다 — 모델 호출 없음 · GPU 미사용.
# 에이전트 실행 (`runs/sv1_run.sh`) 과 같은 곳에서 채점한다: **main1 에서 Gym 이 띄우는 로컬 Ray** (alpha 클러스터에 붙지 않는다 — 붙으면 채점 컨테이너가 sub1 에도 뜬다).
# 실행 환경 기록을 앞뒤로 쓴다 (`tools/sv1_snapshot.py --kind ctrl`). 판정 도구가 대조 실행의 채점 환경 (`grade:*` · SIF) 이 에이전트 실행과 같은지 본다 — 기록이 없는 대조 실행은 판정에 쓰지 못한다.
#   sv1_ctrl.sh <tag> <input.jsonl> [concurrency=32]
# Gym 서버 디렉토리와 하니스 트리 ($NRL/gym_cache/swe_agents/) 를 에이전트 실행과 함께 쓰므로 `sv1_run.sh` 와 동시에 돌리지 못한다 (같은 서버 디렉토리의 Gym 서버가 있으면 멈춘다).
# 동시 수는 40 이하 — 채점 컨테이너의 메모리 상한이 32 GiB 라 최악 40 × 32 = 1,280 GiB 로 에이전트 실행의 노드 중단 조건 (1,400 GiB) 아래다.
# 입력은 `tools/make_swe_verified_controls.py` 로 만든다. tag 는 실행마다 새로 준다. 이 스크립트는 실행 중에 편집하지 않는다.
set -u
[ $# -ge 2 ] || { echo "usage: sv1_ctrl.sh <tag> <input.jsonl> [concurrency=32]"; exit 1; }
TAG=$1; INPUT=$(readlink -f "$2"); CONC=${3:-32}
HERE=$(cd "$(dirname "$0")" && pwd); ALPHA=$(cd "$HERE/.." && pwd)
NRL=${NRL_ROOT:-/home/work/vidsearch/tools/nemo_rl}; P=$NRL/p0_measure; D=$P/swe/$TAG; SIF=$NRL/sif/swe; MEM_MB=32768
SNAPDIR=$P/swe_verified/snap; SNAP=$SNAPDIR/$TAG.json
[ "$(hostname)" = main1 ] || { echo "main1 에서만 돌린다 — 에이전트 실행과 같은 노드에서 채점한다 (지금 $(hostname))"; exit 1; }
[ -f "$INPUT" ] || { echo "입력이 없다: $INPUT"; exit 1; }
[ "$CONC" -le 40 ] 2>/dev/null || { echo "동시 수는 40 이하 (지금 $CONC)"; exit 1; }
[ -e "$SNAP" ] && { echo "실행 환경 기록이 이미 있다 ($SNAP) — tag 를 새로 준다"; exit 1; }
[ -e "$D" ] && { echo "측정 디렉토리가 이미 있다 ($D) — tag 를 새로 준다"; exit 1; }
export NRL_ROOT=$NRL GYM=/home/work/vidsearch/tools/Gym
mkdir -p "$SNAPDIR"
snap() { python3 -I "$ALPHA/tools/sv1_snapshot.py" --kind ctrl --phase "$1" --tag "$TAG" --input "$INPUT" --conc "$CONC" --ray local --out "$2"; }
snap start "$SNAP" || { echo "실행 환경 기록을 쓰지 못했다"; exit 1; }
[ "${SV1_SNAP_ONLY:-0}" = 1 ] && { snap end "$SNAPDIR/$TAG.end.json"; echo "SV1_SNAP_ONLY=1 — 기록만 쓰고 끝낸다 (기동기 시험용)"; exit 0; }
mkdir -p $D; LOG=$D/run.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
snap_end() { snap end "$SNAPDIR/$TAG.end.json" || log "끝 기록을 쓰지 못했다 — 판정 도구가 이 실행을 쓰지 않는다"; }
SERVER_DIRS="$GYM/responses_api_agents/swe_agents $GYM/responses_api_models/vllm_model"
gym_server_pids() {  # Gym 자식 서버 (`python app.py`) 는 명령줄로 구분되지 않는다 — cwd 로 찾는다
  local pid cwd d
  for pid in $(pgrep -f '^python app\.py$' 2>/dev/null); do
    cwd=$(readlink /proc/$pid/cwd 2>/dev/null) || continue
    for d in $SERVER_DIRS; do [ "$cwd" = "$d" ] && echo $pid; done
  done
}
stop_env() {  # SIGTERM 만으로는 자식 서버가 고아로 남는다 → 프로세스 그룹째로 내리고 남았는지 본다 (KNOWN_ISSUES 2026-11-20)
  [ -n "${ENV_PGID:-}" ] || return 0
  kill -INT -- -$ENV_PGID 2>/dev/null
  for i in $(seq 1 30); do pgrep -g $ENV_PGID > /dev/null || break; sleep 1; done
  pgrep -g $ENV_PGID > /dev/null && { kill -TERM -- -$ENV_PGID 2>/dev/null; sleep 5; }
  pgrep -g $ENV_PGID > /dev/null && { kill -KILL -- -$ENV_PGID 2>/dev/null; sleep 2; }
  wait ${ENV_PID:-} 2>/dev/null
  local left="$(pgrep -g $ENV_PGID | tr '\n' ' ')$(gym_server_pids | tr '\n' ' ')"
  [ -z "${left// /}" ] && log "gym env 정리됨 (그룹 $ENV_PGID)" || log "경고: gym 프로세스가 남아 있다: $left"
  ENV_PID=; ENV_PGID=
}
abort() { log "ABORT: $*"; stop_env; snap_end; exit 1; }
[ -n "$(gym_server_pids)" ] && abort "같은 서버 디렉토리에서 도는 Gym 서버가 이미 있다 (에이전트 실행이나 다른 대조 실행이 도는 중인가)"
[ "$(grep -c '^sessiondir max size = 16384' /etc/apptainer/apptainer.conf)" = 1 ] || abort "쓰기 공간 16384 MB 설정이 없다 (setup_session.sh --sessiondir-mb 16384)"
h1=$(df -BG --output=avail /home/work | tail -1 | tr -dc 0-9)
[ "${h1:-0}" -ge 10 ] || abort "홈 볼륨 여유가 10 GB 미만이다 (${h1:-?} GB)"
"$ALPHA/tools/apply_gym_patches.sh" check >> "$LOG" 2>&1 || abort "Gym 패치가 적용돼 있지 않다 (tools/apply_gym_patches.sh)"
export APPTAINER_BIND=/proc APPTAINERENV_USER=$(id -un)   # Gym 이 띄우는 로컬 Ray 의 워커가 이 환경을 물려받는다 (에이전트 실행과 같다)
log "armed: tag=$TAG node=$(hostname) ray=local input=$(wc -l < $INPUT) conc=$CONC mem_mb=$MEM_MB gym=$(git -C $GYM rev-parse --short HEAD) apptainer=$(apptainer --version 2>&1)"
agent_block() {
cat <<YAML
$1:
  responses_api_agents:
    swe_agents:
      verify_golden_patch: true
      concurrency: $CONC
      apptainer_memory_limit_mb: $MEM_MB
      dataset_path: $INPUT
      container_formatter:
        - $SIF/r2egym_{instance_id}.sif
        - $SIF/swegym_sweb.eval.x86_64.{instance_id}.sif
        - $SIF/swerebench/{instance_id}.sif
        - $SIF/swebench_sweb.eval.x86_64.{instance_id}.sif
YAML
}
{
cat <<YAML
cache_dir: $NRL/gym_cache
# 모델 서버가 없다 (정답 패치 검증은 모델을 부르지 않는다). 이 값을 0 으로 두지 않으면 Gym 이 600 초 뒤 "model endpoint never answered" 로
# 서버를 전부 내려, 그때 돌던 과제가 500 으로 끝나고 채점 클라이언트는 /aggregate_metrics 재시도로 멈춘다 (2026-11-24 golden_ultra_b2).
model_endpoint_readiness_timeout_seconds: 0
YAML
agent_block swe_agents_train; agent_block swe_agents_val
} > $D/overrides.yaml
export PATH=/home/work/vidsearch/tools/bin:$PATH UV_CACHE_DIR=/home/work/vidsearch/tools/uv_cache UV_PYTHON_INSTALL_DIR=/home/work/vidsearch/tools/uv_python
cd $GYM && source .venv/bin/activate
# 로컬 Ray — 주소 없이 ray.init() 을 부르면 이 노드의 alpha 클러스터에 붙는다. 새 로컬 Ray 를 강제하고 임시 디렉토리도 따로 둔다 (runs/eval_swe_student.sh 의 RAY_HEAD=local 과 같다).
# 미리 띄우는 워커를 끄지 않으면 `ray.init()` 이 돌아오지 않을 수 있다 (KNOWN_ISSUES 2026-12-01).
export RAY_ADDRESS=local RAY_TMPDIR=/tmp/gymlocal_ray_$$; mkdir -p $RAY_TMPDIR
export RAY_prestart_worker_first_driver=0 RAY_enable_worker_prestart=0
export RAY_DEDUP_LOGS=0   # 워커 로그 줄이 합쳐지면 (repeated Nx across cluster) 실패 사유 줄의 과제 이름을 잃는다 (2026-11-24 독립 검토)
setsid gym env start --config responses_api_agents/swe_agents/configs/swebench_openhands_training.yaml \
  --config responses_api_models/vllm_model/configs/vllm_model_for_training.yaml --config $D/overrides.yaml \
  ++policy_base_url=http://127.0.0.1:9/v1 ++policy_api_key=dummy ++policy_model_name=alpha \
  > $D/env_start.log 2>&1 < /dev/null &
ENV_PID=$!; ENV_PGID=$ENV_PID
./scripts/wait_for_servers.sh $ENV_PID 11000 2400 >> "$LOG" 2>&1 || abort "gym servers failed ($D/env_start.log)"
log "servers ready (ray tmp $RAY_TMPDIR)"
t0=$(date +%s)
gym eval run --no-serve --input $INPUT --output $D/rollouts.jsonl --num-repeats 1 --concurrency $CONC > $D/eval_run.log 2>&1 < /dev/null
RC=$?
log "eval rc=$RC rollouts=$(wc -l < $D/rollouts.jsonl 2>/dev/null || echo 0) seconds=$(( $(date +%s) - t0 ))"
stop_env
snap_end
log "DONE"
exit $RC
