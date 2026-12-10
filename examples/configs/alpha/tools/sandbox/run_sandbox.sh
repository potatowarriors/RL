#!/bin/bash
# NeMo-Skills 코드 sandbox 를 학습 세션 안에서 띄운다 (RL_PLAN.md 결정 104 · 105 — gpu06 터널을 대신한다). GPU 를 쓰지 않는다.
#   run_sandbox.sh start | stop | status
# 쓰는 곳: Gym `ns_tools` (python 도구) · `math_formal_lean` (Lean 4 컴파일). 레시피의 주소는 그대로 `main1:6000` 이다.
# 이미지: build_sandbox_sif.sh 가 만든 `$NRL_ROOT/sandbox/nemo_skills_sandbox_da85a88.sif` (NeMo-Skills da85a88, Lean 4.12.0 + mathlib).
#
# 이미지는 로컬 디스크에 풀어서 띄운다 (`$SANDBOX_ROOTFS`, 16 GB · 16 초). SIF 를 바로 띄우면 FUSE 두 겹 (squashfuse + 단일 스레드
# fuse-overlayfs) 을 거쳐 Lean 컴파일이 초당 1.2 건에서 막히고, 동시 32 에서 12 ~ 19% 가 채점 제한 30 초를 넘는다 (2026-12-10 실측).
# 디렉토리에서 띄우면 커널 overlay 라 초당 약 4 건 · 동시 32 에서 최대 19 초다. 쓰기는 tmpfs 상층에만 남아 풀어 둔 디렉토리는 바뀌지 않는다.
# 워커 수: upstream 기본값은 코어 수다. 분배기가 요청을 워커에 해시로 나누고 워커는 한 번에 하나만 처리해, 워커가 적으면 같은 워커에 줄을 선다.
#
# 실행 형태 (docs/E2E_SANDBOX.md §6 의 실측을 따른다):
#   --fakeroot (root-mapped)  nginx 가 /etc · /var 에 쓰고 네트워크 차단이 /etc/ld.so.preload 를 쓴다. gpu06 의 Docker (root) 와 같은 조건
#   --containall              /dev 를 최소로 — 기본 `mount dev = yes` 는 노드의 /dev/shm (Ray 객체 저장소) 을 통째로 넘긴다 (KNOWN_ISSUES 11-27)
#   --no-home                 --containall 은 빈 홈을 /root 에 덮어 이미지의 Lean (/root/.elan) 을 가린다 — 홈을 붙이지 않는다
#   --pid + APPTAINER_BIND=/proc   모델이 쓴 코드의 kill 이 세션 프로세스에 닿지 않는다 (bindproc). /proc 은 바깥 것이라 안에서 pid 로 찾는 도구는 맞지 않는다
#                             (그래서 이미지의 Lean 시간 초과 정리는 killpg 로 바꿨고 — lean_timeout_killpg.patch —
#                              Lean 의 자기 위치 찾기는 이미지의 libprocself.so 가 /proc/self 로 돌린다 — procself_exe.c)
#   network namespace 는 새로 만들 수 없다 — sandbox 는 세션 네트워크를 공유한다. 실행 코드의 소켓은 NEMO_SKILLS_SANDBOX_BLOCK_NETWORK=1 이 막는다.
# nginx 는 root 로 뜨면 워커를 `nobody` 로 바꾸려 한다 — uid 하나만 매핑된 namespace 에서는 setgid 가 실패한다 → 설정 틀에 `user root;` 한 줄을 더해 붙인다.
# 이 스크립트는 실행 중에 편집하지 않는다.
set -u
CMD=${1:-status}
NRL=${NRL_ROOT:-/home/work/vidsearch/tools/nemo_rl}
SIF=${SANDBOX_SIF:-$NRL/sandbox/nemo_skills_sandbox_da85a88.sif}
PORT=${SANDBOX_PORT:-6000}
ROOTFS=${SANDBOX_ROOTFS:-/tmp/alpha_sandbox_rootfs}   # SIF 를 풀어 둔 디렉토리 (로컬 디스크 — 세션을 다시 만들면 사라지고 start 가 다시 푼다)
WORKERS=${SANDBOX_WORKERS:-192}         # upstream 기본값은 코어 수 (이 노드 220). gpu06 `alpha-eval` 은 32 였다 (RL_DATA.md §5.9)
BASE_PORT=${SANDBOX_WORKER_BASE_PORT:-50001}
RUN=${SANDBOX_RUN_DIR:-/tmp/alpha_sandbox_run}   # 로컬 디스크 — 컨테이너의 /tmp · /var/log · 빈 작업 디렉토리
PIDF=$RUN/apptainer.pid
log() { echo "[$(date '+%F %T')] $*"; }
health() { curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null; }
open_ports() {  # sandbox 포트 중 받는 것 (이 노드에는 ss 가 없다 — 직접 붙어 본다)
  local p
  for p in $PORT $(seq $BASE_PORT $((BASE_PORT + WORKERS - 1))); do
    (exec 3<>/dev/tcp/127.0.0.1/$p) 2>/dev/null && echo $p
  done
}
alive() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

case $CMD in
start)
  [ -f "$SIF" ] || { log "ABORT: 이미지가 없다 ($SIF) — build_sandbox_sif.sh 로 만든다"; exit 1; }
  alive && { log "ABORT: 이미 떠 있다 (pid $(cat "$PIDF")) — stop 뒤에 다시 띄운다"; exit 1; }
  busy=$(open_ports | tr '\n' ' ')
  [ -z "$busy" ] || { log "ABORT: 포트가 이미 쓰이고 있다: $busy"; exit 1; }
  mkdir -p "$RUN" && rm -rf "$RUN/tmp" "$RUN/log" "$RUN/cwd" "$RUN/etc" && mkdir -p "$RUN/tmp" "$RUN/log" "$RUN/cwd" "$RUN/etc" || { log "ABORT: $RUN 준비 실패"; exit 1; }
  cd "$RUN/cwd" || exit 1
  # 이미지 풀기: SIF 의 크기 · 수정 시각이 표지와 다르면 다시 푼다
  stamp="$(stat -c '%s %Y' "$SIF")"
  if [ ! -d "$ROOTFS" ] || [ "$(cat "$ROOTFS.stamp" 2>/dev/null)" != "$stamp" ]; then
    log "이미지를 $ROOTFS 에 푼다"
    rm -rf "$ROOTFS" "$ROOTFS.stamp"
    APPTAINER_IGNORE_FAKEROOT_COMMAND=1 APPTAINER_BIND= apptainer build --fakeroot --sandbox "$ROOTFS" "$SIF" > "$RUN/unpack.log" 2>&1 \
      || { log "ABORT: 이미지 풀기 실패 ($RUN/unpack.log)"; tail -5 "$RUN/unpack.log"; exit 1; }
    echo "$stamp" > "$ROOTFS.stamp"
  fi
  # nginx 설정 틀: 이미지의 것에 `user root;` 를 더한다 (이미지는 upstream Dockerfile 그대로 둔다)
  [ -s "$ROOTFS/etc/nginx/nginx.conf.template" ] || { log "ABORT: 풀어 둔 이미지에 nginx 설정 틀이 없다 ($ROOTFS)"; exit 1; }
  { echo "user root;"; cat "$ROOTFS/etc/nginx/nginx.conf.template"; } > "$RUN/etc/nginx.conf.template"
  APPTAINER_IGNORE_FAKEROOT_COMMAND=1 APPTAINER_BIND=/proc \
  APPTAINERENV_NUM_WORKERS=$WORKERS APPTAINERENV_NGINX_PORT=$PORT APPTAINERENV_LISTEN_PORT=$PORT APPTAINERENV_SANDBOX_WORKER_BASE_PORT=$BASE_PORT \
  APPTAINERENV_SANDBOX_FORCE_SINGLE_NODE=1 APPTAINERENV_NEMO_SKILLS_SANDBOX_BLOCK_NETWORK=1 \
  setsid apptainer run --fakeroot --containall --no-home --writable-tmpfs \
    --bind "$RUN/tmp:/tmp" --bind "$RUN/log:/var/log" --bind "$RUN/etc/nginx.conf.template:/etc/nginx/nginx.conf.template:ro" \
    "$ROOTFS" > "$RUN/sandbox.log" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  for i in $(seq 1 120); do
    [ "$(health)" = 200 ] && break
    alive || { log "ABORT: 컨테이너가 기동 중에 끝났다 ($RUN/sandbox.log)"; tail -15 "$RUN/sandbox.log"; exit 1; }
    sleep 2
  done
  [ "$(health)" = 200 ] || { log "ABORT: 240 초 안에 /health 가 200 이 아니다 ($RUN/sandbox.log)"; tail -15 "$RUN/sandbox.log"; exit 1; }
  # 쓰기 계층이 FUSE 면 Lean 이 느려진다 — 커널 overlay 인지 본다 (FUSE 데몬은 이 컨테이너의 프로세스 그룹에 뜬다)
  fuse=$(ps -o comm= -g "$(cat "$PIDF")" | grep -c -E '^(fuse-overlayfs|squashfuse_ll)$')
  [ "$fuse" = 0 ] || { log "ABORT: sandbox 가 FUSE 계층 위에 떴다 (데몬 $fuse 개) — Lean 컴파일이 채점 제한 시간을 넘는다"; "$0" stop; exit 1; }
  nworkers=$(open_ports | grep -c -v "^$PORT\$")
  [ "$nworkers" = "$WORKERS" ] || { log "ABORT: 워커 포트 $nworkers 개만 받는다 (기대 $WORKERS)"; "$0" stop; exit 1; }
  log "sandbox up: http://$(hostname -I | awk '{print $1}'):$PORT workers=$WORKERS pid=$(cat "$PIDF") rootfs=$ROOTFS sif=$SIF ($(grep -o '"sif_sha256": *"[0-9a-f]\{16\}' "$SIF.manifest.json" 2>/dev/null | grep -o '[0-9a-f]\{16\}$')) log=$RUN/sandbox.log"
  ;;
stop)
  if alive; then
    P=$(cat "$PIDF")
    kill -TERM -- -"$P" 2>/dev/null   # setsid 로 띄운 프로세스 그룹. PID namespace 의 init 이 죽으면 안의 프로세스는 커널이 정리한다
    for i in $(seq 1 30); do pgrep -g "$P" > /dev/null || break; sleep 1; done
    pgrep -g "$P" > /dev/null && { kill -KILL -- -"$P" 2>/dev/null; sleep 2; }
    pgrep -g "$P" > /dev/null && { log "경고: 프로세스 그룹 $P 가 남아 있다: $(pgrep -g "$P" | tr '\n' ' ')"; exit 1; }
    log "sandbox 내림 (그룹 $P)"
  else
    log "떠 있는 sandbox 가 없다"
  fi
  rm -f "$PIDF"
  left=$(open_ports | wc -l)
  [ "$left" = 0 ] || { log "경고: sandbox 포트 $left 개가 아직 열려 있다"; exit 1; }
  ;;
status)
  if alive; then log "떠 있음 (pid $(cat "$PIDF")) /health=$(health)"; else log "내려가 있음 /health=$(health)"; fi
  ;;
*) echo "usage: $0 start|stop|status" >&2; exit 2;;
esac
