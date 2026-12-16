#!/bin/bash
# SV1 — 대조 실행 (정답 패치 검증 · 음성 대조 · 재채점) 의 기동기 (2026-12-16, docs/GATES.md "SV1", 검토 2 차 N6).
# 하는 일: 실행 환경 기록을 앞뒤로 쓰고 (`tools/sv1_snapshot.py --kind ctrl`) 그 사이에 채점 실행기 `$NRL_ROOT/p0_measure/swe/run_swe_golden.sh` 를 그대로 부른다.
# 판정 도구가 대조 실행의 채점 환경 (`grade:*` · SIF) 이 에이전트 실행과 같은지 본다 — 기록이 없는 대조 실행은 판정에 쓰지 못한다.
#   sv1_ctrl.sh <tag> <input.jsonl> [concurrency=32]
# CPU 만 쓴다 (모델 호출 없음). alpha Ray 클러스터 (main1:6379) 를 쓰고, Gym 서버 디렉토리를 에이전트 실행과 함께 쓰므로 `sv1_run.sh` 와 동시에 돌리지 못한다 (채점 실행기가 멈춘다).
# 입력은 `tools/make_swe_verified_controls.py` 로 만든다. tag 는 실행마다 새로 준다.
set -u
[ $# -ge 2 ] || { echo "usage: sv1_ctrl.sh <tag> <input.jsonl> [concurrency=32]"; exit 1; }
TAG=$1; INPUT=$(readlink -f "$2"); CONC=${3:-32}
HERE=$(cd "$(dirname "$0")" && pwd); ALPHA=$(cd "$HERE/.." && pwd)
NRL=${NRL_ROOT:-/home/work/vidsearch/tools/nemo_rl}; SNAPDIR=$NRL/p0_measure/swe_verified/snap; SNAP=$SNAPDIR/$TAG.json
[ -f "$INPUT" ] || { echo "입력이 없다: $INPUT"; exit 1; }
[ -e "$SNAP" ] && { echo "실행 환경 기록이 이미 있다 ($SNAP) — tag 를 새로 준다"; exit 1; }
[ -e "$NRL/p0_measure/swe/$TAG" ] && { echo "측정 디렉토리가 이미 있다 ($NRL/p0_measure/swe/$TAG) — tag 를 새로 준다"; exit 1; }
export NRL_ROOT=$NRL GYM=/home/work/vidsearch/tools/Gym
mkdir -p "$SNAPDIR"
snap() { python3 -I "$ALPHA/tools/sv1_snapshot.py" --kind ctrl --phase "$1" --tag "$TAG" --input "$INPUT" --conc "$CONC" --out "$2"; }
snap start "$SNAP" || { echo "실행 환경 기록을 쓰지 못했다"; exit 1; }
[ "${SV1_SNAP_ONLY:-0}" = 1 ] && { snap end "$SNAPDIR/$TAG.end.json"; echo "SV1_SNAP_ONLY=1 — 기록만 쓰고 끝낸다 (기동기 시험용)"; exit 0; }
bash "$NRL/p0_measure/swe/run_swe_golden.sh" "$TAG" "$INPUT" "$CONC"
RC=$?
snap end "$SNAPDIR/$TAG.end.json" || echo "끝 기록을 쓰지 못했다 — 판정 도구가 이 실행을 쓰지 않는다"
exit $RC
