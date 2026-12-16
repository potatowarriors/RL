#!/bin/bash
# SV1 — SWE-bench Verified 측정의 고정 조건 기동기 (2026-12-16, docs/GATES.md "SV1", RL_PLAN 결정 122).
# 하는 일은 둘이다: ① SV1 조건을 환경변수로 고정해 `eval_swe_student.sh` 를 부른다 (부르는 쪽의 같은 이름 환경변수는 무시한다)
#                  ② 기동 직전과 실행기가 끝난 직후에 실행 환경 기록을 `$NRL_ROOT/p0_measure/swe_verified/snap/<tag>.json` · `<tag>.end.json` 에 쓴다
#                     (`tools/sv1_snapshot.py` — 항목은 그 머리말). 판정 도구 (`tools/judge_swe_verified.py` ④) 가 앞뒤 기록과 실행끼리를 대조한다.
#                     실행기의 armed 줄에는 MEM_STOP_GIB · GPU_SCOPE · 코드 상태가 없다 (실행기 로그 형식은 바꾸지 않는다).
#   sv1_run.sh <tag> <hf_ckpt> <input.jsonl> [concurrency=128]
#   고정: 200 턴 · 1,800 s · 컨테이너 32 GiB · 문맥 131,072 · CodeAct · 프리픽스 캐시 켬 · 백엔드 직접 배정 · 반복 1 · main1 의 로컬 Ray · 이 노드 GPU 만 확인 ·
#         노드 메모리 중단 1,400 GiB · 하니스 패치 점검 켬.
#   SV1_SNAP_ONLY=1 — 기록만 쓰고 실행기를 부르지 않는다 (기동기 시험용. NRL_ROOT 를 빈 디렉토리로 주고 쓴다).
#   대조용 통과 변수: DRY=1 (GPU 없이 기동 경로만) · STUB_URL=<가짜 모델 주소> (CPU 대조 C7). 둘 중 하나를 주면 모델 서버 설정이 프록시형
#         (`alpha_vllm_model_swe_8k.yaml`) 으로 바뀐다 — 직접 배정 설정은 fleet 포트 8000 ~ 8007 을 박아 둔다. 그 실행은 SV1 판정에 쓰지 않는다
#         (기록에 DRY · STUB 이 남아 판정 도구가 건다).
# GPU 를 잡는다 (DRY · STUB_URL 이 아니면) — 승인 뒤에만 띄운다. tag 는 실행마다 새로 준다 (기록이 이미 있으면 멈춘다).
set -u
[ $# -ge 3 ] || { echo "usage: sv1_run.sh <tag> <hf_ckpt> <input.jsonl> [concurrency=128]"; exit 1; }
TAG=$1; CK=$(readlink -f "$2"); INPUT=$(readlink -f "$3"); CONC=${4:-128}
HERE=$(cd "$(dirname "$0")" && pwd); ALPHA=$(cd "$HERE/.." && pwd)
NRL=${NRL_ROOT:-/home/work/vidsearch/tools/nemo_rl}; SNAPDIR=$NRL/p0_measure/swe_verified/snap; SNAP=$SNAPDIR/$TAG.json
PAI=/home/work/vidsearch/repos/project_s/Pai-Megatron-Patch/examples/alpha
DRY=${DRY:-0}; STUB_URL=${STUB_URL:-}
[ -f "$CK/config.json" ] || { echo "체크포인트가 아니다: $CK"; exit 1; }
[ -f "$INPUT" ] || { echo "입력이 없다: $INPUT"; exit 1; }
[ -e "$SNAP" ] && { echo "실행 환경 기록이 이미 있다 ($SNAP) — tag 를 새로 준다"; exit 1; }
[ -e "$NRL/p0_measure/swe/$TAG" ] && { echo "측정 디렉토리가 이미 있다 ($NRL/p0_measure/swe/$TAG) — tag 를 새로 준다"; exit 1; }
# 고정 조건. 부르는 쪽의 값은 쓰지 않는다
unset TURNS AGENT_TIMEOUT MEM_MB MAXLEN MEM_STOP_GIB RAY_HEAD EVAL_NODE GPU_SCOPE PROMPT_MIX PREFIX_CACHE MODEL_CFG GYM PLUGINS OH_LOG HARNESS_UNPATCHED_OK
export TURNS=200 AGENT_TIMEOUT=1800 MEM_MB=32768 MAXLEN=131072 MEM_STOP_GIB=1400 RAY_HEAD=local EVAL_NODE=main1 GPU_SCOPE=node
export PROMPT_MIX=codeact PREFIX_CACHE=1 OH_LOG=0 HARNESS_UNPATCHED_OK=0 GYM=/home/work/vidsearch/tools/Gym PLUGINS=$ALPHA/gym_plugins
export MODEL_CFG=$HERE/alpha_vllm_model_swe_8k_direct.yaml
if [ "$DRY" = 1 ] || [ -n "$STUB_URL" ]; then export MODEL_CFG=$HERE/alpha_vllm_model_swe_8k.yaml; fi
export DRY STUB_URL NRL_ROOT=$NRL
mkdir -p "$SNAPDIR"
snap() {  # 실행 환경 기록 — 앞 (기동 직전) 과 뒤 (실행기가 끝난 직후) 에 같은 도구로 찍는다. 판정 도구가 둘을 대조한다 (실행 도중 코드 · 이미지가 바뀌지 않았는가)
  python3 -I "$ALPHA/tools/sv1_snapshot.py" --kind agent --phase "$1" --tag "$TAG" --input "$INPUT" --ck "$CK" --conc "$CONC" --out "$2"
}
snap start "$SNAP" || { echo "실행 환경 기록을 쓰지 못했다"; exit 1; }
[ "${SV1_SNAP_ONLY:-0}" = 1 ] && { snap end "$SNAPDIR/$TAG.end.json"; echo "SV1_SNAP_ONLY=1 — 기록만 쓰고 끝낸다 (기동기 시험용)"; exit 0; }
# 실행기는 자식으로 돈다 (끝 기록을 찍어야 해서 exec 하지 않는다) — 멈출 때는 이 스크립트의 프로세스 그룹째로 내린다.
bash "$HERE/eval_swe_student.sh" "$TAG" "$CK" "$INPUT" "$CONC" 1
RC=$?
snap end "$SNAPDIR/$TAG.end.json" || echo "끝 기록을 쓰지 못했다 — 판정 도구가 이 실행을 판정하지 않는다"
exit $RC
