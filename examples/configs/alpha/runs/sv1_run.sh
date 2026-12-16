#!/bin/bash
# SV1 — SWE-bench Verified 측정의 고정 조건 기동기 (2026-12-16, docs/GATES.md "SV1", RL_PLAN 결정 122).
# 하는 일은 둘이다: ① SV1 조건을 환경변수로 고정해 `eval_swe_student.sh` 를 부른다 (부르는 쪽의 같은 이름 환경변수는 무시한다)
#                  ② 기동 직전에 실행 환경 기록을 `$NRL_ROOT/p0_measure/swe_verified/snap/<tag>.json` 에 쓴다 — 판정 도구
#                     (`tools/judge_swe_verified.py` ④) 가 실행끼리 대조한다: 코드 해시 · Gym 커밋과 미커밋 변경 해시 · 환경변수 · 입력 해시.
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
python3 -I - "$TAG" "$CK" "$INPUT" "$CONC" "$ALPHA" "$PAI" "$SNAP" <<'PY' || { echo "실행 환경 기록을 쓰지 못했다"; exit 1; }
import hashlib, json, os, subprocess, sys, time
tag, ck, inp, conc, alpha, pai, snap = sys.argv[1:8]
sha = lambda b: hashlib.sha256(b).hexdigest()[:16]
def fsha(p):
    try: return sha(open(p, "rb").read())
    except OSError: return "없음"
def tree(d, exts=None):   # 디렉토리 안 파일의 (상대 경로, 내용 해시) 를 묶은 해시 — 캐시 · venv 는 뺀다
    h = hashlib.sha256(); n = 0
    for root, dirs, files in os.walk(d):
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", ".venv", ".git", "node_modules"))
        for f in sorted(files):
            if f.endswith((".pyc", ".log")) or (exts and not f.endswith(exts)): continue
            p = os.path.join(root, f); h.update(os.path.relpath(p, d).encode()); h.update(fsha(p).encode()); n += 1
    return f"{h.hexdigest()[:16]}/{n}"
git = lambda d, *a: subprocess.run(["git", "-C", d, *a], capture_output=True).stdout
E = os.environ; gym = E["GYM"]
s = {"tag": tag, "time": time.strftime("%F %T"), "ck": ck, "CONC": conc, "REPEATS": "1", "input_sha256": sha(open(inp, "rb").read()),
     "STUB": "1" if E.get("STUB_URL") else "0"}
for k in ("TURNS", "AGENT_TIMEOUT", "MEM_MB", "MAXLEN", "MEM_STOP_GIB", "RAY_HEAD", "EVAL_NODE", "GPU_SCOPE", "PROMPT_MIX", "PREFIX_CACHE", "OH_LOG", "HARNESS_UNPATCHED_OK", "DRY", "GYM", "PLUGINS"):
    s[k] = E.get(k, "")
s["MODEL_CFG"] = os.path.basename(E["MODEL_CFG"])
for rel in ("runs/eval_swe_student.sh", "runs/sv1_run.sh", "runs/swe_fleet_metrics.sh", "runs/ray_cluster.sh", "runs/" + s["MODEL_CFG"], "tools/apply_gym_patches.sh"):
    s["code:" + rel] = fsha(os.path.join(alpha, rel))
s["code:gym_plugins"] = tree(os.path.join(alpha, "gym_plugins")); s["code:gym_patches"] = tree(os.path.join(alpha, "gym_patches"))
for rel in ("eval_sft/serve_fleet.sh", "eval_sft/serve_alpha.sh", "eval_sft/stop_fleet.sh", "eval_sft/lb_proxy.py"):
    s["pai:" + rel] = fsha(os.path.join(pai, rel))
s["pai_head"] = git(pai, "rev-parse", "HEAD").decode().strip()   # 적기만 한다 (문서 커밋으로 바뀐다 — 위 파일 해시가 대조 대상)
s["repo_head"] = git(alpha, "rev-parse", "HEAD").decode().strip()   # 같음
s["gym_head"] = git(gym, "rev-parse", "HEAD").decode().strip()
s["gym_dirty_sha"] = sha(git(gym, "diff", "HEAD") + b"\0" + git(gym, "status", "--porcelain", "--untracked-files=all", "--", "responses_api_agents/swe_agents", "responses_api_models", "nemo_gym"))
s["swe_agents_sha"] = tree(os.path.join(gym, "responses_api_agents/swe_agents"), exts=(".py", ".yaml", ".toml", ".j2", ".sh", ".txt"))
try: s["gpu_driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.split("\n")[0].strip()
except Exception: s["gpu_driver"] = "?"
s["apptainer"] = subprocess.run(["apptainer", "--version"], capture_output=True, text=True).stdout.strip()
tmp = snap + ".tmp"; json.dump(s, open(tmp, "w"), ensure_ascii=False, indent=1, sort_keys=True); os.replace(tmp, snap)
print(f"실행 환경 기록: {snap} ({len(s)} 항목)")
PY
[ "${SV1_SNAP_ONLY:-0}" = 1 ] && { echo "SV1_SNAP_ONLY=1 — 기록만 쓰고 끝낸다 (기동기 시험용)"; exit 0; }
exec bash "$HERE/eval_swe_student.sh" "$TAG" "$CK" "$INPUT" "$CONC" 1
