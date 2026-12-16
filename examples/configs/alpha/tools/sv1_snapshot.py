#!/usr/bin/env python3
"""SV1 실행 환경 기록 — 실행의 앞과 뒤에 한 번씩 찍어 판정 도구 (`tools/judge_swe_verified.py` ④) 가 대조한다. CPU · 읽기 전용 (기록 파일만 쓴다).

  sv1_snapshot.py --kind agent --phase start|end --tag <tag> --input <jsonl> --ck <hf_ckpt> --conc <n> --out <json>    (`runs/sv1_run.sh` 가 부른다. 고정 조건은 환경변수에서 읽는다)
  sv1_snapshot.py --kind ctrl  --phase start|end --tag <tag> --input <jsonl> --conc <n> --out <json>                   (`runs/sv1_ctrl.sh` — 정답 패치 검증 · 음성 대조 · 재채점)

기록하는 것 (검토 2 차 N3 · N6 으로 넓힘)
- `grade:*` — 채점 결과를 바꿀 수 있는 것: Gym 커밋과 미커밋 변경 해시 · `swe_agents` 트리 해시 · SWE-bench 하니스 커밋과 변경 해시 · Gym 패치 묶음 · Apptainer 판 ·
  `swe_agents` 서버 venv 와 하니스 venv 의 패키지 목록 해시 · 채점이 도는 노드와 Ray (`grade:node` = 호스트 이름:RAY_HEAD). **에이전트 실행과 대조 실행 (정답 패치 · 음성 · 재채점) 이 이 값들에서 같아야 한다.**
  하니스의 변경 해시는 채점이 시간 초과로 끊길 때 남는 실행별 보고 파일 (`<모델 이름>.<run id>.json`) 을 뺀다 — 그 수는 `note:harness_residue` 에 적기만 한다 (검토 3 차 R5).
- `sif` — 입력 과제마다 SIF 파일의 크기와 수정 시각. 실행끼리 파일 단위로 대조한다 (대조 실행은 과제 일부만 덮을 수 있다).
- 에이전트 실행만: 고정 조건 환경변수 · 실행기와 서빙 스크립트의 파일 해시 · vLLM 플러그인 트리 · 서빙 venv 와 Gym venv 의 패키지 목록 해시 · OpenHands 커밋과 변경 해시 ·
  리포 (alpha 실행 경로) 와 Pai (eval_sft) 의 미커밋 변경 해시 · 물려받은 환경변수 (`VLLM_*` `NCCL_*` `CUDA_*` 등) · GPU 드라이버.
- 대조 실행만: `ctrl:*` — 대조 기동기 (`runs/sv1_ctrl.sh`) 의 해시와 Ray 방식.
`phase` · `time` · `tag` 말고는 앞 기록과 뒤 기록이 같아야 한다 (실행 도중 코드 · 이미지가 바뀌지 않았다).
"""
import argparse
import glob
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time

NRL = os.environ.get("NRL_ROOT", "/home/work/vidsearch/tools/nemo_rl")
ALPHA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAI = "/home/work/vidsearch/repos/project_s/Pai-Megatron-Patch/examples/alpha"
SERVE_VENV = "/home/work/vidsearch/tools/alpha_serve_venv"
# SWE-bench 하니스가 실행마다 자기 디렉토리에 쓰는 보고 파일 (`<모델 이름>.<instance id>_<시각>_<8 hex>.json`). 채점이 시간 초과로 끊기면 지워지지 않고 남는다 — 다른 과제의 채점을 바꾸지 않는다
RESIDUE = re.compile(rb'^\?\? "?[\w.-]+\.[\w.-]+__[\w.-]+_\d{9,}_[0-9a-f]{8}\.json"?$')
ENV_PREFIXES = ("VLLM_", "NCCL_", "CUDA_", "TORCH_", "PYTORCH_", "HF_", "UV_", "APPTAINER", "SINGULARITY", "RAY_", "OMP_", "LD_")
FIXED = ("TURNS", "AGENT_TIMEOUT", "MEM_MB", "MAXLEN", "MEM_STOP_GIB", "RAY_HEAD", "EVAL_NODE", "GPU_SCOPE", "PROMPT_MIX", "PREFIX_CACHE", "OH_LOG", "HARNESS_UNPATCHED_OK", "DRY", "GYM", "PLUGINS")

sha = lambda b: hashlib.sha256(b).hexdigest()[:16]


def fsha(p):
    try:
        return sha(open(p, "rb").read())
    except OSError:
        return "없음"


def tree(d, exts=None):
    """디렉토리 안 파일의 (상대 경로, 내용 해시) 를 묶은 해시 — 캐시 · venv 는 뺀다."""
    if not os.path.isdir(d):
        return "없음"
    h = hashlib.sha256(); n = 0
    for root, dirs, files in os.walk(d):
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", ".venv", ".git", "node_modules"))
        for f in sorted(files):
            if f.endswith((".pyc", ".log")) or (exts and not f.endswith(exts)):
                continue
            p = os.path.join(root, f); h.update(os.path.relpath(p, d).encode()); h.update(fsha(p).encode()); n += 1
    return f"{h.hexdigest()[:16]}/{n}"


def git(d, *a):
    return subprocess.run(["git", "-C", d, *a], capture_output=True).stdout


def head(d):
    return git(d, "rev-parse", "HEAD").decode().strip() or "없음"


def dirty(d, *paths, untracked="normal", drop=None):
    """미커밋 변경 (추적 파일의 diff + 상태 줄) 의 해시. 깨끗하면 늘 같은 값이다. drop (정규식) 에 맞는 상태 줄은 뺀다."""
    st = git(d, "status", "--porcelain", f"--untracked-files={untracked}", "--", *paths)
    if drop is not None:
        st = b"\n".join(l for l in st.split(b"\n") if not drop.match(l))
    return sha(git(d, "diff", "HEAD", "--", *paths) + b"\0" + st)


def residue(d, pat):
    """drop 으로 뺀 상태 줄의 수 — 적기만 한다."""
    return sum(bool(pat.match(l)) for l in git(d, "status", "--porcelain", "--untracked-files=all").split(b"\n"))


def venv(d):
    """venv 에 깔린 패키지 목록 (dist-info 이름 = 이름-판) 과 editable 연결 파일의 해시."""
    sp = sorted(glob.glob(os.path.join(d, "lib", "python*", "site-packages")))
    if not sp:
        return "없음"
    names = sorted(x for x in os.listdir(sp[0]) if x.endswith((".dist-info", ".egg-info", ".egg-link")))
    pth = sorted(x for x in os.listdir(sp[0]) if x.endswith(".pth"))
    h = hashlib.sha256("\n".join(names).encode())
    for x in pth:
        h.update(x.encode()); h.update(fsha(os.path.join(sp[0], x)).encode())
    return f"{h.hexdigest()[:16]}/{len(names)}"


def sif_map(inp, sif_dir):
    out = {}
    for line in open(inp):
        iid = json.loads(line)["responses_create_params"]["metadata"]["instance_id"]
        name = f"swebench_sweb.eval.x86_64.{iid.replace('__', '_1776_')}.sif"
        try:
            st = os.stat(os.path.join(sif_dir, name)); out[name] = f"{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            out[name] = "없음"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=("agent", "ctrl")); ap.add_argument("--phase", required=True, choices=("start", "end"))
    ap.add_argument("--tag", required=True); ap.add_argument("--input", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ck", default=""); ap.add_argument("--conc", default=""); ap.add_argument("--ray", default="")
    a = ap.parse_args(argv)
    E = os.environ; gym = E.get("GYM", "/home/work/vidsearch/tools/Gym"); cache = f"{NRL}/gym_cache/swe_agents"
    harness = f"{cache}/swe_swebench_setup/SWE-bench"
    s = {"kind": a.kind, "phase": a.phase, "tag": a.tag, "time": time.strftime("%F %T"), "CONC": a.conc, "input_sha256": sha(open(a.input, "rb").read()),
         "NRL_ROOT": NRL, "sif": sif_map(a.input, f"{NRL}/sif/swe")}
    # 채점 결과를 바꿀 수 있는 것 — 에이전트 실행과 대조 실행이 같아야 한다
    s["grade:GYM"] = gym; s["grade:gym_head"] = head(gym)
    s["grade:gym_dirty_sha"] = dirty(gym, "responses_api_agents/swe_agents", "responses_api_models", "nemo_gym", untracked="all")
    s["grade:swe_agents_sha"] = tree(os.path.join(gym, "responses_api_agents/swe_agents"), exts=(".py", ".yaml", ".toml", ".j2", ".sh", ".txt"))
    s["grade:harness_head"] = head(harness); s["grade:harness_dirty_sha"] = dirty(harness, untracked="all", drop=RESIDUE); s["note:harness_residue"] = str(residue(harness, RESIDUE))
    s["grade:code:gym_patches"] = tree(os.path.join(ALPHA, "gym_patches")); s["grade:code:tools/apply_gym_patches.sh"] = fsha(os.path.join(ALPHA, "tools/apply_gym_patches.sh"))
    s["grade:venv:swe_agents"] = venv(os.path.join(gym, "responses_api_agents/swe_agents/.venv")); s["grade:venv:harness_python"] = tree(f"{cache}/swe_swebench_setup/python", exts=(".cfg",))
    s["grade:venv:harness"] = venv(f"{harness}/venv")
    s["grade:apptainer"] = subprocess.run(["apptainer", "--version"], capture_output=True, text=True).stdout.strip()
    s["grade:node"] = f"{socket.gethostname()}:{a.ray or E.get('RAY_HEAD', '')}"   # 채점 컨테이너가 뜨는 곳 — 로컬 Ray 면 이 노드뿐이다
    if a.kind == "ctrl":
        s["ctrl:runs/sv1_ctrl.sh"] = fsha(os.path.join(ALPHA, "runs/sv1_ctrl.sh")); s["ctrl:ray"] = a.ray
    else:
        s["ck"] = a.ck; s["REPEATS"] = "1"; s["STUB"] = "1" if E.get("STUB_URL") else "0"
        for k in FIXED:
            s[k] = E.get(k, "")
        s["MODEL_CFG"] = os.path.basename(E.get("MODEL_CFG", ""))
        for rel in ("runs/eval_swe_student.sh", "runs/sv1_run.sh", "runs/swe_fleet_metrics.sh", "runs/ray_cluster.sh", "runs/gpu_check.py", "runs/swe_kill_containers.py",
                    "runs/" + s["MODEL_CFG"], "tools/apply_harness_patches.sh", "tools/sv1_snapshot.py"):
            s["code:" + rel] = fsha(os.path.join(ALPHA, rel))
        s["code:gym_plugins"] = tree(os.path.join(ALPHA, "gym_plugins")); s["code:harness_patches"] = tree(os.path.join(ALPHA, "harness_patches"))
        s["code:vllm_alpha_plugin"] = tree(os.path.join(ALPHA, "vllm_alpha_plugin"))
        for rel in ("eval_sft/serve_fleet.sh", "eval_sft/serve_alpha.sh", "eval_sft/stop_fleet.sh", "eval_sft/lb_proxy.py"):
            s["pai:" + rel] = fsha(os.path.join(PAI, rel))
        s["pai_head"] = head(PAI); s["repo_head"] = head(ALPHA)   # 적기만 한다 (문서 커밋으로 바뀐다 — 파일 해시와 아래 변경 해시가 대조 대상)
        s["repo_dirty_sha"] = dirty(ALPHA, "runs", "gym_plugins", "gym_patches", "harness_patches", "vllm_alpha_plugin", "tools/apply_gym_patches.sh", "tools/apply_harness_patches.sh", untracked="all")
        s["pai_dirty_sha"] = dirty(PAI, "eval_sft")
        oh = sorted(glob.glob(f"{cache}/swe_openhands_setup/*/*/OpenHands"))
        s["oh_dirs"] = str(len(oh))
        for i, d in enumerate(oh):   # per-run 출력 (`evaluation/oh/`) 은 디렉토리 이름 한 줄로만 잡힌다 (untracked=normal)
            s[f"oh{i}_head"] = head(d); s[f"oh{i}_dirty_sha"] = dirty(d); s[f"oh{i}_templates"] = sha(b"\0".join(fsha(p).encode() for p in sorted(glob.glob(os.path.join(d, "*.j2")))))
        s["venv:serve"] = venv(SERVE_VENV); s["venv:gym"] = venv(os.path.join(gym, ".venv"))
        s["venv:model_server"] = venv(os.path.join(E.get("PLUGINS", ""), "responses_api_models/alpha_vllm_model/.venv"))
        for k in sorted(E):
            if k.startswith(ENV_PREFIXES):
                s["env:" + k] = E[k]
        try:
            s["gpu_driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.split("\n")[0].strip()
        except Exception:
            s["gpu_driver"] = "?"
    tmp = a.out + ".tmp"; json.dump(s, open(tmp, "w"), ensure_ascii=False, indent=1, sort_keys=True); os.replace(tmp, a.out)
    print(f"실행 환경 기록 ({a.kind} · {a.phase}): {a.out} ({len(s)} 항목 · SIF {sum(v != '없음' for v in s['sif'].values())}/{len(s['sif'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
