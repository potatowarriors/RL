#!/usr/bin/env bash
# NeMo-Skills 코드 sandbox 이미지 (.sif) 를 학습 세션에서 만든다 (CPU 만 쓴다, GPU 불필요).
#
#   examples/configs/alpha/tools/sandbox/build_sandbox_sif.sh            # 빌드
#   DRY=1 examples/configs/alpha/tools/sandbox/build_sandbox_sif.sh      # 빌드 디렉토리만 만들고 멈춘다
#
# 소스는 Gym `ns_tools` 가 고정한 NeMo-Skills 커밋 (da85a881) 의 uv 캐시 체크아웃이다. 커밋이 다르면 멈춘다.
# 산출물: $SANDBOX_SIF (기본 $NRL_ROOT/sandbox/nemo_skills_sandbox_da85a88.sif) 와 같은 이름의 `.manifest.json`.
# 배경 · 제약은 `examples/configs/alpha/docs/RL_DATA.md` §8.4.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
NRL_ROOT=${NRL_ROOT:-/home/work/vidsearch/tools/nemo_rl}
SRC=${SANDBOX_SRC:-$NRL_ROOT/uv-cache/git-v0/checkouts/a9da96b8a8090d66/da85a88}
WANT_COMMIT=da85a881d972e6fec847b90cf553a0bf9bf10638
OUT=${SANDBOX_SIF:-$NRL_ROOT/sandbox/nemo_skills_sandbox_da85a88.sif}
WORK=${SANDBOX_BUILD_DIR:-/tmp/alpha_sandbox_build}   # 로컬 디스크 — rootfs 를 푸는 동안 수십 GB 를 쓴다

have=$(git -C "$SRC" rev-parse HEAD)
if [ "$have" != "$WANT_COMMIT" ]; then
    echo "ERROR: $SRC 의 커밋이 $have 다 — $WANT_COMMIT 이어야 한다" >&2
    exit 1
fi
if [ -e "$OUT" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "ERROR: $OUT 가 이미 있다 — 다시 만들려면 FORCE=1" >&2
    exit 1
fi

CTX=$WORK/context
rm -rf "$CTX"
mkdir -p "$CTX/requirements" "$WORK/cache" "$WORK/tmp" "$(dirname "$OUT")"
cp "$SRC/dockerfiles/sandbox/nginx.conf.template" "$SRC/dockerfiles/sandbox/nginx-worker-proxy.conf.template" \
   "$SRC/dockerfiles/sandbox/block_network.c" "$SRC/dockerfiles/sandbox/start-with-nginx.sh" "$CTX/"
cp "$SRC/nemo_skills/code_execution/local_sandbox/local_sandbox_server.py" "$CTX/main.py"
cp "$HERE/nemo_skills_sandbox.def" "$HERE/procself_exe.c" "$CTX/"

# vedas==0.0.1 은 PyPI 에서 사라졌다 — 그 줄과 바로 아래 "# via" 주석만 뺀다. 한 번만 나와야 한다.
python3 -I - "$SRC/requirements/sandbox.lock" "$CTX/requirements/sandbox.lock" <<'EOF'
import sys
src, dst = sys.argv[1], sys.argv[2]
lines = open(src).read().split("\n")
hits = [i for i, l in enumerate(lines) if l.startswith("vedas==")]
assert hits == [i for i in hits if lines[i] == "vedas==0.0.1"] and len(hits) == 1, f"vedas 줄이 예상과 다르다: {hits}"
i = hits[0]
drop = {i}
j = i + 1
while j < len(lines) and lines[j].startswith("    #"):
    drop.add(j)
    j += 1
open(dst, "w").write("\n".join(l for k, l in enumerate(lines) if k not in drop))
print(f"sandbox.lock: {len(lines)} 줄 → {len(lines) - len(drop)} 줄 (vedas 제거 {len(drop)} 줄)")
EOF

# Lean 시간 초과 정리를 프로세스 그룹 kill 로 바꾼다 (PID namespace + 바깥 /proc 에서 psutil 이 프로세스를 못 찾는다).
patch --no-backup-if-mismatch -p1 -d "$CTX" < "$HERE/lean_timeout_killpg.patch"

( cd "$CTX" && sha256sum nemo_skills_sandbox.def main.py requirements/sandbox.lock start-with-nginx.sh nginx.conf.template \
    nginx-worker-proxy.conf.template block_network.c procself_exe.c ) > "$WORK/inputs.sha256"
cat "$WORK/inputs.sha256"

if [ "${DRY:-0}" = "1" ]; then
    echo "DRY=1 — 빌드 디렉토리 $CTX 만 만들었다"
    exit 0
fi

export APPTAINER_CACHEDIR=$WORK/cache APPTAINER_TMPDIR=$WORK/tmp
export APPTAINER_IGNORE_FAKEROOT_COMMAND=1   # 호스트 fakeroot 명령은 이미지 glibc 와 안 맞는다 (E2E_SANDBOX.md §5)
start=$(date +%s)
( cd "$CTX" && apptainer build --fakeroot --force "$OUT.partial" nemo_skills_sandbox.def )
mv "$OUT.partial" "$OUT"

python3 -I - "$OUT" "$WORK/inputs.sha256" "$WANT_COMMIT" "$(( $(date +%s) - start ))" "$(apptainer --version)" <<'EOF'
import hashlib, json, os, sys, time
out, inputs, commit, secs, apv = sys.argv[1:6]
h = hashlib.sha256()
with open(out, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
        h.update(chunk)
manifest = {
    "sif": out, "sif_bytes": os.path.getsize(out), "sif_sha256": h.hexdigest(),
    "nemo_skills_commit": commit, "base_image": "tiangolo/uwsgi-nginx-flask:python3.10",
    "built": time.strftime("%Y-%m-%d %H:%M:%S"), "build_seconds": int(secs), "apptainer": apv,
    "inputs_sha256": dict(reversed(l.split(None, 1)) for l in open(inputs).read().strip().split("\n")),
}
json.dump(manifest, open(out + ".manifest.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: manifest[k] for k in ("sif", "sif_bytes", "build_seconds")}))
EOF
echo "BUILD DONE: $OUT"
