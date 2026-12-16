#!/usr/bin/env python3
"""SV1 대조 실행의 입력 — 정답 패치 검증 · 음성 대조 · 재채점 (docs/GATES.md "SV1"). CPU, 파일만 쓴다. 만든 입력은 `runs/sv1_ctrl.sh <tag> <입력>` 으로 돌린다.

  make_swe_verified_controls.py golden  <기준 입력.jsonl> <out.jsonl> [--skip <tag>[,<tag>…]] [--tasks <과제 ID 파일>]
      정답 패치를 그대로 채점한다 (기대: 해결). SIF 가 있는 과제만 쓴다. --skip 은 그 실행들이 이미 채점한 과제를 뺀다 (변환이 끝나는 대로 나눠 돌릴 때).
  make_swe_verified_controls.py noop    <기준 입력.jsonl> <out.jsonl> [--skip …] [--tasks …]
      패치 자리에 아무것도 고치지 않는 패치 (새 파일 하나) 를 넣는다 (기대: 전 과제 미해결 — 통과하면 고치지 않아도 통과하는 과제이거나 채점기가 패치를 보지 않는다).
      정답 패치가 통과한 과제로 좁히지 않는다 — 전 과제를 덮는다.
  make_swe_verified_controls.py regrade <에이전트 실행 tag> <기준 입력.jsonl> <out.jsonl>
      그 실행이 낸 패치 (비어 있지 않은 `model_patch`) 를 정답 패치 자리에 넣는다 — 패치가 있는 행마다 한 행, 그 실행의 rollouts.jsonl 순서대로 (판정 도구가 순서와 패치 글로 짝을 맞춘다).
  공통: [--root <측정 디렉토리, 기본 $NRL_ROOT/p0_measure/swe>] [--sif-dir <기본 $NRL_ROOT/sif/swe>]

Gym 의 정답 패치 모드는 `instance_dict.patch` 를 채점한다 (`swe_agents/app.py`). 입력 행에는 같은 패치가 네 군데 있다 (행 · `metadata.golden_patch` · `instance_dict.patch` ·
`instance_dict.golden_patch`) — 어긋난 입력이 남지 않게 넷을 함께 바꾼다. 그 밖의 필드 (시험 목록 · 커밋 · 문제 글) 는 기준 입력 그대로다.
"""
import argparse
import json
import os
import sys

NRL = os.environ.get("NRL_ROOT", "/home/work/vidsearch/tools/nemo_rl")
NOOP_MARK = "zz_alpha_noop_marker.txt"   # 판정 도구 (`judge_swe_verified.py` NOOP_MARK) 와 같아야 한다
NOOP = (f"diff --git a/{NOOP_MARK} b/{NOOP_MARK}\nnew file mode 100644\n--- /dev/null\n+++ b/{NOOP_MARK}\n@@ -0,0 +1 @@\n+alpha negative control: this patch fixes nothing\n")
IMAGE = "swebench_sweb.eval.x86_64."


def iid_of(row):
    return row["responses_create_params"]["metadata"]["instance_id"]


def set_patch(row, patch):
    m = row["responses_create_params"]["metadata"]; d = m["instance_dict"]; as_str = isinstance(d, str); d = json.loads(d) if as_str else d
    d["patch"] = patch
    if "golden_patch" in d: d["golden_patch"] = patch
    m["instance_dict"] = json.dumps(d) if as_str else d
    if "golden_patch" in m: m["golden_patch"] = patch
    if "patch" in row: row["patch"] = patch
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("golden", "noop", "regrade"):
        p = sub.add_parser(name)
        if name == "regrade": p.add_argument("tag")
        p.add_argument("base"); p.add_argument("out"); p.add_argument("--root", default=f"{NRL}/p0_measure/swe"); p.add_argument("--sif-dir", default=f"{NRL}/sif/swe")
        if name != "regrade": p.add_argument("--skip", default=""); p.add_argument("--tasks")
    a = ap.parse_args(argv)
    assert not os.path.exists(a.out), f"이미 있다: {a.out}"
    base = {}
    for line in open(a.base):
        row = json.loads(line); assert iid_of(row) not in base, f"기준 입력에 과제가 두 번 있다: {iid_of(row)}"; base[iid_of(row)] = line
    has_sif = lambda t: os.path.exists(os.path.join(a.sif_dir, IMAGE + t.replace("__", "_1776_") + ".sif"))
    n = 0
    if a.cmd == "regrade":
        src = [json.loads(l) for l in open(f"{a.root}/{a.tag}/rollouts.jsonl")]; nosif = set()
        with open(a.out + ".tmp", "w") as w:
            for r in src:
                patch = r.get("model_patch") or ""
                if not patch.strip(): continue
                if not has_sif(iid_of(r)): nosif.add(iid_of(r))
                w.write(json.dumps(set_patch(json.loads(base[iid_of(r)]), patch if patch.endswith("\n") else patch + "\n")) + "\n"); n += 1
        assert not nosif, f"SIF 가 없는 과제 {len(nosif)} 개 (예: {sorted(nosif)[0]})"
        os.replace(a.out + ".tmp", a.out); print(json.dumps({"written": n, "source_rows": len(src), "out": a.out}, ensure_ascii=False)); return 0
    done = set()
    for tag in filter(None, a.skip.split(",")):
        done |= {iid_of(json.loads(l)) for l in open(f"{a.root}/{tag}/rollouts.jsonl")}
    only = {l.strip() for l in open(a.tasks) if l.strip()} if a.tasks else None
    if only is not None: assert only <= set(base), f"기준 입력에 없는 과제: {sorted(only - set(base))[:3]}"
    skipped = dict(no_sif=0, done=0, not_listed=0)
    with open(a.out + ".tmp", "w") as w:
        for t, line in base.items():
            if only is not None and t not in only: skipped["not_listed"] += 1; continue
            if t in done: skipped["done"] += 1; continue
            if not has_sif(t): skipped["no_sif"] += 1; continue
            w.write(line if a.cmd == "golden" else json.dumps(set_patch(json.loads(line), NOOP)) + "\n"); n += 1
    os.replace(a.out + ".tmp", a.out); print(json.dumps({"written": n, "base": len(base), "skipped": skipped, "out": a.out}, ensure_ascii=False)); return 0


if __name__ == "__main__":
    sys.exit(main())
