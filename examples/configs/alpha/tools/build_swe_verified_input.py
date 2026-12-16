#!/usr/bin/env python3
"""SWE-bench Verified 500 행을 Gym `swe_agents` 입력 (jsonl) 으로 만든다 — 컴퓨팅 노드의 Apptainer 경로로 재는 용도 (RL_PLAN 결정 121).

Gym 의 평가 설정 (`swe_agents/configs/swebench_openhands.yaml`) 이 가리키는 과제 파일
`swebench_verified_for_sweagent_and_openhands.jsonl` 은 NVIDIA 내부 저장소에만 있다. 같은 스키마의 행이 Gym 에 하나 실려 있으므로
(`swe_agents/data/example.jsonl`, `astropy__astropy-12907`) 공개 HF `princeton-nlp/SWE-bench_Verified` 에서 같은 모양으로 만들고,
그 한 행이 예시와 같은지로 스키마를 검산한다 (메타데이터 · `instance_dict` 문자열 · 최상위 열 — 샘플링 인자는 뺀다).

샘플링 인자 (`model` · `temperature` · `top_p`) 는 Ultra `swe.jsonl` 과 같이 둔다 — alpha 모델 서버 설정의 `sampling_overrides` 가 덮어쓴다.
`agent_ref` 는 예시와 같은 `swe_agents_val` 이다 (실행기 `runs/eval_swe_student.sh` 가 train · val 두 인스턴스를 같은 값으로 띄운다).

사용 (parquet 는 내려받은 데이터라 스크립트와 다른 디렉토리에 두고 `-I` 로 돌린다):
  $NRL_ROOT/venv-driver/bin/python -I build_swe_verified_input.py --parquet <test-*.parquet> --example <Gym>/…/data/example.jsonl --out <out.jsonl>
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys

DATASET = "princeton-nlp/SWE-bench_Verified"
SPLIT = "test"
# 예시 행의 `instance_dict` 키 순서 (문자열 비교로 검산하므로 순서까지 맞춘다)
INSTANCE_KEYS = [
    "instance_id", "base_commit", "dataset_name", "split", "problem_statement", "golden_patch", "repo", "patch",
    "test_patch", "hints_text", "created_at", "version", "FAIL_TO_PASS", "PASS_TO_PASS", "environment_setup_commit",
    "difficulty",
]
HF_COLUMNS = [
    "repo", "instance_id", "base_commit", "patch", "test_patch", "problem_statement", "hints_text", "created_at",
    "version", "FAIL_TO_PASS", "PASS_TO_PASS", "environment_setup_commit", "difficulty",
]


def make_row(h: dict) -> dict:
    inst = dict(h, dataset_name=DATASET, split=SPLIT, golden_patch=h["patch"])
    inst = {k: inst[k] for k in INSTANCE_KEYS}
    meta = {
        "instance_id": h["instance_id"],
        "base_commit": h["base_commit"],
        "dataset_name": DATASET,
        "split": SPLIT,
        "problem_statement": h["problem_statement"],
        "golden_patch": h["patch"],
        "instance_dict": json.dumps(inst),
    }
    row = {
        "responses_create_params": {"input": [], "metadata": meta, "model": "default", "temperature": 1.0, "top_p": 1.0},
        "agent_ref": {"type": "responses_api_agents", "name": "swe_agents_val"},
    }
    row.update({k: h[k] for k in HF_COLUMNS})
    return row


def check_against_example(rows: list[dict], example_path: str) -> list[str]:
    problems = []
    ex = [json.loads(line) for line in open(example_path) if line.strip()]
    if not ex:
        return ["예시 파일이 비었다"]
    by_id = {r["instance_id"]: r for r in rows}
    for e in ex:
        mine = by_id.get(e["instance_id"])
        if mine is None:
            problems.append(f"예시 행 {e['instance_id']} 가 HF 에 없다")
            continue
        if list(e.keys()) != list(mine.keys()):
            problems.append(f"최상위 키 순서가 다르다: {list(e.keys())} vs {list(mine.keys())}")
        for k in e:
            if k == "responses_create_params":
                continue
            if e[k] != mine.get(k):
                problems.append(f"최상위 `{k}` 가 예시와 다르다")
        em, mm = e["responses_create_params"]["metadata"], mine["responses_create_params"]["metadata"]
        if list(em.keys()) != list(mm.keys()):
            problems.append(f"metadata 키 순서가 다르다: {list(em.keys())} vs {list(mm.keys())}")
        for k in em:
            if em[k] != mm.get(k):
                problems.append(f"metadata `{k}` 가 예시와 다르다 (문자열 비교)")
        if e["responses_create_params"].get("input") != mine["responses_create_params"]["input"]:
            problems.append("`input` 이 예시와 다르다")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--example", required=True, help="Gym swe_agents/data/example.jsonl (스키마 검산)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-rows", type=int, default=500)
    args = ap.parse_args()

    import pyarrow.parquet as pq

    table = pq.read_table(args.parquet)
    if table.column_names != HF_COLUMNS:
        print(f"ERROR: 열이 다르다: {table.column_names}", file=sys.stderr)
        return 2
    hf = table.to_pylist()
    problems = []
    if len(hf) != args.expect_rows:
        problems.append(f"행 수 {len(hf)} != {args.expect_rows}")
    ids = [h["instance_id"] for h in hf]
    if len(set(ids)) != len(ids):
        problems.append("instance_id 중복")
    for h in hf:
        iid = h["instance_id"]
        if iid != iid.lower():
            problems.append(f"대문자가 든 instance_id (이미지 이름은 소문자여야 한다): {iid}")
        if iid.count("__") != 1:
            problems.append(f"`__` 가 하나가 아닌 instance_id: {iid}")
        for k in HF_COLUMNS:
            if not isinstance(h[k], str):
                problems.append(f"{iid}: `{k}` 가 문자열이 아니다 ({type(h[k]).__name__})")
        for k in ("patch", "test_patch", "problem_statement", "base_commit", "FAIL_TO_PASS", "PASS_TO_PASS"):
            if not h[k]:
                problems.append(f"{iid}: `{k}` 가 비었다")
        for k in ("FAIL_TO_PASS", "PASS_TO_PASS"):
            try:
                if not isinstance(json.loads(h[k]), list):
                    problems.append(f"{iid}: `{k}` 가 JSON 목록이 아니다")
            except ValueError:
                problems.append(f"{iid}: `{k}` 가 JSON 이 아니다")
    rows = [make_row(h) for h in sorted(hf, key=lambda x: x["instance_id"])]
    for r in rows:
        back = json.loads(r["responses_create_params"]["metadata"]["instance_dict"])
        if back["patch"] != r["patch"] or back["golden_patch"] != r["patch"] or back["test_patch"] != r["test_patch"]:
            problems.append(f"{r['instance_id']}: instance_dict 왕복이 어긋난다")
    problems += check_against_example(rows, args.example)
    if problems:
        for p in problems[:40]:
            print("ERROR:", p, file=sys.stderr)
        print(f"ERROR: 문제 {len(problems)} 건 — 쓰지 않는다", file=sys.stderr)
        return 2
    if os.path.exists(args.out):
        print(f"ERROR: 이미 있다: {args.out}", file=sys.stderr)
        return 2
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, args.out)
    sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    repos = collections.Counter(r["repo"] for r in rows)
    print(f"행 {len(rows)} · 예시 대조 통과 · sha256 {sha[:16]} · {args.out}")
    print("repo 분포:", dict(repos.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
