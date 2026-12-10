"""python 도구 수학 풀의 정답이 채점 라이브러리 (math-verify) 로 자기 자신과 같다고 나오는지 본다 — judge 없이 풀 수 있는 행의 상한.

Gym `math_with_judge` 는 `should_use_judge: false` 면 math-verify 결과만으로 보상을 준다. 정답 문자열을 그대로 써도
보상 0 이 나오는 행은 judge 없이는 어떤 답으로도 보상을 받을 수 없다 (2026-10-10 Science-v1 `output_regex` 사고와 같은 종류).

  cd $GYM && resources_servers/math_with_judge/.venv/bin/python <이 파일> --pools-dir $NRL_ROOT/p0_measure/mixed/pools

채점기와 같은 함수 (`_run_math_verify`) · 같은 추출 설정을 쓴다. 채점기처럼 행마다 별도 프로세스에서 10 초 제한으로 돈다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor


def prompt_key(messages):  # mixed_pool_profile.py 와 같은 정의
    def text(c):
        return c if isinstance(c, str) else "".join((p.get("text") or "") for p in c or [] if isinstance(p, dict))

    parts = [("system" if m.get("role") == "developer" else m.get("role"), text(m.get("content")))
             for m in messages if isinstance(m, dict) and m.get("role") in ("system", "developer", "user")]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def _work(item):
    key, gold = item
    from resources_servers.math_with_judge.app import LibraryJudgeMathResourcesServer, _run_math_verify_in_subprocess

    stripped = LibraryJudgeMathResourcesServer._strip_math_delimiters(gold)
    recv, send = mp.Pipe(duplex=False)
    proc = mp.Process(target=_run_math_verify_in_subprocess, args=(gold, "\\boxed{" + stripped + "}", send))
    proc.start()
    send.close()
    reward, status = 0.0, "ok"
    if recv.poll(10.0):
        try:
            reward = recv.recv()[0]
        except EOFError:
            status = "crashed"
    else:
        status = "timeout"
        proc.kill()
    proc.join()
    return key, float(reward), status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools-dir", required=True)
    ap.add_argument("--pools", nargs="+", default=["pymath", "pymath_v2"])
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    sys.path.insert(0, os.getcwd())
    out = {}
    # 워커 프로세스 (단일 스레드 · 비데몬) 가 행마다 채점 프로세스를 띄우고 10 초를 기다린다 — 채점기와 같은 구조
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
        for name in a.pools:
            rows = [json.loads(line) for line in open(os.path.join(a.pools_dir, f"{name}.jsonl"))]
            items = [(prompt_key(r["responses_create_params"]["input"]), r["expected_answer"]) for r in rows]
            res = list(pool.map(_work, items, chunksize=4))
            ok = [k for k, rew, _ in res if rew >= 1.0]
            bad = [r["expected_answer"] for r, (_, rew, _) in zip(rows, res) if rew < 1.0]
            out[name] = {"rows": len(rows), "verified": len(ok), "status": dict(collections.Counter(st for _, _, st in res)),
                         "unverified_examples": bad[:40], "verified_keys": ok}
            print(f"{name}: 정답이 자기 자신과 같다고 나온 행 {len(ok)}/{len(rows)} ({len(ok) / len(rows):.1%}) · 상태 {out[name]['status']}", flush=True)
    with open(os.path.join(a.pools_dir, "pymath_gold_selfcheck.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    mp.set_start_method("fork")
    main()
