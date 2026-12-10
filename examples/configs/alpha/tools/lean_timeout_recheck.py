"""Lean 롤아웃의 시도 중 모델의 답으로 설명되지 않는 결과 (timeout · error …) 로 끝난 것을 동시 1 로 다시 컴파일한다.

Gym `math_formal_lean` 은 30 초 안에 끝나지 않은 컴파일을 오답 (보상 0) 으로 본다. 동시 컴파일이 몰리면 맞는 증명도 30 초를 넘긴다
(현 노드 sandbox 실측 2026-12-10: 풀의 실제 증명 동시 48 은 전부 30 초 안, 동시 64 는 192 건 중 2 건 초과). 그런 시도가 섞이면
통과율이 모델 탓이 아닌 이유로 낮게 나온다. 이 스크립트는 그 시도만 골라 **부하 없이** 다시 컴파일해 둘을 가른다.

  cd / && $GYM/resources_servers/math_formal_lean/.venv/bin/python -I <이 파일> --gym $GYM \
      --rollouts <rollouts_lean.jsonl> --input <input/lean.jsonl> --out <lean_recheck_lean.json>

- 증명 조립 · 판정은 채점기의 함수 (`build_lean4_proof` · `determine_proof_status` · `Lean4SandboxClient`) 와 채점기 설정 기본값을 그대로 쓴다.
- 조립이 채점기와 같은지의 대조 두 가지: ① 마지막 시도는 기록의 `predicted_proof` 와 문자열이 같아야 한다 ② 모델 탓으로 끝난 시도
  (completed · failed · has_sorry) 를 `--selfcheck` 건 다시 컴파일해 같은 판정이 나와야 한다. 어긋나면 1 로 끝난다.
- 다시 컴파일해도 timeout 이면 그 증명이 실제로 30 초를 넘는 것이다 (채점 규칙상 오답). completed 로 바뀌면 부하 탓이다 →
  그 롤아웃이 보상 0 으로 끝났으면 `flips` 에 적는다 (`mixed_pool_profile.py analyze` 가 보정값을 같이 낸다).
- 한계: 시간 초과 뒤의 교정 턴은 컴파일 오류 대신 시간 초과 문구를 받고 생성됐다 — 그 턴의 답은 다시 만들지 않는다.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import random
import sys
import time

MODEL_STATUS = ("completed", "failed", "has_sorry", "empty_generation")  # mixed_pool_profile.py LEAN_MODEL_STATUS 와 같다


def prompt_key(messages):  # mixed_pool_profile.py 와 같은 정의
    def text(c):
        return c if isinstance(c, str) else "".join((p.get("text") or "") for p in c or [] if isinstance(p, dict))

    parts = [("system" if m.get("role") == "developer" else m.get("role"), text(m.get("content")))
             for m in messages if isinstance(m, dict) and m.get("role") in ("system", "developer", "user")]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gym", required=True, help="Gym 체크아웃 — 채점기 모듈을 여기서 읽는다")
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--input", required=True, help="측정 입력 행 (header · formal_statement 의 출처, 줄 번호 = 과제 번호)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="main1")
    ap.add_argument("--port", type=int, default=6000)
    ap.add_argument("--selfcheck", type=int, default=16, help="모델 탓으로 끝난 시도 중 다시 컴파일해 볼 수 (조립 대조)")
    ap.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args()

    sys.path.insert(0, args.gym)
    from resources_servers.math_formal_lean.app import (  # noqa: PLC0415
        MathFormalLeanResourcesServerConfig,
        ProofBuildConfig,
        build_lean4_proof,
        determine_proof_status,
    )
    from resources_servers.math_formal_lean.sandbox_client import Lean4SandboxClient  # noqa: PLC0415

    fields = MathFormalLeanResourcesServerConfig.model_fields
    conf = {k: fields[k].default for k in ("compilation_timeout", "max_output_characters", "extract_code_mode", "restate_formal_statement", "strip_theorem_from_proof")}
    build_cfg = ProofBuildConfig(extract_code_mode=conf["extract_code_mode"], restate_formal_statement=conf["restate_formal_statement"],
                                 strip_theorem_from_proof=conf["strip_theorem_from_proof"])
    client = Lean4SandboxClient(host=args.host, port=args.port, max_output_characters=conf["max_output_characters"])

    inp = [json.loads(line) for line in open(args.input) if line.strip()]
    rows = [json.loads(line) for line in open(args.rollouts) if line.strip()]
    suspect, normal, mismatch_build = [], [], 0
    for r in rows:
        t = r["_ng_task_index"]
        src = inp[t]
        if prompt_key(src["responses_create_params"]["input"]) != prompt_key(r["responses_create_params"]["input"]):
            sys.exit(f"ERROR: 과제 번호 {t} 의 입력 행이 롤아웃의 프롬프트와 다르다")
        atts = r.get("all_attempts") or []
        for i, a in enumerate(atts):
            st = a.get("proof_status")
            if st == "empty_generation":
                continue
            proof = build_lean4_proof(generation=a.get("generation") or "", data_point={"header": src["header"], "formal_statement": src["formal_statement"]}, config=build_cfg)
            if i == len(atts) - 1 and r.get("predicted_proof") is not None and proof != r["predicted_proof"]:
                mismatch_build += 1
            item = {"task": t, "rollout": r["_ng_rollout_index"], "turn": a.get("turn_index"), "status": st, "proof": proof, "reward": r.get("reward")}
            (normal if st in MODEL_STATUS else suspect).append(item)
    if mismatch_build:
        sys.exit(f"ERROR: 다시 조립한 증명이 기록의 predicted_proof 와 다른 롤아웃 {mismatch_build} — 조립이 채점기와 다르다")

    # 실행기의 시간 상한 (RECHECK_TIMEOUT) 과 견줄 어림 — 시도 하나는 길어야 채점 한도 + 통신 여유 (35 초) 다
    print(f"재확인 대상 {len(suspect)} 건 (모델 답으로 설명되지 않는 결과) + 자기 점검 {min(len(normal), args.selfcheck)} 건 — 동시 1, 최대 약 {(len(suspect) + min(len(normal), args.selfcheck)) * 35} 초", flush=True)

    async def compile_one(item):
        t0 = time.time()
        out = await client.execute_lean4(code=item["proof"], timeout=conf["compilation_timeout"])
        return determine_proof_status(out), round(time.time() - t0, 2)

    async def run():
        random.Random(args.seed).shuffle(normal)
        sc = {"n": 0, "mismatch": 0, "detail": []}
        for item in normal[: args.selfcheck]:  # 동시 1
            st, sec = await compile_one(item)
            sc["n"] += 1
            if st != item["status"]:
                sc["mismatch"] += 1
                sc["detail"].append({"task": item["task"], "rollout": item["rollout"], "turn": item["turn"], "recorded": item["status"], "recheck": st, "seconds": sec})
        by = collections.defaultdict(collections.Counter)
        secs, flips, affected = [], {}, set()
        for item in suspect:  # 동시 1
            st, sec = await compile_one(item)
            by[str(item["status"])][st] += 1
            secs.append(sec)
            key = (item["task"], item["rollout"])
            affected.add(key)
            if st == "completed" and not (item["reward"] and float(item["reward"]) >= 1.0):
                flips.setdefault(key, {"task": item["task"], "rollout": item["rollout"], "turn": item["turn"], "seconds": sec})
        await client.close()
        return sc, by, secs, flips, affected

    sc, by, secs, flips, affected = asyncio.run(run())
    out = {"rollouts": len(rows), "attempts_rechecked": len(suspect), "by_status": {k: dict(v) for k, v in by.items()},
           "rollouts_affected": len(affected), "rollouts_flipped_to_pass": len(flips), "flips": list(flips.values()),
           "recheck_seconds_max": max(secs) if secs else None, "selfcheck": sc, "grader_config": conf, "concurrency": 1,
           "sandbox": f"{args.host}:{args.port}"}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "flips"}, ensure_ascii=False))
    if sc["mismatch"]:
        sys.exit(f"ERROR: 조립 대조 {sc['mismatch']}/{sc['n']} 건이 기록과 다른 판정 — 재확인 결과를 쓰지 않는다")
    if not sc["n"] and normal:
        sys.exit("ERROR: 조립 대조를 하나도 하지 못했다")


if __name__ == "__main__":
    main()
