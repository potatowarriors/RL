"""MOPD2 스모크 블렌드 (GATES.md "MS1 · MS2 의 MOPD2 적용", RL_PLAN.md 결정 115) — CPU, 결정론적.

본 블렌드 mopd2_v1.jsonl 에서 **몫별 행 수를 정해** 뽑는다 (본 블렌드의 비율이 아니다 — 2% 몫인 workplace · IPI 가 슬롯 판정에 필요한 행 수를
못 채우기 때문이다). 몫 안에서는 agent 마다 1 행을 먼저 잡아 본 블렌드의 agent 30 개가 전부 한 번은 나오게 하고 나머지를 무작위로 채운다. teacher 배정은 본 블렌드의 routing.yaml 을 그대로 읽는다. 여기에 teacher 1장 메모리 탐침용으로 teacher_tool_v1 에서 렌더
프롬프트가 --long-min ~ --long-max 토큰인 swe_pivot 행 --n-long 개를 더한다 (본 블렌드는 32,768 상한으로 이 행들을 뺐다. 이 agent 는 학생 자신
슬롯이라 긴 행이 잡음 슬롯 기준으로 판정된다 — MOPD1 MS1 과 같은 구성).

기본 행 수 (합 190 + 긴 행 2 = 192 = 64 × 3 step):
  general 44 · calendar 20 · so_v4 20 · ipi 16 · workplace 24 · stem 20 · code 14 · math 14 · tool 18
검증 파일은 mopd2_v1_val.jsonl 의 앞 --n-val 행 (MOPD 레시피는 검증을 돌리지 않는다).

  $NRL_ROOT/clean_run.sh $NRL_ROOT/venv-driver/bin/python -I examples/configs/alpha/tools/build_mopd2_smoke_blend.py \
      --out <dir>/mopd2_smoke_v1.jsonl [--seed 20261214] </dev/null
"""

import argparse
import collections
import json
import os
import random
import sys

import orjson
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_general_blend as G  # noqa: E402
import build_mopd2_blend as B  # noqa: E402
import measure_blend_prompt_lengths as M  # noqa: E402

COUNTS = {"general": 44, "calendar": 20, "so_v4": 20, "ipi": 16, "workplace": 24, "stem": 20, "code": 14, "math": 14, "tool": 18}
LONG_AGENT = "swe_pivot_single_step_tool_use_with_argument_comparison_agent"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=f"{G.AB}/mopd_blends/mopd2_v1.jsonl")
    ap.add_argument("--n-long", type=int, default=2)
    ap.add_argument("--long-min", type=int, default=56000)
    ap.add_argument("--long-max", type=int, default=60000)
    ap.add_argument("--n-val", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261214)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    routing = yaml.safe_load(open(a.src.replace(".jsonl", ".routing.yaml")))
    path_teacher = {p: t for t, p in B.TEACHERS.items()}
    # 몫 → agent 집합: 본 블렌드 빌더의 원천 파일에서 읽는다 (같은 agent 가 두 몫에 있으면 실패)
    agent_share = {}
    for share, (_, files, agents, *_rest) in B.SHARES.items():
        for f in files:
            with open(f, "rb") as fh:
                for line in fh:
                    ag = orjson.loads(line)["agent_ref"]["name"]
                    if agents is not None and ag not in agents:
                        continue
                    if agent_share.setdefault(ag, share) != share:
                        raise SystemExit(f"agent {ag} is in shares {agent_share[ag]} and {share}")
    by_share = collections.defaultdict(list)
    with open(a.src, "rb") as fh:
        for line in fh:
            r = orjson.loads(line)
            by_share[agent_share[r["agent_ref"]["name"]]].append(r)
    if set(COUNTS) != set(B.SHARES):
        raise SystemExit(f"COUNTS keys {sorted(COUNTS)} != blend shares {sorted(B.SHARES)}")
    rows = []
    for share, k in COUNTS.items():
        pool = by_share[share]
        by_agent = collections.defaultdict(list)
        for i, r in enumerate(pool):
            by_agent[r["agent_ref"]["name"]].append(i)
        if len(pool) < k or len(by_agent) > k:
            raise SystemExit(f"share {share}: {len(pool)} rows · {len(by_agent)} agents for {k} slots")
        # 본 블렌드의 agent 전부가 스모크에 한 번은 나오게 한다 (서버 · 배정 표 전수) — agent 마다 1 행을 먼저 잡고 나머지를 무작위로 채운다
        first = [rng.choice(idx) for _, idx in sorted(by_agent.items())]
        rest = [i for i in range(len(pool)) if i not in set(first)]
        rows += [pool[i] for i in first + rng.sample(rest, k - len(first))]

    M._init(G.SFT_HF)
    long_rows, long_tokens = [], []
    with open(f"{B.TB}/teacher_tool_v1.jsonl") as fh:
        for line in fh:
            r = orjson.loads(line)
            if r["agent_ref"]["name"] != LONG_AGENT:
                continue
            _, n, failed = M._one(line)
            if a.long_min <= n <= a.long_max and not failed:
                for key in [x for x in r if x.startswith("_ng_")]:
                    del r[key]
                long_rows.append(r)
                long_tokens.append(n)
            if len(long_rows) >= a.n_long:
                break
    if len(long_rows) < a.n_long:
        raise SystemExit(f"only {len(long_rows)} long rows in [{a.long_min}, {a.long_max}]")
    if LONG_AGENT not in routing:
        raise SystemExit(f"{LONG_AGENT} is not in the blend routing — the long rows would hit strict_agent_name_match")
    rows += long_rows
    missing = sorted(set(routing) - {r["agent_ref"]["name"] for r in rows})
    if missing:
        raise SystemExit(f"agents missing from the smoke blend: {missing}")
    rng.shuffle(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        for r in rows:
            f.write(orjson.dumps(r) + b"\n")
    val = []
    with open(a.src.replace(".jsonl", "_val.jsonl")) as fh:
        for line in fh:
            val.append(line)
            if len(val) >= a.n_val:
                break
    with open(a.out.replace(".jsonl", "_val.jsonl"), "w") as f:
        f.writelines(val)
    # 스모크 블렌드의 routing = 본 블렌드 routing 그대로 (검사기가 레시피 배정 표와 대조한다 — 스모크에 없는 agent 가 있어도 같아야 한다)
    with open(a.out.replace(".jsonl", ".routing.yaml"), "w") as f:
        f.write("# mopd2_v1.routing.yaml 의 사본 — build_mopd2_smoke_blend.py\n")
        for ag, path in sorted(routing.items()):
            f.write(f"{ag}: {path}\n")
    st = {"rows": len(rows), "long_rows_prompt_tokens": long_tokens, "val_rows": len(val), "share_rows": COUNTS,
          "by_teacher": dict(collections.Counter(path_teacher[routing[r["agent_ref"]["name"]]] for r in rows)),
          "by_agent": dict(collections.Counter(r["agent_ref"]["name"] for r in rows).most_common())}
    json.dump(st, open(a.out.replace(".jsonl", ".stats.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
