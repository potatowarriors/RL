"""MOPD2 블렌드 (RL_PLAN.md 결정 115) — CPU, 결정론적.

학생 = MOPD1 학생 (mopd1/hf/hf_step_00120). 고유 teacher 넷:
  general    teacher_general/hf/hf_step_00640        IF · 형식 · 안전 · GenRM (1 차 teacher 를 다시 쓴다)
  mixed      teacher_mixed/hf_s2/hf_step_00090       calendar · 구조화 출력 v4 · IPI (결정 114 — terminal 행은 넣지 않는다)
  workplace  teacher_workplace/hf/hf_step_00114      workplace_assistant
  self       mopd1/hf/hf_step_00120 (학생 자신)      STEM · 코드 · 수학 · 도구 단일 스텝 — 시작점에 묶는 몫 (Ultra 공개 MOPD 의 `_teachers.general`)

몫은 학습 행 수로 정한다 (합 --n-train 61,440 = 512 × 120 step):
  general 18,432 (30%) · calendar 6,144 (10%) · so_v4 7,987 (13%) · ipi 전부 · workplace 전부 · stem 9,216 (15%) · code 6,144 (10%) · math 6,144 (10%)
  · tool 나머지 (약 8% — "전부" 몫이 필터로 줄면 여기서 채운다).
몫 안은 원천의 agent 별 고유 행 수에 비례해 층화 추출하고 반복하지 않는다 (모자라면 실패).

- 1 차 도메인 (general · stem · code · math · tool) 은 MOPD1 블렌드 (mopd1_v1 학습 + 검증) 가 쓰지 않은 행에서만 뽑는다.
- teacher 검증셋 (1 차 teacher 넷 · teacher_mixed_v1_val · workplace validation) 과 겹치는 과제는 뺀다. 중복은 agent + 입력 메시지 + 도구 정의의 해시.
- 프롬프트 길이 상한 · 벤치 대조 · `_ng_` 키 제거 · teacher 배정 규칙은 build_mopd1_blend.py 와 같다 (같은 함수를 쓴다).
- 검증 파일 (--n-val, 학습에는 쓰이지 않는다 — MOPD 레시피는 val_period −1): 행 수가 정해진 몫은 같은 풀에서 학습 행과 겹치지 않게 떼고,
  "전부" 몫 (ipi · workplace) 은 그 풀의 기존 검증 파일에서 가져온다.
- 출력: <out> · <out>_val.jsonl · <out>.routing.yaml (레시피 `teacher_model_by_agent_name` 과 같아야 한다) · <out>.stats.json.

  $NRL_ROOT/clean_run.sh $NRL_ROOT/venv-driver/bin/python -I examples/configs/alpha/tools/build_mopd2_blend.py \
      --out <dir>/mopd2_v1.jsonl [--n-train 61440] [--n-val 256] [--seed 20261214] [--procs 32] </dev/null
"""

import argparse
import collections
import json
import os
import random
import sys

import orjson

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_general_blend as G  # noqa: E402  task_key · contaminated · last_user_text
import build_mopd1_blend as B1  # noqa: E402  load_bench · bench_index · VAL_FILES (1 차 teacher 검증셋)
import measure_blend_prompt_lengths as M  # noqa: E402  렌더·토큰 수 계산을 같은 코드로 한다

TB = f"{G.AB}/teacher_blends"
NRL_RESULTS = "/home/work/vidsearch/repos/project_s/NeMo-RL/results/alpha"
TEACHERS = {
    "general": f"{NRL_RESULTS}/teacher_general/hf/hf_step_00640",
    "mixed": f"{NRL_RESULTS}/teacher_mixed/hf_s2/hf_step_00090",
    "workplace": f"{NRL_RESULTS}/teacher_workplace/hf/hf_step_00114",
    "self": f"{NRL_RESULTS}/mopd1/hf/hf_step_00120",
}
MIXED = f"{TB}/teacher_mixed_nopymath_v1.jsonl"
MIXED_VAL = f"{TB}/teacher_mixed_v1_val.jsonl"
WORKPLACE = f"{G.RL}/Nemotron-RL-agent-workplace_assistant/train.jsonl"
WORKPLACE_VAL = f"{G.RL}/Nemotron-RL-agent-workplace_assistant/validation.jsonl"
MOPD1 = [f"{G.AB}/mopd_blends/mopd1_v1.jsonl", f"{G.AB}/mopd_blends/mopd1_v1_val.jsonl"]

ALL = None  # 남는 행 전부
# 몫 이름: (teacher, 원천 파일, agent 필터 (None = 전부), 학습 행 수 (ALL = 전부), MOPD1 이 쓴 행 제외, "전부" 몫의 검증 원천)
SHARES = {
    "general": ("general", [f"{TB}/teacher_general_v1.jsonl"], None, 18432, True, None),
    "calendar": ("mixed", [MIXED], {"calendar_simple_agent"}, 6144, False, None),
    "so_v4": ("mixed", [MIXED], {"structured_outputs_v4_simple_agent"}, 7987, False, None),
    "ipi": ("mixed", [MIXED], {"indirect_prompt_injection_simple_agent"}, ALL, False, MIXED_VAL),
    "workplace": ("workplace", [WORKPLACE], None, ALL, False, WORKPLACE_VAL),
    "stem": ("self", [f"{TB}/teacher_stem_v2.jsonl"], None, 9216, True, None),
    "code": ("self", [f"{TB}/teacher_codemath_code_all_v1.jsonl"], None, 6144, True, None),
    "math": ("self", [f"{TB}/teacher_codemath_math_all_v1.jsonl"], None, 6144, True, None),
    "tool": ("self", [f"{TB}/teacher_tool_v1.jsonl"], None, "fill", True, None),
}
VAL_FILES = B1.VAL_FILES + [MIXED_VAL, WORKPLACE_VAL]

# SWE teacher 변형 (사용자 2026-12-14 "swe teacher를 포함시켜", --swe-rows): 다섯째 teacher = SWE E2E teacher `teacher_swe_e2e` s8 step 52.
# Ultra 공개 MOPD 처럼 SWE 피벗 단일 스텝 행을 SWE teacher 에게 보낸다 (mopd.yaml:816). 도구 몫 (fill) 에서 swe_pivot agent 를 떼어 따로 센다 —
# 다른 몫의 행 수는 v1 과 같고, 도구 몫 + SWE 몫의 합이 v1 의 도구 몫과 같다.
SWE_AGENT = "swe_pivot_single_step_tool_use_with_argument_comparison_agent"
TOOL_REST = {"single_step_tool_use_with_argument_comparison_agent", "toolcall_schema_single_step_tool_use_with_argument_comparison_agent"}
TEACHERS_SWE = dict(TEACHERS, swe=f"{NRL_RESULTS}/teacher_swe_e2e/hf_s8/hf_step_00052")
SWE_ALL = -1  # --swe-rows -1 = MOPD1 이 쓰지 않은 swe_pivot 행 전부 (검증 몫과 여유 2 행을 뺀 수)


def shares_swe(n_swe):
    """SHARES 에서 도구 몫을 둘로 나눈 표 — "swe" 를 "tool" 바로 앞에 둬 그 앞 몫들의 추출 (rng 순서) 이 v1 과 같게 한다."""
    out = {}
    for name, spec in SHARES.items():
        if name == "tool":
            out["swe"] = ("swe", spec[1], {SWE_AGENT}, n_swe, True, None)
            out["tool"] = ("self", spec[1], TOOL_REST, "fill", True, None)
        else:
            out[name] = spec
    return out


def keys_of(files):
    out = set()
    for f in files:
        with open(f, "rb") as fh:
            for line in fh:
                r = orjson.loads(line)
                out.add(G.task_key(r["agent_ref"]["name"], r))
    return out


def stratified(name, pool, want, rng):
    """agent 별 고유 행 수에 비례해 want 행을 고른다 (build_mopd1_blend 와 같은 최대 잔여 배분). 반환: (행 목록, agent 별 수)."""
    avail = {ag: len(rows) for ag, rows in pool.items() if rows}
    total = sum(avail.values())
    if total < want:
        raise SystemExit(f"share {name}: need {want}, pool has {total}")
    base = {ag: int(want * c / total) for ag, c in avail.items()}
    rest = want - sum(base.values())
    for ag in sorted(avail, key=lambda x: (-avail[x], x))[:rest]:
        base[ag] += 1
    picked = []
    for ag, cnt in sorted(base.items()):
        keys = sorted(pool[ag])
        rng.shuffle(keys)
        picked += [(k, pool[ag][k]) for k in keys[:cnt]]
    rng.shuffle(picked)
    return picked, base


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=61440)
    ap.add_argument("--n-val", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--prompt-cap", type=int, default=32768)
    ap.add_argument("--tokenizer", default=G.SFT_HF)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--swe-rows", type=int, default=0, help="0 = v1 (teacher 넷). N > 0 = swe_pivot N 행을 SWE teacher 에게 (teacher 다섯). -1 = 남는 swe_pivot 행 전부")
    a = ap.parse_args()
    SHARES, TEACHERS = (shares_swe(a.swe_rows), TEACHERS_SWE) if a.swe_rows else (globals()["SHARES"], globals()["TEACHERS"])  # noqa: N806
    rng = random.Random(a.seed)
    st = collections.defaultdict(collections.Counter)

    val_keys = keys_of(VAL_FILES)
    mopd1_keys = keys_of(MOPD1)
    bench = B1.load_bench()
    index = B1.bench_index(bench)

    # 1) 원천 → 몫별 agent 풀 (agent 필터 · 검증셋 · MOPD1 사용 행 · 중복 · 벤치 제거)
    seen, pools, agent_teacher = set(), {}, {}
    for share, (teacher, files, agents, _, skip_mopd1, _) in SHARES.items():
        pool = collections.defaultdict(dict)
        for f in files:
            with open(f, "rb") as fh:
                for line in fh:
                    r = orjson.loads(line)
                    ag = r["agent_ref"]["name"]
                    if agents is not None and ag not in agents:
                        continue
                    st[share]["source_rows"] += 1
                    k = G.task_key(ag, r)
                    if k in val_keys:
                        st[share]["dropped_teacher_val"] += 1
                        continue
                    if skip_mopd1 and k in mopd1_keys:
                        st[share]["dropped_used_by_mopd1"] += 1
                        continue
                    if k in seen:
                        st[share]["dropped_duplicate"] += 1
                        continue
                    b = G.contaminated(G.last_user_text(r), bench, index)
                    if b:
                        st[share][f"dropped_bench_{b}"] += 1
                        continue
                    seen.add(k)
                    for key in [x for x in r if x.startswith("_ng_")]:
                        del r[key]
                    prev = agent_teacher.setdefault(ag, teacher)
                    if prev != teacher:
                        raise SystemExit(f"agent {ag} appears under teachers {prev} and {teacher} — OPD routes by agent name")
                    pool[ag][k] = r
        pools[share] = pool

    # 2) 프롬프트 길이 상한 (렌더 토큰)
    items = [(s, ag, k, orjson.dumps(r).decode()) for s, p in pools.items() for ag, rows in p.items() for k, r in rows.items()]
    from multiprocessing import Pool
    with Pool(a.procs, initializer=M._init, initargs=(a.tokenizer,)) as mp:
        res = mp.map(M._one, [line for *_, line in items], chunksize=64)
    plen = {}
    for (s, ag, k, _), (_, n, failed) in zip(items, res):
        if failed:
            st[s]["prompt_template_fail"] += 1
        if n > a.prompt_cap:
            st[s][f"dropped_prompt_over_{a.prompt_cap}"] += 1
            del pools[s][ag][k]
        else:
            plen[k] = n
    del items, res

    # 3) 몫별 행 수 — "전부" 몫을 먼저 세고 나머지를 fill 몫에 준다
    counts = {}
    for share, (_, _, _, n, _, _) in SHARES.items():
        avail = sum(len(rows) for rows in pools[share].values())
        st[share]["pool_after_filters"] = avail
        if n is ALL:
            counts[share] = avail
        elif n == SWE_ALL:  # 같은 풀에서 검증 행도 뽑는다 — 검증 몫 (비례) 과 여유 2 행을 남긴다
            counts[share] = avail - int(a.n_val * avail / a.n_train) - 2
        elif n != "fill":
            counts[share] = n
    fill = [s for s, v in SHARES.items() if v[3] == "fill"]
    if len(fill) != 1:
        raise SystemExit("exactly one fill share is required")
    counts[fill[0]] = a.n_train - sum(counts.values())
    if counts[fill[0]] <= 0:
        raise SystemExit(f"fill share {fill[0]} got {counts[fill[0]]} rows")

    # 4) 층화 추출 — 검증 몫은 학습 행 수에 비례, 행 수가 정해진 몫은 같은 풀에서 함께 뽑아 나눈다
    val_quota = {s: int(a.n_val * c / a.n_train) for s, c in counts.items()}
    rest = a.n_val - sum(val_quota.values())
    for s in sorted(counts, key=lambda x: (-counts[x], x))[:rest]:
        val_quota[s] += 1
    train, val = [], []
    for share, (teacher, _, agents, n, _, val_src) in SHARES.items():
        if n is ALL:
            picked, base = stratified(share, pools[share], counts[share], rng)
            train += [r for _, r in picked]
            cand = {}
            with open(val_src, "rb") as fh:
                for line in fh:
                    r = orjson.loads(line)
                    ag = r["agent_ref"]["name"]
                    if ag in agent_teacher and agent_teacher[ag] == teacher and (agents is None or ag in agents):
                        k = G.task_key(ag, r)
                        if k not in seen:
                            for key in [x for x in r if x.startswith("_ng_")]:
                                del r[key]
                            cand[k] = r
            vkeys = sorted(cand)
            rng.shuffle(vkeys)
            if len(vkeys) < val_quota[share]:
                raise SystemExit(f"share {share}: validation source has {len(vkeys)} rows, need {val_quota[share]}")
            val += [cand[k] for k in vkeys[: val_quota[share]]]
        else:
            picked, base = stratified(share, pools[share], counts[share] + val_quota[share], rng)
            val += [r for _, r in picked[: val_quota[share]]]
            train += [r for _, r in picked[val_quota[share]:]]
            picked = picked[val_quota[share]:]
        for ag, cnt in sorted(base.items()):
            st[share][f"agent_{ag}"] = cnt
        st[share]["train_rows"] = counts[share]
        st[share]["val_rows"] = val_quota[share]
        st[share]["max_prompt_tokens"] = max((plen[k] for k, _ in picked), default=0)
    rng.shuffle(train)
    rng.shuffle(val)
    if len(train) != a.n_train or len(val) != a.n_val:
        raise SystemExit(f"row count mismatch: train {len(train)} val {len(val)}")
    # 자체 점검: 과제 중복 0 · 학습/검증 겹침 0 · teacher 검증셋 겹침 0 · 1 차 도메인 행은 MOPD1 이 쓴 행이 아님
    tk = [G.task_key(r["agent_ref"]["name"], r) for r in train]
    vk = [G.task_key(r["agent_ref"]["name"], r) for r in val]
    first_round = {ag for s, v in SHARES.items() if v[4] for ag in pools[s]}
    reused = sum(1 for r, k in zip(train, tk) if r["agent_ref"]["name"] in first_round and k in mopd1_keys)
    if len(set(tk)) != len(tk) or len(set(vk)) != len(vk) or set(tk) & set(vk) or set(tk) & val_keys or reused:
        raise SystemExit(f"self-check failed: dup train {len(tk) - len(set(tk))} · dup val {len(vk) - len(set(vk))} · train∩val {len(set(tk) & set(vk))} "
                         f"· train∩teacher-val {len(set(tk) & val_keys)} · MOPD1-used rows {reused}")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        for r in train:
            f.write(orjson.dumps(r) + b"\n")
    with open(a.out.replace(".jsonl", "_val.jsonl"), "wb") as f:
        for r in val:
            f.write(orjson.dumps(r) + b"\n")
    used = collections.Counter(r["agent_ref"]["name"] for r in train + val)
    routing = {ag: TEACHERS[agent_teacher[ag]] for ag in sorted(used)}
    with open(a.out.replace(".jsonl", ".routing.yaml"), "w") as f:
        f.write("# OPD teacher_model_by_agent_name — build_mopd2_blend.py 가 블렌드의 agent 전수로 만든다\n")
        for ag, path in routing.items():
            f.write(f"{ag}: {path}\n")
    by_teacher = collections.Counter(agent_teacher[r["agent_ref"]["name"]] for r in train)
    out = {
        "args": vars(a), "train_rows": len(train), "val_rows": len(val), "teachers": TEACHERS,
        "by_teacher": dict(by_teacher), "share_rows": counts,
        "share_pct": {s: round(100 * c / a.n_train, 2) for s, c in counts.items()},
        "by_agent_train": dict(collections.Counter(r["agent_ref"]["name"] for r in train).most_common()),
        "by_agent_val": dict(collections.Counter(r["agent_ref"]["name"] for r in val).most_common()),
        "routing": routing, "per_share": {s: dict(sorted(c.items())) for s, c in st.items()},
        "excluded": {"teacher_val_files": VAL_FILES, "mopd1_files": MOPD1},
    }
    with open(a.out.replace(".jsonl", ".stats.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("train_rows", "val_rows", "by_teacher", "share_rows", "share_pct")}, ensure_ascii=False))
    for s, c in out["per_share"].items():
        print(s, {k: v for k, v in c.items() if not k.startswith("agent_")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
