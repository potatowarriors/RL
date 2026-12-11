"""미학습 풀 혼합 teacher 블렌드 (RL_PLAN.md 결정 105 · 108, RL_DATA.md §8.6) — CPU, 결정론적.

넣는 풀 (결정 108): calendar · 구조화 출력 v4 · IPI (공개 블렌드 몫 · HF 전용) · python 도구 수학 (공개 블렌드 몫 · `Math-v2` 몫).
행은 1 단계 측정 도구 (`mixed_pool_profile.py` 의 `POOLS` · `iter_pool`) 가 읽는 것과 같은 원천 · 같은 순서로 읽고, 바꾸는 것은 둘뿐이다:
  - `agent_ref` 를 `{"type": "responses_api_agents", "name": <agent>}` 로 맞춘다
  - `pool_key` = `<풀>:<원천 줄 번호>` 를 붙인다 (학습의 `rollout_groups.jsonl` 이 이 키로 행을 남긴다). 측정 전용 필드 `_mult_src` 는 뺀다
통과율로 미리 거르지 않는다 — 필터는 학습 중 동적 샘플링 (`grpo.async_grpo.drop_zero_std_groups`) 이다.
검증셋은 풀마다 떼어 학습 블렌드에서 뺀다 (calendar 는 제공된 validation 분할에서 뽑는다).

terminal 피벗 (`--terminal-rows N`, 0 이면 넣지 않는다 · 결정 105 "몫 상한과 행동 점검을 걸고 포함"):
  채점은 Gym `terminus_judge_string_only` (judge 없음), 임계는 레시피가 정한다 (`--terminal-threshold` 는 선별 기준, 기본 0.7 = 결정 62).
  프로파일은 MOPD1 학생 × 8 회 (`term_profile_v1.json` 문자열 유사도 · `rejudge/term_profile_judge_v2.json` 행 플래그와 출력 종류).
  선별: ① 제어 키 정답 제외 ② 그 임계에서 통과 1 ~ 7 회 ③ 명령 행은 정답이 빈 대기 · 앞 명령 재실행 · sleep/echo 뿐 · 최근 6 턴 반복 ·
  직전 근접 · 같은 관측 상태인 행을 뺀다 (`build_terminal_pivot_judge_blend.py` 의 4 와 같은 플래그) ④ 정답 keystrokes 가 같은 행은 하나만
  ⑤ 첫 턴 프롬프트가 `--terminal-max-prompt` 토큰을 넘는 행 제외 (학습 배치는 가장 긴 행에 맞춰 패딩된다 — 호스트 메모리).
     행의 `max_output_tokens` 는 프로파일 때의 생성 상한 `--terminal-max-output` (8,192) 로 적는다
  ⑥ 검증 과제 (`teacher_terminal_pivot_v1_val.jsonl` 의 과제) 제외 ⑦ 남은 명령 행에서 N 개를 무작위로 뽑는다
  ⑧ 완료 선언 행은 "완료 선언 출력의 들림 (양의 advantage ÷ 음의 advantage) ≤ 1.0" 을 지키는 최대 개수만 넣는다.
  쏠림 기준 (넓은 반복류의 양의 advantage 몫 ≤ 5% ∧ 들림 ≤ 1.0 ∧ 완료 선언 들림 ≤ 1.0) 을 못 넘으면 종료 1.

  $NRL_ROOT/clean_run.sh $NRL_ROOT/venv-driver/bin/python -I examples/configs/alpha/tools/build_mixed_blend.py \
      --out <dir>/teacher_mixed_v1.jsonl --profile-summary <1b 런>/summary.json [--terminal-rows 800 --tokenizer <hf ckpt>] </dev/null
출력: <out> · <out 의 _val.jsonl> · <out>.stats.json (풀별 행 수 · 1b 실측에서 옮긴 그룹 16 유지율 어림 · 한 바퀴 step 어림 · terminal 선별 깔때기와 쏠림).
"""

import argparse
import collections
import importlib.util
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
RL = "/home/work/Datasets/LL_datasets/posttraining/RL"
CAL_VAL = f"{RL}/Nemotron-RL-Instruction-Following-Calendar-v2/validation.jsonl"
TERM_SOURCE = f"{RL}/Nemotron-RL-Agentic-Terminal-Pivot-v1/atcb_terminal_pivot_release_final_v2.jsonl"
TERM_VAL_TASKS_FROM = f"{RL}/alpha_blends/teacher_blends/teacher_terminal_pivot_v1_val.jsonl"
TERM_DIR = "/home/work/vidsearch/tools/nemo_rl/p0_measure/term_pivot"
TERM_AGENT = "terminus_judge_string_only_simple_agent"
# 풀 → 검증 행 수 (calendar 는 제공된 validation 분할에서, 나머지는 풀에서 떼어 학습에서 뺀다). IPI · python 도구 수학은 두 원천의 크기 비율대로.
POOL_VAL = collections.OrderedDict(calendar=128, so_v4=128, ipi=45, ipi_hf=19, pymath=28, pymath_v2=36)
MAX_REPEAT_LIKE_SHARE = 0.05
MAX_LIFT = 1.0


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prep(row, agent, key):
    row = {k: v for k, v in row.items() if k != "_mult_src"}
    row["agent_ref"] = {"type": "responses_api_agents", "name": agent}
    row["pool_key"] = key
    return row


def string_rewards(d, thr):
    return [1.0 if (ok and sim is not None and sim >= thr) else 0.0 for sim, ok, _ in d["r"]]


def skew(uuids, v1, v2, thr):
    """출력 종류별 양의 advantage 몫과 들림 (양 ÷ 음). advantage = (보상 − 그룹 평균) / 그룹 표준편차."""
    pos, neg = collections.Counter(), collections.Counter()
    for u in uuids:
        r = string_rewards(v1[u], thr)
        mu = sum(r) / len(r)
        sd = (sum((x - mu) ** 2 for x in r) / len(r)) ** 0.5
        if sd == 0:
            continue
        for x, o in zip(r, v2[u]["o"]):
            a = (x - mu) / sd
            side = pos if a > 0 else neg
            side[o[3]] += abs(a)
            side["repeat_like" if o[4] else "not_repeat_like"] += abs(a)
    tot = sum(pos[c] for c in ("other", "wait", "repeat", "tc", "invalid", "recall")) or 1.0
    cats = ("other", "wait", "repeat", "tc", "invalid", "recall", "repeat_like")
    return {"pos_share": {c: round(pos[c] / tot, 4) for c in cats},
            "lift": {c: (round(pos[c] / neg[c], 3) if neg[c] else None) for c in cats}}


def mixed_at(k, n, m):
    """통과 k/n 인 행이 그룹 m 에서 섞일 확률의 단순 어림 (p = k/n 고정 — 선별 편향을 고치지 않는다)."""
    p = k / n
    return 1.0 - p**m - (1.0 - p) ** m


def select_terminal(a, rng):
    with open(f"{TERM_DIR}/term_profile_v1.json") as f:
        v1 = json.load(f)
    with open(f"{TERM_DIR}/rejudge/term_profile_judge_v2.json") as f:
        v2 = json.load(f)
    thr = a.terminal_threshold
    with open(TERM_VAL_TASKS_FROM) as f:
        val_tasks = {json.loads(line)["task_name"] for line in f if line.strip()}
    funnel = collections.OrderedDict(source=len(v1))
    cur = [u for u in sorted(v1) if 0 < sum(string_rewards(v1[u], thr)) < len(v1[u]["r"])]
    funnel["signal_at_threshold"] = len(cur)
    cur = [u for u in cur if not v2[u]["ctrl"]]
    funnel["not_control_key"] = len(cur)
    tc = [u for u in cur if v2[u]["g_tc"]]
    cmd = [u for u in cur if not v2[u]["g_tc"]]
    funnel["command_rows"] = len(cmd)
    funnel["task_complete_rows"] = len(tc)
    cmd = [u for u in cmd if not (v2[u]["g_wait"] or v2[u]["g_rerun"] or v2[u]["g_sleep"])]
    funnel["not_wait_rerun_sleep"] = len(cmd)
    cmd = [u for u in cmd if not (v2[u]["g_rep6"] or v2[u]["g_near"])]
    funnel["not_repeat_within_6_turns_or_near"] = len(cmd)
    cmd = [u for u in cmd if not v2[u]["cue_obs"]]
    funnel["not_same_observation_state"] = len(cmd)
    seen, dedup = set(), []
    for u in cmd:
        if v2[u]["gk"] not in seen:
            seen.add(v2[u]["gk"])
            dedup.append(u)
    cmd = dedup
    funnel["one_row_per_gold_keystrokes"] = len(cmd)

    want = set(cmd) | set(tc)
    rows = {}
    with open(TERM_SOURCE) as f:
        for line in f:
            row = json.loads(line)
            if row["uuid"] in want:
                rows[row["uuid"]] = row
    assert len(rows) == len(want), (len(rows), len(want))
    assert all((r.get("agent_ref") or {}).get("name") == TERM_AGENT for r in rows.values())
    lengths = {}
    if a.terminal_max_prompt:
        plen = _load("measure_blend_prompt_lengths")
        plen._init(a.tokenizer)
        for u in sorted(want):
            lengths[u] = plen._one(json.dumps(rows[u]))[1]
        cmd = [u for u in cmd if lengths[u] <= a.terminal_max_prompt]
        tc = [u for u in tc if lengths[u] <= a.terminal_max_prompt]
        funnel[f"prompt<={a.terminal_max_prompt}"] = len(cmd)
    val_cmd = [u for u in cmd if v1[u]["task"] in val_tasks]
    cmd = [u for u in cmd if v1[u]["task"] not in val_tasks]
    tc = [u for u in tc if v1[u]["task"] not in val_tasks]
    funnel["not_validation_task"] = len(cmd)
    rng.shuffle(cmd)
    rng.shuffle(tc)
    rng.shuffle(val_cmd)
    cmd = cmd[: a.terminal_rows]
    funnel["sampled_command_rows"] = len(cmd)
    n_tc = 0  # 완료 선언 들림 ≤ 1.0 을 지키는 최대 개수 (들림은 개수에 따라 단조롭게 오른다 — 넘는 첫 지점에서 멈춘다)
    while n_tc < len(tc):
        lift = skew(cmd + tc[: n_tc + 1], v1, v2, thr)["lift"]["tc"]
        if lift is None or lift > MAX_LIFT:
            break
        n_tc += 1
    funnel["task_complete_rows_kept"] = n_tc
    train = cmd + tc[:n_tc]
    sk = skew(train, v1, v2, thr)
    ok = (sk["pos_share"]["repeat_like"] <= MAX_REPEAT_LIKE_SHARE and (sk["lift"]["repeat_like"] or 0) <= MAX_LIFT
          and (sk["lift"]["tc"] or 0) <= MAX_LIFT)

    def out_row(u):
        r = string_rewards(v1[u], thr)
        row = prep(rows[u], TERM_AGENT, f"term:{u}")
        # 프로파일과 같은 생성 상한 (8,192) — 학습은 min(행의 값, 레시피 max_new_tokens) 를 쓴다 (`rollouts.py`). 긴 프롬프트 뒤의 긴 생성이 배치 패딩을 키우지 않게 한다
        row["responses_create_params"] = dict(row["responses_create_params"], max_output_tokens=a.terminal_max_output)
        row["pass_rate"], row["pass_rate_total"], row["pass_rate_threshold"] = sum(r) / len(r), len(r), thr
        return row

    klen = collections.Counter(
        "task_complete" if v2[u]["g_tc"] else "cmd<=80" if v2[u]["klen"] <= 80 else "cmd<=200" if v2[u]["klen"] <= 200
        else "cmd<=500" if v2[u]["klen"] <= 500 else "cmd>500" for u in train)
    keep16 = sum(mixed_at(sum(string_rewards(v1[u], thr)), 8, 16) for u in train) / max(1, len(train))
    stats = {
        "threshold": thr, "funnel": funnel, "rows": len(train), "tasks": len({v1[u]["task"] for u in train}), "by_kind": dict(klen),
        "mean_profile_pass_rate": round(sum(sum(string_rewards(v1[u], thr)) for u in train) / 8 / max(1, len(train)), 4),
        "skew": sk, "skew_criterion": {"max_repeat_like_share": MAX_REPEAT_LIKE_SHARE, "max_lift": MAX_LIFT, "pass": ok},
        "prompt_tokens_max": max((lengths[u] for u in train), default=None) if lengths else None,
        "keep_rate_group16_naive": round(keep16, 4), "validation_tasks": len(val_tasks),
    }
    return [out_row(u) for u in train], [out_row(u) for u in val_cmd[: a.terminal_val]], stats, ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile-summary", required=True, help="1 단계 측정의 summary.json — 풀별 그룹 16 유지율 어림을 옮긴다")
    ap.add_argument("--prompts-per-step", type=int, default=128)
    ap.add_argument("--terminal-rows", type=int, default=0)
    ap.add_argument("--terminal-val", type=int, default=64)
    ap.add_argument("--terminal-threshold", type=float, default=0.7)
    ap.add_argument("--terminal-max-prompt", type=int, default=32768)
    ap.add_argument("--terminal-max-output", type=int, default=8192)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--seed", type=int, default=20261211)
    a = ap.parse_args()
    out_val = a.out.replace(".jsonl", "_val.jsonl")
    for path in (a.out, out_val):
        if os.path.exists(path):
            print(f"출력이 이미 있다: {path} — 지우고 다시 실행한다")
            return 1
    if a.terminal_rows and a.terminal_max_prompt and not a.tokenizer:
        print("--terminal-rows 에는 --tokenizer 가 필요하다 (프롬프트 길이 상한)")
        return 1
    mp = _load("mixed_pool_profile")
    with open(a.profile_summary) as f:
        prof = json.load(f)

    train, val, pools = [], [], collections.OrderedDict()
    for pool, n_val in POOL_VAL.items():
        agent = mp.POOLS[pool][2]
        rows = [prep(r, agent, f"{pool}:{i}") for i, r in enumerate(mp.iter_pool(pool))]
        rng = random.Random(f"{a.seed}:{pool}")
        if pool == "calendar":  # 제공된 validation 분할에서 뽑는다 — train 은 전부 쓴다
            vrows = [prep(r, agent, f"calendar_val:{i}") for i, r in enumerate(mp._iter_jsonl(CAL_VAL))]
            rng.shuffle(vrows)
            tr, va = rows, vrows[:n_val]
        else:
            idx = list(range(len(rows)))
            rng.shuffle(idx)
            held = set(idx[:n_val])
            tr = [r for i, r in enumerate(rows) if i not in held]
            va = [rows[i] for i in sorted(held)]
        keep = prof[pool]["frac_mixed_extrapolated"]["value"]
        pools[pool] = {"agent": agent, "source_rows": len(rows), "train": len(tr), "val": len(va),
                       "mean_reward_profile": round(prof[pool]["mean_reward"], 4), "keep_rate_group16": round(keep, 4),
                       "kept_groups_per_pass": round(len(tr) * keep, 1)}
        train += tr
        val += va

    term_stats, ok = None, True
    if a.terminal_rows:
        ttrain, tval, term_stats, ok = select_terminal(a, random.Random(f"{a.seed}:terminal"))
        pools["terminal_pivot"] = {"agent": TERM_AGENT, "source_rows": term_stats["funnel"]["source"], "train": len(ttrain), "val": len(tval),
                                   "mean_reward_profile": term_stats["mean_profile_pass_rate"],
                                   "keep_rate_group16": term_stats["keep_rate_group16_naive"],
                                   "kept_groups_per_pass": round(len(ttrain) * term_stats["keep_rate_group16_naive"], 1)}
        train += ttrain
        val += tval

    keys = [r["pool_key"] for r in train + val]
    assert len(keys) == len(set(keys)), "pool_key 중복"
    random.Random(f"{a.seed}:order").shuffle(train)
    for path, rows in ((a.out, train), (out_val, val)):
        with open(path, "w") as fo:
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    kept = sum(p["kept_groups_per_pass"] for p in pools.values())
    for p in pools.values():
        p["share_of_rows"] = round(p["train"] / len(train), 4)
        p["share_of_kept_groups"] = round(p["kept_groups_per_pass"] / kept, 4)
    stats = {
        "file": a.out, "val_file": out_val, "rows": len(train), "val_rows": len(val), "pools": pools,
        "kept_groups_per_pass": round(kept, 1), "keep_rate_overall": round(kept / len(train), 4),
        "prompts_per_step": a.prompts_per_step, "steps_per_pass": round(kept / a.prompts_per_step, 1),
        "profile_summary": a.profile_summary, "terminal": term_stats, "seed": a.seed,
    }
    with open(a.out + ".stats.json", "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    if not ok:
        print("terminal 피벗 쏠림 기준 미달 — 이 블렌드는 쓰지 않는다")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
