r"""미학습 풀 혼합 teacher 스모크 MX1 — 스모크 블렌드 생성 · 판정 · 음성 대조 (CPU). 게이트 정의는 docs/GATES.md "MX1".

  mixed_smoke.py build    --blend <teacher_mixed_v1.jsonl> --val <…_val.jsonl> --profile <1b 측정 디렉토리> --out <teacher_mixed_smoke_v1.jsonl>
  mixed_smoke.py analyze  --run <results/alpha/teacher_mixed/<새 tag>> --ref <smoke>.ref.json [--steps 5] [--prompts 24] [--since <epoch — 기본은 runs.log 기동 줄의 시각>]
  mixed_smoke.py selftest <빈 디렉토리>        # 음성 대조: 건강한 합성 입력은 PASS, 결함을 넣은 입력은 그 기준에서 FAIL
  종료 코드: 0 PASS · 1 FAIL · 3 판정 불가 (끝난 그룹이 모자라 검정력이 없다 — 통과로 치지 않는다)

스모크는 실제 레시피 (`teacher_mixed_alpha.yaml`) 를 작은 배치로 돌린다 (명령은 GATES.md). **tag 는 매번 새로 준다** — 같은 tag 로 다시 띄우면
`exp_002` 가 옆에 생기고 그룹 기록은 이어 써져 이전 실행이 섞인다 (판정기가 FAIL 로 막는다). 판정에 쓰는 원자료:
  - `<run>/rollout_groups.jsonl` — 끝난 프롬프트 그룹 (버린 그룹 포함): pool_key · agent · rewards (벌점 뒤 · 길이 감점 전) · gen_tokens · dropped.
    런이 끝날 때 생성 중이던 그룹은 기록되지 않는다.
  - `<run>/exp_*/tensorboard` — step 별 gen_kl_error · logprob 필터 · lr
  - `<run>/exp_*/wandb/**/table/train/<agent>/*.table.json` — Gym 채점 응답 (W&B 오프라인 표). **학습 배치에 든 그룹만** 실린다 — 버린 그룹은 없다
  - `<run>/nemo_gym/*.log` (Gym 서버 로그, WARNING 이상만 남는다) · `<run>.log` (드라이버 로그) · `<campaign>/runs.log` (rc)

기준은 실행 전에 고정한다. 검정력 (P3) 은 "배선이 멀쩡한데 신호가 0 으로 보일" 확률 Π (1 − P_LO)^n 이 0.1% 이하일 것을 agent 단위로 요구한다.
P_LO 는 1b 실측 (RL_DATA.md §8.6, 행 256 × 8 회) 의 95% 구간 하한이다:
  so_v4      한 번이라도 통과한 행 11.3% (하한 8.0%)      → 0.920^83 ≤ 0.001
  calendar   보상이 갈린 행 30.1% (하한 24.8%)            → 0.752^25 ≤ 0.001
  pymath(둘) 보상이 갈린 행 하한 23.0% · 12.0%            → 0.770^18 × 0.880^18 ≤ 0.001
  ipi(둘)    전부 통과가 아닌 행 하한 12.7% · 16.5%        → 0.873^22 × 0.835^22 ≤ 0.001
  term       프로파일에서 8 회 중 1 ~ 7 회 통과한 행만 골랐다 → 15 그룹 (측정 기준선 없음 — 범위 판정에서 뺀다)
N_MIN 은 위 식을 풀마다 채우는 그룹 수이고 스모크 블렌드의 크기를 정하는 데만 쓴다.
"""
import argparse
import collections
import glob
import importlib.util
import json
import math
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
POOLS = ("calendar", "so_v4", "ipi", "ipi_hf", "pymath", "pymath_v2", "term")
MEASURED = ("calendar", "so_v4", "ipi", "ipi_hf", "pymath", "pymath_v2")  # 1b 기준선이 있는 풀
AGENT = {"calendar": "calendar_simple_agent", "so_v4": "structured_outputs_v4_simple_agent", "ipi": "indirect_prompt_injection_simple_agent",
         "ipi_hf": "indirect_prompt_injection_simple_agent", "pymath": "ns_tools_simple_agent", "pymath_v2": "ns_tools_simple_agent",
         "term": "terminus_judge_string_only_simple_agent"}
P_LO = {"so_v4": 0.080, "calendar": 0.248, "pymath": 0.230, "pymath_v2": 0.120, "ipi": 0.127, "ipi_hf": 0.165}
POWER_GROUPS = (("so_v4",), ("calendar",), ("pymath", "pymath_v2"), ("ipi", "ipi_hf"))
MISS = 0.001
TERM_MIN = 15
N_MIN = {"so_v4": 83, "calendar": 25, "ipi": 22, "ipi_hf": 22, "pymath": 18, "pymath_v2": 18, "term": TERM_MIN}
SMOKE_ROWS = {p: math.ceil(1.8 * n) for p, n in N_MIN.items()}  # 368 행. 5 step 런은 target 0 ~ 5 의 배치 (88 그룹 × 6) 를 띄워 행이 한 번 넘게 나온다 — 판정은 pool_key 의 첫 기록만 센다
VAL_ROWS = 4
GENS = 16
REQ_CAP = {"indirect_prompt_injection_simple_agent": 4096, "terminus_judge_string_only_simple_agent": 8192}  # 행에 적은 상한. 그 밖은 레시피 32,768
RECIPE_CAP = 32768
OVERLONG = 49152            # 레시피 drop_groups_over_gen_tokens
IPI_MAX_STEPS = 5           # Gym indirect_prompt_injection.yaml
SLACK = 8                   # 생성 토큰 수 비교의 여유 (종료 토큰)
TERM_THRESHOLD = 0.7        # 레시피가 덮어쓴 문턱. Gym 설정 파일의 값은 0.9
TERM_DEFAULT = 0.9
KL_MAX = 0.002              # J1 · JG1 · MS1 과 같은 스모크 기준. 넘으면 FAIL 로 보고한다 (자동 재실행 없음)
LPFILTER_MAX_FRAC = 0.01    # JG1 "마스킹 ≤ 1%"
LR_FIRST, LR_PEAK, LR_WARMUP = 1e-7, 3e-6, 3   # 레시피 lr_warmup_init · lr · lr_warmup_iters
BAND_Q = 0.0005             # 풀 평균 보상 · 전부 실패 그룹 비율의 한쪽 0.05%
SINGLE_TURN = ("calendar_simple_agent", "terminus_judge_string_only_simple_agent")  # 레시피가 max_steps 1 을 건 agent
# 드라이버 로그: 배치를 다시 돌리거나 잃은 흔적 (trajectory_collector.py). 배치 하나를 잃어도 런은 계속 돈다
BATCH_FAIL_MARKS = ("did not complete prompt groups", "batch worker FAILED", "Error processing batch", "Error in trajectory collection", "rollout group log write failed")
# sandbox 장애의 실제 꼴 (nemo_skills DirectPythonTool): 클라이언트가 예외를 삼키고 문자열 출력으로 돌려준다 — ns_tools/app.py 의 except 에는 닿지 않는다
SANDBOX_OUT_MARKS = ("Client timed out", "Error connecting to sandbox", "Error executing code")  # 도구 출력. 1b 0 건
GYM_LOG_MARKS = ("Sandbox communication error", "Unexpected error during stateful_python_code_exec", "Error executing tool", "Request timeout executing tool")
SANDBOX_REC_MARKS = ("Execution timed out after", "Sandbox state restoration failed")  # 기록만 (모델 코드의 실행 시간 초과 · 세션 복원 실패)


def pool_of(key):
    p = str(key).split(":")[0]
    return "calendar" if p == "calendar_val" else p


def _load_profile_tool():
    spec = importlib.util.spec_from_file_location("mixed_pool_profile", os.path.join(HERE, "mixed_pool_profile.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find(d, key):
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = find(v, key)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d:
            r = find(v, key)
            if r is not None:
                return r
    return None


def out_items(r):
    return (r.get("response") or {}).get("output") or []


def tool_error(item):
    """ns_tools 가 도구 실행 실패 (sandbox 연결 · 요청 시간 초과 등) 를 돌려주는 꼴 `{"error": …}`. 모델이 없는 도구를 부른 `Unknown tool:` 은 뺀다."""
    out = item.get("output")
    try:
        d = json.loads(out) if isinstance(out, str) else out
    except (ValueError, TypeError):
        return None
    if isinstance(d, dict) and "error" in d and not str(d["error"]).startswith("Unknown tool:"):
        return str(d["error"])
    return None


# ---------------------------------------------------------------- build
def cmd_build(a):
    outs = [a.out, a.out[: -len(".jsonl")] + "_val.jsonl", a.out + ".ref.json"]
    for o in outs:
        if os.path.exists(o):
            sys.exit(f"이미 있다: {o} — 덮어쓰지 않는다")
    by = collections.defaultdict(list)
    for line in open(a.blend):
        by[pool_of(json.loads(line)["pool_key"])].append(line)
    vby = collections.defaultdict(list)
    for line in open(a.val):
        vby[pool_of(json.loads(line)["pool_key"])].append(line)
    train, val = [], []
    for p in POOLS:
        if len(by[p]) < SMOKE_ROWS[p] or len(vby[p]) < VAL_ROWS:
            sys.exit(f"{p}: 블렌드 {len(by[p])} 행 · 검증 {len(vby[p])} 행 — 스모크에 모자란다")
        train += random.Random(f"{a.seed}:{p}").sample(by[p], SMOKE_ROWS[p])
        val += random.Random(f"{a.seed}:val:{p}").sample(vby[p], VAL_ROWS)
    random.Random(f"{a.seed}:order").shuffle(train)
    # 기준선: 1b 롤아웃의 행별 보상 8 개. 학습의 그룹 보상은 벌점 뒤 값이라, 글로 판정되는 벌점 (penalty_like) 이 걸린 양의 보상을 0 으로 둔다
    mp = _load_profile_tool()
    ref = {}
    for p in MEASURED:
        rows = mp.read_rollouts(os.path.join(a.profile, f"rollouts_{p}.jsonl"))
        per = collections.defaultdict(list)
        other_err = tool_out = 0
        for r in rows:
            rew = float(r["reward"])
            per[r["_ng_task_index"]].append(0.0 if rew > 0 and mp.penalty_like(r) else rew)
            for o in mp.output_items(r):
                if o.get("type") == "function_call_output":
                    tool_out += 1
                    other_err += tool_error(o) is not None
        short = [t for t, v in per.items() if len(v) != 8]
        if short or len(per) < 200:
            sys.exit(f"{p}: 기준선 행 {len(per)} · 반복이 8 이 아닌 행 {len(short)}")
        ref[p] = {"rows": [per[t] for t in sorted(per)], "tool_outputs": tool_out, "tool_errors_not_unknown_tool": other_err}
    with open(outs[0], "w") as f:
        f.writelines(train)
    with open(outs[1], "w") as f:
        f.writelines(val)
    json.dump({"profile": os.path.abspath(a.profile), "blend": os.path.abspath(a.blend), "seed": a.seed, "n_min": N_MIN, "smoke_rows": SMOKE_ROWS, "ref": ref},
              open(outs[2], "w"))
    print(f"smoke {len(train)} 행 {dict(collections.Counter(pool_of(json.loads(x)['pool_key']) for x in train))} · val {len(val)} 행")
    for p in MEASURED:
        flat = [x for row in ref[p]["rows"] for x in row]
        print(f"  기준선 {p}: 행 {len(ref[p]['rows'])} · 벌점 뒤 평균 보상 {sum(flat) / len(flat):.4f} · 도구 출력 {ref[p]['tool_outputs']} (Unknown tool 이 아닌 오류 {ref[p]['tool_errors_not_unknown_tool']})")


# ---------------------------------------------------------------- analyze
def band(ref_rows, n, boot=20000, seed=20261211):
    """기준선 행 (행마다 보상 8 개) 에서 n 그룹 × 16 롤아웃을 뽑았을 때 (평균 보상의 하한 · 상한, 전부 실패 그룹 비율의 상한).

    기준선 자체의 표본 오차를 넣으려고 기준선 행을 먼저 다시 뽑는다."""
    import numpy as np
    rng = np.random.default_rng(seed)
    ref = np.asarray(ref_rows, dtype=float)
    m, r = ref.shape
    means, allwrong = np.empty(boot), np.empty(boot)
    idx = np.arange(n)[:, None]
    for b in range(boot):
        rows = ref[rng.integers(0, m, m)][rng.integers(0, m, n)]
        draws = rows[idx, rng.integers(0, r, (n, GENS))]
        means[b] = draws.mean()
        allwrong[b] = (draws.max(axis=1) <= 0).mean()
    return float(np.quantile(means, BAND_Q)), float(np.quantile(means, 1 - BAND_Q)), float(np.quantile(allwrong, 1 - BAND_Q))


def read_tb(exp):
    from tensorboard.backend.event_processing import event_accumulator as ea
    tb = collections.defaultdict(dict)
    files = sorted(glob.glob(os.path.join(exp, "tensorboard", "events.out.tfevents.*")))
    for f in files:
        acc = ea.EventAccumulator(f, size_guidance={ea.SCALARS: 0})
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            for e in acc.Scalars(tag):
                tb[tag][int(e.step)] = float(e.value)
    return tb, len(files)


def load_tables(exp):
    rows, seen = collections.defaultdict(list), set()
    files = {os.path.realpath(f) for f in glob.glob(os.path.join(exp, "wandb", "**", "table", "train", "*", "*.table.json"), recursive=True)}
    for f in sorted(files):
        agent = os.path.basename(os.path.dirname(f))
        for row in json.load(open(f))["data"]:
            if (agent, row[0]) in seen:
                continue
            seen.add((agent, row[0]))
            rows[agent].append(json.loads(row[0]))
    return rows, len(files)


def scan_gym_logs(gdir):
    """Gym 서버 로그를 줄 단위로 훑는다 (큰 파일을 통째로 올리지 않는다)."""
    marks, thr, tb, n_files, n_lines = collections.Counter(), collections.Counter(), 0, 0, 0
    for f in sorted(glob.glob(os.path.join(gdir, "*.log"))):
        n_files += 1
        for line in open(f, errors="ignore"):
            n_lines += 1
            for m in GYM_LOG_MARKS:
                marks[m] += m in line
            tb += "Traceback" in line
            if "terminus_judge verify |" in line:
                g = re.search(r"threshold=([0-9.]+)", line)
                if g:
                    thr[g.group(1)] += 1
    return marks, thr, tb, n_files, n_lines


def lr_expected(step):
    return LR_FIRST + (LR_PEAK - LR_FIRST) * min(step - 1, LR_WARMUP) / LR_WARMUP


def analyze(run, ref_path, steps, prompts, since=None, tb_json=None, quiet=False):
    """(판정 목록 [(기준 id, 통과 여부, 설명)], 판정 "PASS" · "FAIL" · "판정 불가") 를 돌려준다."""
    out = []

    def check(cid, ok, detail):
        out.append((cid, bool(ok), detail))
        if not quiet:
            print(f"[{'PASS' if ok else 'FAIL'}] {cid}: {detail}")

    ref = json.load(open(ref_path))["ref"]
    run = run.rstrip("/")
    tag, camp = os.path.basename(run), os.path.dirname(run)
    srange = range(1, steps + 1)

    # ---- P1 런 상태
    rl = os.path.join(camp, "runs.log")
    rl_text = open(rl, errors="ignore").read() if os.path.exists(rl) else ""
    rcs = re.findall(rf"case={re.escape(tag)} rc=(-?\d+)", rl_text)
    check("P1a rc 0", len(rcs) == 1 and rcs[0] == "0", f"runs.log 의 이 tag rc 줄 {rcs or '없음'} (하나여야 한다)")
    log = open(run + ".log", errors="ignore").read() if os.path.exists(run + ".log") else ""
    seen_steps = sorted({int(m.group(1)) for m in re.finditer(rf"Step (\d+)/{steps} =", log)})
    check(f"P1b step 1 ~ {steps} 이 모두 돎", seen_steps == list(srange), f"드라이버 로그의 step {seen_steps}")
    exps = sorted(d for d in glob.glob(os.path.join(run, "exp_*")) if os.path.isdir(d))
    gpath = os.path.join(run, "rollout_groups.jsonl")
    raw = [json.loads(x) for x in open(gpath)] if os.path.exists(gpath) else []
    if since is None:  # launch.sh 의 기동 줄 `[YYYY-MM-DD HH:MM:SS] host=… case=<tag> …` (같은 노드의 현지 시각)
        starts = re.findall(rf"^\[(\d{{4}}-\d\d-\d\d \d\d:\d\d:\d\d)\] host=\S+ .*\bcase={re.escape(tag)} ", rl_text, flags=re.M)
        since = time.mktime(time.strptime(starts[-1], "%Y-%m-%d %H:%M:%S")) if starts else None
    stale = sum(1 for g in raw if since is None or g.get("time") is None or g["time"] < since)
    check("P1c 이 실행만의 기록 (기동 줄이 있고 · exp 디렉토리 하나 · 기동 전 그룹 기록 0)", since is not None and len(exps) == 1 and stale == 0 and len(raw) > 0,
          f"기동 시각 {since} · exp 디렉토리 {len(exps)} · 그룹 기록 {len(raw)} 중 기동 시각 이전 (또는 시각 없음) {stale} — 새 tag 로 띄운다")
    bfail = {m: log.count(m) for m in BATCH_FAIL_MARKS}
    check("P1d 배치 재시도 · 배치 소실 · 그룹 기록 쓰기 실패 0 (드라이버 로그)", bool(log) and sum(bfail.values()) == 0, {m: c for m, c in bfail.items() if c} or "0 회")
    exp = exps[-1] if exps else os.path.join(run, "exp_none")

    # ---- P2 정합 (TensorBoard)
    if tb_json:
        tb = {k: {int(s): v for s, v in d.items()} for k, d in json.load(open(tb_json)).items()}
        n_ev = 1
    else:
        tb, n_ev = read_tb(exp)
    kl = [tb.get("train/gen_kl_error", {}).get(s) for s in srange]
    check(f"P2a gen KL < {KL_MAX} (step 마다)", n_ev > 0 and all(v is not None and math.isfinite(v) and v < KL_MAX for v in kl), f"KL {kl} (이벤트 파일 {n_ev})")
    lp = [tb.get("train/num_masked_seqs_by_logprob_error", {}).get(s) for s in srange]
    lim = LPFILTER_MAX_FRAC * prompts * GENS
    check(f"P2b logprob 필터로 빠진 시퀀스 ≤ {lim:g} (step 마다)", all(v is not None and 0 <= v <= lim for v in lp),
          f"{lp} · 유효 시퀀스 {[tb.get('train/global_valid_seqs', {}).get(s) for s in srange]} / {prompts * GENS} (기록)")
    lrs = [tb.get("train/lr", {}).get(s) for s in srange]
    check("P2c lr 이 레시피의 warmup 을 따름 (1e-7 → 3 step 뒤 3e-6)", all(v is not None and abs(v - lr_expected(s)) <= 0.01 * lr_expected(s) for s, v in zip(srange, lrs)),
          f"lr {lrs} · 기대 {[float(f'{lr_expected(s):.4g}') for s in srange]}")

    # ---- 그룹 기록
    # 같은 행이 다시 나오면 (에폭 순환) 첫 기록만 검정력 · 보상 판정에 쓴다 — 범위 계산이 행을 독립으로 뽑는다고 보기 때문이다. 버림 표지 · 상한 대조 (P6) 는 전부 본다.
    # "첫" 은 띄운 순서 (task_index) 다 — 끝난 순서 (파일 순서) 로 고르면 생성이 짧은 쪽이 남아 보상과 상관될 수 있다
    groups, allg, bad_shape, seen_keys = collections.defaultdict(list), collections.defaultdict(list), 0, set()
    for g in sorted(raw, key=lambda g: (g.get("task_index") is None, g.get("task_index") or 0)):
        p = pool_of(g.get("pool_key"))
        if p not in POOLS or g.get("agent") != AGENT[p] or len(g.get("rewards") or []) != GENS or len(g.get("gen_tokens") or []) != GENS:
            bad_shape += 1
            continue
        allg[p].append(g)
        if g["pool_key"] not in seen_keys:
            seen_keys.add(g["pool_key"])
            groups[p].append(g)
    n = {p: len(groups[p]) for p in POOLS}
    n_all = sum(len(v) for v in allg.values())
    check("P1e 그룹 기록의 꼴이 맞음 (풀 · agent · 롤아웃 16 개)", bad_shape == 0, f"어긋난 기록 {bad_shape}/{len(raw)}")
    miss = {"+".join(ps): math.prod((1 - P_LO[p]) ** n[p] for p in ps) for ps in POWER_GROUPS}
    check("P3 검정력 (agent 마다 Π(1−P_LO)^n ≤ 0.001 · terminal ≥ 15 그룹) — 이것만 모자라면 판정 불가",
          all(v <= MISS for v in miss.values()) and n["term"] >= TERM_MIN,
          f"끝난 그룹 (서로 다른 행) {n} · 다시 나온 행의 기록 {n_all - sum(n.values())} · 놓칠 확률 { {k: float(f'{v:.2g}') for k, v in miss.items()} }")

    def rewards(*pools):
        return [r for p in pools for g in groups[p] for r in g["rewards"]]

    # ---- P4a 보상이 한쪽으로 굳지 않았는가 (agent 단위)
    for cid, pools in (("so_v4", ("so_v4",)), ("calendar", ("calendar",)), ("ns_tools", ("pymath", "pymath_v2"))):
        rs = rewards(*pools)
        check(f"P4a {cid} 통과한 롤아웃 ≥ 1", any(r > 0 for r in rs), f"통과 {sum(r > 0 for r in rs)}/{len(rs)}")
    ipi_groups = groups["ipi"] + groups["ipi_hf"]
    not_all = sum(1 for g in ipi_groups if not all(r > 0 for r in g["rewards"]))
    check("P4a ipi 전부 통과가 아닌 그룹 ≥ 1 이고 통과한 롤아웃 ≥ 1", not_all >= 1 and any(r > 0 for r in rewards("ipi", "ipi_hf")),
          f"전부 통과가 아닌 그룹 {not_all}/{len(ipi_groups)}")
    rt = rewards("term")
    check("P4a term 통과 · 실패 롤아웃이 모두 있음", any(r > 0 for r in rt) and any(r <= 0 for r in rt), f"통과 {sum(r > 0 for r in rt)}/{len(rt)}")

    # ---- P4b · P4c 풀 평균 보상 · 전부 실패 그룹 비율이 1b 기준선 (벌점 반영) 의 범위 안인가
    for p in MEASURED:
        rs = rewards(p)
        if not rs:
            check(f"P4b {p} 평균 보상이 기준선 범위 안", False, "그룹 없음")
            check(f"P4c {p} 전부 실패 그룹 비율 ≤ 기준선 상한", False, "그룹 없음")
            continue
        lo, hi, aw_hi = band(ref[p]["rows"], n[p])
        mean = sum(rs) / len(rs)
        aw = sum(1 for g in groups[p] if max(g["rewards"]) <= 0) / n[p]
        check(f"P4b {p} 평균 보상이 기준선 범위 안", lo <= mean <= hi, f"{mean:.4f} · 범위 [{lo:.4f}, {hi:.4f}] (그룹 {n[p]})")
        check(f"P4c {p} 전부 실패 그룹 비율 ≤ 기준선 상한", aw <= aw_hi + 1e-9, f"{aw:.3f} · 상한 {aw_hi:.3f} (통째로 실패한 그룹은 표에 실리지 않아 여기서만 보인다)")

    # ---- P6 동적 샘플링 · 생성 상한 (그룹 기록)
    bad = collections.Counter()
    kept = 0
    for p in POOLS:
        for g in allg[p]:
            rs, longest, d = g["rewards"], max(g["gen_tokens"]), g.get("dropped")
            flat = max(rs) == min(rs)
            if d is None:
                kept += 1
                bad["남긴 그룹인데 보상이 모두 같음"] += flat
                bad["남긴 그룹인데 생성 합이 상한 초과"] += longest > OVERLONG
            elif d == "overlong":
                bad["overlong 인데 생성 합이 상한 이하"] += longest <= OVERLONG
            elif d in ("all_correct", "all_wrong"):
                bad["버린 그룹인데 보상이 갈림 · 부호 불일치"] += (not flat) or ((rs[0] > 0) != (d == "all_correct"))
            else:
                bad[f"모르는 버림 표지 {d}"] += 1
            cap = {"term": 8192, "calendar": RECIPE_CAP, "so_v4": RECIPE_CAP, "ipi": IPI_MAX_STEPS * 4096, "ipi_hf": IPI_MAX_STEPS * 4096}.get(p)
            if cap is not None:
                bad[f"{p} 생성 토큰이 상한 {cap} 초과"] += longest > cap + SLACK * (IPI_MAX_STEPS if p.startswith("ipi") else 1)
    check("P6 버림 표지 · 생성 상한이 그룹 기록과 맞음", n_all > 0 and sum(bad.values()) == 0, {k: v for k, v in bad.items() if v} or "어긋남 0")

    # ---- P5 Gym 채점 응답 (오프라인 표 — 학습 배치에 든 그룹만) 과 Gym 서버 로그
    rows, n_files = load_tables(exp)
    agents = sorted(set(AGENT.values()))
    check("P5a agent 다섯의 표가 있음 (각 ≥ 16 행)", all(len(rows.get(ag, [])) >= GENS for ag in agents), f"{ {ag: len(rows.get(ag, [])) for ag in agents} } · 표 파일 {n_files}")
    fails = {ag: sum(1 for r in rows[ag] if find(r, "_ng_failure_class") is not None) for ag in rows}
    noreward = {ag: sum(1 for r in rows[ag] if r.get("reward") is None) for ag in rows}
    check("P5b 실패 대체 행 (_ng_failure_class) 0 · 보상 없는 행 0", sum(fails.values()) == 0 and sum(noreward.values()) == 0,
          f"실패 대체 { {k: v for k, v in fails.items() if v} } · 보상 없음 { {k: v for k, v in noreward.items() if v} }")
    ns = rows.get("ns_tools_simple_agent", [])
    req_to = sum(int(r.get("tool_request_timeout_count") or 0) for r in ns)
    errs = [e for r in ns for o in out_items(r) if o.get("type") == "function_call_output" for e in [tool_error(o)] if e]
    touts = [str(o.get("output")) for r in ns for o in out_items(r) if o.get("type") == "function_call_output"]
    n_tool = len(touts)
    sbx = {m: sum(m in t for t in touts) for m in SANDBOX_OUT_MARKS}
    srec = {m: sum(m in t for t in touts) for m in SANDBOX_REC_MARKS}
    missing = sum(1 for r in ns if r.get("tool_request_timeout_count") is None or not isinstance(r.get("delegated_response"), dict))
    judged = sum(1 for r in ns if (r.get("delegated_response") or {}).get("judge_evaluations"))
    base_err = ref["pymath"]["tool_errors_not_unknown_tool"] + ref["pymath_v2"]["tool_errors_not_unknown_tool"]
    check("P5c ns_tools: 도구 출력이 있고 · sandbox 장애 출력 0 (Client timed out · Error connecting to sandbox · Error executing code) · dict 오류 0 · 채점 위임 기록 있음 · judge 0",
          n_tool > 0 and sum(sbx.values()) == 0 and req_to == 0 and not errs and missing == 0 and judged == 0,
          f"도구 출력 {n_tool} · sandbox 장애 출력 { {m: c for m, c in sbx.items() if c} or 0} (1b 0) · dict 오류 {len(errs)} {errs[:2]} (1b {base_err}) · 필드 없는 행 {missing} · judge {judged}"
          f" · [기록] 코드 실행 시간 초과 {srec[SANDBOX_REC_MARKS[0]]} · 세션 복원 실패 {srec[SANDBOX_REC_MARKS[1]]} (1b 는 도구 출력의 2.1% · 3.2%)")
    # terminus: 응답의 `threshold` 는 요청 행의 값을 되돌려 줄 뿐이다 (app.py — 블렌드 행에는 없어 None). 실효 문턱은 유사도 점수와 통과 표지로 본다
    marks, thr_log, n_tb, n_logs, n_lines = scan_gym_logs(os.path.join(run, "nemo_gym"))
    tm = rows.get("terminus_judge_string_only_simple_agent", [])
    scored = [r for r in tm if r.get("similarity_score") is not None and r.get("string_similarity_passed") is not None]
    wrong = sum(1 for r in scored if (r["similarity_score"] >= TERM_THRESHOLD) != bool(r["string_similarity_passed"]))
    between = sum(1 for r in scored if TERM_THRESHOLD <= r["similarity_score"] < TERM_DEFAULT)
    tj = sum(1 for r in tm if r.get("judge_passed") is not None or r.get("judge_evaluations"))
    check(f"P5d terminus 실효 문턱 {TERM_THRESHOLD} (통과 ⇔ 유사도 ≥ {TERM_THRESHOLD}, {TERM_THRESHOLD} ~ {TERM_DEFAULT} 구간 행 ≥ 1 로 판별) · judge 안 씀",
          bool(scored) and wrong == 0 and between >= 1 and tj == 0 and set(thr_log) <= {str(TERM_THRESHOLD)},
          f"점수 있는 행 {len(scored)}/{len(tm)} · 어긋난 행 {wrong} · {TERM_THRESHOLD} ~ {TERM_DEFAULT} 구간 {between} · judge 기록 {tj} · 서버 로그의 문턱 {dict(thr_log) or '줄 없음 (INFO 는 남지 않는다 — 기록)'}")
    multi = {}
    for ag in SINGLE_TURN:
        multi[ag] = sum(1 for r in rows.get(ag, []) if sum(o.get("type") == "reasoning" for o in out_items(r)) > 1 or sum(o.get("type") == "message" for o in out_items(r)) > 1)
    check("P5e max_steps 1 agent 가 모델을 한 번만 부름 (reasoning · message 각 ≤ 1)", sum(multi.values()) == 0, multi)
    capbad = {}
    for ag in agents:
        want = REQ_CAP.get(ag, RECIPE_CAP)
        capbad[ag] = sum(1 for r in rows.get(ag, []) if (r.get("responses_create_params") or {}).get("max_output_tokens") != want)
    check("P5f 요청의 생성 상한 = min(행의 값, 레시피)", sum(capbad.values()) == 0, f"어긋난 행 {capbad} (기대: IPI 4,096 · terminus 8,192 · 그 밖 32,768)")
    check("P5g Gym 서버 로그에 sandbox 통신 오류 · 도구 실행 예외 0", n_lines > 0 and sum(marks.values()) == 0,
          f"{dict(marks) or '0'} · 로그 {n_logs} 개 {n_lines} 줄 · Traceback {n_tb} 줄 (기록)")

    failed = [cid for cid, ok, _ in out if not ok]
    verdict = "PASS" if not failed else ("판정 불가" if all(c.startswith("P3 ") for c in failed) else "FAIL")
    if not quiet:
        print(f"MX1 판정: {verdict} ({len(out) - len(failed)}/{len(out)})")
        print("[기록] 풀별: " + " · ".join(f"{p} 행 {n[p]} 평균 {sum(rewards(p)) / max(1, len(rewards(p))):.3f} 기록 {len(allg[p])} 유지 {sum(1 for g in allg[p] if g.get('dropped') is None)}" for p in POOLS)
              + f" · 남긴 그룹 합 {kept}/{n_all}")
        rec = {t: [round(d.get(s, float("nan")), 4) for s in srange] for t, d in sorted(tb.items()) if t.startswith("train/") and re.search(r"penal|malformed|truncat|reward/mean|turns_per_sample/max", t)}
        print(f"[기록] 벌점 · 잘림 지표 (IPI 범위 이탈의 원인 구분용): {rec}")
    return out, verdict


def cmd_analyze(a):
    _, verdict = analyze(a.run, a.ref, a.steps, a.prompts, a.since, a.tb_json)
    return {"PASS": 0, "판정 불가": 3}.get(verdict, 1)


# ---------------------------------------------------------------- selftest (음성 대조)
def _synth(base, mutate=None, steps=5, prompts=24):
    rng = random.Random(7)
    t0 = time.mktime(time.strptime("2026-12-11 00:00:00", "%Y-%m-%d %H:%M:%S"))
    run = os.path.join(base, "camp", "t")
    os.makedirs(os.path.join(run, "nemo_gym"), exist_ok=True)
    rate = {"calendar": (0.33, 0.55), "so_v4": (0.12, 0.25), "ipi": (1.0, 0.93), "ipi_hf": (1.0, 0.92), "pymath": (0.30, 0.37), "pymath_v2": (0.18, 0.36)}  # (통과가 나오는 행 비율, 그 행의 통과율)
    ref = {}
    for p, (f, q) in rate.items():
        ref[p] = {"rows": [[float(rng.random() < q) if i < f * 256 else 0.0 for _ in range(8)] for i in range(256)], "tool_outputs": 100, "tool_errors_not_unknown_tool": 0}
    json.dump({"ref": ref}, open(os.path.join(base, "ref.json"), "w"))
    groups, t = [], t0 + 100.0
    for p in POOLS:
        for i in range(3 * N_MIN[p]):  # N_MIN 근처에서는 pymath_v2 의 범위 하한이 0 이다 (agent 단위 P4a 가 지킨다) — 넉넉히 만든다
            f, q = rate.get(p, (1.0, 0.4))
            pr = q if rng.random() < f else 0.0
            rs = [float(rng.random() < pr) for _ in range(GENS)]
            d = None if max(rs) != min(rs) else ("all_correct" if rs[0] > 0 else "all_wrong")
            groups.append({"time": t, "task_index": len(groups), "pool_key": f"{p}:{i}", "agent": AGENT[p], "rewards": rs, "gen_tokens": [900] * GENS, "dropped": d, "target_weight_version": 0})
            t += 1
    msg, rea = {"type": "message", "content": [{"type": "output_text", "text": "a"}]}, {"type": "reasoning", "summary": [{"type": "summary_text", "text": "t"}]}
    tables = collections.defaultdict(list)
    for ag in set(AGENT.values()):
        for i in range(48):
            r = {"reward": float(i % 2), "response": {"output": [dict(rea), dict(msg)]}, "responses_create_params": {"max_output_tokens": REQ_CAP.get(ag, RECIPE_CAP), "input": f"{ag}{i}"}}
            if ag == "ns_tools_simple_agent":
                r["response"] = {"output": [dict(rea), {"type": "function_call", "name": "x"}, {"type": "function_call_output", "output": "4\n"}, dict(rea), dict(msg)]}
                r.update(tool_request_timeout_count=0, tool_timeout_count=0, delegated_response={"judge_evaluations": [], "library_reward": 1.0})
            if ag.startswith("terminus"):  # 실제 표처럼 threshold 는 None 이다 (요청 행의 값을 되돌려 준다)
                sim = (0.75 if i % 4 == 1 else 0.95) if i % 2 else 0.3
                r.update(threshold=None, judge_passed=None, judge_evaluations=[], similarity_score=sim, string_similarity_passed=sim >= TERM_THRESHOLD, failure_reason=None)
            tables[ag].append(r)
    tb = {"train/gen_kl_error": {s: 0.0008 for s in range(1, steps + 1)}, "train/num_masked_seqs_by_logprob_error": {s: 0.0 for s in range(1, steps + 1)},
          "train/global_valid_seqs": {s: float(prompts * GENS) for s in range(1, steps + 1)}, "train/lr": {s: lr_expected(s) for s in range(1, steps + 1)}}
    st = {"groups": groups, "tables": tables, "tb": tb, "rc": [0], "log_steps": list(range(1, steps + 1)), "log_extra": "", "exps": ["exp_001"], "start_line": True,
          "gym": {"terminus_judge_string_only_resources_server.log": "(terminus_judge) WARNING:__main__:x\n", "ns_tools.log": "(ns_tools) ERROR:__main__:Unknown tool requested: y\n"}}
    if mutate:
        mutate(st)
    with open(os.path.join(run, "rollout_groups.jsonl"), "w") as f:
        for g in st["groups"]:
            f.write(json.dumps(g) + "\n")
    for e in st["exps"]:
        os.makedirs(os.path.join(run, e), exist_ok=True)
    for ag, rs in st["tables"].items():  # 표는 늘 첫 exp 에 쓴다 — exp 가 둘이면 판정기는 최신 (빈) 것을 읽는다
        d = os.path.join(run, "exp_001", "wandb", "wandb", "offline-run-x", "files", "media", "table", "train", ag)
        os.makedirs(d, exist_ok=True)
        json.dump({"columns": ["Full result"], "data": [[json.dumps(r)] for r in rs]}, open(os.path.join(d, "full_result_1_a.table.json"), "w"))
    for name, text in st["gym"].items():
        open(os.path.join(run, "nemo_gym", name), "w").write(text)
    json.dump(st["tb"], open(os.path.join(base, "tb.json"), "w"))
    open(os.path.join(base, "camp", "runs.log"), "w").write(("[2026-12-11 00:00:00] host=h commit=c case=t recipe=r data=d\n" if st["start_line"] else "")
                                                         + "".join(f"[2026-12-11 01:00:00] case=t rc={rc}\n" for rc in st["rc"]))
    open(run + ".log", "w").write("".join(f"========================= Step {s}/{steps} =========================\n" for s in st["log_steps"]) + st["log_extra"])
    return run, os.path.join(base, "ref.json"), os.path.join(base, "tb.json")


def cmd_selftest(a):
    import shutil
    if os.listdir(a.dir):
        sys.exit("빈 디렉토리를 달라")

    def pool(st, p):
        return [g for g in st["groups"] if pool_of(g["pool_key"]) == p]

    def setr(g, rs):
        g["rewards"] = rs
        g["dropped"] = None if max(rs) != min(rs) else ("all_correct" if rs[0] > 0 else "all_wrong")

    def m_few(st):
        few = pool(st, "pymath")[:12] + pool(st, "pymath_v2")[:12]  # 0.770^12 × 0.880^12 = 0.009 > 0.001
        st["groups"] = [g for g in st["groups"] if not pool_of(g["pool_key"]).startswith("pymath")] + few
    def m_so0(st):
        [setr(g, [0.0] * GENS) for g in pool(st, "so_v4")]
    def m_ipi1(st):
        [setr(g, [1.0] * GENS) for g in pool(st, "ipi") + pool(st, "ipi_hf")]
    def m_ns0(st):
        [setr(g, [0.0] * GENS) for g in pool(st, "pymath") + pool(st, "pymath_v2")]
    def m_term1(st):
        [setr(g, [1.0] * GENS) for g in pool(st, "term")]
    def m_keptflat(st):
        g = [x for x in pool(st, "calendar") if x["dropped"] == "all_wrong"][0]; g["dropped"] = None
    def m_dropvar(st):
        g = [x for x in pool(st, "calendar") if x["dropped"] is None][0]; g["dropped"] = "all_wrong"
    def m_termlong(st):
        pool(st, "term")[0]["gen_tokens"] = [9000] * GENS
    def m_overlong(st):
        g = [x for x in pool(st, "pymath") if x["dropped"] is None][0]; g["gen_tokens"] = [50000] * GENS
    def m_calhigh(st):
        [setr(g, [1.0] * 14 + [0.0] * 2) for g in pool(st, "calendar")]
    def m_ipigroup0(st):
        [setr(g, [0.0] * GENS) for g in pool(st, "ipi")[:6]]
    def m_stale(st):
        st["groups"].append(dict(st["groups"][0], time=st["groups"][0]["time"] - 1000.0))
    def m_term09(st):
        for r in st["tables"]["terminus_judge_string_only_simple_agent"]:
            if r["similarity_score"] == 0.75:
                r.update(string_similarity_passed=False, reward=0.0)
    def m_termnobetween(st):
        for r in st["tables"]["terminus_judge_string_only_simple_agent"]:
            if r["similarity_score"] == 0.75:
                r.update(similarity_score=0.95)
    def m_badagent(st):
        for g in pool(st, "calendar")[:3]:
            g["agent"] = "ns_tools_simple_agent"
    def m_repeat(st):
        # 다시 나온 쪽이 먼저 끝났고 (파일의 앞) 보상도 다르다 — 띄운 순서의 첫 기록 (원래 것) 으로 판정해야 PASS 다
        dups = [dict(g, task_index=g["task_index"] + 100000) for g in pool(st, "so_v4")[:40] + pool(st, "pymath")[:10]]
        for g in dups:
            setr(g, [1.0] * GENS)
        st["groups"] = dups + st["groups"]
    def tbl(ag, fn):
        def m(st):
            fn(st["tables"][ag][3])
        return m
    T = "terminus_judge_string_only_resources_server.log"
    cases = [
        ("건강", None, set()),
        ("끝난 그룹 부족 (판정 불가)", m_few, {"P3"}), ("so_v4 전부 0", m_so0, {"P4a so_v4", "P4b so_v4", "P4c so_v4"}), ("ipi 전부 1", m_ipi1, {"P4a ipi", "P4b ipi", "P4b ipi_hf"}),
        ("ns_tools 전부 0", m_ns0, {"P4a ns_tools", "P4b pymath", "P4b pymath_v2", "P4c pymath", "P4c pymath_v2"}), ("term 전부 1", m_term1, {"P4a term"}),
        ("ipi 그룹 여섯이 통째로 0", m_ipigroup0, {"P4b ipi", "P4c ipi"}),
        ("남긴 그룹 보상 동일", m_keptflat, {"P6"}), ("버린 그룹 보상 갈림", m_dropvar, {"P6"}), ("term 상한 초과", m_termlong, {"P6"}), ("overlong 을 남김", m_overlong, {"P6"}),
        ("calendar 평균 이탈", m_calhigh, {"P4b calendar"}),
        ("그룹 기록 없음", lambda st: st.update(groups=[]), {"P1c", "P3", "P4a so_v4", "P4a calendar", "P4a ns_tools", "P4a ipi", "P4a term", "P6"} | {f"P4{x} {p}" for x in "bc" for p in MEASURED}),
        ("같은 행이 다시 나오고 그쪽이 먼저 끝남 (건강)", m_repeat, set()), ("그룹 기록의 agent 가 다름", m_badagent, {"P1e"}),
        ("이전 실행 기록이 섞임", m_stale, {"P1c"}), ("runs.log 에 기동 줄 없음", lambda st: st.update(start_line=False), {"P1c"}), ("exp 디렉토리 둘 (재기동 — 최신 것은 표가 없다)", lambda st: st["exps"].append("exp_002"), {"P1c", "P5a", "P5c", "P5d"}),
        ("배치 재시도", lambda st: st.update(log_extra="❌ NeMo-Gym batch did not complete prompt groups [1]; retrying in 2.0s\n"), {"P1d"}),
        ("배치 작업 실패 (배치 소실)", lambda st: st.update(log_extra="[AsyncTrajectoryCollector] nemo_gym batch worker FAILED (failure 1, tolerating 3)\n"), {"P1d"}),
        ("그룹 기록 쓰기 실패", lambda st: st.update(log_extra="⚠️ rollout group log write failed: OSError(28)\n"), {"P1d"}),
        ("rc 줄 둘 (재기동)", lambda st: st.update(rc=[1, 0]), {"P1a"}), ("rc 1", lambda st: st.update(rc=[1]), {"P1a"}),
        ("실패 대체 행", tbl("calendar_simple_agent", lambda r: r.update(_ng_failure_class="x")), {"P5b"}),
        ("보상 없는 행", tbl("structured_outputs_v4_simple_agent", lambda r: r.update(reward=None)), {"P5b"}),
        ("도구 요청 시간 초과", tbl("ns_tools_simple_agent", lambda r: r.update(tool_request_timeout_count=1)), {"P5c"}),
        ("sandbox 연결 실패 (실제 꼴 — 문자열 출력)", tbl("ns_tools_simple_agent", lambda r: r["response"]["output"].__setitem__(2, {"type": "function_call_output", "output": "Client timed out\n"})), {"P5c"}),
        ("sandbox 연결 오류 출력", tbl("ns_tools_simple_agent", lambda r: r["response"]["output"].__setitem__(2, {"type": "function_call_output", "output": "Error connecting to sandbox"})), {"P5c"}),
        ("도구 출력이 dict 오류", tbl("ns_tools_simple_agent", lambda r: r["response"]["output"].__setitem__(2, {"type": "function_call_output", "output": json.dumps({"error": "boom"})})), {"P5c"}),
        ("모델 코드의 실행 시간 초과 (건강 — 기록만)", tbl("ns_tools_simple_agent", lambda r: r["response"]["output"].__setitem__(2, {"type": "function_call_output", "output": "Execution timed out after 10 seconds\n"})), set()),
        ("judge 사용", tbl("ns_tools_simple_agent", lambda r: r["delegated_response"].update(judge_evaluations=[{"x": 1}])), {"P5c"}),
        ("도구 출력 없음", lambda st: [r.update(response={"output": []}) for r in st["tables"]["ns_tools_simple_agent"]], {"P5c"}),
        ("terminus 실효 문턱 0.9", m_term09, {"P5d"}), ("terminus 0.7 ~ 0.9 구간 행 없음", m_termnobetween, {"P5d"}),
        ("terminus 서버 로그 문턱 0.9", lambda st: st["gym"].__setitem__(T, "INFO terminus_judge verify | uuid=1 string_similarity=0.7500 threshold=0.9\n"), {"P5d"}),
        ("terminus 표 없음", lambda st: st["tables"].pop("terminus_judge_string_only_simple_agent"), {"P5a", "P5d"}),
        ("calendar 재호출", tbl("calendar_simple_agent", lambda r: r["response"]["output"].append({"type": "reasoning"})), {"P5e"}),
        ("IPI 요청 상한 32768", tbl("indirect_prompt_injection_simple_agent", lambda r: r["responses_create_params"].update(max_output_tokens=32768)), {"P5f"}),
        ("agent 표 없음", lambda st: st["tables"].pop("structured_outputs_v4_simple_agent"), {"P5a"}),
        ("sandbox 통신 오류 로그 (버린 그룹에서만 났다고 가정 — 표는 건강)", lambda st: st["gym"].__setitem__("ns_tools.log", "(ns_tools) WARNING:nemo_skills.code_execution.sandbox:Sandbox communication error for session ab: All connection attempts failed\n"), {"P5g"}),
        ("도구 구현의 예외 로그", lambda st: st["gym"].__setitem__("ns_tools.log", "(ns_tools) ERROR:nemo_skills.mcp.servers.python_tool:Unexpected error during stateful_python_code_exec\n"), {"P5g"}),
        ("도구 실행 예외 로그", lambda st: st["gym"].__setitem__("ns_tools.log", "(ns_tools) ERROR:__main__:Error executing tool x: boom\n"), {"P5g"}),
        ("도구 요청 시간 초과 로그", lambda st: st["gym"].__setitem__("ns_tools.log", "(ns_tools) WARNING:__main__:Request timeout executing tool x: t\n"), {"P5g"}),
        ("Gym 로그 없음", lambda st: st["gym"].clear(), {"P5g"}),
        ("KL 0.0025", lambda st: st["tb"]["train/gen_kl_error"].__setitem__(2, 0.0025), {"P2a"}), ("KL NaN", lambda st: st["tb"]["train/gen_kl_error"].__setitem__(2, float("nan")), {"P2a"}),
        ("마지막 step 없음", lambda st: (st["tb"]["train/gen_kl_error"].pop(5), st["tb"]["train/lr"].pop(5), st["tb"]["train/num_masked_seqs_by_logprob_error"].pop(5), st["log_steps"].pop()), {"P1b", "P2a", "P2b", "P2c"}),
        ("logprob 필터 10", lambda st: st["tb"]["train/num_masked_seqs_by_logprob_error"].__setitem__(1, 10.0), {"P2b"}),
        ("lr 3e-6 시작", lambda st: st["tb"]["train/lr"].__setitem__(1, 3e-6), {"P2c"}),
        ("lr 이 부모 값 1e-6 으로 감", lambda st: st["tb"]["train/lr"].update({2: 4e-7, 3: 7e-7, 4: 1e-6, 5: 1e-6}), {"P2c"}),
    ]
    okc = 0
    for name, mut, expect in cases:
        d = os.path.join(a.dir, "case")
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        run, ref, tbj = _synth(d, mut)
        res, verdict = analyze(run, ref, 5, 24, None, tb_json=tbj, quiet=True)
        failed = {cid for cid, ok, _ in res if not ok}
        # 기준 이름의 앞머리로 맞춘다 ("P4b ipi_hf …" 는 "P4b ipi" 와 다르다 — 이름 뒤가 공백일 때만 같은 기준이다)
        short = {max((e for e in expect if cid == e or cid.startswith(e + " ")), key=len, default=cid) for cid in failed}
        want_v = "PASS" if not expect else ("판정 불가" if expect == {"P3"} else "FAIL")
        good = short == expect and verdict == want_v
        okc += good
        print(f"[{'OK' if good else '어긋남'}] {name}: 판정 {verdict} · 실패한 기준 {sorted(short) or '없음'} · 기대 {sorted(expect) or '없음'}")
    shutil.rmtree(os.path.join(a.dir, "case"), ignore_errors=True)
    print(f"음성 대조: {okc}/{len(cases)} 기대대로")
    return 0 if okc == len(cases) else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--blend", required=True); b.add_argument("--val", required=True); b.add_argument("--profile", required=True)
    b.add_argument("--out", required=True); b.add_argument("--seed", type=int, default=20261211)
    an = sub.add_parser("analyze")
    an.add_argument("--run", required=True); an.add_argument("--ref", required=True)
    an.add_argument("--since", type=float, default=None, help="기동 epoch 초 (기본: runs.log 기동 줄의 시각) — 이보다 앞선 그룹 기록이 있으면 FAIL")
    an.add_argument("--steps", type=int, default=5); an.add_argument("--prompts", type=int, default=24)
    an.add_argument("--tb-json", help="자체 시험 전용 — TensorBoard 대신 읽는 JSON")
    st = sub.add_parser("selftest")
    st.add_argument("dir")
    a = ap.parse_args()
    return {"build": cmd_build, "analyze": cmd_analyze, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main() or 0)
