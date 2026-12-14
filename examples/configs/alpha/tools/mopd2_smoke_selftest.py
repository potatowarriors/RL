"""MOPD2 판정 (judge_mopd2_smoke.py → analyze_mopd_smoke.py) 의 음성 대조 — 합성 덤프 · 합성 드라이버 로그, CPU.

실제 덤프 형식 (필드마다 배치 차원 1 로 감싸고 파일 안 최대 길이로 0 패딩, input_lengths 가 실제 길이) 으로 건강한 입력 하나와 결함을 하나씩 넣은
입력을 만들고, 실제 판정과 같은 명령 (judge_mopd2_smoke.build_args) 으로 돌려 종료 코드와 FAIL 줄의 사유를 대조한다. 결함 입력이 다른 사유로
FAIL 하면 대조 실패로 센다 (FAIL · INSUFFICIENT 줄마다 그 경우에 허용한 사유여야 한다).

  $NRL_ROOT/clean_run.sh $NRL_ROOT/venv-driver/bin/python -I examples/configs/alpha/tools/mopd2_smoke_selftest.py <빈 디렉토리> \
      [--routing <mopd_blends>/mopd2_v1.routing.yaml] </dev/null
종료 코드 0 = 전부 기대대로.
"""

import argparse
import copy
import json
import os
import random
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_general_blend as G  # noqa: E402
import build_mopd2_blend as B  # noqa: E402
import judge_mopd2_smoke as J  # noqa: E402

DRIVER_IP, TRAIN_IP = "10.9.9.4", "10.9.9.2"
IF, CAL, SO4 = "instruction_following_simple_agent", "calendar_simple_agent", "structured_outputs_v4_simple_agent"
IPI, WPA = "indirect_prompt_injection_simple_agent", "workplace_assistant_simple_agent"
MCQA, CODE, NST = "mcqa_simple_agent", "code_gen_simple_agent", "ns_tools_simple_agent"
SWE = "swe_pivot_single_step_tool_use_with_argument_comparison_agent"
ALIAS = {"general": IF, "mixed": CAL, "workplace": WPA, "self": MCQA}  # teacher 액터 이름에 쓰이는 대표 agent


def gap(rng, kind, p):
    if kind == "noise":
        return rng.gauss(-0.0015, 0.045)
    if kind == "student":  # 학생 가중치를 올린 teacher — 잡음 수준
        return rng.gauss(-0.0015, 0.04)
    if kind == "biased":
        return rng.gauss(-0.05, 0.045)
    if kind == "loud":
        return rng.gauss(0.0, 0.25)
    if kind == "uniform":  # 균등 분포 teacher — 전부 clip
        return -5.0
    if kind == "zero":
        return 0.0
    x = rng.gauss(-0.005, 0.03) if p >= -0.01 else rng.gauss(-0.3, 0.5)  # real
    return max(-5.0, min(5.0, x))


def make_row(rng, agent, kind, gens, bodies=(), n_prompt=40, slm=1.0):
    """gens: 턴별 생성 토큰 수. bodies: 턴 사이 도구 응답 본문 토큰 목록 (len = len(gens) − 1)."""
    ids, mask, adv, prev, gen = [], [], [], [], []

    def ctx(tokens):
        ids.extend(tokens)
        for arr in (mask, adv, prev, gen):
            arr.extend([0] * len(tokens) if arr is mask else [0.0] * len(tokens))

    ctx([rng.randrange(100, 900) for _ in range(n_prompt)])
    for i, n in enumerate(gens):
        for _ in range(n):
            p = rng.uniform(-0.01, 0.0) if rng.random() < 0.4 else -rng.uniform(0.05, 3.0)
            ids.append(rng.randrange(100, 900))
            mask.append(1)
            prev.append(p)
            gen.append(p + rng.gauss(0.0, 0.02))
            adv.append(gap(rng, kind, p))
        if i < len(gens) - 1:
            ctx([3, 2] + [12] + list(bodies[i]) + [13] + [3, 2, 500, 501])
    return {"agent": agent, "ids": ids, "mask": mask, "adv": adv, "prev": prev, "gen": gen, "slm": slm}


def healthy(rng, tok):
    ok = tok('{"status": "success", "id": "00000042"}', add_special_tokens=False)["input_ids"]

    def multi(agent, kind, calls, glen=60):
        return make_row(rng, agent, kind, [glen] * calls, [ok] * (calls - 1))

    steps = []
    for step in range(3):
        rows = [make_row(rng, IF, "real", [150]) for _ in range(14)]
        rows += [make_row(rng, CAL, "real", [120]) for _ in range(6)]
        rows += [make_row(rng, SO4, "real", [80]) for _ in range(6)]
        rows += [multi(IPI, "real", rng.choice([2, 3, 4])) for _ in range(6)]
        rows += [multi(WPA, "real", rng.choice([3, 4, 5, 6])) for _ in range(7)] + [make_row(rng, WPA, "real", [80])]  # 8 중 1 은 도구 없이 답함
        rows += [make_row(rng, MCQA, "noise", [200]) for _ in range(8)]
        rows += [make_row(rng, CODE, "noise", [400]) for _ in range(6)]
        rows += [multi(NST, "noise", rng.choice([1, 2, 5]), 80) for _ in range(2)]
        if step == 0:
            rows += [make_row(rng, SWE, "noise", [450], n_prompt=56800) for _ in range(2)]
        rng.shuffle(rows)
        steps.append(rows)
    return steps


def write_dumps(d, steps):
    os.makedirs(d, exist_ok=True)
    idx = 0
    for i, rows in enumerate(steps, 1):
        width = max(len(r["ids"]) for r in rows if len(r["ids"]) < 48000)  # 긴 행은 제 길이로 둔다 (파일 크기)
        with open(os.path.join(d, f"train_data_step{i}.jsonl"), "w") as f:
            for r in rows:
                pad = max(width - len(r["ids"]), 0)
                f.write(json.dumps({
                    "agent_ref": [{"type": "responses_api_agents", "name": r["agent"]}], "content": [["", ""]], "rewards": [0.0],
                    "input_lengths": [len(r["ids"])], "token_ids": [r["ids"] + [0] * pad], "token_loss_mask": [r["mask"] + [0] * pad],
                    "sample_loss_mask": [r["slm"]], "advantages": [r["adv"] + [0.0] * pad],
                    "generation_logprobs": [r["gen"] + [0.0] * pad], "prev_logprobs": [r["prev"] + [0.0] * pad], "idx": idx}) + "\n")
                idx += 1


def identity_spec():
    """teacher 별 (pid, 적재 경로) — 건강한 상태."""
    return {name: {"pid": 101 + i, "loaded": [B.TEACHERS[name]], "actor": True} for i, name in enumerate(("general", "mixed", "workplace", "self"))}


def write_identity(d, spec, routing, config_line=True):
    cache = "/c/mcore_ckpt/model_"
    lines = ["Final config:", f"MasterConfig(policy={{'model_name': '{B.TEACHERS['self']}'}}, on_policy_distillation=OnPolicyDistillationConfig(enabled=True, "
             f"teacher_model_by_agent_name={routing!r}, strict_agent_name_match=True), cluster={{'num_nodes': 6}})"] if config_line else []
    lines += [f"(MegatronPolicyWorker[rank={r}] pid={2000 + r}, ip={TRAIN_IP}) successfully loaded checkpoint from "
             f"{cache}{B.TEACHERS['self'].replace('/', '_')} [ t 0/1, p 0/1 ] at iteration 0" for r in range(8)]  # 학생 워커 — 같은 경로, 다른 노드
    actors = []
    for name, s in spec.items():
        for path in s["loaded"]:
            lines.append(f"\x1b[36m(MegatronPolicyWorker pid={s['pid']})\x1b[0m   successfully loaded checkpoint from {cache}{path.replace('/', '_')} "
                         "[ t 0/1, p 0/1 ] at iteration 0")
        if s["actor"]:
            actors.append({"name": f"teacher_{ALIAS[name]}-0-0", "pid": s["pid"], "node_ip": DRIVER_IP, "class": "MegatronPolicyWorker"})
    log, act = os.path.join(d, "driver.log"), os.path.join(d, "actors.json")
    open(log, "w").write("\n".join(lines) + "\n")
    json.dump(actors, open(act, "w"))
    return log, act


def rows_of(steps, agent):
    return [r for rows in steps for r in rows if r["agent"] == agent]


def regap(rng, r, kind):
    r["adv"] = [gap(rng, kind, p) if m else 0.0 for m, p in zip(r["mask"], r["prev"])]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--routing", default=f"{G.AB}/mopd_blends/mopd2_v1.routing.yaml")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    if os.path.exists(a.out) and os.listdir(a.out):
        raise SystemExit(f"{a.out} is not empty")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(B.TEACHERS["self"], trust_remote_code=True)
    err = tok("Error executing tool 'company_directory_find_email_address': 'NoneType' object is not subscriptable", add_special_tokens=False)["input_ids"]
    routing = yaml.safe_load(open(a.routing))
    base = healthy(random.Random(20261214), tok)

    # (이름, 행 변형, 신원 변형, 인자 변형, 기대 rc, 허용 사유)
    cases = []

    def case(name, rc, allow, rows=None, ident=None, args=None, mode="ms1", run_routing=None):
        cases.append((name, rc, allow, rows, ident, args, mode, run_routing))

    def drop_pair(flag, value=None):
        def f(args):
            out, i, done = [], 0, False
            while i < len(args):
                if args[i] == flag and not done and (value is None or args[i + 1] == value):
                    i += 2
                    done = True
                    continue
                out.append(args[i])
                i += 1
            assert done, flag
            return out
        return f

    def each(agent, fn):
        def f(steps, rng):
            for r in rows_of(steps, agent):
                fn(rng, r)
        return f

    def replace_rows(agent, maker):
        def f(steps, rng):
            for rows in steps:
                for i, r in enumerate(rows):
                    if r["agent"] == agent:
                        rows[i] = maker(rng)
        return f

    case("건강", 0, [])
    case("건강 (ms2 방식 · 긴 행 없음)", 0, [], rows=lambda s, rng: [rows.__setitem__(slice(None), [r for r in rows if r["agent"] != SWE]) for rows in s], mode="ms2")
    case("self 슬롯 편향 (teacher ≠ 학생 시작점)", 1, ["잡음 슬롯", "긴 샘플"],
         rows=lambda s, rng: [regap(rng, r, "biased") for ag in (MCQA, CODE, NST, SWE) for r in rows_of(s, ag)])
    case("self 슬롯 잡음 과다", 1, ["잡음 슬롯", "긴 샘플"], rows=lambda s, rng: [regap(rng, r, "loud") for ag in (MCQA, CODE, NST, SWE) for r in rows_of(s, ag)])
    case("mixed teacher 가 학생 수준 (신원은 정상)", 2, ["잡음 바닥"], rows=lambda s, rng: [regap(rng, r, "student") for ag in (CAL, SO4, IPI) for r in rows_of(s, ag)])
    case("mixed teacher 가 학생 경로를 올림", 1, ["잡음 바닥", "routing 과 다른 경로"],
         rows=lambda s, rng: [regap(rng, r, "student") for ag in (CAL, SO4, IPI) for r in rows_of(s, ag)],
         ident=lambda sp: sp["mixed"].update(loaded=[B.TEACHERS["self"]]))
    case("workplace teacher 손상 (균등 분포)", 1, ["teacher logprob 손상"], rows=each(WPA, lambda rng, r: regap(rng, r, "uniform")))
    case("general ↔ mixed teacher 뒤바뀜", 1, ["routing 과 다른 경로"],
         ident=lambda sp: (sp["general"].update(loaded=[B.TEACHERS["mixed"]]), sp["mixed"].update(loaded=[B.TEACHERS["general"]])))
    case("self teacher 가 general 경로를 올림", 1, ["routing 과 다른 경로"], ident=lambda sp: sp["self"].update(loaded=[B.TEACHERS["general"]]))
    case("workplace teacher 가 경로 둘을 올림", 1, ["routing 과 다른 경로"],
         ident=lambda sp: sp["workplace"].update(loaded=[B.TEACHERS["workplace"], B.TEACHERS["self"]]))
    case("teacher 적재 줄 하나 없음", 1, ["신원 증거 부족"], ident=lambda sp: sp["workplace"].update(loaded=[]))
    case("teacher 액터 셋뿐", 1, ["신원 증거 부족"], ident=lambda sp: sp["mixed"].update(actor=False))
    case("레시피가 calendar 를 학생 자신에게 보냄 (경로 집합은 같다)", 1, ["런이 쓴 라우팅이"], run_routing=lambda r: dict(r, **{CAL: B.TEACHERS["self"]}))
    case("레시피에 workplace agent 없음", 1, ["런이 쓴 라우팅이"], run_routing=lambda r: {k: v for k, v in r.items() if k != WPA})
    case("드라이버 로그에 설정 줄 없음", 1, ["라우팅 (teacher_model_by_agent_name) 을 읽지 못했다"], run_routing=lambda r: None)
    case("레시피에 블렌드 밖 agent 가 더 있음 (허용)", 0, [], run_routing=lambda r: dict(r, extra_unused_agent=B.TEACHERS["general"]))
    case("신원 인자 없음 (잡음 슬롯이 있어도 필수)", 1, ["신원 검사에는"], args=lambda x: drop_pair("--teacher-actors")(drop_pair("--driver-log")(x)))
    case("신원 인자 하나만", 1, ["신원 검사에는"], args=drop_pair("--teacher-actors"))
    case("신원 끔 (--no-identity, 문서화된 유일한 끄기)", 0, [], args=lambda x: drop_pair("--teacher-actors")(drop_pair("--driver-log")(x)) + ["--no-identity"])
    case("routing 에 없는 agent", 1, ["routing 에 없는 agent"], rows=lambda s, rng: s[0].append(make_row(rng, "mystery_agent", "noise", [50])))
    case("단일 턴 agent 가 두 번 생성 (가드 실패)", 1, ["생성 구간이 상한"],
         rows=lambda s, rng: s[1].append(make_row(rng, CODE, "noise", [300, 200], [[700, 701]])))
    case("마스킹된 행의 가드 실패도 센다", 1, ["생성 구간이 상한"],
         rows=lambda s, rng: s[1].append(make_row(rng, MCQA, "noise", [100, 100], [[700, 701]], slm=0.0)))
    case("workplace 7 스텝 (상한 6)", 1, ["생성 구간이 상한"], rows=lambda s, rng: s[2].append(make_row(rng, WPA, "real", [50] * 7, [[700, 701]] * 6)))
    case("workplace 도구 미실행", 1, ["도구가 실행되지 않는다"], rows=replace_rows(WPA, lambda rng: make_row(rng, WPA, "real", [200])))
    case("IPI 도구 미실행", 1, ["도구가 실행되지 않는다"], rows=replace_rows(IPI, lambda rng: make_row(rng, IPI, "real", [200])))
    case("workplace 도구 응답이 전부 오류", 1, ["오류만 돌려준다"], rows=replace_rows(WPA, lambda rng: make_row(rng, WPA, "real", [60] * 4, [err] * 3)))
    case("workplace 행 부족", 1, ["판정 불가"], rows=lambda s, rng: [rows.__setitem__(slice(None), [r for j, r in enumerate(rows) if r["agent"] != WPA or j % 9 == 0]) for rows in s])
    case("workplace 생성 토큰 부족", 1, ["생성 토큰"], rows=replace_rows(WPA, lambda rng: make_row(rng, WPA, "real", [8, 8], [[700, 701]])))
    case("--tool-agent 인데 토크나이저 없음", 1, ["--tokenizer 가 필요"], args=drop_pair("--tokenizer"))
    case("실제 슬롯 하나를 인자에서 뺌", 1, ["어디에도 없다"], args=drop_pair("--real-slot", B.TEACHERS["workplace"]))
    case("모르는 agent 의 턴 상한", 1, ["routing 에 없다"], args=lambda x: x + ["--turn-cap", "no_such_agent=3"])
    case("긴 행 없음 (ms1)", 1, ["인 샘플이 없다"], rows=lambda s, rng: [rows.__setitem__(slice(None), [r for r in rows if r["agent"] != SWE]) for rows in s])
    case("긴 행의 teacher 점수 0", 1, ["긴 샘플"], rows=each(SWE, lambda rng, r: regap(rng, r, "zero")))
    case("마스킹 행 2%", 1, ["sample_loss_mask"], rows=lambda s, rng: [r.update(slm=0.0) for r in rows_of(s, IF)[:4]])

    bad = 0
    for n, (name, want, allow, rows_fn, ident_fn, args_fn, mode, rr_fn) in enumerate(cases):
        d = os.path.join(a.out, f"c{n:02d}")
        steps, spec, rng = copy.deepcopy(base), identity_spec(), random.Random(1000 + n)
        if rows_fn:
            rows_fn(steps, rng)
        if ident_fn:
            ident_fn(spec)
        write_dumps(d, steps)
        used = rr_fn(dict(routing)) if rr_fn else dict(routing)
        log, act = write_identity(d, spec, used, config_line=used is not None)
        args = J.build_args(mode, a.routing, log, act, DRIVER_IP, [os.path.join(d, "train_data_step[1-3].jsonl")])
        if args_fn:
            args = args_fn(args)
        p = subprocess.run([sys.executable, "-I", os.path.join(HERE, "analyze_mopd_smoke.py")] + args, capture_output=True, text=True)
        open(os.path.join(d, "out.txt"), "w").write(p.stdout + "\n--- stderr\n" + p.stderr)
        flagged = [ln for ln in p.stdout.splitlines() if ln.startswith(("FAIL", "INSUFFICIENT"))]
        stray = [ln for ln in flagged if not any(x in ln for x in allow)]
        primary = not allow or any(allow[-1] in ln or allow[0] in ln for ln in flagged)
        ok = p.returncode == want and not stray and primary
        bad += not ok
        print(f"[{'OK' if ok else 'BAD'}] {name}: rc {p.returncode} (기대 {want}) · 줄 {len(flagged)}" + ("" if ok else f" · 벗어난 줄 {stray[:3]} · stderr {p.stderr[-300:]!r}"))
        if ok and not a.keep:
            for fn in os.listdir(d):
                if fn.startswith("train_data_step"):
                    os.remove(os.path.join(d, fn))
    print(f"selftest: {len(cases) - bad}/{len(cases)} 기대대로 (routing {a.routing}, agent {len(routing)})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
