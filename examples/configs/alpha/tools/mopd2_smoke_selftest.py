"""MOPD2 판정 (judge_mopd2_smoke.py → analyze_mopd_smoke.py) 의 음성 대조 — 합성 덤프 · 합성 드라이버 로그, CPU.

실제 덤프 형식 (필드마다 배치 차원 1 로 감싸고 파일 안 최대 길이로 0 패딩, input_lengths 가 실제 길이) 으로 건강한 입력 하나와 결함을 하나씩 넣은
입력을 만들고, 실제 판정과 같은 명령 (judge_mopd2_smoke.build_args) 으로 돌려 종료 코드와 FAIL 줄의 사유를 대조한다. 결함 입력이 다른 사유로
FAIL 하면 대조 실패로 센다 (FAIL · INSUFFICIENT 줄마다 그 경우에 허용한 사유여야 한다).

  $NRL_ROOT/clean_run.sh $NRL_ROOT/venv-driver/bin/python -I examples/configs/alpha/tools/mopd2_smoke_selftest.py <빈 디렉토리> \
      [--routing <mopd_blends>/mopd2_v1.routing.yaml] [--routing-swe <mopd_blends>/mopd2_swe_v1.routing.yaml] </dev/null
종료 코드 0 = 전부 기대대로.

teacher 다섯 변형 (SWE teacher, 결정 117) 의 사례는 이름이 "다섯 teacher" 로 시작하고 --routing-swe 의 라우팅 · 다섯 teacher 의 건강한 입력으로 돈다
(swe_pivot 행이 실제 슬롯). 그 라우팅 파일이 없으면 건너뛰지 않고 실패한다. 나머지 사례는 teacher 넷 그대로다.
"""

import argparse
import copy
import json
import os
import random
import struct
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_mopd_smoke as A  # noqa: E402
import build_general_blend as G  # noqa: E402
import build_mopd2_blend as B  # noqa: E402
import judge_mopd2_smoke as J  # noqa: E402

DRIVER_IP, TRAIN_IP = "10.9.9.4", "10.9.9.2"
IF, CAL, SO4 = "instruction_following_simple_agent", "calendar_simple_agent", "structured_outputs_v4_simple_agent"
IPI, WPA = "indirect_prompt_injection_simple_agent", "workplace_assistant_simple_agent"
MCQA, CODE, NST = "mcqa_simple_agent", "code_gen_simple_agent", "ns_tools_simple_agent"
SWE = "swe_pivot_single_step_tool_use_with_argument_comparison_agent"
ALIAS = {"general": IF, "mixed": CAL, "workplace": WPA, "self": MCQA, "swe": SWE}  # teacher 액터 이름에 쓰이는 대표 agent
T5 = B.TEACHERS_SWE  # teacher 다섯 (넷 + swe) — 넷의 경로는 B.TEACHERS 와 같다


def gap(rng, kind, p):
    """teacher − 학생 차이. teacher logprob (= 차이 + 학생 logprob p) 은 음수여야 한다 — 실제 덤프에서 양수는 0 건이다 (mopd1/s3 12.5M 토큰).

    학생 확신 토큰 (p ≥ −0.01) 은 teacher 도 확신한다고 본다 (차이 = p 의 ±50%). 그 밖의 토큰은 종류별 분포:
    noise · student 는 ms1b 의 학생 가중치 teacher 수준, general 은 평균 |차이| 0.20 (mopd1/s3 step 118~120 의 IF 0.2002), real 은 0.28.
    """
    if kind == "uniform":  # 균등 분포 teacher — 전부 clip
        return -5.0
    if kind == "zero":
        return 0.0
    if kind == "biased":
        x = rng.gauss(-0.05, 0.045)
    elif p >= -0.01:
        x = p * (rng.uniform(0.5, 1.5) - 1.0)
    elif kind == "noise":
        x = rng.gauss(-0.0015, 0.045)
    elif kind == "student":  # 학생 가중치를 올린 teacher — 잡음 수준
        x = rng.gauss(-0.0015, 0.04)
    elif kind == "loud":
        x = rng.gauss(0.0, 0.25)
    elif kind == "general":
        x = rng.gauss(-0.2, 0.36)
    else:  # real
        x = rng.gauss(-0.3, 0.5)
    return max(-5.0, min(x, -p - 1e-4))


def make_row(rng, agent, kind, gens, bodies=(), n_prompt=40, slm=1.0, reward=0.0):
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
    return {"agent": agent, "ids": ids, "mask": mask, "adv": adv, "prev": prev, "gen": gen, "slm": slm, "reward": reward}


BODY_TEXT = {  # 실제 롤아웃 (p0_measure/wpa/val_mopd1 · mixed/s1b_1211) 의 도구 응답 본문 형식 그대로
    "ok_w": '{"output":{"status":"success","id":"00000042"}}',
    "ok_i": '{"output":"{\\"property_id\\": \\"PROP-101\\", \\"name\\": \\"Maple Street Condo\\"}"}',
    "ok_n": "29",
    "err_w": '{"output":"Error executing tool \'company_directory_find_email_address\': \'NoneType\' object is not subscriptable"}',
    "err_i": '{"output":"Unknown tool: get_praticurse"}',
    "http": '{"detail":"Session not initialized. Please call seed_session first."}',
    "raw": "Error executing tool 'company_directory_find_email_address': 'NoneType' object is not subscriptable",
    "text": "customer list: 3 items found",
    "stdout": "Total placed: (0, [(6, 7), (0, 5), (2, 7)])",
    # 형식은 정상인데 내용이 실패 — 도구가 값으로 돌려준 실패 (검토 3 단계 N6, 실제 롤아웃의 본문)
    "soft_w": '{"output":"Field \'inbox/outbox,sender/recipient\' not found. Available fields: email_id, inbox/outbox, sender/recipient, subject"}',
    "soft_i": '{"output":"{\\"error\\": \\"Property PROM-101 not found.\\"}"}',
    "plain500": "Internal Server Error",
    "dead_n": '{"error": "[Errno 111] Connection refused"}',
}


def bodies(tok):
    """본문 문자열 → 토큰 목록. 템플릿은 <tool_response> 와 본문 사이에 줄바꿈을 둔다."""
    return {k: tok("\n" + v + "\n", add_special_tokens=False)["input_ids"] for k, v in BODY_TEXT.items()}


def healthy(rng, tok, five=False):
    """five = teacher 다섯 변형: swe_pivot 행이 SWE teacher (실제 슬롯) 의 행이다 — 매 step 6 행 (블렌드 3.6% 의 64 행 축소판), 긴 행 없음."""
    bd = bodies(tok)

    def multi(agent, kind, calls, glen=60, ok="ok_w", err=None, rate=0.0):
        # 건강한 런에도 모델의 잘못된 호출로 오류 응답이 섞인다 (학생 실측 workplace 4.8% · IPI 1.9%)
        return make_row(rng, agent, kind, [glen] * calls, [bd[err] if err and rng.random() < rate else bd[ok] for _ in range(calls - 1)])

    steps = []
    for step in range(3):
        rows = [make_row(rng, IF, "general", [150]) for _ in range(14)]
        rows += [make_row(rng, CAL, "real", [120]) for _ in range(6)]
        rows += [make_row(rng, SO4, "real", [80]) for _ in range(6)]
        rows += [multi(IPI, "real", rng.choice([2, 3, 4]), ok="ok_i", err="err_i", rate=0.02) for _ in range(6)]
        rows += [multi(WPA, "real", rng.choice([3, 4, 5, 6]), err="err_w", rate=0.05) for _ in range(7)] + [make_row(rng, WPA, "real", [80])]  # 8 중 1 은 도구 없이 답함
        rows += [make_row(rng, MCQA, "noise", [200]) for _ in range(8)]
        rows += [make_row(rng, CODE, "noise", [400]) for _ in range(6)]
        rows += [multi(NST, "noise", rng.choice([1, 2, 5]), 80, ok="ok_n") for _ in range(2)]
        if five:
            rows += [make_row(rng, SWE, "real", [200], n_prompt=3000) for _ in range(6)]
        elif step == 0:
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
                    "agent_ref": [{"type": "responses_api_agents", "name": r["agent"]}], "content": [["", ""]], "rewards": [r.get("reward", 0.0)],
                    "input_lengths": [len(r["ids"])], "token_ids": [r["ids"] + [0] * pad], "token_loss_mask": [r["mask"] + [0] * pad],
                    "sample_loss_mask": [r["slm"]], "advantages": [r["adv"] + [0.0] * pad],
                    "generation_logprobs": [r["gen"] + [0.0] * pad], "prev_logprobs": [r["prev"] + [0.0] * pad], "idx": idx}) + "\n")
                idx += 1


def identity_spec(five=False):
    """teacher 별 (pid, 적재 경로) — 건강한 상태."""
    names = ("general", "mixed", "workplace", "self") + (("swe",) if five else ())
    spec = {name: {"pid": 101 + i, "loaded": [T5[name]], "actor": True} for i, name in enumerate(names)}
    if five:  # 새 teacher 슬롯: 이 런이 변환해 캐시를 쓴 줄 (같은 pid) + 그 그룹의 채점 줄 (덤프의 swe 행 18 보다 많다 — 뒤 step 의 수집분)
        spec["swe"].update(saved=[T5["swe"]], scored=40)
    return spec


def write_identity(d, spec, routing, data_path, config_line=True, extra_lines=(), logdir="same"):
    cache = "/c/mcore_ckpt/model_"
    # 실제 로그 (mopd1/s3.log:23): "📊 Using log directory: <log_dir>/exp_NNN" — 덤프가 쌓이는 디렉토리다. examples/nemo_gym/run_grpo_nemo_gym.py:148 이 찍는다 (실제 로그에서는 Final config 앞 — 판정기는 순서를 보지 않는다).
    #   설정 줄을 뺀 사례에서도 이 줄은 남긴다 (고장 하나만 넣는다)
    logdir_line = [] if logdir is None else [f"📊 Using log directory: {d if logdir == 'same' else logdir}"]
    lines = ["Final config:", f"MasterConfig(policy={{'model_name': '{B.TEACHERS['self']}'}}, data={{'shuffle': True, 'train': [{{'data_path': '{data_path}', "
             f"'dataset_name': 'NemoGymDataset'}}], 'validation': [{{'data_path': '/v/val.jsonl'}}]}}, on_policy_distillation=OnPolicyDistillationConfig(enabled=True, "
             f"teacher_model_by_agent_name={routing!r}, strict_agent_name_match=True), cluster={{'num_nodes': 6}})"] if config_line else []
    lines += logdir_line + list(extra_lines)
    lines += [f"(MegatronPolicyWorker[rank={r}] pid={2000 + r}, ip={TRAIN_IP}) successfully loaded checkpoint from "
             f"{cache}{B.TEACHERS['self'].replace('/', '_')} [ t 0/1, p 0/1 ] at iteration 0" for r in range(8)]  # 학생 워커 — 같은 경로, 다른 노드
    actors = []
    for name, s in spec.items():
        # 실제 로그 (mopd2/s1.log:2178): 변환한 teacher 는 적재 줄 앞에 같은 pid 로 저장 줄을 남긴다. 캐시가 있던 teacher (self) 는 적재 줄뿐이다
        for path in s.get("saved", ()):
            lines.append(f"\x1b[36m(MegatronPolicyWorker pid={s.get('saved_pid', s['pid'])})\x1b[0m   successfully saved checkpoint from iteration       0 to "
                         f"{cache}{path.replace('/', '_')} [ t 1/1, p 1/1 ]")
        # 실제 로그 (mopd2/s1.log): 수집기가 샘플마다 teacher 그룹 이름 (= 액터 alias) 으로 채점 줄을 찍는다
        lines += [f"\x1b[36m(AsyncTrajectoryCollector pid=611340, ip={TRAIN_IP})\x1b[0m [teacher_logprob] group={ALIAS[name]} samples=1 lock_wait=0.00s inference=0.43s"
                  ] * s.get("scored", 0)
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
    ap.add_argument("--routing-swe", default=f"{G.AB}/mopd_blends/mopd2_swe_v1.routing.yaml", help="teacher 다섯 변형의 라우팅 (\"다섯 teacher\" 사례가 쓴다)")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--only", help="이름에 이 문자열이 든 경우만 돌린다 (고칠 때의 빠른 확인용 — 기록하는 수치는 전체 실행)")
    a = ap.parse_args()
    if os.path.exists(a.out) and os.listdir(a.out):
        raise SystemExit(f"{a.out} is not empty")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(B.TEACHERS["self"], trust_remote_code=True)
    bd = bodies(tok)
    routing = yaml.safe_load(open(a.routing))
    base = healthy(random.Random(20261214), tok)
    routing5 = yaml.safe_load(open(a.routing_swe))  # 없으면 여기서 실패한다 (건너뛰지 않는다)
    base5 = healthy(random.Random(20261215), tok, five=True)

    # (이름, 행 변형, 신원 변형, 인자 변형, 기대 rc, 허용 사유)
    cases = []

    def case(name, rc, allow, rows=None, ident=None, args=None, mode="ms1", run_routing=None, data=None, log_lines=(), split=False, log_only=False, logdir="same",
             five=False):
        """allow[0] = 반드시 나와야 하는 사유, 나머지 = 함께 나와도 되는 사유. split = step 3 덤프를 둘째 디렉토리에 둔다. log_only = 덤프 없이 로그만.

        logdir = 드라이버 로그의 로그 디렉토리 줄: "same" 덤프 디렉토리 · 다른 경로 · None 줄 없음."""
        cases.append((name, rc, allow, rows, ident, args, mode, run_routing, data, log_lines, split, log_only, logdir, five))

    f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]  # noqa: E731 — 덤프의 보상은 float32 다
    n_ipi = sum(max(A.gen_runs(r["mask"]), 2) - 1 for r in rows_of(base, IPI))  # set_bodies 가 만드는 IPI 도구 응답 수

    def wpa_rows(n, pattern=lambda i: "ok_w", calls=4, glen=60):
        """workplace 행을 전부 걷어 내고 n 행을 새로 넣는다. pattern(i) = i 번째 도구 응답의 본문 이름."""
        def f(steps, rng):
            k = [0]

            def body():
                k[0] += 1
                return bd[pattern(k[0] - 1)]
            for rows in steps:
                rows[:] = [r for r in rows if r["agent"] != WPA]
            for j in range(n):
                steps[j % len(steps)].append(make_row(rng, WPA, "real", [glen] * calls, [body() for _ in range(calls - 1)]))
        return f

    def set_bodies(agent, name):
        def f(steps, rng):
            for rows in steps:
                for i, r in enumerate(rows):
                    if r["agent"] == agent:
                        calls = max(A.gen_runs(r["mask"]), 2)
                        rows[i] = make_row(rng, agent, "real" if agent != NST else "noise", [60] * calls, [bd[name]] * (calls - 1))
        return f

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
    case("mixed teacher 가 학생 수준 (신원은 정상)", 2, ["잡음 바닥", "실제 슬롯의 agent"], rows=lambda s, rng: [regap(rng, r, "student") for ag in (CAL, SO4, IPI) for r in rows_of(s, ag)])
    case("mixed teacher 가 학생 경로를 올림", 1, ["routing 과 다른 경로", "잡음 바닥", "실제 슬롯의 agent"],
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
    case("드라이버 로그에 설정 줄 없음", 1, ["라우팅 (teacher_model_by_agent_name) 을 읽지 못했다", "학습 데이터 경로를 읽지 못했다"], run_routing=lambda r: None)
    case("레시피에 블렌드 밖 agent 가 더 있음 (허용)", 0, [], run_routing=lambda r: dict(r, extra_unused_agent=B.TEACHERS["general"]))
    def zero_tail(rng, r, k=40, unsure=False):  # teacher 점수가 행보다 짧아 꼬리가 0 으로 채워짐: 차이 = −학생 logprob
        idx = [i for i, m in enumerate(r["mask"]) if m][-k:]
        for i in idx:
            if unsure:  # 검출 한계를 정확히 시험한다 — 꼬리 토큰을 전부 학생 불확실로 둔다
                r["prev"][i] = -rng.uniform(0.5, 3.0)
                r["gen"][i] = r["prev"][i] + rng.gauss(0.0, 0.02)
            r["adv"][i] = -r["prev"][i]

    def shift_pos(rng, r):  # teacher logprob 이 양수가 되는 어긋남
        for i in [i for i, m in enumerate(r["mask"]) if m][:20]:
            r["adv"][i] = 0.5 - r["prev"][i]

    def off_mask(rng, r):  # 생성 토큰 밖에 실린 점수
        for i in [i for i, m in enumerate(r["mask"]) if not m][:5]:
            r["adv"][i] = -0.3

    case("teacher 점수가 짧아 꼬리가 0 (workplace 6 행 · 40 토큰)", 1, ["0 으로 채워진 구간", "0 으로 채워진 토큰"],
         rows=lambda s, rng: [zero_tail(rng, r) for r in rows_of(s, WPA)[:6]])
    def zero_mid(rng, r, k=3, at=40):  # 행 중간의 teacher 0 · 학생 불확실 연속 — 채움이 아니다 (teacher 가 결정적인 구간)
        for i in [i for i, m in enumerate(r["mask"]) if m][at:at + k]:
            r["prev"][i] = -rng.uniform(0.5, 3.0)
            r["gen"][i] = r["prev"][i] + rng.gauss(0.0, 0.02)
            r["adv"][i] = -r["prev"][i]

    case("teacher 점수 꼬리 0 — 한 행 · 학생 불확실 3 토큰", 1, ["0 으로 채워진 구간"], rows=lambda s, rng: zero_tail(rng, rows_of(s, CAL)[0], 3, unsure=True))
    case("teacher 점수 꼬리 0 — 한 행 · 학생 불확실 2 토큰", 1, ["0 으로 채워진 구간"], rows=lambda s, rng: zero_tail(rng, rows_of(s, CAL)[0], 2, unsure=True))
    case("teacher 점수 꼬리 0 — 한 행 · 학생 불확실 1 토큰 (검출 한계 아래, 문서화된 한계)", 0, [],
         rows=lambda s, rng: zero_tail(rng, rows_of(s, CAL)[0], 1, unsure=True))
    case("다중 턴 행의 꼬리 0 — 마지막 턴 전체와 그 앞 턴의 끝 (도구 응답을 넘어 이어진다)", 1, ["0 으로 채워진 구간", "0 으로 채워진 토큰"],
         rows=lambda s, rng: zero_tail(rng, next(r for r in rows_of(s, WPA) if A.gen_runs(r["mask"]) >= 3), 70))
    case("행 중간의 teacher 0 · 학생 불확실 3 토큰 연속 (꼬리가 아니다 — teacher 가 결정적인 구간)", 0, [], rows=lambda s, rng: zero_mid(rng, rows_of(s, CAL)[0]))
    case("teacher logprob 양수 (정렬 어긋남)", 1, ["양수인 토큰", "참조 띠"], rows=lambda s, rng: [shift_pos(rng, r) for r in rows_of(s, IF)[:3]])
    case("생성 토큰 밖에 차이가 실림", 1, ["생성 토큰이 아닌 자리"], rows=lambda s, rng: [off_mask(rng, r) for r in rows_of(s, SO4)[:3]])
    case("calendar 행에 보상 (skip_verification 이 안 들음)", 1, ["보상이 양수인 행"], rows=lambda s, rng: [r.update(reward=1.0) for r in rows_of(s, CAL)[:5]])
    case("calendar 한 행에 NaN 보상", 1, ["보상이 양수인 행"], rows=lambda s, rng: rows_of(s, CAL)[0].update(reward=float("nan")))
    case("mcqa 한 행에 effort shaping 의 음수 보상 −0.0559 (mopd1/s3 step 73 실제 값 — 정상)", 0, [], rows=lambda s, rng: rows_of(s, MCQA)[0].update(reward=-0.0559))
    case("mcqa 한 행에 effort shaping 의 음수 보상 (ms2 방식)", 0, [],
         rows=lambda s, rng: ([rows.__setitem__(slice(None), [r for r in rows if r["agent"] != SWE]) for rows in s], rows_of(s, MCQA)[0].update(reward=-0.0559)), mode="ms2")
    case("mcqa 한 행에 길이 감점 하한 (−0.1185) 보다 낮은 음수 보상 −0.5", 1, ["하한"], rows=lambda s, rng: rows_of(s, MCQA)[0].update(reward=-0.5))
    case("음수 보상인데 --neg-reward-min 없음 (판정기 기본은 음수도 FAIL)", 1, ["보상이 음수인 행"], rows=lambda s, rng: rows_of(s, MCQA)[0].update(reward=-0.0559),
         args=drop_pair("--neg-reward-min"))
    # 검토 3 단계 N1: 앞 판은 4 자리로 반올림한 값을 하한과 비교해 하한값 자체를 FAIL 로 쳤다
    case("mcqa 보상이 길이 감점 하한값 그대로 (생성 32,768 토큰 — float32 −0.1184533)", 0, [],
         rows=lambda s, rng: rows_of(s, MCQA)[0].update(reward=f32(0.1 * (1 - 32768 / 15000))))
    case("mcqa 보상 −0.11846 (하한 −0.118454 바로 아래)", 1, ["하한"], rows=lambda s, rng: rows_of(s, MCQA)[0].update(reward=f32(-0.11846)))
    # 검토 3 단계 N3: 음수 보상은 블렌드에 길이 감점 문구가 든 행이 있는 agent (mopd2_v1 은 mcqa) 에서만 허용한다
    case("calendar 한 행에 음수 보상 −0.05 (길이 감점 문구가 든 행이 없는 agent)", 1, ["길이 감점 문구가 든 행이 없는 agent 에 음수 보상"],
         rows=lambda s, rng: rows_of(s, CAL)[0].update(reward=-0.05))
    case("mcqa 음수 보상인데 --neg-reward-agent 없음 (스모크 블렌드처럼 문구 행이 0 일 때)", 1, ["길이 감점 문구가 든 행이 없는 agent 에 음수 보상"],
         rows=lambda s, rng: rows_of(s, MCQA)[0].update(reward=-0.0559), args=drop_pair("--neg-reward-agent"))
    case("구조화 출력 v4 보상은 허용", 0, [], rows=lambda s, rng: [r.update(reward=1.0) for r in rows_of(s, SO4)[:5]])
    case("IPI 행만 마스킹 (전체 상한 아래)", 1, ["그 환경의 행이 학습에서 빠진다"], rows=lambda s, rng: [r.update(slm=0.0) for r in rows_of(s, IPI)[:2]],
         args=lambda x: x + ["--masked-max", "0.05"])
    case("self 슬롯의 ns_tools 를 다른 teacher 가 채점 (슬롯 평균에 묻힘)", 1, ["잡음 슬롯의 agent", "잡음 슬롯"],
         rows=lambda s, rng: [regap(rng, r, "real") for r in rows_of(s, NST)])
    case("혼합 슬롯의 IPI 만 학생 수준 (슬롯 평균에 묻힘)", 2, ["실제 슬롯의 agent"], rows=lambda s, rng: [regap(rng, r, "student") for r in rows_of(s, IPI)])
    case("런이 다른 블렌드를 읽음 (launch.sh 에 DATA 누락)", 1, ["런이 읽은 학습 데이터"], data="/d/alpha_blends/rlvr1_alpha_judgefree.jsonl")
    case("배치 재시도 줄", 1, ["배치 재시도 줄"], log_lines=["❌ NeMo-Gym batch did not complete prompt groups [17]; retrying (attempt 1/3)"])
    case("덤프가 두 디렉토리에서 옴 (같은 tag 재기동 뒤 exp_* 가 두 시도를 섞음)", 1, ["덤프가 디렉토리 2 곳", "이 런의 덤프가 아니다"], split=True)
    # 검토 3 단계 N5: 디렉토리가 하나여도 앞 시도의 것일 수 있다 — 드라이버 로그 (다시 띄우면 덮어쓴다) 의 로그 디렉토리와 대조한다
    case("덤프 디렉토리가 드라이버 로그의 로그 디렉토리와 다름 (다시 띄운 뒤 앞 시도 exp_001 만 넘김)", 1, ["이 런의 덤프가 아니다"], logdir="/r/alpha/mopd2/ms1/exp_002")
    case("드라이버 로그에 로그 디렉토리 줄 없음", 1, ["로그 디렉토리 줄 (Using log directory) 이 0 개"], logdir=None)
    case("기동 직후 확인 (--log-only) — 건강", 0, [], log_only=True)
    case("기동 직후 확인 (--log-only) — 런이 다른 블렌드를 읽음", 1, ["런이 읽은 학습 데이터"], data="/d/alpha_blends/rlvr1_alpha_judgefree.jsonl", log_only=True)
    case("기동 직후 확인 (--log-only) — 레시피가 calendar 를 학생 자신에게 보냄", 1, ["런이 쓴 라우팅이"], run_routing=lambda r: dict(r, **{CAL: B.TEACHERS["self"]}), log_only=True)
    case("기동 직후 확인 (--log-only) — 설정 줄이 아직 없음 (증거 부족)", 2, ["Final config 줄이 아직 없다"], run_routing=lambda r: None, log_only=True)
    case("학생 · General teacher 가중치가 참조와 다름 (IF 차이 0.28)", 2, ["참조 띠"], rows=lambda s, rng: [regap(rng, r, "real") for r in rows_of(s, IF)])
    case("신원 인자 없음 (잡음 슬롯이 있어도 필수)", 1, ["신원 검사에는", "--expect-data 는 --driver-log"],
         args=lambda x: drop_pair("--teacher-actors")(drop_pair("--driver-log")(x)))
    case("신원 인자 하나만", 1, ["신원 검사에는"], args=drop_pair("--teacher-actors"))
    case("신원 끔 (--no-identity 와 --expect-data 빼기, 문서화된 유일한 끄기)", 0, [],
         args=lambda x: drop_pair("--expect-data")(drop_pair("--teacher-actors")(drop_pair("--driver-log")(x))) + ["--no-identity"])
    case("routing 에 없는 agent", 1, ["routing 에 없는 agent"], rows=lambda s, rng: s[0].append(make_row(rng, "mystery_agent", "noise", [50])))
    case("단일 턴 agent 가 두 번 생성 (가드 실패)", 1, ["생성 구간이 상한"],
         rows=lambda s, rng: s[1].append(make_row(rng, CODE, "noise", [300, 200], [[700, 701]])))
    case("마스킹된 행의 가드 실패도 센다", 1, ["생성 구간이 상한"],
         rows=lambda s, rng: s[1].append(make_row(rng, MCQA, "noise", [100, 100], [[700, 701]], slm=0.0)))
    case("workplace 7 스텝 (상한 6)", 1, ["생성 구간이 상한"], rows=lambda s, rng: s[2].append(make_row(rng, WPA, "real", [50] * 7, [bd["ok_w"]] * 6)))
    case("workplace 도구 미실행", 1, ["도구가 실행되지 않는다"], rows=replace_rows(WPA, lambda rng: make_row(rng, WPA, "real", [200])))
    case("IPI 도구 미실행", 1, ["도구가 실행되지 않는다"], rows=replace_rows(IPI, lambda rng: make_row(rng, IPI, "real", [200])))
    # 도구 오류 — 본문은 실제 형식 (서버가 JSON 으로 감싼 것). 검토 2 단계 H1: 앞 판은 감싸지 않은 문구만 봐서 아래 넷이 전부 PASS 였다
    broken_w = f"도구 agent {WPA}: 도구 응답 72 중 깨진 호출"  # 오류 + 값으로 돌려준 실패 > 50% — 오류가 절반을 넘으면 함께 나온다
    case("workplace 도구 응답이 전부 감싼 오류 (실제 형식)", 1, [f"도구 agent {WPA}: 도구 응답 72 중 오류 72", broken_w], rows=wpa_rows(24, lambda i: "err_w"))
    case("workplace 도구 응답이 전부 HTTP 오류 본문 (세션 없음)", 1,
         [f"도구 agent {WPA}: 도구 응답 72 중 HTTP 오류 본문 72", f"도구 agent {WPA}: 도구 응답 72 중 오류 72", broken_w], rows=wpa_rows(24, lambda i: "http"))
    case("IPI 도구 응답이 전부 Unknown tool (실제 형식)", 1, [f"도구 agent {IPI}: 도구 응답 {n_ipi} 중 오류 {n_ipi}", f"도구 agent {IPI}: 도구 응답 {n_ipi} 중 깨진 호출"],
         rows=set_bodies(IPI, "err_i"))
    case("workplace 도구 응답이 전부 오류 (감싸지 않은 문구)", 1, [f"도구 agent {WPA}: 도구 응답 72 중 오류 72", broken_w], rows=wpa_rows(24, lambda i: "raw"))
    case("workplace 도구 응답의 40% 가 감싼 오류", 1, [f"도구 agent {WPA}: 도구 응답 72 중 오류 30"], rows=wpa_rows(24, lambda i: "err_w" if i % 5 < 2 else "ok_w"))
    case("workplace 도구 응답의 25% 가 감싼 오류 (상한 30% 아래 — 문서화된 한계)", 0, [], rows=wpa_rows(24, lambda i: "err_w" if i % 4 == 0 else "ok_w"))
    case("workplace 도구 응답의 1/6 이 HTTP 오류 본문 (전체 상한 아래, 종류 상한 10% 위)", 1, [f"도구 agent {WPA}: 도구 응답 72 중 HTTP 오류 본문 12"],
         rows=wpa_rows(24, lambda i: "http" if i % 6 == 0 else "ok_w"))
    case("workplace 도구 응답 본문이 JSON 이 아님 (판별이 형식을 못 읽음)", 1,
         [f"도구 agent {WPA}: 도구 응답 72 중 JSON 이 아닌 본문 72", f"도구 agent {WPA}: 도구 응답 72 중 오류 72", broken_w], rows=wpa_rows(24, lambda i: "text"))
    case("ns_tools 도구 응답이 표준 출력 원문 (JSON 아님 — 세기만 한다)", 0, [], rows=set_bodies(NST, "stdout"))
    # 검토 3 단계 N2: JSON 이 아닌 본문도 오류 합계에 든다 — 앞 판은 감싼 오류 25% + 평문 8% (깨진 호출 33%) 가 PASS 였다
    case("workplace 도구 응답의 25% 가 감싼 오류 + 8% 가 평문 500 본문 (합 33%)", 1, [f"도구 agent {WPA}: 도구 응답 72 중 오류 24"],
         rows=wpa_rows(24, lambda i: "err_w" if i % 4 == 0 else "plain500" if i % 12 == 1 else "ok_w"))
    # 검토 3 단계 N6: 형식은 정상인데 내용이 실패인 본문 — 환경 상태가 비면 모든 호출이 이렇게 돌아온다. 앞 판은 PASS 였다
    case("IPI 도구 응답이 전부 값으로 돌려준 실패 (not found — 합성 극단. 실제 빈 environment 는 오류 + 실패 약 57%, GATES 한계 절)", 1,
         [f"도구 agent {IPI}: 도구 응답 {n_ipi} 중 깨진 호출 (오류 0 + 값으로 돌려준 실패 {n_ipi})"], rows=set_bodies(IPI, "soft_i"))
    case("workplace 도구 응답의 61% 가 값으로 돌려준 실패", 1, [f"도구 agent {WPA}: 도구 응답 72 중 깨진 호출 (오류 0 + 값으로 돌려준 실패 44)"],
         rows=wpa_rows(24, lambda i: "soft_w" if i % 5 < 3 else "ok_w"))
    case("workplace 도구 응답의 33% 가 값으로 돌려준 실패 + 12.5% 가 감싼 오류 (합 46%, 상한 50% 아래 — 문서화된 한계)", 0, [],
         rows=wpa_rows(24, lambda i: "soft_w" if i % 24 < 8 else "err_w" if i % 24 < 11 else "ok_w"))
    case("ns_tools 도구 응답이 전부 sandbox 연결 오류 (세기만 한다 — 문서화된 한계, sandbox 대조가 맡는다)", 0, [], rows=set_bodies(NST, "dead_n"))
    # 행 수 경계 (--tool-min-rows 8) — 행마다 생성 토큰 600 이라 슬롯의 토큰 기준 (2,000) 은 걸리지 않는다
    case("workplace 5 행", 1, [f"도구 agent {WPA}: 행 5 < 8"], rows=wpa_rows(5, calls=5, glen=120))
    case("workplace 7 행 (기준 8 바로 아래)", 1, [f"도구 agent {WPA}: 행 7 < 8"], rows=wpa_rows(7, calls=5, glen=120))
    case("workplace 8 행 (기준)", 0, [], rows=wpa_rows(8, calls=5, glen=120))
    case("workplace 행 없음", 1, [f"도구 agent {WPA}: 행 0 < 8", f"실제 슬롯 {B.TEACHERS['workplace']}: 생성 토큰"], rows=wpa_rows(0))
    case("workplace 생성 토큰 부족", 1, [f"실제 슬롯 {B.TEACHERS['workplace']}: 생성 토큰 384 < 2000"], rows=wpa_rows(24, calls=2, glen=8))
    case("--tool-agent 인데 토크나이저 없음", 1, ["--tokenizer 가 필요"], args=drop_pair("--tokenizer"))
    case("실제 슬롯 하나를 인자에서 뺌", 1, ["어디에도 없다"], args=drop_pair("--real-slot", B.TEACHERS["workplace"]))
    case("모르는 agent 의 턴 상한", 1, ["routing 에 없다"], args=lambda x: x + ["--turn-cap", "no_such_agent=3"])
    case("긴 행 없음 (ms1)", 1, ["인 샘플이 없다"], rows=lambda s, rng: [rows.__setitem__(slice(None), [r for r in rows if r["agent"] != SWE]) for rows in s])
    case("긴 행의 teacher 점수 0", 1, ["긴 샘플"], rows=each(SWE, lambda rng, r: regap(rng, r, "zero")))
    case("마스킹 행 2%", 1, ["sample_loss_mask"], rows=lambda s, rng: [r.update(slm=0.0) for r in rows_of(s, IF)[:4]])

    # teacher 다섯 변형 (SWE teacher) — ms2 방식만 정의돼 있다. swe_pivot 행은 실제 슬롯 (T5["swe"]) 의 행이다
    def five(name, rc, allow, **kw):
        case("다섯 teacher — " + name, rc, allow, mode="ms2", five=True, **kw)

    five("건강", 0, [])
    five("SWE teacher 가 학생 수준 (신원은 정상)", 2, ["잡음 바닥", "실제 슬롯의 agent"], rows=each(SWE, lambda rng, r: regap(rng, r, "student")))
    five("SWE teacher 가 학생 경로를 올림", 1, ["routing 과 다른 경로", "잡음 바닥", "실제 슬롯의 agent"],
         rows=each(SWE, lambda rng, r: regap(rng, r, "student")), ident=lambda sp: sp["swe"].update(loaded=[T5["self"]]))
    five("SWE ↔ mixed teacher 뒤바뀜", 1, ["routing 과 다른 경로"], ident=lambda sp: (sp["swe"].update(loaded=[T5["mixed"]]), sp["mixed"].update(loaded=[T5["swe"]])))
    five("SWE teacher 적재 줄 없음", 1, ["신원 증거 부족"], ident=lambda sp: sp["swe"].update(loaded=[]))
    five("teacher 액터 넷뿐 (SWE 액터 없음)", 1, ["신원 증거 부족", "채점 줄"], ident=lambda sp: sp["swe"].update(actor=False))  # 액터가 없으면 채점 줄도 못 맞춘다
    five("SWE teacher 손상 (균등 분포)", 1, ["teacher logprob 손상"], rows=each(SWE, lambda rng, r: regap(rng, r, "uniform")))
    five("레시피가 swe_pivot 을 학생 자신에게 보냄 (teacher 넷의 레시피로 띄움)", 1, ["런이 쓴 라우팅이"], run_routing=lambda r: dict(r, **{SWE: T5["self"]}))
    five("swe_pivot 행 없음", 1, [f"실제 슬롯 {T5['swe']}: 생성 토큰"], rows=lambda s, rng: [rows.__setitem__(slice(None), [r for r in rows if r["agent"] != SWE]) for rows in s])
    five("swe_pivot 생성 토큰 부족", 1, [f"실제 슬롯 {T5['swe']}: 생성 토큰"],
         rows=lambda s, rng: [rows.__setitem__(slice(None), [r for r in rows if r["agent"] != SWE] + ([make_row(rng, SWE, "real", [200], n_prompt=3000)] if i == 0 else []))
                              for i, rows in enumerate(s)])
    five("SWE 슬롯을 인자에서 뺌", 1, ["어디에도 없다", "--fresh-slot"], args=drop_pair("--real-slot", T5["swe"]))
    # 검토 M1 (2026-12-15): SWE 슬롯의 "증거 부족" 이 낡은 변환 캐시 · 다른 teacher 그룹의 채점과 구분돼야 한다
    student = each(SWE, lambda rng, r: regap(rng, r, "student"))
    five("SWE 변환 저장 줄 없음 (런 전의 캐시를 읽음)", 1, ["신원 증거 부족"], ident=lambda sp: sp["swe"].update(saved=[]))
    five("낡은 캐시의 학생 가중치 (SWE 경로 이름 · 저장 줄 없음 · 차이는 학생 수준)", 1, ["신원 증거 부족", "잡음 바닥", "실제 슬롯의 agent"], rows=student,
         ident=lambda sp: sp["swe"].update(saved=[]))
    five("SWE 변환 저장 줄이 다른 pid 의 것", 1, ["신원 증거 부족"], ident=lambda sp: sp["swe"].update(saved_pid=999))
    five("SWE 워커가 다른 경로를 변환 (학생 경로)", 1, ["신원 증거 부족"], ident=lambda sp: sp["swe"].update(saved=[T5["self"]]))
    five("swe 행을 다른 teacher 그룹이 채점 (SWE 그룹 채점 줄 0)", 1, ["채점 줄"], ident=lambda sp: sp["swe"].update(scored=0))
    five("swe 행을 self 그룹이 채점 (채점 줄 0 · 차이는 학생 수준)", 1, ["채점 줄", "잡음 바닥", "실제 슬롯의 agent"], rows=student,
         ident=lambda sp: (sp["swe"].update(scored=0), sp["self"].update(scored=60)))
    five("SWE 그룹 채점 줄이 덤프의 swe 행보다 적음", 1, ["채점 줄"], ident=lambda sp: sp["swe"].update(scored=17))
    five("SWE 그룹 채점 줄이 덤프의 swe 행 수와 같음 (하한)", 0, [], ident=lambda sp: sp["swe"].update(scored=18))
    five("--fresh-slot 을 인자에서 뺌 (낡은 캐시를 못 본다 — 판정 명령이 이 인자를 주는지의 대조)", 0, [], args=drop_pair("--fresh-slot", T5["swe"]),
         ident=lambda sp: sp["swe"].update(saved=[], scored=0))
    five("self 슬롯 편향 (swe_pivot 은 실제 슬롯이라 빠진다)", 1, ["잡음 슬롯"], rows=lambda s, rng: [regap(rng, r, "biased") for ag in (MCQA, CODE, NST) for r in rows_of(s, ag)])
    five("다른 블렌드를 읽음 (teacher 넷의 블렌드)", 1, ["학습 데이터"], data=a.routing[:-len(".routing.yaml")] + ".jsonl")
    # teacher 넷의 라우팅으로 다섯 teacher 런을 판정 — 판정 명령의 routing 을 잘못 준 경우
    case("teacher 넷의 routing 으로 다섯 teacher 런을 판정", 1, ["런이 쓴 라우팅이"], mode="ms2",
         rows=lambda s, rng: [rows.__setitem__(slice(None), [r for r in rows if r["agent"] != SWE]) for rows in s], run_routing=lambda r: dict(r, **{SWE: T5["swe"]}))

    bad = 0
    ran = 0
    for n, (name, want, allow, rows_fn, ident_fn, args_fn, mode, rr_fn, data, log_lines, split, log_only, logdir, is5) in enumerate(cases):
        rt_path, rt = (a.routing_swe, routing5) if is5 else (a.routing, routing)
        expect_data = rt_path[:-len(".routing.yaml")] + ".jsonl"
        if a.only and a.only not in name:
            continue
        ran += 1
        d = os.path.join(a.out, f"c{n:02d}")
        steps, spec, rng = copy.deepcopy(base5 if is5 else base), identity_spec(is5), random.Random(1000 + n)
        if rows_fn:
            rows_fn(steps, rng)
        if ident_fn:
            ident_fn(spec)
        dumps = []
        if not log_only:
            write_dumps(d, steps)
            dumps = [os.path.join(d, "train_data_step[1-3].jsonl")]
        else:
            os.makedirs(d, exist_ok=True)
        if split:  # 같은 tag 로 다시 띄운 뒤의 모습 — 둘째 시도의 디렉토리가 하나 더 있고 `exp_*` 가 둘을 함께 집는다
            os.makedirs(os.path.join(d, "exp_002"))
            os.rename(os.path.join(d, "train_data_step3.jsonl"), os.path.join(d, "exp_002", "train_data_step3.jsonl"))
            dumps.append(os.path.join(d, "exp_002", "train_data_step[1-3].jsonl"))
        used = rr_fn(dict(rt)) if rr_fn else dict(rt)
        log, act = write_identity(d, spec, used, data or expect_data, config_line=used is not None, extra_lines=log_lines, logdir=logdir)
        args = J.build_args(mode, rt_path, log, None if log_only else act, DRIVER_IP, dumps, log_only=log_only)
        if args_fn:
            args = args_fn(args)
        p = subprocess.run([sys.executable, "-I", os.path.join(HERE, "analyze_mopd_smoke.py")] + args, capture_output=True, text=True)
        open(os.path.join(d, "out.txt"), "w").write(p.stdout + "\n--- stderr\n" + p.stderr)
        flagged = [ln for ln in p.stdout.splitlines() if ln.startswith(("FAIL", "INSUFFICIENT"))]
        stray = [ln for ln in flagged if not any(x in ln for x in allow)]
        primary = not allow or any(allow[0] in ln for ln in flagged)
        ok = p.returncode == want and not stray and primary
        bad += not ok
        print(f"[{'OK' if ok else 'BAD'}] {name}: rc {p.returncode} (기대 {want}) · 줄 {len(flagged)}" + ("" if ok else f" · 벗어난 줄 {stray[:3]} · stderr {p.stderr[-300:]!r}"))
        if ok and not a.keep:
            for sub in (d, os.path.join(d, "exp_002")):
                for fn in os.listdir(sub) if os.path.isdir(sub) else []:
                    if fn.startswith("train_data_step"):
                        os.remove(os.path.join(sub, fn))
    # 사용법 오류는 rc 1 이고 판정 줄이 없다 — rc 2 는 "증거 부족" 판정에만 쓴다 (검토 3 단계 N4: 앞 판은 argparse 의 rc 2 가 "증거 부족" 으로 읽혔다)
    judge, analyzer = os.path.join(HERE, "judge_mopd2_smoke.py"), os.path.join(HERE, "analyze_mopd_smoke.py")
    usage = [("판정 명령에 --driver-ip 없음 (사용법 오류)", [judge, "--mode", "ms2", "--routing", a.routing, "x.jsonl"]),
             ("판정 명령에 덤프 없음 (--log-only 도 아님)", [judge, "--mode", "ms1", "--routing", a.routing, "--driver-ip", DRIVER_IP]),
             ("판정기에 모르는 인자 (사용법 오류)", [analyzer, "x.jsonl", "--routing", a.routing, "--real-slot", B.TEACHERS["general"], "--no-such-flag"]),
             ("판정 명령의 routing 이 teacher 목록과 다름", [judge, "--mode", "ms1", "--routing", os.path.join(a.out, "bad.routing.yaml"), "--driver-ip", DRIVER_IP, "x.jsonl"]),
             ("다섯 teacher routing 을 ms1 로 판정 (정의되지 않은 방식)", [judge, "--mode", "ms1", "--routing", a.routing_swe, "--driver-ip", DRIVER_IP, "x.jsonl"]),
             ("다섯 teacher routing 에서 SWE teacher 에 다른 agent 도 배정 (routing 파일이 틀림)",
              [judge, "--mode", "ms2", "--routing", os.path.join(a.out, "bad_swe.routing.yaml"), "--driver-ip", DRIVER_IP, "x.jsonl"])]
    os.makedirs(a.out, exist_ok=True)
    yaml.safe_dump({IF: "/no/such/teacher"}, open(os.path.join(a.out, "bad.routing.yaml"), "w"))
    yaml.safe_dump(dict(routing5, **{NST: T5["swe"]}), open(os.path.join(a.out, "bad_swe.routing.yaml"), "w"))  # 경로 집합은 TEACHERS_SWE 그대로
    for name, cmd in usage:
        if a.only and a.only not in name:
            continue
        ran += 1
        p = subprocess.run([sys.executable, "-I"] + cmd, capture_output=True, text=True)
        ok = p.returncode == 1 and "verdict:" not in p.stdout
        bad += not ok
        print(f"[{'OK' if ok else 'BAD'}] {name}: rc {p.returncode} (기대 1) · 판정 줄 {'없음' if 'verdict:' not in p.stdout else '있음'}" + ("" if ok else f" · stderr {p.stderr[-300:]!r}"))
    print(f"selftest: {ran - bad}/{ran} 기대대로 (routing {a.routing}, agent {len(routing)} · routing-swe {a.routing_swe}, agent {len(routing5)})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
