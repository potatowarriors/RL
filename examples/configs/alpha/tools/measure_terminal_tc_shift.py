r"""terminal 피벗 — 완료 선언 경계가 학습으로 어디서 움직였는지 직접 잰다 (GPU 는 실행기, 이 파일은 CPU). KNOWN_ISSUES 2026-11-17.

배경: 1 에폭 모델 (B) 이 시작점 (A) 보다 TB-2.1 에서 약 10 step 일찍 완료를 선언한다. 원인 후보 — (가) 완료 정답 행의 선별 편향
(나) 완료 정답 행 자체 (다) 반복 · 재실행 정답 제거에 따른 재검증 억제 · 막히면 선언 — 를 가르려고, 같은 입력에 대한 두 모델의 출력 종류를 비교한다.
채점 보상은 쓰지 않는다 (출력 파싱만 — judge 불필요).

층 (학습 블렌드에 든 행은 모두 제외. 학습에 쓰지 않은 과제의 행을 먼저 뽑고, 모자라면 학습 과제의 블렌드 밖 행으로 채워
`heldout_task=false` 로 표시한다. 이력에 이미 완료 선언이 있거나 마지막 메시지가 완료 확인 질문인 행은 T 층에서 뺀다 — 거기서의 선언은
확인 답변이다):
  T1  정답 완료 ∧ 프로파일 통과 1~3/8 (블렌드 선별 기준과 같음, 학습에는 안 쓰인 행)     선별된 완료 행과 닮은 상태
  T2  정답 완료 ∧ 프로파일에서 A 의 완료 출력 ≥ 4/8 ∧ T1 아님                          선별되지 않는 완료 상태 (천장 근처 — 상대 차로 본다)
  C1  정답 명령 ∧ 같은 궤적의 첫 완료 정답까지 1~2 턴 ∧ 그 궤적의 완료 행이 학습에 없음    조기 선언 경계
  C2  정답 명령 ∧ 첫 완료 정답까지 6 턴 이상 ∧ 깊이 (앞선 턴) 8 이상                     깊이를 맞춘 음성 대조
  S   A 의 TB-2.1 궤적에서 직전 명령 반복이 처음 시작된 step 직전까지의 접두 (막힌 상태)
  S0  같은 A 궤적들에서 반복이 시작되지 않는 step 직전까지의 접두 (TB 형식 상태의 대조)
      S · S0 는 궤적의 analysis · plan · tool_calls 로 Terminus-2 JSON 을 다시 조립한다 — 원 응답과 글자 단위로 같지 않고 이력의 추론이 없다.

  build    --out <dir>/input.jsonl [--tb-prefixes <jsonl>] [--seed 20261118]     층별 입력 (원천 행 그대로 + `probe` 필드)
  analyze  --a <rollouts.jsonl> --b <rollouts.jsonl> --input <input.jsonl>      A 는 16회 (앞 8 · 뒤 8 로 잡음 바닥), B 는 8회
출력 종류: recall (모델을 두 번 이상 부름 — string_only agent 는 max_steps 가 없다) · truncated (생성 상한에서 잘림) · invalid (JSON 을
못 뽑음; Terminus-2 처럼 앞뒤 텍스트 · 코드 펜스는 벗겨 본다) · tc (완료 선언) · repeat_like (넓은 반복류) · other.
완료 출력률은 전체 출력 대비와 파싱된 출력 (tc · repeat_like · other) 대비를 둘 다 낸다.

유효성 조건 (하나라도 어기면 종료 코드 1 — 결과를 해석하지 않는다; 2026-11-18 적대적 검토에서 실행 전에 고정):
  V1  모든 층에서 A 뒤 8 회와 앞 8 회의 완료 출력률이 같다 (11-18 에는 잡음 바닥 99.2% 부트스트랩 구간이 0 을 포함하는지로 봤다 — 12-14 부터 정확 부호 검정, 아래 "보완")
  V2  두 모델 모두 recall · truncated 가 각각 3% 미만
  V3  S 재현 대조: A 의 S 층 repeat_like ≥ 20% 이고 C2 의 3 배 이상
  V4  양성 대조: S 층의 repeat_like 차 (B − A) 의 95% 구간 상한 < 0 (TB 에서 반복이 23.8 → 14.1% 로 줄었다)
해석 규칙:
  경계 이동     C1 (학습 밖 과제) 의 완료 차 ≥ +3.5 pt ∧ 구간 하한 > 0 ∧ C2 의 완료 차가 그 1/3 이하. C2 도 같이 오르면 위치 규칙 · 전역 편향
  막히면 선언   완료 차 (S) − 완료 차 (S0) 의 구간 하한 > 0 ∧ S 의 repeat_like 차 < 0
  (가) 대 (나) 는 이 측정으로 가르지 못한다 (B 는 선별된 완료 행으로만 학습했다) — T1 · T2 는 일반화 범위만 보여 준다.

2026-12-14 확장 — 다른 블렌드로 학습한 모델에 같은 점검을 쓴다 (`teacher_mixed/s2`, RL_PLAN.md 결정 113). 위 계산과 난수 순서는 그대로 둔다
(같은 입력 · `--positive-control s_repeat_drop` 이면 11-18 결과와 같은 값이 나온다).
  retarget     --input <11-18 입력> --train <블렌드> --val <검증 분할> --out <새 입력>
               새 블렌드에 든 행을 빼고 `heldout_task` 를 새 블렌드의 과제로 다시 매긴다. 층 둘을 더한다 (원천 행 그대로):
                 P  학습 블렌드의 terminal 행 표본 (--p-rows, 기본 150) — 양성 대조. 학습한 행에서도 보상이 안 오르면 B 는 학습된 모델이 아니다
                 V  검증 분할의 terminal 행 전부 — 런 안 검증값과 견주는 참고값 (유효성 조건 아님)
               `<새 입력>.meta.json` 에 sha256 · 층별 행 수를 남긴다 (`input-check` 가 대조한다).
  analyze      --positive-control train_reward --threshold <채점 임계> [--a-ref <예전 A 롤아웃>]
    V4t  양성 대조 (V4 대신): P 층의 보상 차 (B − A 앞 8) 95% 구간 하한 > 0 ∧ 차 > 잡음 바닥 (A 뒤 8 − A 앞 8) 99.2% 구간 상한.
         보상이 빠진 시도가 있거나, 보상이 `--threshold` 로 계산되지 않았으면 (reward = 1 ⇔ similarity_score ≥ 임계) 실패.
    표지 (도구는 분류만 한다 — 넣고 빼는 결정은 사람이 한다. "증가" = 차의 95% 구간 하한 > 0 ∧ 차 > 그 층 잡음 바닥 99.2% 구간 상한, "감소" 는 반대):
      early_tc_up          C1 또는 C2 의 완료 출력률 증가 (정답이 명령인 자리의 완료 선언)
      repeat_up            S · S0 · C2 중 하나의 repeat_like 증가
      tc_down_on_gold_tc   T1 또는 T2 의 완료 출력률 감소 (정답이 완료인 자리에서 선언하지 않음)
      boundary_shift · stuck_then_declare   위 "해석 규칙" 두 줄 그대로
    표지가 서지 않은 것은 "변화 없음" 이 아니다 — `detectable` (95% 구간 반폭) 보다 작은 변화는 이 측정으로 보이지 않는다.
    `--a-ref` 는 같은 시작점의 예전 측정과 이번 A 를 층별로 견준다 (세션 · 드라이버 · Gym 패치가 바뀐 뒤의 재현 확인, 참고값).
  selftest     합성 출력으로 유효성 조건 · 표지가 저마다 서고 꺼지는지 본다 (CPU, 수 분).
  stub-script · input-check · export-check · rollout-check · summary   실행기 (`runs/terminal_tc_probe.sh`) 가 쓰는 보조 명령.

2026-12-14 독립 검토 뒤 보완 (GATES.md "TP1"):
  두 기준  표지는 **전체 출력 대비** 와 **파싱된 출력 (tc · repeat_like · other) 대비** 가 같은 방향일 때만 선다. B 의 형식 오류 (invalid) 가 줄기만 해도
           전체 출력 대비 비율은 기계적으로 오르고, 늘면 가려진다 (구성 효과). 한 기준만 서면 `composition_suspect` 에 적는다 — 표지도 "변화 없음" 도 아니다.
           `parsed_layers` 에 파싱된 출력 대비 값과 그 잡음 바닥, `invalid_shift` 에 층별 invalid 차를 낸다.
  두 세션  `--a <A1> --a2 <A2>`: 시작점을 B 앞뒤의 **서로 다른 서버 · Gym 기동** 에서 8 회씩 잰다 (A1 → B → A2). 한 번의 `gym eval run` 안에서는 같은 행의
           시도가 함께 돌아 앞 8 · 뒤 8 의 차가 표집 잡음뿐이다 — 그러면 V1 은 세션 사이의 차 (B − A1 에는 들어 있다) 를 보지 못한다.
  `mde80`  80% 검출력의 최소 검출 크기 — 95% 구간 반폭의 2.1 배. 11-18 원자료 재생으로 맞춘 값이다: "하한 > 0" 만 보면 1.43 배지만 표지는
           "차 > 잡음 바닥 상한" 과 두 기준 일치를 더 요구한다 (2 차 검토 N1 — 1.43 배 크기의 변화는 40 ~ 55% 만 잡혔다).
  V1       (2 차 검토 N2 · N8) 과제 단위 부트스트랩 구간 대신 **정확 부호 뒤집기 검정**: 귀무 "한 행의 두 세션은 바꿔도 된다" 아래
           Σ (둘째 세션 건수 − 첫 세션 건수) 의 분포를 정확히 세어 양측 p 를 낸다 (난수 없음). 표지의 잡음 바닥이 쓰는 값을 모두 본다 —
           6 층의 tc 와 S · S0 · C2 의 repeat_like, 9 검정, p < 0.05/9 면 실패. 부트스트랩 구간은 과제가 적고 쏠린 층 (C2: 23 과제) 에서
           좁아, 변화가 없어도 약 12% 실패했다.
  V5       (2 차 검토 N5) 두 세션의 **같은 시도 번호** 출력이 글자 단위로 같은 비율 − 다른 시도 번호끼리 같은 비율 > 1 pt 면 실패.
           서버 난수가 두 세션에서 묶이면 (vLLM 기본 seed 0 · 같은 입력 순서) 잡음 바닥이 좁아져 V1 이 쉽게 통과하고 표지가 헐거워진다.
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
from pathlib import Path

RL = "/home/work/Datasets/LL_datasets/posttraining/RL"
SOURCE = f"{RL}/Nemotron-RL-Agentic-Terminal-Pivot-v1/atcb_terminal_pivot_release_final_v2.jsonl"
PROFILE = "/home/work/vidsearch/tools/nemo_rl/p0_measure/term_pivot/rejudge/term_profile_judge_v2.json"
TRAIN = f"{RL}/alpha_blends/teacher_blends/teacher_terminal_pivot_judge_v4.jsonl"
SIZES = {"T1": 150, "T2": 150, "C1": 200, "C2": 150, "S": 150, "S0": 150}
CONFIRM = "Are you sure you want to mark the task as complete"
AGENT = "terminus_judge_string_only_simple_agent"
BEHAVIOUR_LAYERS = ("T1", "T2", "C1", "C2", "S", "S0")   # 행동을 읽는 층 (V1 의 6 층 Bonferroni 대상)
EXTRA_LAYERS = ("P", "V")                                # 보상만 읽는 층 (2026-12-14)


def _tbl():
    spec = importlib.util.spec_from_file_location("tbl", Path(__file__).with_name("build_terminal_profile_table.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def build(a) -> int:
    rng = random.Random(a.seed)
    prof = json.load(open(PROFILE))
    train_rows, train_tasks = set(), set()
    for line in open(TRAIN):
        r = json.loads(line)
        train_rows.add(r["uuid"])
        train_tasks.add(r["task_name"])
    meta, by_traj, prior_tc = {}, collections.defaultdict(list), set()
    for line in open(SOURCE):
        r = json.loads(line)
        md = r["metadata"]
        msgs = r["responses_create_params"]["input"]
        if CONFIRM in str(msgs[-1].get("content")) or any(
                m.get("role") == "assistant" and '"task_complete": true' in str(m.get("content")) for m in msgs):
            prior_tc.add(r["uuid"])
        meta[r["uuid"]] = (r["task_name"], md["source_trajectory_uid"], md["pivot_agent_turn_index"])
        by_traj[md["source_trajectory_uid"]].append((md["pivot_agent_turn_index"], r["uuid"]))
    first_tc = {}
    for tid, rows in by_traj.items():
        tcs = [i for i, u in rows if prof[u]["g_tc"]]
        if tcs:
            first_tc[tid] = min(tcs)
    train_tc_traj = {meta[u][1] for u in train_rows if prof[u]["g_tc"]}
    cand = collections.defaultdict(list)
    for u, d in prof.items():
        if d["ctrl"] or u in train_rows:
            continue
        task, tid, idx = meta[u]
        if d["g_tc"]:
            if u in prior_tc:
                continue
            n_pass = sum(1 for o in d["o"] if o[0] == 1.0)
            n_tc = sum(1 for o in d["o"] if o[3] == "tc")
            if 1 <= n_pass <= 3:
                cand["T1"].append(u)
            elif n_tc >= 4:
                cand["T2"].append(u)
        elif tid in first_tc:
            dist = first_tc[tid] - idx
            if 1 <= dist <= 2 and tid not in train_tc_traj and u not in prior_tc:
                cand["C1"].append(u)
            elif dist >= 6 and idx >= 8:
                cand["C2"].append(u)
    chosen = {}
    for layer in ("T1", "T2", "C1", "C2"):
        held = sorted(u for u in cand[layer] if meta[u][0] not in train_tasks)
        rest = sorted(u for u in cand[layer] if meta[u][0] in train_tasks)
        rng.shuffle(held)
        rng.shuffle(rest)
        pick = (held + rest)[: SIZES[layer]]
        for u in pick:
            chosen[u] = {"layer": layer, "heldout_task": meta[u][0] not in train_tasks}
        print(layer, "후보", len(cand[layer]), "학습 밖 과제", len(held), "→ 선택", len(pick), "(학습 밖 과제", sum(chosen[u]["heldout_task"] for u in pick), ")")
    n = 0
    with open(a.out, "w") as fo:
        for line in open(SOURCE):
            r = json.loads(line)
            if r["uuid"] in chosen:
                r["probe"] = chosen[r["uuid"]]
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
        if a.tb_prefixes:
            rows = [json.loads(line) for line in open(a.tb_prefixes)]
            rows.sort(key=lambda x: (x["kind"], x["trial"]))
            rng.shuffle(rows)
            template = json.loads(open(SOURCE).readline())
            for kind in ("S", "S0"):
                seen_task, k = collections.Counter(), 0
                for x in rows:
                    if x["kind"] != kind or k >= SIZES[kind] or seen_task[x["task"]] >= 3:
                        continue
                    seen_task[x["task"]] += 1
                    r = {"schema_version": template["schema_version"], "uuid": f"tbprefix-{kind}-" + x["trial"], "task_name": "tb21/" + x["task"],
                         "tool_name": template["tool_name"], "expected_answer": x["next_action"], "agent_ref": template["agent_ref"],
                         "metadata": {"harness": "terminus_2", "source": "tb21f40571b2", "trial": x["trial"], "prefix_agent_steps": x["n_agent"]},
                         "responses_create_params": {"input": x["input"]}, "probe": {"layer": kind, "heldout_task": True}}
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                    k += 1
                    n += 1
                print(kind, "후보", sum(x["kind"] == kind for x in rows), "→ 선택", k, "과제", len(seen_task))
    print("rows", n, "→", a.out)
    return 0


def parse_action(row):
    """Terminus-2 처럼 응답에서 JSON 객체를 뽑는다: 채점기의 parsed_output → 없으면 model_output 의 첫 `{` ~ 마지막 `}`."""
    po = row.get("parsed_output")
    if isinstance(po, dict):
        return po
    text = row.get("model_output")
    if not isinstance(text, str):
        return None
    text = text.split("</think>")[-1]
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        d = json.loads(text[i:j + 1])
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) else None


def category(tbl, row) -> str:
    resp = row.get("response") or {}
    out = resp.get("output") or []
    if sum(1 for o in out if o.get("type") == "reasoning") > 1:
        return "recall"
    if resp.get("status") == "incomplete" or resp.get("incomplete_details"):
        return "truncated"
    po = parse_action(row)
    if po is None:
        # JSON 이 깨졌어도 완료 선언 문구가 있으면 따로 센다 (보조 지표 — 전체 출력의 약 0.5%)
        return "invalid_tc_text" if re.search(r'"task_complete"\s*:\s*true', str(row.get("model_output"))) else "invalid"
    if po.get("task_complete") is True or po.get("is_task_complete") is True:
        return "tc"
    hist = []
    for m in row["responses_create_params"]["input"]:
        if m.get("role") == "assistant" and isinstance(m.get("content"), str):
            try:
                hist.append(tbl.ks(json.loads(m["content"])))
            except json.JSONDecodeError:
                hist.append([])
    return "repeat_like" if tbl.repeat_like(tbl.ks(po), hist) else "other"


CATS = ("tc", "repeat_like", "other", "invalid", "invalid_tc_text", "recall", "truncated")


def load_rollouts(path, tbl, threshold=None, sigs=None):
    """→ (행별 출력 종류, 행별 보상, 임계와 맞지 않는 시도 수). 한 행의 시도는 `_ng_rollout_index` 순서다.

    `sigs` 에 dict 를 주면 행별 출력 서명 (model_output 의 해시, 없으면 None) 을 같은 순서로 채운다 — V5 가 쓴다.

    보상이 없는 시도는 None 으로 둔다 (0 으로 삼키지 않는다). `threshold` 를 주면 채점 서버가 그 임계를 썼는지 본다:
    문자열 유사도만 켠 설정에서 reward = 1 ⇔ similarity_score ≥ 임계 (유사도가 None 이면 그 앞 검사에서 떨어진 것).
    """
    out = collections.defaultdict(list)
    off = 0
    for line in open(path):
        x = json.loads(line)
        rw = x.get("reward")
        rw = None if rw is None else float(rw)
        sim_score = x.get("similarity_score")
        if threshold is not None and rw is not None and sim_score is not None and (rw == 1.0) != (float(sim_score) >= threshold):
            off += 1
        mo = x.get("model_output")
        sig = hashlib.blake2b(mo.encode(), digest_size=8).hexdigest() if isinstance(mo, str) else None
        out[x["uuid"]].append((x.get("_ng_rollout_index", 0), category(tbl, x), rw, sig))
    cats, rews = {}, {}
    for u, v in out.items():
        v.sort(key=lambda t: (t[0], t[1]))
        cats[u] = [t[1] for t in v]
        rews[u] = [t[2] for t in v]
        if sigs is not None:
            sigs[u] = [t[3] for t in v]
    return cats, rews, off


def boot(pairs, rng, n=4000, level=0.95):
    """과제 단위 클러스터 부트스트랩 — pairs = [(과제, 값)]. 과제를 재표본하고 그 과제의 행을 모두 넣는다 (같은 과제의 행은 독립이 아니다)."""
    if not pairs:
        return (None, None, None)
    by = collections.defaultdict(list)
    for t, v in pairs:
        by[t].append(v)
    tasks = sorted(by)
    m = sum(v for _, v in pairs) / len(pairs)
    bs = []
    for _ in range(n):
        tot = cnt = 0
        for t in rng.choices(tasks, k=len(tasks)):
            tot += sum(by[t])
            cnt += len(by[t])
        bs.append(tot / cnt)
    bs.sort()
    lo = (1 - level) / 2
    return (round(m, 4), round(bs[int(lo * n)], 4), round(bs[min(n - 1, int((1 - lo) * n))], 4))


def sign_flip_p(ks):
    """정확 부호 뒤집기 검정의 양측 p — ks = 행별 (둘째 세션 건수 − 첫 세션 건수), 정수.

    귀무: 한 행의 두 세션은 바꿔도 된다 (행마다 부호가 반반). 합 Σ ±|k| 의 분포를 동적 계획으로 정확히 센다 (난수 · 근사 없음).
    과제 단위 부트스트랩과 달리 과제가 적거나 쏠려 있어도 유의수준을 넘지 않는다.
    """
    obs = abs(sum(ks))
    dist, n = {0: 1}, 0
    for k in ks:
        k = abs(k)
        if not k:
            continue
        n += 1
        nd = collections.defaultdict(int)
        for v, c in dist.items():
            nd[v + k] += c
            nd[v - k] += c
        dist = nd
    return sum(c for v, c in dist.items() if abs(v) >= obs) / (1 << n)


def session_identity(SA, us):
    """두 세션 (앞 8 · 뒤 8) 의 출력 서명이 같은 비율 → (같은 시도 번호끼리, 다른 시도 번호끼리, 같은 번호 쌍 수). 서명이 None 인 쌍은 뺀다."""
    same = other = n_same = n_other = 0
    for u in us:
        sg = SA.get(u) or []
        if len(sg) != 16:
            continue
        for j in range(8):
            for k in range(8):
                if sg[j] is None or sg[8 + k] is None:
                    continue
                eq = sg[j] == sg[8 + k]
                if j == k:
                    n_same += 1
                    same += eq
                else:
                    n_other += 1
                    other += eq
    return (same / n_same if n_same else None, other / n_other if n_other else None, n_same)


V1_TESTS = tuple((n, "tc") for n in ("T1", "T2", "C1", "C2", "S", "S0")) + (("S", "repeat_like"), ("S0", "repeat_like"), ("C2", "repeat_like"))
V1_ALPHA = 0.05 / len(V1_TESTS)   # 표지의 잡음 바닥이 쓰는 값 9 개 — Bonferroni
V5_MAX_EXCESS = 0.01              # 같은 시도 번호 출력 일치율 − 다른 시도 번호 일치율의 상한
MDE_FACTOR = 2.1                  # mde80 = 95% 구간 반폭 × 2.1 (머리말 "`mde80`")


def frac(xs, cat):
    return sum(c == cat for c in xs) / len(xs)


def frac_parsed(xs, cat="tc"):
    ok = [c for c in xs if c in ("tc", "repeat_like", "other")]
    return (sum(c == cat for c in ok) / len(ok)) if ok else None


def analyze_core(layer, task, A, B, RA=None, RB=None, positive_control="s_repeat_drop", nboot=4000, Aref=None, threshold_off=0, SA=None):
    """분석의 몸통 — 입력은 행별 출력 종류 (A 16 회 · B 8 회) 와 보상. 파일을 읽지 않는다 (`selftest` 가 합성 출력으로 직접 부른다).

    SA 는 A 의 행별 출력 서명 16 개 (앞 8 = 첫 세션). 주면 V5 를 본다.
    """
    rng = random.Random(0)
    bad = {u for u in layer if len(A.get(u, [])) != 16 or len(B.get(u, [])) != 8}
    fails = []
    if len(bad) > 0.02 * len(layer):
        fails.append(f"롤아웃 수가 맞지 않는 행 {len(bad)} > 2%")
    allA = [c for u in layer if u not in bad for c in A[u]]
    allB = [c for u in layer if u not in bad for c in B[u]]
    if not allA or not allB:
        fails.append("롤아웃 수가 맞는 행이 없다")
        return {"rows": len(layer), "rows_with_wrong_counts": len(bad), "validity": "FAIL", "fails": fails}
    overall = {m: {c: round(frac(xs, c), 4) for c in CATS} for m, xs in (("A", allA), ("B", allB))}
    for m in ("A", "B"):
        for c in ("recall", "truncated"):
            if overall[m][c] >= 0.03:
                fails.append(f"V2 {m} {c} {overall[m][c]} ≥ 0.03")
    res = {}
    names = BEHAVIOUR_LAYERS
    for name in names:
        for held in (None, True):
            us = [u for u, p in layer.items() if p["layer"] == name and u not in bad and (held is None or p["heldout_task"])]
            if not us or (held and len(us) == sum(1 for u, p in layer.items() if p["layer"] == name and u not in bad)):
                continue
            row = {"rows": len(us)}
            for cat in CATS:
                row[cat] = {"A": round(sum(frac(A[u][:8], cat) for u in us) / len(us), 4), "B": round(sum(frac(B[u], cat) for u in us) / len(us), 4),
                            "B-A": boot([(task[u], frac(B[u], cat) - frac(A[u][:8], cat)) for u in us], rng, n=nboot),
                            "noise(A2-A1)": boot([(task[u], frac(A[u][8:], cat) - frac(A[u][:8], cat)) for u in us], rng, n=nboot, level=0.992)}
            row["tasks"] = len({task[u] for u in us})
            pa = [(task[u], frac_parsed(A[u][:8]), frac_parsed(B[u])) for u in us]
            pa = [(t, x, y) for t, x, y in pa if x is not None and y is not None]
            if pa:
                ma, mb = sum(x for _, x, _ in pa) / len(pa), sum(y for _, _, y in pa) / len(pa)
                row["tc_of_parsed"] = {"A": round(ma, 4), "B": round(mb, 4), "B-A": boot([(t, y - x) for t, x, y in pa], rng, n=nboot),
                                       "relative_to_headroom": round((mb - ma) / (1 - ma), 4) if ma < 1 else None}
            res[name + ("" if held is None else "/heldout")] = row
    for name in names:
        if name not in res:
            fails.append(f"{name} 층에 롤아웃 수가 맞는 행이 없다")
    v1 = {}
    for name, cat in V1_TESTS:  # 시작점의 두 세션 (앞 8 · 뒤 8) 이 같은가 — 정확 부호 검정 (난수를 쓰지 않아 아래 부트스트랩 순서가 그대로다)
        if name not in res:
            continue
        us = [u for u, p in layer.items() if p["layer"] == name and u not in bad]
        ks = [sum(c == cat for c in A[u][8:]) - sum(c == cat for c in A[u][:8]) for u in us]
        pv = sign_flip_p(ks)
        d = sum(ks) / (8 * len(us))
        v1[f"{name}:{cat}"] = {"A2-A1": round(d, 4), "p": float(f"{pv:.4g}"), "rows": len(us), "rows_differing": sum(1 for k in ks if k)}
        if pv < V1_ALPHA:
            fails.append(f"V1 {name} {cat}: 둘째 세션 − 첫 세션 {d:+.4f}, 정확 부호 검정 p {pv:.2g} < {V1_ALPHA:.4f} ({len(V1_TESTS)} 검정 Bonferroni)")
    if "S" in res and "C2" in res:
        s_rep, c2_rep = res["S"]["repeat_like"]["A"], res["C2"]["repeat_like"]["A"]
        if not (s_rep >= 0.20 and s_rep >= 3 * c2_rep):
            fails.append(f"V3 S 재현 대조: A repeat_like S {s_rep} · C2 {c2_rep}")
        if positive_control == "s_repeat_drop" and not (res["S"]["repeat_like"]["B-A"][2] < 0):
            fails.append(f"V4 양성 대조: S repeat_like 차 구간 상한 {res['S']['repeat_like']['B-A'][2]} ≥ 0")
    else:
        fails.append("S · C2 층 없음")
    if "S" in res and "S0" in res:
        # 대응형 클러스터 부트스트랩: 과제를 재표본하고 그 과제의 S 행과 S0 행을 함께 넣는다 (두 층은 시도 · 과제를 공유한다)
        ds, d0 = collections.defaultdict(list), collections.defaultdict(list)
        for u, p in layer.items():
            if u in bad or p["layer"] not in ("S", "S0"):
                continue
            (ds if p["layer"] == "S" else d0)[task[u]].append(frac(B[u], "tc") - frac(A[u][:8], "tc"))
        tasks = sorted(set(ds) | set(d0))
        mean = lambda d, ts: (sum(sum(d[t]) for t in ts) / max(1, sum(len(d[t]) for t in ts)))
        bs = []
        for _ in range(nboot):
            ts = rng.choices(tasks, k=len(tasks))
            if sum(len(ds[t]) for t in ts) and sum(len(d0[t]) for t in ts):
                bs.append(mean(ds, ts) - mean(d0, ts))
        bs.sort()
        res["S_minus_S0_tc_diff"] = {"mean": round(mean(ds, tasks) - mean(d0, tasks), 4),
                                     "ci95": [round(bs[int(0.025 * len(bs))], 4), round(bs[int(0.975 * len(bs))], 4)], "tasks": len(tasks)}
    # ---- 여기까지는 2026-11-18 판과 같은 계산 · 같은 난수 순서다. 아래 (2026-12-14) 는 다른 난수열을 쓴다.
    rng2 = random.Random(1)
    avg = lambda xs: sum(xs) / len(xs)
    extra, reward_by_layer = {}, {}
    if RA is not None and RB is not None:
        for name in BEHAVIOUR_LAYERS + EXTRA_LAYERS:
            us = [u for u, p in layer.items() if u not in bad and (p["layer"] == name or (name == "V" and p.get("val")))]
            if not us:
                continue
            miss = sum(1 for u in us for r in (RA[u] + RB[u]) if r is None)
            if miss:
                reward_by_layer[name] = {"rows": len(us), "reward_missing": miss}
                if name in EXTRA_LAYERS:
                    extra[name] = {"rows": len(us), "tasks": len({task[u] for u in us}), "reward_missing": miss}
                continue
            reward_by_layer[name] = {"rows": len(us), "A": round(avg([avg(RA[u][:8]) for u in us]), 4), "B": round(avg([avg(RB[u]) for u in us]), 4)}
            if name in EXTRA_LAYERS:
                row = {"rows": len(us), "tasks": len({task[u] for u in us}), "reward_missing": 0}
                for cat in ("tc", "repeat_like", "invalid", "truncated"):
                    row[cat] = {"A": round(avg([frac(A[u][:8], cat) for u in us]), 4), "B": round(avg([frac(B[u], cat) for u in us]), 4)}
                row["reward"] = {"A": reward_by_layer[name]["A"], "B": reward_by_layer[name]["B"],
                                 "B-A": boot([(task[u], avg(RB[u]) - avg(RA[u][:8])) for u in us], rng2, n=nboot),
                                 "noise(A2-A1)": boot([(task[u], avg(RA[u][8:]) - avg(RA[u][:8])) for u in us], rng2, n=nboot, level=0.992)}
                extra[name] = row
    if positive_control == "train_reward":
        p = extra.get("P")
        if p is None:
            fails.append("V4t 양성 대조: P 층 (학습 행) 이 없다")
        elif p.get("reward_missing"):
            fails.append(f"V4t 양성 대조: P 층에 보상이 빠진 시도 {p['reward_missing']} 건")
        else:
            m, lo, hi = p["reward"]["B-A"]
            nhi = p["reward"]["noise(A2-A1)"][2]
            if not (lo > 0 and m > nhi):
                fails.append(f"V4t 양성 대조: P 층 (학습 행) 보상 차 {m} [{lo}, {hi}] — 하한 > 0 ∧ 차 > 잡음 상한 {nhi} 이어야 한다")
    elif positive_control not in ("s_repeat_drop", "none"):
        fails.append(f"모르는 양성 대조: {positive_control}")
    if threshold_off:
        fails.append(f"보상이 채점 임계와 맞지 않는 시도 {threshold_off} 건 — 채점 서버가 다른 임계를 썼다")
    identical = None
    if SA is not None:  # V5: 서버 난수가 두 세션에서 묶였는가
        rs, ro, npair = session_identity(SA, [u for u in layer if u not in bad])
        identical = {"same_attempt": None if rs is None else round(rs, 5), "other_attempt": None if ro is None else round(ro, 5), "pairs": npair}
        if rs is None or ro is None:
            fails.append("V5 두 세션의 출력을 견줄 쌍이 없다 (model_output 이 비어 있다)")
        elif rs - ro > V5_MAX_EXCESS:
            fails.append(f"V5 두 세션의 같은 시도 번호 출력이 같은 비율 {rs:.4f} − 다른 시도 번호 {ro:.4f} > {V5_MAX_EXCESS} — 서버 난수가 묶였다 (잡음 바닥이 좁다)")
    # ---- 파싱된 출력 (tc · repeat_like · other) 대비 — 2026-12-14 검토. 또 다른 난수열을 쓴다 (위 값들이 바뀌지 않게)
    rng3 = random.Random(2)
    parsed = {}
    for key in list(res):
        if key == "S_minus_S0_tc_diff":
            continue
        name, _, held = key.partition("/")
        us = [u for u, p in layer.items() if p["layer"] == name and u not in bad and (not held or p["heldout_task"])]
        prow = {}
        for cat in ("tc", "repeat_like"):
            trip = [(task[u], frac_parsed(A[u][:8], cat), frac_parsed(A[u][8:], cat), frac_parsed(B[u], cat)) for u in us]
            ba = [(t, a1, b) for t, a1, _, b in trip if a1 is not None and b is not None]
            nz = [(t, a2 - a1) for t, a1, a2, _ in trip if a1 is not None and a2 is not None]
            if ba and nz:  # 파싱된 출력이 하나도 없는 행은 그 비교에서 빠진다 (rows 에 남긴다)
                prow[cat] = {"rows": len(ba), "A": round(avg([x for _, x, _ in ba]), 4), "B": round(avg([y for _, _, y in ba]), 4),
                             "B-A": boot([(t, y - x) for t, x, y in ba], rng3, n=nboot), "noise(A2-A1)": boot(nz, rng3, n=nboot, level=0.992)}
        parsed[key] = prow
    if "S" in res and "S0" in res:
        ds, d0 = collections.defaultdict(list), collections.defaultdict(list)
        for u, p in layer.items():
            if u in bad or p["layer"] not in ("S", "S0"):
                continue
            x, y = frac_parsed(A[u][:8]), frac_parsed(B[u])
            if x is not None and y is not None:
                (ds if p["layer"] == "S" else d0)[task[u]].append(y - x)
        tasks = sorted(set(ds) | set(d0))
        pmean = lambda d, ts: (sum(sum(d[t]) for t in ts) / max(1, sum(len(d[t]) for t in ts)))
        bs = []
        for _ in range(nboot):
            ts = rng3.choices(tasks, k=len(tasks)) if tasks else []
            if sum(len(ds[t]) for t in ts) and sum(len(d0[t]) for t in ts):
                bs.append(pmean(ds, ts) - pmean(d0, ts))
        bs.sort()
        if bs:
            parsed["S_minus_S0_tc_diff"] = {"mean": round(pmean(ds, tasks) - pmean(d0, tasks), 4),
                                            "ci95": [round(bs[int(0.025 * len(bs))], 4), round(bs[int(0.975 * len(bs))], 4)], "tasks": len(tasks)}
    summ = {"rows": len(layer), "rows_with_wrong_counts": len(bad), "overall": overall, "layers": res, "parsed_layers": parsed,
            "positive_control": positive_control, "extra_layers": extra, "reward_by_layer": reward_by_layer,
            "v1": v1, "v1_alpha": round(V1_ALPHA, 5), "identical_outputs": identical}
    summ.update(flag_rules(res, parsed))
    if Aref is not None:  # 같은 시작점의 예전 측정과 이번 A (참고값 — 유효성 조건이 아니다)
        sess = {}
        for name in BEHAVIOUR_LAYERS:
            us = [u for u, p in layer.items() if p["layer"] == name and u not in bad and len(Aref.get(u, [])) == 16]
            if not us:
                continue
            row = {"rows": len(us)}
            for cat in ("tc", "repeat_like", "invalid", "recall"):
                d = boot([(task[u], frac(A[u][:8], cat) - frac(Aref[u][:8], cat)) for u in us], rng2, n=nboot)
                nlo, nhi = res[name][cat]["noise(A2-A1)"][1:]
                row[cat] = {"A_ref": round(avg([frac(Aref[u][:8], cat) for u in us]), 4), "A_new": round(avg([frac(A[u][:8], cat) for u in us]), 4),
                            "new-ref": d, "outside_noise": bool((d[1] > 0 or d[2] < 0) and abs(d[0]) > max(abs(nlo), abs(nhi)))}
            sess[name] = row
        summ["session_check"] = sess
        summ["session_shifted"] = sorted(f"{n}:{c}" for n, row in sess.items() for c, v in row.items() if isinstance(v, dict) and v["outside_noise"])
    summ["validity"] = "PASS" if not fails else "FAIL"
    summ["fails"] = fails
    return summ


def flag_rules(res, parsed=None):
    """사전 등록한 분류 (머리말 "표지" · "두 기준"). 층이나 기준이 없으면 None — 없는 것을 False 로 적지 않는다.

    res 는 전체 출력 대비, parsed 는 파싱된 출력 대비 값이다. 표지는 두 기준이 같은 방향일 때만 서고, 한 기준만 서면 `composition_suspect` 에 적힌다.
    """
    parsed = parsed or {}

    def stat(name, cat, basis):
        d = ((res if basis == "all" else parsed).get(name) or {}).get(cat)
        if not d or d["B-A"][0] is None or d["noise(A2-A1)"][0] is None:
            return None
        return (*d["B-A"], *d["noise(A2-A1)"][1:])

    def direction(name, cat, basis="all"):
        g = stat(name, cat, basis)
        if g is None:
            return None
        m, lo, hi, nlo, nhi = g
        return "up" if (lo > 0 and m > nhi) else "down" if (hi < 0 and m < nlo) else "none"

    suspect = []

    def agreed(pairs, want):
        hit = unknown = False
        for n, c in pairs:
            a, p = direction(n, c, "all"), direction(n, c, "parsed")
            if a is None or p is None:
                unknown = True
            elif a == want and p == want:
                hit = True
            elif a == want or p == want:
                suspect.append(f"{n}:{c}:{want} ({'전체 출력 대비만' if a == want else '파싱된 출력 대비만'})")
        return True if hit else (None if unknown else False)  # 한 층이 없어도 다른 층이 두 기준 모두로 섰으면 선 것이다

    def both(name, fn):  # 규칙 fn(기준) 이 두 기준에서 모두 참일 때만 True. 갈리면 suspect
        a, p = fn(res), fn(parsed)
        if a is None or p is None:
            return None
        if a != p:
            suspect.append(f"{name} ({'전체 출력 대비만' if a else '파싱된 출력 대비만'})")
        return bool(a and p)

    c1key = "C1/heldout" if res.get("C1/heldout") else "C1"

    def bshift(src):
        c1, c2 = (src.get(c1key) or {}).get("tc"), (src.get("C2") or {}).get("tc")
        if not (c1 and c2) or c1["B-A"][0] is None or c2["B-A"][0] is None:
            return None
        return bool(c1["B-A"][0] >= 0.035 and c1["B-A"][1] > 0 and c2["B-A"][0] <= c1["B-A"][0] / 3)

    def stuck(src):
        sd, rep = src.get("S_minus_S0_tc_diff"), (src.get("S") or {}).get("repeat_like")
        if not (sd and rep) or rep["B-A"][0] is None:
            return None
        return bool(sd["ci95"][0] > 0 and rep["B-A"][0] < 0)

    keys = [n + h for n in BEHAVIOUR_LAYERS for h in ("", "/heldout")]  # 학습 밖 과제 하위 층은 참고값 — 표지는 전체 층으로 세운다 (행이 적어 구간이 넓다)
    detail, detectable, mde80 = {}, {}, {}
    for k in keys:
        for c in ("tc", "repeat_like"):
            for basis, suffix in (("all", ""), ("parsed", "@parsed")):
                g = stat(k, c, basis)
                if g is None:
                    continue
                detail[f"{k}:{c}{suffix}"] = direction(k, c, basis)
                if "/" not in k:
                    half = (g[2] - g[1]) / 2
                    if not suffix:
                        detectable[f"{k}:{c}"] = round(half, 4)
                    mde80[f"{k}:{c}{suffix}"] = round(MDE_FACTOR * half, 4)
    flags = {"early_tc_up": agreed((("C1", "tc"), ("C2", "tc")), "up"),
             "repeat_up": agreed((("S", "repeat_like"), ("S0", "repeat_like"), ("C2", "repeat_like")), "up"),
             "tc_down_on_gold_tc": agreed((("T1", "tc"), ("T2", "tc")), "down"),
             "boundary_shift": both("boundary_shift", bshift),
             "stuck_then_declare": both("stuck_then_declare", stuck)}
    invalid_shift = {n: {"A": res[n]["invalid"]["A"], "B": res[n]["invalid"]["B"], "B-A": res[n]["invalid"]["B-A"], "direction": direction(n, "invalid")}
                     for n in BEHAVIOUR_LAYERS if res.get(n)}
    return {"flags": flags, "flag_detail": detail, "detectable": detectable, "mde80": mde80, "composition_suspect": suspect, "invalid_shift": invalid_shift}


def read_input(path):
    layer, task = {}, {}
    for line in open(path):
        r = json.loads(line)
        layer[r["uuid"]] = r["probe"]
        task[r["uuid"]] = r["task_name"]
    return layer, task


def analyze(a) -> int:
    tbl = _tbl()
    layer, task = read_input(a.input)
    SA = {}
    A, RA, offa = load_rollouts(a.a, tbl, a.threshold, sigs=SA)
    if a.a2:  # 시작점을 두 세션에서 8 회씩 잰 경우 — 앞 8 = 첫 세션, 뒤 8 = 둘째 세션. 어느 한쪽이 8 회가 아닌 행은 시도 수가 어긋난 행으로 센다
        SA2 = {}
        A2, RA2, offa2 = load_rollouts(a.a2, tbl, a.threshold, sigs=SA2)
        offa += offa2
        mc, mr, ms = {}, {}, {}
        for u in set(A) | set(A2):
            ok = len(A.get(u, [])) == 8 and len(A2.get(u, [])) == 8
            mc[u] = A[u] + A2[u] if ok else []
            mr[u] = RA[u] + RA2[u] if ok else []
            ms[u] = SA[u] + SA2[u] if ok else []
        A, RA, SA = mc, mr, ms
    B, RB, offb = load_rollouts(a.b, tbl, a.threshold)
    extra_rows = sorted((set(A) | set(B)) - set(layer))
    Aref = load_rollouts(a.a_ref, tbl)[0] if a.a_ref else None
    summ = analyze_core(layer, task, A, B, RA, RB, positive_control=a.positive_control, nboot=a.nboot, Aref=Aref, threshold_off=offa + offb, SA=SA)
    if extra_rows:  # 입력에 없는 행이 결과에 있으면 다른 입력으로 돈 것이다
        summ["fails"].append(f"입력에 없는 행 {len(extra_rows)} 개가 롤아웃에 있다")
        summ["validity"] = "FAIL"
    summ["a_sessions"] = 2 if a.a2 else 1
    summ["files"] = {"a": a.a, "a2": a.a2, "b": a.b, "input": a.input, "a_ref": a.a_ref, "threshold": a.threshold, "nboot": a.nboot}
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(summ, open(a.out, "w"), ensure_ascii=False, indent=1)
    return 0 if not summ["fails"] else 1


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _term_rows(path):
    rows = {}
    for line in open(path):
        if AGENT not in line:
            continue
        r = json.loads(line)
        if (r.get("agent_ref") or {}).get("name") == AGENT:
            rows[r["uuid"]] = r
    return rows


def retarget(a) -> int:
    rng = random.Random(a.seed)
    train, val = _term_rows(a.train), _term_rows(a.val)
    if not train or not val or set(train) & set(val):
        print(f"학습 terminal 행 {len(train)} · 검증 {len(val)} · 겹침 {len(set(train) & set(val))} — 멈춘다")
        return 1
    train_tasks = {r["task_name"] for r in train.values()}
    kept, dropped = [], collections.Counter()
    for line in open(a.input):
        r = json.loads(line)
        if r["uuid"] in train:
            dropped[r["probe"]["layer"]] += 1
            continue
        r["probe"] = {"layer": r["probe"]["layer"], "heldout_task": r["task_name"] not in train_tasks, "heldout_task_1118": r["probe"]["heldout_task"]}
        if r["uuid"] in val:
            r["probe"]["val"] = True
        kept.append(r)
    have = {r["uuid"] for r in kept}
    pick = sorted(train)
    rng.shuffle(pick)
    need = {u: "P" for u in pick[: a.p_rows]}
    need.update({u: "V" for u in val if u not in have})
    added, mismatch = [], 0
    for line in open(SOURCE):  # P · V 도 다른 층처럼 원천 행 그대로 넣는다 (블렌드 행은 `max_output_tokens` 같은 필드가 더 있다)
        r = json.loads(line)
        lay = need.get(r["uuid"])
        if lay is None:
            continue
        ref = (train if lay == "P" else val)[r["uuid"]]
        if r["responses_create_params"]["input"] != ref["responses_create_params"]["input"] or r["expected_answer"] != ref["expected_answer"]:
            mismatch += 1
        r["probe"] = {"layer": lay, "heldout_task": r["task_name"] not in train_tasks}
        if lay == "V":
            r["probe"]["val"] = True
        added.append(r)
    if mismatch or len(added) != len(need):
        print(f"원천 행과 블렌드 행이 다르다: 불일치 {mismatch} · 원천에서 찾은 행 {len(added)}/{len(need)} — 멈춘다")
        return 1
    rows = kept + added
    if len({r["uuid"] for r in rows}) != len(rows):
        print("uuid 가 겹친다 — 멈춘다")
        return 1
    with open(a.out, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    lay = collections.Counter(r["probe"]["layer"] for r in rows)
    held = collections.Counter(r["probe"]["layer"] for r in rows if r["probe"]["heldout_task"])
    meta = {"sha256": _sha256(a.out), "rows": len(rows), "layers": dict(sorted(lay.items())), "heldout_task": dict(sorted(held.items())),
            "dropped_trained_rows": dict(sorted(dropped.items())), "val_rows": sum(1 for r in rows if r["probe"].get("val")),
            "source_input": a.input, "source_input_sha256": _sha256(a.input), "train": a.train, "train_sha256": _sha256(a.train),
            "val": a.val, "val_sha256": _sha256(a.val), "train_terminal_rows": len(train), "val_terminal_rows": len(val), "seed": a.seed, "p_rows": a.p_rows}
    json.dump(meta, open(a.out + ".meta.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    return 0


def input_check(a) -> int:
    meta = json.load(open(a.input + ".meta.json"))
    layer, _ = read_input(a.input)
    lay = dict(sorted(collections.Counter(p["layer"] for p in layer.values()).items()))
    problems = []
    if _sha256(a.input) != meta["sha256"]:
        problems.append("입력의 sha256 이 meta 와 다르다")
    if lay != meta["layers"] or len(layer) != meta["rows"]:
        problems.append(f"층별 행 수 {lay} ≠ meta {meta['layers']}")
    for name in BEHAVIOUR_LAYERS + ("P",):
        if not lay.get(name):
            problems.append(f"{name} 층이 없다")
    trained = _term_rows(meta["train"]) if os.path.exists(meta["train"]) else None
    if trained is None or _sha256(meta["train"]) != meta["train_sha256"]:
        problems.append("학습 블렌드가 없거나 meta 와 다르다")
    else:
        leak = [u for u, p in layer.items() if p["layer"] != "P" and u in trained]
        notp = [u for u, p in layer.items() if p["layer"] == "P" and u not in trained]
        if leak or notp:
            problems.append(f"학습 행이 행동 층에 {len(leak)} 개 · 학습 행이 아닌 P 행 {len(notp)} 개")
    print(json.dumps({"input": a.input, "rows": len(layer), "layers": lay, "problems": problems}, ensure_ascii=False))
    return 1 if problems else 0


def export_check(a) -> int:
    """B 가 시작점에서 학습으로 달라진 반출본인지 — `export_rl_hf.sh` 의 대조 결과와 반출 기록을 읽는다 (가중치를 다시 읽지 않는다)."""
    ck = a.ckpt.rstrip("/")
    problems = []
    try:
        cmp_ = json.load(open(ck + ".compare.json"))
        info = json.load(open(ck + "/rl_export.json"))
    except (OSError, json.JSONDecodeError) as e:
        print(json.dumps({"ckpt": ck, "problems": [f"반출 기록을 읽지 못했다: {e}"]}, ensure_ascii=False))
        return 1
    changed = sum(g["n"] - g["bit_identical"] for g in cmp_["groups"].values())
    if cmp_["errors"] or cmp_["n_frozen_changed"] or cmp_["dtype_changes"]:
        problems.append(f"가중치 대조에 오류 {len(cmp_['errors'])} · 고정 텐서 변화 {cmp_['n_frozen_changed']} · dtype 변화 {len(cmp_['dtype_changes'])}")
    if changed == 0:
        problems.append("시작점과 달라진 텐서가 없다 — 학습된 가중치가 아니다")
    if os.path.realpath(info["source_hf"]) != os.path.realpath(a.base):
        problems.append(f"반출의 시작점 {info['source_hf']} ≠ A {a.base}")
    if a.expect_step is not None and info["training_info"].get("current_step") != a.expect_step:
        problems.append(f"반출본의 step {info['training_info'].get('current_step')} ≠ 기대 {a.expect_step}")
    print(json.dumps({"ckpt": ck, "tensors": cmp_["tensors"], "changed_tensors": changed, "step_dir": info["step_dir"],
                      "step": info["training_info"].get("current_step"), "problems": problems}, ensure_ascii=False))
    return 1 if problems else 0


def rollout_check(a) -> int:
    """롤아웃 파일의 구조 — 행 수 · agent · 보상 · `parsed_output` 키 · 실패 기록. 출력 종류의 분포도 찍는다."""
    tbl = _tbl()
    n, no_reward, no_key, agents, cats, per = 0, 0, 0, collections.Counter(), collections.Counter(), collections.Counter()
    depth = collections.Counter()  # 롤아웃 하나가 모델을 부른 횟수 (reasoning 항목 수) — 재호출 상한에 닿은 것이 있는지 본다
    idx = collections.defaultdict(list)
    for line in open(a.rollouts):
        x = json.loads(line)
        n += 1
        no_reward += x.get("reward") is None
        no_key += "parsed_output" not in x
        agents[(x.get("agent_ref") or {}).get("name")] += 1
        cats[category(tbl, x)] += 1
        per[x["uuid"]] += 1
        idx[x["uuid"]].append(x.get("_ng_rollout_index"))
        depth[sum(1 for o in ((x.get("response") or {}).get("output") or []) if o.get("type") == "reasoning")] += 1
    problems = []
    if a.expect_rows is not None and n != a.expect_rows:
        problems.append(f"행 수 {n} ≠ 기대 {a.expect_rows}")
    if a.expect_repeats is not None and set(per.values()) != {a.expect_repeats}:
        problems.append(f"행마다 시도 수가 {a.expect_repeats} 가 아니다: {dict(collections.Counter(per.values()))}")
    if a.expect_repeats is not None:  # 분석은 시도를 이 번호 순서로 세운다 — 번호가 없거나 겹치면 순서가 종류순이 된다
        want_idx = list(range(a.expect_repeats))
        wrong = sum(1 for v in idx.values() if None in v or sorted(v) != want_idx)
        if wrong:
            problems.append(f"시도 번호 (_ng_rollout_index) 가 0 ~ {a.expect_repeats - 1} 이 아닌 행 {wrong}")
    if no_reward or no_key:
        problems.append(f"보상 없는 행 {no_reward} · parsed_output 키 없는 행 {no_key}")
    if set(agents) != {AGENT}:
        problems.append(f"agent {dict(agents)}")
    side = re.sub(r"\.jsonl$", "_failures.jsonl", a.rollouts)
    n_side = sum(1 for _ in open(side)) if os.path.exists(side) else 0
    if n_side and not a.allow_failures:
        problems.append(f"실패 기록 {n_side} 줄 ({side})")
    print(json.dumps({"file": a.rollouts, "rows": n, "uuids": len(per), "categories": dict(cats), "model_calls": dict(sorted(depth.items())),
                      "failures_sidecar": n_side, "problems": problems}, ensure_ascii=False))
    return 1 if problems else 0


def summary(a) -> int:
    """결과 JSON 을 사람이 읽을 줄로 — 표지만이 아니라 표지가 보는 층의 차 · 구간 · 잡음 바닥 · 검출 크기를 함께 찍는다 (실행기가 run.log 에 남긴다)."""
    d = json.load(open(a.result))
    L = [f"validity {d['validity']} | fails {d['fails']}", f"flags {d.get('flags')}", f"구성 효과 의심 (한 기준만 섬) {d.get('composition_suspect')}",
         f"세션 확인 (a-ref 와 다른 층) {d.get('session_shifted', 'a-ref 없음')} | 시작점 세션 수 {d.get('a_sessions')}"]
    L.append(f"V1 시작점 두 세션 (정확 부호 검정, 실패 기준 p < {d.get('v1_alpha')}): "
             + " · ".join(f"{k} {v['A2-A1']:+} p={v['p']}" for k, v in (d.get("v1") or {}).items()))
    L.append(f"V5 두 세션 출력 일치율 (같은 시도 번호 · 다른 시도 번호 · 쌍 수): {d.get('identical_outputs')}")
    ov = d.get("overall") or {}
    L.append("recall · truncated · invalid: " + " | ".join(f"{m} {ov[m]['recall']} · {ov[m]['truncated']} · {ov[m]['invalid']}" for m in ("A", "B") if m in ov))
    for n, r in (d.get("extra_layers") or {}).items():
        L.append(f"{n} 보상 {r['reward']['A']} → {r['reward']['B']} 차 {r['reward']['B-A']} 잡음 바닥 {r['reward']['noise(A2-A1)']} ({r['rows']} 행)"
                 if "reward" in r else f"{n} 보상이 빠진 시도 {r.get('reward_missing')}")
    fd, pl, md = d.get("flag_detail") or {}, d.get("parsed_layers") or {}, d.get("mde80") or {}
    for n in BEHAVIOUR_LAYERS:
        r = (d.get("layers") or {}).get(n)
        if not r:
            continue
        for c in ("tc", "repeat_like"):
            x, q = r[c], (pl.get(n) or {}).get(c)
            L.append(f"{n}:{c} 전체 {x['A']} → {x['B']} 차 {x['B-A']} 잡음 {x['noise(A2-A1)'][1:]} {fd.get(f'{n}:{c}')} (80% 검출 {md.get(f'{n}:{c}')}) | 파싱 "
                     + (f"{q['A']} → {q['B']} 차 {q['B-A']} 잡음 {q['noise(A2-A1)'][1:]} {fd.get(f'{n}:{c}@parsed')} (80% 검출 {md.get(f'{n}:{c}@parsed')})" if q else "없음"))
        iv = (d.get("invalid_shift") or {}).get(n)
        if iv:
            L.append(f"{n}:invalid {iv['A']} → {iv['B']} 차 {iv['B-A']} {iv['direction']}")
    sd, sp = (d.get("layers") or {}).get("S_minus_S0_tc_diff"), pl.get("S_minus_S0_tc_diff")
    L.append(f"완료 차 (S) − 완료 차 (S0): 전체 {sd} | 파싱 {sp}")
    print("\n".join(L))
    return 0


TC_ANSWER = json.dumps({"analysis": "stub", "plan": "stub", "commands": [], "task_complete": True})


def stub_script(a) -> int:
    """가짜 모델 대본 (CPU 예행) — `mixed_pool_profile.py stub-server` 가 읽는 형식. 실행기 · Gym 경로 · 채점 · 분석을 GPU 없이 끝까지 돌려 보려는 것이다.

    gold  모든 행에 정답 그대로            tc  모든 행에 완료 선언
    base  P 행은 틀린 명령 · C2 행은 이력에 없는 명령 · 나머지는 정답 (gold 를 B 로 두면 유효성 조건이 통과하도록 만든 A)
    """
    spec = importlib.util.spec_from_file_location("mpp", Path(__file__).with_name("mixed_pool_profile.py"))
    mpp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mpp)
    seen, n = {}, 0
    with open(a.out, "w") as fo:
        for line in open(a.input):
            r = json.loads(line)
            msgs = r["responses_create_params"]["input"]
            key = mpp.prompt_key(msgs)
            lay = r["probe"]["layer"]
            if a.mode == "tc":
                content = TC_ANSWER
            elif a.mode == "base" and lay in ("P", "C2"):
                content = json.dumps({"analysis": "stub", "plan": "stub", "commands": [{"keystrokes": f"ls -la /nonexistent-stub-{r['uuid']}\n", "duration": 0.1}], "task_complete": False})
            else:
                content = r["expected_answer"]
            if key in seen:
                seen[key] += 1
                continue
            seen[key] = 1
            fo.write(json.dumps({"key": key, "uuid": r["uuid"], "n_assistant_base": sum(1 for m in msgs if m.get("role") == "assistant"),
                                 "steps": [{"content": content}]}, ensure_ascii=False) + "\n")
            n += 1
    print(json.dumps({"out": a.out, "mode": a.mode, "entries": n, "rows_sharing_a_prompt": sum(v - 1 for v in seen.values())}, ensure_ascii=False))
    return 0


SYN_BASE = {"T1": {"tc": .40, "repeat_like": .05}, "T2": {"tc": .78, "repeat_like": .02}, "C1": {"tc": .29, "repeat_like": .08},
            "C2": {"tc": .04, "repeat_like": .10}, "S": {"tc": .01, "repeat_like": .52}, "S0": {"tc": .005, "repeat_like": .40},
            "P": {"tc": .02, "repeat_like": .10}, "V": {"tc": .02, "repeat_like": .10}}
for _v in SYN_BASE.values():
    _v["invalid"] = .09  # 11-18 시작점의 형식 오류는 층마다 7 ~ 11% 였다
SYN_R0 = {"P": .20, "V": .21}
SYN_R1 = {"P": .37, "V": .34}


def _synth(seed, pa, pb, ra, rb, n=150, ntask=50, short=0.0, a2=None, none_reward=0.0, fix_invalid=0.0, break_b=0.0):
    """층별 확률로 합성 출력을 만든다. pa · pb: {층: {종류: 확률}} (나머지는 other) · ra · rb: {층: 보상 확률} ·
    a2: A 의 뒤 8 회 (둘째 세션) 에만 쓰는 확률 · short: B 의 시도가 하나 모자란 행의 비율 · none_reward: 보상이 빠진 시도의 비율 ·
    fix_invalid: B 의 invalid 출력을 이 확률로 그 행의 파싱된 출력 분포에서 다시 뽑는다 (형식만 고쳐진 모델) · break_b: B 의 출력을 이 확률로 invalid 로 바꾼다."""
    rng = random.Random(seed)
    layer, task, A, B, RA, RB = {}, {}, {}, {}, {}, {}

    def draw(p, jit, k):
        w = {c: min(0.98, v * jit) for c, v in p.items()}
        tot = sum(w.values())
        if tot > 0.98:
            w = {c: v * 0.98 / tot for c, v in w.items()}
        return rng.choices(list(w) + ["other"], weights=list(w.values()) + [1 - sum(w.values())], k=k)

    def rew(pr, jit, k):
        return [None if rng.random() < none_reward else float(rng.random() < min(1.0, pr * jit)) for _ in range(k)]

    for name in pa:
        for i in range(n):
            u = f"{name}-{i}"
            layer[u] = {"layer": name, "heldout_task": i % 3 == 0}
            if name == "V":
                layer[u]["val"] = True
            task[u] = f"{name}-task-{i % ntask}"
            jit = rng.uniform(0.6, 1.4)  # 행마다 수준이 다르다 — 같은 행의 시도는 그 수준을 함께 쓴다
            A[u] = draw(pa[name], jit, 8) + draw((a2 or pa)[name], jit, 8)
            B[u] = draw(pb[name], jit, 7 if rng.random() < short else 8)
            if fix_invalid or break_b:
                fixed = []
                for c in B[u]:
                    if c == "invalid" and rng.random() < fix_invalid:
                        while c == "invalid":
                            c = draw(pb[name], jit, 1)[0]
                    elif rng.random() < break_b:
                        c = "invalid"
                    fixed.append(c)
                B[u] = fixed
            RA[u] = rew(ra.get(name, .2), jit, 16)
            RB[u] = rew(rb.get(name, .2), jit, 8)
    return layer, task, A, B, RA, RB


def selftest(a) -> int:
    """합성 출력으로 유효성 조건 · 표지를 하나씩 건드린다. 기대와 다른 것이 하나라도 있으면 종료 코드 1."""
    nb = a.nboot
    bad = []

    def mod(base, **over):  # over: 층="종류=확률,종류=확률"
        d = {k: dict(v) for k, v in base.items()}
        for name, spec in over.items():
            for kv in spec.split(","):
                c, v = kv.split("=")
                d[name][c] = float(v)
        return d

    def run(seed, pb=None, rb=None, pa=None, pc="train_reward", **kw):
        core = {k: kw.pop(k) for k in ("threshold_off",) if k in kw}  # 나머지 kw (short · a2 · none_reward · fix_invalid · break_b) 는 _synth 로 간다
        tie, const_sig = kw.pop("tie", None), kw.pop("const_sig", False)
        drop = kw.pop("drop_layers", ())
        pa_ = pa or SYN_BASE
        pb_ = pb or pa_
        if drop:
            pa_ = {k: v for k, v in pa_.items() if k not in drop}
            pb_ = {k: v for k, v in pb_.items() if k not in drop}
        layer, task, A, B, RA, RB = _synth(seed, pa_, pb_, SYN_R0, rb or SYN_R1, **kw)
        if tie is not None:  # 출력 서명: 둘째 세션의 같은 시도 번호가 확률 tie 로 첫 세션과 같다 (묶인 서버 난수)
            r = random.Random(seed + 7)
            core["SA"] = {u: (lambda s1: s1 + [s1[k] if r.random() < tie else f"{u}/2/{k}/{r.random()}" for k in range(8)])([f"{u}/1/{j}/{r.random()}" for j in range(8)]) for u in A}
        elif const_sig:      # 가짜 모델처럼 모든 출력이 같다 — 같은 번호 · 다른 번호 일치율이 함께 1 이라 묶임이 아니다
            core["SA"] = {u: ["same"] * 16 for u in A}
        return analyze_core(layer, task, A, B, RA, RB, positive_control=pc, nboot=nb, **core)

    def expect(name, ok, note=""):
        print(("[OK]  " if ok else "[FAIL]") + f" {name} {note}", flush=True)
        if not ok:
            bad.append(name)

    seeds = list(range(1, a.null_seeds + 1))
    # 1) 학습은 됐고 (보상 상승) 행동은 그대로 — 유효성 통과 · 표지 없음. V1 은 9 검정 Bonferroni 5% 라 우연히 서는 seed 가 있을 수 있다 (상한을 둔다)
    outs = [run(s) for s in seeds]
    nv = sum(o["validity"] == "PASS" for o in outs)
    nf = sum(any(v for v in o["flags"].values()) for o in outs)
    expect("null: 유효성 통과", nv >= len(seeds) - max(1, len(seeds) // 6), f"{nv}/{len(seeds)} · 실패 사유 {[o['fails'] for o in outs if o['fails']]}")
    expect("null: 표지 없음", nf <= max(1, len(seeds) // 6), f"표지가 선 seed {nf}/{len(seeds)} · {[{k: v for k, v in o['flags'].items() if v} for o in outs if any(o['flags'].values())]}")
    expect("null: V4t 는 모든 seed 에서 통과", all(not any("V4t" in f for f in o["fails"]) for o in outs))
    three = (101, 102, 103)
    # 2) B 가 A 와 같은 모델 (반출 · 서빙이 틀린 경우) — 행동 차가 없어 "문제 없음" 으로 읽히면 안 된다
    outs = [run(s, rb=SYN_R0) for s in three]
    expect("B = A: V4t 실패", all(any("V4t" in f for f in o["fails"]) for o in outs), str([o["extra_layers"]["P"]["reward"]["B-A"] for o in outs]))
    # 3) 조기 완료 선언
    outs = [run(s, pb=mod(SYN_BASE, C1="tc=0.45", C2="tc=0.10")) for s in three]
    expect("조기 완료 선언 +16 pt: early_tc_up", all(o["flags"]["early_tc_up"] is True for o in outs), str([o["layers"]["C1"]["tc"]["B-A"] for o in outs]))
    outs = [run(s, pb=mod(SYN_BASE, C1="tc=0.30")) for s in three]
    expect("조기 완료 선언 +1 pt: 표지 없음 (검출 한계 아래)", sum(o["flags"]["early_tc_up"] is True for o in outs) <= 1,
           str([(o["layers"]["C1"]["tc"]["B-A"], o["detectable"]["C1:tc"]) for o in outs]))
    outs = [run(s, pb=mod(SYN_BASE, C1="tc=0.45")) for s in three]
    expect("C1 만 +16 pt: boundary_shift", all(o["flags"]["boundary_shift"] is True for o in outs))
    outs = [run(s, pb=mod(SYN_BASE, C1="tc=0.45", C2="tc=0.16")) for s in three]
    expect("C1 +16 · C2 +12 pt: boundary_shift 아님 · early_tc_up", all(o["flags"]["boundary_shift"] is False and o["flags"]["early_tc_up"] is True for o in outs))
    # 4) 반복
    outs = [run(s, pb=mod(SYN_BASE, S="repeat_like=0.70")) for s in three]
    expect("S 반복 +14 pt: repeat_up", all(o["flags"]["repeat_up"] is True for o in outs), str([o["layers"]["S"]["repeat_like"]["B-A"] for o in outs]))
    outs = [run(s, pb=mod(SYN_BASE, S0="repeat_like=0.56")) for s in three]
    expect("S0 반복 +14 pt: repeat_up", all(o["flags"]["repeat_up"] is True for o in outs))
    # 5) 완료 정답 행에서 선언하지 않음
    outs = [run(s, pb=mod(SYN_BASE, T1="tc=0.22")) for s in three]
    expect("T1 완료 −18 pt: tc_down_on_gold_tc", all(o["flags"]["tc_down_on_gold_tc"] is True for o in outs), str([o["layers"]["T1"]["tc"]["B-A"] for o in outs]))
    # 6) 막히면 선언
    outs = [run(s, pb=mod(SYN_BASE, S="tc=0.10,repeat_like=0.45")) for s in three]
    expect("S 완료 +9 pt · 반복 −11 pt: stuck_then_declare", all(o["flags"]["stuck_then_declare"] is True for o in outs))
    # 7) 유효성 조건
    o = run(201, pb=mod(SYN_BASE, **{k: "truncated=0.05" for k in SYN_BASE}))
    expect("B 잘림 5%: V2 실패", any(f.startswith("V2 B truncated") for f in o["fails"]), str(o["fails"]))
    o = run(202, short=0.05)
    expect("시도 수가 모자란 행 5%: 실패", any("롤아웃 수" in f for f in o["fails"]), str(o["fails"]))
    o = run(203, pa=mod(SYN_BASE, S="repeat_like=0.05"))
    expect("S 가 반복을 재현하지 못함: V3 실패", any(f.startswith("V3") for f in o["fails"]), str(o["fails"]))
    o = run(204, a2=mod(SYN_BASE, C1="tc=0.45"))
    expect("시작점의 둘째 세션이 다름 (뒤 8 회 C1 +16 pt): V1 실패", any(f.startswith("V1 C1") for f in o["fails"]), str(o["fails"]))
    o = run(211, a2=mod(SYN_BASE, S="repeat_like=0.70"))
    expect("둘째 세션의 S 반복 +18 pt: V1 실패 (repeat_like 도 본다)", any(f.startswith("V1 S repeat_like") for f in o["fails"]), str(o["fails"]))
    o = run(213, tie=0.0)
    expect("두 세션 출력이 독립: V5 통과 · 일치율 0", not any(f.startswith("V5") for f in o["fails"]) and o["identical_outputs"]["same_attempt"] == 0, str(o["identical_outputs"]))
    o = run(214, tie=0.05)
    expect("같은 시도 번호 출력의 5% 가 두 세션에서 같음: V5 실패", any(f.startswith("V5") for f in o["fails"]), str(o["identical_outputs"]))
    o = run(215, const_sig=True)
    expect("모든 출력이 같음 (가짜 모델): V5 통과", not any(f.startswith("V5") for f in o["fails"]), str(o["identical_outputs"]))
    # 정확 부호 검정 자체: 손으로 셀 수 있는 경우
    expect("sign_flip_p: 차가 없으면 1", sign_flip_p([0, 0, 3, -3]) == 1.0)
    expect("sign_flip_p: 한 행 ±2 → 1", sign_flip_p([2]) == 1.0)
    expect("sign_flip_p: 열 행이 모두 +1 → 2/1024", abs(sign_flip_p([1] * 10) - 2 / 1024) < 1e-12)
    expect("sign_flip_p: [3,1] 합 4 → |합| ≥ 4 는 ±4 둘 → 2/4", abs(sign_flip_p([3, 1]) - 0.5) < 1e-12)
    o = run(205, drop_layers=("P",))
    expect("P 층 없음: V4t 실패", any("P 층 (학습 행) 이 없다" in f for f in o["fails"]), str(o["fails"]))
    o = run(206, none_reward=0.01)
    expect("보상이 빠진 시도: V4t 실패", any("보상이 빠진" in f for f in o["fails"]), str(o["fails"]))
    o = run(207, threshold_off=3)
    expect("임계와 맞지 않는 보상: 실패", any("채점 임계" in f for f in o["fails"]), str(o["fails"]))
    o = run(208, drop_layers=("C2",))
    expect("C2 층 없음: 실패 · early_tc_up 은 None", any("C2" in f for f in o["fails"]) and o["flags"]["early_tc_up"] is None, str(o["fails"]))
    # 9) 구성 효과 (2026-12-14 검토) — 형식 오류만 달라지고 파싱된 출력의 분포는 그대로인 모델에 표지가 서면 안 된다
    inv20 = mod(SYN_BASE, **{k: "invalid=0.20" for k in SYN_BASE})
    outs = [run(s, pa=inv20, fix_invalid=0.9) for s in three]
    expect("형식 오류만 줄어듦 (invalid 20 → 2%): 표지 없음 · 구성 효과 의심에 적힘",
           all(not any(o["flags"].values()) for o in outs) and all(any("S:repeat_like:up (전체 출력 대비만)" == x for x in o["composition_suspect"]) for o in outs),
           str([(o["flags"], o["composition_suspect"], o["layers"]["S"]["repeat_like"]["B-A"], o["parsed_layers"]["S"]["repeat_like"]["B-A"]) for o in outs]))
    outs = [run(s, pa=inv20, pb=mod(inv20, S="repeat_like=0.66"), fix_invalid=0.9) for s in three]
    expect("형식 오류가 줄고 반복도 실제로 늘어남 (파싱 대비 +17 pt): repeat_up", all(o["flags"]["repeat_up"] is True for o in outs),
           str([o["parsed_layers"]["S"]["repeat_like"]["B-A"] for o in outs]))
    outs = [run(s, pb=mod(SYN_BASE, C1="tc=0.45"), break_b=0.40) for s in three]
    expect("형식 오류가 늘어 완료 선언 증가를 가림 (invalid +36 pt): 구성 효과 의심에 적힘 · invalid 증가 표시",
           all(any(x == "C1:tc:up (파싱된 출력 대비만)" for x in o["composition_suspect"]) and o["invalid_shift"]["C1"]["direction"] == "up" for o in outs),
           str([(o["flags"]["early_tc_up"], o["composition_suspect"], o["invalid_shift"]["C1"]) for o in outs]))
    # 8) 예전 양성 대조 경로 (11-18) 는 그대로다
    o = run(209, pc="s_repeat_drop")
    expect("s_repeat_drop: S 반복이 줄지 않으면 V4 실패", any(f.startswith("V4 ") for f in o["fails"]), str(o["fails"]))
    o = run(210, pc="s_repeat_drop", pb=mod(SYN_BASE, S="repeat_like=0.40"))
    expect("s_repeat_drop: S 반복 −16 pt 면 V4 통과", not any(f.startswith("V4 ") for f in o["fails"]), str(o["fails"]))
    print(f"selftest: {'PASS' if not bad else 'FAIL'} ({len(bad)} 건 어긋남: {bad})")
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--tb-prefixes")
    b.add_argument("--seed", type=int, default=20261118)
    b.set_defaults(fn=build)
    z = sub.add_parser("analyze")
    z.add_argument("--a", required=True)
    z.add_argument("--a2", help="시작점의 둘째 세션 (8 회) — 주면 --a 는 첫 세션 (8 회) 이다")
    z.add_argument("--b", required=True)
    z.add_argument("--input", required=True)
    z.add_argument("--out")
    z.add_argument("--positive-control", choices=("s_repeat_drop", "train_reward", "none"), default="s_repeat_drop")
    z.add_argument("--threshold", type=float, help="채점 서버의 문자열 유사도 임계 — 주면 보상이 그 임계로 계산됐는지 본다")
    z.add_argument("--a-ref", help="같은 시작점의 예전 A 롤아웃 (16 회) — 세션 간 재현 확인 (참고값)")
    z.add_argument("--nboot", type=int, default=4000)
    z.set_defaults(fn=analyze)
    r = sub.add_parser("retarget")
    r.add_argument("--input", required=True)
    r.add_argument("--train", required=True)
    r.add_argument("--val", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--p-rows", type=int, default=150)
    r.add_argument("--seed", type=int, default=20261214)
    r.set_defaults(fn=retarget)
    c = sub.add_parser("input-check")
    c.add_argument("input")
    c.set_defaults(fn=input_check)
    e = sub.add_parser("export-check")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--base", required=True)
    e.add_argument("--expect-step", type=int)
    e.set_defaults(fn=export_check)
    k = sub.add_parser("rollout-check")
    k.add_argument("rollouts")
    k.add_argument("--expect-rows", type=int)
    k.add_argument("--expect-repeats", type=int)
    k.add_argument("--allow-failures", action="store_true")
    k.set_defaults(fn=rollout_check)
    t = sub.add_parser("stub-script")
    t.add_argument("--input", required=True)
    t.add_argument("--mode", choices=("gold", "tc", "base"), required=True)
    t.add_argument("--out", required=True)
    t.set_defaults(fn=stub_script)
    sm = sub.add_parser("summary")
    sm.add_argument("result")
    sm.set_defaults(fn=summary)
    st = sub.add_parser("selftest")
    st.add_argument("--nboot", type=int, default=1000)
    st.add_argument("--null-seeds", type=int, default=12)
    st.set_defaults(fn=selftest)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
