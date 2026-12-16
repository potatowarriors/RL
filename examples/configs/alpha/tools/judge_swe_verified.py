#!/usr/bin/env python3
"""SV1 — SWE-bench Verified 를 컴퓨팅 노드에서 잰 결과 (`runs/eval_swe_student.sh`, Gym `swe_agents` + Apptainer) 의 유효성 점검과 모델 간 짝 비교.
CPU · 읽기 전용. 게이트 정의는 docs/GATES.md "SV1".

  judge_swe_verified.py smoke   --input <jsonl> --tag <tag> [--regrade <tag>:<재채점 tag>]
  judge_swe_verified.py check   --input <jsonl> --tag <tag> [--k 1] [--regrade <tag>:<재채점 tag>]          실행 하나의 유효성 (본 측정의 실행마다, 다음 실행 전에)
  judge_swe_verified.py compare --input <jsonl> --a <tag[+tag]> --b <tag[+tag]> [--k 1] [--aa <tag>,<tag>]
                                [--golden <tag>[,<tag>…]] [--noop <tag>[,<tag>…]] [--regrade <tag>:<재채점 tag>[,…]]
  judge_swe_verified.py selftest <빈 디렉토리>
  공통: [--root <측정 디렉토리, 기본 $NRL_ROOT/p0_measure/swe>] [--snap-dir <실행 환경 기록, 기본 $NRL_ROOT/p0_measure/swe_verified/snap>] [--no-snap] [--expect key=value …]
    `tag1+tag2` 는 같은 모델을 같은 입력으로 두 번 돌려 합친 것이다 (과제별 해결률 = 유효 행의 평균).
    --aa 는 같은 체크포인트를 두 번 잰 실행 쌍이다 (--a 로 합친 두 tag). 둘이 구분되면 기준이 불안정한 것이라 판정하지 않는다.
    --golden 은 정답 패치 검증, --noop 은 아무것도 고치지 않는 패치의 음성 대조, --regrade 는 그 실행이 낸 패치를 CPU 로 다시 채점한 실행이다.
    --expect 는 기대 조건을 바꾼다 (과거 실행으로 도구를 대조할 때만). 하나라도 주면 출력의 판정 줄에 "SV1 판정 아님" 이 붙는다.
    빠진 대조는 판정 줄에 "… 없음" 으로 붙는다. SV1 의 판정은 그 꼬리가 하나도 없는 것만이다.

정의 (2026-12-16, 실행 전에 적음 · 같은 날 독립 검토 1 차의 지적으로 고침. 조건 대조 · 짝 부트스트랩은 12-01 에 세 차례 검토받은 `compare_start_eval.py` 와 같다)
- 채점됨: 패치를 낸 행에서 `final_eval_time` > 0 · `final_eval_apptainer_spinup_time` ≥ 0 · 채점 메모리 초과 아님 · 채점 시간 초과 아님 · `resolved` 가 bool.
  패치를 냈는데 이 조건에 못 미치는 행은 **채점 미완료** 다 (채점 컨테이너가 죽은 행의 spinup 은 음수 −1.8e9 또는 None 이다 — `evalstart_s60` 의 두 행).
- 해결: 채점된 행의 `resolved` 가 참. 턴 · 문맥 한도에 걸린 행도 낸 패치가 채점을 통과하면 해결로 센다 (SWE-bench 표준 — 낸 패치로 판정한다.
  과거 측정에서 시간 초과 · 메모리 초과 행은 전부 패치가 없었다). 보상 (`reward`) 은 쓰지 않는다.
- 무효 행: 응답에 모델 출력 (reasoning · function_call · assistant 메시지) 이 하나도 없는 롤아웃 + 없는 행 + 채점 미완료 행. `per_turn_metrics` 가 빈 것으로 보지 않는다
  (시간 초과 · 메모리 초과 행은 모델이 수백 번 불렸어도 비어 있다).
- 머리 숫자: 해결 행 / (과제 수 × 반복) — 무효 행 · 시간 초과 · 메모리 초과는 실패로 센다. Wilson 95% 구간.
- 짝 비교: 두 모델 모두 유효 행이 있는 과제에서 d = (B 의 과제별 해결률) − (A 의 과제별 해결률), Δ = 평균, 95% 구간 = 과제 단위 짝 부트스트랩
  (10,000 회, 시드 0, 2.5 ~ 97.5 백분위). 구간이 0 을 빼면 "구분됨", 포함하면 "구분 안 됨". 반복이 1 회씩이면 McNemar 정확 검정의 p 를 참고로 낸다. 부호는 B − A.
- 다른 경로의 값 (gpu06 mini-swe-agent 의 12.0 등) 과는 견주지 않는다 — 하니스 · 한도 · 프롬프트가 다르다.

판정하지 않고 보고하는 조건 (하나라도 걸리면 종료 코드 2 "판정 불가"). 비율 임계는 합친 값이 아니라 **실행 (tag) 마다** 건다.
① 행: 행 수 ≠ 과제 수 × 반복 · 실패 파일에 행이 있음 · (과제, 반복) 중복 · 입력에 없는 과제 · 반복보다 행이 많은 과제
② 무효: 무효율 2% 초과 (같은 실행기의 과거 측정 다섯 번은 0 ~ 0.5%) · 유효 행이 없는 과제 5% 초과
③ 실행 로그: 마지막 `eval rc` 가 0 이 아님 · `MEM_STOP` · `ABORT` · `fleet at end` 가 8/8 이 아님 · `DONE` 줄 없음
④ 조건: 기대 조건 (EXPECT) 과 다름 · 실행끼리 실행 조건 (armed 줄 · 설정 · 적용된 Gym 패치 목록) 이 다름 · 설정의 입력 경로가 인자와 다름 · 반복 수가 인자와 다름 ·
   행의 실행 설정 (에이전트 코드 커밋 · 프롬프트 틀 · 시간 한도 · 메모리 감시 · 추론 인자 등 SIG_KEYS) 이 한 실행 안에서 둘 이상이거나 실행끼리 다름 ·
   실행 환경 기록 (`runs/sv1_run.sh` 가 기동 직전에 쓰는 코드 해시 · Gym 커밋과 미커밋 변경 해시 · 환경변수) 이 없거나 실행끼리 다르거나 기대와 다름
⑤ 행이 말하는 서버 설정: 턴 한도 · 시간 한도 · 메모리 상한이 기대와 다름 · 메모리 감시가 꺼져 있음 · 에이전트 틀 · 프롬프트 틀이 기대와 다름 · 정답 패치 모드가 켜진 행 ·
   서버 로그에 메모리 감시가 도중에 꺼졌다는 줄 (`monitoring disabled`) · 서버 로그를 읽지 못함
⑥ 이미지: 행의 컨테이너 파일 이름이 `swebench_sweb.eval.x86_64.<과제 ID, __ → _1776_>.sif` 가 아님 (Gym 의 부분 일치 검색이 다른 이미지를 집은 경우)
⑦ 체크포인트: 두 모델이 같음 · 합친 실행끼리 다름 · --aa 가 --a 로 합친 서로 다른 두 실행이 아님
⑧ 엔진: `analyze_swe_cache_run.py` 종료 코드 2 (정지 · 느린 엔진 · 재기동 · 캐시 깨짐) 또는 분석 실패. 3 (판정하지 못함) 은 적기만 한다.
   이 분석기에는 알려진 오탐 둘이 있다 (KNOWN_ISSUES 12-01) — 걸리면 그 진단을 거친 뒤 사람이 판정한다.
⑨ 속도 한계: 에이전트 시간 초과가 유효 행의 5% 초과. 캐시를 켠 과거 측정 넷은 0 ~ 1.8% 이고 캐시를 끈 측정 하나는 40% 였다 (그 둘은 캐시 말고도 조건이 달랐다) —
   5% 는 그 사이에 둔 임의 상수다. 넘으면 능력이 아니라 처리 속도를 잰 것으로 보고 판정하지 않는다.
⑩ 채점 상태: resolved 와 reward 가 어긋나는 행 · 채점이 끝나지 않았는데 resolved 인 행 · 채점된 행인데 채점 보고서 (`report.json`) 가 없거나 보고서의 resolved 가 행과 다름 ·
   재채점 (--regrade) 이 원래 채점과 다른 행이 하나라도 있음 (과거 대조 261/261 일치) · 재채점 결과가 없는 행
⑪ 정답 패치 검증 (--golden) · 음성 대조 (--noop): 검증 행이 정답 패치 모드가 아님 · 전 과제를 덮지 않음 · 채점이 끝나지 않은 과제 · 음성 대조 행에 표지 패치가 없음
   (정답 패치 실행을 잘못 준 경우) · 아무것도 고치지 않았는데 통과한 과제가 1% 초과. 정답 패치가 실패한 과제와 음성 대조에서 통과한 과제는 목록으로 내고
   머리 숫자에서 빼지 않는다 (표준 분모 유지). 그 과제를 뺀 값은 보조로 낸다.
⑫ 기준 안정성 (--aa): 같은 체크포인트 두 실행의 차이의 95% 구간이 0 을 뺌 · 두 실행의 건강 지표 비율이 다름 (⑮ 와 같은 검정)
⑬ 채점 미완료: 패치를 냈는데 채점이 끝나지 않은 행이 1% 초과 (과거 측정 다섯 번은 0 ~ 0.5%)
⑭ 실행 건강: 결과가 돌아온 도구 호출이 하나도 없는 행이 1% 초과 (과거 0 ~ 0.2%) · `agent_error_kind` 가 other 인 행이 3% 초과 (과거 0.2 ~ 2.5%)
⑮ 실행 간 비율 차이: 무효 · 채점 미완료 · 도구 호출 없음 · other · 시간 초과의 비율이 B 와 A 사이에서 다름 (지표마다 Fisher 정확 검정 p < 0.002, 다섯을 합쳐 0.01).
   한쪽 실행에만 난 고장은 절대 임계 아래여도 여기서 걸린다. 한도에 걸린 행 (턴 · 문맥) 의 비율은 모델의 행동이라 적기만 한다.
스모크 (smoke) 는 ① ~ ⑥ · ⑧ · ⑩ · ⑬ · ⑭ 에 더해: 무효 행 0 · 모든 행에 결과가 돌아온 도구 호출 1 개 이상 · 패치를 낸 행이 1 개 이상이고 그 행이 전부 채점됨 ·
채점 보고서에서 패치가 적용된 행이 1 개 이상 · 끝의 잔재 (컨테이너 · Gym 서버) 0. 스모크의 해결 수는 적기만 한다 (0 이어도 통과).

이 도구가 보지 않는 것: 모델 서버가 낸 토큰의 정확성 (서빙 게이트의 몫) · 채점기 자체 (정답 패치 검증과 음성 대조의 몫) · 과제 난이도의 대표성 ·
채점 보고서를 에이전트가 바꿔 쓴 경우 (재채점의 몫) · 실행 환경 기록과 실제 실행 사이에 바뀐 코드 (기록과 기동이 한 스크립트 안에서 이어진다는 것에 기댄다) ·
채점 미완료 행이 임계 (1%) 아래로 한쪽에만 있을 때의 선택 효과 (그 과제는 짝에서 빠진다 — 건수는 실행별 줄에 적는다).
"""
import argparse
import collections
import glob
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys

NRL = os.environ.get("NRL_ROOT", "/home/work/vidsearch/tools/nemo_rl")
ANALYZER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze_swe_cache_run.py")
EXPECT = {  # 실행기 armed 줄 · overrides.yaml · 행의 instance_config 가 이 값이어야 한다 (RL_PLAN 결정 122 에서 정한 SV1 조건)
    "turns": "200", "agent_timeout": "1800", "mem_mb": "32768", "maxlen": "131072", "conc": "128",
    "prefix_cache": "1", "prompt_mix": "codeact", "model_cfg": "alpha_vllm_model_swe_8k_direct.yaml",
    "agent_cls": "CodeActAgent", "agent_ref": "swe_agents_val", "image": "swebench_sweb.eval.x86_64.",
    "prompt_tpl": "prompts/openhands/system_prompt.j2",
}
EXPECT_SNAP = {"MEM_STOP_GIB": "1400", "RAY_HEAD": "local", "EVAL_NODE": "main1", "GPU_SCOPE": "node", "HARNESS_UNPATCHED_OK": "0", "DRY": "0", "STUB": "0"}   # 실행 환경 기록 (`runs/sv1_run.sh`) 이 이 값이어야 한다
LIM = {"invalid": 0.02, "ungraded": 0.01, "zero_exec": 0.01, "other": 0.03, "timeout": 0.05, "novalid": 0.05, "noop_pass": 0.01}
P_DIFF = 0.002          # ⑮ ⑫ 지표 하나의 Fisher 정확 검정 유의수준 (지표 다섯 → 합쳐 0.01)
NOOP_MARK = "zz_alpha_noop_marker.txt"   # `make_noop_input.py` 가 넣는 아무것도 고치지 않는 패치의 파일 이름
NOOP_MARKS = (NOOP_MARK, "sv1_negative_control.txt")   # 둘째는 12-16 첫 음성 대조 (`golden_verified_negctl1`) 가 쓴 이름
SIG_KEYS = ("agent_framework", "agent_framework_commit", "agent_config", "agent_tools_file", "agent_max_turns", "swebench_agent_timeout", "swebench_tests_timeout",
            "command_exec_timeout", "apptainer_memory_limit_mb", "memory_watchdog_enabled", "memory_watchdog_poll_interval_s", "resolved_agent_cls",
            "resolved_system_prompt_template", "resolved_user_prompt_template", "resolved_camel_case_tool_names", "resolved_diversify_tool_names", "inference_params",
            "container_formatter", "skip_verification", "token_id_capture", "opencode_subagents_enabled", "opencode_patch_mode", "model_server_name")
SNAP_SKIP = ("tag", "time", "ck", "repo_head", "pai_head")   # 실행끼리 달라도 되는 항목 (리포 HEAD 는 문서 커밋으로 바뀐다 — 코드는 파일 해시로 대조한다)
TPL_KEYS = ("resolved_agent_cls", "resolved_system_prompt_template", "resolved_user_prompt_template")
HEALTH = (("invalid", "무효", "exp"), ("ungraded", "채점 미완료", "exp"), ("zero_exec", "도구 호출 없음", "exp"), ("other", "other", "exp"), ("timeout", "시간 초과", "nvalid"))
SELFTEST = False   # selftest 에서만 참 — 합성 디렉토리의 SELFTEST_ENGINE_RC 를 엔진 분석 결과로 쓴다


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def mcnemar_p(n01, n10):
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def fisher_p(a, n1, b, n2):
    """2×2 표 (a/n1 대 b/n2) 의 양측 Fisher 정확 검정 — 관측한 표보다 확률이 크지 않은 표의 확률 합."""
    K = a + b; N = n1 + n2
    if N == 0 or K == 0 or K == N or n1 == 0 or n2 == 0:
        return 1.0
    tot = math.comb(N, K); pm = lambda x: math.comb(n1, x) * math.comb(n2, K - x) / tot
    p0 = pm(a)
    return min(1.0, sum(p for p in (pm(x) for x in range(max(0, K - n2), min(K, n1) + 1)) if p <= p0 * (1 + 1e-9)))


def boot(d):
    rng = random.Random(0); m = sum(d) / len(d)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(10000))
    return m, bs[250], bs[9749]


def read_tasks(path):
    tasks = [json.loads(l)["responses_create_params"]["metadata"]["instance_id"] for l in open(path)]
    assert len(set(tasks)) == len(tasks), "입력에 같은 과제가 두 번 있다"
    return tasks


def conditions(root, tag, agent_ref):
    d = f"{root}/{tag}"; log = open(f"{d}/run.log", errors="replace").read()
    armed = [l for l in log.splitlines() if "] armed: " in l]
    kv = dict(re.findall(r"(\w+)=(\S+)", armed[-1].split("armed: ", 1)[1])) if armed else {}
    y = open(f"{d}/overrides.yaml").read()
    blk = re.split(rf"(?m)^{re.escape(agent_ref)}:\s*$", y, maxsplit=1)
    blk = re.split(r"(?m)^\S", blk[1], maxsplit=1)[0] if len(blk) == 2 else ""
    g = lambda key: (re.search(rf"(?m)^\s*{key}:\s*(\S+)", blk) or [None, None])[1]
    cond = {k: kv.get(k) for k in ("node", "gym_dir", "ray", "model_cfg", "prefix_cache", "prompt_mix", "input", "repeats", "conc", "turns", "agent_timeout", "mem_mb", "maxlen", "gym")}
    cond.update({f"yaml.{k}": g(k) for k in ("agent_max_turns", "concurrency", "swebench_agent_timeout", "apptainer_memory_limit_mb", "agent_prompt_override_random", "dataset_path")})
    cond["gym_patches"] = ",".join(sorted({f"{os.path.basename(p)}@{where}" for p, where in re.findall(r"(?m)^APPLIED\s+(\S+)\s+\((\S+)\)", log)})) or None
    return cond, kv.get("ck"), log


def engine(root, tag):
    f = f"{root}/{tag}/SELFTEST_ENGINE_RC"
    if SELFTEST and os.path.exists(f):
        return int(open(f).read().strip()), ""
    pr = subprocess.run([sys.executable, "-I", ANALYZER, tag], capture_output=True, text=True, env=dict(os.environ, SWE_MEASURE_ROOT=root))
    warn = [l.strip()[:170] for l in pr.stdout.splitlines() if "⚠" in l or "정지" in l or "판정" in l][:4]
    return pr.returncode, " / ".join(warn) if pr.returncode in (0, 2, 3) else pr.stderr.strip()[-200:]


def find_report(pdir, iid):
    """채점 컨테이너가 남긴 report.json 에서 이 과제의 항목을 찾는다 (에이전트 실행 · 정답 패치 검증은 위치가 다르다)."""
    if not pdir or not os.path.isdir(pdir):
        return None
    base = glob.escape(pdir)
    pats = ("eval_results/report.json", f"*/golden_patch_verification/{glob.escape(iid)}/report.json", "*/report.json", "*/*/report.json", "*/*/*/report.json")
    seen = set()
    for paths in ([p for pat in pats for p in glob.glob(os.path.join(base, pat))], glob.iglob(os.path.join(base, "**", "report.json"), recursive=True)):
        for p in paths:
            if p in seen:
                continue
            seen.add(p)
            try:
                j = json.load(open(p))
            except (OSError, ValueError):
                continue
            if isinstance(j, dict) and isinstance(j.get(iid), dict):
                return j[iid]
    return None


def load_tag(root, tag, tasks, expect, problems, mode="agent"):
    """한 실행의 행을 읽고 ① ⑤ ⑥ ⑩ (행 안에서 볼 수 있는 것) 을 problems 에 적는다. mode: agent | golden | noop"""
    d = f"{root}/{tag}"; T = dict(tag=tag, rows=[], n=0, nfail=0, refs=set(), sigs=collections.Counter(), mode=mode)
    if not os.path.exists(f"{d}/rollouts.jsonl"):
        problems.append(f"{tag}: rollouts.jsonl 이 없다"); return T
    tset = set(tasks); seen = set(); bad = collections.Counter(); ex = {}
    def flag(kind, example):
        bad[kind] += 1; ex.setdefault(kind, example)
    isnum = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    for line in open(f"{d}/rollouts.jsonl"):
        r = json.loads(line); T["n"] += 1
        iid = r["responses_create_params"]["metadata"]["instance_id"]; key = (r.get("_ng_task_index"), r.get("_ng_rollout_index"))
        if key in seen: flag("dup", iid)
        seen.add(key)
        out = (r.get("response") or {}).get("output") or []
        model_out = sum(o.get("type") in ("reasoning", "function_call") or (o.get("type") == "message" and o.get("role") == "assistant") for o in out)
        done_ids = {o.get("call_id") for o in out if o.get("type") == "function_call_output"}
        executed = sum(o.get("type") == "function_call" and o.get("call_id") in done_ids for o in out)
        ic = r.get("instance_config") or {}; T["refs"].add((r.get("agent_ref") or {}).get("name"))
        patch = bool(r.get("patch_exists")); fe = r.get("final_eval_time"); sp = r.get("final_eval_apptainer_spinup_time")
        eoom = bool(r.get("eval_oom_killed")); eto = bool(r.get("eval_timed_out"))
        graded = "nopatch" if not patch else ("ok" if isnum(fe) and fe > 0 and isnum(sp) and sp >= 0 and not eoom and not eto and isinstance(r.get("resolved"), bool) else "ungraded")
        res = r.get("resolved") is True; rew = r.get("reward"); mp = r.get("model_patch") or ""
        if res != (rew == 1.0): flag("score", iid)
        if res and graded != "ok": flag("res_ungraded", f"{iid} ({graded})")
        if iid not in tset: flag("extra", iid)
        want = expect["image"] + iid.replace("__", "_1776_") + ".sif"
        if expect["image"] != "any" and os.path.basename(str(ic.get("container"))) != want: flag("image", f"{iid} → {os.path.basename(str(ic.get('container')))}")
        if bool(ic.get("verify_golden_patch")) != (mode != "agent"): flag("golden_mode", iid)
        if mode == "noop" and not any(m in mp for m in NOOP_MARKS): flag("noop_mark", iid)
        if mode == "golden" and any(m in mp for m in NOOP_MARKS): flag("golden_is_noop", iid)
        if mode == "agent":
            for ckey, ekey in (("agent_max_turns", "turns"), ("swebench_agent_timeout", "agent_timeout"), ("apptainer_memory_limit_mb", "mem_mb")):
                if str(ic.get(ckey)) != expect[ekey]: flag(ckey, f"{iid}: {ic.get(ckey)}")
            if ic.get("memory_watchdog_enabled") is not True: flag("watchdog", iid)
            if expect["agent_cls"] != "any" and ic.get("resolved_agent_cls") != expect["agent_cls"]: flag("agent_cls", f"{iid}: {ic.get('resolved_agent_cls')}")
            if expect["prompt_tpl"] != "any" and not str(ic.get("resolved_system_prompt_template")).endswith(expect["prompt_tpl"]): flag("prompt_tpl", f"{iid}: {ic.get('resolved_system_prompt_template')}")
            # 틀을 섞은 과거 실행 (--expect agent_cls=any) 은 틀 세 항목이 행마다 다르다 — 그때만 그 셋을 서명에서 뺀다
            T["sigs"][json.dumps([None if expect["agent_cls"] == "any" and k in TPL_KEYS else ic.get(k) for k in SIG_KEYS], sort_keys=True, default=str)] += 1
        T["rows"].append(dict(tag=tag, iid=iid, model=model_out > 0, graded=graded, valid=(model_out > 0 or mode != "agent") and graded != "ungraded", res=res and graded == "ok", raw_res=res,
                              timeout=bool(r.get("agent_timed_out")), oom=bool(r.get("oom_killed")), eoom=eoom, etimeout=eto, kind=str(r.get("agent_error_kind")), patch=patch, has_patch_text=bool(mp.strip()),
                              executed=executed, calls=sum(o.get("type") == "reasoning" for o in out), run=float(r.get("openhands_run_time") or 0), peak=float(r.get("agent_peak_rss_mb") or 0),
                              pdir=ic.get("persistent_dir")))
    msg = {"dup": "① (과제, 반복) 중복", "score": "⑩ resolved 와 reward 가 어긋나는 행", "res_ungraded": "⑩ 채점이 끝나지 않았는데 resolved 인 행", "extra": "① 입력에 없는 과제의 행",
           "image": "⑥ 컨테이너 이미지가 기대한 파일이 아닌 행", "golden_mode": "⑤ 정답 패치 모드가 켜진 행" if mode == "agent" else "⑪ 정답 패치 모드가 아닌 행",
           "noop_mark": "⑪ 음성 대조인데 아무것도 고치지 않는 패치의 표지가 없는 행", "golden_is_noop": "⑪ 정답 패치 검증인데 아무것도 고치지 않는 패치인 행",
           "agent_max_turns": "⑤ 턴 한도가 기대와 다른 행", "swebench_agent_timeout": "⑤ 시간 한도가 기대와 다른 행", "apptainer_memory_limit_mb": "⑤ 메모리 상한이 기대와 다른 행",
           "watchdog": "⑤ 메모리 감시가 꺼진 행", "agent_cls": "⑤ 에이전트 틀이 기대와 다른 행", "prompt_tpl": "⑤ 프롬프트 틀이 기대와 다른 행"}
    for kind, cnt in bad.items():
        problems.append(f"{tag}: {msg[kind]} {cnt} 개 (예: {ex[kind]})")
    if mode == "agent" and len(T["sigs"]) > 1:
        problems.append(f"{tag}: ④ 행의 실행 설정이 한 실행 안에서 {len(T['sigs'])} 가지다 (행 수 {sorted(T['sigs'].values(), reverse=True)})")
    ff = f"{d}/rollouts_failures.jsonl"; T["nfail"] = sum(1 for _ in open(ff)) if os.path.exists(ff) else 0
    if T["nfail"]: problems.append(f"{tag}: ① 실패 파일에 {T['nfail']} 행")
    return T


def load_model(root, spec, tasks, k, expect, problems, mode="agent"):
    """한 모델 (tag 또는 tag1+tag2). 행 수 · 과제별 행 수는 실행마다 본다."""
    tags = spec.split("+"); runs = []
    for tag in tags:
        T = load_tag(root, tag, tasks, expect, problems, mode); runs.append(T)
        if T["n"] != k * len(tasks): problems.append(f"{tag}: ① 행 수 {T['n']} ≠ 기대 {k * len(tasks)} (과제 {len(tasks)} × 반복 {k})")
        cnt = collections.Counter(x["iid"] for x in T["rows"]); over = [t for t in tasks if cnt[t] > k]
        if over: problems.append(f"{tag}: ① 반복보다 행이 많은 과제 {len(over)} 개 (예: {over[0]})")
    if len(set(tags)) != len(tags): problems.append(f"① 같은 실행을 두 번 합쳤다 ({spec})")
    by = collections.defaultdict(list)
    for T in runs:
        for x in T["rows"]:
            by[x["iid"]].append(x)
    return dict(name=tags[0], tags=tags, runs=runs, by=by, exp=k * len(tasks) * len(tags), k=k)


def check_logs(root, T, k, inp, expect, problems, smoke=False):
    """③ ④ ⑤ ⑧ — 한 실행의 로그 · 조건 · 엔진. (실행 조건 dict, 체크포인트) 를 돌려준다. 읽지 못하면 (None, None)."""
    tag = T["tag"]
    ref = next(iter(T["refs"])) if len(T["refs"]) == 1 else None
    if ref is None:
        problems.append(f"{tag}: ④ 행의 agent_ref 가 하나가 아니다 {sorted(map(str, T['refs']))}"); return None, None
    if expect["agent_ref"] != "any" and ref != expect["agent_ref"]: problems.append(f"{tag}: ④ agent_ref {ref} ≠ 기대 {expect['agent_ref']}")
    try: cond, ck, log = conditions(root, tag, ref)
    except OSError as e:
        problems.append(f"{tag}: ③ 실행 로그 · 설정을 읽지 못했다 ({e})"); return None, None
    rc = re.findall(r"eval rc=(\d+)", log)
    if not rc or rc[-1] != "0": problems.append(f"{tag}: ③ eval rc = {rc[-1] if rc else '없음'}")
    if "MEM_STOP" in log or os.path.exists(f"{root}/{tag}/MEM_STOP"): problems.append(f"{tag}: ③ MEM_STOP (노드 메모리 중단 조건)")
    if "ABORT" in log: problems.append(f"{tag}: ③ 실행 로그에 ABORT")
    fl = re.findall(r"fleet at end: (\d)/8", log)
    if not fl or fl[-1] != "8": problems.append(f"{tag}: ③ 끝의 fleet {fl[-1] if fl else '?'}/8")
    if not re.search(r"(?m)\] DONE\s*$", log): problems.append(f"{tag}: ③ DONE 줄이 없다")
    for key in ("turns", "agent_timeout", "mem_mb", "maxlen", "prefix_cache", "prompt_mix", "model_cfg") + (() if smoke else ("conc",)):
        if cond.get(key) != expect[key]: problems.append(f"{tag}: ④ {key}={cond.get(key)} ≠ 기대 {expect[key]}")
    for ykey, ekey in (("yaml.agent_max_turns", "turns"), ("yaml.swebench_agent_timeout", "agent_timeout"), ("yaml.apptainer_memory_limit_mb", "mem_mb")) + (() if smoke else (("yaml.concurrency", "conc"),)):
        if cond.get(ykey) != expect[ekey]: problems.append(f"{tag}: ④ {ykey}={cond.get(ykey)} ≠ 기대 {expect[ekey]}")
    if cond.get("yaml.agent_prompt_override_random") != "false": problems.append(f"{tag}: ④ 틀이 롤아웃마다 무작위다 (agent_prompt_override_random={cond.get('yaml.agent_prompt_override_random')})")
    if os.path.realpath(cond.get("yaml.dataset_path") or "") != os.path.realpath(inp): problems.append(f"{tag}: ④ 설정의 입력 ({cond.get('yaml.dataset_path')}) 이 인자와 다르다")
    if cond.get("repeats") != str(k): problems.append(f"{tag}: ④ 반복 수 {cond.get('repeats')} ≠ {k}")
    try: envlog = open(f"{root}/{tag}/env_start.log", errors="replace").read()
    except OSError: envlog = None
    if envlog is None: problems.append(f"{tag}: ⑤ 서버 로그 (env_start.log) 를 읽지 못했다 — 메모리 감시가 도중에 꺼졌는지 볼 수 없다")
    elif "monitoring disabled" in envlog: problems.append(f"{tag}: ⑤ 메모리 감시가 도중에 꺼졌다 (서버 로그의 `monitoring disabled` {envlog.count('monitoring disabled')} 줄)")
    code, text = engine(root, tag)
    print(f"엔진 분석 {tag}: 종료 코드 {code}" + (f" · {text}" if text else ""))
    if code == 2: problems.append(f"{tag}: ⑧ 엔진 정지 · 느린 엔진 · 재기동 또는 캐시 깨짐 (analyze_swe_cache_run.py 종료 코드 2)")
    elif code not in (0, 3): problems.append(f"{tag}: ⑧ 엔진 분석이 실패했다 (종료 코드 {code}: {text})")
    if smoke:
        m = re.findall(r"잔재: containers main1 \[SWE_CONTAINERS sessions=\d+ left=(\d+)\] sub1 \[SWE_CONTAINERS sessions=\d+ left=(\d+)\].*gym_servers_left=(\d+)", log)
        if not m or m[-1] != ("0", "0", "0"): problems.append(f"{tag}: 스모크 — 끝의 잔재가 0 이 아니거나 잔재 줄이 없다 ({m[-1] if m else '없음'})")
    return cond, ck


def read_snap(snapdir, tag, ck, problems):
    """④ 실행 환경 기록 — `runs/sv1_run.sh` 가 기동 직전에 쓴다. tag · 시각 · 체크포인트를 뺀 나머지를 돌려준다."""
    f = f"{snapdir}/{tag}.json"
    try: s = json.load(open(f))
    except (OSError, ValueError):
        problems.append(f"{tag}: ④ 실행 환경 기록이 없다 ({f})"); return None
    if s.get("tag") != tag: problems.append(f"{tag}: ④ 실행 환경 기록의 tag 가 다르다 ({s.get('tag')})")
    if ck is not None and s.get("ck") != ck: problems.append(f"{tag}: ④ 실행 환경 기록의 체크포인트 ({s.get('ck')}) 가 실행 로그 ({ck}) 와 다르다")
    for key, want in EXPECT_SNAP.items():
        if str(s.get(key)) != want: problems.append(f"{tag}: ④ 실행 환경 기록의 {key}={s.get(key)} ≠ 기대 {want}")
    return {k: v for k, v in s.items() if k not in SNAP_SKIP}


def same_everywhere(items, what, problems):
    """items: {tag: dict}. 첫 실행과 다른 값을 가진 실행을 problems 에 적는다."""
    items = {t: v for t, v in items.items() if v is not None}
    if not items:
        return
    first = next(iter(items)); ref = items[first]
    for tag, v in items.items():
        diff = {k: (v.get(k), ref.get(k)) for k in sorted(set(v) | set(ref)) if v.get(k) != ref.get(k)}
        if diff: problems.append(f"{tag}: ④ {what} {first} 와 다르다 (값, 기준) {json.dumps(diff, ensure_ascii=False, default=str)[:600]}")


def health(tag, rows, exp, problems):
    """실행 하나의 건강 지표 — 임계는 실행마다 건다 (② ⑨ ⑬ ⑭)."""
    V = [x for x in rows if x["valid"]]
    h = dict(exp=exp, nvalid=len(V), invalid=max(0, exp - len(rows)) + sum(not x["valid"] for x in rows), ungraded=sum(x["graded"] == "ungraded" for x in rows),
             zero_exec=sum(x["model"] and x["executed"] == 0 for x in rows), other=sum(x["kind"] == "other" for x in rows), timeout=sum(x["timeout"] for x in V),
             nomodel=sum(not x["model"] for x in rows), missing=max(0, exp - len(rows)))
    rate = lambda key, den: h[key] / max(1, h[den])
    print(f"  실행 {tag}: 행 {len(rows)}/{exp} · 무효 {h['invalid']} ({rate('invalid', 'exp'):.1%}: 모델 출력 없음 {h['nomodel']} · 누락 {h['missing']} · 채점 미완료 {h['ungraded']}) · "
          f"도구 호출 없음 {h['zero_exec']} · other {h['other']} ({rate('other', 'exp'):.1%}) · 시간 초과 {h['timeout']} ({rate('timeout', 'nvalid'):.1%})")
    if rate("invalid", "exp") > LIM["invalid"]: problems.append(f"{tag}: ② 무효율 {rate('invalid', 'exp'):.1%} > {LIM['invalid']:.0%}")
    if rate("ungraded", "exp") > LIM["ungraded"]: problems.append(f"{tag}: ⑬ 채점 미완료 — 패치를 냈는데 채점이 끝나지 않은 행 {h['ungraded']} 개 ({rate('ungraded', 'exp'):.1%} > {LIM['ungraded']:.0%})")
    if rate("zero_exec", "exp") > LIM["zero_exec"]: problems.append(f"{tag}: ⑭ 도구 호출이 한 번도 실행되지 않은 행 {h['zero_exec']} 개 ({rate('zero_exec', 'exp'):.1%} > {LIM['zero_exec']:.0%})")
    if rate("other", "exp") > LIM["other"]: problems.append(f"{tag}: ⑭ agent_error_kind=other 인 행 {h['other']} 개 ({rate('other', 'exp'):.1%} > {LIM['other']:.0%})")
    if rate("timeout", "nvalid") > LIM["timeout"]: problems.append(f"{tag}: ⑨ 에이전트 시간 초과 {rate('timeout', 'nvalid'):.1%} > {LIM['timeout']:.0%} — 처리 속도를 잰 것이다")
    return h


def pool(hs):
    return {k: sum(h[k] for h in hs) for k in hs[0]}


def diff_checks(ha, hb, la, lb, num, problems):
    """⑮ ⑫ — 건강 지표의 비율이 두 쪽에서 다른가 (지표마다 Fisher 정확 검정)."""
    for key, name, den in HEALTH:
        p = fisher_p(ha[key], ha[den], hb[key], hb[den])
        if p < P_DIFF:
            problems.append(f"{num} {la} 와 {lb} 의 {name} 비율이 다르다 ({ha[key]}/{ha[den]} 대 {hb[key]}/{hb[den]}, Fisher p = {p:.5f} < {P_DIFF})")


def summarize(M, tasks, problems, exclude=()):
    """모델 하나 (합친 실행) 의 머리 숫자와 실행별 건강 지표."""
    X = [x for t in tasks for x in M["by"].get(t, [])]; V = [x for x in X if x["valid"]]
    per = {t: (sum(x["res"] for x in M["by"].get(t, []) if x["valid"]), sum(x["valid"] for x in M["by"].get(t, []))) for t in tasks}
    novalid = [t for t in tasks if per[t][1] == 0]
    k = sum(x["res"] for x in V); lo, hi = wilson(k, M["exp"])
    gp = [t for t in tasks if t not in exclude]; kg = sum(x["res"] for t in gp for x in M["by"].get(t, []) if x["valid"]); ng = M["k"] * len(M["tags"]) * len(gp)
    q = lambda v, p: (sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan"))
    lim = [x for x in V if x["kind"] in ("max_iteration", "context_window")]
    print(f"{M['name']} | 행 {len(X)}/{M['exp']} (실패 파일 {sum(T['nfail'] for T in M['runs'])}) | 해결 {k}/{M['exp']} = {k / max(1, M['exp']):.1%} (95% {lo:.1%} ~ {hi:.1%})"
          + (f" · 정답 패치 · 음성 대조에 걸린 과제를 빼면 {kg}/{ng} = {kg / max(1, ng):.1%}" if exclude else "") +
          f" | 한도에 걸림 {len(lim)} · 그중 해결 {sum(x['res'] for x in lim)} · 메모리 초과 에이전트 {sum(x['oom'] for x in X)} 채점 {sum(x['eoom'] for x in X)} · "
          f"채점 시간 초과 {sum(x['etimeout'] for x in X)} | 패치 냄 {sum(x['patch'] for x in X)} | 호출 수 중앙 {q([x['calls'] for x in V], .5)} | 실행 시간 중앙 {q([x['run'] for x in V], .5):.0f} s | 컨테이너 메모리 최대 {max([x['peak'] for x in X] or [0]):.0f} MB")
    hs = [health(T["tag"], [x for x in T["rows"] if x["iid"] in per], M["k"] * len(tasks), problems) for T in M["runs"]]
    if len(novalid) > LIM["novalid"] * len(tasks): problems.append(f"{M['name']}: ② 유효 행이 없는 과제 {len(novalid)} 개 > {LIM['novalid']:.0%}")
    return dict(per=per, X=X, V=V, hs=hs, h=pool(hs))


def check_reports(T, problems):
    """⑩ — 채점된 행마다 채점 보고서를 찾아 resolved 를 대조한다. 패치가 적용된 행 수를 돌려준다."""
    G = [x for x in T["rows"] if x["graded"] == "ok"]; miss = []; diff = []; applied = 0
    for x in G:
        rep = find_report(x["pdir"], x["iid"])
        if rep is None: miss.append(x["iid"]); continue
        applied += rep.get("patch_successfully_applied") is True
        if (rep.get("resolved") is True) != x["raw_res"]: diff.append(x["iid"])
    print(f"  채점 보고서 {T['tag']}: 채점된 행 {len(G)} · 보고서 {len(G) - len(miss)} · 패치 적용 {applied} · resolved 어긋남 {len(diff)}")
    if miss: problems.append(f"{T['tag']}: ⑩ 채점 보고서를 찾지 못한 채점 행 {len(miss)} 개 (예: {miss[0]})")
    if diff: problems.append(f"{T['tag']}: ⑩ 행의 resolved 가 채점 보고서와 다른 행 {len(diff)} 개 (예: {diff[0]})")
    return applied


def check_regrade(root, T, rtag, problems):
    """⑩ — `make_regrade_input.py` 로 만든 재채점 실행 (이 실행이 낸 패치를 정답 패치 자리에 넣어 CPU 로 다시 채점) 과 대조한다."""
    f = f"{root}/{rtag}/rollouts.jsonl"
    if not os.path.exists(f):
        problems.append(f"{T['tag']}: ⑩ 재채점 실행 {rtag} 의 rollouts.jsonl 이 없다"); return
    isnum = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool); reg = {}
    for line in open(f):
        r = json.loads(line); fe = r.get("final_eval_time"); sp = r.get("final_eval_apptainer_spinup_time")
        ok = (bool(r.get("patch_exists")) and isnum(fe) and fe > 0 and isnum(sp) and sp >= 0 and not r.get("eval_oom_killed") and not r.get("eval_timed_out")
              and isinstance(r.get("resolved"), bool) and bool((r.get("instance_config") or {}).get("verify_golden_patch")))
        reg[r.get("_ng_task_index")] = (r["responses_create_params"]["metadata"]["instance_id"], r.get("resolved") is True, ok)
    src = [x for x in T["rows"] if x["has_patch_text"]]; same = 0; diff = []; miss = []
    for i, x in enumerate(src):     # 재채점 입력의 순서 = 패치가 있는 행의 순서 (`_ng_task_index`)
        g = reg.get(i)
        if g is None or not g[2] or g[0] != x["iid"]: miss.append(x["iid"])
        elif g[1] == x["raw_res"]: same += 1
        else: diff.append(f"{x['iid']} (실행 {x['raw_res']} → 재채점 {g[1]})")
    print(f"  재채점 {T['tag']} ← {rtag}: 패치가 있는 행 {len(src)} · 같음 {same} · 다름 {len(diff)} · 결과 없음 {len(miss)} · 재채점 행 {len(reg)}")
    if diff: problems.append(f"{T['tag']}: ⑩ 재채점이 원래 채점과 다른 행 {len(diff)} 개 (예: {diff[0]})")
    if miss: problems.append(f"{T['tag']}: ⑩ 재채점 결과가 없는 행 {len(miss)} 개 (예: {miss[0]}) — 재채점이 끝나지 않았거나 다른 실행의 재채점이다")
    if len(reg) != len(src): problems.append(f"{T['tag']}: ⑩ 재채점 행 수 {len(reg)} ≠ 패치가 있는 행 {len(src)}")


def load_ctrl(root, spec, tasks, expect, problems, mode):
    """⑪ — 정답 패치 검증 (golden) 또는 음성 대조 (noop). 여러 실행에 나눠 돌릴 수 있다. 기대와 다른 과제의 집합을 돌려준다 (golden: 실패, noop: 통과)."""
    if not spec:
        return None
    by = {}; name = "정답 패치 검증" if mode == "golden" else "음성 대조"
    for tag in spec.split(","):
        T = load_tag(root, tag, tasks, expect, problems, mode)
        for x in T["rows"]:
            by.setdefault(x["iid"], []).append(x)
    missing = [t for t in tasks if t not in by]
    if missing: problems.append(f"⑪ {name}: 덮지 않은 과제 {len(missing)} 개 (예: {missing[0]})")
    ung = [t for t in tasks if t in by and any(x["graded"] != "ok" for x in by[t])]
    if ung: problems.append(f"⑪ {name}: 채점이 끝나지 않은 과제 {len(ung)} 개 (예: {ung[0]})")
    if mode == "golden":
        odd = sorted(t for t in tasks if t in by and not all(x["res"] for x in by[t])); word = "실패"
    else:
        odd = sorted(t for t in tasks if t in by and any(x["res"] for x in by[t])); word = "고치지 않았는데 통과"
        if len(odd) > LIM["noop_pass"] * len(tasks): problems.append(f"⑪ 음성 대조에서 통과한 과제 {len(odd)} 개 > {LIM['noop_pass']:.0%} — 채점기가 패치를 보지 않는다")
    ok = len(tasks) - len(missing) - len(odd)
    print(f"{name}: 과제 {len(tasks) - len(missing)}/{len(tasks)} · " + (f"통과 {ok} · 실패 {len(odd)}" if mode == "golden" else f"통과 {len(odd)}") + (f" — {word}: {', '.join(odd[:12])}{' …' if len(odd) > 12 else ''}" if odd else ""))
    return set(odd)


def paired(sa, sb, tasks, label):
    common = [t for t in tasks if sa["per"][t][1] > 0 and sb["per"][t][1] > 0]
    fa = lambda t: sa["per"][t][0] / sa["per"][t][1]; fb = lambda t: sb["per"][t][0] / sb["per"][t][1]
    if not common:   # 짝이 하나도 없으면 차이를 낼 수 없다 — 부르는 쪽이 판정 불가로 처리한다
        print(f"{label}: 짝 과제 0/{len(tasks)} — 차이를 낼 수 없다"); return None
    d = [fb(t) - fa(t) for t in common]; m, lo, hi = boot(d)
    up = sum(x > 0 for x in d); dn = sum(x < 0 for x in d)
    extra = f" · McNemar p = {mcnemar_p(dn, up):.3f}" if all(sa["per"][t][1] == 1 and sb["per"][t][1] == 1 for t in common) else ""
    print(f"{label}: {m:+.2%} (95% {lo:+.2%} ~ {hi:+.2%}) · 짝 과제 {len(common)}/{len(tasks)} · 더 푼 과제 {up} · 덜 푼 과제 {dn} · 같은 과제 {len(d) - up - dn}{extra}")
    return m, lo, hi


def parse_regrade(spec):
    out = {}
    for part in (spec or "").split(","):
        if part:
            t, r = part.split(":", 1); out[t] = r
    return out


def finish(problems, verdict, custom):
    tail = " [SV1 판정 아님 — --expect 로 기대 조건을 바꿨다]" if custom else ""
    if problems:
        print("판정: 판정 불가 — 고장 또는 조건 어긋남" + tail); [print("  !", p) for p in problems]
        return 2
    print("판정: " + verdict + tail)
    return 0


def run_checks(a, M, expect, problems, smoke=False):
    """모델 하나의 실행마다 로그 · 환경 기록 · 채점 보고서 · 재채점을 본다. (조건, 체크포인트, 환경 기록, 패치가 적용된 행 수, 빠진 대조) 를 돌려준다."""
    conds = {}; cks = {}; snaps = {}; applied = 0; rg = parse_regrade(a.regrade); lacking = set()
    for T in M["runs"]:
        cond, ck = check_logs(a.root, T, M["k"], a.input, expect, problems, smoke=smoke)
        if cond is not None: conds[T["tag"]] = cond; cks[T["tag"]] = ck
        if a.no_snap: lacking.add("실행 환경 기록 대조 없음")
        else: snaps[T["tag"]] = read_snap(a.snap_dir, T["tag"], ck, problems)
        applied += check_reports(T, problems)
        if T["tag"] in rg: check_regrade(a.root, T, rg[T["tag"]], problems)
        else: lacking.add("재채점 대조 없음")
    return conds, cks, snaps, applied, lacking


def cmd_single(a, expect, custom):
    """smoke · check — 실행 하나."""
    smoke = a.cmd == "smoke"; k = 1 if smoke else a.k
    tasks = read_tasks(a.input); problems = []
    print(f"입력 {a.input} · 과제 {len(tasks)} · 반복 {k} · sha256 {hashlib.sha256(open(a.input, 'rb').read()).hexdigest()[:16]}")
    M = load_model(a.root, a.tag, tasks, k, expect, problems)
    if len(M["tags"]) != 1: problems.append("실행 하나만 준다 (tag1+tag2 는 compare 에서)")
    conds, cks, snaps, applied, lacking = run_checks(a, M, expect, problems, smoke=smoke)
    s = summarize(M, tasks, problems)
    tail = "".join(f" · {x}" for x in sorted(lacking))
    if not smoke:
        return finish(problems, f"실행 유효 — 행 {len(s['X'])} · 해결 {sum(x['res'] for x in s['X'])}" + tail, custom)
    if s["h"]["invalid"]: problems.append(f"스모크 — 무효 행 {s['h']['invalid']} 개 (0 이어야 한다)")
    noexec = sum(x["executed"] == 0 for x in s["X"])
    if noexec: problems.append(f"스모크 — 결과가 돌아온 도구 호출이 없는 행 {noexec} 개")
    pat = [x for x in s["X"] if x["patch"]]
    if not pat: problems.append("스모크 — 패치를 낸 행이 없다 (패치 추출 · 채점 경로를 확인하지 못했다)")
    ung = sum(x["graded"] != "ok" for x in pat)
    if ung: problems.append(f"스모크 — 패치를 냈는데 채점되지 않은 행 {ung} 개 (채점 컨테이너가 죽었거나 시간 · 메모리 초과)")
    if pat and not applied: problems.append("스모크 — 채점 보고서에서 패치가 적용된 행이 없다 (패치 전달 경로를 확인하지 못했다)")
    return finish(problems, f"스모크 통과 — 행 {len(s['X'])} · 패치 {len(pat)} · 적용 {applied} · 해결 {sum(x['res'] for x in s['X'])} (해결 수는 판정에 쓰지 않는다)" + tail, custom)


def cmd_compare(a, expect, custom):
    tasks = read_tasks(a.input); problems = []
    print(f"입력 {a.input} · 과제 {len(tasks)} · 반복 {a.k} · sha256 {hashlib.sha256(open(a.input, 'rb').read()).hexdigest()[:16]}")
    MA = load_model(a.root, a.a, tasks, a.k, expect, problems); MB = load_model(a.root, a.b, tasks, a.k, expect, problems)
    if set(MA["tags"]) & set(MB["tags"]): problems.append(f"① 같은 실행이 A 와 B 에 모두 있다 ({sorted(set(MA['tags']) & set(MB['tags']))})")
    ca, cka, sna, _, la = run_checks(a, MA, expect, problems); cb, ckb, snb, _, lb = run_checks(a, MB, expect, problems)
    lacking = la | lb; allc = {**ca, **cb}
    if allc:
        first = next(iter(allc)); print("실행 조건 (" + first + "): " + " ".join(f"{k}={v}" for k, v in allc[first].items()))
    same_everywhere(allc, "실행 조건이", problems)
    same_everywhere({**sna, **snb}, "실행 환경 기록이", problems)
    sigs = {T["tag"]: next(iter(T["sigs"])) for M in (MA, MB) for T in M["runs"] if len(T["sigs"]) == 1}
    if len(set(sigs.values())) > 1:
        first = next(iter(sigs)); ref = json.loads(sigs[first])
        for tag, sg in sigs.items():
            d = {k: (v, r) for k, v, r in zip(SIG_KEYS, json.loads(sg), ref) if v != r}
            if d: problems.append(f"{tag}: ④ 행의 실행 설정이 {first} 와 다르다 (값, 기준) {json.dumps(d, ensure_ascii=False, default=str)[:500]}")
    for nm, cks in ((MA["name"], cka), (MB["name"], ckb)):
        if len(set(cks.values())) > 1: problems.append(f"{nm}: ⑦ 합친 실행의 체크포인트가 서로 다르다 {sorted(map(str, set(cks.values())))}")
    if set(cka.values()) & set(ckb.values()): problems.append(f"⑦ 두 모델의 체크포인트가 같다: {sorted(map(str, set(cka.values()) & set(ckb.values())))}")
    print("체크포인트: A " + " · ".join(sorted(map(str, set(cka.values())))) + " | B " + " · ".join(sorted(map(str, set(ckb.values())))))
    gf = load_ctrl(a.root, a.golden, tasks, expect, problems, "golden"); nf = load_ctrl(a.root, a.noop, tasks, expect, problems, "noop")
    excl = (gf or set()) | (nf or set())
    sa = summarize(MA, tasks, problems, excl); sb = summarize(MB, tasks, problems, excl)
    diff_checks(sa["h"], sb["h"], "A", "B", "⑮", problems)
    if a.aa:
        t1, t2 = a.aa.split(","); idx = {T["tag"]: i for i, T in enumerate(MA["runs"])}
        if t1 not in idx or t2 not in idx or t1 == t2:
            problems.append(f"⑦ --aa 의 두 실행 ({t1}, {t2}) 은 --a 로 합친 서로 다른 두 실행이어야 한다")
        else:
            sub = lambda t: dict(per={x: (sum(r["res"] for r in MA["by"].get(x, []) if r["valid"] and r["tag"] == t), sum(r["valid"] for r in MA["by"].get(x, []) if r["tag"] == t)) for x in tasks})
            pr = paired(sub(t1), sub(t2), tasks, f"같은 모델 대조 {t2} − {t1}")
            if pr is None: problems.append(f"⑫ 같은 체크포인트의 두 실행 ({t1}, {t2}) 에 짝 과제가 없다"); pr = (0.0, 0.0, 0.0)
            m, lo, hi = pr
            if lo > 0 or hi < 0: problems.append(f"⑫ 같은 체크포인트의 두 실행이 구분된다 ({m:+.2%}, 95% {lo:+.2%} ~ {hi:+.2%}) — 기준이 불안정하다")
            diff_checks(sa["hs"][idx[t1]], sa["hs"][idx[t2]], t1, t2, "⑫", problems)
    pr = paired(sa, sb, tasks, f"B − A ({MB['name']} − {MA['name']})")
    if pr is None: problems.append("② 두 모델 모두 유효 행이 있는 과제가 없다"); pr = (float("nan"), float("nan"), float("nan"))
    m, lo, hi = pr
    if excl:
        paired(sa, sb, [t for t in tasks if t not in excl], "  보조 — 정답 패치 · 음성 대조에 걸린 과제를 빼고")
    verdict = (f"구분됨 — B 가 높다 ({m:+.2%})" if lo > 0 else f"구분됨 — B 가 낮다 ({m:+.2%})" if hi < 0 else f"구분 안 됨 ({m:+.2%}, 95% {lo:+.2%} ~ {hi:+.2%})")
    if gf is None: lacking.add("정답 패치 검증 없음")
    if nf is None: lacking.add("음성 대조 없음")
    if not a.aa: lacking.add("같은 모델 대조 없음")
    return finish(problems, verdict + "".join(f" · {x}" for x in sorted(lacking)), custom)


# ---------------------------------------------------------------- 자가 시험 (합성 실행에 고장을 하나씩 넣는다)
def _mk(root, tag, tasks, solved, inp, ck, k=1, **o):
    d = f"{root}/{tag}"; os.makedirs(d); e = dict(EXPECT); e.update(o.get("cond", {})); mode_g = bool(o.get("golden") or o.get("noop"))
    rows = []
    for rep in range(k):
        for i, t in enumerate(tasks):
            out = [{"type": "reasoning"}, {"type": "function_call", "call_id": f"c{i}"}, {"type": "function_call_output", "call_id": f"c{i}"}]
            res = t in solved[rep] if isinstance(solved, list) else t in solved
            ic = {"container": f"/sif/{EXPECT['image']}{t.replace('__', '_1776_')}.sif", "agent_max_turns": int(o.get("row_turns", 200)), "swebench_agent_timeout": 1800,
                  "apptainer_memory_limit_mb": 32768, "memory_watchdog_enabled": True, "resolved_agent_cls": "CodeActAgent", "verify_golden_patch": mode_g,
                  "resolved_system_prompt_template": "/gym/responses_api_agents/swe_agents/prompts/openhands/system_prompt.j2", "agent_framework_commit": "abc", "swebench_tests_timeout": o.get("tests_timeout", 1200),
                  "inference_params": {"temperature": 1.0, "top_p": 1.0}, "persistent_dir": f"{d}/pd/{rep}_{i}"}
            rows.append({"responses_create_params": {"metadata": {"instance_id": t}}, "response": {"output": out}, "reward": 1.0 if res else 0.0, "resolved": res, "patch_exists": True,
                         "model_patch": f"diff --git a/{NOOP_MARK} b/{NOOP_MARK}\n" if o.get("noop") else "diff --git a/x.py b/x.py\n",
                         "agent_timed_out": None, "oom_killed": None, "eval_oom_killed": None, "eval_timed_out": None, "agent_error_kind": None, "final_eval_time": 30.0, "final_eval_apptainer_spinup_time": 0.6,
                         "openhands_run_time": 600.0, "agent_peak_rss_mb": 1500.0, "_ng_task_index": i, "_ng_rollout_index": rep, "agent_ref": {"name": o.get("agent_ref", "swe_agents_val")}, "instance_config": ic})
    if "mutate" in o: rows = o["mutate"](rows)
    for j, r in enumerate(rows):   # 채점 보고서 — 고장을 넣은 뒤의 행에 맞춘다. o["report"](j, 행, 기본값) 이 dict 를 주면 그것을, None 을 주면 쓰지 않는다
        if not (r.get("patch_exists") and r.get("final_eval_time")): continue
        iid = r["responses_create_params"]["metadata"]["instance_id"]; rep = {"resolved": bool(r.get("resolved")), "patch_exists": True, "patch_successfully_applied": True}
        if "report" in o:
            rep = o["report"](j, r, dict(rep))
            if rep is None: continue
        pd = r["instance_config"]["persistent_dir"]; os.makedirs(f"{pd}/eval_results", exist_ok=True)
        json.dump({iid: rep}, open(f"{pd}/eval_results/report.json", "w"))
    open(f"{d}/rollouts.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
    open(f"{d}/rollouts_failures.jsonl", "w").write("".join("{}\n" for _ in range(o.get("failures", 0))))
    log = ("APPLIED  0001-x.patch  (/gym)\n" + ("" if o.get("fewer_patches") else "APPLIED  0002-y.patch  (/gym)\n") +
           f"[t] armed: tag={tag} node=main1 gym_dir=/g ray=local model_cfg={e['model_cfg']} prefix_cache={e['prefix_cache']} prompt_mix={e['prompt_mix']} ck={ck} input={len(tasks)} repeats={o.get('repeats', k)} "
           f"conc={e['conc']} turns={e['turns']} agent_timeout={e['agent_timeout']} mem_mb={e['mem_mb']} maxlen={e['maxlen']} repo={tag} gym=y\n"
           f"[t] eval rc={o.get('rc', 0)} (124 = 시간 한도) rollouts={len(rows)} failures=0 expected={len(rows)} seconds=1{' MEM_STOP: x' if o.get('memstop') else ''}\n"
           f"[t] fleet at end: {o.get('fleet', 8)}/8 (모델 경로 일치)\n"
           f"[t] 잔재: containers main1 [SWE_CONTAINERS sessions=0 left={o.get('left', 0)}] sub1 [SWE_CONTAINERS sessions=0 left=0] · fuse_orphans before=0+0 after=0+0 · gym_servers_left=0 · busy_gpus=0\n"
           + ("" if o.get("nodone") else "[t] DONE\n"))
    open(f"{d}/run.log", "w").write(log)
    if not o.get("noenvlog"): open(f"{d}/env_start.log", "w").write("servers up\n" + o.get("envlog", ""))
    blk = lambda nm: (f"{nm}:\n  responses_api_agents:\n    swe_agents:\n      agent_max_turns: {e['turns']}\n      concurrency: {e['conc']}\n      swebench_agent_timeout: {e['agent_timeout']}\n"
                      f"      apptainer_memory_limit_mb: {e['mem_mb']}\n      agent_prompt_override_random: {o.get('random', 'false')}\n      dataset_path: {o.get('dataset', inp)}\n")
    open(f"{d}/overrides.yaml", "w").write("cache_dir: /c\n" + blk("swe_agents_train") + blk("swe_agents_val"))
    open(f"{d}/SELFTEST_ENGINE_RC", "w").write(str(o.get("engine", 0)))
    if not o.get("nosnap"):
        os.makedirs(f"{root}/snap", exist_ok=True); snap = dict(EXPECT_SNAP, tag=tag, time="t", ck=ck, code_sha="c0", gym_head="g0", gym_dirty_sha="d0"); snap.update(o.get("snap", {}))
        json.dump(snap, open(f"{root}/snap/{tag}.json", "w"))


def cmd_selftest(root):
    global SELFTEST
    SELFTEST = True
    assert os.path.isdir(root) and not os.listdir(root), "빈 디렉토리를 준다"
    N = 60; tasks = [f"repo__proj-{i}" for i in range(N)]; inp = f"{root}/input.jsonl"
    open(inp, "w").write("".join(json.dumps({"responses_create_params": {"metadata": {"instance_id": t}}}) + "\n" for t in tasks))
    A = set(tasks[:10]); A2 = set(tasks[1:11]); Bsame = set(tasks[2:12]); Bup = set(tasks[:30]); Bdn = set(tasks[:1])
    def mut(fn):
        def f(rows):
            fn(rows); return rows
        return f
    def setk(i, **kw): return mut(lambda rows: rows[i].update(kw))
    def setic(i, **kw): return mut(lambda rows: rows[i]["instance_config"].update(kw))
    def many(a, n, **kw): return mut(lambda rows: [r.update(kw) for r in rows[a:a + n]])
    unsolved = dict(resolved=False, reward=0.0)
    _mk(root, "A", tasks, A, inp, "/ck/a"); _mk(root, "A2", tasks, A2, inp, "/ck/a"); _mk(root, "A_far", tasks, set(tasks[:40]), inp, "/ck/a")
    _mk(root, "Bsame", tasks, Bsame, inp, "/ck/b"); _mk(root, "Bup", tasks, Bup, inp, "/ck/b"); _mk(root, "Bdn", tasks, Bdn, inp, "/ck/b")
    _mk(root, "G", tasks, set(tasks) - {tasks[5], tasks[50]}, inp, "/ck/none", golden=True); _mk(root, "Ghalf", tasks[:30], set(tasks[:30]), inp, "/ck/none", golden=True)
    _mk(root, "Gnot", tasks, set(tasks), inp, "/ck/none")
    _mk(root, "NP", tasks, set(), inp, "/ck/none", noop=True); _mk(root, "NP_pass", tasks, {tasks[7]}, inp, "/ck/none", noop=True); _mk(root, "NP_half", tasks[:30], set(), inp, "/ck/none", noop=True)
    _mk(root, "RG_A", tasks, A, inp, "/ck/none", golden=True); _mk(root, "RG_A2", tasks, A2, inp, "/ck/none", golden=True); _mk(root, "RG_Bup", tasks, Bup, inp, "/ck/none", golden=True)
    _mk(root, "RG_Bup_flip", tasks, Bup - {tasks[3]}, inp, "/ck/none", golden=True); _mk(root, "RG_Bup_short", tasks[:50], Bup, inp, "/ck/none", golden=True)
    _mk(root, "RG_Bup_notgolden", tasks, Bup, inp, "/ck/none")
    faults = {   # 이름: (B 실행을 만드는 인자, 기대 문구)
        "missing_row": (dict(mutate=lambda rows: rows[:-1]), "① 행 수"),
        "dup_row": (dict(mutate=mut(lambda rows: rows[3].update(_ng_task_index=2))), "① (과제, 반복) 중복"),
        "failures_file": (dict(failures=2), "① 실패 파일"),
        "extra_task": (dict(mutate=mut(lambda rows: rows[0]["responses_create_params"]["metadata"].update(instance_id="other__x-1"))), "① 입력에 없는 과제"),
        "invalid_rows": (dict(mutate=mut(lambda rows: [r["response"].update(output=[]) for r in rows[40:44]])), "② 무효율"),
        "rc124": (dict(rc=124), "③ eval rc"),
        "memstop": (dict(memstop=True), "③ MEM_STOP"),
        "fleet7": (dict(fleet=7), "③ 끝의 fleet"),
        "nodone": (dict(nodone=True), "③ DONE"),
        "cond_turns": (dict(cond={"turns": "100"}, row_turns=100), "④ turns=100"),
        "cond_cache_off": (dict(cond={"prefix_cache": "0"}), "④ prefix_cache=0"),
        "cond_mix": (dict(cond={"prompt_mix": "all"}, random="true"), "④ prompt_mix"),
        "cond_conc": (dict(cond={"conc": "64"}), "④ conc=64"),
        "dataset_other": (dict(dataset="/elsewhere/input.jsonl"), "④ 설정의 입력"),
        "repeats_other": (dict(repeats=2), "④ 반복 수"),
        "gym_patches_differ": (dict(fewer_patches=True), "④ 실행 조건이 A 와 다르다"),
        "row_config_differs": (dict(tests_timeout=600), "④ 행의 실행 설정이 A 와 다르다"),
        "row_config_mixed": (dict(mutate=setic(9, agent_framework_commit="zzz")), "④ 행의 실행 설정이 한 실행 안에서 2 가지"),
        "snap_missing": (dict(nosnap=True), "④ 실행 환경 기록이 없다"),
        "snap_code_differs": (dict(snap={"code_sha": "c1"}), "④ 실행 환경 기록이 A 와 다르다"),
        "snap_gym_dirty": (dict(snap={"gym_dirty_sha": "d1"}), "④ 실행 환경 기록이 A 와 다르다"),
        "snap_memstop": (dict(snap={"MEM_STOP_GIB": "9999"}), "④ 실행 환경 기록의 MEM_STOP_GIB"),
        "snap_unpatched": (dict(snap={"HARNESS_UNPATCHED_OK": "1"}), "④ 실행 환경 기록의 HARNESS_UNPATCHED_OK"),
        "snap_other_ck": (dict(snap={"ck": "/ck/zzz"}), "④ 실행 환경 기록의 체크포인트"),
        "row_turns": (dict(row_turns=100), "⑤ 턴 한도"),
        "watchdog_off": (dict(mutate=setic(7, memory_watchdog_enabled=False)), "⑤ 메모리 감시가 꺼진 행"),
        "watchdog_died": (dict(envlog="(swe) [MemoryWatchdog:x:agent] watchdog error, monitoring disabled: boom\n"), "⑤ 메모리 감시가 도중에 꺼졌다"),
        "no_server_log": (dict(noenvlog=True), "⑤ 서버 로그"),
        "agent_cls": (dict(mutate=setic(7, resolved_agent_cls="CodexAgent")), "⑤ 에이전트 틀"),
        "prompt_tpl": (dict(mutate=mut(lambda rows: [r["instance_config"].update(resolved_system_prompt_template="/gym/prompts/codex/system_prompt.j2") for r in rows])), "⑤ 프롬프트 틀"),
        "golden_mode_on": (dict(mutate=setic(7, verify_golden_patch=True)), "⑤ 정답 패치 모드"),
        "wrong_image": (dict(mutate=setic(7, container="/sif/swebench_sweb.eval.x86_64.repo_1776_proj-70.sif")), "⑥ 컨테이너 이미지"),
        "engine2": (dict(engine=2), "⑧ 엔진 정지"),
        "engine1": (dict(engine=1), "⑧ 엔진 분석이 실패"),
        "timeouts": (dict(mutate=many(20, 6, agent_timed_out=True)), "⑨ 에이전트 시간 초과"),
        "score_mismatch": (dict(mutate=setk(1, reward=0.0)), "⑩ resolved 와 reward"),
        "resolved_but_ungraded": (dict(mutate=setk(1, final_eval_apptainer_spinup_time=-1.79e9)), "⑩ 채점이 끝나지 않았는데 resolved"),
        "report_disagrees": (dict(report=lambda j, r, rep: dict(rep, resolved=False) if j == 2 else rep), "⑩ 행의 resolved 가 채점 보고서와 다른 행 1"),
        "report_missing": (dict(report=lambda j, r, rep: None if j in (2, 3) else rep), "⑩ 채점 보고서를 찾지 못한 채점 행 2"),
        "eval_crash": (dict(mutate=many(40, 4, final_eval_apptainer_spinup_time=-1.79e9, final_eval_time=12.0, **unsolved)), "⑬ 채점 미완료"),
        "eval_oom": (dict(mutate=many(40, 4, eval_oom_killed=True, **unsolved)), "⑬ 채점 미완료"),
        "spinup_none": (dict(mutate=many(40, 4, final_eval_apptainer_spinup_time=None, **unsolved)), "⑬ 채점 미완료"),
        "no_tool_ran": (dict(mutate=mut(lambda rows: [r.update(patch_exists=False, final_eval_time=None, **unsolved) or r["response"].update(output=[{"type": "reasoning"}]) for r in rows[40:42]])), "⑭ 도구 호출이 한 번도 실행되지 않은 행 2"),
        "kind_other": (dict(mutate=many(40, 3, agent_error_kind="other", patch_exists=False, final_eval_time=None, **unsolved)), "⑭ agent_error_kind=other 인 행 3"),
    }
    results = []
    def run(name, argv, want_rc, want_text, not_text=()):
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(argv + ["--root", root, "--snap-dir", f"{root}/snap"])
        ok = rc == want_rc and all(w in buf.getvalue() for w in want_text) and not any(w in buf.getvalue() for w in not_text)
        results.append(ok); print(("[OK]  " if ok else "[FAIL]") + f" {name}: rc {rc} (기대 {want_rc})" + ("" if ok else "\n" + buf.getvalue()))
    base = ["compare", "--input", inp, "--a", "A"]; nolack = ["대조 없음", "검증 없음"]
    full = ["compare", "--input", inp, "--a", "A+A2", "--aa", "A,A2", "--golden", "G", "--noop", "NP"]; rgA = "A:RG_A,A2:RG_A2"
    run("clean_same", base + ["--b", "Bsame", "--golden", "G"], 0, ["구분 안 됨", "정답 패치 검증: 과제 60/60 · 통과 58 · 실패 2"])
    run("clean_up", base + ["--b", "Bup", "--golden", "G"], 0, ["구분됨 — B 가 높다"])
    run("clean_down", base + ["--b", "Bdn", "--golden", "G"], 0, ["구분됨 — B 가 낮다"])
    run("no_controls_flagged", base + ["--b", "Bup"], 0, ["정답 패치 검증 없음", "같은 모델 대조 없음", "음성 대조 없음", "재채점 대조 없음"])
    run("no_snap_flagged", base + ["--b", "Bup", "--no-snap"], 0, ["실행 환경 기록 대조 없음"])
    run("full_clean", full + ["--b", "Bup", "--regrade", rgA + ",Bup:RG_Bup"], 0, ["구분됨 — B 가 높다", "같은 모델 대조 A2 − A", "음성 대조: 과제 60/60 · 통과 0", "재채점 Bup ← RG_Bup: 패치가 있는 행 60 · 같음 60"], not_text=nolack)
    run("aa_unstable", ["compare", "--input", inp, "--a", "A+A_far", "--b", "Bup", "--aa", "A,A_far", "--golden", "G"], 2, ["⑫ 같은 체크포인트"])
    run("aa_not_in_a", base + ["--b", "Bup", "--aa", "A,A2", "--golden", "G"], 2, ["⑦ --aa 의 두 실행"])
    run("same_run_twice", ["compare", "--input", inp, "--a", "A+A", "--b", "Bup", "--golden", "G"], 2, ["① 같은 실행을 두 번 합쳤다"])
    run("same_run_both_sides", ["compare", "--input", inp, "--a", "A+A2", "--b", "A2", "--golden", "G"], 2, ["① 같은 실행이 A 와 B 에 모두 있다"])
    run("same_ckpt", base + ["--b", "A2", "--golden", "G"], 2, ["⑦ 두 모델의 체크포인트가 같다"])
    run("golden_partial", base + ["--b", "Bup", "--golden", "Ghalf"], 2, ["⑪ 정답 패치 검증: 덮지 않은 과제 30"])
    run("golden_not_golden", base + ["--b", "Bup", "--golden", "Gnot"], 2, ["⑪ 정답 패치 모드가 아닌 행"])
    run("golden_is_noop", base + ["--b", "Bup", "--golden", "NP"], 2, ["⑪ 정답 패치 검증인데 아무것도 고치지 않는 패치인 행"])
    run("noop_passes", full + ["--b", "Bup", "--noop", "NP_pass"], 2, ["⑪ 음성 대조에서 통과한 과제 1 개"])
    run("noop_partial", full + ["--b", "Bup", "--noop", "NP_half"], 2, ["⑪ 음성 대조: 덮지 않은 과제 30"])
    run("noop_is_golden", full + ["--b", "Bup", "--noop", "G"], 2, ["⑪ 음성 대조인데 아무것도 고치지 않는 패치의 표지가 없는 행"])
    run("regrade_disagrees", full + ["--b", "Bup", "--regrade", rgA + ",Bup:RG_Bup_flip"], 2, ["⑩ 재채점이 원래 채점과 다른 행 1 개"])
    run("regrade_short", full + ["--b", "Bup", "--regrade", rgA + ",Bup:RG_Bup_short"], 2, ["⑩ 재채점 결과가 없는 행 10 개"])
    run("regrade_not_golden", full + ["--b", "Bup", "--regrade", rgA + ",Bup:RG_Bup_notgolden"], 2, ["⑩ 재채점 결과가 없는 행 60 개"])
    run("regrade_missing_run", full + ["--b", "Bup", "--regrade", rgA + ",Bup:RG_nope"], 2, ["⑩ 재채점 실행 RG_nope"])
    run("regrade_of_other_run", full + ["--b", "Bup", "--regrade", rgA + ",Bup:RG_A"], 2, ["⑩ 재채점이 원래 채점과 다른 행 20 개"])
    run("expect_custom", base + ["--b", "Bup", "--golden", "G", "--expect", "conc=128"], 0, ["SV1 판정 아님"])
    for name, (kw, text) in faults.items():
        _mk(root, "F_" + name, tasks, Bup, inp, "/ck/b", **kw)
        run("fault_" + name, base + ["--b", "F_" + name, "--golden", "G"], 2, [text])
    # 고장이 기준 실행 하나에만 있고 합치면 임계 아래인 경우 (검토 1 차 H2) — 임계는 실행마다 건다
    _mk(root, "A2_to", tasks, A2, inp, "/ck/a", mutate=many(20, 6, agent_timed_out=True, patch_exists=False, final_eval_time=None, **unsolved))
    _mk(root, "A2_inv", tasks, A2, inp, "/ck/a", mutate=mut(lambda rows: [r["response"].update(output=[]) for r in rows[40:42]]))
    run("per_run_timeouts_pooled_ok", ["compare", "--input", inp, "--a", "A+A2_to", "--b", "Bup", "--aa", "A,A2_to", "--golden", "G"], 2, ["A2_to: ⑨ 에이전트 시간 초과"])
    run("per_run_invalid_pooled_ok", ["compare", "--input", inp, "--a", "A+A2_inv", "--b", "Bup", "--aa", "A,A2_inv", "--golden", "G"], 2, ["A2_inv: ② 무효율"])
    # check — 실행 하나의 유효성
    run("check_ok", ["check", "--input", inp, "--tag", "Bup", "--regrade", "Bup:RG_Bup"], 0, ["실행 유효"], not_text=nolack)
    run("check_no_regrade_flagged", ["check", "--input", inp, "--tag", "Bup"], 0, ["실행 유효", "재채점 대조 없음"])
    run("check_fault", ["check", "--input", inp, "--tag", "F_eval_crash"], 2, ["⑬ 채점 미완료"])
    # 검토 1 차의 합성 사례 (과제 500): 한쪽 실행에만 난 고장 · 절대 임계 아래의 차이 · 한도에 걸린 해결 행
    N5 = 500; t5 = [f"big__proj-{i}" for i in range(N5)]; inp5 = f"{root}/input500.jsonl"
    open(inp5, "w").write("".join(json.dumps({"responses_create_params": {"metadata": {"instance_id": t}}}) + "\n" for t in t5))
    s5 = set(t5[:60])
    _mk(root, "L_A1", t5, s5, inp5, "/ck/a"); _mk(root, "L_A2", t5, set(t5[1:61]), inp5, "/ck/a"); _mk(root, "L_G", t5, set(t5), inp5, "/ck/none", golden=True)
    def b_broken(rows):
        for r in rows[0:40]: r.update(final_eval_time=12.0, final_eval_apptainer_spinup_time=-1.79e9, **unsolved)        # 채점 컨테이너가 죽었다 (풀었을 행 40 개)
        for r in rows[300:330]: r.update(agent_error_kind="other", patch_exists=False, final_eval_time=None, **unsolved)   # 첫 턴 뒤 모델 서버 오류
    _mk(root, "L_B_broken", t5, s5, inp5, "/ck/b", mutate=mut(b_broken))
    _mk(root, "L_B_other13", t5, s5, inp5, "/ck/b", mutate=many(300, 13, agent_error_kind="other"))                       # 2.6% — 절대 임계 3% 아래, A 는 0
    _mk(root, "L_B_invalid6", t5, s5, inp5, "/ck/b", mutate=mut(lambda rows: [r["response"].update(output=[]) for r in rows[300:306]]))   # 1.2% — 절대 임계 2% 아래, A 는 0
    _mk(root, "L_B_ungraded4", t5, s5, inp5, "/ck/b", mutate=many(300, 4, final_eval_apptainer_spinup_time=-1.79e9, **unsolved))        # 0.8% — 과거 잡음 바닥 (0 ~ 0.5%) 근처
    _mk(root, "L_B_limit", t5, s5, inp5, "/ck/b", mutate=many(0, 60, agent_error_kind="max_iteration"))
    b5 = ["compare", "--input", inp5, "--a", "L_A1+L_A2", "--aa", "L_A1,L_A2", "--golden", "L_G"]
    run("review_F2_b_only_fault", b5 + ["--b", "L_B_broken"], 2, ["L_B_broken: ⑬ 채점 미완료", "L_B_broken: ⑭ agent_error_kind=other", "⑮ A 와 B 의 채점 미완료 비율이 다르다", "⑮ A 와 B 의 other 비율이 다르다"])
    run("b_only_other_below_abs_limit", b5 + ["--b", "L_B_other13"], 2, ["⑮ A 와 B 의 other 비율이 다르다"], not_text=["⑭ agent_error_kind=other"])
    run("b_only_invalid_below_abs_limit", b5 + ["--b", "L_B_invalid6"], 2, ["⑮ A 와 B 의 무효 비율이 다르다"], not_text=["② 무효율"])
    run("ungraded_4_of_500_is_noise", b5 + ["--b", "L_B_ungraded4"], 0, ["구분 안 됨", "채점 미완료 4"])
    run("review_F3_limit_rows_count", b5 + ["--b", "L_B_limit"], 0, ["구분 안 됨", "한도에 걸림 60 · 그중 해결 60"])
    # 스모크
    sm = tasks[:16]; sinp = f"{root}/smoke.jsonl"
    open(sinp, "w").write("".join(json.dumps({"responses_create_params": {"metadata": {"instance_id": t}}}) + "\n" for t in sm))
    sbase = ["smoke", "--input", sinp, "--tag"]
    _mk(root, "S_ok", sm, set(), sinp, "/ck/b", cond={"conc": "16"}); _mk(root, "RG_S_ok", sm, set(), sinp, "/ck/none", golden=True)
    run("smoke_ok_zero_solved", sbase + ["S_ok", "--regrade", "S_ok:RG_S_ok"], 0, ["스모크 통과", "적용 16"], not_text=nolack)
    run("smoke_no_regrade_flagged", sbase + ["S_ok"], 0, ["스모크 통과", "재채점 대조 없음"])
    def s_bad(rows):
        rows[3].update(eval_oom_killed=True, **unsolved)
        for r in rows[4:16]: r.update(final_eval_apptainer_spinup_time=-1.79e9)
    sf = {"noexec": (dict(mutate=mut(lambda rows: rows[2]["response"].update(output=[{"type": "reasoning"}]))), "결과가 돌아온 도구 호출이 없는 행"),
          "nopatch": (dict(mutate=mut(lambda rows: [r.update(patch_exists=False, final_eval_time=None) for r in rows])), "패치를 낸 행이 없다"),
          "ungraded": (dict(mutate=setk(4, final_eval_time=None)), "채점되지 않은 행 1 개"),
          "evaltimeout": (dict(mutate=setk(4, eval_timed_out=True)), "채점되지 않은 행 1 개"),
          "review_eval_crash_12_of_16": (dict(mutate=mut(s_bad)), "채점되지 않은 행 13 개"),
          "patch_never_applied": (dict(report=lambda j, r, rep: dict(rep, patch_successfully_applied=False)), "패치가 적용된 행이 없다"),
          "invalid": (dict(mutate=mut(lambda rows: rows[2]["response"].update(output=[]))), "무효 행 1 개"),
          "residue": (dict(left=3), "끝의 잔재"),
          "image": (dict(mutate=setic(1, container="/sif/r2egym_repo__proj-1.sif")), "⑥ 컨테이너 이미지"),
          "cache_off": (dict(cond={"prefix_cache": "0"}), "④ prefix_cache=0"),
          "snap_missing": (dict(nosnap=True), "④ 실행 환경 기록이 없다"),
          "fleet": (dict(fleet=6), "③ 끝의 fleet")}
    for name, (kw, text) in sf.items():
        c = dict(kw.pop("cond", {})); c.setdefault("conc", "16")
        _mk(root, "S_" + name, sm, set(), sinp, "/ck/b", cond=c, **kw); run("smoke_fault_" + name, sbase + ["S_" + name], 2, [text])
    # Fisher 검정의 값 (손 계산과 대조): 0/1000 대 5/500 → 500·499·498·497·496 / 1500·1499·1498·1497·1496 = 0.0040605
    p = fisher_p(0, 1000, 5, 500); ok = abs(p - 0.0040605) < 1e-6 and abs(fisher_p(3, 100, 3, 100) - 1.0) < 1e-9 and fisher_p(0, 10, 0, 10) == 1.0 and fisher_p(0, 1000, 6, 500) < P_DIFF
    results.append(ok); print(("[OK]  " if ok else "[FAIL]") + f" fisher_p: 0/1000 대 5/500 → {p:.7f} · 0/1000 대 6/500 → {fisher_p(0, 1000, 6, 500):.7f}")
    print(f"자가 시험: {sum(results)}/{len(results)}" + (" — 전부 기대대로" if all(results) else " — 실패 있음"))
    return 0 if all(results) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("smoke", "check", "compare"):
        p = sub.add_parser(name); p.add_argument("--input", required=True); p.add_argument("--root", default=f"{NRL}/p0_measure/swe")
        p.add_argument("--snap-dir", default=f"{NRL}/p0_measure/swe_verified/snap"); p.add_argument("--no-snap", action="store_true")
        p.add_argument("--expect", action="append", default=[]); p.add_argument("--regrade")
        if name != "compare": p.add_argument("--tag", required=True)
        if name == "check": p.add_argument("--k", type=int, default=1)
        if name == "compare":
            p.add_argument("--a", required=True); p.add_argument("--b", required=True); p.add_argument("--k", type=int, default=1); p.add_argument("--aa")
            p.add_argument("--golden"); p.add_argument("--noop")
    p = sub.add_parser("selftest"); p.add_argument("dir")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return cmd_selftest(os.path.abspath(a.dir))
    a.root = os.path.abspath(a.root); expect = dict(EXPECT)
    for kv in a.expect:
        key, val = kv.split("=", 1); assert key in EXPECT, f"모르는 기대 조건 {key}"; expect[key] = val
    if a.expect: print("기대 조건을 인자로 바꿨다: " + " ".join(a.expect))
    return (cmd_compare if a.cmd == "compare" else cmd_single)(a, expect, bool(a.expect))


if __name__ == "__main__":
    sys.exit(main())
