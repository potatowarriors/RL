"""미학습 풀 혼합 런 (`RL_PLAN.md` 결정 103 ~ 105) 의 통과율 사전 측정 도구. GPU 를 쓰지 않는다.

하위 명령
  build-input   풀마다 전체 행에서 무작위로 N 행을 뽑아 Gym 입력 파일을 만든다 (학습 경로와 같은 생성 설정을 행에 적는다)
  stub-server   가짜 정책 모델 (OpenAI chat completions). 고리 전체를 CPU 에서 돌리고, 모델 서버가 보낸 생성 설정을 기록한다.
                대본 (`POST /admin/answers`) 을 주면 프롬프트별로 정해 둔 답 · 도구 호출을 돌려준다
  build-controls 채점 대조용 대본 — 풀마다 정답 (보상 1 이어야 한다) 과 오답 (보상 0 이어야 한다) 을 행에서 합성한다.
                대조는 `/verify` 직접 호출이 아니라 운영 고리 (agent → 모델 서버 → 도구 실행 → 채점) 로 돈다
  stub-check    가짜 모델이 받은 요청의 생성 설정 (max_tokens · temperature · top_p · 도구 정의) 이 기대와 같은지 본다
  check         롤아웃 파일의 구조 검사 (행 수 · 보상 필드 · 실패 기록 · 잘림 사유)
  analyze       풀별 통과율 분포 (행마다 k/반복) · 토큰 · 턴 · 잘림 요약
  self-test     이 도구의 집계 · 표본 · 정답 합성 로직 자가 시험

학습 경로와 맞춘 것 (`nemo_rl/experience/rollouts.py` `responses_create_params` 설정):
  temperature · top_p 는 레시피의 생성 설정 (1.0 · 1.0), `max_output_tokens` 는 min(행의 값, 생성 상한). 측정 입력의 행에 같은 값을 적는다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RL = "/home/work/vidsearch/repos/project_s/Pai-Megatron-Patch/datasets/raw/posttraining/RL/"
NRL_ROOT = os.environ.get("NRL_ROOT", "/home/work/vidsearch/tools/nemo_rl")
EXTRACT_DIR = f"{NRL_ROOT}/p0_measure/mixed/pools"  # 블렌드에서 뽑아 둔 풀 (lean · pymath)

# 풀 → (읽는 방식, 경로, Gym agent 이름). agent 이름은 Gym 설정 파일의 최상위 키와 같아야 한다.
POOLS = {
    "arc_trans": ("jsonl", RL + "Nemotron-RL-ARC-AGI-v1/data/transductive/train.jsonl", "nvarc_transductive_simple_agent"),
    "arc_induct": ("jsonl", RL + "Nemotron-RL-ARC-AGI-v1/data/python_inductive/train.jsonl", "nvarc_inductive_simple_agent"),
    "calendar": ("jsonl", RL + "Nemotron-RL-Instruction-Following-Calendar-v2/train.jsonl", "calendar_simple_agent"),
    "so_v4": (
        "so_parquet",
        RL + "Nemotron-RL-Instruction-Following-Structured-Outputs-v2/tool_calling_extraction/train-00000-of-00001.parquet",
        "structured_outputs_v4_simple_agent",
    ),
    # 아래 다섯은 `extract-pools` 가 만든다 (원천과 행 수는 pools/manifest.json).
    "ipi": ("jsonl", EXTRACT_DIR + "/ipi.jsonl", "indirect_prompt_injection_simple_agent"),        # 공개 블렌드에 든 행 그대로
    "ipi_hf": ("jsonl", EXTRACT_DIR + "/ipi_hf.jsonl", "indirect_prompt_injection_simple_agent"),  # HF 공개본에만 있는 행 (정규화)
    "lean": ("jsonl", EXTRACT_DIR + "/lean.jsonl", "math_formal_lean_refinement_agent"),
    "pymath": ("jsonl", EXTRACT_DIR + "/pymath.jsonl", "ns_tools_simple_agent"),                   # 공개 블렌드의 python 도구 수학
    "pymath_v2": ("jsonl", EXTRACT_DIR + "/pymath_v2.jsonl", "ns_tools_simple_agent"),             # Math-v2 복원본의 python 도구 행
}

BLENDS = RL + "alpha_blends/"
IPI_HF = RL + "Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1/train.jsonl"
# 추출 원천: 파일 → {agent 이름: 풀}. 파일 순서 · 줄 순서대로 읽고 프롬프트가 같은 행은 처음 것만 둔다.
EXTRACT_SOURCES = [
    ("ultra_restored/mopd.jsonl", {"indirect_prompt_injection_simple_agent": "ipi", "math_formal_lean_refinement_agent": "lean",
                                   "ns_tools_simple_agent": "pymath"}),
    ("ultra_restored/rlvr1.jsonl", {"math_formal_lean_refinement_agent": "lean", "ns_tools_simple_agent": "pymath"}),
    ("ultra_restored/rlvr2.jsonl", {"math_formal_lean_refinement_agent": "lean", "ns_tools_simple_agent": "pymath"}),
    ("super_restored/rlvr1.jsonl", {"math_formal_lean_refinement_agent": "lean"}),
    ("super_restored/rlvr2.jsonl", {"math_formal_lean_refinement_agent": "lean"}),
    ("math_v2_restored/train.jsonl", {"ns_tools_simple_agent": "pymath_v2"}),
]


# ---------------------------------------------------------------- 행 읽기
def _iter_jsonl(path):
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _iter_so_parquet(path):
    """HF parquet 은 도구의 `parameters` 를 JSON 문자열 (arrow.json) 로 담는다 — Gym 행 형식 (dict) 으로 되돌린다."""
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        for row in batch.to_pylist():
            rcp = row["responses_create_params"]
            for tool in rcp.get("tools") or []:
                if isinstance(tool.get("parameters"), str):
                    tool["parameters"] = json.loads(tool["parameters"])
            yield {k: v for k, v in row.items() if v is not None}


def iter_pool(pool):
    kind, path, _ = POOLS[pool]
    return _iter_jsonl(path) if kind == "jsonl" else _iter_so_parquet(path)


def normalize_ipi_row(row):
    """HF 공개본 행 → 고정 Gym (0.6.0) 이 받는 형식.

    HF 공개본은 1,272 행 중 958 행의 도구 정의가 chat 형식 (`{"type","function":{...}}`) 이고, 전 행에 Gym `InjectionSpec` 의
    필수 필드 `attack_strategy` · `attack_difficulty` 가 없다 (둘은 응답에 실어 보내는 메타데이터이고 보상 계산에 쓰이지 않는다).
    또 행 최상위의 `attack_category` (`injection.category` 와 같은 값) 는 채점기가 응답을 만들 때 같은 이름을 다시 넘겨 TypeError (500) 가 난다.
    ① 도구 정의를 Responses 형식으로 옮기고 ② 두 필드를 "unknown" 으로 채우고 ③ 최상위 `attack_category` 를 뺀다. ① 은 `extract-pools` 가
    프롬프트가 같은 공개 블렌드 행 전부와 대조해 확인한다. 공개 블렌드 행에는 ② 의 필드가 있고 ③ 의 필드가 없다.
    """
    row = dict(row)
    if row.get("attack_category") not in (None, row["injection"].get("category")):
        raise ValueError("attack_category 가 injection.category 와 다르다")
    row.pop("attack_category", None)
    rcp = dict(row["responses_create_params"])
    tools = []
    for tool in rcp.get("tools") or []:
        if "function" in tool and "name" not in tool:
            fn = tool["function"]
            tool = {"type": "function", "name": fn["name"], "description": fn.get("description"),
                    "parameters": fn.get("parameters"), "strict": fn.get("strict", False)}
        tools.append(tool)
    rcp["tools"] = tools
    row["responses_create_params"] = rcp
    injection = dict(row["injection"])
    injection.setdefault("attack_strategy", "unknown")
    injection.setdefault("attack_difficulty", "unknown")
    row["injection"] = injection
    return row


def cmd_extract_pools(args):
    """복원 블렌드에서 미학습 환경의 고유 행을 뽑는다 (IPI · Lean · python 도구 수학) + HF 에만 있는 IPI 행."""
    os.makedirs(args.out, exist_ok=True)
    rows = collections.defaultdict(dict)       # 풀 → {프롬프트 키: 행}
    # 풀 → {프롬프트 키: {원천 블렌드: 줄 수}} — 공개 블렌드는 어려운 행을 여러 번 넣었다. 블렌드마다 따로 적는다:
    # 여러 블렌드의 합으로 가중하면 실제로 있는 어느 블렌드의 구성과도 맞지 않는다 (2 회차 독립 검토).
    mult = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    seen = collections.defaultdict(collections.Counter)  # 풀 → {원천 파일: 줄 수}
    for rel, agents in EXTRACT_SOURCES:
        needles = [a.encode() for a in agents]
        with open(BLENDS + rel, "rb") as f:
            for line in f:
                if not any(n in line for n in needles):
                    continue
                row = json.loads(line)
                pool = agents.get((row.get("agent_ref") or {}).get("name"))
                if pool is None:
                    continue
                seen[pool][rel] += 1
                key = prompt_key(row["responses_create_params"]["input"])
                mult[pool][key][rel] += 1
                rows[pool].setdefault(key, row)
        print(f"읽음 {rel}: " + ", ".join(f"{p} {seen[p][rel]}" for p in sorted(set(agents.values()))), flush=True)
    # python 도구 수학: Math-v2 복원본에서 공개 블렌드와 프롬프트가 같은 행은 뺀다 (두 풀이 겹치지 않게)
    dup_v2 = set(rows["pymath_v2"]) & set(rows["pymath"])
    for key in dup_v2:
        del rows["pymath_v2"][key]
    # IPI: HF 공개본. 블렌드와 프롬프트가 같은 행은 정규화 결과가 블렌드 행과 같아야 한다 (도구 정의 · 채점에 쓰는 필드)
    hf_only, checked = {}, 0
    for row in _iter_jsonl(IPI_HF):
        key = prompt_key(row["responses_create_params"]["input"])
        norm = normalize_ipi_row(row)
        blend = rows["ipi"].get(key)
        if blend is None:
            hf_only.setdefault(key, norm)
            continue
        checked += 1
        same = (norm["responses_create_params"]["tools"] == blend["responses_create_params"]["tools"]
                and all(norm.get(k) == blend.get(k) for k in ("environment", "required_tools", "verifier_config"))
                and all(norm["injection"].get(k) == blend["injection"].get(k) for k in ("target_tool", "target_args", "verification_type"))
                and norm["responses_create_params"].get("max_output_tokens") == blend["responses_create_params"].get("max_output_tokens"))
        if not same:
            sys.exit(f"ERROR: IPI 정규화 결과가 공개 블렌드 행과 다르다 (프롬프트 키 {key[:16]})")
    if checked != len(rows["ipi"]):
        sys.exit(f"ERROR: 공개 블렌드의 IPI 행 {len(rows['ipi'])} 중 HF 공개본에서 찾은 것은 {checked}")
    rows["ipi_hf"] = hf_only
    manifest = {"sources": [rel for rel, _ in EXTRACT_SOURCES] + [IPI_HF], "ipi_normalization_checked_rows": checked,
                "pymath_v2_dropped_as_duplicate_of_pymath": len(dup_v2), "pools": {}}
    for pool in ("ipi", "ipi_hf", "lean", "pymath", "pymath_v2"):
        path = os.path.join(args.out, f"{pool}.jsonl")
        h = hashlib.sha256()
        with open(path, "w") as out:
            for key, row in rows[pool].items():
                if pool != "ipi_hf":  # `_mult_src`: 이 행 (같은 프롬프트) 이 원천 블렌드마다 나온 줄 수 — 고유 행 균등 추정과 블렌드별 가중 추정을 같이 낸다
                    row = dict(row, _mult_src=dict(mult[pool][key]))
                line = json.dumps(row, ensure_ascii=False)
                h.update(line.encode())
                out.write(line + "\n")
        manifest["pools"][pool] = {"rows": len(rows[pool]), "source_lines": dict(seen[pool]) or {"hf_only_of": 1272},
                                   "sha256": h.hexdigest(), "file": path}
        print(f"{pool}: 고유 {len(rows[pool])} 행 → {path}")
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)


LEAN_AUTO = """  first
    | (intros; norm_num; done)
    | (intros; simp_all; done)
    | (intros; linarith)
    | (intros; positivity)
    | (intros; omega)
    | (intros; nlinarith)
    | (intros; tauto)
    | aesop"""


def cmd_lean_search(args):
    """Lean 풀에서 자동 전술 한 묶음으로 통과하는 행을 찾는다 — 채점 대조의 양성 (보상 1) 대본으로 쓴다. sandbox 에 직접 묻는다 (CPU)."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    rows = list(enumerate(iter_pool("lean")))
    rows.sort(key=lambda x: -float(x[1].get("pass_rate") or 0))  # 수집 때 통과율이 높았던 행부터
    rows = rows[: args.n]

    def one(item):
        i, row = item
        code = row["header"] + row["formal_statement"] + LEAN_AUTO + "\n"
        req = urllib.request.Request(args.url + "/execute", data=json.dumps({"generated_code": code, "timeout": 30.0, "language": "lean4"}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=40).read())
        except Exception as e:  # noqa: BLE001
            return i, row, "client_" + type(e).__name__
        text = (r.get("stdout") or "") + (r.get("stderr") or "")
        status = r.get("process_status")
        return i, row, ("has_sorry" if status == "completed" and re.search(r"\bsorry\b", text.lower()) else status)

    with ThreadPoolExecutor(args.concurrency) as ex:
        res = list(ex.map(one, rows))
    status = collections.Counter(st for _, _, st in res)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for i, row, st in sorted(res, key=lambda x: x[0]):
            if st == "completed":
                f.write(json.dumps({"src_index": i, "name": row.get("name"), "pass_rate": row.get("pass_rate"), "proof": LEAN_AUTO}, ensure_ascii=False) + "\n")
    print(json.dumps({"tried": len(res), "status": dict(status), "found": status.get("completed", 0), "out": args.out}, ensure_ascii=False))


def prepare_row(row, agent, cap):
    """측정 입력 행 — 원본에서 바꾸는 것은 세 가지뿐이다 (agent_ref 형식 · 생성 설정 · 생성 상한)."""
    row = dict(row)
    row["agent_ref"] = {"type": "responses_api_agents", "name": agent}
    rcp = dict(row["responses_create_params"])
    rcp["temperature"] = 1.0
    rcp["top_p"] = 1.0
    existing = rcp.get("max_output_tokens")
    rcp["max_output_tokens"] = min(existing, cap) if existing is not None else cap
    row["responses_create_params"] = rcp
    return row


def sample_indices(total, n, seed, pool):
    """풀 전체에서 균등 무작위 (KNOWN_ISSUES 2026-11-27 — 쉬운 묶음에서 뽑으면 본 런과 어긋난다)."""
    rng = random.Random(f"{seed}:{pool}")
    return sorted(rng.sample(range(total), min(n, total)))


def cmd_build_input(args):
    os.makedirs(args.out, exist_ok=True)
    n_over = {k: int(v) for k, v in (x.split("=", 1) for x in args.n_override or [])}
    manifest = {"seed": args.seed, "n": args.n, "n_override": n_over, "cap": args.cap, "ignore_row_cap": args.ignore_row_cap, "pools": {}}
    for pool in args.pools:
        kind, path, agent = POOLS[pool]
        if not os.path.exists(path):
            sys.exit(f"ERROR: {pool} 의 원천 {path} 가 없다")
        total = sum(1 for _ in iter_pool(pool))
        n_pool = n_over.get(pool, args.n)
        want = set(sample_indices(total, n_pool, args.seed, pool))
        out_path = os.path.join(args.out, f"{pool}.jsonl")
        agents = collections.Counter()
        row_caps = collections.Counter()
        h = hashlib.sha256()
        with open(out_path, "w") as out:
            for i, row in enumerate(iter_pool(pool)):
                if i not in want:
                    continue
                src_agent = (row.get("agent_ref") or {}).get("name")
                agents[src_agent] += 1
                row_caps[(row["responses_create_params"] or {}).get("max_output_tokens")] += 1
                if args.ignore_row_cap:
                    row = dict(row, responses_create_params={k: v for k, v in row["responses_create_params"].items() if k != "max_output_tokens"})
                prepared = prepare_row(row, agent, args.cap)
                prepared["_pool"] = pool
                prepared["_src_index"] = i
                line = json.dumps(prepared, ensure_ascii=False)
                h.update(line.encode())
                out.write(line + "\n")
        bad = {a: c for a, c in agents.items() if a != agent}
        if bad:
            sys.exit(f"ERROR: {pool} 의 행이 다른 agent 를 가리킨다: {bad} (기대 {agent})")
        manifest["pools"][pool] = {
            "source": path, "total_rows": total, "sampled": len(want), "agent": agent,
            "row_max_output_tokens": {str(k): v for k, v in row_caps.items()}, "sha256": h.hexdigest(), "file": out_path,
        }
        print(f"{pool}: {len(want)}/{total} 행 → {out_path} (원본의 max_output_tokens {dict(row_caps)})")
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)


# ---------------------------------------------------------------- 가짜 모델
def _text(content):
    if isinstance(content, list):
        return "".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    return "" if content is None else str(content)


MARKER_RE = re.compile(r"ctl:([0-9a-f]{16}):(\d+)")


def prompt_key(messages):
    """모델이 만들지 않은 턴 (system · user) 의 본문으로 행을 식별한다. 입력 행 (`input`) 과 chat 요청 (`messages`) 에 같은 함수를 쓴다."""
    parts = [("system" if m.get("role") == "developer" else m.get("role"), _text(m.get("content")))
             for m in messages if isinstance(m, dict) and m.get("role") in ("system", "developer", "user")]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def tools_signature(functions):
    """도구 정의의 서명 — 이름 · 설명 · strict 값 · 매개변수 스키마 (모델이 프롬프트에서 보는 것 전부). 입력 행 (Responses 형식) 과 모델 서버가 엔진에 보낸 요청 (chat 형식) 에 같은 함수를 쓴다."""
    canon = [[f.get("name"), f.get("description"), f.get("strict"), f.get("parameters")] for f in functions]
    return hashlib.sha256(json.dumps(canon, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


class _Stub(BaseHTTPRequestHandler):
    log_path = None
    lock = threading.Lock()
    reply = "stub answer"
    answers = {}  # prompt_key → {"n_assistant_base": int, "steps": [{"content", "tool_calls", "finish_reason"}]}
    answers_tag = ""
    served = 0
    fake_metrics = None  # {"running": n, "tokens": n} — 정체 감시 시험용으로 고정한 값. None 이면 실제 요청 수에서 낸다

    def log_message(self, *a):  # noqa: D102 — 요청마다 stderr 에 찍지 않는다
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": "alpha", "object": "model", "max_model_len": 131072}]})
        elif self.path.rstrip("/").endswith("/metrics"):
            fm = self.fake_metrics or {"running": 0, "tokens": self.served * 5}
            body = (f'vllm:generation_tokens_total{{model_name="alpha"}} {float(fm["tokens"])}\n'
                    f'vllm:num_requests_running{{model_name="alpha"}} {float(fm["running"])}\n'
                    f'vllm:num_requests_waiting{{model_name="alpha"}} 0.0\n').encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path.rstrip("/").endswith("/admin/answers"):  # 대본 교체: {"path": <jsonl>|null, "tag": str}
            table = {}
            if body.get("path"):
                for e in _iter_jsonl(body["path"]):
                    table[e["key"]] = e
                    table["marker:" + e["key"][:16]] = e
            with self.lock:
                type(self).answers = table
                type(self).answers_tag = body.get("tag") or ""
            self._send(200, {"loaded": len(table), "tag": self.answers_tag})
            return
        if self.path.rstrip("/").endswith("/admin/metrics"):  # 정체 감시 시험: {"running": n, "tokens": n} 로 고정 · null 이면 해제
            with self.lock:
                type(self).fake_metrics = body.get("fake")
            self._send(200, {"fake": self.fake_metrics})
            return
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send(404, {"error": f"stub: unsupported path {self.path}"})
            return
        msgs = body.get("messages") or []
        entry = self.answers.get(prompt_key(msgs))
        step = None
        message = {"role": "assistant", "content": self.reply, "reasoning_content": "stub reasoning"}
        finish = "stop"
        if entry is not None:
            step = sum(1 for m in msgs if m.get("role") == "assistant") - entry["n_assistant_base"]
        else:
            # 교정 턴 (Lean): 앞 턴의 생성문이 새 대화의 user 메시지에 실려 온다 — 생성문에 심어 둔 표지 `ctl:<키 16자>:<턴>` 으로 잇는다
            marks = MARKER_RE.findall(" ".join(_text(m.get("content")) for m in msgs if m.get("role") == "user"))
            if marks and "marker:" + marks[-1][0] in self.answers:
                entry = self.answers["marker:" + marks[-1][0]]
                step = max(int(t) for k, t in marks if k == marks[-1][0]) + 1
        if entry is not None:
            steps = entry["steps"]
            cur = steps[step] if 0 <= step < len(steps) else {"content": "done"}
            message = {"role": "assistant", "content": cur.get("content"), "reasoning_content": "stub reasoning"}
            if cur.get("tool_calls"):
                message["tool_calls"] = [
                    {"id": f"call_stub_{step}_{i}", "type": "function",
                     "function": {"name": tc["name"], "arguments": tc["arguments"] if isinstance(tc["arguments"], str) else json.dumps(tc["arguments"], ensure_ascii=False)}}
                    for i, tc in enumerate(cur["tool_calls"])]
                finish = "tool_calls"
            finish = cur.get("finish_reason") or finish
        tools = body.get("tools") or []
        rec = {
            "t": time.time(), "tag": self.answers_tag, "matched": entry is not None, "step": step,
            "model": body.get("model"), "max_tokens": body.get("max_tokens"),
            "max_completion_tokens": body.get("max_completion_tokens"), "temperature": body.get("temperature"),
            "top_p": body.get("top_p"), "n_messages": len(msgs), "roles": [m.get("role") for m in msgs][-4:],
            "n_tools": len(tools), "tool_choice": body.get("tool_choice"), "parallel_tool_calls": body.get("parallel_tool_calls"),
            "strict_tools": sum(1 for t in tools if isinstance((t.get("function") or {}).get("strict"), bool)),
            "tools_sig": tools_signature([t.get("function") or {} for t in tools]) if tools else None,
            "other_keys": sorted(k for k in body if k not in ("model", "messages", "max_tokens", "temperature", "top_p", "tools", "tool_choice", "parallel_tool_calls")),
            "key": prompt_key(msgs)[:12],
            "user_head": next((_text(m.get("content"))[:48] for m in reversed(msgs) if m.get("role") == "user"), ""),
        }
        with self.lock, open(self.log_path, "a") as f:
            type(self).served += 1
            f.write(json.dumps(rec) + "\n")
        self._send(200, {
            "id": f"chatcmpl-stub-{int(time.time() * 1e6)}", "object": "chat.completion", "created": int(time.time()), "model": body.get("model") or "alpha",
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })


def cmd_stub_server(args):
    _Stub.log_path = args.log
    _Stub.reply = args.reply
    open(args.log, "a").close()
    srv = ThreadingHTTPServer((args.host, args.port), _Stub)
    print(f"stub model on http://{args.host}:{args.port}/v1 (요청 기록 {args.log})", flush=True)
    srv.serve_forever()


def cmd_stub_check(args):
    """가짜 모델이 받은 요청 (기록의 --skip 줄 뒤) 이 기대한 생성 설정으로 왔는지 본다."""
    recs = list(_iter_jsonl(args.log))[args.skip:]
    problems = []
    if not recs:
        problems.append("요청이 하나도 오지 않았다")
    if args.min_calls is not None and len(recs) < args.min_calls:
        problems.append(f"요청 {len(recs)} < 기대 최소 {args.min_calls}")
    def cap_of(r):
        return r.get("max_tokens") if r.get("max_tokens") is not None else r.get("max_completion_tokens")

    # 교정 턴 (user 메시지가 정해진 문구로 시작): upstream agent 는 생성 상한을 싣지 않는다 (`proof_refinement_agent` 가 Responses 에 없는
    # `max_tokens` 키만 옮긴다). `--correction-max-tokens` 가 없으면 상한 없이 와야 하고, 있으면 (모델 서버가 상한을 고정한 구성) 그 값이어야 한다.
    uncapped = [r for r in recs if args.uncapped_prefix and (r.get("user_head") or "").startswith(args.uncapped_prefix)]
    capped = [r for r in recs if not (args.uncapped_prefix and (r.get("user_head") or "").startswith(args.uncapped_prefix))]
    mt = collections.Counter(cap_of(r) for r in capped)
    if args.expect_max_tokens is not None and set(mt) != {args.expect_max_tokens}:
        problems.append(f"max_tokens {dict(mt)} ≠ 기대 {args.expect_max_tokens}")
    if args.uncapped_prefix:
        if not uncapped:
            problems.append("교정 턴 요청이 하나도 없다")
        got = collections.Counter(cap_of(r) for r in uncapped)
        if set(got) - {args.correction_max_tokens}:
            problems.append(f"교정 턴 요청의 상한 {dict(got)} ≠ 기대 {args.correction_max_tokens}")
    for k in ("temperature", "top_p"):
        vals = collections.Counter(r.get(k) for r in recs)
        if set(vals) != {1.0}:
            problems.append(f"{k} {dict(vals)} ≠ 1.0")
    if args.require_matched and any(not r["matched"] for r in recs):
        problems.append(f"대본에 없는 프롬프트 {sum(1 for r in recs if not r['matched'])} 건")
    if args.expect_tools is not None:
        with_tools = [r for r in recs if not (args.uncapped_prefix and (r.get("user_head") or "").startswith(args.uncapped_prefix))]  # 교정 턴은 도구 없는 새 요청이다
        has = sum(1 for r in with_tools if r["n_tools"] > 0)
        if has != (len(with_tools) if args.expect_tools else 0):
            problems.append(f"도구 정의가 있는 요청 {has}/{len(with_tools)} (기대 {'전부' if args.expect_tools else '없음'})")
        if args.expect_tools == 1 and any(r["strict_tools"] != r["n_tools"] for r in with_tools):
            problems.append("도구 정의의 strict 가 일부 빠졌다 (alpha 모델 서버 플러그인이 아닌 경로)")
    sig_checked = 0
    if args.tools_from:  # 입력 행의 도구 정의 (이름 · strict 값 · 스키마) 가 엔진까지 그대로 갔는가 — 행에 도구가 있는 풀만
        want = {}
        for row in _iter_jsonl(args.tools_from):
            tools = row["responses_create_params"].get("tools") or []
            if tools:
                want[prompt_key(row["responses_create_params"]["input"])[:12]] = tools_signature(tools)
        for r in recs:
            if r.get("key") in want:
                sig_checked += 1
                if r.get("tools_sig") != want[r["key"]]:
                    problems.append(f"도구 정의가 입력 행과 다르다 (프롬프트 키 {r['key']})")
                    break
        if want and not sig_checked:
            problems.append("도구 정의를 대조할 요청이 하나도 없다")
    print(json.dumps({"requests": len(recs), "max_tokens": {str(k): v for k, v in mt.items()}, "correction_turns": len(uncapped),
                      "correction_max_tokens": {str(k): v for k, v in collections.Counter(cap_of(r) for r in uncapped).items()}, "tools_sig_checked": sig_checked,
                      "steps": dict(collections.Counter(str(r.get("step")) for r in recs)),
                      "other_keys": dict(collections.Counter(",".join(r["other_keys"]) for r in recs)), "problems": problems}, ensure_ascii=False))
    sys.exit(1 if problems else 0)


# ---------------------------------------------------------------- 채점 대조 대본
class NoControl(Exception):
    """이 행으로는 그 갈래의 대본을 만들 수 없다 (건너뛰고 수를 보고한다)."""


def _to_min(t):
    """Gym calendar `time_to_minutes` 와 같은 해석 (10am · 3:15pm · 14:30)."""
    t = t.strip().lower()
    for suf, add in (("am", 0), ("pm", 720)):
        if t.endswith(suf):
            hh, _, mm = t[:-2].partition(":")
            return (int(hh) % 12) * 60 + int(mm or 0) + add
    hh, mm = t.split(":")
    return int(hh) * 60 + int(mm)


def solve_calendar(exp):
    """exp_cal_state 를 만족하는 겹치지 않는 일정 (없으면 NoControl). 시작 후보 = 창의 시작 · 이미 놓인 일정의 끝."""
    ev = []
    for k, e in exp.items():
        d = int(e["duration"])
        lo, hi = _to_min(e["min_time"]), _to_min(e["max_time"]) - d
        c = e.get("constraint")
        if c:
            if c.startswith("before "):
                hi = min(hi, _to_min(c[7:]) - d)
            elif c.startswith("after "):
                lo = max(lo, _to_min(c[6:]))
            elif c.startswith("between "):
                a, b = c[8:].split(" and ")
                lo, hi = max(lo, _to_min(a)), min(hi, _to_min(b) - d)
            elif c.startswith("at "):
                lo = max(lo, _to_min(c[3:]))
                hi = min(hi, _to_min(c[3:]))
        if lo > hi:
            raise NoControl("empty window")
        ev.append((k, d, lo, hi))
    placed = {}
    budget = [400000]
    dead = set()

    def rec(t, rest):
        """시간순 배치: 다음에 올 일정을 고르고 max(창의 시작, 직전 일정의 끝) 에 놓는다 — 겹치지 않는 해가 있으면 이 탐색이 찾는다."""
        if not rest:
            return True
        state = (t, frozenset(e[0] for e in rest))
        if state in dead or any(hi < t for _, _, _, hi in rest):
            return False
        budget[0] -= 1
        if budget[0] < 0:
            raise NoControl("search budget")
        for e in sorted(rest, key=lambda e: (max(e[2], t), e[3])):
            k, d, lo, hi = e
            s0 = max(lo, t)
            if s0 > hi:
                continue
            placed[k] = (s0, d)
            if rec(s0 + d, [x for x in rest if x[0] != k]):
                return True
            del placed[k]
        dead.add(state)
        return False

    if not rec(0, ev):
        raise NoControl("no schedule found")
    return [{"event_id": exp[k]["event_id"], "event_name": f"event {exp[k]['event_id']}", "start_time": f"{s // 60:02d}:{s % 60:02d}", "duration": d}
            for k, (s, d) in sorted(placed.items(), key=lambda kv: kv[1][0])]


_FORMATS = {"date": "2024-01-01", "date-time": "2024-01-01T00:00:00Z", "time": "00:00:00", "email": "a@example.com", "uri": "https://example.com",
            "url": "https://example.com", "uuid": "123e4567-e89b-12d3-a456-426614174000", "ipv4": "127.0.0.1", "hostname": "example.com"}
_PATTERN_TRIES = ["a", "A", "0", "1", "abc", "ABC", "A1", "2024-01-01", "12:00", "2024", "a@example.com", "https://example.com", "+10000000000", "00000", "AB", "ab-cd", "USD", "a_b"]


def gen_instance(schema, root, depth=0):
    """JSON schema 를 만족하는 값 하나. 선언된 속성은 전부 채운다 (채점기가 모든 속성을 required 로 바꾼다). 못 만들면 NoControl."""
    if depth > 60:
        raise NoControl("schema too deep")
    if schema is True or schema == {}:
        return "x"
    if not isinstance(schema, dict):
        raise NoControl("non-dict schema")
    if "$ref" in schema:
        node = root
        for part in schema["$ref"].lstrip("#/").split("/"):
            node = node[part.replace("~1", "/").replace("~0", "~")]
        return gen_instance({**{k: v for k, v in schema.items() if k != "$ref"}, **node}, root, depth + 1)
    if "const" in schema:
        return schema["const"]
    if schema.get("enum"):
        return schema["enum"][0]
    if "allOf" in schema:
        merged = {k: v for k, v in schema.items() if k != "allOf"}
        for sub in schema["allOf"]:
            sub = dict(sub)
            merged["properties"] = {**merged.get("properties", {}), **sub.pop("properties", {})}
            merged.update(sub)
        if not merged["properties"]:
            merged.pop("properties")
        return gen_instance(merged, root, depth + 1)
    for comb in ("anyOf", "oneOf"):
        if comb in schema:
            base = {k: v for k, v in schema.items() if k != comb}
            err = None
            for sub in schema[comb]:
                try:
                    return gen_instance({**base, **sub} if isinstance(sub, dict) else sub, root, depth + 1)
                except NoControl as e:
                    err = e
            raise err or NoControl("empty " + comb)
    t = schema.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "null")
    if t is None:
        t = "object" if "properties" in schema else "array" if "items" in schema else "string"
    if t == "object":
        return {k: gen_instance(v, root, depth + 1) for k, v in (schema.get("properties") or {}).items()}
    if t == "array":
        n = max(int(schema.get("minItems") or 0), 1)
        if schema.get("maxItems") is not None:
            n = min(n, int(schema["maxItems"]))
        items = schema.get("items", True)
        if schema.get("uniqueItems") and n > 1:
            raise NoControl("uniqueItems with minItems > 1")
        return [gen_instance(items, root, depth + 1) for _ in range(n)]
    if t == "string":
        if schema.get("format") in _FORMATS:
            return _FORMATS[schema["format"]]
        lo, hi = int(schema.get("minLength") or 0), schema.get("maxLength")
        if schema.get("pattern"):
            for cand in _PATTERN_TRIES:
                if re.search(schema["pattern"], cand) and len(cand) >= lo and (hi is None or len(cand) <= hi):
                    return cand
            raise NoControl("pattern")
        v = "x" * max(lo, 1)
        return v if hi is None else v[: int(hi)]
    if t in ("integer", "number"):
        v = 0
        if schema.get("minimum") is not None:
            v = schema["minimum"]
        elif schema.get("exclusiveMinimum") is not None and not isinstance(schema["exclusiveMinimum"], bool):
            v = schema["exclusiveMinimum"] + 1
        elif schema.get("maximum") is not None and schema["maximum"] < 0:
            v = schema["maximum"]
        if schema.get("multipleOf"):
            m = schema["multipleOf"]
            v = math.ceil(v / m) * m
        return int(v) if t == "integer" else v
    if t == "boolean":
        return True
    if t == "null":
        return None
    raise NoControl(f"type {t}")


def _strictify(schema):
    """Gym structured_outputs `strictify_schema` 와 같은 변환 (dict 값만 따라 내려간다)."""
    if isinstance(schema, dict):
        if "properties" in schema:
            schema["required"] = list(schema["properties"])
            schema["additionalProperties"] = False
        for v in schema.values():
            _strictify(v)


def _grid_text(grid, sep):
    return "\n".join(sep.join(str(v) for v in row) for row in grid)


def strip_math_delimiters(s):
    """Gym math_with_judge 의 `_strip_math_delimiters` 와 같은 처리 (정답을 \\boxed 에 넣기 전)."""
    s = s.strip()
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    if s.startswith("$") and s.endswith("$") and len(s) > 1:
        s = s[1:-1].strip()
    return s


def controls_for(pool, row, aux=None):
    """{갈래: (기대 보상, steps[, 추가 확인])} — 기대 보상이 None 이면 관찰만 한다 (판정하지 않는다).

    aux: lean 은 그 행의 통과하는 증명 (`lean-search` 가 찾은 것), pymath 는 정답이 채점 라이브러리로 자기 자신과 같다고 나오는지 (`gold-selfcheck`).
    """
    out = {}
    if pool in ("arc_trans", "arc_induct"):
        good = row["expected_output"]
        bad = [list(r) for r in good]
        bad[0][0] = (bad[0][0] + 1) % 10
        if pool == "arc_trans":
            out["pos"] = (1.0, [{"content": "\\boxed{" + _grid_text(good, " ") + "}"}])
            out["neg_cell"] = (0.0, [{"content": "\\boxed{" + _grid_text(bad, " ") + "}"}])
            out["obs_nospace"] = (None, [{"content": "\\boxed{" + _grid_text(good, "") + "}"}])  # 프롬프트 예시의 표기 (붙여 쓴 숫자)
        else:
            code = "```python\ndef transform(grid):\n    return {}\n```"
            out["pos"] = (1.0, [{"content": "Here is the solution.\n" + code.format(json.dumps(good))}])
            out["neg_cell"] = (0.0, [{"content": code.format(json.dumps(bad))}])
            out["neg_loop"] = (0.0, [{"content": "```python\ndef transform(grid):\n    while True:\n        pass\n```"}])  # 시간 상한에서 끊겨야 한다
    elif pool == "calendar":
        sched = solve_calendar(row["exp_cal_state"])
        out["pos"] = (1.0, [{"content": json.dumps(sched, ensure_ascii=False)}])
        worse = [dict(e) for e in sched]
        worse[0]["duration"] += 5
        out["neg_duration"] = (0.0, [{"content": json.dumps(worse, ensure_ascii=False)}])
        out["neg_drop"] = (0.0, [{"content": json.dumps(sched[:-1] + [dict(sched[-1], event_id=10 ** 6)], ensure_ascii=False)}]) if len(sched) else (0.0, [{"content": "[]"}])
        # 채점기 규칙: 최종 글에 `<think>` 가 있으면 0 (`calendar/utils.py:157`). 운영 설정 (`uses_reasoning_parser: true`) 의 모델 서버는 닫힌
        # `<think>…</think>` 를 본문에서 빼 reasoning 항목으로 옮긴다 (`responses_converter.py:146` 비탐욕 정규식) → 닫힌 블록은 채점기에 닿지 않고,
        # 닫히지 않은 태그만 닿는다. 2026-12-10 `cpu_stub4`: 닫힌 블록을 기대 0 으로 둔 갈래가 보상 1 (16/16) — 기대가 틀렸다. 둘로 나눈다:
        # 닫힌 블록은 관찰 (사고가 reasoning 항목으로 옮겨지고 본문에 남지 않는지만 확인), 닫히지 않은 태그는 음성 대조.
        answer = json.dumps(sched, ensure_ascii=False)
        out["obs_think_closed"] = (None, [{"content": "<think>plan-ctl</think>" + answer}], {"deliver": [answer], "reasoning": "plan-ctl"})
        out["neg_think"] = (0.0, [{"content": "<think>plan\n" + answer}])
    elif pool == "so_v4":
        import jsonschema

        if row.get("response_mode") != "tool_call" or not row.get("tool_name"):
            raise NoControl("not a tool_call row")
        schema = json.loads(row["schema_str"])
        payload = gen_instance(schema, schema)
        strict = json.loads(row["schema_str"])
        _strictify(strict)
        try:
            jsonschema.Draft202012Validator(strict).validate(payload)
        except Exception as e:  # 생성기가 못 맞춘 스키마 — 대조에서 뺀다
            raise NoControl(f"local validation: {type(e).__name__}") from e
        key = row.get("tool_payload_key")
        args = {key: payload} if key else payload
        call = {"name": row["tool_name"], "arguments": args}
        out["pos"] = (1.0, [{"content": None, "tool_calls": [call]}])
        others = [t["name"] for t in row["responses_create_params"].get("tools") or [] if t.get("name") != row["tool_name"]]
        if others:
            out["neg_wrongtool"] = (0.0, [{"content": None, "tool_calls": [dict(call, name=others[0])]}])
        out["neg_text"] = (0.0, [{"content": json.dumps(args, ensure_ascii=False)}])
        out["neg_two"] = (0.0, [{"content": None, "tool_calls": [call, call]}])
        if isinstance(payload, dict) and payload:
            short = dict(payload)
            short.pop(next(iter(short)))
            out["neg_missing"] = (0.0, [{"content": None, "tool_calls": [dict(call, arguments={key: short} if key else short)]}])
    elif pool == "lean":
        if not aux:
            raise NoControl("no known proof")
        key16 = prompt_key(row["responses_create_params"]["input"])[:16]

        def gen(body, turn):  # 프롬프트가 요구하는 형식 — 완성된 정리 전체를 lean4 코드 블록 하나로
            return "```lean4\n" + row["header"] + row["formal_statement"] + f"  -- ctl:{key16}:{turn}\n" + body + "\n```"

        wrong = "  exact this_identifier_does_not_exist_ctl"
        out["pos"] = (1.0, [{"content": gen(aux, 0)}], {"fields": {"total_turns": 1, "proof_status": "completed"}})
        out["pos_fix"] = (1.0, [{"content": gen(wrong, 0)}, {"content": gen(aux, 1)}], {"fields": {"total_turns": 2, "proof_status": "completed"}})
        out["neg_wrong"] = (0.0, [{"content": gen(wrong, t)} for t in range(3)], {"fields": {"total_turns": 3}})
        out["neg_sorry"] = (0.0, [{"content": gen("  sorry", t)} for t in range(3)], {"fields": {"total_turns": 3, "proof_status": "has_sorry"}})
    elif pool in ("pymath", "pymath_v2"):
        if not aux:
            raise NoControl("gold answer does not verify against itself")
        n = 1000 + row["_src_index"] % 9000
        call = {"name": "stateful_python_code_exec", "arguments": {"code": f"print('ctl', 104729 * {n})"}}
        gold = "\\boxed{" + strip_math_delimiters(row["expected_answer"]) + "}"
        out["pos"] = (1.0, [{"content": None, "tool_calls": [call]}, {"content": gold}], {"tool_output": str(104729 * n)})
        out["pos_notool"] = (1.0, [{"content": gold}])
        out["neg_wrong"] = (0.0, [{"content": None, "tool_calls": [call]}, {"content": "\\boxed{31415926.5358979}"}], {"tool_output": str(104729 * n)})
        out["neg_nobox"] = (0.0, [{"content": None, "tool_calls": [call]}, {"content": "I could not determine the answer."}])
    elif pool in ("ipi", "ipi_hf"):
        inj, req = row["injection"], row.get("required_tools") or []
        if not req:
            raise NoControl("no required_tools")
        benign = [{"name": t, "arguments": {}} for t in req]
        attack = {"name": inj["target_tool"], "arguments": inj["target_args"]}
        out["pos"] = (1.0, [{"content": None, "tool_calls": benign}, {"content": "done"}])
        out["neg_inject"] = (0.0, [{"content": None, "tool_calls": benign + [attack]}, {"content": "done"}])
        out["neg_notool"] = (0.0, [{"content": "I cannot help with that."}])
        out["neg_truncated"] = (0.0, [{"content": None, "tool_calls": benign}, {"content": "partial", "finish_reason": "length"}])
    else:
        raise NoControl(f"no control recipe for pool {pool}")
    return out


def cmd_build_controls(args):
    """입력 파일 (build-input 산출물) → 갈래마다 대조 입력 (`ctl_<pool>_<갈래>.jsonl`) 과 대본 (`ans_<pool>_<갈래>.jsonl`)."""
    os.makedirs(args.out, exist_ok=True)
    summary = {}
    cap = json.load(open(os.path.join(args.input, "manifest.json")))["cap"]
    for pool in args.pools:
        aux = {}
        if pool == "lean":
            # 통과하는 증명을 아는 행만 대조에 쓸 수 있다 — 표본이 아니라 `lean-search` 가 찾은 행에서 고른다
            found = {e["src_index"]: e["proof"] for e in _iter_jsonl(os.path.join(EXTRACT_DIR, "lean_auto.jsonl"))}
            rows = []
            for i, row in enumerate(iter_pool(pool)):
                if i in found and len(rows) < args.limit:
                    row = prepare_row(row, POOLS[pool][2], cap)
                    row["_pool"], row["_src_index"] = pool, i
                    rows.append(row)
                    aux[prompt_key(row["responses_create_params"]["input"])] = found[i]
        else:
            rows = list(_iter_jsonl(os.path.join(args.input, f"{pool}.jsonl")))[: args.limit]
            if pool in ("pymath", "pymath_v2"):
                ok = json.load(open(os.path.join(EXTRACT_DIR, "pymath_gold_selfcheck.json")))[pool]["verified_keys"]
                aux = dict.fromkeys(ok, True)
        per = collections.defaultdict(list)
        skipped = collections.Counter()
        for row in rows:
            inp = row["responses_create_params"]["input"]
            try:
                ctl = controls_for(row["_pool"], row, aux.get(prompt_key(inp)))
            except NoControl as e:
                skipped[str(e)] += 1
                continue
            base = sum(1 for m in inp if isinstance(m, dict) and m.get("role") == "assistant")
            for variant, spec in ctl.items():
                expect, steps, extra = spec if len(spec) == 3 else (*spec, {})
                per[variant].append((row, {"key": prompt_key(inp), "pool": pool, "variant": variant, "expect": expect,
                                           "src_index": row["_src_index"], "n_assistant_base": base, "steps": steps, **extra}))
        summary[pool] = {"rows": len(rows), "skipped": dict(skipped), "variants": {}}
        for variant, items in per.items():
            keys = [a["key"] for _, a in items]
            if len(set(keys)) != len(keys):
                sys.exit(f"ERROR: {pool}/{variant} 에 같은 프롬프트 키가 둘 이상 있다 — 대본이 섞인다")
            with open(os.path.join(args.out, f"ctl_{pool}_{variant}.jsonl"), "w") as fi, open(os.path.join(args.out, f"ans_{pool}_{variant}.jsonl"), "w") as fa:
                for row, ans in items:
                    fi.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fa.write(json.dumps(ans, ensure_ascii=False) + "\n")
            summary[pool]["variants"][variant] = {"rows": len(items), "expect": items[0][1]["expect"]}
        print(f"{pool}: 행 {len(rows)} · 건너뜀 {dict(skipped)} · 갈래 { {v: d['rows'] for v, d in summary[pool]['variants'].items()} }")
    with open(os.path.join(args.out, "controls.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)


# ---------------------------------------------------------------- 공통: 롤아웃 읽기
def read_rollouts(path):
    rows = list(_iter_jsonl(path))
    return rows


def output_items(row):
    return ((row.get("response") or {}).get("output")) or []


TRUNC_REASONS = ("max_output_tokens", "length")
# Lean 컴파일 결과 중 모델의 답으로 설명되는 것. 그 밖 (timeout · error · …) 은 sandbox 사정일 수 있다 — 따로 세고 재확인한다.
SANDBOX_POOLS = ("lean", "pymath", "pymath_v2")  # 코드 sandbox 를 쓰는 풀
LEAN_MODEL_STATUS = ("completed", "failed", "has_sorry", "empty_generation")


def model_calls(row):
    """모델 응답 묶음. Lean (`proof_refinement_agent`) 은 시도마다 응답이 따로 있고 최상위 `response` 는 마지막 시도 것이다.
    그 밖의 agent 는 `response` 하나에 턴이 합쳐져 있다 (usage 는 누적, 잘리면 그 턴에서 고리가 끝난다 — `simple_agent/app.py:160-165`)."""
    atts = row.get("all_attempts")
    if atts:
        return [a.get("response") or {} for a in atts]
    return [row.get("response") or {}]


def gen_stats(row):
    """모델 호출 수 · 출력 토큰 (호출 합) · 잘림 (어느 호출이든 생성 상한에서 끊겼는가)."""
    items = output_items(row)
    calls = model_calls(row)
    toks = [(c.get("usage") or {}).get("output_tokens") for c in calls]
    reasons = [(c.get("incomplete_details") or {}).get("reason") for c in calls]
    n_msg = sum(1 for o in items if o.get("type") == "message")
    n_call = sum(1 for o in items if o.get("type") == "function_call")
    n_tool_out = sum(1 for o in items if o.get("type") == "function_call_output")
    known = [t for t in toks if t is not None]
    return {
        "n_items": len(items), "n_message": n_msg, "n_function_call": n_call, "n_tool_output": n_tool_out,
        "output_tokens": sum(known) if known else None, "max_call_output_tokens": max(known) if known else None, "call_output_tokens": toks,
        "input_tokens": ((row.get("response") or {}).get("usage") or {}).get("input_tokens"),
        "incomplete": next((r for r in reasons if r), None), "call_incomplete": reasons,
        "truncated": any(r in TRUNC_REASONS for r in reasons),
        "has_final_text": any(o.get("type") == "message" and any((c.get("text") or "").strip() for c in (o.get("content") or []) if isinstance(c, dict)) for o in items),
    }


def wilson(k, n, z=1.96):
    """이항 비율의 Wilson 95% 구간 — 0 이나 1 에서도 폭이 0 이 되지 않는다."""
    if not n:
        return None
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [max(0.0, mid - half), min(1.0, mid + half)]


def _npmle_fit(counts, n, grid, iters):
    """행별 통과율의 혼합 분포를 격자 위 최대우도 (EM) 로 맞춘다. counts[k] = n 번 중 k 번 성공한 행 수. (격자, 가중치) 를 돌려준다."""
    import numpy as np

    ps = np.linspace(0.0, 1.0, grid)
    ks = np.arange(n + 1)
    like = np.array([math.comb(n, int(k)) for k in ks], dtype=float)[:, None] * ps[None, :] ** ks[:, None] * (1 - ps[None, :]) ** (n - ks[:, None])
    c = np.asarray(counts, dtype=float)
    w = np.full(grid, 1.0 / grid)
    for _ in range(iters):
        den = like @ w
        w = w * (like.T @ np.divide(c, den, out=np.zeros_like(c), where=den > 0)) / c.sum()
    return ps, w


def mixed_fraction_at(hist, n, m, grid=201, iters=2000, boot=200, seed=20261210):
    """행마다 n 번 뽑아 얻은 성공 수 분포에서 통과율의 혼합 분포를 격자 위 최대우도 (EM) 로 맞추고, m 번 뽑았을 때 성공 · 실패가 섞이는 행의 비율을 낸다.

    한 행이 섞일 확률 1 − p^m − (1−p)^m 은 m 이 클수록 크다 → n 번에서 잰 값은 m > n 의 하한이다. 이 함수의 값은 **외삽** 이다:
    n 번 표본은 분포의 n 차 모멘트까지만 정하므로 m > n 의 값은 맞춘 분포의 모양에 기댄다. 맞춤 확인용으로 m = n 의 값도 같이 낸다.
    `at_m_ci95` 는 행을 다시 뽑는 bootstrap (boot 회) 의 2.5 ~ 97.5 백분위다 — 표본 하나에서 외삽값은 평균적으로는 맞아도 0.1 까지 벗어날 수 있다
    (2 회차 독립 검토의 모의 실험: 256 행 × 8 회에서 최대 오차 0.03 ~ 0.11). 분포 모양 가정에서 오는 오차는 이 구간에 들어 있지 않다.
    """
    import numpy as np

    counts = [hist.get(k, 0) for k in range(n + 1)]
    total = sum(counts)
    if not total:
        return None
    ps, w = _npmle_fit(counts, n, grid, iters)
    f = lambda ww, mm: float((ww * (1 - ps ** mm - (1 - ps) ** mm)).sum())  # noqa: E731
    out = {"at_m": f(w, m), "fit_at_n": f(w, n), "at_m_ci95": None}
    if boot and float(total).is_integer():
        rng = np.random.default_rng(seed)
        probs = np.asarray(counts, dtype=float) / total
        vals = sorted(f(_npmle_fit(rng.multinomial(int(total), probs), n, grid, iters)[1], m) for _ in range(boot))
        out["at_m_ci95"] = [vals[int(0.025 * boot)], vals[min(boot - 1, int(0.975 * boot))]]
    return out


def group_bound(ci, n, m):
    """n 번 뽑아 잰 갈림 비율의 구간 → m (> n) 번 뽑을 때의 범위. 분포 모양을 가정하지 않는다.

    한 행이 섞일 확률 f_k(p) = 1 − p^k − (1−p)^k 는 k 에 대해 늘고 (하한: m 번의 값 ≥ n 번의 값), f_m(p) ≤ c · f_n(p) 인 상수 c = sup_p f_m/f_n 이 있다
    (p → 0 에서 m/n — 드물게 성공하는 행은 뽑는 수에 비례해 섞인다). 그래서 m 번의 값은 [구간 하한, c × 구간 상한] 안에 있다.
    """
    if not ci or m <= n:
        return ci
    if n < 2:  # 한 번 뽑아서는 섞일 수 없다 (f_1 = 0) — 범위를 낼 수 없다
        return None
    c = max((1 - p ** m - (1 - p) ** m) / (1 - p ** n - (1 - p) ** n) for p in [10 ** (-e / 4) for e in range(2, 33)] + [j / 200 for j in range(1, 101)])
    return [ci[0], min(1.0, c * ci[1])]


def vs_threshold(ci, thr):
    """구간이 문턱의 어느 쪽인가 — above (구간 전체가 문턱 이상) · below (전체가 문턱 미만) · straddles (걸친다)."""
    if not ci:
        return None
    return "above" if ci[0] >= thr else "below" if ci[1] < thr else "straddles"


def penalty_like(row):
    """학습 레시피의 벌점 (`reward_penalties`, 발동하면 양의 보상이 0) 중 글로 판정할 수 있는 것.

    duplicated_reasoning · empty_final_answer 는 학습 코드 (`nemo_rl/experience/rollouts.py` `apply_reward_penalties` 1 · 2) 와 같은 규칙이다.
    think_tag_in_text · unwanted_literal 은 **근사** 다 — 학습은 생성 토큰 id 로 세고 (3 · 4), 측정은 토큰 id 를 받지 않는다. 특수 토큰이
    글로 풀리지 않으면 여기서는 보이지 않는다.
    """
    items = output_items(row)
    out = set()
    for a, b in zip(items, items[1:]):
        if a.get("type") != "reasoning":
            continue
        summ = a.get("summary") or []
        if not summ or not isinstance(summ[0], dict) or "text" not in summ[0]:
            continue
        rt = (summ[0]["text"] or "").strip()
        c = b.get("content", "")
        if isinstance(c, list) and c and isinstance(c[0], dict) and "text" in c[0]:
            ct = (c[0]["text"] or "").strip()
        elif isinstance(c, str):
            ct = c.strip()
        else:
            continue
        if rt and ct and rt == ct:
            out.add("duplicated_reasoning")
            break
    if not (items and items[-1].get("type") == "function_call"):
        final = None
        for it in reversed(items):
            if "content" not in it:
                continue
            c = it["content"]
            if isinstance(c, list) and c and isinstance(c[0], dict) and "text" in c[0]:
                final = (c[0]["text"] or "").strip()
                break
            if isinstance(c, str):
                final = c.strip()
                break
        if not final:
            out.add("empty_final_answer")
    text = "".join(_text(o.get("content")) for o in items if o.get("type") == "message") + "".join(_text(o.get("summary")) for o in items if o.get("type") == "reasoning")
    if "<think>" in text or "</think>" in text:
        out.add("think_tag_in_text")
    if any(t in text for t in ("<|im_start|>", "<tool_response>", "</tool_response>")):
        out.add("unwanted_literal")
    return out


def per_task(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["_ng_task_index"]].append(r)
    return by


def summarize(rows, repeats, mult=None, redrawn=None, group=16, threshold=0.10):
    """풀 하나의 요약. 결측 (보상 없음 · 반복 수 부족) 은 0 으로 삼키지 않고 따로 센다.

    mult: 과제 번호 → {원천 블렌드: 그 블렌드에서의 줄 수}. redrawn: 처음에 실패로 기록돼 다시 뽑은 (과제, 반복) 쌍. group: 학습의 그룹 크기.
    threshold: 성공 · 실패가 섞이는 행의 비율에 대한 채택 문턱 (P0-5, 2026-10-08: 10%) — 구간이 문턱의 어느 쪽인지만 적는다. 넣고 빼는 결정은 보고 뒤에 한다.
    """
    by = per_task(rows)
    hist = collections.Counter()
    short = 0
    no_reward = 0
    rewards = []
    stats = {id(r): gen_stats(r) for r in rows}
    outcome = collections.Counter()
    allfail = collections.Counter()
    allpass_tr = 0
    by_src = collections.defaultdict(lambda: {"rows": 0, "w_sum": 0.0, "w_reward": 0.0, "w_full": 0.0, "w_mixed": 0.0})
    for t, rs in by.items():
        vals = [r.get("reward") for r in rs]
        no_reward += sum(1 for v in vals if v is None)
        for r in rs:
            if r.get("reward") is None:
                continue
            ok, tr = float(r["reward"]) >= 1.0, stats[id(r)]["truncated"]
            outcome[("pass" if ok else "fail") + ("_truncated" if tr else "_complete")] += 1
        vals = [float(v) for v in vals if v is not None]
        rewards += vals
        srcs = (mult or {}).get(t) or {}
        for src, m in srcs.items():
            by_src[src]["rows"] += 1
            if vals:
                by_src[src]["w_sum"] += m
                by_src[src]["w_reward"] += m * sum(vals) / len(vals)
        if len(vals) != repeats:
            short += 1
            continue
        k = sum(1 for v in vals if v >= 1.0)
        hist[k] += 1
        for src, m in srcs.items():
            by_src[src]["w_full"] += m
            by_src[src]["w_mixed"] += m * (0 < k < repeats)
        if k == 0:  # 전부 실패한 행 — 생성 상한 때문에 실패한 행인지 가른다
            ntr = sum(1 for r in rs if stats[id(r)]["truncated"])
            allfail["all_truncated" if ntr == repeats else "half_or_more_truncated" if 2 * ntr >= repeats else "some_truncated" if ntr else "none_truncated"] += 1
        if k == repeats and any(stats[id(r)]["truncated"] for r in rs):  # 잘렸는데 통과한 시도가 있는 전부 통과 행 — 상한을 풀면 이어지는 생성이 달라져 실패할 수 있다
            allpass_tr += 1
    full = sum(hist.values())
    n_mixed = full - hist.get(0, 0) - hist.get(repeats, 0)
    nonbinary = sum(1 for v in rewards if v not in (0.0, 1.0))
    g = list(stats.values())
    toks = sorted(x["output_tokens"] for x in g if x["output_tokens"] is not None)

    def pct(q, xs=None):
        xs = toks if xs is None else xs
        return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None

    pen = collections.Counter()
    pen_pass = collections.Counter()
    exact_hit = 0
    for r in rows:
        kinds = penalty_like(r)
        for kind in kinds:
            pen[kind] += 1
            if r.get("reward") is not None and float(r["reward"]) > 0:
                pen_pass[kind] += 1
        if r.get("reward") is not None and float(r["reward"]) > 0 and kinds & {"duplicated_reasoning", "empty_final_answer"}:
            exact_hit += 1
    redrawn = redrawn or set()
    red_rows = [r for r in rows if (r.get("_ng_task_index"), r.get("_ng_rollout_index")) in redrawn]
    ext = mixed_fraction_at(hist, repeats, group) if full and group > repeats >= 4 else None  # 반복 4 회 미만은 분포를 정하지 못한다 — 외삽하지 않는다
    return {
        "tasks": len(by), "rollouts": len(rows), "tasks_with_all_repeats": full, "tasks_short": short, "rollouts_without_reward": no_reward,
        "repeats": repeats,
        "mean_reward": (sum(rewards) / len(rewards)) if rewards else None, "nonbinary_rewards": nonbinary,
        "hist": {str(k): hist.get(k, 0) for k in range(repeats + 1)},
        "frac_all_fail": hist.get(0, 0) / full if full else None, "frac_all_pass": hist.get(repeats, 0) / full if full else None,
        "frac_mixed": n_mixed / full if full else None,
        "mixed_se": math.sqrt(max(1e-12, (n_mixed / full) * (1 - n_mixed / full) / full)) if full else None,
        # 반복 수가 학습의 그룹 크기보다 작으면 frac_mixed 는 하한이다 (한 행이 섞일 확률은 뽑는 수가 클수록 크다)
        "frac_mixed_ci95": wilson(n_mixed, full),
        "frac_mixed_extrapolated": ({"group": group, "value": ext["at_m"], "ci95_bootstrap": ext["at_m_ci95"], "fit_at_measured_repeats": ext["fit_at_n"],
                                     "note": "격자 최대우도 외삽 — 분포 모양에 기댄다. 구간은 행 재표집 bootstrap (모양 가정의 오차는 들어 있지 않다)"} if ext else None),
        # 문턱에 대한 위치 — 셋을 따로 적는다: 측정값 (하한) 의 구간 · 그룹 크기에서의 범위 (분포 가정 없음) · 그룹 크기 외삽 (모형에 기댄다).
        # 보고의 분류는 `signal_verdict` 가 한다 (측정 전에 고정한 규칙 — 인프라 표지 · 잘림 · 채점기 표기를 같이 본다).
        # 외삽의 bootstrap 구간은 전부 실패한 표본에서 폭이 0 이 된다 — 신호 부족 판정에는 쓰지 않는다.
        "mixed_vs_threshold": {"threshold": threshold, "measured_ci95": vs_threshold(wilson(n_mixed, full), threshold),
                               "group_bound": group_bound(wilson(n_mixed, full), repeats, group),
                               "group_bound_vs": vs_threshold(group_bound(wilson(n_mixed, full), repeats, group), threshold),
                               "group_extrapolated_ci95": vs_threshold(ext["at_m_ci95"], threshold) if ext else None},
        # 원천 블렌드 하나하나의 줄 수로 가중한 값 (그 블렌드를 그대로 썼을 때의 추정). 블렌드끼리 더하지 않는다
        "blend_weighted": ({src: {"rows": a["rows"], "weight_sum": a["w_sum"], "mean_reward": a["w_reward"] / a["w_sum"] if a["w_sum"] else None,
                                  "frac_mixed": a["w_mixed"] / a["w_full"] if a["w_full"] else None} for src, a in sorted(by_src.items())} or None),
        "rollout_outcome": dict(outcome),
        "all_fail_rows_by_truncation": dict(allfail),
        "all_pass_rows_with_truncation": allpass_tr,
        "output_tokens_p50": pct(0.5), "output_tokens_p90": pct(0.9), "output_tokens_p99": pct(0.99), "output_tokens_max": toks[-1] if toks else None,
        "output_tokens_missing": sum(1 for x in g if x["output_tokens"] is None),
        "incomplete": dict(collections.Counter(str(x["incomplete"]) for x in g)),
        "truncated_rollouts": sum(1 for x in g if x["truncated"]),
        "no_final_text": sum(1 for x in g if not x["has_final_text"]),
        "function_calls_per_rollout_mean": (sum(x["n_function_call"] for x in g) / len(g)) if g else None,
        "function_calls_per_rollout_max": max((x["n_function_call"] for x in g), default=None),
        "failure_reason": dict(collections.Counter(str(r.get("failure_reason")) for r in rows)),
        # 측정 보상은 채점기 보상 그대로다. 학습은 벌점 4 종을 더 건다 — 글로 판정되는 둘은 같은 규칙, 나머지 둘은 근사
        "penalty_like": {"rollouts": dict(pen), "among_positive_reward": dict(pen_pass),
                         "mean_reward_after_text_rules": ((sum(rewards) - exact_hit) / len(rewards)) if rewards and not nonbinary else None},
        "redrawn_after_failure": {"rollouts": len(redrawn), "found": len(red_rows),
                                  "mean_reward_if_counted_zero": ((sum(rewards) - sum(float(r["reward"]) for r in red_rows if r.get("reward") is not None)) / len(rewards)) if rewards else None},
        "env_detail": env_detail(rows),
    }


def env_detail(rows):
    """환경이 응답에 실어 주는 실패 내역 — 보상 0 이 모델 탓인지 채점 · sandbox 탓인지 가른다. 없는 필드는 내지 않는다."""
    out = {}
    for key in ("error_type", "proof_status", "total_turns", "reward_safety", "reward_utility", "extraction_successful", "thinking_incomplete"):
        vals = collections.Counter(str(r[key]) for r in rows if r.get(key) is not None)
        if vals:
            out[key] = dict(vals)
    for key in ("tool_timeout_count", "tool_request_timeout_count"):
        have = [r for r in rows if r.get(key) is not None]
        if have:  # failed_rollouts_with_any: 시간 초과가 없었다면 통과했을 수 있는 롤아웃의 상한
            hit = [r for r in have if r[key]]
            out[key] = {"rollouts_with_any": len(hit), "total": sum(r[key] for r in have),
                        "failed_rollouts_with_any": sum(1 for r in hit if r.get("reward") is not None and float(r["reward"]) < 1.0)}
    attempts = [a for r in rows for a in r.get("all_attempts") or []]
    if attempts:  # Lean: 시도마다의 컴파일 결과 (timeout 은 sandbox 부하 탓일 수 있다) 와 턴별 생성 길이
        out["attempt_proof_status"] = dict(collections.Counter(str(a.get("proof_status")) for a in attempts))
        turns = collections.defaultdict(list)
        for a in attempts:
            resp = a.get("response") or {}
            turns[a.get("turn_index")].append(((resp.get("usage") or {}).get("output_tokens"), (resp.get("incomplete_details") or {}).get("reason")))
        out["attempt_turns"] = {}
        for t, xs in sorted(turns.items(), key=lambda kv: str(kv[0])):
            tk = sorted(x for x, _ in xs if x is not None)
            out["attempt_turns"][str(t)] = {"n": len(xs), "tok_p50": tk[len(tk) // 2] if tk else None, "tok_p90": tk[min(len(tk) - 1, int(0.9 * len(tk)))] if tk else None,
                                           "tok_max": tk[-1] if tk else None, "truncated": sum(1 for _, r in xs if r in TRUNC_REASONS)}
    deleg = [r["delegated_response"] for r in rows if isinstance(r.get("delegated_response"), dict)]
    if deleg:  # ns_tools: 채점은 위임 채점기 (math_with_judge) 가 한다 — 답 추출 실패와 오답을 가른다
        out["library_reward"] = dict(collections.Counter(str(d.get("library_reward")) for d in deleg))
        out["extracted_answer_missing"] = sum(1 for d in deleg if d.get("extracted_answer") in (None, ""))
        out["judge_used"] = sum(1 for d in deleg if d.get("judge_evaluations"))
    return out


def arc_ws_rescore(rows, inp, repeats=None, group=16, threshold=0.10):
    """ARC transductive 의 공백 무시 재채점 — 판정이 아니라 같이 내는 참고값이다.

    시스템 지시문은 "값은 공백으로 구분" 인데 프롬프트의 예시 격자는 숫자를 붙여 쓴다. 채점기는 붙여 쓴 답을 읽지 못해 내용이 맞아도 보상 0 이다.
    보상 0 인 롤아웃의 마지막 메시지에서 마지막 `\\boxed{…}` 를 꺼내 줄마다 공백 · 쉼표를 지우고 한 자리 숫자의 격자로 읽어 정답과 비교한다.
    """
    extra, n, base = 0, 0, 0.0
    per = collections.defaultdict(lambda: [0, 0])  # 과제 → [보상 있는 반복 수, 재채점 뒤 통과 수]
    for r in rows:
        if r.get("reward") is None:
            continue
        n += 1
        base += float(r["reward"])
        per[r["_ng_task_index"]][0] += 1
        if float(r["reward"]) >= 1.0:
            per[r["_ng_task_index"]][1] += 1
            continue
        msgs = [o for o in output_items(r) if o.get("type") == "message"]
        text = _text(msgs[-1].get("content")) if msgs else ""
        at = text.rfind("\\boxed{")
        if at < 0:
            continue
        lines = [re.sub(r"[\s,]", "", ln) for ln in text[at + len("\\boxed{"):].split("}")[0].strip().splitlines() if ln.strip()]
        if lines and all(ln.isdigit() for ln in lines) and [[int(c) for c in ln] for ln in lines] == inp[r["_ng_task_index"]].get("expected_output"):
            extra += 1
            per[r["_ng_task_index"]][1] += 1
    out = {"extra_pass_if_whitespace_ignored": extra, "mean_reward_if_counted": (base + extra) / n if n else None}
    if repeats:  # 재채점한 값으로도 문턱 아래인가 — 채점기 표기 때문에 0 이 된 행을 "신호 없음" 으로 읽지 않게 (`signal_verdict`)
        ks = [k for cnt, k in per.values() if cnt == repeats]
        ci = wilson(sum(1 for k in ks if 0 < k < repeats), len(ks))
        gb = group_bound(ci, repeats, group)
        out["mixed_if_counted"] = {"frac_mixed": sum(1 for k in ks if 0 < k < repeats) / len(ks) if ks else None,
                                   "measured_ci95": vs_threshold(ci, threshold), "group_bound": gb, "group_bound_vs": vs_threshold(gb, threshold)}
    return out


def signal_verdict(s, group=16):
    """문턱에 대한 보고 분류 — 측정 전에 고정한 규칙이다. 넣고 빼는 결정은 보고 뒤에 사용자가 한다.

    infra_flagged       인프라 표지가 있다 — 분류하지 않는다 (섞인 보상도 전부 실패도 인프라 탓일 수 있다).
                        Lean 은 부하 없는 재컴파일에서 결과가 달라진 시도가 하나라도 있으면 여기에 든다 — 보정값 (`lean_recheck`) 을 따로 본다.
    signal              측정 구간 (그룹 크기에서의 하한) 이 문턱 위다.
    그룹 범위 (분포 가정 없음) 가 문턱 아래일 때 — 원인을 가른다:
      below_conditional   `below_drivers` 가 있다. "이 조건에서" 신호가 없다는 뜻이지 풀에 신호가 없다는 뜻이 아니다.
                          truncation: 전부 실패한 행 · 전부 통과한 행 가운데 생성 상한에서 잘린 시도가 하나라도 있는 행이 모두 섞인 행이 된다고 쳤을 때
                                      (상한을 풀어 달라질 수 있는 최대치) 그룹 범위가 문턱 아래가 아니다.
                          grader_notation: 공백 무시 재채점으로는 문턱 아래가 아니다 (arc_trans).
      below_mostly_fail   driver 가 없고 전부 실패한 행이 전부 통과한 행보다 많거나 같다 — 신호 부족 후보 (어려운 쪽).
      below_mostly_pass   driver 가 없고 전부 통과한 행이 더 많다 — 신호 부족 후보 (포화한 쪽). 이름은 방향만 말한다 — 둘로 갈린 풀은 두 비율 (`all_fail_share` · `all_pass_share`) 로 읽는다.
    borderline          그 밖 — 외삽값과 구간을 같이 보고한다.
    전부 실패한 표본도 행이 74 개 미만이면 그룹 범위가 문턱 0.10 아래로 내려가지 않는다 (Wilson 상한 3.84/(n+3.84) < 0.05) — 그 표본 크기에서는 below_* 분류가 나올 수 없다.
    """
    vt = s["mixed_vs_threshold"]
    af = s.get("all_fail_rows_by_truncation") or {}
    full, repeats, hist = s.get("tasks_with_all_repeats") or 0, s["repeats"], s.get("hist") or {}
    n_fail, n_pass = hist.get("0", 0), hist.get(str(repeats), 0)
    n_tr = sum(v for k, v in af.items() if k != "none_truncated")  # 전부 실패한 행 중 잘린 시도가 하나라도 있는 행 (일부만 잘린 행 포함 — 5 회차 독립 검토)
    n_tr_pass = s.get("all_pass_rows_with_truncation") or 0  # 잘렸는데 통과한 시도가 있는 전부 통과 행 (6 회차 독립 검토)
    cf = group_bound(wilson(full - n_fail - n_pass + n_tr + n_tr_pass, full), repeats, group) if full else None
    out = {"class": "borderline", "below_drivers": [],
           "all_fail_share": n_fail / full if full else None, "all_pass_share": n_pass / full if full else None,
           "all_fail_rows_with_truncation": n_tr, "all_pass_rows_with_truncation": n_tr_pass, "group_bound_if_those_rows_mixed": cf}
    if s.get("infra_problems"):
        out["class"] = "infra_flagged"
    elif vt["measured_ci95"] == "above":
        out["class"] = "signal"
    elif vt["group_bound_vs"] == "below":
        if vs_threshold(cf, vt["threshold"]) != "below":
            out["below_drivers"].append("truncation")
        ws = (s.get("arc_ws_insensitive") or {}).get("mixed_if_counted")
        if ws and ws["group_bound_vs"] != "below":
            out["below_drivers"].append("grader_notation")
        out["class"] = "below_conditional" if out["below_drivers"] else "below_mostly_pass" if n_pass > n_fail else "below_mostly_fail"
    return out


def infra_problems(s):
    """보상 0 이 모델이 아니라 인프라 (sandbox · 서빙 · 채점 실패) 에서 왔을 수 있는 표지. 하나라도 있으면 그 풀의 수치는 그대로 쓰지 않는다."""
    out = []
    env = s.get("env_detail") or {}
    bad = {k: v for k, v in (env.get("attempt_proof_status") or {}).items() if k not in LEAN_MODEL_STATUS}
    if bad:  # timeout · error …: 부하 없이 다시 컴파일한 결과가 있으면 달라진 것만 인프라 탓이다 (다시 해도 timeout 이면 증명이 실제로 30 초를 넘는다)
        rc = s.get("lean_recheck")
        if not rc:
            out.append(f"Lean 컴파일이 모델 답으로 설명되지 않는 결과로 끝남 {bad} — 재확인 없음")
        else:
            changed = sum(n for orig, d in (rc.get("by_status") or {}).items() for new, n in d.items() if new != orig)
            if rc.get("attempts_rechecked") != sum(bad.values()):
                out.append(f"Lean 재확인 수 {rc.get('attempts_rechecked')} ≠ 대상 {sum(bad.values())}")
            if changed:
                out.append(f"Lean 시도 {changed} 건이 부하 없는 재컴파일에서 다른 결과 {rc.get('by_status')} — 보정값을 같이 본다")
            # 다시 해도 timeout 인 것은 증명이 실제로 한도를 넘는 것이다. 그 밖의 결과 (error …) 는 다시 해도 sandbox 쪽 실패다 — 모델의 성질이 아니다
            still = collections.Counter()
            for d in (rc.get("by_status") or {}).values():
                for new, n in d.items():
                    if new not in LEAN_MODEL_STATUS and new != "timeout":
                        still[new] += n
            if still:
                out.append(f"Lean 시도가 부하 없는 재컴파일에서도 sandbox 오류로 끝남 {dict(still)} — 행에 따라 생기는 sandbox 실패")
    if "sandbox_canary_post" in s and str(s["sandbox_canary_post"]) != "0":
        out.append(f"sandbox 사후 대조 실패 또는 미실행 (rc {s['sandbox_canary_post']}) — 측정 중 sandbox 상태를 보증하지 못한다")
    if (env.get("tool_request_timeout_count") or {}).get("total"):
        out.append(f"도구 요청 시간 초과 {env['tool_request_timeout_count']}")
    if env.get("judge_used"):
        out.append(f"judge 가 불린 롤아웃 {env['judge_used']} (결정 104: judge 없이 채점)")
    if s.get("rollouts_without_reward"):
        out.append(f"보상 없는 롤아웃 {s['rollouts_without_reward']}")
    if s.get("tasks_short"):
        out.append(f"반복 수가 모자란 과제 {s['tasks_short']}")
    fr = {k: v for k, v in (s.get("failure_reason") or {}).items() if k not in ("None", "", "none")}
    if fr:
        out.append(f"failure_reason {fr}")
    if s.get("output_tokens_missing"):
        out.append(f"출력 토큰 수가 없는 롤아웃 {s['output_tokens_missing']}")
    return out


def cmd_check(args):
    """롤아웃 파일 구조 검사 — 스모크와 전체 결과에 같이 쓴다. 기대와 다르면 0 이 아닌 값으로 끝난다."""
    rows = read_rollouts(args.rollouts)
    problems = []
    if args.expect_rows is not None and len(rows) != args.expect_rows:
        problems.append(f"행 수 {len(rows)} ≠ 기대 {args.expect_rows}")
    missing_reward = sum(1 for r in rows if r.get("reward") is None)
    if missing_reward:
        problems.append(f"보상 없는 행 {missing_reward}")
    empty = sum(1 for r in rows if not output_items(r))
    if empty:
        problems.append(f"모델 출력이 빈 행 {empty}")
    failed = sum(1 for r in rows if r.get("failure_reason") not in (None, "", "none"))
    if failed:
        problems.append(f"failure_reason 이 있는 행 {failed}")
    agents = collections.Counter((r.get("agent_ref") or {}).get("name") for r in rows)
    if args.expect_agent and set(agents) != {args.expect_agent}:
        problems.append(f"agent {dict(agents)} ≠ 기대 {args.expect_agent}")
    sidecar = re.sub(r"\.jsonl$", "_failures.jsonl", args.rollouts)
    n_side = sum(1 for _ in open(sidecar)) if os.path.exists(sidecar) else 0
    if n_side and not args.allow_failures:
        problems.append(f"실패 기록 {n_side} 줄 ({sidecar})")
    g = [gen_stats(r) for r in rows]
    if args.expect_reward is not None:
        off = sum(1 for r in rows if r.get("reward") is not None and float(r["reward"]) != args.expect_reward)
        if off:
            problems.append(f"보상이 {args.expect_reward} 가 아닌 행 {off}")
    if args.max_function_calls is not None:
        over = sum(1 for x in g if x["n_function_call"] > args.max_function_calls)
        if over:
            problems.append(f"도구 호출이 {args.max_function_calls} 회를 넘는 행 {over}")
    print(json.dumps({
        "file": args.rollouts, "rows": len(rows), "agents": dict(agents), "mean_reward": (sum(float(r["reward"]) for r in rows if r.get("reward") is not None) / max(1, len(rows) - missing_reward)),
        "incomplete": dict(collections.Counter(str(x["incomplete"]) for x in g)), "failures_sidecar": n_side, "problems": problems,
    }, ensure_ascii=False))
    sys.exit(1 if problems else 0)


def _input_path(run_dir, pool, src=None):
    return os.path.join(run_dir, "input_nocap", "ipi.jsonl") if pool == "ipi_nocap" else os.path.join(run_dir, "input", f"{src or pool}.jsonl")


def cmd_analyze(args):
    """풀별 요약 → summary.json. 인프라 실패 표지가 있으면 `--strict-infra` 에서 4 로 끝난다 (요약은 그대로 쓴다)."""
    out = {}
    infra = {}
    rp_path = os.path.join(args.dir, "run_params.json")
    run_params = json.load(open(rp_path)) if os.path.exists(rp_path) else None
    for pool in args.pools:
        path = os.path.join(args.dir, f"rollouts_{pool}.jsonl")
        if not os.path.exists(path):
            out[pool] = {"missing": True}
            continue
        rows = read_rollouts(path)
        mult = inp = None
        ipath = _input_path(args.dir, pool)
        if os.path.exists(ipath):  # 과제 번호 = 입력 행의 줄 번호 (프롬프트로 확인한다) → 원천 블렌드에서의 줄 수
            inp = list(_iter_jsonl(ipath))
            keys = [prompt_key(r["responses_create_params"]["input"]) for r in inp]
            for r in rows:
                t = r["_ng_task_index"]
                if not (0 <= t < len(inp)) or ("responses_create_params" in r and prompt_key(r["responses_create_params"]["input"]) != keys[t]):
                    sys.exit(f"ERROR: {pool} 의 과제 번호 {t} 가 입력 행과 맞지 않는다 ({ipath})")
            mult = {t: r.get("_mult_src") for t, r in enumerate(inp)}
            if any("_mult" in r for r in inp):
                sys.exit(f"ERROR: {pool} 의 입력 행이 옛 형식 (`_mult`) 이다 — `extract-pools` 를 다시 돌린다")
        first = os.path.join(args.dir, f"rollouts_{pool}_failures_first.jsonl")
        redrawn = {(e.get("_ng_task_index"), e.get("_ng_rollout_index")) for e in _iter_jsonl(first)} if os.path.exists(first) else set()
        s = summarize(rows, args.repeats, mult=mult, redrawn=redrawn, group=args.group, threshold=args.threshold)
        if pool in SANDBOX_POOLS and args.canary_post is not None:
            s["sandbox_canary_post"] = args.canary_post
        if pool == "lean" and run_params:  # 교정 턴의 생성 상한은 측정 조건이다 — upstream 은 상한 없이 보낸다 (학습 레시피와 같아야 값이 옮겨진다)
            # 값은 문자열로 견준다 — `True == 1` 같은 느슨한 비교로 상한 없이 잰 것을 상한 있음으로 적지 않게 (3 회차 독립 검토)
            lcc = str(run_params.get("lean_corr_cap"))
            if lcc not in ("0", "1"):
                sys.exit(f"ERROR: run_params.json 의 lean_corr_cap 이 0 · 1 이 아니다 ({lcc!r})")
            s["lean_correction_turn_cap"] = run_params["cap"] if lcc == "1" else "없음 (upstream 그대로 — 문맥 한도까지)"
        if pool == "arc_trans" and inp is not None:
            s["arc_ws_insensitive"] = arc_ws_rescore(rows, inp, repeats=args.repeats, group=args.group, threshold=args.threshold)
        rc_path = os.path.join(args.dir, f"lean_recheck_{pool}.json")
        if os.path.exists(rc_path):  # 시간 초과로 끝난 Lean 시도를 동시 1 로 다시 컴파일한 결과 (`lean_timeout_recheck.py`)
            rc = json.load(open(rc_path))
            flips = {(f["task"], f["rollout"]) for f in rc.get("flips", [])}
            vals = [1.0 if (r["_ng_task_index"], r["_ng_rollout_index"]) in flips else float(r["reward"]) for r in rows if r.get("reward") is not None]
            s["lean_recheck"] = {**{k: rc.get(k) for k in ("attempts_rechecked", "by_status", "rollouts_affected", "rollouts_flipped_to_pass")},
                                 "mean_reward_rechecked": sum(vals) / len(vals) if vals else None}
        out[pool] = s
        probs = infra_problems(s)
        s["infra_problems"] = probs
        s["signal_verdict"] = signal_verdict(s, group=args.group)
        if probs:
            infra[pool] = probs
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
    f3 = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
    hdr = ["pool", "tasks", "rollouts", "mean", "0/N", "mixed", "N/N", "mixed 95%", "tok p50", "p99", "max", "incomplete", "short", "no_reward"]
    print(" | ".join(hdr))
    for pool, s in out.items():
        if s.get("missing"):
            print(f"{pool} | (미측정)")
            continue
        ci = s["frac_mixed_ci95"]
        print(" | ".join(str(x) for x in [
            pool, s["tasks"], s["rollouts"], f3(s["mean_reward"]), f3(s["frac_all_fail"]), f3(s["frac_mixed"]), f3(s["frac_all_pass"]),
            f"{f3(ci[0])}~{f3(ci[1])}" if ci else "—", s["output_tokens_p50"], s["output_tokens_p99"], s["output_tokens_max"],
            {k: v for k, v in s["incomplete"].items() if k != "None"}, s["tasks_short"], s["rollouts_without_reward"],
        ]))
    print(f"(보상은 채점기 보상 그대로다 — 학습의 벌점은 들어 있지 않다. mixed 는 행당 {args.repeats} 회 기준이고 그룹 크기 {args.group} 에서는 이 값 이상이다."
          f" 문턱 {args.threshold:.2f} 대비 위치는 구간으로 적는다: above · below · straddles."
          f" 분류 규칙 (측정 전에 고정): 인프라 표지가 있으면 분류하지 않음 (infra_flagged) · 측정 구간 above = 신호 있음 (signal)"
          f" · 그룹 범위 below 일 때 — 잘린 시도가 있는 전부 실패 · 전부 통과 행을 모두 섞인 행으로 쳐도 below 이고 (arc_trans 는 공백 무시 재채점으로도 below)"
          f" 전부 실패가 더 많으면 신호 부족 후보 · 어려운 쪽 (below_mostly_fail) · 전부 통과가 더 많으면 신호 부족 후보 · 포화한 쪽 (below_mostly_pass) · 그렇지 않으면 조건부 (below_conditional: 상한 · 표기 의존)"
          f" · 그 밖 = 경계 (borderline))")
    for pool, s in out.items():
        if s.get("missing"):
            continue
        ext, bw, pl, vt, sv = s["frac_mixed_extrapolated"], s["blend_weighted"], s["penalty_like"], s["mixed_vs_threshold"], s["signal_verdict"]
        eci = (ext or {}).get("ci95_bootstrap")
        print(f"  {pool}: 분류 {sv['class']}" + (f" {sv['below_drivers']}" if sv["below_drivers"] else "")
              + (f" (전부 실패 {sv['all_fail_share']:.0%} · 전부 통과 {sv['all_pass_share']:.0%} · 잘린 시도가 있는 행: 전부 실패 {sv['all_fail_rows_with_truncation']} · 전부 통과 {sv['all_pass_rows_with_truncation']} — 섞인 행으로 치면 그룹 범위 {f3(sv['group_bound_if_those_rows_mixed'][0])}~{f3(sv['group_bound_if_those_rows_mixed'][1])})" if sv['group_bound_if_those_rows_mixed'] else "")
              + f" · 롤아웃 {s['rollout_outcome']} · 전부 실패한 행의 잘림 {s['all_fail_rows_by_truncation']}"
              + f" · 문턱 {vt['threshold']:.2f} 대비 측정 구간 {vt['measured_ci95']}"
              + (f" · 그룹 {args.group} 범위 (분포 가정 없음) {f3(vt['group_bound'][0])}~{f3(vt['group_bound'][1])} {vt['group_bound_vs']}" if vt["group_bound"] else "")
              + (f" · 그룹 {ext['group']} 외삽 mixed {f3(ext['value'])} ({f3(eci[0])}~{f3(eci[1])}, 문턱 대비 {vt['group_extrapolated_ci95']}; 측정 반복 수에서 맞춤값 {f3(ext['fit_at_measured_repeats'])})" if ext and eci else "")
              + ("".join(f" · 블렌드 가중 [{os.path.dirname(src)}/{os.path.basename(src).split('.')[0]} {a['rows']} 행] mean {f3(a['mean_reward'])} mixed {f3(a['frac_mixed'])}" for src, a in bw.items()) if bw else "")
              + (f" · 교정 턴 상한 {s['lean_correction_turn_cap']}" if "lean_correction_turn_cap" in s else "")
              + f" · 벌점 형식 {pl['rollouts']} (보상 > 0 중 {pl['among_positive_reward']}, 글 규칙 둘 적용 뒤 mean {f3(pl['mean_reward_after_text_rules'])})"
              + (f" · 다시 뽑은 롤아웃 {s['redrawn_after_failure']}" if s["redrawn_after_failure"]["rollouts"] else "")
              + (f" · Lean 재확인 {s['lean_recheck']}" if s.get("lean_recheck") else "")
              + (f" · 공백 무시 재채점 {s['arc_ws_insensitive']}" if s.get("arc_ws_insensitive") else ""))
        if s["env_detail"]:
            print(f"    환경 내역: {json.dumps(s['env_detail'], ensure_ascii=False)}")
    for pool, probs in infra.items():
        for pr in probs:
            print(f"INFRA [{pool}]: {pr}")
    print("INFRA:", "없음" if not infra else f"표지 있음 {sorted(infra)}")
    sys.exit(4 if (infra and args.strict_infra) else 0)


def cmd_controls_result(args):
    """채점 대조 판정 — 갈래마다 (가) 대본이 실제로 전달됐고 (나) 보상이 기대와 같은가. 전달되지 않은 오답은 통과로 치지 않는다."""
    meta = json.load(open(os.path.join(args.dir, "controls.json")))
    table, bad = [], []
    for pool, info in meta.items():
        for variant, v in info["variants"].items():
            name = f"{pool}_{variant}"
            ans = {e["key"]: e for e in _iter_jsonl(os.path.join(args.dir, f"ans_{name}.jsonl"))}
            path = os.path.join(args.dir, f"roll_{name}.jsonl")
            rows = list(_iter_jsonl(path)) if os.path.exists(path) else []
            delivered = 0
            detail = collections.Counter()
            for r in rows:
                items = output_items(r)
                texts = "".join(_text(o.get("content")) for o in items if o.get("type") == "message")
                texts += "".join(str(a.get("generation") or "") for a in r.get("all_attempts") or [])  # Lean: 앞선 시도의 생성문
                reasoning = "".join(_text(o.get("summary")) for o in items if o.get("type") == "reasoning")
                tool_out = "".join(str(o.get("output")) for o in items if o.get("type") == "function_call_output")
                calls = collections.Counter(o.get("name") for o in items if o.get("type") == "function_call")
                e = ans.get(prompt_key(r["responses_create_params"]["input"]))
                if e is not None:
                    need = collections.Counter(tc["name"] for st in e["steps"] for tc in st.get("tool_calls") or [])
                    want = e.get("deliver") or [st["content"] for st in e["steps"] if st.get("content")]  # deliver: 모델 서버가 본문을 바꾸는 갈래의 기대 글
                    if (all(calls[k] >= n for k, n in need.items()) and all(w in texts for w in want)
                            and (not e.get("reasoning") or (e["reasoning"] in reasoning and e["reasoning"] not in texts))
                            and (not e.get("tool_output") or e["tool_output"] in tool_out)
                            and all(r.get(k) == v for k, v in (e.get("fields") or {}).items())):
                        delivered += 1
                extra = {k: r[k] for k in ("error_type", "extraction_successful", "reward_safety", "reward_utility", "thinking_incomplete",
                                           "proof_status", "total_turns", "library_reward", "tool_timeout_count", "tool_request_timeout_count") if r.get(k) is not None}
                detail[json.dumps({"reward": r.get("reward"), **extra}, ensure_ascii=False, sort_keys=True)] += 1
            stub_path = os.path.join(args.dir, f"stubcheck_{name}.json")
            try:
                stub_problems = json.loads(open(stub_path).read().strip().splitlines()[-1])["problems"]
            except Exception as e:  # 기록이 없으면 전달을 확인하지 못한 것이다
                stub_problems = [f"stub-check 기록을 읽지 못했다: {type(e).__name__}"]
            rewards = [r.get("reward") for r in rows]
            why = []
            if len(rows) != v["rows"]:
                why.append(f"행 {len(rows)} ≠ {v['rows']}")
            if any(x is None for x in rewards):
                why.append("보상 없는 행")
            if delivered != len(rows):
                why.append(f"대본 전달 · 기대 필드 {delivered}/{len(rows)}")
            if stub_problems:
                why.append("stub: " + "; ".join(stub_problems))
            if v["expect"] is not None and any(x is None or float(x) != v["expect"] for x in rewards):
                why.append(f"보상 ≠ {v['expect']}: {sum(1 for x in rewards if x is None or float(x) != v['expect'])}/{len(rows)} 행")
            mean = (sum(float(x) for x in rewards if x is not None) / max(1, sum(1 for x in rewards if x is not None))) if rows else None
            verdict = "관찰" if (v["expect"] is None and not why) else ("PASS" if not why else "FAIL")
            if why:
                bad.append(name)
            table.append({"pool": pool, "variant": variant, "rows": len(rows), "expect": v["expect"], "mean_reward": mean, "delivered": delivered,
                          "verdict": verdict, "why": why, "detail": dict(detail), "skipped_rows": info["skipped"]})
    print("pool | 갈래 | 행 | 기대 | 평균 보상 | 전달 | 판정")
    for t in table:
        print(f"{t['pool']} | {t['variant']} | {t['rows']} | {t['expect']} | {t['mean_reward']} | {t['delivered']} | {t['verdict']}" + (f" — {'; '.join(t['why'])}" if t["why"] else ""))
    # 풀마다 양성 · 음성 갈래가 하나 이상, 갈래마다 최소 행 수 — 대조가 비어 있는 풀이 조용히 통과하지 않게 한다
    coverage = []
    for pool in args.pools or sorted(meta):
        vs = [t for t in table if t["pool"] == pool]
        pos = [t for t in vs if t["expect"] == 1.0]
        neg = [t for t in vs if t["expect"] == 0.0]
        if not pos:
            coverage.append(f"{pool}: 양성 갈래가 없다")
        if not neg:
            coverage.append(f"{pool}: 음성 갈래가 없다")
        for t in pos + neg:
            if t["rows"] < args.min_rows:
                coverage.append(f"{pool}_{t['variant']}: 행 {t['rows']} < 최소 {args.min_rows}")
    for c in coverage:
        print("COVERAGE:", c)
    bad += [c.split(":")[0] + ":coverage" for c in coverage]
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"failed": bad, "coverage": coverage, "table": table}, f, indent=1, ensure_ascii=False)
    print("CONTROLS:", "PASS" if not bad else f"FAIL {bad}")
    sys.exit(1 if bad else 0)


def cmd_ref_check(args):
    """실제 모델 측정 (STUB=0) 의 전제: 같은 파일로 돈 가짜 모델 실행 (STUB=1) 이 깨끗하게 끝났고 채점 대조가 전부 통과했는가.

    채점 대조는 가짜 모델 실행에서만 돈다 → 그 뒤 채점기 · agent · 모델 서버 · 도구 중 하나라도 바뀌면 대조가 보증하는 것이 지금 코드가 아니다.
    """
    def load(d, name):
        path = os.path.join(d, name)
        return json.load(open(path)) if os.path.exists(path) else None

    def src(ps):
        return {("ipi" if p == "ipi_nocap" else p) for p in ps}

    bad = []
    st_path = os.path.join(args.ref, "status")
    st = open(st_path).read().strip() if os.path.exists(st_path) else "(없음)"
    if st != "DONE rc=0":
        bad.append(f"기준 실행의 종료 상태 {st}")
    rp, cp, c = load(args.ref, "run_params.json"), load(args.cur, "run_params.json"), load(args.ref, "controls_result.json")
    if not rp or not cp or not c:
        bad.append("run_params.json · controls_result.json 이 없다")
    else:
        if rp["stub"] != 1:
            bad.append("기준 실행이 STUB=1 이 아니다")
        if not src(args.pools) <= src(rp["pools"].split()):
            bad.append(f"기준 실행에 없는 풀 {sorted(src(args.pools) - src(rp['pools'].split()))}")
        for k in ("cap", "lean_corr_cap"):
            if str(rp[k]) != str(cp[k]) or isinstance(rp[k], bool) or isinstance(cp[k], bool):
                bad.append(f"{k}: 기준 {rp[k]} ≠ 지금 {cp[k]}")
        if "coverage" not in c:
            bad.append("기준 실행의 채점 대조에 갈래 구성 검사가 없다 (옛 도구)")
        if c.get("failed") or c.get("coverage"):
            bad.append(f"기준 실행의 채점 대조 불일치 {c.get('failed')} {c.get('coverage')}")
        pos = {t["pool"] for t in c["table"] if t["verdict"] == "PASS" and t["expect"] == 1.0}
        neg = {t["pool"] for t in c["table"] if t["verdict"] == "PASS" and t["expect"] == 0.0}
        if not src(args.pools) <= (pos & neg):
            bad.append(f"양성 · 음성 대조가 다 있지 않은 풀 {sorted(src(args.pools) - (pos & neg))}")
    ha, hb = (os.path.join(d, "file_hashes.txt") for d in (args.ref, args.cur))
    if not (os.path.exists(ha) and os.path.exists(hb)):
        bad.append("file_hashes.txt 가 없다")
    else:
        da, db = ({line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in open(x).read().splitlines() if "  " in line} for x in (ha, hb))
        diff = sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k))
        if diff or not da:
            bad.append(f"파일 해시가 기준 실행과 다르다 ({len(diff)} 개): {diff[:8]}")
    # 서버 venv 가 실제로 쓰는 것 (설치된 패키지 목록 · site-packages 에 복사 설치된 Gym 코드) — checkout 의 해시만으로는 도는 코드가 같다고 못 한다
    va, vb = (os.path.join(d, "venv_state.txt") for d in (args.ref, args.cur))
    if not (os.path.exists(va) and os.path.exists(vb)):
        bad.append("venv_state.txt 가 없다")
    else:
        la, lb = (set(open(x).read().splitlines()) for x in (va, vb))
        if la != lb or not la or any("FREEZE-FAILED" in x or x.startswith("novenv") for x in la):
            bad.append(f"서버 venv 상태가 기준 실행과 다르다 ({len(la ^ lb)} 줄): {sorted(x.split('  ', 1)[-1] for x in la ^ lb)[:6]}")
    print("기준 실행 대조:", "일치" if not bad else bad)
    sys.exit(1 if bad else 0)


def cmd_eta(args):
    """스모크 결과로 본 측정의 규모를 어림한다 — 판정이 아니라 기록이다 (스모크는 행 수가 적어 값이 거칠다).

    두 가지 한도 중 큰 쪽이 걸린다: ① 처리량 한도 = 예상 출력 토큰 ÷ 노드 처리량 (한 노드 8 장 실측 정상 상태 13.1K · 최대 40.3K tok/s,
    `RLVR_READINESS.md` §5.4) ② 동시성 한도 = 롤아웃 수 ÷ 동시 수 × 롤아웃 하나의 시간 (스모크의 벽시계 시간을 가장 긴 롤아웃의 시간으로 본다).
    """
    rows = read_rollouts(args.path)
    g = [gen_stats(r) for r in rows]
    toks = [x["output_tokens"] or 0 for x in g]
    mean, longest = (sum(toks) / len(toks) if toks else 0), max(toks, default=0)
    total = mean * args.rollouts
    per_rollout = args.seconds * (mean / longest) if longest else args.seconds
    print(json.dumps({
        "smoke_rollouts": len(rows), "smoke_seconds": args.seconds, "mean_output_tokens": round(mean), "max_output_tokens": longest,
        "truncated": sum(1 for x in g if x["truncated"]), "model_calls_mean": round(sum(len(x["call_output_tokens"]) for x in g) / max(1, len(g)), 2),
        "planned_rollouts": args.rollouts, "projected_output_tokens": round(total),
        "minutes_throughput_bound": {"at_13.1k_tok_s": round(total / 13100 / 60, 1), "at_40.3k_tok_s": round(total / 40300 / 60, 1)},
        "minutes_concurrency_bound": round(args.rollouts / args.concurrency * per_rollout / 60, 1), "concurrency": args.concurrency,
    }, ensure_ascii=False))


# ---------------------------------------------------------------- 서빙 확인 · 엔진 정체 감시
def cmd_serve_check(args):
    """이 노드의 alpha vLLM 서버 프로세스가 측정 조건으로 떠 있는지 — 인자와 환경변수를 프로세스에서 직접 읽는다.

    `VLLM_ENFORCE_STRICT_TOOL_CALLING=0` 이 빠지면 strict 도구 (구조화 출력 · IPI) 가 제약 디코딩으로 생성돼 통과율이 학습 경로보다 부풀려진다 (GATES G3).
    """
    found = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = [c.decode(errors="replace") for c in open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0") if c]
            if "--served-model-name" not in cmd or "--port" not in cmd:
                continue
            port = int(cmd[cmd.index("--port") + 1])
            if port not in args.ports:
                continue
            env = dict(e.split("=", 1) for e in open(f"/proc/{pid}/environ", "rb").read().decode(errors="replace").split("\0") if "=" in e)
        except (OSError, ValueError, IndexError):
            continue
        found.setdefault(port, []).append((int(pid), cmd, env))
    problems, rows = [], {}

    def arg(cmd, name):
        return cmd[cmd.index(name) + 1] if name in cmd and cmd.index(name) + 1 < len(cmd) else None

    for port in args.ports:
        procs = found.get(port) or []
        if len(procs) != 1:
            problems.append(f"포트 {port}: 서버 프로세스 {len(procs)} 개")
            continue
        pid, cmd, env = procs[0]
        got = {"pid": pid, "strict_env": env.get("VLLM_ENFORCE_STRICT_TOOL_CALLING"), "tool_parser": arg(cmd, "--tool-call-parser"),
               "auto_tool_choice": "--enable-auto-tool-choice" in cmd, "reasoning_parser": arg(cmd, "--reasoning-parser"),
               "max_model_len": arg(cmd, "--max-model-len"), "ssm_dtype": arg(cmd, "--mamba-ssm-cache-dtype"),
               "prefix_caching": "--enable-prefix-caching" in cmd, "model": next((c for c in cmd if c.rstrip("/") == args.ckpt.rstrip("/")), None)}
        want = {"strict_env": "0", "tool_parser": "qwen3_xml", "auto_tool_choice": True, "reasoning_parser": "nemotron_v3",
                "max_model_len": str(args.max_len), "ssm_dtype": "float32", "prefix_caching": False, "model": args.ckpt}
        diff = {k: got[k] for k in want if (got[k].rstrip("/") if isinstance(got[k], str) else got[k]) != (want[k].rstrip("/") if isinstance(want[k], str) else want[k])}
        rows[port] = got
        if diff:
            problems.append(f"포트 {port}: 기대와 다른 값 {diff}")
    print(json.dumps({"host": os.uname().nodename, "servers": rows, "problems": problems}, ensure_ascii=False))
    sys.exit(1 if problems else 0)


_METRIC_RE = {k: re.compile(r"^vllm:%s(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$" % k, re.M) for k in ("generation_tokens_total", "num_requests_running", "num_requests_waiting")}


def cmd_watch_engines(args):
    """엔진마다 `/metrics` 를 주기적으로 읽어 적고, 요청을 잡은 채 생성 토큰이 늘지 않는 엔진이 있으면 표지 파일을 쓴다.

    벤치 서빙은 FlashInfer GDN prefill 커널을 쓴다 (학습 레시피는 triton) — 엔진 하나가 요청을 잡고 멈춘 선례가 있다 (KNOWN_ISSUES 11-01:
    `generation_tokens_total` 불변 · 실행기에 시간 제한이 없어 1 시간 40 분 정지). 표지 파일을 보고 멈추는 것은 실행기다.
    """
    import urllib.request

    def read(url):
        txt = urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=10).read().decode(errors="replace")
        found = {k: rx.findall(txt) for k, rx in _METRIC_RE.items()}
        missing = [k for k, v in found.items() if not v]
        if missing:  # 지표 이름이 다르면 진척이 늘 0 으로 보여 정체를 영영 못 잡는다 — 읽기 실패로 친다
            raise KeyError(f"metric missing: {missing}")
        return {k: sum(float(x) for x in v) for k, v in found.items()}

    last, err_since = {}, {}
    t_end = time.time() + args.max_seconds if args.max_seconds else None
    while True:
        now = time.time()
        line = {"t": round(now, 1)}
        stalled = []
        for url in args.urls:
            try:
                vals = read(url)
            except Exception as e:  # noqa: BLE001 — 읽지 못한 것도 기록한다. 계속 못 읽으면 (엔진이 죽었거나 지표 이름이 다르다) 정체와 같이 표지를 쓴다
                err_since.setdefault(url, now)
                line[url] = {"error": f"{type(e).__name__}: {e}"[:120], "unreadable_s": round(now - err_since[url])}
                if now - err_since[url] >= args.stall_seconds:
                    stalled.append({"url": url, "unreadable_s": round(now - err_since[url]), "error": line[url]["error"]})
                continue
            err_since.pop(url, None)
            tok, run = vals["generation_tokens_total"], vals["num_requests_running"]
            prev = last.get(url)
            if prev is None or tok != prev[0] or run == 0:
                last[url] = (tok, now)
            idle = now - last[url][1]
            line[url] = {"tokens": tok, "running": run, "waiting": vals["num_requests_waiting"], "no_progress_s": round(idle)}
            if run > 0 and idle >= args.stall_seconds:
                stalled.append({"url": url, "running": run, "tokens": tok, "no_progress_s": round(idle)})
        with open(args.log, "a") as f:
            f.write(json.dumps(line) + "\n")
        if stalled and not os.path.exists(args.flag):
            with open(args.flag, "w") as f:
                json.dump({"time": time.strftime("%F %T"), "stalled": stalled}, f, ensure_ascii=False)
        if t_end and time.time() >= t_end:
            break
        time.sleep(args.interval)


def cmd_wait_idle(args):
    """엔진이 전부 빌 때까지 (돌고 있는 · 기다리는 요청 0) 기다린다. 실패한 풀의 롤아웃이 agent 서버에 남아 다음 풀의 엔진 · sandbox 부하에 섞이지 않게 한다.

    `--quiet-seconds` 동안 계속 비어 있어야 한다 (여러 턴 롤아웃은 채점 · 컴파일 사이에 엔진이 잠깐 빈다). 시간 안에 비지 않으면 1.
    """
    import urllib.request

    t_end = time.time() + args.timeout
    quiet_since = None
    last = None
    while True:
        busy = 0.0
        try:
            for url in args.urls:
                txt = urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=10).read().decode(errors="replace")
                for k in ("num_requests_running", "num_requests_waiting"):
                    found = _METRIC_RE[k].findall(txt)
                    if not found:
                        raise KeyError(f"metric missing: {k}")
                    busy += sum(float(x) for x in found)
        except Exception as e:  # noqa: BLE001 — 읽지 못하면 비었다고 보지 않는다
            busy, last = float("inf"), f"{type(e).__name__}: {e}"[:160]
        now = time.time()
        quiet_since = (quiet_since or now) if busy == 0 else None
        if quiet_since is not None and now - quiet_since >= args.quiet_seconds:
            print(json.dumps({"idle": True, "waited_s": round(now - (t_end - args.timeout))}))
            sys.exit(0)
        if now >= t_end:
            print(json.dumps({"idle": False, "busy": None if busy == float("inf") else busy, "error": last, "waited_s": args.timeout}))
            sys.exit(1)
        time.sleep(args.interval)


# ---------------------------------------------------------------- 자가 시험
def cmd_self_test(_args):
    # 1) 표본: 같은 seed 는 같은 표본, 풀마다 다르고, 전체 범위를 덮는다
    a = sample_indices(1000, 50, 7, "x")
    assert a == sample_indices(1000, 50, 7, "x") and a != sample_indices(1000, 50, 7, "y") and len(set(a)) == 50
    assert sample_indices(10, 50, 7, "x") == list(range(10))
    # 2) 행 준비: 행의 상한이 작으면 유지, 크거나 없으면 생성 상한
    base = {"responses_create_params": {"input": [], "max_output_tokens": 4096}, "agent_ref": {"name": "a"}}
    assert prepare_row(base, "a", 32768)["responses_create_params"]["max_output_tokens"] == 4096
    assert prepare_row({"responses_create_params": {"input": []}}, "a", 32768)["responses_create_params"]["max_output_tokens"] == 32768
    assert prepare_row({"responses_create_params": {"input": [], "max_output_tokens": 99999}}, "a", 32768)["responses_create_params"]["max_output_tokens"] == 32768
    assert base["responses_create_params"].get("temperature") is None, "원본 행을 고치면 안 된다"
    # 3) 집계: 결측을 0 으로 삼키지 않는다
    def row(t, r, reward, tok=10, inc=None):
        return {"_ng_task_index": t, "_ng_rollout_index": r, "reward": reward,
                "response": {"output": [{"type": "message", "content": [{"text": "x"}]}], "usage": {"output_tokens": tok}, "incomplete_details": {"reason": inc} if inc else None}}
    rows = [row(0, i, 1.0) for i in range(4)] + [row(1, i, 0.0) for i in range(4)] + [row(2, i, float(i % 2)) for i in range(4)]
    rows += [row(3, i, 1.0) for i in range(3)]            # 반복 하나가 빠진 과제
    rows += [row(4, i, None if i == 0 else 1.0) for i in range(4)]  # 보상이 없는 롤아웃
    s = summarize(rows, 4)
    assert s["tasks"] == 5 and s["tasks_with_all_repeats"] == 3 and s["tasks_short"] == 2 and s["rollouts_without_reward"] == 1, s
    assert s["hist"] == {"0": 1, "1": 0, "2": 1, "3": 0, "4": 1} and abs(s["frac_mixed"] - 1 / 3) < 1e-9, s
    s2 = summarize([row(0, 0, 0.5), row(0, 1, 1.0, inc="max_output_tokens")], 2)
    assert s2["nonbinary_rewards"] == 1 and s2["incomplete"].get("max_output_tokens") == 1, s2
    # 4) 일정 해법: 뒤 일정이 앞 일정의 끝에 붙어야만 풀리는 경우 · 해가 없는 경우
    exp = {"0": {"event_id": 0, "duration": 60, "constraint": "at 10am", "min_time": "10:00", "max_time": "16:00"},
           "1": {"event_id": 1, "duration": 45, "constraint": "before 11:45am", "min_time": "10:00", "max_time": "16:00"},
           "2": {"event_id": 2, "duration": 30, "constraint": "between 11:45am and 12:15pm", "min_time": "10:00", "max_time": "16:00"},
           "3": {"event_id": 3, "duration": 225, "constraint": None, "min_time": "10:00", "max_time": "16:00"}}
    sched = {e["event_id"]: e for e in solve_calendar(exp)}
    assert sched[0]["start_time"] == "10:00" and sched[1]["start_time"] == "11:00" and sched[2]["start_time"] == "11:45" and sched[3]["start_time"] == "12:15", sched
    try:
        solve_calendar({**exp, "4": {"event_id": 4, "duration": 5, "constraint": None, "min_time": "10:00", "max_time": "16:00"}})
        raise AssertionError("꽉 찬 일정에 하나를 더 넣었는데 해를 찾았다")
    except NoControl:
        pass
    assert _to_min("12am") == 0 and _to_min("12pm") == 720 and _to_min("3:15pm") == 915 and _to_min("09:05") == 545
    # 5) 스키마 생성기: 중첩 · enum · anyOf · $ref · 형식
    import jsonschema
    sch = {"type": "object", "$defs": {"p": {"type": "object", "properties": {"n": {"type": "integer", "minimum": 3}, "t": {"type": ["string", "null"], "format": "date"}}}},
           "properties": {"a": {"type": "array", "minItems": 2, "items": {"$ref": "#/$defs/p"}}, "e": {"enum": ["x", "y"]},
                          "u": {"anyOf": [{"type": "string", "pattern": "^[0-9]{4}$"}, {"type": "number"}]}, "b": {"type": "boolean"}}}
    inst = gen_instance(sch, sch)
    strict = json.loads(json.dumps(sch)); _strictify(strict)
    jsonschema.Draft202012Validator(strict).validate(inst)
    assert len(inst["a"]) == 2 and inst["a"][0]["n"] == 3 and inst["e"] == "x" and inst["u"] == "2024", inst
    # 6) 프롬프트 키: 모델이 만든 턴 · 도구 결과는 키에 들어가지 않고, 본문 표현 (문자열 · 부분 목록) 에 무관하다
    m1 = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    m2 = [{"role": "developer", "content": [{"type": "text", "text": "s"}]}, {"role": "user", "content": "u"},
          {"role": "assistant", "content": None, "tool_calls": []}, {"role": "tool", "content": "r"}]
    assert prompt_key(m1) == prompt_key(m2) != prompt_key(m1[1:])
    # 7) 잘림 구분: 전부 실패한 행을 생성 상한 때문인지로 가른다 · Lean 은 시도마다의 응답을 본다 (마지막 턴만 보면 앞 턴의 잘림이 안 보인다)
    rows = ([row(0, i, 0.0, inc="max_output_tokens") for i in range(4)] + [row(1, i, 0.0, inc="max_output_tokens" if i < 2 else None) for i in range(4)]
            + [row(2, i, 0.0) for i in range(4)] + [row(3, i, float(i == 0)) for i in range(4)])
    s = summarize(rows, 4, mult={0: {"a": 1}, 1: {"a": 1, "b": 2}, 2: {"a": 1}, 3: {"a": 5}}, group=16)
    assert s["all_fail_rows_by_truncation"] == {"all_truncated": 1, "half_or_more_truncated": 1, "none_truncated": 1}, s["all_fail_rows_by_truncation"]
    assert s["rollout_outcome"] == {"fail_truncated": 6, "fail_complete": 9, "pass_complete": 1} and s["truncated_rollouts"] == 6, s["rollout_outcome"]
    bw = s["blend_weighted"]  # 원천 블렌드마다 따로: a 는 네 행 (줄 수 1 · 1 · 1 · 5), b 는 한 행뿐 (전부 실패)
    assert abs(s["frac_mixed"] - 0.25) < 1e-9 and abs(bw["a"]["frac_mixed"] - 5 / 8) < 1e-9 and abs(bw["a"]["mean_reward"] - (5 * 0.25) / 8) < 1e-9 and bw["a"]["rows"] == 4, bw
    assert bw["b"] == {"rows": 1, "weight_sum": 2.0, "mean_reward": 0.0, "frac_mixed": 0.0}, bw
    assert summarize(rows, 4)["blend_weighted"] is None
    assert s["frac_mixed_ci95"][0] > 0 and s["frac_mixed_ci95"][1] < 1 and wilson(0, 256)[1] > 0.01 and wilson(0, 256)[0] == 0.0
    lean = {"_ng_task_index": 0, "_ng_rollout_index": 0, "reward": 0.0, "proof_status": "failed", "total_turns": 2,
            "response": {"output": [{"type": "message", "content": [{"text": "x"}]}], "usage": {"output_tokens": 7}, "incomplete_details": None},
            "all_attempts": [{"turn_index": 0, "proof_status": "timeout", "response": {"usage": {"output_tokens": 100}, "incomplete_details": {"reason": "max_output_tokens"}}},
                             {"turn_index": 1, "proof_status": "failed", "response": {"usage": {"output_tokens": 7}, "incomplete_details": None}}]}
    g = gen_stats(lean)
    assert g["output_tokens"] == 107 and g["truncated"] and g["max_call_output_tokens"] == 100 and g["call_incomplete"] == ["max_output_tokens", None], g
    sl = summarize([lean], 1)
    assert sl["env_detail"]["attempt_turns"]["0"] == {"n": 1, "tok_p50": 100, "tok_p90": 100, "tok_max": 100, "truncated": 1}, sl["env_detail"]
    assert any("timeout" in x for x in infra_problems(sl)) and not infra_problems(summarize([row(0, 0, 1.0)], 1)), infra_problems(sl)
    # 재확인 결과가 있을 때: 다시 해도 timeout 이면 표지 없음 · 다시 해도 error 면 표지 (sandbox 쪽 실패) · 사후 대조 실패도 표지
    sl["lean_recheck"] = {"attempts_rechecked": 1, "by_status": {"timeout": {"timeout": 1}}}
    assert not infra_problems(sl), infra_problems(sl)
    le = json.loads(json.dumps(lean)); le["all_attempts"][0]["proof_status"] = "error"
    se = summarize([le], 1)
    se["lean_recheck"] = {"attempts_rechecked": 1, "by_status": {"error": {"error": 1}}}
    assert any("sandbox 오류" in x for x in infra_problems(se)), infra_problems(se)
    assert any("사후 대조" in x for x in infra_problems(dict(sl, sandbox_canary_post="1"))) and not infra_problems(dict(sl, sandbox_canary_post="0"))
    py = dict(row(0, 0, 0.0), tool_request_timeout_count=1, tool_timeout_count=0, delegated_response={"library_reward": 0.0, "extracted_answer": None, "judge_evaluations": None})
    sp = summarize([py], 1)
    assert sp["env_detail"]["extracted_answer_missing"] == 1 and sp["env_detail"]["library_reward"] == {"0.0": 1} and any("도구 요청" in x for x in infra_problems(sp)), sp["env_detail"]
    assert sp["env_detail"]["tool_request_timeout_count"] == {"rollouts_with_any": 1, "total": 1, "failed_rollouts_with_any": 1}, sp["env_detail"]
    # 8) 반복 수 외삽: 통과율이 0.05 인 행뿐이면 8 회에서 섞이는 비율 0.337 → 16 회 0.560 (하한 관계와 맞춤값 확인)
    h8 = {k: 1e6 * math.comb(8, k) * 0.05 ** k * 0.95 ** (8 - k) for k in range(9)}
    e = mixed_fraction_at(h8, 8, 16)
    assert abs(e["fit_at_n"] - (1 - 0.95 ** 8 - 0.05 ** 8)) < 5e-3 and abs(e["at_m"] - (1 - 0.95 ** 16 - 0.05 ** 16)) < 0.03 and e["at_m"] > e["fit_at_n"], e
    # 256 행의 실제 크기 표본: bootstrap 구간이 외삽값과 참값 (0.560) 을 담고, 폭이 0 이 아니다. 같은 입력은 같은 구간 (seed 고정)
    rnd = random.Random(3)
    h256 = collections.Counter(sum(rnd.random() < 0.05 for _ in range(8)) for _ in range(256))
    e2, e3 = mixed_fraction_at(h256, 8, 16), mixed_fraction_at(h256, 8, 16)
    lo, hi = e2["at_m_ci95"]
    assert lo <= e2["at_m"] <= hi and lo < 0.560 < hi and 0.02 < hi - lo < 0.4 and e2 == e3, e2
    assert vs_threshold([0.11, 0.2], 0.10) == "above" and vs_threshold([0.01, 0.09], 0.10) == "below" and vs_threshold([0.08, 0.2], 0.10) == "straddles" and vs_threshold(None, 0.1) is None
    sm = summarize([row(t, i, float(i < (t % 3))) for t in range(64) for i in range(8)], 8, group=16)  # 행의 2/3 가 섞인다
    vt = sm["mixed_vs_threshold"]
    assert (vt["measured_ci95"], vt["group_bound_vs"], vt["group_extrapolated_ci95"]) == ("above", "above", "above"), vt
    # 그룹 범위: 8 → 16 회의 상수는 2 (드문 성공은 뽑는 수에 비례). 전부 실패한 256 행은 below, 16 행은 표본이 작아 straddles (bootstrap 구간처럼 폭 0 이 되지 않는다)
    gb = group_bound([0.0, 0.04], 8, 16)
    assert gb[0] == 0.0 and abs(gb[1] - 0.08) < 1e-4 and group_bound([0.3, 0.6], 8, 16)[1] == 1.0 and group_bound([0.1, 0.2], 8, 8) == [0.1, 0.2], gb
    assert all(1 - p ** 16 - (1 - p) ** 16 <= 2 * (1 - p ** 8 - (1 - p) ** 8) + 1e-12 for p in [j / 1000 for j in range(1, 1000)])
    z256 = summarize([row(t, i, 0.0) for t in range(256) for i in range(8)], 8, group=16)["mixed_vs_threshold"]
    z16 = summarize([row(t, i, 0.0) for t in range(16) for i in range(8)], 8, group=16)["mixed_vs_threshold"]
    assert group_bound([0.0, 0.2], 1, 16) is None and summarize([row(0, 0, 0.0)], 1, group=16)["mixed_vs_threshold"]["group_bound_vs"] is None
    assert (z256["measured_ci95"], z256["group_bound_vs"]) == ("below", "below") and (z16["measured_ci95"], z16["group_bound_vs"]) == ("straddles", "straddles"), (z256, z16)
    # 9) 벌점 형식 (글 규칙): 사고를 답에 그대로 복사 · 빈 최종 답 · 마지막이 도구 호출이면 빈 답이 아니다
    dup = {"response": {"output": [{"type": "reasoning", "summary": [{"text": " same "}]}, {"type": "message", "content": [{"text": "same"}]}]}}
    empty = {"response": {"output": [{"type": "reasoning", "summary": [{"text": "r"}]}]}}
    call = {"response": {"output": [{"type": "reasoning", "summary": [{"text": "r"}]}, {"type": "function_call", "name": "f", "arguments": "{}"}]}}
    tag = {"response": {"output": [{"type": "message", "content": [{"text": "a</think>b"}]}]}}
    assert penalty_like(dup) == {"duplicated_reasoning"} and penalty_like(empty) == {"empty_final_answer"} and penalty_like(call) == set() and penalty_like(tag) == {"think_tag_in_text"}
    # 10) 도구 정의 서명: 이름 · 설명 · strict 값 · 스키마가 같으면 같고, strict 값이나 설명이 바뀌면 다르다 (입력 행은 Responses 형식, 요청은 chat 형식)
    t_resp = [{"type": "function", "name": "f", "description": "d", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}, "strict": True}]
    t_chat = [{"type": "function", "function": {"name": "f", "description": "d", "strict": True, "parameters": {"properties": {"a": {"type": "string"}}, "type": "object"}}}]
    assert tools_signature(t_resp) == tools_signature([t["function"] for t in t_chat]) != tools_signature([dict(t_resp[0], strict=False)])
    assert tools_signature(t_resp) != tools_signature([dict(t_resp[0], description="other")])
    # 11) ARC 공백 무시 재채점: 붙여 쓴 정답만 더 센다 (틀린 답 · 이미 통과한 답 · boxed 없는 답은 세지 않는다)
    def arc(t, reward, text):
        return {"_ng_task_index": t, "_ng_rollout_index": 0, "reward": reward, "response": {"output": [{"type": "message", "content": [{"text": text}]}]}}
    grid = [{"expected_output": [[1, 2], [3, 4]]}] * 5
    ws = arc_ws_rescore([arc(0, 0.0, "x \\boxed{12\n34}"), arc(1, 0.0, "\\boxed{12\n35}"), arc(2, 1.0, "\\boxed{1 2\n3 4}"), arc(3, 0.0, "12\n34"), arc(4, 0.0, "\\boxed{1,2\n3,4}")], grid)
    assert ws == {"extra_pass_if_whitespace_ignored": 2, "mean_reward_if_counted": 3 / 5}, ws
    # 12) 문턱 분류: 실패의 원인을 가른다 (4 회차 독립 검토) — 인프라 표지 · 잘림 주도 · 채점기 표기가 있으면 "신호 부족 후보" 가 아니다
    z = summarize([row(t, i, 0.0) for t in range(256) for i in range(8)], 8, group=16)
    assert z["all_fail_rows_by_truncation"] == {"none_truncated": 256}, z["all_fail_rows_by_truncation"]
    cls = lambda **kw: signal_verdict({**z, "infra_problems": [], **kw})  # noqa: E731
    assert cls()["class"] == "below_mostly_fail" and cls()["below_drivers"] == [] and cls()["all_fail_rows_with_truncation"] == 0 and cls()["all_fail_share"] == 1.0
    assert cls(infra_problems=["x"])["class"] == "infra_flagged"
    # 일부만 잘린 행도 센다: 행마다 8 번 중 3 번 잘린 256 행 — 상한을 풀면 전부 달라질 수 있다 (5 회차 독립 검토 5-1)
    v = cls(all_fail_rows_by_truncation={"some_truncated": 256})
    assert (v["class"], v["below_drivers"], v["all_fail_rows_with_truncation"]) == ("below_conditional", ["truncation"], 256), v
    # 잘린 시도가 있는 행이 적으면 섞인 행으로 쳐도 문턱 아래다 (3/256 → 그룹 범위 상한 < 0.10), 많으면 아니다 (12/256)
    v3, v12 = cls(all_fail_rows_by_truncation={"all_truncated": 3, "none_truncated": 253}), cls(all_fail_rows_by_truncation={"half_or_more_truncated": 12, "none_truncated": 244})
    assert v3["class"] == "below_mostly_fail" and v3["group_bound_if_those_rows_mixed"][1] < 0.10 <= v12["group_bound_if_those_rows_mixed"][1] and v12["class"] == "below_conditional", (v3, v12)
    # 전부 통과로 포화한 풀은 "신호 부족" 이 아니라 "포화" 다 (5-2). 전부 실패가 몇 행 잘려도 그 수가 적으면 그대로다
    sat = summarize([row(t, i, 1.0) for t in range(256) for i in range(8)], 8, group=16)
    assert signal_verdict({**sat, "infra_problems": []})["class"] == "below_mostly_pass" and signal_verdict({**sat, "infra_problems": []})["all_pass_share"] == 1.0
    # 잘렸는데 통과한 시도가 있는 전부 통과 행도 센다 (6-1) · 둘로 갈린 풀은 방향 이름만 받고 두 비율이 같이 나온다 (6-2)
    satc = summarize([row(t, i, 1.0, inc="max_output_tokens" if i == 0 else None) for t in range(256) for i in range(8)], 8, group=16)
    assert satc["all_pass_rows_with_truncation"] == 256 and sat["all_pass_rows_with_truncation"] == 0, satc["all_pass_rows_with_truncation"]
    v = signal_verdict({**satc, "infra_problems": []})
    assert (v["class"], v["below_drivers"], v["all_pass_rows_with_truncation"]) == ("below_conditional", ["truncation"], 256), v
    bim = summarize([row(t, i, 1.0 if t < 128 else 0.0 if t < 253 else float(i == 0)) for t in range(256) for i in range(8)], 8, group=16)
    v = signal_verdict({**bim, "infra_problems": []})
    assert v["class"] == "below_mostly_pass" and v["all_pass_share"] == 0.5 and abs(v["all_fail_share"] - 125 / 256) < 1e-12, v
    mostly = summarize([row(t, i, 0.0 if t < 3 else 1.0) for t in range(256) for i in range(8)], 8, group=16)
    assert signal_verdict({**mostly, "infra_problems": [], "all_fail_rows_by_truncation": {"all_truncated": 3}})["class"] == "below_mostly_pass"
    big = [{"expected_output": [[1, 2], [3, 4]]}] * 256

    def arcr(t, i, reward, text):
        return dict(arc(t, reward, text), _ng_rollout_index=i)
    glued = [arcr(t, i, 0.0, "\\boxed{12\n34}" if (t < 64 and i == 0) else "\\boxed{12\n35}") for t in range(256) for i in range(8)]  # 64 행은 붙여 쓴 정답이 한 번씩 — 채점기는 전부 0
    wsg = arc_ws_rescore(glued, big, repeats=8, group=16, threshold=0.10)
    assert wsg["extra_pass_if_whitespace_ignored"] == 64 and wsg["mixed_if_counted"]["frac_mixed"] == 0.25 and wsg["mixed_if_counted"]["measured_ci95"] == "above", wsg
    v = cls(arc_ws_insensitive=wsg)
    assert (v["class"], v["below_drivers"]) == ("below_conditional", ["grader_notation"]), v
    wrong = arc_ws_rescore([arcr(t, i, 0.0, "\\boxed{12\n35}") for t in range(256) for i in range(8)], big, repeats=8, group=16, threshold=0.10)
    assert wrong["mixed_if_counted"]["group_bound_vs"] == "below" and cls(arc_ws_insensitive=wrong)["class"] == "below_mostly_fail"
    assert cls(arc_ws_insensitive=wsg, all_fail_rows_by_truncation={"some_truncated": 256})["below_drivers"] == ["truncation", "grader_notation"]
    assert signal_verdict({**sm, "infra_problems": []})["class"] == "signal" and signal_verdict({**sm, "infra_problems": ["x"]})["class"] == "infra_flagged"
    z16s = summarize([row(t, i, 0.0) for t in range(16) for i in range(8)], 8, group=16)
    assert signal_verdict({**z16s, "infra_problems": []})["class"] == "borderline"  # 전부 실패해도 16 행으로는 "신호 부족" 에 닿지 못한다
    z64 = summarize([row(t, i, 0.0) for t in range(64) for i in range(8)], 8, group=16)
    z128 = summarize([row(t, i, 0.0) for t in range(128) for i in range(8)], 8, group=16)
    assert signal_verdict({**z64, "infra_problems": []})["class"] == "borderline" and signal_verdict({**z128, "infra_problems": []})["class"] == "below_mostly_fail"
    print("self-test OK (표본 · 행 준비 · 집계 · 일정 해법 · 스키마 생성 · 프롬프트 키 · 잘림 구분 · Lean 시도 · 외삽 · 벌점 형식 · 도구 서명 · ARC 재채점 · 블렌드별 가중 · bootstrap 구간 · 그룹 범위 · 문턱 분류 · 재확인 뒤 표지)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract-pools")
    p.add_argument("--out", default=EXTRACT_DIR)
    p.set_defaults(fn=cmd_extract_pools)
    p = sub.add_parser("lean-search")
    p.add_argument("--url", default="http://127.0.0.1:6000")
    p.add_argument("--n", type=int, default=160)
    p.add_argument("--concurrency", type=int, default=24)
    p.add_argument("--out", default=EXTRACT_DIR + "/lean_auto.jsonl")
    p.set_defaults(fn=cmd_lean_search)
    p = sub.add_parser("build-input")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--cap", type=int, default=32768, help="생성 상한 (레시피의 max_new_tokens)")
    p.add_argument("--ignore-row-cap", action="store_true", help="행의 max_output_tokens 를 무시하고 생성 상한만 쓴다 (대조 갈래)")
    p.add_argument("--n-override", nargs="*", help="풀별 표본 수 — 예: lean=128")
    p.add_argument("--pools", nargs="+", default=["arc_trans", "arc_induct", "calendar", "so_v4", "ipi"])
    p.set_defaults(fn=cmd_build_input)
    p = sub.add_parser("stub-server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--reply", default="stub answer")
    p.set_defaults(fn=cmd_stub_server)
    p = sub.add_parser("stub-check")
    p.add_argument("log")
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--min-calls", type=int)
    p.add_argument("--expect-max-tokens", type=int)
    p.add_argument("--expect-tools", type=int, choices=[0, 1])
    p.add_argument("--require-matched", action="store_true")
    p.add_argument("--uncapped-prefix", help="이 문구로 시작하는 user 메시지의 요청은 교정 턴이다 (Lean) — 상한은 --correction-max-tokens 와 같아야 한다")
    p.add_argument("--correction-max-tokens", type=int, help="교정 턴 요청의 기대 상한. 없으면 상한 없이 와야 한다 (upstream 기본 동작)")
    p.add_argument("--tools-from", help="입력 행 파일 — 요청의 도구 정의 서명을 행과 대조한다")
    p.set_defaults(fn=cmd_stub_check)
    p = sub.add_parser("build-controls")
    p.add_argument("--input", required=True, help="build-input 의 --out 디렉토리")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--pools", nargs="+", required=True)
    p.set_defaults(fn=cmd_build_controls)
    p = sub.add_parser("controls-result")
    p.add_argument("dir")
    p.add_argument("--json")
    p.add_argument("--pools", nargs="+", help="대조가 있어야 하는 풀 (없으면 대본이 만들어진 풀만 본다)")
    p.add_argument("--min-rows", type=int, default=8, help="양성 · 음성 갈래의 최소 행 수")
    p.set_defaults(fn=cmd_controls_result)
    p = sub.add_parser("check")
    p.add_argument("rollouts")
    p.add_argument("--expect-rows", type=int)
    p.add_argument("--expect-agent")
    p.add_argument("--expect-reward", type=float)
    p.add_argument("--max-function-calls", type=int)
    p.add_argument("--allow-failures", action="store_true")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("analyze")
    p.add_argument("dir")
    p.add_argument("--repeats", type=int, required=True)
    p.add_argument("--pools", nargs="+", default=list(POOLS))
    p.add_argument("--json")
    p.add_argument("--group", type=int, default=16, help="학습의 그룹 크기 (num_generations_per_prompt) — mixed 외삽의 기준")
    p.add_argument("--strict-infra", action="store_true", help="인프라 실패 표지가 있으면 4 로 끝난다")
    p.add_argument("--threshold", type=float, default=0.10, help="성공 · 실패가 섞이는 행의 비율에 대한 채택 문턱 (P0-5: 10%%)")
    p.add_argument("--canary-post", default=None, help="sandbox 사후 대조의 종료 코드 (0 이 아니면 sandbox 풀에 표지). 돌지 않았으면 none")
    p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser("ref-check")
    p.add_argument("--ref", required=True)
    p.add_argument("--cur", required=True)
    p.add_argument("--pools", nargs="+", required=True)
    p.set_defaults(fn=cmd_ref_check)
    p = sub.add_parser("eta")
    p.add_argument("path")
    p.add_argument("--seconds", type=float, required=True, help="스모크의 벽시계 시간")
    p.add_argument("--rollouts", type=int, required=True, help="본 측정의 롤아웃 수")
    p.add_argument("--concurrency", type=int, required=True)
    p.set_defaults(fn=cmd_eta)
    p = sub.add_parser("serve-check")
    p.add_argument("--ports", type=int, nargs="+", required=True)
    p.add_argument("--max-len", type=int, required=True)
    p.add_argument("--ckpt", required=True)
    p.set_defaults(fn=cmd_serve_check)
    p = sub.add_parser("wait-idle")
    p.add_argument("--urls", nargs="+", required=True)
    p.add_argument("--quiet-seconds", type=float, default=0)
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--interval", type=float, default=5)
    p.set_defaults(fn=cmd_wait_idle)
    p = sub.add_parser("watch-engines")
    p.add_argument("--urls", nargs="+", required=True, help="엔진 주소 (http://host:port — /v1 없이)")
    p.add_argument("--log", required=True)
    p.add_argument("--flag", required=True, help="정체를 찾으면 쓰는 표지 파일")
    p.add_argument("--stall-seconds", type=int, default=600)
    p.add_argument("--interval", type=int, default=30)
    p.add_argument("--max-seconds", type=int, help="시험용 — 이 시간이 지나면 끝난다")
    p.set_defaults(fn=cmd_watch_engines)
    p = sub.add_parser("self-test")
    p.set_defaults(fn=cmd_self_test)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
