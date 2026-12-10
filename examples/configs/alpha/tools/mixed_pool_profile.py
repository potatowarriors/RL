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
                rows[pool].setdefault(prompt_key(row["responses_create_params"]["input"]), row)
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
            for row in rows[pool].values():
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
    manifest = {"seed": args.seed, "n": args.n, "cap": args.cap, "ignore_row_cap": args.ignore_row_cap, "pools": {}}
    for pool in args.pools:
        kind, path, agent = POOLS[pool]
        if not os.path.exists(path):
            sys.exit(f"ERROR: {pool} 의 원천 {path} 가 없다")
        total = sum(1 for _ in iter_pool(pool))
        want = set(sample_indices(total, args.n, args.seed, pool))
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


class _Stub(BaseHTTPRequestHandler):
    log_path = None
    lock = threading.Lock()
    reply = "stub answer"
    answers = {}  # prompt_key → {"n_assistant_base": int, "steps": [{"content", "tool_calls", "finish_reason"}]}
    answers_tag = ""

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
            "other_keys": sorted(k for k in body if k not in ("model", "messages", "max_tokens", "temperature", "top_p", "tools", "tool_choice", "parallel_tool_calls")),
            "key": prompt_key(msgs)[:12],
            "user_head": next((_text(m.get("content"))[:48] for m in reversed(msgs) if m.get("role") == "user"), ""),
        }
        with self.lock, open(self.log_path, "a") as f:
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

    # 교정 턴 (user 메시지가 정해진 문구로 시작) 은 상한 없이 와야 한다 — upstream agent 의 동작을 아는 대로 고정해 둔다
    uncapped = [r for r in recs if args.uncapped_prefix and (r.get("user_head") or "").startswith(args.uncapped_prefix)]
    capped = [r for r in recs if not (args.uncapped_prefix and (r.get("user_head") or "").startswith(args.uncapped_prefix))]
    mt = collections.Counter(cap_of(r) for r in capped)
    if args.expect_max_tokens is not None and set(mt) != {args.expect_max_tokens}:
        problems.append(f"max_tokens {dict(mt)} ≠ 기대 {args.expect_max_tokens}")
    if args.uncapped_prefix:
        if not uncapped:
            problems.append("교정 턴 요청이 하나도 없다")
        if any(cap_of(r) is not None for r in uncapped):
            problems.append(f"교정 턴 요청에 상한이 실려 왔다: {dict(collections.Counter(cap_of(r) for r in uncapped))}")
    for k in ("temperature", "top_p"):
        vals = collections.Counter(r.get(k) for r in recs)
        if set(vals) != {1.0}:
            problems.append(f"{k} {dict(vals)} ≠ 1.0")
    if args.require_matched and any(not r["matched"] for r in recs):
        problems.append(f"대본에 없는 프롬프트 {sum(1 for r in recs if not r['matched'])} 건")
    if args.expect_tools is not None:
        has = sum(1 for r in recs if r["n_tools"] > 0)
        if (args.expect_tools == 1) != (has == len(recs)) and (args.expect_tools == 1 or has > 0):
            problems.append(f"도구 정의가 있는 요청 {has}/{len(recs)} (기대 {'전부' if args.expect_tools else '없음'})")
        if args.expect_tools == 1 and any(r["strict_tools"] != r["n_tools"] for r in recs):
            problems.append("도구 정의의 strict 가 일부 빠졌다 (alpha 모델 서버 플러그인이 아닌 경로)")
    print(json.dumps({"requests": len(recs), "max_tokens": {str(k): v for k, v in mt.items()}, "uncapped_correction_turns": len(uncapped), "steps": dict(collections.Counter(str(r.get("step")) for r in recs)),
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
        # 닫히지 않은 태그만 닿는다. 2026-12-10 `cpu_stub4`: 닫힌 블록을 기대 0 으로 둔 갈래가 보상 1 (16/16) — 기대가 틀렸다. 둘로 나눈다.
        answer = json.dumps(sched, ensure_ascii=False)
        out["pos_think"] = (1.0, [{"content": "<think>plan-ctl</think>" + answer}], {"deliver": [answer], "reasoning": "plan-ctl"})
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


def gen_stats(row):
    """모델 호출 수 (assistant 가 만든 턴) · 출력 토큰 · 잘림 사유."""
    items = output_items(row)
    resp = row.get("response") or {}
    usage = resp.get("usage") or {}
    n_msg = sum(1 for o in items if o.get("type") == "message")
    n_call = sum(1 for o in items if o.get("type") == "function_call")
    n_tool_out = sum(1 for o in items if o.get("type") == "function_call_output")
    inc = (resp.get("incomplete_details") or {}).get("reason")
    return {
        "n_items": len(items), "n_message": n_msg, "n_function_call": n_call, "n_tool_output": n_tool_out,
        "output_tokens": usage.get("output_tokens"), "input_tokens": usage.get("input_tokens"), "incomplete": inc,
        "has_final_text": any(o.get("type") == "message" and any((c.get("text") or "").strip() for c in (o.get("content") or []) if isinstance(c, dict)) for o in items),
    }


def per_task(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["_ng_task_index"]].append(r)
    return by


def summarize(rows, repeats):
    """풀 하나의 요약. 결측 (보상 없음 · 반복 수 부족) 은 0 으로 삼키지 않고 따로 센다."""
    by = per_task(rows)
    hist = collections.Counter()
    short = 0
    no_reward = 0
    rewards = []
    for _, rs in by.items():
        vals = [r.get("reward") for r in rs]
        no_reward += sum(1 for v in vals if v is None)
        vals = [float(v) for v in vals if v is not None]
        rewards += vals
        if len(vals) != repeats:
            short += 1
            continue
        hist[sum(1 for v in vals if v >= 1.0)] += 1
    full = sum(hist.values())
    nonbinary = sum(1 for v in rewards if v not in (0.0, 1.0))
    g = [gen_stats(r) for r in rows]
    toks = sorted(x["output_tokens"] for x in g if x["output_tokens"] is not None)

    def pct(q):
        return toks[min(len(toks) - 1, int(q * len(toks)))] if toks else None

    return {
        "tasks": len(by), "rollouts": len(rows), "tasks_with_all_repeats": full, "tasks_short": short, "rollouts_without_reward": no_reward,
        "mean_reward": (sum(rewards) / len(rewards)) if rewards else None, "nonbinary_rewards": nonbinary,
        "hist": {str(k): hist.get(k, 0) for k in range(repeats + 1)},
        "frac_all_fail": hist.get(0, 0) / full if full else None, "frac_all_pass": hist.get(repeats, 0) / full if full else None,
        "frac_mixed": (full - hist.get(0, 0) - hist.get(repeats, 0)) / full if full else None,
        "mixed_se": math.sqrt(max(1e-12, ((full - hist.get(0, 0) - hist.get(repeats, 0)) / full) * (1 - (full - hist.get(0, 0) - hist.get(repeats, 0)) / full) / full)) if full else None,
        "output_tokens_p50": pct(0.5), "output_tokens_p90": pct(0.9), "output_tokens_p99": pct(0.99), "output_tokens_max": toks[-1] if toks else None,
        "output_tokens_missing": sum(1 for x in g if x["output_tokens"] is None),
        "incomplete": dict(collections.Counter(str(x["incomplete"]) for x in g)),
        "no_final_text": sum(1 for x in g if not x["has_final_text"]),
        "function_calls_per_rollout_mean": (sum(x["n_function_call"] for x in g) / len(g)) if g else None,
        "function_calls_per_rollout_max": max((x["n_function_call"] for x in g), default=None),
        "failure_reason": dict(collections.Counter(str(r.get("failure_reason")) for r in rows)),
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
        vals = [r[key] for r in rows if r.get(key) is not None]
        if vals:
            out[key] = {"rollouts_with_any": sum(1 for v in vals if v), "total": sum(vals)}
    attempts = [a for r in rows for a in r.get("all_attempts") or []]
    if attempts:  # Lean: 시도마다의 컴파일 결과 (timeout 은 sandbox 부하 탓일 수 있다)
        out["attempt_proof_status"] = dict(collections.Counter(str(a.get("proof_status")) for a in attempts))
    lib = [r["library_reward"] for r in rows if r.get("library_reward") is not None]
    if lib:
        out["extracted_answer_missing"] = sum(1 for r in rows if "extracted_answer" in r and r.get("extracted_answer") is None)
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


def cmd_analyze(args):
    out = {}
    for pool in args.pools:
        path = os.path.join(args.dir, f"rollouts_{pool}.jsonl")
        if not os.path.exists(path):
            out[pool] = {"missing": True}
            continue
        out[pool] = summarize(read_rollouts(path), args.repeats)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
    hdr = ["pool", "tasks", "rollouts", "mean", "0/N", "mixed", "N/N", "mixed±se", "tok p50", "p99", "max", "incomplete", "short", "no_reward"]
    print(" | ".join(hdr))
    for pool, s in out.items():
        if s.get("missing"):
            print(f"{pool} | (미측정)")
            continue
        f3 = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
        print(" | ".join(str(x) for x in [
            pool, s["tasks"], s["rollouts"], f3(s["mean_reward"]), f3(s["frac_all_fail"]), f3(s["frac_mixed"]), f3(s["frac_all_pass"]),
            f3(s["mixed_se"]), s["output_tokens_p50"], s["output_tokens_p99"], s["output_tokens_max"],
            {k: v for k, v in s["incomplete"].items() if k != "None"}, s["tasks_short"], s["rollouts_without_reward"],
        ]))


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
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"failed": bad, "table": table}, f, indent=1, ensure_ascii=False)
    print("CONTROLS:", "PASS" if not bad else f"FAIL {bad}")
    sys.exit(1 if bad else 0)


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
    print("self-test OK (표본 · 행 준비 · 집계 · 일정 해법 · 스키마 생성 · 프롬프트 키)")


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
    p.add_argument("--uncapped-prefix", help="이 문구로 시작하는 user 메시지의 요청은 생성 상한 없이 와야 한다 (Lean 교정 턴)")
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
    p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser("self-test")
    p.set_defaults(fn=cmd_self_test)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
