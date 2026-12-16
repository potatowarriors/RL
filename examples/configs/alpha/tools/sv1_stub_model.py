#!/usr/bin/env python3
"""SV1 가짜 모델 서버 — SWE-bench Verified 이미지에서 에이전트 고리 전체 (컨테이너 기동 → 도구 실행 → 패치 추출 → 채점 → 메모리 감시) 를 CPU 로 대조한다 (GATES.md "SV1" C7).

  sv1_stub_model.py <port> <input.jsonl> <log> <mode>          (`STUB_URL=http://127.0.0.1:<port>/v1 runs/sv1_run.sh …` 로 붙인다. 판정은 `judge_swe_verified.py stub`)
  mode = mix    : 과제 순번이 짝수면 정답 패치를 작업 디렉토리 (`/workspace/<저장소>__<판>`) 에 적용하고 끝낸다 (기대: resolved 참), 홀수면 아무것도 고치지 않는 파일 하나를 만들고 끝낸다 (기대: 패치는 있고 resolved 거짓)
  mode = memhog : 메모리를 계속 잡는 명령을 낸다 — 실측 초당 약 0.8 GiB, 상한 32 GiB 까지 약 40 초 (기대: 컨테이너가 상한에서 종료되고 행에 oom_killed.
                  상한은 기동기의 고정값 그대로 둔다 — 본 측정과 같은 감시 설정을 잰다. 과제 수 × 32 GiB 가 잠깐 잡히므로 과제는 몇 개만 준다).
                  명령은 진행 줄을 계속 찍는다 — OpenHands 의 bash 도구는 30 초 동안 출력이 없으면 명령을 둔 채 돌아온다 (2026-12-16 `sv1_c7_mem1`: 조용한 명령이라 23.5 GB 에서
                  도구가 돌아왔고 가짜 모델이 바로 끝내 감시에 닿지 못했다). 도구가 그래도 돌아오면 끝내지 않고 빈 명령으로 기다린다 (최대 12 번)
명령은 프롬프트가 알려 준 작업 디렉토리 (`/workspace/<저장소>__<판>`) 에서 낸다 — nv-OpenHands 는 `/testbed` 를 거기로 하드링크 복사하고 (`instance_swe_entry.sh`) 패치를 그 사본에서 뽑는다
(`run_infer.py` `complete_runtime`). `/testbed` 를 고치면 패치가 빈다 (2026-12-16 `sv1_c7_mix1` 16/16 — 이 서버의 첫 판이 그랬다). 프롬프트에 그 경로가 없으면 아무것도 하지 않고 끝낸다 (판정이 건다).
모델의 실력 · vLLM 의 도구 호출 파싱 · 토큰은 이 시험이 보지 않는다. `$NRL_ROOT/gates/swe_e2e_s3/stub_model3.py` 를 줄인 것이다.
"""
import base64, json, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, INPUT, LOG, MODE = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
assert MODE in ("mix", "memhog")
TASKS = []
for n, line in enumerate(open(INPUT)):
    m = json.loads(line)["responses_create_params"]["metadata"]
    d = json.loads(m["instance_dict"]) if isinstance(m["instance_dict"], str) else m["instance_dict"]
    ps = " ".join(d["problem_statement"].split())
    TASKS.append(dict(n=n, iid=m["instance_id"], key=ps[40:160] or ps[:80], patch=d["patch"]))
assert len({t["key"] for t in TASKS}) == len(TASKS), "과제를 가르는 문구가 겹친다"
LOCK = threading.Lock()
HOG = "python3 -c \"import time\nb = []\nwhile True:\n    b.append(bytes([1]) * (64 * 1024 * 1024)); print(len(b) * 64, 'MiB', flush=True); time.sleep(0.05)\""


def log(**kw):
    with LOCK, open(LOG, "a") as f:
        f.write(json.dumps(dict(t=round(time.time(), 1), **kw), ensure_ascii=False) + "\n")


def text(c):
    return c if isinstance(c, str) else " ".join(p.get("text", "") for p in (c or []) if isinstance(p, dict))


def fill(tool, **known):
    params = (tool.get("function") or {}).get("parameters") or {}
    props = params.get("properties") or {}; args = {}
    for name in params.get("required") or list(known):
        p = props.get(name, {})
        if name in known: args[name] = known[name]
        elif p.get("enum"): args[name] = p["enum"][0]
        elif p.get("type") == "boolean": args[name] = False
        elif p.get("type") in ("integer", "number"): args[name] = 0
        else: args[name] = "done"
    for k, v in known.items(): args.setdefault(k, v)
    return args


def pick(tools, *words):
    for w in words:
        for t in tools:
            if w in ((t.get("function") or {}).get("name") or "").lower(): return t


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        self._send({"object": "list", "data": [{"id": "alpha", "object": "model", "root": "stub", "owned_by": "stub"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
        msgs, tools = body.get("messages") or [], body.get("tools") or []
        txt = " ".join(" ".join(text(m.get("content")) for m in msgs).split())
        task = next((t for t in TASKS if t["key"] in txt), None)
        shell = pick(tools, "bash", "shell")
        calls = [tc for m in msgs if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])]
        last = msgs[-1] if msgs else {}; last_text = text(last.get("content")) if last.get("role") == "tool" else ""
        acted = bool(calls)
        ws = re.search(r"\(\s*(/workspace/[^\s)]+)\s*\)", txt); ws = ws.group(1) if ws else None
        if not (task and shell and (ws or MODE == "memhog")):
            tool = pick(tools, "finish") or (tools[0] if tools else None); args = fill(tool, message="done") if tool else {}; step = "finish (no task, shell tool or workspace path)"
        elif acted and MODE == "memhog" and len(calls) < 13:
            tool = shell; args = fill(shell, command=""); step = "memhog wait"       # 명령이 아직 돈다 — 끝내면 컨테이너가 상한 전에 내려간다
        elif acted:
            tool = pick(tools, "finish") or tools[0]; args = fill(tool, message="done"); step = "finish"
        elif MODE == "memhog":
            tool = shell; args = fill(shell, command=HOG); step = "memhog"
        elif task["n"] % 2 == 0:
            b64 = base64.b64encode(task["patch"].encode()).decode()
            tool = shell; args = fill(shell, command=f"cd {ws} && echo {b64} | base64 -d > /tmp/gold.patch && git apply /tmp/gold.patch && echo APPLIED_OK"); step = "apply golden"
        else:
            tool = shell; args = fill(shell, command=f"cd {ws} && echo 'sv1 control: fixes nothing' > sv1_noop_control.txt && echo WROTE_OK"); step = "noop file"
        log(step=step, ws=ws, task=task and task["iid"], n=task and task["n"], n_messages=len(msgs), last_tool_text=last_text[:200],
            prior_calls=[(tc.get("function") or {}).get("name") for tc in calls], tools=[(t.get("function") or {}).get("name") for t in tools][:12])
        if not tool:
            return self._send({"id": "chatcmpl-stub", "object": "chat.completion", "created": int(time.time()), "model": "alpha",
                               "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                               "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}})
        call = {"id": f"chatcmpl-tool-stub{len(calls)}", "type": "function", "function": {"name": tool["function"]["name"], "arguments": json.dumps(args)}}
        self._send({"id": f"chatcmpl-stub-{len(msgs)}-{int(time.time() * 1000) % 100000}", "object": "chat.completion", "created": int(time.time()), "model": "alpha",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


log(event="start", port=PORT, mode=MODE, tasks=[t["iid"] for t in TASKS])
ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
