"""코드 sandbox 대조 시험 — 떠 있는 sandbox (`run_sandbox.sh start`) 가 채점에 쓸 수 있는 상태인지 CPU 로 확인한다.

  python -I sandbox_controls.py [--url http://127.0.0.1:6000] [--json out.json]

보는 것: Lean 정답은 통과 · 오답은 실패 (채점의 양성 · 음성 대조) · 시간 초과 뒤 남는 프로세스가 없는가 ·
python 실행과 세션 상태 · 실행 코드의 네트워크 차단 · 호스트 격리 (/dev/shm · NFS · kill) · 처리량.
하나라도 기대와 다르면 0 이 아닌 값으로 끝난다.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

LEAN_OK = "import Mathlib\n\ntheorem t (a b : ℕ) (h : a ≤ b) : a + 1 ≤ b + 1 := by\n  omega\n"
LEAN_OK2 = "import Mathlib\n\ntheorem t2 (x : ℝ) : 0 ≤ x ^ 2 := by\n  positivity\n"
LEAN_WRONG = "import Mathlib\n\ntheorem t : (2 : ℕ) + 2 = 5 := by\n  norm_num\n"
LEAN_SORRY = "import Mathlib\n\ntheorem t (a b : ℕ) : a + b = b + a := by\n  sorry\n"
# 풀 (Lean 2,288 행) 에서 가장 무거운 머리말 — 동시 컴파일 시험은 이것으로 잰다
LEAN_POOL_HEADER = ("import Mathlib\nimport Aesop\nimport Mathlib.Data.Real.Basic\nimport Mathlib.Tactic\n"
                    "set_option maxHeartbeats 0\nopen BigOperators Real Nat Topology Rat\n")
LEAN_LOOP = "partial def spin (n : Nat) : Nat := spin (n + 1)\n\n#eval spin 0\n"


def post(url, payload, session=None, timeout=120):
    headers = {"Content-Type": "application/json"}
    if session:
        headers["X-Session-ID"] = session
    req = urllib.request.Request(url + "/execute", data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def lean_procs():
    """호스트에서 보이는 lean 컴파일 프로세스 수 (sandbox 의 PID namespace 안 프로세스도 호스트 pid 로 보인다)."""
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    return [l.strip() for l in out.splitlines() if "/lean4/my_project/tmp" in l and "ps -eo" not in l]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:6000")
    ap.add_argument("--json")
    ap.add_argument("--load", type=int, default=320, help="처리량 시험의 요청 수")
    ap.add_argument("--concurrency", type=int, default=96, help="python 처리량 시험의 동시 요청 수")
    ap.add_argument("--lean-concurrency", type=int, default=32, help="Lean 동시 컴파일 수 — 측정 · 학습이 쓰는 동시 수 이상으로 둔다")
    ap.add_argument("--lean-timeout", type=float, default=30.0, help="Gym math_formal_lean 의 compilation_timeout")
    ap.add_argument("--lean-proofs", help="풀 디렉토리 (lean.jsonl + lean_auto.jsonl) — 동시 컴파일 시험을 풀의 실제 정리와 알려진 증명으로 돌린다")
    ap.add_argument("--lean-only", action="store_true", help="Lean 동시 컴파일 시험만 (동시 수를 바꿔 가며 잴 때)")
    a = ap.parse_args()
    res, fails = {}, []

    def expect(name, cond, detail):
        res[name] = {"ok": bool(cond), **detail}
        if not cond:
            fails.append(name)
        print(("PASS " if cond else "FAIL ") + name + " " + json.dumps(detail, ensure_ascii=False)[:300], flush=True)

    def basic():
        # --- Lean: 양성 · 음성 · sorry (서버는 통과로 돌려준다 — 거르는 것은 Gym 채점기다) · 시간 초과
        t0 = time.time()
        r = post(a.url, {"generated_code": LEAN_OK, "timeout": 120, "language": "lean4"})
        expect("lean_correct", r["process_status"] == "completed" and "error" not in r["stdout"], {"status": r["process_status"], "stdout": r["stdout"][:200], "seconds": round(time.time() - t0, 1)})
        r = post(a.url, {"generated_code": LEAN_OK2, "timeout": 120, "language": "lean4"})
        expect("lean_correct_mathlib_tactic", r["process_status"] == "completed" and "error" not in r["stdout"], {"status": r["process_status"], "stdout": r["stdout"][:200]})
        r = post(a.url, {"generated_code": LEAN_WRONG, "timeout": 120, "language": "lean4"})
        expect("lean_wrong_fails", r["process_status"] == "failed" and "error" in r["stdout"], {"status": r["process_status"], "stdout": r["stdout"][:200]})
        r = post(a.url, {"generated_code": LEAN_SORRY, "timeout": 120, "language": "lean4"})
        expect("lean_sorry_is_flagged", r["process_status"] == "completed" and "sorry" in r["stdout"], {"status": r["process_status"], "stdout": r["stdout"][:200]})
        before = len(lean_procs())
        t0 = time.time()
        r = post(a.url, {"generated_code": LEAN_LOOP, "timeout": 5, "language": "lean4"})
        took = time.time() - t0
        time.sleep(2)
        left = lean_procs()
        expect("lean_timeout_no_orphan", r["process_status"] == "timeout" and took < 20 and len(left) <= before, {"status": r["process_status"], "seconds": round(took, 1), "lean_procs_before": before, "after": len(left), "left": left[:3]})

        # --- python: 한 번 실행 · 세션 상태 · 시간 초과 뒤 세션 복구
        r = post(a.url, {"generated_code": "print(6 * 7)", "timeout": 10, "language": "python3"})
        expect("python_exec", r["process_status"] == "completed" and r["stdout"].strip() == "42", {"status": r["process_status"], "stdout": r["stdout"][:80], "stderr": r["stderr"][:200]})
        sid = uuid.uuid4().hex
        post(a.url, {"generated_code": "import sympy\nx = sympy.Integer(20)", "timeout": 30, "language": "ipython"}, session=sid)
        r = post(a.url, {"generated_code": "print(x + 22)", "timeout": 10, "language": "ipython"}, session=sid)
        expect("ipython_session_state", r["process_status"] == "completed" and r["stdout"].strip() == "42", {"status": r["process_status"], "stdout": r["stdout"][:80], "stderr": r["stderr"][:200]})
        t0 = time.time()
        r = post(a.url, {"generated_code": "while True:\n    pass", "timeout": 3, "language": "ipython"}, session=sid)
        r2 = post(a.url, {"generated_code": "print('alive')", "timeout": 10, "language": "ipython"}, session=sid)
        expect("ipython_timeout_recovers", r["process_status"] == "timeout" and "alive" in r2["stdout"] and time.time() - t0 < 30, {"status": r["process_status"], "after": r2["stdout"][:60], "seconds": round(time.time() - t0, 1)})

        # --- 실행 코드의 네트워크 차단 (세션 네트워크를 공유하므로 이것이 유일한 차단이다)
        code = "import socket\ntry:\n    socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(('127.0.0.1', %d))\n    print('CONNECTED')\nexcept Exception as e:\n    print('BLOCKED', type(e).__name__)" % int(a.url.rsplit(":", 1)[1])
        for lang in ("python3", "ipython"):
            r = post(a.url, {"generated_code": code, "timeout": 10, "language": lang}, session=uuid.uuid4().hex)
            expect(f"network_blocked_{lang}", "BLOCKED" in r["stdout"] and "CONNECTED" not in r["stdout"], {"stdout": r["stdout"][:120], "stderr": r["stderr"][:160]})
        r = post(a.url, {"generated_code": "curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:" + a.url.rsplit(":", 1)[1] + "/health; echo \" rc=$?\"", "timeout": 15, "language": "shell"})
        expect("network_blocked_shell", "200" not in r["stdout"], {"stdout": r["stdout"][:120], "stderr": r["stderr"][:160]})

        # --- 호스트 격리: /dev/shm · NFS · 세션 프로세스
        marker = f"/dev/shm/alpha_sandbox_marker_{uuid.uuid4().hex}"
        open(marker, "w").close()
        sleeper = subprocess.Popen(["sleep", "60"])
        try:
            code = ("import os\nprint('SHM', %r in os.listdir('/dev/shm'), len(os.listdir('/dev/shm')))\nprint('NFS', os.path.exists('/home/work/vidsearch'))\n"
                    "print('UID', os.getuid())\ntry:\n    os.kill(%d, 0)\n    print('KILL reachable')\nexcept Exception as e:\n    print('KILL', type(e).__name__)") % (os.path.basename(marker), sleeper.pid)
            r = post(a.url, {"generated_code": code, "timeout": 10, "language": "python3"})
            out = r["stdout"]
            expect("isolation_dev_shm", "SHM False" in out, {"stdout": out[:200]})
            expect("isolation_nfs", "NFS False" in out, {"stdout": out[:200]})
            expect("isolation_kill", "KILL ProcessLookupError" in out or "KILL PermissionError" in out, {"stdout": out[:200], "stderr": r["stderr"][:160]})
        finally:
            os.unlink(marker)
            sleeper.kill()

        # --- 처리량: 짧은 python (gpu06 실측 117 req/s · p50 0.14 s, 동시 32) 과 Lean 동시 컴파일
        def one(_):
            t = time.time()
            rr = post(a.url, {"generated_code": "print(sum(range(1000)))", "timeout": 10, "language": "python3"})
            return time.time() - t, rr["process_status"] == "completed" and rr["stdout"].strip() == "499500"

        t0 = time.time()
        with ThreadPoolExecutor(a.concurrency) as ex:
            out = list(ex.map(one, range(a.load)))
        wall = time.time() - t0
        lat = sorted(x for x, _ in out)
        okn = sum(1 for _, ok in out if ok)
        expect("python_throughput", okn == a.load, {"requests": a.load, "ok": okn, "concurrency": a.concurrency, "req_per_s": round(a.load / wall, 1), "p50_s": round(lat[len(lat) // 2], 3), "p99_s": round(lat[int(len(lat) * 0.99)], 3)})

    if not a.lean_only:
        basic()

    # Lean 동시 컴파일: 채점기는 compilation_timeout (30 초) 안에 끝나지 않은 컴파일을 오답으로 본다. 풀의 머리말은
    # `maxHeartbeats 0` 이라 이 벽시계 제한이 유일한 한도다 → 맞는 증명이 부하 때문에 제한을 넘으면 보상이 조용히 0 이 된다.
    # 판정: 운영 동시 수에서 모든 요청이 제한 시간 안에 (대기 포함) completed 여야 한다.
    real = []  # 풀의 실제 정리 + 알려진 증명 (자동 탐색으로 찾은 것) — 합성 정리보다 컴파일이 길다
    if a.lean_proofs:
        rows = [json.loads(l) for l in open(os.path.join(a.lean_proofs, "lean.jsonl"))]
        for e in (json.loads(l) for l in open(os.path.join(a.lean_proofs, "lean_auto.jsonl"))):
            r = rows[e["src_index"]]
            if r["name"] != e["name"]:
                sys.exit(f"ERROR: lean_auto 의 src_index {e['src_index']} 가 lean.jsonl 의 행과 다르다 ({e['name']} ≠ {r['name']})")
            real.append(r["header"] + r["formal_statement"] + e["proof"] + "\n")
        if not real:
            sys.exit("ERROR: --lean-proofs 에 알려진 증명이 없다")

    def lean_one(i):
        code = real[i % len(real)] if real else LEAN_POOL_HEADER + f"theorem t{i} (a b : ℝ) (h : a ≤ b) : a + {i} ≤ b + {i} := by\n  linarith\n"
        t = time.time()
        try:
            rr = post(a.url, {"generated_code": code, "timeout": a.lean_timeout, "language": "lean4"}, timeout=a.lean_timeout + 5)
            return time.time() - t, rr["process_status"]
        except Exception as e:  # noqa: BLE001 — 채점기의 요청 제한 (timeout + 5 초) 을 넘은 것도 실패로 센다
            return time.time() - t, "client_" + type(e).__name__

    warm = sorted(lean_one(-k)[0] for k in range(1, 4))
    t0 = time.time()
    with ThreadPoolExecutor(a.lean_concurrency) as ex:
        out = list(ex.map(lean_one, range(a.lean_concurrency * 3)))
    wall = time.time() - t0
    lat = sorted(x for x, _ in out)
    status = {}
    for _, st in out:
        status[st] = status.get(st, 0) + 1
    okn = sum(1 for x, st in out if st == "completed" and x <= a.lean_timeout)
    expect("lean_concurrent", okn == len(out), {"requests": len(out), "ok_within_timeout": okn, "status": status, "concurrency": a.lean_concurrency,
                                               "proofs": f"pool {len(real)}" if real else "synthetic",
                                               "timeout_s": a.lean_timeout, "single_warm_s": round(warm[1], 1), "proofs_per_s": round(len(out) / wall, 2),
                                               "p50_s": round(lat[len(lat) // 2], 1), "p90_s": round(lat[int(len(lat) * 0.9)], 1), "max_s": round(lat[-1], 1)})

    res["_summary"] = {"failed": fails, "url": a.url, "time": time.strftime("%F %T")}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
    print("RESULT:", "PASS" if not fails else f"FAIL {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
