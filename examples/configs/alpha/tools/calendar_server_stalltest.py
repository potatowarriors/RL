"""실제 Gym calendar 리소스 서버 프로세스로 하는 정지 재발 시험 — CPU, 런이 없을 때만 돌린다 (서버가 Ray 클러스터에 붙는다).

운영과 같은 방식 (`python app.py`, 같은 venv · 같은 작업 디렉토리 · 같은 설정 사전, 포트만 다름) 으로 calendar 서버 하나를 띄우고
  A. 학습 전 측정의 실제 채점 요청 N 건을 보내 보상이 그때 기록된 값과 같은지 본다 (채점 경로가 살아 있는가).
  B. 닫히지 않은 JSON 목록 (객체 K 개) 을 답으로 넣은 채점 요청 하나를 보내고, 그 사이 0.25 초마다 `/seed_session` 을 보낸다.
     이어서 생성 상한 크기 (객체 K_LARGE 개) 의 같은 꼴 요청을 하나 더 보낸다 (앞 요청이 돌아왔을 때만).
     responsive: 병리 요청 둘 다 2 초 안에 보상 0 으로 돌아오고, 모든 seed 요청이 1 초 안에 성공하고, 서버가 살아 있다.
     stalled   : 첫 병리 요청이 15 초 한도에 걸리고 (시간 초과 — 연결 거부 · 끊김이 아니다), 그 뒤에 보낸 seed 요청이 하나도 성공하지 못하고
                 실패가 전부 시간 초과이고, 서버 프로세스가 살아 있고, 그 구간에 서버 주 스레드가 CPU 를 경과 시간의 0.8 배 이상 썼다 (2026-12-12 의 정지:
                 주 스레드가 정규식에서 돈다). 서버가 죽거나 연결을 거부해서 요청이 실패한 것은 stalled 가 아니다 (2026-12-13 독립 검토 C-1).
     그 밖은 inconclusive 다 — 어느 기대와도 같지 않아 FAIL 이다.
`--expect` 와 관측이 같아야 종료 0 이다. 고치기 전 소스로 `--expect stalled` (음성 대조), 고친 뒤 `--expect responsive` 를 돌린다.
끝나면 자기가 띄운 서버의 프로세스 그룹만 내린다 (묶인 서버는 SIGTERM 을 처리하지 못해 SIGKILL 까지 간다).

    python3 -I calendar_server_stalltest.py --env-json <기동 환경 json> --gym <Gym 체크아웃> --rollouts <rollouts_calendar.jsonl> \
        --expect responsive|stalled --expect-sha <시험하려는 utils.py 의 sha256> --log <서버 로그 파일>

`--env-json` 은 운영 calendar 서버의 `/proc/<pid>/environ` 을 옮긴 것이다 (비밀 변수는 빼고 `policy_api_key` 는 가린다).
"""

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

OBJ = '{"event_id": %d, "start_time": "%d:00", "duration": 60}'
CLK_TCK = os.sysconf("SC_CLK_TCK")


def kind(e):
    """실패의 종류 — urllib 이 감싼 예외 (URLError) 는 안의 원인으로 본다. 시간 초과는 연결 · 읽기 어느 쪽이든 TimeoutError 다."""
    if isinstance(e, urllib.error.HTTPError):
        return f"HTTPError{e.code}"
    return type(getattr(e, "reason", e)).__name__


def cpu_seconds(pid):
    """서버 주 스레드 (tid = pid — uvicorn 은 이벤트 루프를 주 스레드에서 돌린다) 가 쓴 CPU 시간 (utime + stime, 초). 읽지 못하면 None.
    프로세스 전체로 재면 다른 스레드가 CPU 를 쓰는 동안 주 스레드가 CPU 없이 막힌 경우도 정지로 읽힌다 (2026-12-13 재검토)."""
    try:
        with open(f"/proc/{pid}/task/{pid}/stat") as f:
            rest = f.read().rsplit(")", 1)[1].split()
        return (int(rest[11]) + int(rest[12])) / CLK_TCK
    except (OSError, IndexError, ValueError):
        return None


def post(url, payload, timeout):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read())
    return time.perf_counter() - t0, body


def load_requests(path, n):
    exp_by = {}
    for line in open(path.replace(".jsonl", "_materialized_inputs.jsonl")):
        r = json.loads(line)
        exp_by[(r["_ng_task_index"], r["_ng_rollout_index"])] = r["exp_cal_state"]
    out = []
    for line in open(path):
        row = json.loads(line)
        key = (row["_ng_task_index"], row["_ng_rollout_index"])
        out.append((key, {"responses_create_params": row["responses_create_params"], "response": row["response"], "exp_cal_state": exp_by[key]}, row["reward"]))
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-json", required=True)
    ap.add_argument("--gym", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--expect", required=True, choices=["responsive", "stalled"])
    ap.add_argument("--log", required=True)
    ap.add_argument("--port", type=int, default=18083)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--k-large", type=int, default=1500, help="생성 상한 32,768 토큰에 들어가는 객체 수 어림 (객체 하나 약 22 토큰)")
    ap.add_argument("--expect-sha", required=True, help="시험하려는 utils.py 의 sha256 — 다르면 서버를 띄우지 않고 종료 2")
    a = ap.parse_args()

    import yaml  # 설정 사전이 YAML 이다

    cwd = os.path.join(a.gym, "resources_servers", "calendar")
    with open(os.path.join(cwd, "utils.py"), "rb") as f:
        utils_sha = hashlib.sha256(f.read()).hexdigest()
    if utils_sha != a.expect_sha:
        print(f"utils.py sha256 {utils_sha} 가 기대값 {a.expect_sha} 와 다르다 — 서버를 띄우지 않는다")
        return 2
    env = json.load(open(a.env_json))
    cfg = yaml.safe_load(env["NEMO_GYM_CONFIG_DICT"])
    cfg["calendar"]["resources_servers"]["calendar"].update(host="127.0.0.1", port=a.port)
    env["NEMO_GYM_CONFIG_DICT"] = yaml.safe_dump(cfg)
    env["PWD"] = cwd
    assert env["NEMO_GYM_CONFIG_PATH"] == "calendar"
    assert os.path.realpath(env["PYTHONPATH"].split(":")[0]) == os.path.realpath(cwd), "PYTHONPATH 첫 항목이 시험하려는 calendar 디렉토리가 아니다"
    py = os.path.join(env["VIRTUAL_ENV"], "bin", "python")
    with socket.socket() as s:
        s.bind(("127.0.0.1", a.port))  # 포트가 비어 있지 않으면 여기서 멈춘다
    print(f"utils.py sha256 {utils_sha} · python {py} · cwd {cwd} · port {a.port} · expect {a.expect}", flush=True)

    reqs = load_requests(a.rollouts, a.n)
    base = f"http://127.0.0.1:{a.port}"
    log = open(a.log, "w")
    proc = subprocess.Popen([py, "app.py"], cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    verdict, detail = "error", {}
    try:
        up = False
        for _ in range(240):
            if proc.poll() is not None:
                break
            try:
                post(base + "/seed_session", {}, 2)
                up = True
                break
            except (urllib.error.URLError, OSError):
                time.sleep(0.5)
        if not up:
            raise RuntimeError(f"서버가 뜨지 않았다 (rc={proc.poll()}) — {a.log}")

        # A. 실제 채점 요청
        def one(item):
            key, payload, recorded = item
            dt, body = post(base + "/verify", payload, 60)
            return key, float(body["reward"]), float(recorded), dt

        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(one, reqs))
        mism = [(k, got, rec) for k, got, rec, _ in res if got != rec]
        ones = sum(1 for _, got, rec, _ in res if got == 1 and rec == 1)
        detail["A"] = {"n": len(res), "mismatch": len(mism), "both_one": ones, "max_s": round(max(r[3] for r in res), 3), "first_mismatch": mism[:3]}

        # B. 병리 요청 + 동시 seed 요청
        key, payload, _ = reqs[0]
        last = payload["response"]["output"][-1]
        assert last.get("content") and "text" in last["content"][0], "첫 요청의 마지막 출력이 메시지가 아니다"

        def bad_payload(k):
            bad = json.loads(json.dumps(payload))
            bad["response"]["output"][-1]["content"][0]["text"] = "Here is the schedule: [" + ", ".join(OBJ % (i, 8 + i % 9) for i in range(k))
            return bad

        bad_results = []

        def send_bad():
            for k in (a.k, a.k_large):
                t0 = time.perf_counter()
                try:
                    dt, body = post(base + "/verify", bad_payload(k), 15)
                    bad_results.append({"k": k, "done": True, "s": round(dt, 3), "reward": body.get("reward")})
                except Exception as e:
                    bad_results.append({"k": k, "done": False, "s": round(time.perf_counter() - t0, 3), "error": kind(e)})
                    break

        th = threading.Thread(target=send_bad)
        th.start()
        time.sleep(0.5)  # 병리 요청이 서버에 닿은 뒤부터 센다
        cpu0, w0 = cpu_seconds(proc.pid), time.perf_counter()
        pings = []
        t_end = time.perf_counter() + 8
        while time.perf_counter() < t_end:
            t0 = time.perf_counter()
            try:
                dt, _ = post(base + "/seed_session", {}, 2)
                pings.append(("ok", round(dt, 3)))
            except Exception as e:
                pings.append((kind(e), round(time.perf_counter() - t0, 3)))
            time.sleep(0.25)
        cpu1, w1 = cpu_seconds(proc.pid), time.perf_counter()
        cpu_ratio = None if cpu0 is None or cpu1 is None else round((cpu1 - cpu0) / (w1 - w0), 3)
        th.join(40)
        alive = proc.poll() is None and not th.is_alive()
        ok_pings = [p for p in pings if p[0] == "ok"]
        ping_errors = sorted({p[0] for p in pings if p[0] != "ok"})
        detail["B"] = {"bad_requests": bad_results, "pings": len(pings), "pings_ok": len(ok_pings), "ping_max_s": max((p[1] for p in ok_pings), default=None),
                       "ping_errors": ping_errors, "server_alive": alive, "server_cpu_ratio": cpu_ratio}

        a_ok = detail["A"]["mismatch"] == 0 and detail["A"]["both_one"] > 0
        all_back = len(bad_results) == 2 and all(r["done"] and r["s"] < 2 and r.get("reward") == 0 for r in bad_results)
        first = bad_results[0] if bad_results else {}
        if all_back and alive and len(ok_pings) == len(pings) and len(pings) >= 4 and max(p[1] for p in ok_pings) < 1:
            verdict = "responsive" if a_ok else "grading_mismatch"
        elif (len(bad_results) == 1 and not first["done"] and first.get("error") == "TimeoutError" and alive and len(pings) >= 3 and not ok_pings
              and ping_errors == ["TimeoutError"] and cpu_ratio is not None and cpu_ratio >= 0.8):
            verdict = "stalled" if a_ok else "grading_mismatch"
        else:
            verdict = "inconclusive"
    except Exception as e:
        detail["error"] = f"{type(e).__name__}: {e}"
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(10)
                detail["teardown"] = "SIGKILL"
        except ProcessLookupError:
            pass
        log.close()
    print(json.dumps(detail, ensure_ascii=False), flush=True)
    passed = verdict == a.expect
    print(f"STALLTEST observed={verdict} expected={a.expect} {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
