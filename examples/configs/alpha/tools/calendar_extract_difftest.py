"""Gym calendar 채점기 `extract_json_list` 수정 (gym_patches/0005) 의 대조 시험 — CPU, Gym 서버를 띄우지 않는다.

지키는 것: 고친 추출기가 (1) 원래 정규식과 **같은 구간** 을 돌려주고 (2) 원래 정규식이 지수 시간이 되는 입력에서도 밀리초에 끝난다.

    PY=<calendar 서버가 쓰는 파이썬>   # /proc/<calendar 서버 pid>/exe — 2026-12-13 은 uv-python cpython-3.13.14
    $PY -I calendar_extract_difftest.py --old <원래 utils.py> --new <고친 utils.py> all [--rollouts a.jsonl b.jsonl …] [--texts c.jsonl …]

`--old` 는 고정한 Gym (3045a793) 의 원본이어야 한다 (sha256 을 찍는다 — 운영 파일과 대조한다).
판정은 마지막 줄 `DIFFTEST PASS` / `DIFFTEST FAIL` 과 종료 코드. 시험별 뜻은 각 함수의 docstring.
원래 정규식이 한도 안에 끝나지 않은 입력은 **비교하지 못한 것** 으로 따로 세고 일치로 치지 않는다 — 그 수가 허용 범위를 넘으면 FAIL.
"""

import argparse
import hashlib
import importlib.util
import itertools
import json
import multiprocessing as mp
import random
import re
import signal
import sys
import time

PATTERN = r"\[(?:[^\[\]]|\{[^}]*\})*\{(?:[^\[\]]|\{[^}]*\})*\}(?:[^\[\]]|\{[^}]*\})*\]"
OLD = NEW = None


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Unfinished(Exception):
    pass


def _alarm(signum, frame):
    raise Unfinished()


def old_span(text, limit=0.0):
    """원래 정규식의 일치 구간. limit 초 안에 못 끝내면 Unfinished (주 스레드의 SIGALRM — sre 는 신호 확인 지점에서 끊긴다)."""
    if limit:
        signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, limit)
    try:
        m = re.search(PATTERN, text, re.DOTALL)
    finally:
        if limit:
            signal.setitimer(signal.ITIMER_REAL, 0)
    return (m.start(), m.end()) if m else None


def new_span(text):
    return NEW._find_json_list_span(text)


def variant_span(text, variant):
    """일부러 틀리게 만든 추출기 — 대조 시험이 틀린 구현을 잡는지 보는 음성 대조.

    longest: 가능한 가장 긴 일치 (역추적 순서가 아니라). b_first: B 를 A 보다 먼저. first_close: 처음 만나는 "]" 에서 끝냄.
    """
    toks = [(m.start(), m.group()) for m in re.finditer(r"[\[\]{}]", text)]
    n = len(toks)
    fail = -1
    head, body, tail = [fail] * (n + 1), [fail] * (n + 1), [fail] * (n + 1)
    nc = n

    def pick(a, b):
        if variant == "longest":
            return max(a, b)
        if variant == "b_first":
            return b if b != fail else a
        return a if a != fail else b

    for k in range(n - 1, -1, -1):
        pos, ch = toks[k]
        if ch == "{":
            t, b, h = tail[k + 1], body[k + 1], head[k + 1]
            if nc < n:
                t, b, h = pick(t, tail[nc + 1]), pick(b, body[nc + 1]), pick(h, head[nc + 1])
            h = pick(h, body[k + 1]) if variant == "longest" else (h if h != fail else body[k + 1])
            tail[k], body[k], head[k] = t, b, h
        elif ch == "}":
            tail[k] = tail[k + 1]
            body[k] = pick(body[k + 1], tail[k + 1]) if variant == "longest" else (body[k + 1] if body[k + 1] != fail else tail[k + 1])
            head[k] = head[k + 1]
            nc = k
        elif ch == "]":
            tail[k] = pos
    for k in range(n):
        if toks[k][1] == "[" and head[k + 1] != fail:
            if variant == "first_close":
                j = text.find("]", toks[k][0])
                return toks[k][0], j + 1
            return toks[k][0], head[k + 1] + 1
    return None


ALPHABET = "[]{}x"


def _exhaustive_chunk(args):
    length, prefix, variant = args
    bad, n = [], 0
    for rest in itertools.product(ALPHABET, repeat=length - len(prefix)):
        text = prefix + "".join(rest)
        n += 1
        o = old_span(text)
        s = variant_span(text, variant) if variant else new_span(text)
        if o != s:
            if len(bad) < 5:
                bad.append((text, o, s))
            else:
                bad.append(None)
    return n, bad


def test_exhaustive(max_len, procs, variant=None):
    """정규식의 문자 부류 다섯 ('[' ']' '{' '}' 그 밖) 로 만든 길이 0 ~ max_len 의 모든 문자열에서 일치 구간이 같은가.

    부류가 다섯뿐이라 이 범위는 특수 문자 max_len 개까지의 모든 구조를 덮는다. 원래 정규식에 시간 한도를 걸지 않는다 (짧아서 끝난다).
    """
    total, bad = 0, []
    with mp.Pool(procs, initializer=_init, initargs=(ARGS.old, ARGS.new)) as pool:
        for length in range(0, max_len + 1):
            plen = min(length, 3)
            jobs = [(length, "".join(p), variant) for p in itertools.product(ALPHABET, repeat=plen)]
            for n, b in pool.imap_unordered(_exhaustive_chunk, jobs):
                total += n
                bad += b
    shown = [b for b in bad if b][:5]
    return total, len(bad), shown


def _random_text(rng):
    frags = ["[", "]", "{", "}", "x", ",", "\n", '"', '{"event_id": 1, "start_time": "10am", "duration": 30}', '{"a": {"b": 1}}', "[1, 2]", " "]
    weights = [6, 6, 8, 8, 4, 2, 1, 1, 2, 1, 1, 2]
    return "".join(rng.choices(frags, weights, k=rng.randint(1, 28)))


def _random_chunk(args):
    seed, count, limit = args
    rng = random.Random(seed)
    n = unfinished = 0
    bad = []
    for _ in range(count):
        text = _random_text(rng)
        n += 1
        try:
            o = old_span(text, limit)
        except Unfinished:
            unfinished += 1
            continue
        s = new_span(text)
        if o != s:
            bad.append((text, o, s))
    return n, unfinished, bad[:3], len(bad)


def test_random(count, procs, limit=5.0):
    """특수 문자와 JSON 조각을 섞은 무작위 문자열 (조각 1 ~ 28 개). 원래 정규식이 limit 초 안에 못 끝낸 것은 따로 센다."""
    per = max(1, count // (procs * 8))
    jobs = [(1000 + i, per, limit) for i in range(procs * 8)]
    total = unfinished = nbad = 0
    shown = []
    with mp.Pool(procs, initializer=_init, initargs=(ARGS.old, ARGS.new)) as pool:
        for n, u, b, nb in pool.imap_unordered(_random_chunk, jobs):
            total += n
            unfinished += u
            nbad += nb
            shown += b
    return total, unfinished, nbad, shown[:5]


def shapes():
    """독립 검증이 짚은 꼴 — 원래 정규식이 느리지만 끝나는 크기 (객체 12 개 이하) 로 만든다."""
    obj = '{"event_id": %d, "start_time": "%d:00", "duration": 60}'
    out = []
    for k in range(1, 13):
        objs = ", ".join(obj % (i, 8 + i % 9) for i in range(k))
        out.append((f"unclosed_k{k}", "Here: [" + objs))
        out.append((f"unclosed_tail_k{k}", "Here: [" + objs + " and then some trailing words " * 4))
        out.append((f"later_list_k{k}", "[" + objs + ' [{"event_id": 99}] tail'))
        out.append((f"later_empty_k{k}", "[" + objs + " [ ] [{}]"))
        out.append((f"closed_k{k}", "[" + objs + "] and [" + objs + "]"))
        out.append((f"brace_then_bracket_k{k}", "[" + objs + ' {"x": [1, 2]} ]'))
        out.append((f"open_brace_k{k}", "[" + objs + " { ] }"))
    out.append(("nested_then_array", '[{"a": {"b": 1}, "c": [1]}, {"d": 2}' * 3))
    out.append(("closed30_tail64k", "[" + ", ".join(obj % (i, 9) for i in range(30)) + "]" + "y" * 65536))
    out.append(("bracket_tail64k", "[" + "y" * 65536))
    out.append(("empty", ""))
    out.append(("newlines", "[\n{\n}\n]\n[{}]"))
    out.append(("think_like", "<think>[{</think>[{}]"))
    return out


def test_shapes(limit=120.0):
    total = unfinished = 0
    bad = []
    for name, text in shapes():
        total += 1
        try:
            o = old_span(text, limit)
        except Unfinished:
            unfinished += 1
            continue
        s = new_span(text)
        if o != s:
            bad.append((name, o, s))
    return total, unfinished, bad


def _last_text(row):
    out = (row.get("response") or {}).get("output") or []
    if not out:
        return None
    content = out[-1].get("content") if isinstance(out[-1], dict) else None
    if not content:
        return None
    first = content[0]
    return first.get("text") if isinstance(first, dict) else None


def test_rollouts(paths, limit=120.0):
    """실제 calendar 롤아웃 — 서버와 같은 자리 (`output[-1].content[0].text`) 의 답으로 구간 · 추출 결과 · 채점 결과 (보상 · 사유) 를 모두 비교한다.

    정답 상태는 같은 측정의 `*_materialized_inputs.jsonl` 에서 (task, rollout) 번호로 붙인다. 고친 채점기의 보상은
    그 측정 때 **실제 서버가 기록한 보상** 과도 같아야 한다 (답이 비면 서버는 0 을 준다 — `app.py` verify).
    보상 1 이 하나도 없으면 채점 경로가 돌지 않은 것이라 FAIL 로 친다.
    """
    total = unfinished = regex_ran = ones = graded = 0
    bad = []
    for path in paths:
        exp_by = {}
        for line in open(path.replace(".jsonl", "_materialized_inputs.jsonl")):
            r = json.loads(line)
            exp_by[(r["_ng_task_index"], r["_ng_rollout_index"])] = r["exp_cal_state"]
        for line in open(path):
            row = json.loads(line)
            total += 1
            key = (row["_ng_task_index"], row["_ng_rollout_index"])
            exp = exp_by[key]
            text = _last_text(row)
            if not text:
                if row["reward"] != 0:
                    bad.append(("empty_text_nonzero_reward", path, key))
                continue
            try:
                o = old_span(text, limit)
            except Unfinished:
                unfinished += 1
                continue
            regex_ran += 1
            s = new_span(text)
            if o != s:
                bad.append(("span", path, key, o, s))
                continue
            if OLD.extract_json_list(text) != NEW.extract_json_list(text):
                bad.append(("extract", path, key))
                continue
            res = []
            for mod in (OLD, NEW):
                try:
                    res.append(("ok", mod.grade_assistant_response(text, exp)))
                except Exception as e:  # 서버는 예외를 보상 0 으로 바꾼다 — 예외 종류까지 같아야 한다
                    res.append(("exc", type(e).__name__, str(e)))
            graded += 1
            if res[0] != res[1]:
                bad.append(("grade", path, key, res[0], res[1]))
                continue
            new_reward = res[1][1][0] if res[1][0] == "ok" else 0
            if float(new_reward) != float(row["reward"]):
                bad.append(("recorded_reward", path, key, new_reward, row["reward"]))
            elif new_reward == 1:
                ones += 1
    return total, unfinished, regex_ran, graded, ones, bad


def test_texts(paths, limit=20.0):
    """다른 풀의 실제 모델 답 (JSON 이 많다) 을 본문으로만 쓴다 — 구간과 추출 결과 비교."""
    total = unfinished = 0
    bad = []
    for path in paths:
        for line in open(path):
            text = _last_text(json.loads(line))
            if not text:
                continue
            total += 1
            try:
                o = old_span(text, limit)
            except Unfinished:
                unfinished += 1
                continue
            if o != new_span(text) or OLD.extract_json_list(text) != NEW.extract_json_list(text):
                bad.append((path, total))
    return total, unfinished, bad


def test_timing():
    """정지 재발 시험. 원래 정규식이 지수 시간인 꼴을 크게 만들어 고친 추출기의 시간을 잰다 (한도 2 초, 주 스레드 SIGALRM).

    음성 대조: 같은 하네스로 원래 정규식을 객체 20 개짜리 닫히지 않은 목록에 돌리면 5 초 한도에 걸려야 한다
    (이 객체 꼴로 16 개가 4.9 초 · 객체당 약 2.25 배 — 20 개는 한도의 약 25 배).
    """
    obj = '{"event_id": %d, "start_time": "%d:00", "duration": 60}'
    rows, ok = [], True
    for k, tail in [(20, 0), (25, 4096), (100, 0), (1000, 65536), (10000, 0), (10000, 1 << 20), (200000, 0)]:
        text = "Plan: [" + ", ".join(obj % (i, 8 + i % 9) for i in range(k)) + "y" * tail
        signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, 2.0 if k <= 10000 else 20.0)
        t0 = time.perf_counter()
        try:
            r = NEW.extract_json_list(text)
            dt = time.perf_counter() - t0
            status = "ok" if r is None else "WRONG(not None)"
        except Unfinished:
            dt, status = time.perf_counter() - t0, "TIMEOUT"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        ok = ok and status == "ok"
        rows.append((k, tail, len(text), round(dt, 4), status))
    text = "Plan: [" + ", ".join(obj % (i, 8 + i % 9) for i in range(20))
    t0 = time.perf_counter()
    try:
        old_span(text, 5.0)
        neg = ("원래 정규식이 %.2f 초에 끝남" % (time.perf_counter() - t0), False)
    except Unfinished:
        neg = ("원래 정규식이 5 초 한도에 걸림 (%.2f 초)" % (time.perf_counter() - t0), True)
    t0 = time.perf_counter()
    r = NEW.extract_json_list(text)
    neg_new = (time.perf_counter() - t0, r)
    return rows, ok, neg, neg_new


def _init(old, new):
    global OLD, NEW
    OLD, NEW = load(old, "cal_old"), load(new, "cal_new")


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("mode", choices=["all", "quick"])
    ap.add_argument("--max-len", type=int, default=11)
    ap.add_argument("--random", type=int, default=2_000_000)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--rollouts", nargs="*", default=[])
    ap.add_argument("--texts", nargs="*", default=[])
    ARGS = ap.parse_args()
    if ARGS.mode == "all" and not ARGS.rollouts:
        # 전수 · 무작위 · 모양 단계는 구간만 비교한다 — 잘라내기 · 채점까지 보는 것은 실제 답 단계뿐이다 (2026-12-13 독립 검토 B-1)
        ap.error("all 모드는 --rollouts 가 필요하다 (구간 뒤의 추출 · 채점은 실제 답 단계만 본다)")
    _init(ARGS.old, ARGS.new)
    print("python", sys.version.split()[0], "| old sha256", hashlib.sha256(open(ARGS.old, "rb").read()).hexdigest(), "| new sha256", hashlib.sha256(open(ARGS.new, "rb").read()).hexdigest())
    assert "re.search(pattern" in open(ARGS.old).read(), "--old 가 원래 구현이 아니다"
    assert "_find_json_list_span" in open(ARGS.new).read() and "re.search(pattern" not in open(ARGS.new).read(), "--new 가 고친 구현이 아니다"
    fails = []
    max_len = ARGS.max_len if ARGS.mode == "all" else 8

    t0 = time.time()
    total, nbad, shown = test_exhaustive(max_len, ARGS.procs)
    print(f"[전수] 길이 0 ~ {max_len}: {total:,} 문자열 · 불일치 {nbad:,} · {time.time() - t0:.0f} 초", shown)
    if nbad or total != sum(5**i for i in range(max_len + 1)):
        fails.append("exhaustive")

    for variant in ("longest", "b_first", "first_close"):
        total, nbad, shown = test_exhaustive(8, ARGS.procs, variant)
        print(f"[음성 대조 — 틀린 구현 {variant}] 길이 0 ~ 8: 불일치 {nbad:,} (0 이면 시험이 틀린 구현을 못 잡는다)", shown[:2])
        if nbad == 0:
            fails.append(f"negative_control_{variant}")

    t0 = time.time()
    total, unfinished, nbad, shown = test_random(ARGS.random if ARGS.mode == "all" else 100_000, ARGS.procs)
    print(f"[무작위] {total:,} 문자열 · 불일치 {nbad:,} · 원래 정규식 미완 (비교 못 함) {unfinished:,} ({unfinished / max(total, 1):.4%}) · {time.time() - t0:.0f} 초", shown)
    if nbad or unfinished > total * 0.001:
        fails.append("random")

    total, unfinished, bad = test_shapes()
    print(f"[꼴] {total} 개 · 불일치 {len(bad)} · 원래 정규식 미완 {unfinished}", bad[:5])
    if bad or unfinished:
        fails.append("shapes")

    if ARGS.rollouts:
        total, unfinished, regex_ran, graded, ones, bad = test_rollouts(ARGS.rollouts)
        print(f"[실제 calendar 답] {total:,} 건 · 구간 비교 {regex_ran:,} · 채점 비교 {graded:,} · 불일치 {len(bad)} · 원래 정규식 미완 {unfinished} · 옛 · 새 · 기록된 보상이 모두 1 인 건 {ones:,}", bad[:5])
        if bad or unfinished or ones == 0 or regex_ran == 0 or graded == 0:
            fails.append("rollouts")
    if ARGS.texts:
        total, unfinished, bad = test_texts(ARGS.texts)
        print(f"[다른 풀의 실제 답] {total:,} 건 · 불일치 {len(bad)} · 원래 정규식 미완 {unfinished}", bad[:5])
        if bad or unfinished > total * 0.001:
            fails.append("texts")

    rows, ok, neg, neg_new = test_timing()
    for k, tail, size, dt, status in rows:
        print(f"[시간] 닫히지 않은 목록 객체 {k:,} 개 + 꼬리 {tail:,} 자 ({size:,} 자): {dt} 초 {status}")
    print(f"[시간 음성 대조] 객체 20 개: {neg[0]} · 고친 추출기 {neg_new[0]:.5f} 초 → {neg_new[1]!r}")
    if not ok or not neg[1] or max(r[3] for r in rows if r[0] <= 10000) > 0.5:
        fails.append("timing")

    print("DIFFTEST", "PASS" if not fails else "FAIL " + ",".join(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
