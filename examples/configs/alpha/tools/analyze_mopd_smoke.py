"""MOPD 스모크 MS1 · 본 런 첫 step 게이트 MS2 판정 — 학습 데이터 덤프(train_data_step*.jsonl)에서 teacher 슬롯별 "teacher − 학생" logprob 차이를 잰다 (CPU).

OPD 지표는 전체 평균(`on_policy_distillation/teacher_student_logprob_gap_mean`)뿐이라 teacher 별로 나뉘지 않는다. 덤프의 advantages 는
clip(log π_teacher − log π_student, ±advantage_clip) × 생성 토큰 마스크 × sample_mask 이고 (advantage_estimator.py:609-613 · grpo.py:5195-5196),
prev_logprobs 는 학습 엔진의 학생 logprob, generation_logprobs 는 vLLM 롤아웃 logprob 이다. 실제 덤프는 필드마다 배치 차원 1 로 감싼다
(logger.py log_batched_dict_as_jsonl → make_microbatch_iterator(1)). 평평한 형식도 읽는다. sample_loss_mask = 0 행은 빼고 수를 보고한다.

슬롯 = 블렌드 agent → teacher 경로 (--routing). routing 의 슬롯은 전부 --noise-slot 이나 --real-slot 이어야 한다 (빠지면 FAIL — 적대적 검토 2차 H1).
  잡음 슬롯 (같은 SFT 를 경로만 바꿔 넣음): |평균 차이| ≤ --noise-mean-max · 평균 |차이| ≤ max(--noise-abs-max, --noise-vs-rollout × 평균 |학생 − 롤아웃|)
  실제 슬롯:
    - 학습 신호 확인: 평균 |차이| 의 시퀀스 부트스트랩 95% 하한 > 그 슬롯의 잡음 바닥 (--slot-floor 경로=값, 없으면 --noise-floor 또는 잡음 슬롯 최대 CI 상한).
      아니면 FAIL 이 아니라 "증거 부족" — SFT 에 가까운 정상 teacher 일 수 있으니 신원 증거(--driver-log)로 가린다 (검토 2차 M2).
      잡음 슬롯이 있으면 추가로 평균 |차이| ≥ --real-ratio-min × 잡음 최대 (MS1 음성 대조).
    - 손상 확인 (검토 2차 M1): 학생이 확신한 토큰 (prev_logprob ≥ --confident-lp) 중 차이 < --confident-bad-gap 인 비율 ≤ --confident-bad-max.
      정상 teacher 는 학생이 확신한 토큰에서 거의 어긋나지 않고 (s2r 228 실측 0.03%), 망가진 teacher 는 거기서도 clip 된다 (균등 분포 ≈ 100%).
      전체 clip 비율 > --real-clip-fail 이면 FAIL. 전체 평균 차이는 기록만 한다 (많이 움직인 정상 teacher 는 −1 보다 낮을 수 있다).
  긴 행 (총 길이 ≥ --long-min): 잡음 슬롯의 긴 행은 행마다 |평균| ≤ max(--noise-mean-max, 4·sd/√n) · 평균 |차이| 상한 · clip 0 · 비0 > 0 (검토 1차 H1 · 2차 M4).
    실제 슬롯의 긴 행은 기록만 한다. --require-long 1 이면 잡음 슬롯 긴 행이 하나 이상 있어야 한다 (teacher 1장 메모리 탐침).
  sample_loss_mask 0 행 비율 ≤ --masked-max (전체 합).
  --driver-log + --teacher-actors: teacher 신원 (검토 2·3차 M3) — check_placement.py --actors-out 가 step 1 에 남긴 teacher 액터 (teacher_<alias>-…, pid, 노드 IP) 를
    드라이버 로그의 실제 적재 줄 `(MegatronPolicyWorker pid=N[, ip=X]) successfully loaded checkpoint from …mcore_ckpt/model_<경로>` 와 (노드, pid) 로 맞춘다
    (ip 가 없는 줄은 --driver-ip 노드). 변환 줄이나 "Checkpoint already exists" 줄은 쓰지 않는다 — 캐시가 있으면 첫 줄이 그것이라 거짓 FAIL 이 났고 (3차 HIGH),
    변환한 경로가 실제로 올린 가중치와 같다는 보장이 없다 (3차 MEDIUM). teacher 마다 적재한 경로 집합이 {routing 경로} 와 같아야 한다 — 학생 경로를 올린 teacher 는
    FAIL. 줄이나 액터를 못 맞춰도 FAIL — 신원 증거 부족은 멈출 사유다 (검토 3차). 액터는 routing 의 서로 다른 경로를 빠짐·중복 없이 덮어야 한다 (검토 4차 L2).
    MS2 방식 (--noise-slot 없음) 은 두 인자가 필수이고 --no-identity 로만 끈다 (검토 4차 L1). 드라이버 로그는 Ray 줄 중복 제거가 적재 줄을 지우지 않게
    `RAY_DEDUP_LOGS_ALLOW_REGEX=successfully.loaded.checkpoint` 로 기동한 런이어야 한다 — 경로에 숫자가 있으면 적재 줄끼리 같은 줄로 묶인다 (검토 4차 M1). 로그 접두 pid 와 상태 API pid 는 같은 값이다 (두 노드 실측 2026-11-09).
    --fresh-slot 경로 (MOPD2 teacher 다섯 변형의 SWE 슬롯, 2026-12-15 검토 M1): 이 런에 처음 들어온 teacher 슬롯. 그 teacher 액터의 같은 (노드, pid) 에
    `successfully saved checkpoint from iteration 0 to …mcore_ckpt/model_<경로>` 줄 (이 런이 HF 에서 변환해 캐시를 쓴 줄) 이 있어야 하고 — 없으면 런 전에 있던
    캐시를 읽은 것이라 FAIL (신원 증거 부족) — 드라이버 로그의 `[teacher_logprob] group=<그 teacher 의 alias> samples=N` 합이 덤프의 그 슬롯 행 수 이상이어야
    한다 (모자라면 그 행을 다른 teacher 그룹이 채점한 것이다 — FAIL). 적재 줄 검사에 더하는 것이고 대신하지 않는다. 채점 줄은 수집기 한 프로세스가 찍어
    Ray 줄 중복 제거에 걸리지 않는다 (같은 출처의 줄은 묶지 않는다, mopd2/s1 실측 5,119 줄).
  종료 코드 2 (증거 부족) 는 실제 슬롯의 잡음 바닥 판정에만 쓴다 — 멈추지 않고 보고한다.

MOPD2 (RL_PLAN.md 결정 115, GATES.md "MS1 · MS2 의 MOPD2 적용") 에서 더한 것:
  - 신원 검사는 방식과 무관하게 필수다 — --driver-log · --teacher-actors 가 없으면 FAIL, --no-identity 로만 끈다. MOPD2 는 teacher 하나가 학생의 시작
    체크포인트 (routing 경로 = 학생 경로) 라 잡음 슬롯이 있는 호출에서도 실제 teacher 가 학생 경로를 올렸는지를 로그로 갈라야 한다.
  - --turn-cap agent=N · --default-turn-cap N: 행마다 생성 구간 (token_loss_mask 의 0→1 전이 = 모델 호출) 수가 그 agent 의 상한을 넘으면 FAIL.
    simple_agent 의 상한 없는 재호출 (KNOWN_ISSUES 11-14) 과 다중 턴 환경의 스텝 상한을 덤프에서 직접 본다. sample_loss_mask 0 행도 센다.
  - --tool-agent agent=비율 (+ --tokenizer): 그 agent 의 행 중 도구 응답 (<tool_response> 토큰, 생성 구간 2 이상) 이 하나라도 있는 행의 비율이
    기준 이상이어야 하고, 도구 응답 본문이 오류 문구 (--tool-error-prefix) 로 시작하는 비율이 --tool-error-max 이하여야 한다. skip_verification 은
    보상을 0 으로 고정하므로 도구가 실제로 실행됐는지는 궤적에서만 보인다. 행이 --tool-min-rows 보다 적으면 판정 불가 = FAIL.
  - 런 라우팅: 드라이버 로그 "Final config" 의 teacher_model_by_agent_name 이 --routing 과 agent 마다 같아야 한다 (없거나 다르면 FAIL).
적대적 검토 1 단계 (2026-12-14) 뒤 더한 것 — 기준값은 mopd1/s3 · ms1b 실제 덤프에서 쟀다 (GATES.md 기준 ⑬ ~ ⑲):
  - --expect-data: 드라이버 로그 "Final config" 의 학습 data_path 가 이 경로와 같아야 한다. launch.sh 는 DATA 를 안 주면 기본 블렌드를 넣는다.
  - teacher 점수의 정렬 · 패딩 (늘 켬): clip 되지 않은 생성 토큰에서 teacher logprob 을 차이 + 학생 logprob 으로 복원한다. 양수 (> 1e-3) 토큰 · 생성 토큰 밖의
    0 아닌 차이가 있으면 FAIL. "teacher logprob 이 정확히 0 인데 학생은 불확실 (prev < --confident-lp)" 토큰이 한 행에서 --teacher-zero-run-max 개 이어지거나
    전체 비율이 --teacher-zero-frac-max 를 넘으면 FAIL — 짧은 teacher 점수를 0 으로 채운 꼬리다 (grpo._pad_teacher_logprobs). 학생 확신 토큰과 +clip 토큰은
    연속을 끊지 않는다 (채워진 꼬리 안에서도 나온다).
  - agent 단위 (--agent-min-tokens 이상): 잡음 슬롯의 agent 는 평균 |차이| ≤ max(--noise-abs-max, --noise-vs-rollout × 그 agent 의 평균 |학생 − 롤아웃|) (넘으면 FAIL),
    실제 슬롯의 agent 가 그 한도 이하이면 증거 부족. 슬롯 평균은 행이 적은 agent 하나의 오배정을 묻는다.
  - --reward-agent: 0 이 아닌 보상은 이 agent 행에만 허용한다 (늘 켬 — 인자가 없으면 모든 agent 의 보상이 0 이어야 한다).
  - agent 별 마스킹: sample_loss_mask 0 행이 2 개 이상이면서 그 agent 행의 --agent-masked-max 초과면 FAIL.
  - 배치 재시도: 드라이버 로그의 `batch did not complete prompt groups` 줄이 있으면 FAIL (--driver-log 가 있을 때).
  - --ref-band agent=하한,상한: 그 agent 의 평균 |차이| 가 띠 밖이면 증거 부족 (같은 학생 · teacher 가중치의 앞선 런 값과 대조).
  종료 코드 2 (증거 부족) 는 실제 슬롯의 잡음 바닥 · 실제 슬롯 agent 의 잡음 한도 · 참조 띠에 쓴다.
적대적 검토 2 단계 (2026-12-14) 뒤 고친 것 (GATES.md 기준 ⑨ · ⑭ · ⑯ · ⑳):
  - 도구 오류 판별: Gym 서버는 JSON 을 돌려주고 simple_agent 는 HTTP 본문 원문을 도구 출력으로 쓴다 (simple_agent/app.py:193) → 모델이 보는 도구 응답은
    `{"output":"Error executing tool …"}` · `{"detail":"Not Found"}` 꼴이다. 본문을 JSON 으로 읽어 종류를 가른다 (tool_error_kind). 앞 판은 감싸지 않은
    문구의 접두만 봐서 실제 형식에서는 한 번도 맞지 않았다 (모든 응답이 오류여도 PASS). 상한은 학생 실측 롤아웃의 재표집에서 왔다:
    --tool-error-max (전체 오류) · --tool-http-error-max (`{"detail": …}`) · --tool-unparsed-max (JSON 이 아닌 본문 — 판별이 형식을 못 읽는 상태).
    --tool-record-agent 는 세기만 한다 (ns_tools 는 표준 출력 원문을 돌려줘 JSON 이 아닌 본문이 정상이다).
  - 보상: --reward-agent 밖에서는 양수 (또는 NaN) 보상만 skip_verification 실패다. 음수 보상은 effort shaping 이 원래 보상 0 에 길이 감점을 더한 값이다
    (rollouts.py _apply_effort_shaping — skip 과 무관하게 돈다, mopd1/s3 step 73 mcqa −0.0559). --neg-reward-min 보다 낮은 음수는 FAIL, 인자가 없으면 음수도 FAIL.
  - 0 으로 채워진 teacher 점수: 행의 마지막 생성 토큰에서 끝나는 연속만 센다 (채움은 늘 오른쪽이다 — grpo._pad_teacher_logprobs). 행 중간의 연속은
    teacher 가 거의 결정적인 구간 (JSON) 에서도 나온다. 생성 토큰이 아닌 자리는 연속을 끊지 않는다. "0" 은 |teacher logprob| < 1e-6 이다.
    꼬리로 세면 mopd1/s3 실측 최장이 1 → 0 이라 기준 (--teacher-zero-run-max) 을 3 → 2 로 내렸다 (실측 최장 + 2).
  - 덤프가 디렉토리 둘 이상에서 오면 FAIL — 같은 tag 로 다시 띄우면 exp_002 가 생겨 `exp_*` 가 두 시도를 섞는다.
  - --log-only: 덤프 없이 드라이버 로그의 "Final config" 한 줄 (학습 데이터 경로 · 런 라우팅) 만 본다 — 기동 직후의 빠른 확인이고 본 판정을 대신하지 않는다.
    설정 줄이 아직 없으면 증거 부족 (rc 2).

적대적 검토 3 단계 (2026-12-14) 뒤 고친 것:
  - 음수 보상의 하한 비교는 반올림 전 값으로 한다 — 4 자리 반올림이 하한값 자체 (생성 32,768 토큰의 float32 −0.1184533 → −0.1185) 를 FAIL 로 쳤다.
  - --neg-reward-agent: 음수 보상은 블렌드에 길이 감점 문구가 든 행이 있는 agent 에서만 허용한다 (그 밖의 agent 의 음수는 FAIL).
    mopd1/s3 덤프 120 개 · 61,440 행 전수: 0 이 아닌 보상 5 행, 전부 mcqa · 음수 · 문구 있음, 값은 0.1 × (1 − 마지막 생성 구간 길이/15,000) 과 float32 로 같다.
    그 런 (커밋 043f3381a) 의 reward_penalties 는 보상을 무조건 0 으로 만들어 음수 한 행 (step 68) 을 지웠다. 지금 코드 (349a516a6) 는 min(r, 0) 이라 음수가 남는다 —
    잘린 행 (32,768 토큰) 의 하한값도 덤프에 나올 수 있다 (검토 4 단계 O2).
  - 도구 오류 합계에 JSON 이 아닌 본문을 넣는다 (--tool-agent 판정). --tool-fail-max: 오류에 도구가 값으로 돌려준 실패 (tool_soft_failure —
    없는 id · 틀린 필드) 를 더한 비율의 상한. 환경 상태가 비면 모든 호출이 "not found" 를 정상 형식으로 돌려준다.
  - 덤프 디렉토리는 드라이버 로그의 "Using log directory" 와 같아야 한다 — 디렉토리가 하나여도 앞 시도의 덤프일 수 있다 (launch.sh 는 로그를 덮어쓴다).
  - 사용법 오류 (argparse) 의 종료 코드는 1 이다 — 2 는 "증거 부족" 판정에만 쓴다. 판정이 돌았는지는 `dump verdict:` · `log-only verdict:` 줄로 확인한다.

  python analyze_mopd_smoke.py <dump>/train_data_step*.jsonl --routing <json|yaml> [--noise-slot 경로 ...] --real-slot 경로 ... \
      [--slot-floor 경로=값 ...] [--noise-floor 값] [--require-long 0|1] [--driver-log <tag>.log --teacher-actors <actors.json>] \
      [--default-turn-cap 1 --turn-cap agent=N ...] [--tool-agent agent=비율 ... --tokenizer <hf 경로>]
  python analyze_mopd_smoke.py --log-only --routing <json|yaml> --real-slot 경로 ... --driver-log <tag>.log [--expect-data <blend>.jsonl]
종료 코드: 0 PASS · 1 FAIL · 2 증거 부족.
"""

import argparse
import ast
import collections
import glob
import json
import math
import os
import random
import re
import sys


class _Parser(argparse.ArgumentParser):
    """사용법 오류의 종료 코드를 1 로 낸다 — argparse 기본값 2 는 이 도구의 "증거 부족" 과 겹친다 (검토 3 단계 N4)."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def load_routing(path):
    if path.endswith(".json"):
        return json.load(open(path))
    import yaml

    return yaml.safe_load(open(path))


def agent_name(row):
    ref = row.get("agent_ref")
    if isinstance(ref, list):
        ref = ref[0] if ref else None
    return (ref or {}).get("name", "?")


def un(v):
    return v[0] if isinstance(v, list) and len(v) == 1 and isinstance(v[0], list) else v


def gen_runs(mask):
    """token_loss_mask 의 0→1 전이 수 = 이 샘플에서 모델이 생성한 턴 수."""
    runs, prev = 0, 0
    for m in mask:
        if m and not prev:
            runs += 1
        prev = m
    return runs


def tool_segments(ids, open_id, close_id):
    """<tool_response> … </tool_response> 사이 토큰 목록들. 닫히지 않은 마지막 구간은 끝까지."""
    out, i, n = [], 0, len(ids)
    while i < n:
        if ids[i] == open_id:
            j = i + 1
            while j < n and ids[j] != close_id:
                j += 1
            out.append(ids[i + 1:j])
            i = j
        i += 1
    return out


def tool_error_kind(body, prefixes):
    """도구 응답 본문 (토큰을 푼 문자열) 의 오류 종류. None = 정상.

    "output"   {"output": "<오류 문구>…"} — workplace · IPI 서버가 도구 예외 · 모르는 도구를 감싸 돌려준 것 (모델의 잘못된 호출이 대부분)
    "detail"   {"detail": …} — FastAPI 의 HTTP 오류 본문 (404 Not Found · 세션 없음 · 422). 서버가 요청을 도구까지 넘기지 못했다
    "error"    {"error": …} — simple_agent 의 인자 파싱 실패 · ns_tools 의 도구 오류
    "raw"      감싸지 않은 오류 문구 (서버를 거치지 않은 형식)
    "unparsed" JSON 이 아닌 본문 — 오류인지 알 수 없다 (ns_tools 의 표준 출력은 이 종류가 정상이다)
    """
    s = body.strip()
    if s.startswith(prefixes):
        return "raw"
    try:
        j = json.loads(s)
    except ValueError:
        return "unparsed"
    if isinstance(j, dict):
        out = j.get("output")
        if isinstance(out, str) and out.startswith(prefixes):
            return "output"
        if "output" not in j and "detail" in j:
            return "detail"
        if "output" not in j and "error" in j:
            return "error"
    return None


def tool_soft_failure(body):
    """오류 종류가 없는 (tool_error_kind None) 본문 가운데 도구가 실패를 값으로 돌려준 것 — 없는 id · 틀린 필드 이름 같은 도구의 대답이다.

    서버 오류가 아니라 정상 런에도 섞인다 (학생 실측 workplace 4.9% · IPI 3.8%). 환경 상태가 비었으면 모든 호출이 이 종류가 된다 (검토 3 단계 N6).
    판별은 느슨하다 (문자열 output 의 "not found · invalid · error" 언급까지) — 상한은 같은 판별로 잰 실측의 재표집에서 왔다.
    """
    try:
        j = json.loads(body.strip())
    except ValueError:
        return False
    out = j.get("output") if isinstance(j, dict) else None
    if isinstance(out, str):
        if out.startswith("Error"):
            return True
        try:
            jj = json.loads(out)
        except ValueError:
            return bool(re.search(r"not found|invalid|error", out, re.I))
        return isinstance(jj, dict) and "error" in jj
    if isinstance(out, dict):
        return "error" in out or out.get("status") in ("error", "failed")
    return False


def teacher_identity(log_path, routing, actors_path, driver_ip, fresh=()):
    """teacher 액터 (노드, pid) ↔ 드라이버 로그의 실제 적재 경로. (판정, 상세) — 판정 None = 증거 부족.

    fresh = 이 런에 처음 들어온 teacher 슬롯의 경로들 (--fresh-slot): 그 액터의 (노드, pid) 에 이 런의 변환 저장 줄이 있어야 한다 (없으면 증거 부족).
    상세에 그 teacher 그룹이 채점한 샘플 수 (`[teacher_logprob] group=<alias> samples=N` 의 합) 를 남긴다 — 덤프 행 수와의 대조는 부른 쪽이 한다.
    """
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    loaded = collections.defaultdict(set)  # (node_ip, pid) -> {model_<경로>}
    saved = collections.defaultdict(set)  # (node_ip, pid) -> {이 런이 변환해 쓴 model_<경로>} — fresh 가 있을 때만 읽는다
    scored = collections.Counter()  # teacher 그룹 alias -> 채점한 샘플 수 — fresh 가 있을 때만 읽는다
    pat = re.compile(r"\(MegatronPolicyWorker(?:\[rank=\d+\])? pid=(\d+)(?:, ip=([0-9.]+))?\)\s+successfully loaded checkpoint from \S*?mcore_ckpt/(model_[^\s\[/]+)")
    pat_save = re.compile(r"\(MegatronPolicyWorker(?:\[rank=\d+\])? pid=(\d+)(?:, ip=([0-9.]+))?\)\s+successfully saved checkpoint from iteration\s+0 to \S*?mcore_ckpt/(model_[^\s\[/]+)")
    pat_score = re.compile(r"\[teacher_logprob\] group=(\S+) samples=(\d+)")
    for line in open(log_path, errors="replace"):
        line = ansi.sub("", line)
        m = pat.search(line)
        if m:
            loaded[(m.group(2) or driver_ip, int(m.group(1)))].add(re.sub(r"__hfovr_\w+$", "", m.group(3)))  # setup.py hf_config_overrides 접미사
        if fresh:
            m = pat_save.search(line)
            if m:
                saved[(m.group(2) or driver_ip, int(m.group(1)))].add(re.sub(r"__hfovr_\w+$", "", m.group(3)))
            m = pat_score.search(line)
            if m:
                scored[m.group(1)] += int(m.group(2))
    actors = json.load(open(actors_path))
    detail, missing, mism = {"teachers": {}}, [], []
    # 덮음 (검토 4차 L2): 액터 이름·(노드, pid) 가 겹치지 않고, 액터 수 = routing 의 서로 다른 경로 수, 액터 alias 의 경로 집합 = routing 경로 전부.
    names = [x.get("name") for x in actors]
    keys = [(x.get("node_ip"), x.get("pid")) for x in actors]
    covered = set()
    for act in actors:
        m = re.match(r"teacher_(.+)-\d+-\d+$", act.get("name") or "") or re.match(r"teacher_(.+)$", act.get("name") or "")
        alias = m.group(1) if m else None
        want = routing.get(alias)
        got = loaded.get((act["node_ip"], int(act["pid"])))
        detail["teachers"][act.get("name")] = {"node_ip": act["node_ip"], "pid": act["pid"], "routing": want, "loaded": sorted(got or [])}
        if want is not None:
            covered.add(want)
        if want is None or not got:
            missing.append(act.get("name"))
        elif got != {"model_" + want.replace("/", "_")}:
            mism.append((alias, want, sorted(got)))
        if want is not None and want in fresh:
            conv = "model_" + want.replace("/", "_") in saved.get((act["node_ip"], int(act["pid"])), ())
            detail["teachers"][act.get("name")].update(converted_in_run=conv, scored_samples=scored.get(alias, 0))
            if not conv:
                missing.append(f"{act.get('name')}: 이 런의 변환 저장 줄 (successfully saved checkpoint from iteration 0 to …) 이 없다 — 런 전에 있던 변환 캐시를 읽었다 (낡은 캐시일 수 있다)")
    want_paths = set(routing.values())
    if len(set(names)) != len(names) or len(set(keys)) != len(keys):
        missing.append(f"액터 이름·(노드, pid) 중복: {names}")
    if len(actors) != len(want_paths):
        missing.append(f"액터 {len(actors)} 개 ≠ routing 의 서로 다른 경로 {len(want_paths)} 개")
    if covered != want_paths:
        missing.append(f"액터가 덮지 않는 routing 경로: {sorted(want_paths - covered)}")
    for path in sorted(set(fresh) - want_paths):
        missing.append(f"--fresh-slot {path} 가 routing 에 없다")
    detail["missing"], detail["mismatch"] = missing, mism
    if mism:
        return False, detail
    if missing or not actors:
        return None, detail
    return True, detail


def run_lengths(mask):
    """token_loss_mask 의 연속 1 구간 길이 목록 — 구간 수 = 모델이 생성한 턴 수."""
    out, cur = [], 0
    for m in mask:
        if m:
            cur += 1
        elif cur:
            out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


def run_facts(log_path):
    """드라이버 로그에서 런이 실제로 읽은 학습 데이터 경로 (Final config) · 배치 재시도 줄 수 · 런의 로그 디렉토리 (launch.sh 가 부르는 examples/nemo_gym/run_grpo_nemo_gym.py:148 의 "Using log directory")."""
    data_path, retries, log_dirs = None, 0, []
    pat = re.compile(r"'train': \[\{'data_path': '([^']+)'")
    pat_dir = re.compile(r"Using log directory: (\S+)")
    for line in open(log_path, errors="replace"):
        if data_path is None:
            m = pat.search(line)
            if m:
                data_path = m.group(1)
        m = pat_dir.search(line)
        if m and m.group(1) not in log_dirs:
            log_dirs.append(m.group(1))
        retries += "batch did not complete prompt groups" in line
    return data_path, retries, log_dirs


def run_routing(log_path):
    """런이 실제로 쓴 agent → teacher 경로. 드라이버 로그의 "Final config" (MasterConfig repr) 에서 읽는다. 못 읽으면 None.

    판정은 --routing 파일로 행을 슬롯에 나눈다. 레시피의 라우팅이 그 파일과 다르면 (예: 한 agent 가 다른 teacher 로 감) 경로 집합이 같아
    신원 검사는 통과하고, 그 agent 의 행은 엉뚱한 슬롯에 섞여 지나간다 — 그래서 런이 쓴 값과 직접 대조한다.
    """
    key = "teacher_model_by_agent_name={"
    for line in open(log_path, errors="replace"):
        j = line.find(key)
        if j < 0:
            continue
        k, depth = j + len(key) - 1, 0
        for e in range(k, len(line)):
            if line[e] == "{":
                depth += 1
            elif line[e] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        d = ast.literal_eval(line[k:e + 1])
                    except (ValueError, SyntaxError):
                        return None
                    return d if isinstance(d, dict) and d else None
        return None
    return None


def main() -> int:
    ap = _Parser()
    ap.add_argument("dumps", nargs="*")
    ap.add_argument("--routing", required=True, help="agent → teacher 경로 (yaml/json)")
    ap.add_argument("--noise-slot", action="append", default=[])
    ap.add_argument("--real-slot", action="append", default=[], required=True)
    ap.add_argument("--slot-floor", action="append", default=[], help="경로=값 — 실제 슬롯별 잡음 바닥")
    ap.add_argument("--noise-floor", type=float, default=None, help="슬롯별 바닥이 없을 때 쓰는 잡음 바닥")
    ap.add_argument("--require-long", type=int, default=1)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--noise-mean-max", type=float, default=0.01)
    ap.add_argument("--noise-abs-max", type=float, default=0.05)
    ap.add_argument("--noise-vs-rollout", type=float, default=3.0)
    ap.add_argument("--real-ratio-min", type=float, default=5.0)
    ap.add_argument("--confident-lp", type=float, default=-0.01)
    ap.add_argument("--confident-bad-gap", type=float, default=-1.0)
    ap.add_argument("--confident-bad-max", type=float, default=0.05)
    ap.add_argument("--real-clip-fail", type=float, default=0.5)
    ap.add_argument("--masked-max", type=float, default=0.01)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--long-min", type=int, default=48000)
    ap.add_argument("--min-tokens", type=int, default=2000)
    ap.add_argument("--driver-log")
    ap.add_argument("--teacher-actors", help="check_placement.py --actors-out 가 남긴 JSON")
    ap.add_argument("--driver-ip", default="10.0.37.4", help="로그에서 ip= 가 없는 줄의 노드 (드라이버 노드)")
    ap.add_argument("--no-identity", action="store_true", help="신원 검사를 끄는 유일한 방법 (검토 4차 L1 · MOPD2 부터 방식과 무관하게 필수)")
    ap.add_argument("--fresh-slot", action="append", default=[],
                    help="이 런에 처음 들어온 teacher 슬롯의 경로 — 그 액터에 이 런의 변환 저장 줄이 있어야 하고, 채점 줄의 샘플 수가 덤프의 그 슬롯 행 수 이상이어야 한다")
    ap.add_argument("--default-turn-cap", type=int, default=None, help="--turn-cap 에 없는 agent 의 생성 구간 상한 (없으면 그 agent 는 검사하지 않는다)")
    ap.add_argument("--turn-cap", action="append", default=[], help="agent=N — 행마다 생성 구간 수 상한")
    ap.add_argument("--tool-agent", action="append", default=[], help="agent=비율 — 도구 응답이 있는 행의 최소 비율")
    ap.add_argument("--tool-min-rows", type=int, default=8)
    ap.add_argument("--tool-error-max", type=float, default=0.30,
                    help="도구 응답 중 오류 (종류 무관, unparsed 제외) 비율 상한. 학생 (MOPD1 120) 실측: workplace 4.84% (365/7,542) · IPI 1.95% (101/5,172). "
                         "행을 n 개씩 20,000 번 재표집한 99.9% 분위 0.17 (workplace 24 행) · 0.19 (IPI 16 행), 최대 0.31")
    ap.add_argument("--tool-http-error-max", type=float, default=0.10,
                    help='도구 응답 중 HTTP 오류 본문 ({"detail": …}) 비율 상한. 실측 0.08% (6/7,542) · 0.06% (3/5,172), 재표집 최대 0.045')
    ap.add_argument("--tool-unparsed-max", type=float, default=0.10, help="--tool-agent 의 도구 응답 중 JSON 이 아닌 본문 비율 상한. 실측 0 (12,714 응답)")
    ap.add_argument("--tool-fail-max", type=float, default=None,
                    help="--tool-agent 의 도구 응답 중 (오류 + 도구가 값으로 돌려준 실패) 비율 상한. 없으면 세기만 한다. 학생 실측 workplace 9.8% · IPI 5.8%, "
                         "재표집 (16 ~ 31 행 × 60,000) 99.9% 분위 ≤ 0.25 · 최대 0.31")
    ap.add_argument("--tool-record-agent", action="append", default=[], help="도구 응답 종류를 세기만 하는 agent (판정하지 않는다)")
    ap.add_argument("--tool-error-prefix", action="append", default=None, help="도구 응답 오류 문구 접두 (기본: Gym workplace · IPI 서버의 두 문구)")
    ap.add_argument("--tool-open-id", type=int, default=12, help="<tool_response> 토큰 id")
    ap.add_argument("--tool-close-id", type=int, default=13, help="</tool_response> 토큰 id")
    ap.add_argument("--tokenizer", help="도구 응답 본문을 풀 토크나이저 (HF 경로) — --tool-agent 에 필수")
    ap.add_argument("--teacher-zero-run-max", type=int, default=2,
                    help="한 행의 끝에서 'teacher logprob 이 0 (|값| < 1e-6) 인데 학생은 불확실 (prev < --confident-lp)' 토큰이 이만큼 이어지면 FAIL — "
                         "teacher 점수가 짧아 0 으로 채워진 꼬리 (grpo._pad_teacher_logprobs 는 늘 오른쪽을 채운다). 행의 마지막 생성 토큰에서 끝나는 연속만 센다. "
                         "mopd1/s3 step 1~3 · 118~120 실측: 꼬리 연속 최장 0 (3,072 행) — 기준 = 실측 최장 + 2 (앞 판과 같은 여유)")
    ap.add_argument("--teacher-zero-frac-max", type=float, default=1e-4, help="위 토큰의 전체 비율 상한. 실측 8.8e-7 (11 / 12,543,127) · ms1b 0")
    ap.add_argument("--reward-agent", action="append", default=[],
                    help="보상이 0 이 아니어도 되는 agent. 그 밖의 agent 에 양수 (또는 NaN) 보상이 있으면 FAIL (skip_verification 이 듣지 않는다)")
    ap.add_argument("--neg-reward-min", type=float, default=None,
                    help="--reward-agent 밖 agent 의 음수 보상 하한 — effort shaping 이 원래 보상 0 에서 낼 수 있는 가장 작은 값. 그 아래면 FAIL. 없으면 음수 보상도 FAIL")
    ap.add_argument("--neg-reward-agent", action="append", default=[],
                    help="음수 보상이 나올 수 있는 agent — 블렌드에 길이 감점 문구 (effort_levels.low_string) 가 든 행이 있는 agent 만 (판정 명령이 블렌드에서 읽는다). "
                         "--neg-reward-min 이 있어도 그 밖의 agent 의 음수 보상은 FAIL")
    ap.add_argument("--log-only", action="store_true", help="덤프 없이 드라이버 로그의 Final config (학습 데이터 경로 · 런 라우팅) 만 본다 — 기동 직후의 빠른 확인")
    ap.add_argument("--agent-min-tokens", type=int, default=250, help="agent 단위 잡음 판정에 필요한 생성 토큰 수")
    ap.add_argument("--agent-masked-max", type=float, default=0.10, help="agent 별 sample_loss_mask 0 행 비율 상한 (행 2 개 이상일 때)")
    ap.add_argument("--expect-data", help="런이 읽었어야 할 학습 데이터 경로 — 드라이버 로그의 Final config 와 대조한다 (launch.sh 는 DATA 를 안 주면 기본 블렌드를 넣는다)")
    ap.add_argument("--ref-band", action="append", default=[], help="agent=하한,상한 — 그 agent 의 평균 |차이| 가 띠 밖이면 증거 부족 (보고)")
    a = ap.parse_args()
    routing = load_routing(a.routing)
    floors = {k: float(v) for k, v in (x.rsplit("=", 1) for x in a.slot_floor)}
    turn_caps = {k: int(v) for k, v in (x.rsplit("=", 1) for x in a.turn_cap)}
    tool_agents = {k: float(v) for k, v in (x.rsplit("=", 1) for x in a.tool_agent)}
    tool_seen = set(tool_agents) | set(a.tool_record_agent)
    ref_bands = {k: tuple(float(y) for y in v.split(",")) for k, v in (x.rsplit("=", 1) for x in a.ref_band)}
    err_prefixes = tuple(a.tool_error_prefix or ["Error executing tool", "Unknown tool"])
    tok = None
    if tool_seen and a.tokenizer and not a.log_only:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)  # alpha HF 디렉토리는 자체 코드를 싣는다 — 없으면 stdin 에 묻는다
    files = sorted({f for p in a.dumps for f in glob.glob(p)})
    fails, insufficient = [], []

    def fail(msg):
        fails.append(msg)
        print("FAIL", msg)

    def insuff(msg):
        insufficient.append(msg)
        print("INSUFFICIENT", msg)

    def check_data(data_path):
        if a.expect_data and data_path is None:
            fail("드라이버 로그에서 런이 읽은 학습 데이터 경로를 읽지 못했다 — --expect-data 와 대조할 수 없다")
        elif a.expect_data and os.path.realpath(data_path) != os.path.realpath(a.expect_data):
            fail(f"런이 읽은 학습 데이터 {data_path} 가 기대 {a.expect_data} 와 다르다 — launch.sh 에 DATA 를 주지 않으면 기본 블렌드로 돈다")

    def check_run_routing(used):
        if used is None:
            fail("드라이버 로그에서 런이 쓴 라우팅 (teacher_model_by_agent_name) 을 읽지 못했다 — --routing 이 런의 라우팅과 같은지 확인할 수 없다")
            return
        diff = [(ag, used.get(ag), routing[ag]) for ag in sorted(routing) if used.get(ag) != routing[ag]]
        print("run routing:", json.dumps({"agents": len(used), "extra_in_run": sorted(set(used) - set(routing)), "differs": diff}, ensure_ascii=False))
        if diff:
            fail(f"런이 쓴 라우팅이 --routing 과 다르다 (agent, 런, --routing): {diff[:5]}" + (f" 외 {len(diff) - 5}" if len(diff) > 5 else ""))

    if a.log_only:
        # 기동 직후의 빠른 확인 — 드라이버 로그의 "Final config" 한 줄만 본다 (덤프 · teacher 액터가 생기기 전). 본 판정을 대신하지 않는다.
        if a.dumps:
            fail("--log-only 는 덤프를 받지 않는다 — 덤프 판정은 --log-only 없이 돌린다")
        if not a.driver_log:
            fail("--log-only 는 --driver-log 가 필요하다")
        else:
            data_path, _, log_dirs = run_facts(a.driver_log)
            used = run_routing(a.driver_log)
            print("run facts:", json.dumps({"train_data_path": data_path, "log_dirs": log_dirs}, ensure_ascii=False))
            if data_path is None and used is None:
                insuff("드라이버 로그에 Final config 줄이 아직 없다 — 찍힌 뒤 다시 돌린다 (본 판정에서는 FAIL 이다)")
            else:
                check_data(data_path)
                check_run_routing(used)
        verdict = "FAIL" if fails else "INSUFFICIENT" if insufficient else "PASS"
        print("log-only verdict:", verdict)
        return {"PASS": 0, "FAIL": 1, "INSUFFICIENT": 2}[verdict]
    if not files:
        fail("no dump files")
        return 1
    dump_dirs = sorted({os.path.dirname(os.path.abspath(f)) for f in files})
    if len(dump_dirs) > 1:
        fail(f"덤프가 디렉토리 {len(dump_dirs)} 곳에서 왔다 {dump_dirs[:3]} — 같은 tag 로 다시 띄우면 exp_002 가 생겨 두 시도의 덤프가 섞인다. 판정할 시도의 디렉토리 하나만 준다")
    uncovered = sorted(set(routing.values()) - set(a.noise_slot) - set(a.real_slot))
    if uncovered:
        fail(f"routing 슬롯 {uncovered} 가 --noise-slot · --real-slot 어디에도 없다 — 검사 없이 지나간다")
    stray = sorted((set(turn_caps) | tool_seen | set(ref_bands) | set(a.reward_agent) | set(a.neg_reward_agent)) - set(routing))
    if stray:
        fail(f"--turn-cap · --tool-agent · --tool-record-agent · --ref-band · --reward-agent · --neg-reward-agent 의 agent {stray} 가 routing 에 없다")
    if tool_agents and tok is None:
        fail("--tool-agent 는 --tokenizer 가 필요하다 — 도구 응답 본문을 보지 않고 지나간다")
    env = collections.defaultdict(lambda: {"rows": 0, "runs_sum": 0, "max_runs": 0, "zero_gen_rows": 0, "over_cap": 0,
                                           "rows_with_tool": 0, "tool_responses": 0, "tool_kinds": collections.Counter(), "tool_soft": 0,
                                           "reward_pos_rows": 0, "reward_min": 0.0, "conf": 0, "conf_bad": 0,
                                           "tokens": 0, "gap_sum": 0.0, "abs_gap_sum": 0.0, "abs_roll_sum": 0.0, "masked": 0,
                                           "reward_rows": 0, "max_run_tokens": 0, "t_pos": 0, "t_zero_unsure": 0, "zero_run_max": 0,
                                           "nonloss_adv": 0, "max_total_len": 0, "clip_pos": 0})

    st = collections.defaultdict(collections.Counter)
    sums = collections.defaultdict(lambda: collections.defaultdict(float))
    per_seq = collections.defaultdict(list)  # slot -> [(sum_abs_gap, n_tok)]
    long_rows = collections.defaultdict(list)
    unknown = collections.Counter()
    for f in files:
        with open(f) as fh:
            for line in fh:  # 행 하나 = 샘플 하나 (실제 덤프 확인 2026-11-09 MS1b: 64 행 = 64 샘플)
                d = json.loads(line)
                ag = agent_name(d)
                slot = routing.get(ag)
                if slot is None:
                    unknown[ag] += 1
                    continue
                mask, adv = un(d["token_loss_mask"]), un(d["advantages"])
                prev, gen = un(d["prev_logprobs"]), un(d["generation_logprobs"])
                if not (len(mask) == len(adv) == len(prev) == len(gen)):
                    raise SystemExit(f"{f}: field lengths differ {len(mask)} {len(adv)} {len(prev)} {len(gen)}")
                st[slot]["rows"] += 1
                true_len = d.get("input_lengths")
                true_len = true_len[0] if isinstance(true_len, list) else true_len
                ids = un(d["token_ids"])
                ids = ids[:true_len] if true_len is not None else ids
                rl = run_lengths(mask[:true_len] if true_len is not None else mask)
                runs = len(rl)
                e = env[ag]
                e["max_run_tokens"] = max([e["max_run_tokens"]] + rl)
                rew = d.get("rewards", 0.0)
                while isinstance(rew, list):
                    rew = rew[0] if rew else 0.0
                e["reward_rows"] += bool(rew)
                e["reward_pos_rows"] += not (rew <= 0)  # 양수 또는 NaN
                e["reward_min"] = rew if rew < e["reward_min"] else e["reward_min"]
                e["rows"] += 1
                e["runs_sum"] += runs
                e["max_runs"] = max(e["max_runs"], runs)
                e["zero_gen_rows"] += runs == 0
                cap = turn_caps.get(ag, a.default_turn_cap)
                e["over_cap"] += cap is not None and runs > cap
                if ag in tool_seen:
                    segs = tool_segments(ids, a.tool_open_id, a.tool_close_id)
                    e["rows_with_tool"] += bool(segs) and runs >= 2
                    e["tool_responses"] += len(segs)
                    if tok is not None:
                        for sg in segs:
                            body = tok.decode(sg)
                            kind = tool_error_kind(body, err_prefixes)
                            if kind:
                                e["tool_kinds"][kind] += 1
                            elif tool_soft_failure(body):
                                e["tool_soft"] += 1
                slm = d.get("sample_loss_mask", 1.0)
                slm = slm[0] if isinstance(slm, list) else slm
                if not slm:
                    st[slot]["masked_samples"] += 1
                    e["masked"] += 1
                    continue
                total_len = d.get("input_lengths")
                total_len = total_len[0] if isinstance(total_len, list) else total_len
                if total_len is None:
                    total_len = len(un(d["token_ids"]))
                st[slot]["samples"] += 1
                n = nz = clip = conf = conf_bad = zrun = 0
                s_gap = s_sq = s_abs = s_roll = 0.0
                e["max_total_len"] = max(e["max_total_len"], total_len)
                for m, x, p, g in zip(mask, adv, prev, gen):
                    if not m:
                        e["nonloss_adv"] += x != 0.0  # teacher 점수가 생성 토큰 밖에 실렸다 = 정렬 어긋남
                        continue  # 생성 토큰이 아닌 자리 (도구 응답 · 패딩) 는 꼬리 연속을 끊지 않는다 — 채움은 그 자리도 덮는다
                    if abs(abs(x) - a.clip) >= 1e-6:  # clip 되지 않은 토큰에서만 teacher logprob (= 차이 + 학생 logprob) 을 복원할 수 있다
                        t = x + p
                        e["t_pos"] += t > 1e-3
                        if abs(t) >= 1e-6:
                            zrun = 0
                        elif p < a.confident_lp:  # teacher 0 · 학생 불확실 — 0 으로 채워진 자리의 표지
                            e["t_zero_unsure"] += 1
                            zrun += 1
                        # teacher 0 · 학생 확신: 채워진 꼬리 안에서도 나오고 정상에서도 나온다 — 세지도 끊지도 않는다
                    elif x > 0:
                        e["clip_pos"] += 1  # +clip: teacher 0 · 학생 logprob < −clip 과도 맞는다 — 끊지 않는다 (기록)
                    else:
                        zrun = 0
                    n += 1
                    s_gap += x
                    s_sq += x * x
                    s_abs += abs(x)
                    s_roll += abs(p - g)
                    clip += abs(abs(x) - a.clip) < 1e-6
                    nz += x != 0.0
                    if p >= a.confident_lp:
                        conf += 1
                        conf_bad += x < a.confident_bad_gap
                e["zero_run_max"] = max(e["zero_run_max"], zrun)  # 행의 마지막 생성 토큰에서 끝나는 연속 (꼬리) 만 남는다
                e["conf"] += conf
                e["conf_bad"] += conf_bad
                e["tokens"] += n
                e["gap_sum"] += s_gap
                e["abs_gap_sum"] += s_abs
                e["abs_roll_sum"] += s_roll
                sums[slot]["gap"] += s_gap
                sums[slot]["abs_gap"] += s_abs
                sums[slot]["abs_roll"] += s_roll
                for k, v in (("tokens", n), ("at_clip", clip), ("conf", conf), ("conf_bad", conf_bad)):
                    st[slot][k] += v
                if n:
                    per_seq[slot].append((s_abs, n))
                if total_len >= a.long_min:
                    mean = s_gap / n if n else None
                    sd = math.sqrt(max(s_sq / n - mean * mean, 0.0)) if n else None
                    long_rows[slot].append({"total_len": total_len, "gen_tokens": n, "nonzero": nz, "clip": clip,
                                            "mean_gap": mean, "sd": sd, "mean_abs_gap": s_abs / n if n else None,
                                            "mean_abs_rollout": s_roll / n if n else None})

    rng = random.Random(20261109)

    def boot_ci(items):
        if len(items) < 2:
            return None
        vals = sorted(sum(x for x, _ in pick) / max(sum(k for _, k in pick), 1)
                      for pick in ([items[rng.randrange(len(items))] for _ in items] for _ in range(a.boot)))
        return [vals[int(0.025 * a.boot)], vals[int(0.975 * a.boot) - 1]]

    res = {}
    for slot in sorted(set(a.noise_slot) | set(a.real_slot)):
        n = st[slot]["tokens"]
        res[slot] = None if not n else {
            "rows": st[slot]["rows"], "masked_samples": st[slot]["masked_samples"], "tokens": n,
            "mean_gap": sums[slot]["gap"] / n, "mean_abs_gap": sums[slot]["abs_gap"] / n, "mean_abs_gap_ci95": boot_ci(per_seq[slot]),
            "mean_abs_rollout": sums[slot]["abs_roll"] / n, "clip_frac": st[slot]["at_clip"] / n,
            "confident_frac": st[slot]["conf"] / n, "confident_bad_frac": st[slot]["conf_bad"] / max(st[slot]["conf"], 1),
            "long": long_rows[slot]}
    env_out = {ag: {"slot": routing[ag], "rows": e["rows"], "mean_runs": round(e["runs_sum"] / e["rows"], 3), "max_runs": e["max_runs"],
                    "zero_gen_rows": e["zero_gen_rows"], "over_cap": e["over_cap"], "rows_with_tool": e["rows_with_tool"],
                    "tool_responses": e["tool_responses"], "tool_errors": sum(v for k, v in e["tool_kinds"].items() if k != "unparsed"),
                    "tool_error_kinds": dict(e["tool_kinds"]), "tool_soft_failures": e["tool_soft"], "tokens": e["tokens"],
                    "mean_gap": e["gap_sum"] / e["tokens"] if e["tokens"] else None,
                    "mean_abs_gap": e["abs_gap_sum"] / e["tokens"] if e["tokens"] else None,
                    "mean_abs_rollout": e["abs_roll_sum"] / e["tokens"] if e["tokens"] else None,
                    "confident_bad_frac": e["conf_bad"] / e["conf"] if e["conf"] else None,
                    "masked": e["masked"], "reward_rows": e["reward_rows"], "reward_pos_rows": e["reward_pos_rows"], "reward_min": e["reward_min"], "max_run_tokens": e["max_run_tokens"], "max_total_len": e["max_total_len"],
                    "teacher_lp_positive": e["t_pos"], "teacher_lp_zero_unsure": e["t_zero_unsure"], "teacher_zero_run_max": e["zero_run_max"],
                    "nonloss_adv_nonzero": e["nonloss_adv"], "clip_pos": e["clip_pos"]} for ag, e in sorted(env.items())}
    print(json.dumps({"files": len(files), "unknown_agents": dict(unknown), "slots": res, "agents": env_out}, indent=1, ensure_ascii=False))

    if unknown:
        fail(f"routing 에 없는 agent {dict(unknown)}")
    rows = sum(st[s]["rows"] for s in st)
    masked = sum(st[s]["masked_samples"] for s in st)
    if rows and masked / rows > a.masked_max:
        fail(f"sample_loss_mask 0 행 {masked}/{rows} > {a.masked_max:.0%}")
    noise_abs, noise_hi = [], []
    for slot in a.noise_slot:
        r = res.get(slot)
        if not r or r["tokens"] < a.min_tokens:
            fail(f"잡음 슬롯 {slot}: 생성 토큰 {r and r['tokens']} < {a.min_tokens} — 판정 불가")
            continue
        lim = max(a.noise_abs_max, a.noise_vs_rollout * r["mean_abs_rollout"])
        if abs(r["mean_gap"]) > a.noise_mean_max:
            fail(f"잡음 슬롯 {slot}: |평균 차이| {abs(r['mean_gap']):.4f} > {a.noise_mean_max}")
        if r["mean_abs_gap"] > lim:
            fail(f"잡음 슬롯 {slot}: 평균 |차이| {r['mean_abs_gap']:.4f} > {lim:.4f}")
        noise_abs.append(r["mean_abs_gap"])
        if r["mean_abs_gap_ci95"]:
            noise_hi.append(r["mean_abs_gap_ci95"][1])
    for real in a.real_slot:
        r = res.get(real)
        if not r or r["tokens"] < a.min_tokens:
            fail(f"실제 슬롯 {real}: 생성 토큰 {r and r['tokens']} < {a.min_tokens} — 판정 불가")
            continue
        floor = floors.get(real, a.noise_floor if a.noise_floor is not None else (max(noise_hi) if noise_hi else None))
        if floor is None:
            fail(f"실제 슬롯 {real}: 잡음 바닥이 없다 (--slot-floor · --noise-floor · 잡음 슬롯 중 하나가 필요)")
        elif not r["mean_abs_gap_ci95"] or r["mean_abs_gap_ci95"][0] <= floor:
            lo = r["mean_abs_gap_ci95"][0] if r["mean_abs_gap_ci95"] else None
            insuff(f"실제 슬롯 {real}: 평균 |차이| 95% 하한 {lo} ≤ 잡음 바닥 {floor} — SFT 와 구분되지 않는다 "
                   "(SFT 에 가까운 정상 teacher 이거나 학생 가중치를 올린 teacher). 신원 증거로 가린다")
        if noise_abs and r["mean_abs_gap"] < a.real_ratio_min * max(noise_abs):
            fail(f"실제 슬롯 {real}: 평균 |차이| {r['mean_abs_gap']:.4f} < {a.real_ratio_min} × 잡음 최대 {max(noise_abs):.4f}")
        if r["confident_bad_frac"] > a.confident_bad_max:
            fail(f"실제 슬롯 {real}: 학생 확신 토큰 중 차이 < {a.confident_bad_gap} 비율 {r['confident_bad_frac']:.4f} > "
                 f"{a.confident_bad_max} — teacher logprob 손상")
        if r["clip_frac"] > a.real_clip_fail:
            fail(f"실제 슬롯 {real}: clip 경계 비율 {r['clip_frac']:.4f} > {a.real_clip_fail} — teacher logprob 손상")
    if turn_caps or a.default_turn_cap is not None:
        for ag, e in sorted(env.items()):
            cap = turn_caps.get(ag, a.default_turn_cap)
            if cap is not None and e["over_cap"]:
                fail(f"agent {ag}: 생성 구간이 상한 {cap} 을 넘는 행 {e['over_cap']}/{e['rows']} (최대 {e['max_runs']}) — max_steps 가드가 듣지 않는다")
    for ag, need in sorted(tool_agents.items()):
        e = env.get(ag)
        if not e or e["rows"] < a.tool_min_rows:
            fail(f"도구 agent {ag}: 행 {e['rows'] if e else 0} < {a.tool_min_rows} — 판정 불가")
            continue
        frac = e["rows_with_tool"] / e["rows"]
        if frac < need:
            fail(f"도구 agent {ag}: 도구 응답이 있는 행 {e['rows_with_tool']}/{e['rows']} = {frac:.3f} < {need} — 도구가 실행되지 않는다")
        if tok is not None and e["tool_responses"]:
            kinds, n_resp = e["tool_kinds"], e["tool_responses"]
            errs = sum(kinds.values())  # JSON 이 아닌 본문도 깨진 호출로 센다 — 빼면 오류 25% + 평문 8% 가 지나간다 (검토 3 단계 N2)
            if errs / n_resp > a.tool_error_max:
                fail(f"도구 agent {ag}: 도구 응답 {n_resp} 중 오류 {errs} {dict(kinds)} > {a.tool_error_max:.0%} — 환경이 오류만 돌려준다")
            if kinds["detail"] / n_resp > a.tool_http_error_max:
                fail(f"도구 agent {ag}: 도구 응답 {n_resp} 중 HTTP 오류 본문 {kinds['detail']} > {a.tool_http_error_max:.0%} — 서버가 요청을 도구까지 넘기지 못한다 (세션 · 경로)")
            if kinds["unparsed"] / n_resp > a.tool_unparsed_max:
                fail(f"도구 agent {ag}: 도구 응답 {n_resp} 중 JSON 이 아닌 본문 {kinds['unparsed']} > {a.tool_unparsed_max:.0%} — 오류 판별이 본문 형식을 읽지 못한다 (판정 불가)")
            if a.tool_fail_max is not None and (errs + e["tool_soft"]) / n_resp > a.tool_fail_max:
                fail(f"도구 agent {ag}: 도구 응답 {n_resp} 중 깨진 호출 (오류 {errs} + 값으로 돌려준 실패 {e['tool_soft']}) > {a.tool_fail_max:.0%} — 도구가 대상을 찾지 못한다 (환경 상태 · 세션)")
    # teacher 점수의 정렬 · 패딩 — 슬롯 평균으로는 안 보이는 꼬리 (기준값은 mopd1/s3 step 1~3 실측: 양수 0 · 손실 밖 0 · 연속 최장 1)
    tot_tok = sum(e["tokens"] for e in env.values())
    t_pos = {ag: e["t_pos"] for ag, e in sorted(env.items()) if e["t_pos"]}
    if t_pos:
        fail(f"복원한 teacher logprob (차이 + 학생 logprob) 이 양수인 토큰 {t_pos} — teacher 점수가 생성 토큰과 어긋났다")
    nl = {ag: e["nonloss_adv"] for ag, e in sorted(env.items()) if e["nonloss_adv"]}
    if nl:
        fail(f"생성 토큰이 아닌 자리에 0 이 아닌 차이 {nl} — teacher 점수가 생성 토큰과 어긋났다")
    zr = {ag: e["zero_run_max"] for ag, e in sorted(env.items()) if e["zero_run_max"] >= a.teacher_zero_run_max}
    zt = sum(e["t_zero_unsure"] for e in env.values())
    if zr:
        fail(f"teacher logprob 이 0 으로 채워진 구간 (학생은 불확실) — agent 별 행 끝의 최장 연속 {zr} ≥ {a.teacher_zero_run_max}: teacher 점수가 행보다 짧다")
    if tot_tok and zt / tot_tok > a.teacher_zero_frac_max:
        fail(f"teacher logprob 이 0 으로 채워진 토큰 (학생은 불확실) {zt}/{tot_tok} > {a.teacher_zero_frac_max}")
    rw = {ag: e["reward_pos_rows"] for ag, e in sorted(env.items()) if e["reward_pos_rows"] and ag not in a.reward_agent}
    if rw:
        fail(f"보상이 양수인 행 {rw} — skip_verification 이 듣지 않는 agent 가 있다 (허용 {a.reward_agent})")
    neg_min = {ag: e["reward_min"] for ag, e in sorted(env.items()) if e["reward_rows"] > e["reward_pos_rows"] and ag not in a.reward_agent}
    if neg_min:
        neg = {ag: [env[ag]["reward_rows"] - env[ag]["reward_pos_rows"], round(v, 6)] for ag, v in neg_min.items()}  # 반올림은 출력에만 쓴다
        print("negative rewards (행 수, 최솟값):", json.dumps(neg, ensure_ascii=False))
        if a.neg_reward_min is None:
            fail(f"보상이 음수인 행 {neg} — --neg-reward-min 이 없으면 --reward-agent 밖의 보상은 전부 0 이어야 한다")
        else:
            other = {ag: v for ag, v in neg.items() if ag not in a.neg_reward_agent}
            if other:
                fail(f"길이 감점 문구가 든 행이 없는 agent 에 음수 보상 {other} — effort shaping 으로 설명되지 않는다 (허용 {a.neg_reward_agent})")
            # 비교는 반올림 전 값으로 — 4 자리 반올림은 하한값 자체 (float32 −0.1184533 → −0.1185) 를 하한 아래로 민다 (검토 3 단계 N1)
            low = {ag: neg[ag] for ag, v in neg_min.items() if v < a.neg_reward_min}
            if low:
                fail(f"보상이 effort shaping 의 하한 {a.neg_reward_min:.6f} 보다 낮은 행 {low} — 길이 감점으로 설명되지 않는 음수 보상")
    for ag, e in sorted(env.items()):
        if e["masked"] >= 2 and e["masked"] / e["rows"] > a.agent_masked_max:
            fail(f"agent {ag}: sample_loss_mask 0 행 {e['masked']}/{e['rows']} > {a.agent_masked_max:.0%} — 그 환경의 행이 학습에서 빠진다")
    # agent 단위 — 슬롯 평균에 묻히는 오배정 (ms1b 실측: 학생 가중치 teacher 의 agent 19 종 전부 한도 안, 최소 271 토큰)
    for ag, e in sorted(env.items()):
        if e["tokens"] < a.agent_min_tokens:
            continue
        lim = max(a.noise_abs_max, a.noise_vs_rollout * e["abs_roll_sum"] / e["tokens"])
        mag = e["abs_gap_sum"] / e["tokens"]
        if routing[ag] in a.noise_slot and mag > lim:
            fail(f"잡음 슬롯의 agent {ag}: 평균 |차이| {mag:.4f} > {lim:.4f} — 학생 시작점이 아닌 teacher 가 채점했다")
        elif routing[ag] in a.real_slot and mag <= lim:
            insuff(f"실제 슬롯의 agent {ag}: 평균 |차이| {mag:.4f} ≤ agent 잡음 한도 {lim:.4f} — 학생과 구분되지 않는다 "
                   "(학생 가중치가 채점했거나 teacher 가 이 agent 에서 학생과 같다)")
    for ag, (lo, hi) in sorted(ref_bands.items()):
        e = env.get(ag)
        if not e or e["tokens"] < a.agent_min_tokens:
            insuff(f"참조 띠 agent {ag}: 생성 토큰 {e['tokens'] if e else 0} < {a.agent_min_tokens} — 대조할 수 없다")
            continue
        mag = e["abs_gap_sum"] / e["tokens"]
        if not lo <= mag <= hi:
            insuff(f"참조 띠 agent {ag}: 평균 |차이| {mag:.4f} 가 띠 [{lo}, {hi}] 밖 — 학생이나 그 teacher 의 가중치가 참조 때와 다르다")
    if a.require_long and not any(long_rows[s] for s in a.noise_slot):
        fail(f"잡음 슬롯에 총 길이 ≥ {a.long_min} 인 샘플이 없다 — teacher 메모리 탐침이 실행되지 않았다")
    for slot in a.noise_slot:
        for it in long_rows[slot]:
            if not it["gen_tokens"]:
                fail(f"긴 샘플 (총 {it['total_len']}) 의 생성 토큰이 0")
                continue
            lim = max(a.noise_abs_max, a.noise_vs_rollout * it["mean_abs_rollout"])
            mlim = max(a.noise_mean_max, 4 * it["sd"] / math.sqrt(it["gen_tokens"]))
            if abs(it["mean_gap"]) > mlim or it["mean_abs_gap"] > lim or it["clip"] or it["nonzero"] == 0:
                fail(f"긴 샘플 (총 {it['total_len']}, 슬롯 {slot}) 이 잡음 기준을 벗어난다 — 평균 {it['mean_gap']:.4f} (상한 {mlim:.4f}) · "
                     f"평균 |차이| {it['mean_abs_gap']:.4f} (상한 {lim:.4f}) · clip {it['clip']} · 비0 {it['nonzero']}/{it['gen_tokens']}")
    if a.driver_log:
        data_path, retries, log_dirs = run_facts(a.driver_log)
        print("run facts:", json.dumps({"train_data_path": data_path, "batch_retry_lines": retries, "log_dirs": log_dirs}, ensure_ascii=False))
        # 덤프가 이 런의 것인가 — 같은 tag 로 다시 띄우면 launch.sh 가 드라이버 로그를 덮어쓰고 덤프는 새 exp_NNN 에 쌓인다 (검토 3 단계 N5)
        if len(log_dirs) != 1:
            fail(f"드라이버 로그의 로그 디렉토리 줄 (Using log directory) 이 {len(log_dirs)} 개다 {log_dirs[:3]} — 덤프가 이 런의 것인지 확인할 수 없다")
        else:
            other = [d for d in dump_dirs if os.path.realpath(d) != os.path.realpath(log_dirs[0])]
            if other:
                fail(f"덤프 디렉토리 {other[:3]} 가 드라이버 로그의 로그 디렉토리 {log_dirs[0]} 와 다르다 — 이 런의 덤프가 아니다 (앞 시도의 덤프)")
        if retries:
            fail(f"드라이버 로그에 배치 재시도 줄 {retries} 개 (batch did not complete prompt groups) — 롤아웃이 실패해 배치가 다시 돌았다")
        check_data(data_path)
    elif a.expect_data:
        fail("--expect-data 는 --driver-log 가 필요하다")
    if a.fresh_slot and set(a.fresh_slot) - set(a.real_slot):
        fail(f"--fresh-slot {sorted(set(a.fresh_slot) - set(a.real_slot))} 는 --real-slot 이어야 한다")
    have_id = bool(a.driver_log and a.teacher_actors)
    if not have_id and (not a.no_identity or a.driver_log or a.teacher_actors):
        fail("teacher 신원 검사에는 --driver-log 와 --teacher-actors 가 둘 다 필요하다 — 끄려면 둘 다 빼고 --no-identity")
    elif have_id:
        ok_id, detail = teacher_identity(a.driver_log, routing, a.teacher_actors, a.driver_ip, fresh=a.fresh_slot)
        print("teacher identity:", json.dumps(detail, ensure_ascii=False))
        if ok_id is None:
            fail(f"teacher 신원 증거 부족 (멈춘다) — 적재 줄이나 액터를 맞추지 못했다: {detail.get('missing')}")
        elif not ok_id:
            fail(f"teacher 가 routing 과 다른 경로를 로드했다: {detail['mismatch']}")
        for path in a.fresh_slot:  # 새 teacher 슬롯의 행을 그 teacher 그룹이 채점했는가 — 채점 줄은 뒤 step 의 수집분도 세므로 덤프 행 수가 하한이다
            rows = (res.get(path) or {}).get("rows", 0)
            got = sum(t.get("scored_samples", 0) for t in detail["teachers"].values() if t.get("routing") == path)
            if got < rows:
                fail(f"새 teacher 슬롯 {path}: 드라이버 로그의 채점 줄 (teacher_logprob group=…) 샘플 {got} < 덤프의 그 슬롯 행 {rows} — 그 행을 다른 teacher 그룹이 채점했다")
        check_run_routing(run_routing(a.driver_log))
    verdict = "FAIL" if fails else "INSUFFICIENT" if insufficient else "PASS"
    print("dump verdict:", verdict)
    return {"PASS": 0, "FAIL": 1, "INSUFFICIENT": 2}[verdict]


if __name__ == "__main__":
    sys.exit(main())
