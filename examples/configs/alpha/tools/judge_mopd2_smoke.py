"""MOPD2 스모크 (MS1) · 본 런 첫 step (MS2) 판정 명령 — analyze_mopd_smoke.py 를 부르는 인자를 한 곳에 고정한다 (GATES.md "MS1 · MS2 의 MOPD2 적용").

슬롯은 build_mopd2_blend.TEACHERS 에서 읽는다: 학생 자신 (self) = 잡음 슬롯, 나머지 셋 (general · mixed · workplace) = 실제 슬롯.
routing 의 경로 집합이 TEACHERS_SWE (넷 + SWE teacher, 결정 117) 와 같으면 swe 도 실제 슬롯이다 — 그 변형은 --mode ms2 만 받는다 (swe_pivot 행이
실제 슬롯으로 옮겨 가 ms1 의 긴 행 탐침이 정의되지 않는다). SWE 슬롯에는 --fresh-slot 을 더한다: SWE teacher 는 학생 계열이라 차이가 잡음 바닥에
가까울 수 있고 ("증거 부족"), 그 판정은 낡은 변환 캐시 · 다른 teacher 그룹의 채점과 구분되지 않는다 — 이 런의 변환 저장 줄과 채점 줄 수로 가른다
(2026-12-15 검토 M1). SWE 경로에 배정된 agent 는 swe_pivot 하나여야 한다 (L2). routing 의 경로 집합이 두 표 어느 쪽과도 다르면 판정하지 않고 실패한다. 음성 대조 (mopd2_smoke_selftest.py) 도 이 스크립트를 부른다 — 대조와 실제 판정이 같은 명령을 탄다.

고정 인자와 출처:
  --noise-slot <self>          학생의 시작 체크포인트를 teacher 로 올린 슬롯. step 1 에는 가중치가 같고 step 2 · 3 은 warmup (lr 1e-7 → 2e-6) 두 번 뒤다.
                               기준은 MOPD1 MS1 의 잡음 슬롯 기준 그대로 (|평균| ≤ 0.01 · 평균 |차이| ≤ max(0.05, 3 × 평균 |학생 − 롤아웃|))
  --real-ratio-min 0           MS1 의 "실제 ≥ 5 × 잡음" 은 쓰지 않는다 — 그 기준은 SFT 에서 멀리 간 s2r 228 한 teacher 용이었고, MOPD2 의 teacher 둘은
                               학생에서 갈라 90 · 114 step 만 학습했다 (차이의 크기를 모른다). 실제 슬롯은 잡음 바닥 (같은 덤프의 self 슬롯 95% 상한) 을
                               넘지 못하면 "증거 부족" (rc 2, 보고) 이고, 학생 가중치를 올린 teacher 는 신원 검사 (필수) 가 FAIL 로 잡는다
  --default-turn-cap 1         max_steps 1 가드 (레시피 ④) — 단일 턴 agent 의 생성 구간은 1
  --turn-cap …                 Gym 설정의 max_steps: ns_tools 50 · indirect_prompt_injection 5 · workplace_assistant 6
  --tool-agent …=0.8           도구 응답이 있는 행의 최소 비율. 학생 (MOPD1 120) 실측: workplace 96.8% (2,180 롤아웃, p0_measure/wpa/val_mopd1) ·
                               IPI 99.9 ~ 100% (2,048 × 3, p0_measure/mixed/s1b_1211)
  --tool-error-max 0.30        도구 응답 중 오류 비율 상한. 같은 롤아웃의 실측: workplace 4.84% (365/7,542 — 감싼 오류 359 · HTTP 오류 본문 6) ·
                               IPI 1.95% (101/5,172 — 98 · 3). 행을 n 개씩 20,000 번 재표집한 99.9% 분위는 0.17 (workplace 24 행) · 0.19 (IPI 16 행),
                               최대 0.31 (IPI 16 행, 20,000 번 중 1 번). 앞 판의 "오류 0 건 · 상한 10%" 는 감싸지 않은 문구만 세던 결함의 수치였다 (검토 2 단계 H1)
  --tool-http-error-max 0.10   HTTP 오류 본문 ({"detail": …}) 비율 상한. 실측 0.08% · 0.06%, 재표집 최대 0.045. 세션 · 경로가 깨지면 이 종류가 는다
  --tool-unparsed-max 0.10     JSON 이 아닌 도구 응답 본문의 비율 상한 (실측 0) — 넘으면 오류 판별이 본문 형식을 못 읽는 상태다. 이 종류도 오류 합계에 든다
  --tool-fail-max 0.50         (오류 + 도구가 값으로 돌려준 실패) 비율 상한. "값으로 돌려준 실패" 는 형식은 정상인데 내용이 실패인 본문이다
                               (`{"output":"{\"error\": \"Property … not found.\"}"}` · `{"output":"Field '…' not found. …"}`). 학생 실측: workplace 4.93% (372/7,542) ·
                               IPI 3.81% (197/5,172), 오류와 합쳐 9.8% · 5.8%. 행을 n 개씩 20,000 번 × 씨앗 3 재표집한 합의 99.9% 분위 ≤ 0.25, 최대 0.31
                               (workplace 24 · 31 행, IPI 16 · 30 행). 환경 상태가 비어 모든 호출이 "not found" 면 100% 다 (검토 3 단계 N6)
  --tool-record-agent          ns_tools 는 세기만 한다 — 표준 출력 원문을 돌려줘 JSON 이 아닌 본문이 정상이다 (실측 {"error": …} 0.3% · {"detail": …} 0.03%)
  --reward-agent               구조화 출력 v4 만 — 그 밖의 agent 에 양수 보상이 찍히면 skip_verification 이 듣지 않은 것이다
  --neg-reward-min             effort shaping (env.nemo_gym.effort_levels) 은 skip 과 무관하게 돈다: 원래 보상 0 · `{reasoning effort: efficient}` 행의 마지막 응답이
                               low_ub 15,000 토큰을 넘으면 보상 = low_penalty 1 × low_weight 0.1 × (1 − 길이/15,000) < 0. 길이는 생성 상한 32,768 이하이므로
                               하한은 0.1 × (1 − 32,768/15,000) = −0.1185. 그보다 낮은 음수는 FAIL (비교는 반올림 전 값). mopd1/s3 덤프 120 개 전수: 음수 5 행 (벌점 전 값으로는 6 행 — 옛 벌점 코드가 step 68 의 한 행을 0 으로 지웠다)
                               (step 34 · 35 · 56 · 73 · 84, 전부 mcqa, 최소 −0.0798) — 값이 위 식과 float32 로 같다
  --neg-reward-agent           음수 보상을 허용하는 agent = 블렌드 (routing 파일의 짝) 에서 마지막 user 턴에 low_string 이 든 행이 있는 agent.
                               rollouts._apply_effort_shaping 과 같은 방식으로 읽는다. mopd2_v1 은 mcqa 135 행뿐 · 스모크 블렌드는 0 행 (→ 스모크에서는 음수가 전부 FAIL)
  --ref-band                   아래 REF_BAND — General teacher 와 학생이 MOPD1 끝과 같다는 것을 instruction_following 행으로 대조한다 (보고)
  --expect-data                routing 파일의 짝 블렌드 — launch.sh 는 DATA 를 안 주면 기본 블렌드 (rlvr1) 를 넣는다
  --require-long               ms1 = 1 (긴 행 2 개가 self 슬롯에 있어야 한다) · ms2 = 0 (본 블렌드는 프롬프트 32,768 상한)

  python judge_mopd2_smoke.py --mode ms1|ms2 --routing <blend>.routing.yaml --driver-log <tag>.log --teacher-actors <actors.json> \
      --driver-ip <드라이버 노드 IP> <dump 디렉토리 하나>/train_data_step[1-3].jsonl
  python judge_mopd2_smoke.py --mode ms1|ms2 --log-only --routing <blend>.routing.yaml --driver-log <tag>.log --driver-ip <IP>
      기동 직후 (드라이버 로그에 Final config 가 찍힌 뒤) 의 빠른 확인 — 학습 데이터 경로와 런 라우팅만 본다. 본 판정을 대신하지 않는다.
종료 코드는 analyze_mopd_smoke.py 그대로: 0 PASS · 1 FAIL · 2 증거 부족. 사용법 오류 · 인자 불일치도 1 이다 (2 가 아니다 — 검토 3 단계 N4).
판정이 실제로 돌았는지는 출력의 `dump verdict:` · `log-only verdict:` 줄로 확인한다 — 그 줄이 없으면 판정은 돌지 않았다.
"""

import argparse
import functools
import json
import os
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_mopd2_blend as B  # noqa: E402

TURN_CAPS = {"ns_tools_simple_agent": 50, "indirect_prompt_injection_simple_agent": 5, "workplace_assistant_simple_agent": 6}
TOOL_AGENTS = {"workplace_assistant_simple_agent": 0.8, "indirect_prompt_injection_simple_agent": 0.8}
TOOL_RECORD = ["ns_tools_simple_agent"]
TOOL_ERROR_MAX, TOOL_HTTP_ERROR_MAX, TOOL_UNPARSED_MAX, TOOL_FAIL_MAX = 0.30, 0.10, 0.10, 0.50
REWARD_AGENTS = ["structured_outputs_v4_simple_agent"]  # non_executing_simple_agent — skip_verification 을 읽지 않는다 (레시피 머리말 ⑤)
# 레시피 값: env.nemo_gym.effort_levels {low_weight 0.1 · low_penalty 1 · low_ub 15000} · policy.generation.max_new_tokens 32768
EFFORT_LOW_WEIGHT, EFFORT_LOW_PENALTY, EFFORT_LOW_UB, MAX_NEW_TOKENS = 0.1, 1.0, 15000, 32768
EFFORT_LOW_STRING = "{reasoning effort: efficient}"  # env.nemo_gym.effort_levels.low_string
NEG_REWARD_MIN = EFFORT_LOW_PENALTY * EFFORT_LOW_WEIGHT * (1.0 - MAX_NEW_TOKENS / EFFORT_LOW_UB) - 1e-6  # −0.1185
# General teacher (640) 와 학생 (mopd1/s3 step 120 가중치) 은 MOPD1 끝과 같다 → instruction_following 행의 평균 |차이| 는 mopd1/s3 step 118~120 의
# 값 (222 행 · 2,186,855 토큰 · 풀 평균 0.2002, step 별 0.2007 · 0.1999 · 0.2000) 근처여야 한다. 띠 = 그 222 행을 n 행씩 20,000 번 재표집한 0.5 ~ 99.5%.
# n 은 스모크 15 행 (블렌드의 IF 행 수) · 본 런 3 step 약 230 행 (512 × 3 × 15%). 띠 밖 = 증거 부족 (보고) — 학생이나 General teacher 의 변환 캐시가 낡았을 때 걸린다.
REF_BAND = {"ms1": ("instruction_following_simple_agent", 0.149, 0.247), "ms2": ("instruction_following_simple_agent", 0.187, 0.214)}


class _Parser(argparse.ArgumentParser):
    """사용법 오류의 종료 코드를 1 로 낸다 — argparse 기본값 2 는 "증거 부족" 과 겹친다 (검토 3 단계 N4)."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


@functools.lru_cache(maxsize=None)
def _effort_agents(path, mtime, size):
    out = set()
    with open(path) as f:
        for line in f:
            if EFFORT_LOW_STRING not in line:  # 문구에 JSON 이 바꿔 쓰는 문자가 없다 — 줄에 없으면 행에도 없다
                continue
            row = json.loads(line)
            inp = row["responses_create_params"]["input"]
            if not isinstance(inp, list):
                continue
            # rollouts._apply_effort_shaping 과 같은 읽기: 마지막 user 턴의 content
            prompt = next((m["content"] for m in reversed(inp) if isinstance(m, dict) and m.get("role") == "user" and "content" in m), "")
            if EFFORT_LOW_STRING in prompt:
                ref = row["agent_ref"]
                ref = ref[0] if isinstance(ref, list) else ref
                out.add(ref["name"])
    return tuple(sorted(out))


def effort_agents(blend_path):
    """블렌드에서 길이 감점 (effort shaping) 이 걸릴 수 있는 agent — 음수 보상은 이 agent 의 행에서만 나올 수 있다."""
    st = os.stat(blend_path)
    return _effort_agents(os.path.realpath(blend_path), st.st_mtime_ns, st.st_size)


def build_args(mode, routing_path, driver_log, teacher_actors, driver_ip, dumps, tokenizer=None, log_only=False):
    routing = yaml.safe_load(open(routing_path)) or {}
    paths = set(routing.values())
    # teacher 표는 routing 의 경로 집합으로 고른다 — 넷 (mopd2_v1) 이거나 SWE teacher 를 더한 다섯 (mopd2_swe_v1, 결정 117). 그 밖은 사용법 오류.
    fresh = []
    if paths == set(B.TEACHERS.values()):
        teachers, real = B.TEACHERS, ("general", "mixed", "workplace")
    elif paths == set(B.TEACHERS_SWE.values()):
        if mode != "ms2":  # ms1 의 긴 행 탐침 (--require-long) 은 잡음 슬롯의 swe_pivot 행으로 정의됐다 — 다섯 teacher 에서는 그 행이 실제 슬롯이다
            raise SystemExit("SWE teacher 변형 (teacher 다섯) 은 --mode ms2 (본 런 첫 3 step) 판정만 정의돼 있다")
        teachers, real = B.TEACHERS_SWE, ("general", "mixed", "workplace", "swe")
        swe_agents = {ag for ag, path in routing.items() if path == teachers["swe"]}
        if swe_agents != {B.SWE_AGENT}:  # routing 파일과 레시피가 함께 틀린 경우 — 정합 검사 (런 라우팅 = routing) 는 이것을 못 본다 (검토 L2)
            raise SystemExit(f"SWE teacher 에 배정된 agent 가 {{{B.SWE_AGENT}}} 가 아니다: {sorted(swe_agents)}")
        fresh = [teachers["swe"]]
    else:
        raise SystemExit("routing 의 teacher 경로가 build_mopd2_blend.TEACHERS · TEACHERS_SWE 어느 쪽과도 다르다 — "
                         f"TEACHERS 와의 차이 {sorted(paths ^ set(B.TEACHERS.values()))} · TEACHERS_SWE 와의 차이 {sorted(paths ^ set(B.TEACHERS_SWE.values()))}")
    missing = sorted((set(TURN_CAPS) | set(TOOL_AGENTS) | set(TOOL_RECORD) | set(REWARD_AGENTS) | {REF_BAND[mode][0]}) - set(routing))
    if missing:
        raise SystemExit(f"routing 에 없는 agent: {missing}")
    args = list(dumps) + ["--routing", routing_path, "--noise-slot", teachers["self"], "--real-ratio-min", "0",
                          "--require-long", "1" if mode == "ms1" else "0", "--default-turn-cap", "1",
                          "--tokenizer", tokenizer or teachers["self"], "--driver-ip", driver_ip]
    for name in real:
        args += ["--real-slot", teachers[name]]
    if not log_only:  # 새 teacher 슬롯 (SWE) — 이 런의 변환 저장 줄 + 채점 줄 수 (검토 M1). --log-only 는 신원을 보지 않는다
        for path in fresh:
            args += ["--fresh-slot", path]
    for ag, cap in sorted(TURN_CAPS.items()):
        args += ["--turn-cap", f"{ag}={cap}"]
    for ag, frac in sorted(TOOL_AGENTS.items()):
        args += ["--tool-agent", f"{ag}={frac}"]
    for ag in TOOL_RECORD:
        args += ["--tool-record-agent", ag]
    args += ["--tool-error-max", str(TOOL_ERROR_MAX), "--tool-http-error-max", str(TOOL_HTTP_ERROR_MAX), "--tool-unparsed-max", str(TOOL_UNPARSED_MAX),
             "--tool-fail-max", str(TOOL_FAIL_MAX)]
    for ag in REWARD_AGENTS:
        args += ["--reward-agent", ag]
    args += ["--neg-reward-min", f"{NEG_REWARD_MIN:.6f}"]
    ag, lo, hi = REF_BAND[mode]
    args += ["--ref-band", f"{ag}={lo},{hi}"]
    # 런이 읽었어야 할 블렌드 = routing 파일의 짝 (<blend>.routing.yaml ↔ <blend>.jsonl)
    if not routing_path.endswith(".routing.yaml"):
        raise SystemExit(f"routing 파일 이름이 <blend>.routing.yaml 이 아니다: {routing_path}")
    blend = routing_path[:-len(".routing.yaml")] + ".jsonl"
    args += ["--expect-data", blend]
    if not log_only:  # 음수 보상을 허용할 agent 는 블렌드에서 읽는다 (없으면 음수 보상은 전부 FAIL)
        for ag in effort_agents(blend):
            args += ["--neg-reward-agent", ag]
    # 신원 인자는 준 것만 넘긴다 — 빠지면 분석기가 FAIL 한다 (여기서 채우거나 끄지 않는다)
    if driver_log:
        args += ["--driver-log", driver_log]
    if teacher_actors:
        args += ["--teacher-actors", teacher_actors]
    if log_only:
        args += ["--log-only"]
    return args


def main() -> int:
    ap = _Parser()
    ap.add_argument("dumps", nargs="*")
    ap.add_argument("--mode", required=True, choices=["ms1", "ms2"])
    ap.add_argument("--routing", required=True)
    ap.add_argument("--driver-log")
    ap.add_argument("--teacher-actors")
    ap.add_argument("--driver-ip", required=True, help="드라이버 (launch.sh 를 돌린) 노드의 IP — 로그에서 ip= 가 없는 줄의 노드. 세션마다 바뀐다")
    ap.add_argument("--tokenizer", help="기본: 학생 체크포인트")
    ap.add_argument("--log-only", action="store_true", help="덤프 없이 드라이버 로그의 Final config 만 본다 (기동 직후의 빠른 확인)")
    a = ap.parse_args()
    if not a.log_only and not a.dumps:
        ap.error("덤프 경로가 필요하다 (--log-only 가 아니면)")
    args = build_args(a.mode, a.routing, a.driver_log, a.teacher_actors, a.driver_ip, a.dumps, a.tokenizer, a.log_only)
    cmd = [sys.executable, "-I", os.path.join(HERE, "analyze_mopd_smoke.py")] + args
    print("judge:", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
