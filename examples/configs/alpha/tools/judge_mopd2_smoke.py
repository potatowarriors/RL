"""MOPD2 스모크 (MS1) · 본 런 첫 step (MS2) 판정 명령 — analyze_mopd_smoke.py 를 부르는 인자를 한 곳에 고정한다 (GATES.md "MS1 · MS2 의 MOPD2 적용").

슬롯은 build_mopd2_blend.TEACHERS 에서 읽는다: 학생 자신 (self) = 잡음 슬롯, 나머지 셋 (general · mixed · workplace) = 실제 슬롯.
routing 의 경로 집합이 TEACHERS 와 다르면 판정하지 않고 실패한다. 음성 대조 (mopd2_smoke_selftest.py) 도 이 스크립트를 부른다 — 대조와 실제 판정이 같은 명령을 탄다.

고정 인자와 출처:
  --noise-slot <self>          학생의 시작 체크포인트를 teacher 로 올린 슬롯. step 1 에는 가중치가 같고 step 2 · 3 은 warmup (lr 1e-7 → 2e-6) 두 번 뒤다.
                               기준은 MOPD1 MS1 의 잡음 슬롯 기준 그대로 (|평균| ≤ 0.01 · 평균 |차이| ≤ max(0.05, 3 × 평균 |학생 − 롤아웃|))
  --real-ratio-min 0           MS1 의 "실제 ≥ 5 × 잡음" 은 쓰지 않는다 — 그 기준은 SFT 에서 멀리 간 s2r 228 한 teacher 용이었고, MOPD2 의 teacher 둘은
                               학생에서 갈라 90 · 114 step 만 학습했다 (차이의 크기를 모른다). 실제 슬롯은 잡음 바닥 (같은 덤프의 self 슬롯 95% 상한) 을
                               넘지 못하면 "증거 부족" (rc 2, 보고) 이고, 학생 가중치를 올린 teacher 는 신원 검사 (필수) 가 FAIL 로 잡는다
  --default-turn-cap 1         max_steps 1 가드 (레시피 ④) — 단일 턴 agent 의 생성 구간은 1
  --turn-cap …                 Gym 설정의 max_steps: ns_tools 50 · indirect_prompt_injection 5 · workplace_assistant 6
  --tool-agent …=0.8           도구 응답이 있는 행의 최소 비율. 학생 (MOPD1 120) 실측: workplace 96.8% (2,180 롤아웃, p0_measure/wpa/val_mopd1) ·
                               IPI 99.9 ~ 100% (2,048 × 3, p0_measure/mixed/s1b_1211). 오류 응답은 두 측정 모두 0 건 — 상한 10%
  --reward-agent               구조화 출력 v4 만 — 그 밖의 agent 에 보상이 찍히면 skip_verification 이 듣지 않은 것이다 (MOPD1 덤프는 전부 0)
  --ref-band                   아래 REF_BAND — General teacher 와 학생이 MOPD1 끝과 같다는 것을 instruction_following 행으로 대조한다 (보고)
  --expect-data                routing 파일의 짝 블렌드 — launch.sh 는 DATA 를 안 주면 기본 블렌드 (rlvr1) 를 넣는다
  --require-long               ms1 = 1 (긴 행 2 개가 self 슬롯에 있어야 한다) · ms2 = 0 (본 블렌드는 프롬프트 32,768 상한)

  python judge_mopd2_smoke.py --mode ms1|ms2 --routing <blend>.routing.yaml --driver-log <tag>.log --teacher-actors <actors.json> \
      --driver-ip <드라이버 노드 IP> <dump>/train_data_step[1-3].jsonl
종료 코드는 analyze_mopd_smoke.py 그대로: 0 PASS · 1 FAIL · 2 증거 부족.
"""

import argparse
import os
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_mopd2_blend as B  # noqa: E402

TURN_CAPS = {"ns_tools_simple_agent": 50, "indirect_prompt_injection_simple_agent": 5, "workplace_assistant_simple_agent": 6}
TOOL_AGENTS = {"workplace_assistant_simple_agent": 0.8, "indirect_prompt_injection_simple_agent": 0.8}
REWARD_AGENTS = ["structured_outputs_v4_simple_agent"]  # non_executing_simple_agent — skip_verification 을 읽지 않는다 (레시피 머리말 ⑤)
# General teacher (640) 와 학생 (mopd1/s3 step 120 가중치) 은 MOPD1 끝과 같다 → instruction_following 행의 평균 |차이| 는 mopd1/s3 step 118~120 의
# 값 (222 행 · 2,186,855 토큰 · 풀 평균 0.2002, step 별 0.2007 · 0.1999 · 0.2000) 근처여야 한다. 띠 = 그 222 행을 n 행씩 20,000 번 재표집한 0.5 ~ 99.5%.
# n 은 스모크 15 행 (블렌드의 IF 행 수) · 본 런 3 step 약 230 행 (512 × 3 × 15%). 띠 밖 = 증거 부족 (보고) — 학생이나 General teacher 의 변환 캐시가 낡았을 때 걸린다.
REF_BAND = {"ms1": ("instruction_following_simple_agent", 0.149, 0.247), "ms2": ("instruction_following_simple_agent", 0.187, 0.214)}


def build_args(mode, routing_path, driver_log, teacher_actors, driver_ip, dumps, tokenizer=None):
    routing = yaml.safe_load(open(routing_path)) or {}
    paths = set(routing.values())
    if paths != set(B.TEACHERS.values()):
        raise SystemExit(f"routing 의 teacher 경로가 build_mopd2_blend.TEACHERS 와 다르다: {sorted(paths ^ set(B.TEACHERS.values()))}")
    missing = sorted((set(TURN_CAPS) | set(TOOL_AGENTS) | set(REWARD_AGENTS) | {REF_BAND[mode][0]}) - set(routing))
    if missing:
        raise SystemExit(f"routing 에 없는 agent: {missing}")
    args = list(dumps) + ["--routing", routing_path, "--noise-slot", B.TEACHERS["self"], "--real-ratio-min", "0",
                          "--require-long", "1" if mode == "ms1" else "0", "--default-turn-cap", "1",
                          "--tokenizer", tokenizer or B.TEACHERS["self"], "--driver-ip", driver_ip]
    for name in ("general", "mixed", "workplace"):
        args += ["--real-slot", B.TEACHERS[name]]
    for ag, cap in sorted(TURN_CAPS.items()):
        args += ["--turn-cap", f"{ag}={cap}"]
    for ag, frac in sorted(TOOL_AGENTS.items()):
        args += ["--tool-agent", f"{ag}={frac}"]
    for ag in REWARD_AGENTS:
        args += ["--reward-agent", ag]
    ag, lo, hi = REF_BAND[mode]
    args += ["--ref-band", f"{ag}={lo},{hi}"]
    # 런이 읽었어야 할 블렌드 = routing 파일의 짝 (<blend>.routing.yaml ↔ <blend>.jsonl)
    assert routing_path.endswith(".routing.yaml"), routing_path
    args += ["--expect-data", routing_path[:-len(".routing.yaml")] + ".jsonl"]
    # 신원 인자는 준 것만 넘긴다 — 빠지면 분석기가 FAIL 한다 (여기서 채우거나 끄지 않는다)
    if driver_log:
        args += ["--driver-log", driver_log]
    if teacher_actors:
        args += ["--teacher-actors", teacher_actors]
    return args


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--mode", required=True, choices=["ms1", "ms2"])
    ap.add_argument("--routing", required=True)
    ap.add_argument("--driver-log")
    ap.add_argument("--teacher-actors")
    ap.add_argument("--driver-ip", required=True, help="드라이버 (launch.sh 를 돌린) 노드의 IP — 로그에서 ip= 가 없는 줄의 노드. 세션마다 바뀐다")
    ap.add_argument("--tokenizer", help="기본: 학생 체크포인트")
    a = ap.parse_args()
    args = build_args(a.mode, a.routing, a.driver_log, a.teacher_actors, a.driver_ip, a.dumps, a.tokenizer)
    cmd = [sys.executable, "-I", os.path.join(HERE, "analyze_mopd_smoke.py")] + args
    print("judge:", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
