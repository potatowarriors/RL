"""미학습 풀 측정 (`runs/mixed_pool_profile.sh`) 두 실행을 같은 행끼리 짝지어 비교한다 (CPU, RL_PLAN 결정 119).

쓰임: 같은 표본 행 · 같은 실행기로 잰 기준 모델 (MOPD1 학생) 과 새 모델 (MOPD2 학생 · 혼합 teacher) 의 풀별 보상 차.
  python mixed_pool_compare.py compare --base <기준 실행 dir> --new <라벨>=<실행 dir> --expect-ck <라벨>=<ckpt 경로 끝부분> \
      --pools calendar so_v4 ipi ipi_nocap ipi_hf --m <비교 수> [--same-model-ref <라벨>=<기준과 같은 모델의 다른 실행 dir>] \
      [--calendar-grader <Gym>/resources_servers/calendar/utils.py] [--accept-diff '<경로>=<기준 쪽 sha256>:<대상 쪽 sha256>:<사유>'] \
      [--seen <모델 라벨>:<이름>=<블렌드.jsonl>] [--heldout <이름>=<검증.jsonl>] [--out 결과.json]
  python mixed_pool_compare.py fingerprint --ckpt <hf dir> --out <실행 dir>/stack_fingerprint.json     # 서빙 노드에서, 그 실행을 띄우기 직전에
  python mixed_pool_compare.py selftest <빈 scratch dir>
종료 코드: 0 = 비교 가능 · 경고 없음, 3 = 비교 가능 · 경고 있음 (결론 전에 경고를 하나씩 확인한다), 2 = 비교 불가 항목 있음.

비교 전에 "두 실행이 모델만 다른가" 를 검사한다. 하나라도 깨지면 그 모델 · 풀은 **비교 불가** 로 적고 차이를 결론으로 내지 않는다:
  V1 실행 상태 — `status` 가 `DONE rc=0`, 인프라 표지 0 · 엔진 정체 0, 풀이 `ok_pools` 에 있고 `failed_pools` 에 없다, STUB=0
  V2 실행 조건 — run.log 의 armed 줄이 정확히 하나이고 (다시 띄울 때는 새 tag) n · repeats · cap · seed 가 같다. 서버 프로세스 인자 (`serve_check.json`:
     엄격 도구 호출 환경변수 · 도구 · reasoning 파서 · max_model_len · GDN 상태 dtype · prefix caching) 가 서버 8 개와 두 실행에서 모두 같고 호스트가 같다
  V3 모델 — 새 실행의 armed ckpt 가 `--expect-ck` 로 끝나고 기준과 다르며, 서버 8 개가 실제로 그 ckpt 를 올렸다. `--same-model-ref` 는 기준과 같은 ckpt 여야 한다
  V4 입력 — `input*/manifest.json` 의 풀 sha256 이 같고, 롤아웃마다 남은 입력 행 (materialized) 의 해시가 과제 번호별로 같다
  V5 롤아웃 — 과제마다 롤아웃 번호가 정확히 0 … repeats−1, failures 파일이 있고 비었으며, 보상이 [0, 1] 의 유한한 수.
     두 실행의 롤아웃 파일이 같은 바이트면 독립된 실행이 아니다 (같은 dir 를 두 번 준 경우)
  V6 코드 — `file_hashes.txt` (채점기 · agent · 모델 서버 설정 · 도구) 와 `venv_state*.txt` (서버 venv 의 설치 패키지 · 복사 설치된 Gym 코드) 에서 다른 항목은
     `--accept-diff` 에 경로 · 양쪽 해시가 정확히 있어야 한다 (없는 쪽은 `-`). 쓰이지 않은 승인 항목은 경고다
  V7 서빙 스택 — 두 실행 dir 에 `stack_fingerprint.json` 이 있으면: 지문이 그 실행의 것이어야 하고 (호스트 = 서버 호스트, ckpt = armed ckpt, 찍은 시각이
     armed 직전 30 분 안), 서빙 스크립트 · vLLM 플러그인 · 서빙 venv 패키지 목록 · GPU UUID · 드라이버가 같아야 하며, ckpt 의 가중치 아닌 파일
     (샘플링 기본값 · 토크나이저 · 모델 코드) 이 같아야 한다. 가중치 지문은 모델 비교면 달라야, 같은 모델 대조면 같아야 한다.
     한쪽에라도 지문이 없으면 실패가 아니라 "서빙 스택 미확인" 으로 판정 줄에 남는다 — 모델 비교 (--base 와 --new) 의 어느 쪽이 없으면 경고 (종료 코드 3),
     지문이 생기기 전에 잰 같은 모델 대조 쪽만 없으면 표시만 한다
  V8 재채점 — `--calendar-grader` 를 주면 두 실행의 calendar 롤아웃을 그 채점기로 다시 채점해 기록된 보상과 모두 같아야 한다 (Gym `calendar/app.py` `verify` 와
     같은 절차). 채점기 · 서버가 실행 도중 고장 나 0 점을 준 경우와, 채점기 변경이 보상을 바꾼 경우를 잡는다. 다른 풀은 재채점하지 않는다 (판정 줄에 남는다)
경고 (판정 줄의 경고 건수 · 종료 코드 3 — 고장의 정황이지만 실제 모델 차이로도 날 수 있어 사람이 원자료로 가른다).
아래 "보류" 가 붙은 경고가 난 풀의 모델 비교는 **판단 보류** 로 적는다 (계산상 구분 여부는 함께 적되 결론으로 쓰지 않는다):
  완료 순서 (보류): 과제를 그 실행에서 끝난 순서 (롤아웃 파일의 줄 위치 평균) 로 네 토막 내 토막별 Δ 가 같은지 본다. 두 실행의 순서로 각각.
     p 는 순서를 섞는 순열 검정이다 (과제별 Δ 는 0 이 많아 χ² 근사가 느슨하다 — 12-11 자료의 귀무 모의에서 확인). 기준은 p < 0.05/(2m).
     실행 도중의 고장 (어느 시각 이후 0 점) 을 잡는다. 과제 번호는 보낸 순서가 아니다 — 롤아웃 파일은 끝난 순서로 쓰인다.
     짧은 창 (롤아웃의 3 ~ 10%) 에 몰린 조용한 고장은 일부 빠져나간다 (3 차 검토 모의: ipi_hf 마지막 3% 에서 10 회 중 5 회).
  인프라 의심 롤아웃 (보류): usage 없음 (모델 서버가 문맥 · 상한 초과 400 을 받으면 Gym 이 usage 없는 빈 메시지 · incomplete 응답을 만든다) ·
     빈 출력 (출력 항목 없음 · 출력 토큰 0) · status 가 completed · incomplete 가 아님 (이 둘은 Gym 0.6.0 변환기가 만들지 않는 모양 — 방어용) ·
     도구 핸들러 예외로 볼 수 없는 도구 예외 (HANDLER_EXC 밖의 종류 · 종류 표기가 없는 오류) · 리소스 서버의 오류 응답이 도구 출력으로 넘어온 것
     (도구 출력이 JSON 객체가 아님 — Gym 예외 미들웨어의 500 본문은 `repr(e)` 의 JSON 문자열이다 · `{"detail": "Session not initialized…"}` 세션 유실) ·
     `error_type=schema_error` (스키마는 입력 자료다). 12-11 기준 실행은 10,240 롤아웃 · 도구 출력 15,277 개에서 0 건이다 — 한 건이라도 있으면 경고하고 그 풀을 보류한다.
     도구 출력은 구조로 읽는다 (JSON 객체의 `output` 이 `Error executing tool` 로 시작 · `detail` 이 그 문구로 시작) — 모델이 쓴 글을 되읽은 본문 속 문구에는 걸리지 않는다.
     여러 턴 가운데 뒤쪽 턴만 빈 응답인 경우는 앞 턴의 usage 가 남아 못 가른다 (한계).
     서명은 고장의 일부에만 남을 수 있다 (4 차 검토: 151 건 고장 중 18 건만 서명). 그래서 서명 있는 롤아웃만 감싸는 최악 대입 Δ 범위와 끝난 순서 위치는
     참고로만 찍는다 — 서버 로그로 원인을 확인하기 전에는 결론으로 쓰지 않는다.
  기준과 새 실행의 armed 시각이 SESSION_SECONDS (12 시간) 넘게 떨어져 있다 (보류) — 날짜 · 환경 차이가 섞인다. 같은 모델 대조로 덮지 않는다
     (문턱 방식은 날짜 효과 2 SE 에서 풀당 거짓 "구분됨" 1.4% · 검출 48%, 같은 날 실행을 기준으로 쓰면 98.6% — 4 차 검토 모의).
     → 새 실행과 같은 세션에 잰 같은 모델 실행을 `--base` 로 써서 호출한다.
  같은 모델 대조가 구분됨 (보류) · 같은 모델 대조를 줬는데 그 풀의 잡음 상한을 못 냄 (보류) · 같은 모델 대조의 그 풀에 보류 사유가 있음 (보류) ·
  모델 비교의 어느 쪽에 지문이 없음 · 대응 검증 실패 · 쓰이지 않은 승인 ·
  모델 비교가 있는데 같은 모델 대조가 없음 — 기준 실행에만 있는 서명 없는 고장은 같은 날 대조만이 잡는다 (5 차 검토: 기준 실행의 ipi_hf 롤아웃 6% 를
     조용히 0 점으로 → 대조 없이는 새 모델이 "구분됨" 이고 붙는 것은 이 경고 하나뿐이다, 같은 날 대조를 주면 대조가 구분돼 보류).
모델 행동 서명 (경고 · 보류 없음 — 보상 차이의 설명 후보로 나란히 적는다): 도구 핸들러 예외 (TypeError 등 HANDLER_EXC — 핸들러는 세션별 env 사본과 인자의
  순수 함수라 입력 행과 모델의 호출로 결정된다. 모델이 인자를 잘못 준 경우와 입력 행의 env 모양 탓인 경우가 섞여 있다) · 생성 상한 잘림 (status incomplete) ·
  사고 미완 · 빈 메시지. 구간이 0 을 빼면 별표. 한쪽 실행에만 있는 예외 종류는 그 줄에 적는다 (경고 아님).
  모델이 망가뜨린 도구 이름 · 인자에 대한 서버 응답 (`Not Found` · `Unknown tool` · `Invalid tool call arguments`) 은 세지 않는다 (기준 실행에 5 건).
  서빙 쪽 고장이 이 서명으로만 드러나면 이 도구는 못 잡는다. 서버 한 대만 조용히 나쁜 답을 내는 고장처럼 서명이 없는 것도 못 잡는다
  (4 차 검토: ipi_hf 롤아웃 6.25% 를 서명 없이 0 점으로 → "구분됨" · 종료 코드 0).
그 밖의 한계: 핸들러 버그로 HANDLER_EXC 밖의 예외 (UnboundLocalError 등) 가 나면 인프라 의심으로 세어 과하게 보류한다 (12-11 기준 도구 출력 15,277 개에 0 건) ·
  같은 모델 대조는 고장이 없어도 풀마다 5% 로 구분되므로 다섯 풀 가운데 하나 이상이 우연히 보류될 확률이 약 23% 다 · 잡음 상한은 한 번 실현된 값이다.
운용 (결론을 내는 호출): `--base <새 실행들과 같은 날 · 같은 노드에서 잰 기준 모델> --same-model-ref <그날 한 번 더 잰 기준 모델> --new …`.
  `--m` 은 한 보고에 함께 싣는 비교 수 전체다 — 기준 모델 대비 두 모델 × 다섯 풀 (10) 에 teacher 대 학생 직접 비교 (5) 를 함께 실으면 두 호출 모두 `--m 15`.
  teacher 대 학생 직접 비교 (`--base <학생 실행> --new teacher=…`) 는 학생을 한 번만 재므로 같은 모델 대조가 없다 (경고 · 잡음 바닥 미측정 — 한계로 적는다).
  그 호출은 늘 종료 코드 3 이다 — 판정 줄의 "대조 없음 말고 경고 N 건" 이 0 인지 본다.
  다른 날의 같은 모델 실행 (12-11 `s1b_1211`) 은 결론 호출의 대조로 넣지 않는다 — 넣으면 잡음 상한이 날짜 효과만큼 커지고 대조가 구분되면 그 풀이 보류된다.
  날짜 차이는 따로 호출해 (`--base <오늘 기준 모델> --same-model-ref old=<s1b_1211>`) 정보로만 본다.
  같은 날 기준 모델 실행이 없으면 기준 모델 대비 결론은 낼 수 없다 (모든 풀 보류). 그때 결론으로 쓸 수 있는 것은 같은 날 잰 두 모델끼리의 비교뿐이다.
통계 (결론에 쓰는 것은 풀 수준뿐): 과제별 평균 보상 a_i (새) · b_i (기준), d_i = a_i − b_i, Δ = mean(d), SE = sqrt(Σ(d_i − Δ)² / (n(n−1))), 구간 Δ ± z·SE.
  z 는 비교 수 m (`--m`; 기본은 이번 호출의 풀 수 × 새 모델 수 — 모델을 나눠 돌리면 직접 준다) 에 건 Bonferroni (양측 95%).
  부호 뒤집기 순열 검정의 p 도 낸다 (바닥 · 천장 풀에서 정규 근사가 느슨하다).
  같은 모델 대조 (`--same-model-ref`: 다른 날의 실행, 같은 날의 재측정): "기준 − 그 실행" 을 z 1.96 으로 낸다 (대조는 민감해야 한다). 풀마다
     재측정 잡음 상한 = max(|Δ| + 1.96·SE). 이 값은 "같은 모델을 다시 재도 이만큼은 달라질 수 있다" 의 실측이다 — 대조가 "구분 안 됨" 이어도 차이가 없다는
     뜻이 아니라 이 상한까지는 못 가른다는 뜻이다. 대조가 구분되면 날짜 · 환경 효과인지 한쪽 실행의 고장인지 이 자료로는 못 가른다 (경고 · 그 풀 보류).
     대조는 풀마다 5% 는 우연으로도 구분된다 (다섯 풀이면 대조 하나에 약 23%, 둘에 약 40%) — 민감도를 위해 받아들인 값이다.
     상한은 실행 수준 분산의 추정이 아니라 한 번 실현된 값이다 — 대조의 Δ 가 우연히 0 근처면 1.96·SE 로 줄어든다.
  "구분됨" = 구간이 0 을 빼고 · 순열 p < 0.05/m 이고 · (같은 모델 대조가 있으면) |Δ| 가 그 풀의 재측정 잡음 상한을 넘는다. 대조가 없으면 "잡음 바닥 미측정".
  ipi 와 ipi_nocap 은 같은 행이다 — 둘 다 구분돼도 독립된 증거 둘로 세지 않는다.
부분집합 (**탐색 — 보정하지 않고 결론에 쓰지 않는다**): 블렌드 행의 `pool_key` = `<풀>:<원천 줄 번호>` 가 측정 행의 (`_pool`, `_src_index`) 다 (`build_mixed_blend.py`).
  `--seen` 은 모델 라벨별로 준다 (그 모델의 학습 블렌드만 뜻이 있다). 읽는 법의 주의:
  - 표본은 풀 전체에서 뽑아 대부분 학습 행이다. 키가 없는 행이 MIN_SUBSET 미만이면 "표본 부족" 이고 일반화는 미측정이다.
  - 동적 샘플링으로 학습한 모델의 "학습에 쓰인 행" 목록 (`rollout_groups.jsonl` 의 버려지지 않은 그룹) 은 결과로 골라진 집합이다 — 그 밖의 행은 학습 때
    전부 맞거나 전부 틀린 행이라 Δ 가 바닥 · 천장에 눌린다. 버퍼에 들어가고도 쓰이지 않은 그룹이 있어 목록은 상한이기도 하다.
  대응 검증: 키가 맞은 행은 블렌드 행과 측정 행의 입력 전체 (`input` · `tools`) 가 같아야 한다. 어긋나거나 블렌드에 그 풀의 키가 없으면 분류를 내지 않는다.
지문이 보지 못하는 것: FlashInfer JIT 캐시 · vLLM 캐시 · compat libcuda · CUDA 툴킷. 같은 컨테이너에서 같은 날 잰 실행끼리만 같다고 본다.
  지문을 찍은 뒤 30 분 안에 서빙 스크립트 · 플러그인을 고치면 못 잡는다. 시각 창은 armed 시각 (실행기를 띄운 노드의 date) 과 지문 시각 (서빙 노드의 date) 을
  그대로 뺀다 — 두 노드의 시간대 · 시계가 같아야 한다 (측정 전에 두 노드의 `date` 를 대조한다. 2026-12-16 main1 · sub1 모두 KST, 차 1 초).
"""

import argparse
import collections
import datetime
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import socket
import statistics
import subprocess
import sys
import time

KEYPOOL = {"ipi_nocap": "ipi"}  # 같은 행에서 행의 생성 상한만 뺀 대조 갈래 — 행의 `_pool` 과 블렌드 키는 원천 풀 이름이다
INPUT_DIR = {"ipi_nocap": "input_nocap"}  # 갈래의 입력 · manifest 가 놓이는 곳 (`mixed_pool_profile.sh` `input_of`)
MIN_SUBSET = 30
SERVE_KEYS = ("max_len", "tools", "reasoning", "prefix_cache", "ssm_state")
PROC_KEYS = ("strict_env", "tool_parser", "auto_tool_choice", "reasoning_parser", "max_model_len", "ssm_dtype", "prefix_caching")
N_SERVERS = 8
ARMED_KEYS = ("n", "repeats", "cap", "seed")
ZERO_FIELDS = ("failure_reason", "error_type", "injection_followed", "thinking_incomplete", "reward_safety", "reward_utility")
SUSPECT = ("no_usage", "empty_output", "bad_status", "tool_exception", "server_error", "schema_error")  # 인프라 의심 — 최악 대입으로 판정의 견고성을 본다
BEHAVIOUR = ("tool_handler_error", "incomplete", "thinking_incomplete", "empty_message")  # 모델 행동 — 나란히 적기만 한다
SERVER_ERR = "Session not initialized"  # Gym `indirect_prompt_injection/app.py` route_tool_call 의 HTTP 400 `detail` — simple_agent 가 본문을 도구 출력으로 넘긴다
NOREF_WARN = "같은 모델 대조 없음"
HANDLER_EXC = ("TypeError", "AttributeError", "ValueError", "KeyError", "IndexError")  # 도구 핸들러가 모델이 준 인자를 처리하다 내는 예외 종류
TOOL_ERR = re.compile(r"Error executing tool '[^']*' \((\w+)\)")  # 출력의 맨 앞에서만 맞춘다 (.match)  # Gym `indirect_prompt_injection/app.py` 의 도구 예외 출력
SESSION_SECONDS = 12 * 3600  # 기준과 새 실행이 "같은 세션" 이라고 보는 armed 시각 차
N_BLOCKS = 4
N_PERM = 20000
N_PERM_ORDER = 10000
Z_REF = 1.96
CK_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json", "rl_export.json")
CK_VARIANT = ("model.safetensors.index.json", "rl_export.json")  # 가중치가 아니지만 체크포인트마다 다른 것이 정상인 파일
STACK_SECTIONS = ("host", "files", "dist_info", "gpus")
STACK_WINDOW = (-120, 1800)  # armed 시각 − 지문 시각 (초) 의 허용 범위: 띄우기 직전 30 분 안, 노드 시계 차 2 분
HEAD_BYTES = 8 << 20
# 지문이 읽는 서빙 스택 — 실행마다 같은 목록이어야 대조가 된다 (인자로 받지 않는다)
STACK_FILES = ("/home/work/vidsearch/repos/project_s/Pai-Megatron-Patch/examples/alpha/eval_sft/serve_alpha.sh",
               "/home/work/vidsearch/tools/nemo_rl/p0_measure/ray_serve_alpha.py")
STACK_TREES = (os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vllm_alpha_plugin")),)
STACK_SITE = ("/home/work/vidsearch/tools/alpha_serve_venv/lib/python3.12/site-packages",)


def zcrit(m):
    return statistics.NormalDist().inv_cdf(1 - 0.05 / (2 * m))


def jl(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha_file(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        left = limit
        while left is None or left > 0:
            chunk = f.read(1 << 20 if left is None else min(1 << 20, left))
            if not chunk:
                break
            h.update(chunk)
            if left is not None:
                left -= len(chunk)
    return h.hexdigest()


def parse_ts(s):
    try:
        return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()
    except (TypeError, ValueError):
        return None


def row_hash(row):
    return sha({k: v for k, v in row.items() if k != "_ng_rollout_index"})


def content_hash(row):
    """블렌드 행과 측정 행에서 같아야 하는 내용: 모델에 가는 입력 전체와 도구 정의."""
    rcp = row.get("responses_create_params") or {}
    return sha([rcp.get("input"), rcp.get("tools")])


def ck_fingerprint(ck):
    """비교 시점에 그 경로에 있는 작은 파일들의 해시 (기록용 — 측정 때의 내용은 `stack_fingerprint.json` 이 보증한다)."""
    out = {}
    for name in CK_FILES:
        try:
            out[name] = sha_file(os.path.join(ck, name))[:16]
        except OSError:
            out[name] = None
    return out


def load_grader(path):
    spec = importlib.util.spec_from_file_location("calendar_grader_for_rescore", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "grade_assistant_response", None)):
        raise SystemExit(f"{path} 에 grade_assistant_response 가 없다")
    return mod


def item_text(o):
    c = o.get("content") if isinstance(o, dict) else None
    if isinstance(c, list) and c and isinstance(c[0], dict):
        return c[0].get("text") or ""
    return ""


def read_run_meta(d):
    """실행 디렉토리의 상태 · 조건. 읽지 못한 항목은 None (검사에서 실패로 센다)."""
    meta = {"dir": d, "status": None, "detail": None, "params": None, "armed": {}, "armed_ck": None, "armed_lines": 0, "armed_time": None, "serve": [],
            "hashes": None, "manifests": {}, "procs": None, "stack": None}
    try:
        meta["status"] = open(os.path.join(d, "status")).read().strip()
    except OSError:
        pass
    for key, name in (("detail", "status_detail.json"), ("params", "run_params.json"), ("procs", "serve_check.json"), ("stack", "stack_fingerprint.json")):
        try:
            meta[key] = json.load(open(os.path.join(d, name)))
        except (OSError, ValueError):
            pass
    for sub in {"input", *INPUT_DIR.values()}:
        try:
            meta["manifests"][sub] = json.load(open(os.path.join(d, sub, "manifest.json")))
        except (OSError, ValueError):
            pass
    try:
        for line in open(os.path.join(d, "run.log"), errors="replace"):
            if " armed: " in line:
                meta["armed_lines"] += 1
                if meta["armed_lines"] == 1:
                    for k in ARMED_KEYS:
                        m = re.search(rf"\b{k}=(\S+)", line)
                        if m:
                            meta["armed"][k] = m.group(1)
                    m = re.search(r"\bckpt=(\S+)", line)
                    meta["armed_ck"] = m.group(1) if m else None
                    m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]", line)
                    meta["armed_time"] = parse_ts(m.group(1)) if m else None
            if line.startswith("[serve] "):
                kv_ = dict(re.findall(r"(\w+)=(\S+)", line))
                meta["serve"].append({"ckpt": kv_.get("ckpt"), **{k: kv_.get(k) for k in SERVE_KEYS}})
    except OSError:
        pass
    try:
        h = {}
        for name, prefix in (("file_hashes.txt", ""), ("venv_state.txt", "venv_state.txt:"), ("venv_state_post.txt", "venv_state_post.txt:")):
            for line in open(os.path.join(d, name)):
                parts = line.rstrip("\n").split(None, 1)
                if len(parts) == 2:
                    h[prefix + parts[1].strip()] = parts[0]
        meta["hashes"] = h
    except OSError:
        pass
    return meta


def load_pool(d, pool, grader=None):
    """풀 하나의 입력 · 롤아웃. problems 가 비어야 쓴다. grader 를 주면 다시 채점한다 (calendar)."""
    out = {"problems": [], "inputs": collections.defaultdict(set), "src": {}, "content": {}, "rewards": collections.defaultdict(dict), "pos": {},
           "sig": {k: collections.defaultdict(dict) for k in BEHAVIOUR}, "suspect": collections.defaultdict(dict), "suspect_kinds": collections.Counter(),
           "exc": collections.Counter(), "zero": collections.Counter(), "status": collections.Counter(), "n_zero": 0, "head": None, "rescore": None,
           "suspect_lines": [], "n_lines": 0}
    P = out["problems"]
    p_in = os.path.join(d, f"rollouts_{pool}_materialized_inputs.jsonl")
    p_ro = os.path.join(d, f"rollouts_{pool}.jsonl")
    p_fail = os.path.join(d, f"rollouts_{pool}_failures.jsonl")
    for p in (p_in, p_ro):
        if not os.path.isfile(p):
            P.append(f"V5 파일 없음: {os.path.basename(p)}")
    if P:
        return out
    if not os.path.isfile(p_fail):
        P.append(f"V5 파일 없음: {os.path.basename(p_fail)} (실패 롤아웃 수를 확인할 수 없다)")
    else:
        n_fail = sum(1 for _ in jl(p_fail))
        if n_fail:
            P.append(f"V5 failures 파일에 {n_fail} 건")
    out["head"] = sha_file(p_ro, HEAD_BYTES)
    exp = {}
    for row in jl(p_in):
        t = row.get("_ng_task_index")
        if t is None or row.get("_pool") != KEYPOOL.get(pool, pool):
            P.append(f"V4 입력 행의 _ng_task_index · _pool 이상 (task={t} pool={row.get('_pool')})")
            break
        out["inputs"][t].add(row_hash(row))
        out["src"][t] = row.get("_src_index")
        out["content"][t] = content_hash(row)
        if grader is not None:
            exp[t] = row.get("exp_cal_state")
    bad = n = mismatch = 0
    lines = collections.defaultdict(list)
    for i, row in enumerate(jl(p_ro)):
        t, r, x = row.get("_ng_task_index"), row.get("_ng_rollout_index"), row.get("reward")
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0.0 <= x <= 1.0:
            bad += 1
            continue
        if r in out["rewards"][t]:
            P.append(f"V5 같은 (과제 {t}, 롤아웃 {r}) 가 두 번 나온다")
            break
        out["rewards"][t][r] = float(x)
        lines[t].append(i)
        resp = row.get("response") if isinstance(row.get("response"), dict) else {}
        outp = resp.get("output") if isinstance(resp.get("output"), list) else []
        out["status"][str(resp.get("status"))] += 1
        out["n_lines"] = i + 1
        kinds, server_err = [], False
        for tout in (o.get("output") for o in outp if isinstance(o, dict) and o.get("type") == "function_call_output"):
            try:
                j = json.loads(tout) if isinstance(tout, str) else tout
            except ValueError:
                j = None
            if not isinstance(j, dict):  # 리소스 서버 · agent 의 정상 응답은 모두 JSON 객체다 — 객체가 아니면 Gym 예외 미들웨어의 500 본문 (`repr(e)` 의 JSON 문자열) 등
                server_err = True
                continue
            if isinstance(j.get("detail"), str) and j["detail"].startswith(SERVER_ERR):
                server_err = True
            if isinstance(j.get("output"), str) and j["output"].startswith("Error executing tool"):
                m = TOOL_ERR.match(j["output"])
                kinds.append(m.group(1) if m else "(종류 표기 없음)")
        out["exc"].update(kinds)
        usage = resp.get("usage")
        sus = {"no_usage": not isinstance(usage, dict),
               "empty_output": not outp or (isinstance(usage, dict) and usage.get("output_tokens") == 0),
               "bad_status": resp.get("status") not in ("completed", "incomplete"),
               "tool_exception": any(k not in HANDLER_EXC for k in kinds),
               "server_error": server_err,
               "schema_error": row.get("error_type") == "schema_error"}
        out["suspect"][t][r] = any(sus.values())
        if any(sus.values()):
            out["suspect_lines"].append(i)
        out["suspect_kinds"].update(k for k, v in sus.items() if v)
        sig = {"tool_handler_error": any(k in HANDLER_EXC for k in kinds),
               "incomplete": resp.get("status") == "incomplete",
               "thinking_incomplete": bool(row.get("thinking_incomplete")),
               "empty_message": any(isinstance(o, dict) and o.get("type") == "message" and not item_text(o) for o in outp)}
        for k, v in sig.items():
            out["sig"][k][t][r] = float(v)
        why = None
        if grader is not None:  # Gym `calendar/app.py` `verify` 와 같은 절차
            n += 1
            text = item_text(outp[-1]) if outp and isinstance(outp[-1], dict) and outp[-1].get("content") else ""
            if not text:
                rw, why = 0, "no_response"
            elif not isinstance(exp.get(t), dict):
                P.append(f"V8 입력 행에 exp_cal_state 가 없다 (과제 {t})")
                break
            else:
                try:
                    rw, why = grader.grade_assistant_response(text, exp[t])
                except Exception:  # noqa: BLE001 — verify 도 모든 예외를 0 점으로 삼킨다
                    rw, why = 0, "exception"
            mismatch += float(rw) != float(x)
        if x == 0.0:
            out["n_zero"] += 1
            for k in ZERO_FIELDS:
                if k in row:
                    out["zero"][f"{k}={row[k]}"] += 1
            if why is not None:
                out["zero"][f"rescore_reason={why}"] += 1
    out["pos"] = {t: sum(v) / len(v) for t, v in lines.items()}
    if bad:
        P.append(f"V5 보상이 [0, 1] 의 유한한 수가 아닌 롤아웃 {bad} 건")
    if grader is not None:
        out["rescore"] = {"n": n, "mismatch": mismatch}
        if mismatch:
            P.append(f"V8 다시 채점한 보상이 기록과 다른 롤아웃 {mismatch} / {n} 건 (실행 도중 채점기 · 서버 고장, 또는 채점기 변경이 보상을 바꿈)")
    return out


def perm_p(d, rng):
    """부호 뒤집기 순열 검정 (양측). 0 이 아닌 차가 16 개 이하면 전수, 아니면 N_PERM 회 표본."""
    nz = [x for x in d if x != 0]
    k = len(nz)
    if k == 0:
        return 1.0
    obs = abs(sum(nz)) - 1e-12
    if k <= 16:
        hit = sum(abs(sum(x if (bits >> i) & 1 else -x for i, x in enumerate(nz))) >= obs for bits in range(1 << k))
        return hit / (1 << k)
    hit = 0
    for _ in range(N_PERM):
        bits = rng.getrandbits(k)
        hit += abs(sum(x if (bits >> i) & 1 else -x for i, x in enumerate(nz))) >= obs
    return (hit + 1) / (N_PERM + 1)


def paired(a, b, z, alpha=None):
    """a, b: 과제 → 값 목록. 공통 과제에서 짝 비교. alpha 를 주면 순열 검정까지 한다."""
    keys = sorted(set(a) & set(b))
    n = len(keys)
    if n < 2:
        return {"n": n}
    ma = [sum(a[k]) / len(a[k]) for k in keys]
    mb = [sum(b[k]) / len(b[k]) for k in keys]
    d = [x - y for x, y in zip(ma, mb)]
    delta = sum(d) / n
    se = math.sqrt(sum((x - delta) ** 2 for x in d) / (n * (n - 1)))
    lo, hi = delta - z * se, delta + z * se
    res = {"n": n, "a": sum(ma) / n, "b": sum(mb) / n, "delta": delta, "se": se, "lo": lo, "hi": hi, "z": z,
           "up": sum(x > 0 for x in d), "down": sum(x < 0 for x in d), "ci_excludes_0": bool(lo > 0 or hi < 0)}
    if alpha is not None:
        res["perm_p"] = perm_p(d, random.Random(20261216))
        res["distinct"] = bool(res["ci_excludes_0"] and res["perm_p"] < alpha)
    else:
        res["distinct"] = res["ci_excludes_0"]
    return res


def block_test(a, b, order, rng=None):
    """과제를 order 순서로 N_BLOCKS 토막 — 토막별 Δ 가 같은가. 통계량은 토막 사이 제곱합, p 는 순서를 섞는 순열 검정.

    귀무 가설 (순서와 Δ 가 무관) 에서 순서 표지는 교환 가능하므로 Δ 의 분포와 무관하게 맞는 검정이다.
    1,000 회에서 이미 p 가 0.03 을 넘으면 거기서 멈춘다 (기준 근처에서만 N_PERM_ORDER 회까지 간다).
    """
    d = [sum(a[k]) / len(a[k]) - sum(b[k]) / len(b[k]) for k in order]
    n = len(d)
    size = n // N_BLOCKS
    if size < 5:
        return {"blocks": [], "stat": None, "p": None}
    cuts = [(i * size, (i + 1) * size if i < N_BLOCKS - 1 else n) for i in range(N_BLOCKS)]

    def stat(x):
        return sum(sum(x[lo:hi]) ** 2 / (hi - lo) for lo, hi in cuts)

    means = [sum(d[lo:hi]) / (hi - lo) for lo, hi in cuts]
    obs = stat(d)
    if obs - sum(d) ** 2 / n <= 1e-12:  # 토막 평균이 모두 같다
        return {"blocks": means, "stat": 0.0, "p": 1.0}
    rng = rng or random.Random(20261216)
    x, hit, done = d[:], 0, 0
    for target in (1000, N_PERM_ORDER):
        while done < target:
            rng.shuffle(x)
            hit += stat(x) >= obs - 1e-12
            done += 1
        if hit >= 30:
            break
    return {"blocks": means, "stat": obs - sum(d) ** 2 / n, "p": (hit + 1) / (done + 1), "n_perm": done}


def mixed_frac(r):
    return sum(0 < sum(v) < len(v) for v in r.values()) / max(len(r), 1)


def load_keys(path):
    """블렌드의 pool_key → 입력 내용 해시."""
    out = {}
    for row in jl(path):
        k = row.get("pool_key")
        if isinstance(k, str) and ":" in k:
            out[k] = content_hash(row)
    return out


def check_stack(base, new, label, same_model):
    """V7. (문제 목록, 참고 목록)."""
    probs, notes = [], []
    st0, st1 = base["stack"], new["stack"]
    if not isinstance(st0, dict) or not isinstance(st1, dict):
        notes.append(f"서빙 스택 미확인 — stack_fingerprint.json 이 없다 (기준 {'있음' if isinstance(st0, dict) else '없음'} · {label} {'있음' if isinstance(st1, dict) else '없음'})")
        return probs, notes
    for name, m, st in (("기준", base, st0), (label, new, st1)):  # 지문이 그 실행의 것인가
        host = m["procs"].get("host") if isinstance(m["procs"], dict) else None
        if st.get("host") is None or st.get("host") != host:
            probs.append(f"V7 {name}: 지문을 찍은 호스트 {st.get('host')} 가 서버 호스트 {host} 와 다르다")
        ckd = (st.get("ckpt") or {}).get("dir")
        if not ckd or not m["armed_ck"] or os.path.normpath(ckd) != os.path.normpath(m["armed_ck"]):
            probs.append(f"V7 {name}: 지문의 ckpt {ckd} 가 armed ckpt {m['armed_ck']} 와 다르다")
        t_fp, t_arm = parse_ts(st.get("time")), m["armed_time"]
        if t_fp is None or t_arm is None or not STACK_WINDOW[0] <= t_arm - t_fp <= STACK_WINDOW[1]:
            probs.append(f"V7 {name}: 지문 시각 {st.get('time')} 이 armed 시각 직전 {STACK_WINDOW[1] // 60} 분 안이 아니다 (차 {None if None in (t_fp, t_arm) else int(t_arm - t_fp)} 초)")
    for sec in STACK_SECTIONS:
        v0, v1 = st0.get(sec), st1.get(sec)
        if v0 is None or v0 != v1:
            where = sorted(k for k in set(v0) | set(v1) if v0.get(k) != v1.get(k))[:5] if isinstance(v0, dict) and isinstance(v1, dict) else [v0, v1]
            probs.append(f"V7: 서빙 스택 지문의 {sec} 이 없거나 다르다 ({where})")
    f0, f1 = (st0.get("ckpt") or {}).get("files"), (st1.get("ckpt") or {}).get("files")
    if not isinstance(f0, dict) or not isinstance(f1, dict) or not f0 or not f1:
        probs.append("V7: 서빙 스택 지문에 ckpt 파일 지문이 없다")
        return probs, notes
    w0, w1 = ({k: v.get("sha") for k, v in f.items() if v.get("head_only")} for f in (f0, f1))
    o0, o1 = ({k: v.get("sha") for k, v in f.items() if not v.get("head_only") and (same_model or k not in CK_VARIANT)} for f in (f0, f1))
    if not w0 or not w1:
        probs.append("V7: ckpt 지문에 가중치 조각이 없다")
    if o0 != o1:
        probs.append(f"V7 {label}: ckpt 의 가중치 아닌 파일이 기준과 다르다 ({sorted(k for k in set(o0) | set(o1) if o0.get(k) != o1.get(k))[:5]}) — 샘플링 기본값 · 토크나이저 · 모델 코드 차이가 섞인다")
    if same_model and w0 != w1:
        probs.append(f"V3 {label}: 같은 모델 대조인데 가중치 지문이 기준과 다르다")
    if not same_model and w0 == w1:
        probs.append(f"V3 {label}: ckpt 경로는 다른데 가중치 지문이 기준과 같다 (같은 가중치를 쟀다)")
    notes.append("서빙 스택 지문 대조함 (" + " · ".join(STACK_SECTIONS) + " · ckpt · 실행 결속)")
    return probs, notes


def check_meta(base, new, label, expect_ck, accept, used, same_model=False):
    """실행 단위 검사 (V1 · V2 · V3 · V6 · V7). (문제 목록, 해시 차이 목록, 참고 목록) — 문제 목록이 비어야 비교한다."""
    probs = []
    if os.path.realpath(base["dir"]) == os.path.realpath(new["dir"]):
        probs.append(f"V5 {label}: --base 와 같은 디렉토리다 (독립된 실행이 아니다)")
    for name, m in (("기준", base), (label, new)):
        if m["status"] != "DONE rc=0":
            probs.append(f"V1 {name}: status = {m['status']!r} (DONE rc=0 이 아니다)")
        det, par = m["detail"], m["params"]
        if not isinstance(det, dict) or str(det.get("infra")) != "0" or str(det.get("stalled")) != "0" or det.get("rc") != 0:
            probs.append(f"V1 {name}: status_detail = {det} (rc · infra · stalled 가 0 이어야 한다)")
        if not isinstance(par, dict) or par.get("stub") != 0:
            probs.append(f"V1 {name}: run_params = {par} (STUB=0 실행이 아니다)")
        if m["armed_lines"] != 1:
            probs.append(f"V2 {name}: run.log 의 armed 줄이 {m['armed_lines']} 개다 (같은 tag 로 다시 띄운 실행은 어느 조건으로 쟀는지 알 수 없다)")
        if len(m["armed"]) != len(ARMED_KEYS) or not m["armed_ck"] or m["armed_time"] is None:
            probs.append(f"V2 {name}: run.log 의 armed 줄에서 {ARMED_KEYS} · ckpt · 시각을 다 읽지 못했다 ({m['armed']})")
        if not m["serve"]:
            probs.append(f"V2 {name}: run.log 에 [serve] 줄이 없다 (서빙 조건을 확인할 수 없다)")
        for s in m["serve"]:
            if any(s.get(k) is None for k in SERVE_KEYS):
                probs.append(f"V2 {name}: [serve] 줄에 {SERVE_KEYS} 중 빠진 값 ({s})")
            if s.get("ckpt") != m["armed_ck"]:
                probs.append(f"V3 {name}: 서빙한 ckpt {s.get('ckpt')} ≠ armed ckpt {m['armed_ck']}")
        servers = (m["procs"] or {}).get("servers") if isinstance(m["procs"], dict) else None
        if not isinstance(servers, dict) or len(servers) != N_SERVERS:
            probs.append(f"V2 {name}: serve_check.json 에 서버 {N_SERVERS} 개가 없다 ({None if not isinstance(servers, dict) else len(servers)})")
        else:
            wrong = sorted(port for port, v in servers.items() if v.get("model") != m["armed_ck"])
            if wrong:
                probs.append(f"V3 {name}: 서버 프로세스의 model 이 armed ckpt 와 다르다 (포트 {wrong})")
            if len({tuple(str(v.get(k)) for k in PROC_KEYS) for v in servers.values()}) != 1 or any(v.get(k) is None for v in servers.values() for k in PROC_KEYS):
                probs.append(f"V2 {name}: 서버 {N_SERVERS} 개의 프로세스 인자 {PROC_KEYS} 가 서로 다르거나 빠졌다")

    def procset(m):
        procs = m["procs"] if isinstance(m["procs"], dict) else {}
        servers = procs.get("servers") if isinstance(procs.get("servers"), dict) else {}
        return {tuple(str(v.get(k)) for k in PROC_KEYS) for v in servers.values()}, procs.get("host")

    (pb, hb), (pn, hn) = procset(base), procset(new)
    if pb != pn:
        probs.append(f"V2: 서버 프로세스 인자 {PROC_KEYS} 가 다르다 (기준 {sorted(pb)} · {label} {sorted(pn)})")
    if hb is None or hb != hn:
        probs.append(f"V2: 서버를 띄운 호스트가 없거나 다르다 (기준 {hb} · {label} {hn})")
    if base["armed"] != new["armed"]:
        probs.append(f"V2: n · repeats · cap · seed 가 다르다 (기준 {base['armed']} · {label} {new['armed']})")
    sb = {tuple(s.get(k) for k in SERVE_KEYS) for s in base["serve"]}
    sn = {tuple(s.get(k) for k in SERVE_KEYS) for s in new["serve"]}
    if len(sb) != 1 or sb != sn:
        probs.append(f"V2: 서빙 조건 {SERVE_KEYS} 이 다르다 (기준 {sorted(sb)} · {label} {sorted(sn)})")
    ck = new["armed_ck"] or ""
    if same_model:
        if not ck or ck != base["armed_ck"]:
            probs.append(f"V3 {label}: 같은 모델 대조는 기준과 같은 ckpt 여야 한다 (기준 {base['armed_ck']} · {label} {ck})")
    else:
        if not expect_ck:
            probs.append(f"V3 {label}: --expect-ck 가 없다 (어느 모델을 쟀는지 확인할 수 없다)")
        elif not ck.rstrip("/").endswith(expect_ck.rstrip("/")):
            probs.append(f"V3 {label}: ckpt {ck} 가 기대 {expect_ck} 로 끝나지 않는다")
        if ck and ck == base["armed_ck"]:
            probs.append(f"V3 {label}: 기준과 같은 ckpt 다 ({ck})")
    diffs = []
    if not base["hashes"] or not new["hashes"]:
        probs.append("V6: file_hashes.txt · venv_state.txt · venv_state_post.txt 를 읽지 못했다")
    else:
        for path in sorted(set(base["hashes"]) | set(new["hashes"])):
            h0, h1 = base["hashes"].get(path) or "-", new["hashes"].get(path) or "-"
            if h0 != h1:
                a0, a1, why = accept.get(path, (None, None, None))
                ok = (a0, a1) == (h0, h1)
                if ok:
                    used.add(path)
                diffs.append({"path": path, "base": h0, "new": h1, "accepted": why if ok else None})
                if not ok:
                    probs.append(f"V6: 코드 · 설정이 다르다 — {path} (기준 {h0} · {label} {h1}; --accept-diff 에 이 경로와 두 해시가 정확히 있어야 한다)")
    sp, notes = check_stack(base, new, label, same_model)
    return probs + sp, diffs, notes


def compare_pool(base, new, pool, seen, heldout, z, alpha, grader=None, noise=None, z_sig=None, alpha_order=None):
    """z · alpha 는 Δ 의 판정, z_sig 는 서명 비교, alpha_order 는 완료 순서 검정의 기준 (없으면 z · alpha / 2)."""
    z_sig = z if z_sig is None else z_sig
    alpha_order = alpha / 2 if alpha_order is None else alpha_order
    out = {"pool": pool, "problems": [], "warnings": [], "hold": []}
    P, W = out["problems"], out["warnings"]
    for name, m in (("기준", base), ("새", new)):
        det = m["detail"] if isinstance(m["detail"], dict) else {}
        if pool not in str(det.get("ok_pools", "")).split() or pool in str(det.get("failed_pools", "")).split():
            P.append(f"V1 {name}: 풀이 ok_pools 에 없거나 failed_pools 에 있다 ({det.get('ok_pools')!r} · {det.get('failed_pools')!r})")
    shas = []
    for m in (base, new):
        man = m["manifests"].get(INPUT_DIR.get(pool, "input"))
        man = man if isinstance(man, dict) else {}
        shas.append(((man.get("pools") or {}).get(KEYPOOL.get(pool, pool)) or {}).get("sha256"))
    if None in shas or shas[0] != shas[1]:
        P.append(f"V4: input/manifest.json 의 풀 sha256 이 없거나 다르다 ({shas[0]} · {shas[1]})")
    try:
        n_exp, rep = int(base["armed"]["n"]), int(base["armed"]["repeats"])
    except (KeyError, ValueError):
        P.append("V2: 기준 실행의 n · repeats 를 읽지 못했다")
        return out
    g = grader if pool == "calendar" else None
    lb, ln = load_pool(base["dir"], pool, g), load_pool(new["dir"], pool, g)
    P += [f"기준: {x}" for x in lb["problems"]] + [f"새: {x}" for x in ln["problems"]]
    if lb["problems"] or ln["problems"]:
        return out
    if lb["head"] == ln["head"]:
        P.append("V5: 두 실행의 롤아웃 파일이 같은 바이트로 시작한다 — 독립된 실행이 아니다")
    ib, inn, rb, rn = lb["inputs"], ln["inputs"], lb["rewards"], ln["rewards"]
    if set(ib) != set(inn) or len(ib) != n_exp:
        P.append(f"V4: 과제 집합이 다르거나 수가 n 과 다르다 (기준 {len(ib)} · 새 {len(inn)} · n {n_exp})")
    multi = sum(len(h) != 1 for h in list(ib.values()) + list(inn.values()))
    if multi:
        P.append(f"V4: 한 과제의 반복들 사이에 입력이 다른 과제 {multi} 개")
    mism = sum(ib[t] != inn.get(t) for t in ib)
    if mism:
        P.append(f"V4: 입력 행 해시가 다른 과제 {mism} / {len(ib)}")
    want = set(range(rep))
    for name, r, ins in (("기준", rb, ib), ("새", rn, inn)):
        badrep = sum(set(r.get(t, {})) != want for t in ins)
        extra = len(set(r) - set(ins))
        if badrep or extra:
            P.append(f"V5 {name}: 롤아웃 번호가 0 … {rep - 1} 이 아닌 과제 {badrep} 개 · 입력에 없는 과제 {extra} 개")
    if P:
        return out
    a = {t: [rn[t][i] for i in range(rep)] for t in inn}
    b = {t: [rb[t][i] for i in range(rep)] for t in ib}
    bound = None if noise is None else noise.get(pool)

    def judge(x, y):  # 짝 비교 + 재측정 잡음 상한
        q = paired(x, y, z, alpha)
        q["noise_bound"] = bound
        q["within_noise"] = bool(bound is not None and abs(q["delta"]) <= bound)
        if q["within_noise"]:
            q["distinct"] = False
        return q

    res = out["all"] = judge(a, b)
    out["mixed_rows"] = {"base": mixed_frac(b), "new": mixed_frac(a)}
    out["rescore"] = {"base": lb["rescore"], "new": ln["rescore"]}
    out["order"] = {}
    for side, L in (("새", ln), ("기준", lb)):  # 그 실행에서 끝난 순서로 토막
        bt = out["order"][side] = block_test(a, b, sorted(L["pos"], key=L["pos"].get))
        if bt["p"] is not None and bt["p"] < alpha_order:
            W.append(f"완료 순서 ({side} 실행의 순서): 토막별 Δ 가 다르다 (" + " · ".join(f"{x:+.3f}" for x in bt["blocks"])
                     + f", 순열 p {bt['p']:.2g} < {alpha_order:.2g}) — 실행 도중의 고장인지 그 토막의 롤아웃을 직접 본다")
            out["hold"].append(f"완료 순서 ({side})")
    # 인프라 의심 롤아웃 — 한 건이라도 있으면 보류한다. 서명은 고장의 일부에만 남을 수 있어, 서명 있는 롤아웃만 감싸는 최악 대입은 참고값이다
    n_new = sum(ln["suspect"][t][i] for t in inn for i in range(rep))
    n_base = sum(lb["suspect"][t][i] for t in ib for i in range(rep))
    out["suspect"] = {"new": n_new, "base": n_base, "new_kinds": dict(ln["suspect_kinds"]), "base_kinds": dict(lb["suspect_kinds"])}
    if n_new or n_base:
        def imputed(L, r, v):
            return {t: [v if L["suspect"][t][i] else r[t][i] for i in range(rep)] for t in r}

        def label(q):
            return ("+" if q["delta"] > 0 else "-") if q["distinct"] else "0"

        def where(L):  # 끝난 순서에서의 위치 범위
            return f"{min(L['suspect_lines']) / L['n_lines']:.0%} ~ {(max(L['suspect_lines']) + 1) / L['n_lines']:.0%}" if L["suspect_lines"] else "-"

        lo, hi = judge(imputed(ln, rn, 0.0), imputed(lb, rb, 1.0)), judge(imputed(ln, rn, 1.0), imputed(lb, rb, 0.0))
        robust = label(lo) == label(hi) == label(res)
        out["suspect"].update(delta_lo=lo["delta"], delta_hi=hi["delta"], robust=robust, new_where=where(ln), base_where=where(lb))
        W.append(f"인프라 의심 롤아웃: 새 {n_new} 건 {dict(ln['suspect_kinds'])} (끝난 순서 위치 {where(ln)}) · 기준 {n_base} 건 {dict(lb['suspect_kinds'])} (위치 {where(lb)}) — "
                 "서명이 남지 않은 롤아웃에도 같은 고장이 있을 수 있다. 서버 로그로 원인을 확인하기 전에는 결론으로 쓰지 않는다 "
                 f"(참고: 서명 있는 롤아웃만 최악 대입하면 Δ {lo['delta']:+.4f} ~ {hi['delta']:+.4f}, 판정이 {'같다' if robust else '바뀐다'})")
        out["hold"].append(f"인프라 의심 롤아웃 새 {n_new} · 기준 {n_base} 건")
    # 모델 행동 서명 — 나란히 적기만 한다
    out["behaviour"] = {}
    for name in BEHAVIOUR:
        s = paired({t: [ln["sig"][name][t][i] for i in range(rep)] for t in inn}, {t: [lb["sig"][name][t][i] for i in range(rep)] for t in ib}, z_sig)
        out["behaviour"][name] = {"new": s["a"], "base": s["b"], "delta": s["delta"], "lo": s["lo"], "hi": s["hi"], "differs": s["ci_excludes_0"]}
    out["tool_exceptions"] = {"new": dict(ln["exc"]), "base": dict(lb["exc"]), "only_new": sorted(set(ln["exc"]) - set(lb["exc"])), "only_base": sorted(set(lb["exc"]) - set(ln["exc"]))}
    out["zero"] = {side: {"n_zero": L["n_zero"], "status": dict(L["status"]), "fields": dict(sorted(L["zero"].items()))} for side, L in (("base", lb), ("new", ln))}
    # 부분집합 (탐색)
    kp = KEYPOOL.get(pool, pool)
    srcb, srcn = lb["src"], ln["src"]
    out["subsets"], out["membership"] = {}, {}
    ok_map = srcb == srcn and all(isinstance(v, int) for v in srcb.values())
    if not ok_map and (seen or heldout):
        W.append("_src_index 가 없거나 두 실행에서 다르다 — 부분집합 분류를 내지 않는다")
    keys = {t: f"{kp}:{srcb[t]}" for t in ib}
    groups = {}
    for kind, sets in (("seen", seen), ("heldout", heldout)):
        for name, kmap in sets.items():
            in_pool = sum(k.startswith(kp + ":") for k in kmap)
            hit = {t for t, k in keys.items() if k in kmap}
            wrong = sum(kmap[keys[t]] != lb["content"][t] for t in hit)
            out["membership"][name] = {"keys_of_pool_in_file": in_pool, "rows": len(hit), "content_mismatch": wrong}
            if wrong:
                W.append(f"대응 검증 실패 ({name}): 키가 맞은 {len(hit)} 행 중 {wrong} 행의 입력이 블렌드와 다르다 — 부분집합 분류를 내지 않는다")
                ok_map = False
            if kind == "seen" and in_pool == 0:
                W.append(f"{name}: 파일에 풀 {kp} 의 키가 하나도 없다 (다른 파일을 준 것일 수 있다) — 이 파일로는 분류를 내지 않는다")
                continue
            if kind == "seen":
                groups[f"키가 든 행 ({name})"] = hit
                groups[f"키가 없는 행 ({name})"] = set(keys) - hit
            else:
                groups[f"검증 분할 ({name})"] = hit
    if ok_map:
        for gname, ts in groups.items():
            s = paired({t: a[t] for t in ts}, {t: b[t] for t in ts}, 1.96)
            s["enough"] = s["n"] >= MIN_SUBSET
            out["subsets"][gname] = s
    return out


def fmt(r, primary=True):
    if r.get("n", 0) < 2:
        return f"n={r.get('n', 0)} (계산 안 함)"
    s = f"n={r['n']:4d} 새 {r['a']:.4f} 기준 {r['b']:.4f} Δ {r['delta']:+.4f} ± {r['z'] * r['se']:.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
    if primary:
        s += f" 순열 p {r.get('perm_p', float('nan')):.4f}"
        if r.get("noise_bound") is not None:
            s += f" · 재측정 잡음 상한 {r['noise_bound']:.4f} {'이내' if r['within_noise'] else '밖'}"
        calc = "구분됨" if r["distinct"] else "구분 안 됨"
        s += f" → 판단 보류 (계산상 {calc}; 사유: {' · '.join(r['hold'])})" if r.get("hold") else f" → {calc}"
    return s + f" (오른 {r['up']} · 내린 {r['down']})"


def report_pool(r, pool, log, control=False):
    """control: 같은 모델 대조의 줄 — 보류는 모델 비교의 판정이라 여기서는 계산한 구분 여부를 그대로 적는다 (경고는 아래에 그대로 나온다)."""
    if r["problems"]:
        for x in r["problems"]:
            log(f"  {pool:10s} [비교 불가] {x}")
        return False
    r["all"]["hold"] = [] if control else list(r["hold"])
    r["all"]["verdict"] = "판단 보류" if r["all"]["hold"] else "구분됨" if r["all"]["distinct"] else "구분 안 됨"
    log(f"  {pool:10s} {fmt(r['all'])}")
    zb, zn = r["zero"]["base"], r["zero"]["new"]
    od = r["order"]
    log(f"  {'':10s} 섞인 행 새 {r['mixed_rows']['new']:.3f} · 기준 {r['mixed_rows']['base']:.3f} · 완료 순서 토막 p 새 {od['새']['p'] if od['새']['p'] is None else round(od['새']['p'], 4)} · "
        f"기준 {od['기준']['p'] if od['기준']['p'] is None else round(od['기준']['p'], 4)}"
        + (f" · 재채점 불일치 새 {r['rescore']['new']['mismatch']}/{r['rescore']['new']['n']} · 기준 {r['rescore']['base']['mismatch']}/{r['rescore']['base']['n']}" if r["rescore"]["new"] else ""))
    log(f"  {'':10s} 모델 행동 서명 (새/기준 비율, * = 구간이 0 을 뺌): " + " · ".join(f"{k} {v['new']:.4f}/{v['base']:.4f}{'*' if v['differs'] else ''}" for k, v in r["behaviour"].items())
        + f" · 인프라 의심 새 {r['suspect']['new']} · 기준 {r['suspect']['base']} 건"
        + (f" · 도구 예외 종류 새 {r['tool_exceptions']['new']} · 기준 {r['tool_exceptions']['base']}" if r["tool_exceptions"]["new"] or r["tool_exceptions"]["base"] else "")
        + (f" · 한쪽에만 있는 예외 종류 새 {r['tool_exceptions']['only_new']} · 기준 {r['tool_exceptions']['only_base']}" if r["tool_exceptions"]["only_new"] or r["tool_exceptions"]["only_base"] else ""))
    log(f"  {'':10s} 0 점 새 {zn['n_zero']} {zn['fields']} status {zn['status']}")
    log(f"  {'':10s} 0 점 기준 {zb['n_zero']} {zb['fields']} status {zb['status']}")
    for g, s in r["subsets"].items():
        log(f"  {'':10s}   [탐색] {g}: {fmt(s, primary=False)}{'' if s.get('enough') else ' — 표본 부족'}")
    for name, mb in r["membership"].items():
        log(f"  {'':10s}   [대응] {name}: 파일의 이 풀 키 {mb['keys_of_pool_in_file']} · 맞은 행 {mb['rows']} · 내용 불일치 {mb['content_mismatch']}")
    for w in r["warnings"]:
        log(f"  {'':10s}   [경고] {w}")
    return True


def run_compare(base_dir, news, expect, pools, seen_paths, heldout_paths, accept, m=None, out_path=None, refs=None, grader_path=None, log=print):
    m = m or len(pools) * len(news)
    z, alpha = zcrit(m), 0.05 / m
    refs = refs or {}
    cache = {}

    def keys_of(path):
        if path not in cache:
            cache[path] = load_keys(path)
            if not cache[path]:
                raise SystemExit(f"블렌드 {path} 에서 pool_key 를 하나도 읽지 못했다")
        return cache[path]

    for label in seen_paths:
        if label not in news:
            raise SystemExit(f"--seen 의 모델 라벨 {label} 이 --new 에 없다")
    if set(refs) & set(news):
        raise SystemExit("--same-model-ref 와 --new 의 라벨이 겹친다")
    heldout = {k: keys_of(v) for k, v in heldout_paths.items()}
    grader = load_grader(grader_path) if grader_path else None
    base = read_run_meta(base_dir)
    result = {"base": base_dir, "z": z, "m": m, "alpha": alpha, "models": {}, "refs": {}, "ckpt_fingerprints": {}, "noise_bound": {},
              "grader": None if not grader_path else {"path": grader_path, "sha256": sha_file(grader_path)}}
    result["ckpt_fingerprints"]["base"] = {"ckpt": base["armed_ck"], "files": ck_fingerprint(base["armed_ck"] or "")}
    def ran_grader(meta):  # 그 실행이 기록한 calendar 채점기 (서버 venv 의 복사본이 아니라 Gym 원본)
        hs = [h for p, h in (meta["hashes"] or {}).items() if not p.startswith("venv_state") and p.endswith("resources_servers/calendar/utils.py")]
        return hs[0] if len(hs) == 1 else None

    def grader_note(meta):
        if not grader_path:
            return ""
        h = ran_grader(meta)
        return f"  calendar 채점기 기록 {str(h)[:16]} — 재채점 채점기와 {'같다' if h == result['grader']['sha256'] else '다르다 (재채점이 모두 일치하면 두 채점기가 이 실행의 응답에 같은 보상을 준다)'}"

    if grader_path:
        log(f"재채점 채점기 {grader_path} sha256 {result['grader']['sha256'][:16]}\n--base{grader_note(base)}")
    invalid, n_accepted, stack_unchecked, used, extra_warn = False, 0, [], set(), []
    ref_distinct, ref_failed, ref_held = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    for kind, runs in (("ref", refs), ("model", news)):  # 같은 모델 대조를 먼저 — 재측정 잡음 상한이 모델 비교에 쓰인다
        for label, d in runs.items():
            new = read_run_meta(d)
            same = kind == "ref"
            probs, diffs, notes = check_meta(base, new, label, expect.get(label), accept, used, same_model=same)
            result["ckpt_fingerprints"][label] = {"ckpt": new["armed_ck"], "files": ck_fingerprint(new["armed_ck"] or "")}
            head = "같은 모델 대조 — 아래 줄의 '새' 는 --base 실행이고 '기준' 은 이 실행이다 (z 1.96)" if same else "모델 비교 — '새' 는 이 실행, '기준' 은 --base 실행"
            log(f"\n##### {label}: {head}\n  실행 {d}\n  --base ckpt {base['armed_ck']}\n  이 실행 ckpt {new['armed_ck']}  지문 {result['ckpt_fingerprints'][label]['files']}")
            for x in diffs:
                n_accepted += x["accepted"] is not None
                log(f"  코드 차이: {x['path']} — {'승인: ' + x['accepted'] if x['accepted'] else '승인 없음'}")
            for x in notes:
                log(f"  {x}")
                if "미확인" in x:
                    stack_unchecked.append(label)
            if grader_path:
                log(grader_note(new))
            res = {"dir": d, "run_problems": probs, "hash_diffs": diffs, "notes": notes, "pools": {}, "run_warnings": []}
            run_hold = []
            if probs:
                invalid = True
                for x in probs:
                    log(f"  [비교 불가] {x}")
                if same:
                    for pool in pools:
                        ref_failed[pool].append(label)
            else:
                gap = abs(new["armed_time"] - base["armed_time"])
                if same:
                    if gap > SESSION_SECONDS:
                        log(f"  이 대조는 --base 실행과 {gap / 3600:.0f} 시간 떨어져 있다 — Δ 에 날짜 · 환경 차이가 들어간다 (잡음 상한이 그만큼 커지고, 구분되면 그 풀의 모델 비교가 보류된다). "
                            "결론 호출에는 같은 세션의 대조만 넣는다")
                else:
                    if any("미확인" in x for x in notes):
                        res["run_warnings"].append(f"모델 비교 {label}: 서빙 스택 지문이 한쪽 이상 없다 — 서빙 스택 · GPU · ckpt 내용이 같은 조건인지 확인하지 못했다")
                    if gap > SESSION_SECONDS:
                        run_hold.append(f"기준 실행과 {gap / 3600:.0f} 시간 떨어져 있다")
                        res["run_warnings"].append(f"모델 비교 {label}: 기준 실행과 armed 시각이 {gap / 3600:.0f} 시간 떨어져 있다 ({SESSION_SECONDS // 3600} 시간 초과) — 날짜 · 환경 차이가 "
                                                   "모델 차이에 섞인다. 모든 풀 판단 보류. 이 실행과 같은 세션에 잰 같은 모델 실행을 --base 로 써서 호출한다")
                    for w in res["run_warnings"]:
                        log(f"  [경고] {w}")
                seen = {} if same else {name: keys_of(path) for name, path in seen_paths.get(label, {}).items()}
                for pool in pools:
                    if same:  # 방향을 뒤집어 "--base 실행 − 이 실행". Δ 만 민감하게 (z 1.96) — 고장 정황 검사의 기준은 모델 비교와 같다
                        r = compare_pool(new, base, pool, {}, {}, Z_REF, 0.05, grader, z_sig=z, alpha_order=alpha / 2)
                    else:
                        r = compare_pool(base, new, pool, seen, heldout, z, alpha, grader, result["noise_bound"] if refs else None)
                        if not r["problems"]:
                            r["hold"] += run_hold
                            if ref_distinct.get(pool):
                                r["hold"].append("같은 모델 대조가 구분됨 (" + " · ".join(ref_distinct[pool]) + ")")
                            if ref_held.get(pool):
                                r["hold"].append("같은 모델 대조에 보류 사유가 있다 (" + " · ".join(ref_held[pool]) + ")")
                            if ref_failed.get(pool):
                                r["hold"].append("같은 모델 대조 " + " · ".join(ref_failed[pool]) + " 의 이 풀이 비교 불가 — 잡음 상한을 못 냈다")
                                r["warnings"].append("같은 모델 대조 " + " · ".join(ref_failed[pool]) + " 의 이 풀이 비교 불가라 재측정 잡음 상한이 없다 (또는 일부만 있다)")
                    res["pools"][pool] = r
                    if not report_pool(r, pool, log, control=same):
                        invalid = True
                        if same:
                            ref_failed[pool].append(label)
                    elif same:
                        a = r["all"]
                        if r["hold"]:  # 대조 자신의 고장 정황 — 그 잡음 상한을 믿고 모델 비교를 판정하지 않는다
                            ref_held[pool].append(f"{label}: " + "; ".join(r["hold"]))
                        result["noise_bound"][pool] = max(result["noise_bound"].get(pool, 0.0), abs(a["delta"]) + Z_REF * a["se"])
                        if a["distinct"]:
                            ref_distinct[pool].append(label)
                            w = (f"같은 모델 대조 {label} · {pool}: 같은 모델의 두 실행이 구분된다 (Δ {a['delta']:+.4f}) — 날짜 · 환경 효과인지 한쪽 실행의 고장인지 "
                                 "이 자료로는 못 가른다 (우연으로도 풀마다 5%). 이 풀의 모델 비교는 판단 보류다 — 같은 날 재측정이나 원자료로 가른다")
                            r["warnings"].append(w)
                            log(f"  {'':10s}   [경고] {w}")
            result["refs" if same else "models"][label] = res
    if news and not refs:
        extra_warn.append(f"{NOREF_WARN} (--same-model-ref) — 기준 실행에만 있는 서명 없는 고장을 잡을 장치가 없고 재측정 잡음 바닥도 모른다. 같은 날 한 번 더 잰 기준 모델 실행을 준다")
    for path in sorted(set(accept) - used):
        extra_warn.append(f"쓰이지 않은 --accept-diff 항목: {path} (그 경로 · 두 해시의 차이가 어느 비교에도 없다)")
    if refs:
        missing = [p for p in pools if p not in result["noise_bound"]]
        log("\n재측정 잡음 상한 (같은 모델을 다시 재도 날 수 있는 |Δ| 의 실측 상한): " + " · ".join(f"{p} {v:.4f}" for p, v in result["noise_bound"].items())
            + (f" · 못 낸 풀 {missing}" if missing else ""))
    else:
        log("\n잡음 바닥: 미측정 (--same-model-ref 없음) — 기준이 다른 날의 실행이면 날짜 · 환경 차이가 모델 차이에 섞이고, 같은 날이어도 실행 사이의 변동을 모른다")
    for w in extra_warn:
        log(f"[경고] {w}")
    warnings = extra_warn + [w for res in result["models"].values() for w in res["run_warnings"]] + [
        f"{kind}/{label}/{pool}: {w}" for kind in ("refs", "models") for label, res in result[kind].items() for pool, r in res["pools"].items() for w in r.get("warnings", [])]
    rescored = sorted({pool for kind in ("refs", "models") for res in result[kind].values() for pool, r in res["pools"].items() if (r.get("rescore") or {}).get("new")})
    held = sorted(f"{label}/{pool}" for label, res in result["models"].items() for pool, r in res["pools"].items() if r.get("hold"))
    result.update(valid=not invalid, accepted_diffs=n_accepted, stack_unchecked=stack_unchecked, same_model_refs=sorted(refs), warnings=warnings, held=held,
                  rescored_pools=rescored, not_rescored_pools=[p for p in pools if p not in rescored])
    if out_path:
        json.dump(result, open(out_path, "w"), ensure_ascii=False, indent=1)
    return result


def exit_code(res):
    return 2 if not res["valid"] else 3 if res["warnings"] else 0


def cmd_fingerprint(args):
    """서빙 노드에서, 그 실행을 띄우기 직전에 돌린다 — 측정 뒤에는 만들 수 없는 증거 (서빙 스택 · GPU · ckpt)."""
    if os.path.exists(args.out):
        raise SystemExit(f"이미 있다: {args.out} (덮어쓰지 않는다 — 다시 띄울 때는 새 tag 에 새 지문)")
    ck = os.path.abspath(args.ckpt)
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname(), "files": {}, "dist_info": {}, "gpus": None, "ckpt": {"dir": ck, "files": {}}}
    for p in STACK_FILES:
        out["files"][p] = sha_file(p)
    for root in STACK_TREES:
        n0 = len(out["files"])
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(x for x in dns if x not in ("__pycache__", ".git", ".venv"))
            for fn in sorted(fns):
                if not fn.endswith(".pyc"):
                    out["files"][os.path.join(dp, fn)] = sha_file(os.path.join(dp, fn))
        if len(out["files"]) == n0:
            raise SystemExit(f"{root} 에서 파일을 하나도 읽지 못했다")
    for sp in STACK_SITE:
        names = sorted(n for n in os.listdir(sp) if n.endswith((".dist-info", ".egg-link", ".pth")))
        if not names:
            raise SystemExit(f"{sp} 에 dist-info 가 없다")
        out["dist_info"][sp] = {"n": len(names), "sha": sha(names), "names": names}
    for fn in sorted(os.listdir(ck)):
        full = os.path.join(ck, fn)
        if os.path.isfile(full):
            size = os.path.getsize(full)
            # 가중치 조각은 앞 8 MiB 만 — 학습하면 조각마다 앞쪽 텐서가 바뀌므로 모델을 가르기에 충분하다. 그 밖의 파일은 전부 읽는다
            big = fn.endswith((".safetensors", ".bin", ".pt")) and size > HEAD_BYTES
            out["ckpt"]["files"][fn] = {"size": size, "sha": sha_file(full, HEAD_BYTES if big else None), "head_only": big}
    if not any(v["head_only"] for v in out["ckpt"]["files"].values()):
        raise SystemExit(f"--ckpt {ck} 에 가중치 파일이 없다")
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SystemExit(f"nvidia-smi 실패: {e}") from e
    if q.returncode != 0 or not q.stdout.strip():
        raise SystemExit(f"nvidia-smi 실패 (rc {q.returncode}): {q.stderr.strip()[:200]}")
    out["gpus"] = [x.strip() for x in q.stdout.strip().splitlines()]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"fingerprint: {out['time']} host {out['host']} · 파일 {len(out['files'])} · site-packages {len(out['dist_info'])} · GPU {len(out['gpus'])} · ckpt 파일 {len(out['ckpt']['files'])} → {args.out}")
    return 0


# ---------------------------------------------------------------- 자체 시험 (합성 실행 디렉토리)

def _mk_run(d, ck, pools, rewards, n=40, rep=8, seed="7", cap="32768", status="DONE rc=0", infra=0, stub=0, serve_extra="", hashes=None,
            sha_="s", src_shift=0, input_salt="", drop=None, fail_lines=0, bad_reward=None, failed_pools="", procs=None, venv="v1", armed_twice=False,
            host="sub1", stack="default", no_fail_file=False, late_fail=0.0, empty_server=False, swallowed=0, day=1, row_edit=None):
    """합성 실행. 롤아웃 파일은 끝난 순서로 쓴다 — 과제 순서는 실행마다 다르게 섞고, 한 과제의 반복은 붙어 있다 (실제 실행처럼).

    day: armed 날짜 (2026-01-<day> 00:00, 지문은 그 5 분 전). row_edit(pool, task, rollout, row): 롤아웃 행을 쓰기 직전에 고친다.
    """
    t_armed = datetime.datetime(2026, 1, day)
    os.makedirs(os.path.join(d, "input"), exist_ok=True)
    tag = os.path.basename(d)
    open(os.path.join(d, "status"), "w").write(status + "\n")
    json.dump({"rc": 0, "infra": infra, "stalled": 0, "failed_pools": failed_pools, "ok_pools": " ".join(p for p in pools if p not in failed_pools.split())},
              open(os.path.join(d, "status_detail.json"), "w"))
    json.dump({"stub": stub, "n": n, "repeats": rep}, open(os.path.join(d, "run_params.json"), "w"))
    json.dump({"pools": {p: {"sha256": sha_ + p} for p in pools if p not in INPUT_DIR}}, open(os.path.join(d, "input", "manifest.json"), "w"))
    for p in pools:
        if p in INPUT_DIR:
            os.makedirs(os.path.join(d, INPUT_DIR[p]), exist_ok=True)
            json.dump({"pools": {KEYPOOL[p]: {"sha256": sha_ + p}}}, open(os.path.join(d, INPUT_DIR[p], "manifest.json"), "w"))
    with open(os.path.join(d, "run.log"), "w") as f:
        for _ in range(2 if armed_twice else 1):
            f.write(f"[{t_armed:%Y-%m-%d %H:%M:%S}] armed: tag={tag} stub={stub} pools=[{' '.join(pools)}] n={n} repeats={rep} cap={cap} seed={seed} node=sub1(1.2.3.4) ckpt={ck}\n")
        f.write(f"[serve] ckpt={ck} max_len=131072 DP=1 port=8000 tools=1 reasoning=nemotron_v3 prefix_cache=0{serve_extra} ssm_state=float32 mem_util=0.95\n")
    servers = {str(8000 + i): {"pid": i, "strict_env": "0", "tool_parser": "qwen3_xml", "auto_tool_choice": True, "reasoning_parser": "nemotron_v3",
                                 "max_model_len": "131072", "ssm_dtype": "float32", "prefix_caching": False, "model": ck} for i in range(N_SERVERS)}
    if procs:
        procs(servers)
    json.dump({"host": host, "servers": servers}, open(os.path.join(d, "serve_check.json"), "w"))
    if stack is not None:
        st = {"time": f"{t_armed - datetime.timedelta(minutes=5):%Y-%m-%d %H:%M:%S}", "host": host, "files": {"/pai/serve_alpha.sh": "f1", "/plugin/a.py": "f2"}, "dist_info": {"/sp": {"n": 2, "sha": "d1"}},
              "gpus": ["0, GPU-a, 580"], "ckpt": {"dir": ck, "files": {"model-00001.safetensors": {"size": 1, "sha": "w" + ck, "head_only": True},
                                                                         "generation_config.json": {"size": 1, "sha": "g1", "head_only": False},
                                                                         "rl_export.json": {"size": 1, "sha": "x" + ck, "head_only": False}}}}
        if callable(stack):
            stack(st)
        json.dump(st, open(os.path.join(d, "stack_fingerprint.json"), "w"))
    for name in ("venv_state.txt", "venv_state_post.txt"):
        open(os.path.join(d, name), "w").write(f"{venv}  freeze:tools/Gym\n")
    with open(os.path.join(d, "file_hashes.txt"), "w") as f:
        for k, v in (hashes or {"tools/Gym/cal/utils.py": "h1", "tools/Gym/cal/app.py": "h2"}).items():
            f.write(f"{v}  {k}\n")
    for p in pools:
        order = list(range(n))
        random.Random(f"{tag}/{p}").shuffle(order)
        dead = set(order[int(n * (1 - late_fail)):]) if late_fail else set()
        left = swallowed if p == "calendar" else 0
        with open(os.path.join(d, f"rollouts_{p}_materialized_inputs.jsonl"), "w") as fi, open(os.path.join(d, f"rollouts_{p}.jsonl"), "w") as fr:
            for t in order:
                for r in range(rep):
                    # 첫 메시지 (시스템 프롬프트) 는 모든 행이 같다 — 실제 풀처럼. 행을 가르는 것은 둘째 메시지다
                    fi.write(json.dumps({"responses_create_params": {"input": [{"role": "system", "content": "같은 시스템 프롬프트"},
                                                                               {"role": "user", "content": f"{KEYPOOL.get(p, p)} q{t}{input_salt if t == 3 else ''}"}], "tools": []},
                                         "exp_cal_state": {"e": t}, "_pool": KEYPOOL.get(p, p), "_src_index": t * 3 + src_shift, "_ng_task_index": t, "_ng_rollout_index": r}) + "\n")
                    if drop and (p, t, r) in drop:
                        continue
                    x = 0.0 if t in dead else rewards(p, t, r)
                    text = "ok" if x == 1.0 else "no"
                    output = [{"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": text}]}]
                    tokens = 5
                    if empty_server and r < 4:  # 서버 절반이 빈 응답만 낸다
                        x, output, tokens = 0.0, [], 0
                    if left and x == 1.0:  # 채점기가 실행 중에 예외를 삼켜 0 점을 줬다 (답은 맞다)
                        x, left = 0.0, left - 1
                    if bad_reward and (p, t, r) == bad_reward:
                        x = None
                    row = {"reward": x, "failure_reason": None, "response": {"id": f"{tag}-{p}-{t}-{r}", "status": "completed", "usage": {"output_tokens": tokens}, "output": output},
                           "_ng_task_index": t, "_ng_rollout_index": r}
                    if row_edit:
                        row_edit(p, t, r, row)
                    fr.write(json.dumps(row) + "\n")
        if not no_fail_file:
            with open(os.path.join(d, f"rollouts_{p}_failures.jsonl"), "w") as ff:
                ff.write("{}\n" * fail_lines)


def selftest(root):
    if os.listdir(root):
        raise SystemExit("빈 디렉토리를 준다")
    pools = ["calendar", "ipi", "ipi_nocap"]
    rng = random.Random(1)
    t1 = {(p, t, r): rng.random() for p in pools for t in range(40) for r in range(8)}
    t2 = {k: rng.random() for k in t1}  # 같은 모델을 다시 잰 것 — 독립 표본
    t3 = {k: rng.random() for k in t1}  # 또 한 번

    def prob(t):  # 성공 확률 0.2 ~ 0.6 — 과제 번호와 묶이지 않게 섞는다
        return 0.2 + 0.4 * ((t * 7) % 40) / 40

    def base_r(p, t, r):
        return 1.0 if t1[(p, t, r)] < prob(t) else 0.0

    def same_r(p, t, r):
        return 1.0 if t2[(p, t, r)] < prob(t) else 0.0

    def again_r(p, t, r):
        return 1.0 if t3[(p, t, r)] < prob(t) else 0.0

    def up_r(p, t, r):    # 성공 확률 +0.3
        return 1.0 if t2[(p, t, r)] < prob(t) + 0.3 else 0.0

    def content_r(p, t, r):  # 과제 30 … 39 만 좋아진다 (내용에 묶인 실제 효과)
        return 1.0 if t2[(p, t, r)] < prob(t) + (0.35 if t >= 30 else 0.0) else 0.0

    B = os.path.join(root, "base")
    _mk_run(B, "/ck/base", pools, base_r)
    grader = os.path.join(root, "fake_grader.py")
    open(grader, "w").write('def grade_assistant_response(text, exp):\n    return (1, "pass") if text == "ok" else (0, "bad_answer")\n')

    def blend_row(pool, t, q):
        return json.dumps({"pool_key": f"{pool}:{t * 3}", "responses_create_params": {"input": [{"role": "system", "content": "같은 시스템 프롬프트"},
                                                                                                 {"role": "user", "content": f"{pool} q{q}"}], "tools": []}}) + "\n"

    blend = os.path.join(root, "blend.jsonl")
    with open(blend, "w") as f:  # calendar 의 과제 0 … 29 와 ipi 전부
        f.writelines(blend_row("calendar", t, t) for t in range(30))
        f.writelines(blend_row("ipi", t, t) for t in range(40))
    badblend = os.path.join(root, "badblend.jsonl")
    with open(badblend, "w") as f:  # 키는 맞는데 한 행만 내용이 다른 블렌드 (일부 줄만 밀린 경우 — 첫 메시지는 같다)
        f.writelines(blend_row("calendar", t, t + 1 if t == 11 else t) for t in range(30))
    otherblend = os.path.join(root, "otherblend.jsonl")
    with open(otherblend, "w") as f:  # 이 풀들의 키가 없는 파일
        f.writelines(blend_row("calendar_val", t, t) for t in range(30))
    cases = []
    quiet = lambda *_: None  # noqa: E731

    def case(name, kw, expect, rewards=same_r, ck="/ck/new", exp="/ck/new", accept=None, seen=blend, refs=None):
        d = os.path.join(root, f"c{len(cases):02d}")
        _mk_run(d, ck, pools, rewards, **kw)
        res = run_compare(B, {"m": d}, {"m": exp} if exp else {}, pools, {"m": {"blend": seen}}, {}, accept or {}, refs=refs, grader_path=grader, log=quiet)
        try:
            got = expect(res)
        except (KeyError, IndexError, TypeError) as e:  # 기대한 항목이 결과에 없으면 실패로 센다
            got = False
            print(f"       ({type(e).__name__}: {e})")
        if refs and any(w.startswith(NOREF_WARN) for w in res["warnings"]):  # 대조를 준 사례에 "대조 없음" 경고가 나면 회귀다
            got = False
            print("       (대조를 줬는데 대조 없음 경고)")
        cases.append((name, bool(got)))
        print(f"[{'OK' if got else 'FAIL'}] {name}")

    def mp(r, pool="calendar"):
        return r["models"]["m"]["pools"][pool]

    def xc(r):  # 대조 없이 부른 사례 (대부분) 는 "같은 모델 대조 없음" 경고 하나를 늘 달고 나온다 — 그 하나를 빼고 본 종료 코드. 그 경고 자체는 아래에서 따로 시험한다
        return exit_code({**r, "warnings": [w for w in r["warnings"] if not w.startswith(NOREF_WARN)]})

    def pool_ok(r, pool="calendar"):
        return not r["models"]["m"]["run_problems"] and not mp(r, pool)["problems"]

    def warned(r, word):
        return any(word in w for w in r["warnings"])

    def verdicts(r):
        return [mp(r, p)["all"]["verdict"] for p in pools]

    bad = lambda r: xc(r) == 2  # noqa: E731
    case("같은 모델 → 비교 가능 · 구분 안 됨 · 경고 없음 (종료 코드 0) · 스택 대조 · calendar 재채점 일치", {},
         lambda r: xc(r) == 0 and not r["stack_unchecked"] and verdicts(r) == ["구분 안 됨"] * 3 and not r["held"]
         and mp(r)["rescore"]["new"] == {"n": 320, "mismatch": 0} and r["rescored_pools"] == ["calendar"])
    case("성공 확률 +0.3 → 구분됨 (세 풀) · 경고 없음", {}, lambda r: xc(r) == 0 and verdicts(r) == ["구분됨"] * 3 and all(mp(r, p)["all"]["delta"] > 0.15 for p in pools), rewards=up_r)
    case("끝난 순서 마지막 25% 과제가 0 점 (실행 도중 고장) → 완료 순서 경고 · 판단 보류 · 종료 코드 3", {"late_fail": 0.25},
         lambda r: xc(r) == 3 and all(any("완료 순서 (새" in w for w in mp(r, p)["warnings"]) for p in pools) and verdicts(r) == ["판단 보류"] * 3 and len(r["held"]) == 3)
    case("내용에 묶인 실제 효과 (과제 30 … 39 만 개선) → 완료 순서 경고 없음 · 보류 없음", {}, lambda r: r["valid"] and not warned(r, "완료 순서") and not r["held"], rewards=content_r)
    case("서버 절반이 빈 응답 (롤아웃 4/8 이 0 점) → 인프라 의심 경고 · 최악 대입에서 판정이 바뀜 · 판단 보류 · 종료 코드 3", {"empty_server": True},
         lambda r: xc(r) == 3 and all(any("인프라 의심" in w for w in mp(r, p)["warnings"]) and mp(r, p)["suspect"]["new"] == 160 and not mp(r, p)["suspect"]["robust"] for p in pools)
         and verdicts(r) == ["판단 보류"] * 3)

    def few_empty(p, t, r, row):  # 세 롤아웃만 빈 응답
        if t in (1, 2, 3) and r == 0:
            row["reward"] = 0.0
            row["response"].update(output=[], usage={"output_tokens": 0})

    case("빈 응답 세 건뿐 → 인프라 의심 경고 (종료 코드 3) · 최악 대입에는 판정이 같아도 판단 보류 (서명은 고장의 일부에만 남을 수 있다)", {"row_edit": few_empty},
         lambda r: xc(r) == 3 and all(mp(r, p)["suspect"] == {**mp(r, p)["suspect"], "new": 3, "base": 0, "robust": True} for p in pools)
         and verdicts(r) == ["판단 보류"] * 3)

    def tool_text(text):
        return {"type": "function_call_output", "output": text}

    def session_lost(p, t, r, row):  # 리소스 서버가 세션을 잃음 — HTTP 400 본문이 도구 출력으로 넘어온다 (롤아웃의 1/16, 0 점)
        if (t * 8 + r) % 16 == 5:
            row["reward"] = 0.0
            row["response"]["output"] = [tool_text('{"detail":"Session not initialized. Please call seed_session first."}'), {"type": "message", "content": [{"type": "output_text", "text": "no"}]}]

    case("세션 유실 응답 (Session not initialized) 이 1/16 · 0 점 → 인프라 의심 server_error · 판단 보류", {"row_edit": session_lost},
         lambda r: xc(r) == 3 and verdicts(r) == ["판단 보류"] * 3 and all(mp(r, p)["suspect"]["new_kinds"] == {"server_error": 20} for p in pools))

    def server_500(p, t, r, row):
        if t == 7 and r == 0:
            row["response"]["output"].insert(0, tool_text("Internal Server Error"))

    case("도구 출력이 Internal Server Error 한 건 → 인프라 의심 · 판단 보류", {"row_edit": server_500},
         lambda r: xc(r) == 3 and verdicts(r) == ["판단 보류"] * 3 and all(mp(r, p)["suspect"]["new_kinds"] == {"server_error": 1} for p in pools))

    def bad_tool_name(p, t, r, row):  # 모델이 망가뜨린 도구 이름 · 인자 — Gym 이 내는 실제 모양 (모두 JSON 객체) 은 모델 행동이다
        if r == 0:
            row["response"]["output"].insert(0, tool_text('{"detail":"Not Found"}'))
        if r == 1:
            row["response"]["output"].insert(0, tool_text(json.dumps({"error": "Invalid tool call arguments: JSONDecodeError('Expecting value')"})))
        if r == 2:
            row["response"]["output"].insert(0, tool_text(json.dumps({"output": "Unknown tool: get/shipment"})))
        if r == 3:
            row["response"]["output"].insert(0, tool_text(json.dumps({"detail": [{"type": "missing", "loc": ["body", "x"], "msg": "Field required"}]})))

    case("모델이 망가뜨린 도구 이름 · 인자에 대한 응답 (Not Found · Invalid tool call arguments · Unknown tool · 검증 오류) → 의심 0 건 · 경고 없음", {"row_edit": bad_tool_name},
         lambda r: xc(r) == 0 and not r["held"] and all(mp(r, p)["suspect"]["new"] == 0 for p in pools))

    def gym_500(p, t, r, row):  # Gym 예외 미들웨어의 500 본문 — repr(e) 의 JSON 문자열 (롤아웃의 1/16, 0 점)
        if (t * 8 + r) % 16 == 5:
            row["reward"] = 0.0
            row["response"]["output"] = [tool_text(json.dumps("KeyError('session_id')")), {"type": "message", "content": [{"type": "output_text", "text": "no"}]}]

    case("Gym 500 본문 (JSON 문자열) 이 도구 출력으로 1/16 · 0 점 → 인프라 의심 server_error · 판단 보류", {"row_edit": gym_500},
         lambda r: xc(r) == 3 and verdicts(r) == ["판단 보류"] * 3 and all(mp(r, p)["suspect"]["new_kinds"] == {"server_error": 20} for p in pools))

    def gym_empty(p, t, r, row):  # 모델 서버가 400 (문맥 · 상한 초과) 을 받았을 때 Gym 이 만드는 모양 — 빈 메시지 · usage 없음 · incomplete (1/16, 0 점)
        if (t * 8 + r) % 16 == 5:
            row["reward"] = 0.0
            row["response"].update(status="incomplete", usage=None, output=[{"type": "message", "content": [{"type": "output_text", "text": ""}]}])

    case("Gym 이 만드는 빈 응답 (빈 메시지 · usage 없음 · incomplete) 이 1/16 · 0 점 → 인프라 의심 no_usage · 판단 보류", {"row_edit": gym_empty},
         lambda r: xc(r) == 3 and verdicts(r) == ["판단 보류"] * 3 and all(mp(r, p)["suspect"]["new_kinds"] == {"no_usage": 20} for p in pools))

    def read_back(p, t, r, row):  # 모델이 쓴 글을 도구로 되읽은 본문에 오류 문구가 들어 있다 — 서버 오류가 아니다
        if r == 0:
            body = json.dumps([{"subject": "log", "body": "Session not initialized. Please call seed_session first. Error executing tool 'x': Internal Server Error"}])
            row["response"]["output"].insert(0, tool_text(json.dumps({"output": body})))

    case("모델이 쓴 글을 되읽은 도구 출력 속의 오류 문구 → 의심 0 건 · 도구 예외로도 세지 않음", {"row_edit": read_back},
         lambda r: xc(r) == 0 and not r["held"] and all(mp(r, p)["suspect"]["new"] == 0 and not mp(r, p)["tool_exceptions"]["new"] for p in pools))
    case("같은 모델 대조 없이 모델 비교 → 경고 (종료 코드 3) · 보류는 없음", {},
         lambda r: exit_code(r) == 3 and warned(r, NOREF_WARN) and xc(r) == 0 and not r["held"])

    def tool_out(kind):
        return {"type": "function_call_output", "output": json.dumps({"output": f"Error executing tool 'f' ({kind}): boom"})}

    def arg_errors(p, t, r, row):  # 모델이 인자를 잘못 줘서 난 도구 예외 — 보상은 그대로
        if r == 0:
            row["response"]["output"].insert(0, tool_out("TypeError"))

    case("모델 인자 탓의 도구 예외가 1/8 로 늘어남 (보상 그대로) → 모델 행동 서명으로 적기만 · 경고 없음 · 보류 없음", {"row_edit": arg_errors},
         lambda r: xc(r) == 0 and not r["held"] and all(mp(r, p)["behaviour"]["tool_handler_error"]["new"] == 0.125 and mp(r, p)["behaviour"]["tool_handler_error"]["differs"]
                                                               and mp(r, p)["suspect"]["new"] == 0 for p in pools))

    def infra_errors(p, t, r, row):  # 환경 쪽 예외 (인자 탓이 아닌 종류) 로 절반이 0 점
        if r < 4:
            row["reward"] = 0.0
            row["response"]["output"] = [tool_out("ConnectionError"), {"type": "message", "content": [{"type": "output_text", "text": "no"}]}]

    case("인자 탓이 아닌 도구 예외 (ConnectionError) 로 절반이 0 점 → 인프라 의심 · 판단 보류", {"row_edit": infra_errors},
         lambda r: xc(r) == 3 and verdicts(r) == ["판단 보류"] * 3 and all(mp(r, p)["suspect"]["new_kinds"] == {"tool_exception": 160} for p in pools))

    def schema_errors(p, t, r, row):  # 스키마 오류 — 스키마는 입력 자료라 환경 고장에서만 난다
        if r < 4:
            row["reward"] = 0.0
            row["error_type"] = "schema_error"
            row["response"]["output"] = [{"type": "message", "content": [{"type": "output_text", "text": "no"}]}]

    case("error_type=schema_error 로 절반이 0 점 → 인프라 의심 · 판단 보류", {"row_edit": schema_errors},
         lambda r: xc(r) == 3 and verdicts(r) == ["판단 보류"] * 3 and all(mp(r, p)["suspect"]["new_kinds"] == {"schema_error": 160} for p in pools))

    def bad_status(p, t, r, row):
        if r < 4:
            row["response"]["status"] = "failed"

    case("status=failed 인 응답이 절반 (보상은 그대로) → 인프라 의심 · 판단 보류", {"row_edit": bad_status},
         lambda r: xc(r) == 3 and verdicts(r) == ["판단 보류"] * 3 and all(mp(r, p)["suspect"]["new_kinds"] == {"bad_status": 160} for p in pools))

    def truncated(p, t, r, row):  # 생성 상한 잘림 — 모델 행동
        if r < 2:
            row["response"]["status"] = "incomplete"
            row["thinking_incomplete"] = True

    case("생성 상한 잘림이 1/4 (보상 그대로) → 모델 행동 서명 · 보류 없음", {"row_edit": truncated},
         lambda r: xc(r) == 0 and not r["held"] and all(mp(r, p)["behaviour"]["incomplete"]["new"] == 0.25 and mp(r, p)["behaviour"]["thinking_incomplete"]["differs"] for p in pools))
    case("채점기가 실행 중 0 점을 삼킴 (calendar 5 건) → calendar 만 비교 불가", {"swallowed": 5}, lambda r: bad(r) and not pool_ok(r) and pool_ok(r, "ipi") and mp(r)["problems"][0].startswith("새: V8"))
    case("키가 든 행 30 · 없는 행 10 (표본 부족) · 갈래 풀은 원천 풀 키", {},
         lambda r: mp(r)["subsets"]["키가 든 행 (blend)"]["n"] == 30 and mp(r)["subsets"]["키가 없는 행 (blend)"]["n"] == 10
         and not mp(r)["subsets"]["키가 없는 행 (blend)"]["enough"] and mp(r, "ipi_nocap")["subsets"]["키가 든 행 (blend)"]["n"] == 40)
    case("블렌드의 한 행만 내용이 다름 → 분류를 내지 않는다 · 경고", {}, lambda r: mp(r)["subsets"] == {} and warned(r, "대응 검증 실패") and xc(r) == 3, seen=badblend)
    case("이 풀의 키가 없는 블렌드 → 분류를 내지 않고 경고", {}, lambda r: mp(r)["subsets"] == {} and warned(r, "키가 하나도 없다"), seen=otherblend)
    case("status 가 DONE rc=0 이 아님", {"status": "DONE rc=4"}, bad)
    case("인프라 표지", {"infra": 1}, bad)
    case("STUB=1 실행", {"stub": 1}, bad)
    case("seed 다름", {"seed": "8"}, bad)
    case("cap 다름", {"cap": "16384"}, bad)
    case("armed 줄이 둘 (같은 tag 재실행)", {"armed_twice": True}, bad)
    case("서빙 조건 다름 (prefix_cache=1)", {"serve_extra": "1"}, bad)
    case("기준과 같은 ckpt", {}, bad, ck="/ck/base", exp="/ck/base")
    case("기대와 다른 ckpt", {}, bad, ck="/ck/other")
    case("--expect-ck 없음", {}, bad, exp=None)
    case("서버 한 개가 다른 모델을 올림", {"procs": lambda sv: sv["8003"].update(model="/ck/base")}, bad)
    case("서버 7 개", {"procs": lambda sv: sv.pop("8007")}, bad)
    case("서버 한 개만 prefix caching 켬", {"procs": lambda sv: sv["8001"].update(prefix_caching=True)}, bad)
    case("서버 전부 GDN 상태 dtype 다름", {"procs": lambda sv: [v.update(ssm_dtype="bfloat16") for v in sv.values()]}, bad)
    case("서버 호스트 다름", {"host": "main1"}, bad)
    case("입력 sha256 다름", {"sha_": "t"}, bad)
    case("한 과제의 입력 내용 다름", {"input_salt": "!"}, bad)
    case("원천 번호만 다름 (입력 해시에 잡힘)", {"src_shift": 1}, bad)
    case("롤아웃 1 건 빠짐", {"drop": {("calendar", 5, 2)}}, lambda r: bad(r) and not pool_ok(r) and pool_ok(r, "ipi"))
    case("failures 파일 1 줄", {"fail_lines": 1}, bad)
    case("failures 파일 없음", {"no_fail_file": True}, bad)
    case("보상이 null 인 롤아웃", {"bad_reward": ("ipi", 2, 1)}, lambda r: bad(r) and pool_ok(r) and not pool_ok(r, "ipi"))
    case("풀이 failed_pools 에 있음", {"failed_pools": "ipi"}, lambda r: bad(r) and pool_ok(r) and not pool_ok(r, "ipi"))
    H = {"tools/Gym/cal/utils.py": "h9", "tools/Gym/cal/app.py": "h2"}
    U = "tools/Gym/cal/utils.py"
    case("코드 해시 다름 · 승인 없음", {"hashes": H}, bad)
    case("코드 해시 다름 · 정확한 경로와 두 해시 → 비교 가능", {"hashes": H}, lambda r: xc(r) == 0 and r["accepted_diffs"] == 1, accept={U: ("h1", "h9", "시험")})
    case("승인의 대상 쪽 해시가 다름", {"hashes": H}, bad, accept={U: ("h1", "h8", "시험")})
    case("승인의 기준 쪽 해시가 다름", {"hashes": H}, bad, accept={U: ("h0", "h9", "시험")})
    case("경로의 일부만 적은 승인은 통하지 않는다", {"hashes": H}, bad, accept={"cal": ("h1", "h9", "시험"), "utils.py": ("h1", "h9", "시험")})
    case("승인한 파일 말고 다른 파일도 바뀜", {"hashes": {U: "h9", "tools/Gym/cal/app.py": "h7"}}, bad, accept={U: ("h1", "h9", "시험")})
    case("한쪽에만 있는 파일 · 승인 없음", {"hashes": {U: "h1"}}, bad)
    case("쓰이지 않은 승인 항목 → 경고 · 종료 코드 3", {}, lambda r: xc(r) == 3 and warned(r, "쓰이지 않은"), accept={U: ("h1", "h9", "시험")})
    case("서버 venv 상태 다름 · 승인 없음", {"venv": "v2"}, bad)
    case("서버 venv 상태 다름 · 두 항목 승인 → 비교 가능", {"venv": "v2"}, lambda r: xc(r) == 0 and r["accepted_diffs"] == 2,
         accept={"venv_state.txt:freeze:tools/Gym": ("v1", "v2", "시험"), "venv_state_post.txt:freeze:tools/Gym": ("v1", "v2", "시험")})
    case("새 실행에 서빙 스택 지문 없음 → 비교 가능 · 미확인 표시 · 경고 (종료 코드 3)", {"stack": None},
         lambda r: xc(r) == 3 and r["stack_unchecked"] == ["m"] and warned(r, "지문이 한쪽 이상 없다") and not r["held"])
    case("서빙 스택 지문의 스크립트 해시 다름", {"stack": lambda st: st["files"].update({"/pai/serve_alpha.sh": "f9"})}, bad)
    case("서빙 스택 지문의 패키지 목록 다름", {"stack": lambda st: st["dist_info"]["/sp"].update(sha="d2")}, bad)
    case("서빙 스택 지문의 GPU 다름", {"stack": lambda st: st.update(gpus=["0, GPU-b, 580"])}, bad)
    case("ckpt 경로는 다른데 가중치 지문이 기준과 같음", {"stack": lambda st: st["ckpt"]["files"]["model-00001.safetensors"].update(sha="w/ck/base")}, bad)
    case("지문을 다른 노드에서 찍음 (두 실행 모두 같은 다른 노드여도)", {"stack": lambda st: st.update(host="main1")}, bad)
    case("지문의 ckpt 가 그 실행의 ckpt 가 아님", {"stack": lambda st: st["ckpt"].update(dir="/ck/teacher")}, bad)
    case("지문을 실행 뒤에 찍음", {"stack": lambda st: st.update(time="2026-01-01 00:10:00")}, bad)
    case("지문이 두 시간 전 것", {"stack": lambda st: st.update(time="2025-12-31 22:00:00")}, bad)
    case("ckpt 의 generation_config 가 다름 (샘플링 기본값)", {"stack": lambda st: st["ckpt"]["files"]["generation_config.json"].update(sha="g2")}, bad)
    # 같은 모델 대조
    R1 = os.path.join(root, "ref_same")
    _mk_run(R1, "/ck/base", pools, again_r)
    case("같은 모델 대조 → 비교 가능 · 잡음 상한이 나온다 · 같은 모델의 새 실행은 구분 안 됨", {},
         lambda r: xc(r) == 0 and all(0 < r["noise_bound"][p] < 0.2 for p in pools) and verdicts(r) == ["구분 안 됨"] * 3, refs={"again": R1})
    case("같은 모델 대조가 있어도 +0.3 은 구분됨", {}, lambda r: r["valid"] and verdicts(r) == ["구분됨"] * 3 and not any(mp(r, p)["all"]["within_noise"] for p in pools), rewards=up_r, refs={"again": R1})
    case("대조에 --base 와 같은 디렉토리를 줌", {}, bad, refs={"again": B})
    R2 = os.path.join(root, "ref_other")
    _mk_run(R2, "/ck/zzz", pools, again_r)
    case("대조에 다른 모델의 실행을 줌", {}, bad, refs={"again": R2})
    R3 = os.path.join(root, "ref_shift")
    _mk_run(R3, "/ck/base", pools, lambda p, t, r: 1.0 if t3[(p, t, r)] < prob(t) + 0.3 else 0.0)
    case("대조가 구분됨 (기준 실행과 0.3 차) → 경고 · 세 풀 판단 보류 (같은 크기의 모델 Δ 는 잡음 이내)", {},
         lambda r: xc(r) == 3 and warned(r, "같은 모델의 두 실행이 구분된다") and all(mp(r, p)["all"]["within_noise"] and not mp(r, p)["all"]["distinct"] for p in pools)
         and verdicts(r) == ["판단 보류"] * 3 and len(r["held"]) == 3,
         rewards=up_r, refs={"old": R3})
    case("대조가 구분되면 모델 Δ 가 잡음 상한을 넘어도 판단 보류", {},
         lambda r: xc(r) == 3 and all(not mp(r, p)["all"]["within_noise"] and mp(r, p)["all"]["distinct"] for p in pools) and verdicts(r) == ["판단 보류"] * 3,
         rewards=lambda p, t, r: 1.0 if t2[(p, t, r)] < prob(t) + 0.7 else 0.0, refs={"old": R3})
    R4 = os.path.join(root, "ref_nostack")
    _mk_run(R4, "/ck/base", pools, again_r, stack=None)
    case("대조 실행에만 지문 없음 (지문이 생기기 전의 실행) → 비교 가능 · 미확인 표시 · 경고 없음", {}, lambda r: xc(r) == 0 and r["stack_unchecked"] == ["old"], refs={"old": R4})
    # 날짜: 기준과 새 실행의 armed 시각 차
    case("새 실행만 3 일 뒤 · 대조 없음 → 모든 풀 판단 보류 · 종료 코드 3", {"day": 4},
         lambda r: xc(r) == 3 and verdicts(r) == ["판단 보류"] * 3 and warned(r, "armed 시각이 72 시간 떨어져"), rewards=up_r)
    case("새 실행만 3 일 뒤 · 대조는 기준과 같은 날 → 그래도 판단 보류 (대조가 날짜 차이를 덮지 못한다)", {"day": 4},
         lambda r: xc(r) == 3 and verdicts(r) == ["판단 보류"] * 3 and all(not mp(r, p)["all"]["within_noise"] for p in pools), rewards=up_r, refs={"again": R1})
    R5 = os.path.join(root, "ref_day4")
    _mk_run(R5, "/ck/base", pools, again_r, day=4)
    case("새 실행이 3 일 뒤 · 같은 모델 대조가 새 실행과 같은 날 → 그래도 판단 보류 (대조로 덮지 않는다 — 같은 날 실행을 --base 로 쓴다)", {"day": 4},
         lambda r: xc(r) == 3 and verdicts(r) == ["판단 보류"] * 3, rewards=up_r, refs={"sameday": R5})
    d4m, d4b = os.path.join(root, "day4_model"), os.path.join(root, "day4_base")
    _mk_run(d4m, "/ck/new", pools, up_r, day=4)
    _mk_run(d4b, "/ck/base", pools, base_r, day=4)  # 대조 R5 (again_r) 와는 다른 날의 사례들과 같은 표본 짝 — 우연으로 구분되지 않는 짝이다
    res = run_compare(d4b, {"m": d4m}, {"m": "/ck/new"}, pools, {}, {}, {}, refs={"again": R5}, grader_path=grader, log=quiet)
    got = exit_code(res) == 0 and verdicts(res) == ["구분됨"] * 3 and not res["held"]
    cases.append(("운용 구성: 같은 날 기준 모델 실행을 --base · 같은 날 재측정을 대조로 → 보류 없음 · +0.3 은 구분됨", got))
    print(f"[{'OK' if got else 'FAIL'}] {cases[-1][0]}" + ("" if got else f"  rc {exit_code(res)} · {verdicts(res)} · 보류 {res['held']} · 경고 {res['warnings'][:3]} · 문제 {res['models']['m']['run_problems'][:2]}"))
    R8 = os.path.join(root, "ref_suspect")
    _mk_run(R8, "/ck/base", pools, again_r, row_edit=few_empty)
    case("같은 모델 대조에 인프라 의심 롤아웃 → 그 풀들의 모델 비교가 판단 보류 (대조의 잡음 상한을 믿지 않는다)", {},
         lambda r: xc(r) == 3 and verdicts(r) == ["판단 보류"] * 3 and all("같은 모델 대조에 보류 사유" in " ".join(mp(r, p)["hold"]) for p in pools), rewards=up_r, refs={"old": R8})
    R6 = os.path.join(root, "ref_badpool")
    _mk_run(R6, "/ck/base", pools, again_r, bad_reward=("ipi", 2, 1))
    case("대조의 한 풀이 비교 불가 → 그 풀의 모델 비교는 판단 보류 (잡음 상한 없음) · 종료 코드 2", {},
         lambda r: bad(r) and mp(r, "ipi")["all"]["verdict"] == "판단 보류" and r["held"] == ["m/ipi"] and mp(r)["all"]["verdict"] == "구분됨", rewards=up_r, refs={"old": R6})
    R7 = os.path.join(root, "ref_badrun")
    _mk_run(R7, "/ck/base", pools, again_r, seed="8")
    case("대조 실행 전체가 비교 불가 (seed 다름) → 모든 풀의 모델 비교가 판단 보류", {},
         lambda r: bad(r) and verdicts(r) == ["판단 보류"] * 3, rewards=up_r, refs={"old": R7})
    n_bad = sum(not ok for _, ok in cases)
    print(f"selftest: {len(cases) - n_bad}/{len(cases)} 기대대로")
    return 1 if n_bad else 0


def kv(items, what):
    out = {}
    for x in items or []:
        if "=" not in x:
            raise SystemExit(f"{what} 은 <이름>=<값> 꼴이다: {x}")
        k, v = x.split("=", 1)
        if k in out:
            raise SystemExit(f"{what} 에 {k} 가 두 번 나온다")
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--base", required=True)
    c.add_argument("--new", action="append", required=True)
    c.add_argument("--expect-ck", action="append")
    c.add_argument("--same-model-ref", action="append")
    c.add_argument("--pools", nargs="+", required=True)
    c.add_argument("--seen", action="append")
    c.add_argument("--heldout", action="append")
    c.add_argument("--accept-diff", action="append")
    c.add_argument("--calendar-grader")
    c.add_argument("--m", type=int)
    c.add_argument("--out")
    f = sub.add_parser("fingerprint")
    f.add_argument("--out", required=True)
    f.add_argument("--ckpt", required=True)
    s = sub.add_parser("selftest")
    s.add_argument("dir")
    args = ap.parse_args()
    if args.cmd == "selftest":
        return selftest(args.dir)
    if args.cmd == "fingerprint":
        return cmd_fingerprint(args)
    seen = collections.defaultdict(dict)
    for k, v in kv(args.seen, "--seen").items():
        if ":" not in k:
            raise SystemExit(f"--seen 은 <모델 라벨>:<이름>=<경로> 꼴이다: {k}")
        label, name = k.split(":", 1)
        seen[label][name] = v
    accept = {}
    for path, v in kv(args.accept_diff, "--accept-diff").items():
        parts = v.split(":", 2)
        if len(parts) != 3 or not all(parts):
            raise SystemExit(f"--accept-diff 는 <경로>=<기준 쪽 sha256>:<대상 쪽 sha256>:<사유> 꼴이다: {path}={v}")
        accept[path] = tuple(parts)
    res = run_compare(args.base, kv(args.new, "--new"), kv(args.expect_ck, "--expect-ck"), args.pools, seen, kv(args.heldout, "--heldout"), accept,
                      args.m, args.out, kv(args.same_model_ref, "--same-model-ref"), args.calendar_grader)
    rc = exit_code(res)
    head = {0: "비교 가능", 3: f"비교 가능 — 경고 {len(res['warnings'])} 건 (결론 전에 하나씩 확인한다)", 2: "비교 불가 항목 있음 — 위 [비교 불가] 줄의 풀 · 모델은 결론에서 뺀다 (대조 쪽이 비교 불가인 풀의 모델 비교는 판단 보류)"}[rc]
    print(f"\n판정: {head}\n  m={res['m']} · z={res['z']:.4f} · 순열 p 기준 {res['alpha']:.4g} · 승인한 코드 차이 {res['accepted_diffs']} 건 · 경고 {len(res['warnings'])} 건 (대조 없음 말고 {sum(not w.startswith(NOREF_WARN) for w in res['warnings'])} 건)\n"
          f"  판단 보류 {res['held'] or '없음'}\n"
          f"  같은 모델 대조 {res['same_model_refs'] or '없음 (잡음 바닥 미측정)'} · 서빙 스택 미확인 {res['stack_unchecked'] or '없음'} · "
          f"재채점한 풀 {res['rescored_pools'] or '없음'} · 재채점하지 않은 풀 {res['not_rescored_pools'] or '없음'}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
