#!/usr/bin/env python3
"""SV1 — SWE-bench Verified 를 컴퓨팅 노드에서 잰 결과 (`runs/eval_swe_student.sh`, Gym `swe_agents` + Apptainer) 의 유효성 점검과 모델 간 짝 비교.
CPU · 읽기 전용. 게이트 정의는 docs/GATES.md "SV1".

  judge_swe_verified.py smoke   --input <jsonl> --tag <tag> [--regrade <tag>:<재채점 tag>]
  judge_swe_verified.py check   --input <jsonl> --tag <tag> [--k 1] [--regrade <tag>:<재채점 tag>]          실행 하나의 유효성 (본 측정의 실행마다, 다음 실행 전에)
  judge_swe_verified.py compare --input <jsonl> --a <tag[+tag]> --b <tag[+tag]> [--k 1] [--aa <tag>,<tag>] [--bb <tag>,<tag>]
                                [--golden <tag>[,<tag>…]] [--noop <tag>[,<tag>…]] [--regrade <tag>:<재채점 tag>[,…]]
  judge_swe_verified.py stub    --input <jsonl> --tag <tag> --mode mix|memhog [--golden <tag>[,<tag>…]]     가짜 모델 대조 (C7) 의 판정
  judge_swe_verified.py selftest <빈 디렉토리>
  공통: [--root <측정 디렉토리, 기본 $NRL_ROOT/p0_measure/swe>] [--snap-dir <실행 환경 기록, 기본 $NRL_ROOT/p0_measure/swe_verified/snap>] [--no-snap] [--expect key=value …] [--engine-ok <tag> …]
  종료 코드: 0 = SV1 판정 (구분됨 · 구분 안 됨 · 실행 유효 · 통과) · 4 = SV1 판정 "보류" (⑯) · 2 = 판정 불가 (고장 또는 조건 어긋남) ·
            3 = 값은 냈지만 SV1 판정이 아니다 (빠진 대조가 있거나 --expect · --no-snap · --engine-ok 를 썼다). 자동화는 0 만 통과로 본다.
    `tag1+tag2` 는 같은 모델을 같은 입력으로 두 번 돌려 합친 것이다 (과제별 해결률 = 유효 행의 평균).
    --aa 는 같은 체크포인트를 두 번 잰 실행 쌍이다 (--a 로 합친 두 tag). 둘이 구분되면 기준이 불안정한 것이라 판정하지 않는다. --bb 는 B 쪽의 같은 쌍이다 (--b 로 합친 두 tag).
    B 를 한 번만 재면 판정 줄에 "B 반복 없음" 이 붙고 종료 코드가 3 이다 — B 실행에만 난 표지 없는 고장 (패치가 조용히 빈다) 을 가를 대조가 없다 (검토 3 차 R1).
    --golden 은 정답 패치 검증, --noop 은 아무것도 고치지 않는 패치의 음성 대조, --regrade 는 그 실행이 낸 패치를 CPU 로 다시 채점한 실행이다.
    --expect 는 기대 조건을 바꾼다 (과거 실행으로 도구를 대조할 때만). 하나라도 주면 출력의 판정 줄에 "SV1 판정 아님" 이 붙고 종료 코드가 3 이다.
    --engine-ok <tag> 는 ⑧ 엔진 분석의 종료 코드 2 를 그 실행에 한해 사람이 해제한다 (GATES "SV1" 에 미리 적은 반증 조건을 확인한 뒤에만). 기계로 볼 수 있는 선행 조건
    (`engine_release` — 문제 줄이 전부 알려진 오탐 문구 · 지표가 그 기전과 맞음 · 캐시 적중률 판정 통과) 을 못 채우면 해제되지 않는다. 해제한 판정은 종료 코드 3 이다.
    빠진 대조는 판정 줄에 "… 없음" 으로 붙는다. SV1 의 판정은 그 꼬리가 하나도 없는 것만이다 (종료 코드 0 또는 4).

정의 (2026-12-16, 실행 전에 적음 · 같은 날 독립 검토 1 차 ~ 3 차의 지적으로 고침. 조건 대조 · 짝 부트스트랩은 12-01 에 세 차례 검토받은 `compare_start_eval.py` 와 같다)
- 채점됨: 패치를 낸 행에서 `final_eval_time` > 0 · `final_eval_apptainer_spinup_time` ≥ 0 · 채점 메모리 초과 아님 · 채점 시간 초과 아님 · `resolved` 가 bool.
  패치를 냈는데 이 조건에 못 미치는 행은 **채점 미완료** 다 (채점 컨테이너가 죽은 행의 spinup 은 음수 −1.8e9 또는 None 이다 — `evalstart_s60` 의 두 행).
- 해결: 채점된 행의 `resolved` 가 참. 턴 · 문맥 한도에 걸린 행도 낸 패치가 채점을 통과하면 해결로 센다 (SWE-bench 표준 — 낸 패치로 판정한다.
  과거 측정에서 시간 초과 · 메모리 초과 행은 전부 패치가 없었다). 보상 (`reward`) 은 쓰지 않는다.
- 무효 행: 응답에 모델 출력 (reasoning · function_call · assistant 메시지) 이 하나도 없는 롤아웃 + 없는 행 + 채점 미완료 행. `per_turn_metrics` 가 빈 것으로 보지 않는다
  (시간 초과 · 메모리 초과 행은 모델이 수백 번 불렸어도 비어 있다).
- 머리 숫자: 해결 행 / (과제 수 × 반복) — 무효 행 · 시간 초과 · 메모리 초과는 실패로 센다. Wilson 95% 구간.
- 짝 비교: 두 모델 모두 유효 행이 있는 과제에서 d = (B 의 과제별 해결률) − (A 의 과제별 해결률), Δ = 평균, 95% 구간 = 과제 단위 짝 부트스트랩
  (10,000 회, 시드 0, 2.5 ~ 97.5 백분위). 구간이 0 을 빼면 "구분됨", 포함하면 "구분 안 됨" — 단 민감도 비교 ⑯ 와 결론이 같을 때만이다.
  반복이 1 회씩이면 McNemar 정확 검정의 p 를 참고로 낸다. 부호는 B − A.
- 표지 있는 의심 행: 풀지 못한 행 가운데 무효 · `agent_error_kind` 가 other 또는 oom · 에이전트 시간 초과 · 메모리 초과 · 도구 호출 없음 · 도구 출력 (앞 · 뒤 6,000 자) 에 인프라 오류 문구
  (디스크 · 파일 시스템 · 파일 핸들 · 에이전트 런타임 오류 · 프로세스 생성 실패, `INFRA_PAT`) 가 있는 행 · 채점 보고서에서 패치 적용이 실패한 행, 그리고 없는 행 ·
  재채점이 원래 채점과 달랐던 행 (풀었든 아니든). 과거 실제 실행 넷에서 2.1 ~ 6.0%.
- 표지 없는 빈 패치: 도구를 썼고 오류 종류 · 시간 초과 · 메모리 초과 없이 끝났는데 패치가 없는 행 (과거 5.0 ~ 11.3% — 거의 전부 finish 로 끝낸 모델의 행동).
  편집했는데 빈 패치: 그 가운데 편집에 성공하고 (편집 도구의 성공 관찰 · `sed -i` 류) 되돌리는 명령 없이 끝난 행 (과거 0.5 ~ 2.1% — 무시되는 파일을 고쳤거나 다른 방법으로 되돌린 모델의 행동).
  패치 추출이 조용히 빈 고장 (예: `/testbed` 를 고치면 `/workspace` 사본에서 뽑는 패치가 빈다) 과 행만 보고는 가르지 못한다.
- 인프라 의심 행 = 표지 있는 의심 행 + 빈 패치 행. 고장일 수도 모델의 행동일 수도 있다 — 행만 보고는 가르지 못한다 (⑯ 이 쓴다).
- 다른 경로의 값 (gpu06 mini-swe-agent 의 12.0 등) 과는 견주지 않는다 — 하니스 · 한도 · 프롬프트가 다르다.

판정하지 않고 보고하는 조건 (하나라도 걸리면 종료 코드 2 "판정 불가"). 비율 임계는 합친 값이 아니라 **실행 (tag) 마다** 건다.
① 행: 행 수 ≠ 과제 수 × 반복 · 실패 파일에 행이 있음 · (과제, 반복) 중복 · 입력에 없는 과제 · 반복보다 행이 많은 과제
② 무효: 무효율 2% 초과 (같은 실행기의 과거 측정 다섯 번은 0 ~ 0.5%) · 유효 행이 없는 과제 5% 초과
③ 실행 로그: 마지막 `eval rc` 가 0 이 아님 · `MEM_STOP` · `ABORT` · `fleet at end` 가 8/8 이 아님 · `DONE` 줄 없음
④ 조건: 기대 조건 (EXPECT) 과 다름 · 실행끼리 실행 조건 (armed 줄 · 설정 · 적용된 Gym 패치 목록) 이 다름 · 설정의 입력 경로가 인자와 다름 · 반복 수가 인자와 다름 ·
   행의 실행 설정 (에이전트 코드 커밋 · 프롬프트 틀 · 시간 한도 · 메모리 감시 · 추론 인자 등 SIG_KEYS) 이 한 실행 안에서 둘 이상이거나 실행끼리 다름 ·
   실행 환경 기록 (`runs/sv1_run.sh` · 대조 실행은 `runs/sv1_ctrl.sh` 가 실행의 앞뒤에 쓴다 — 항목은 `tools/sv1_snapshot.py`) 이 없음 · 끝 기록이 없음 · 앞뒤가 다름 (실행 도중 코드 ·
   이미지 · 환경이 바뀜) · 에이전트 실행끼리 다름 · 대조 실행끼리 다름 · 에이전트 실행과 대조 실행의 채점 환경 (`GRADE_KEYS`) 이 다름 · SIF 파일의 크기 · 수정 시각이 실행끼리 다름 ·
   SIF 가 없는 과제 · 기대 (EXPECT_SNAP) 와 다름
⑤ 행이 말하는 서버 설정: 턴 한도 · 시간 한도 · 메모리 상한이 기대와 다름 · 메모리 감시가 꺼져 있음 · 에이전트 틀 · 프롬프트 틀이 기대와 다름 · 정답 패치 모드가 켜진 행 ·
   서버 로그에 메모리 감시가 도중에 꺼졌다는 줄 (`monitoring disabled`) · 서버 로그를 읽지 못함
⑥ 이미지: 행의 컨테이너 파일 이름이 `swebench_sweb.eval.x86_64.<과제 ID, __ → _1776_>.sif` 가 아님 (Gym 의 부분 일치 검색이 다른 이미지를 집은 경우)
⑦ 체크포인트: 두 모델이 같음 · 합친 실행끼리 다름 · --aa (--bb) 가 --a (--b) 로 합친 서로 다른 두 실행이 아님
⑧ 엔진: `analyze_swe_cache_run.py` 종료 코드 2 (정지 · 느린 엔진 · 재기동 · 캐시 깨짐) 또는 분석 실패. 3 (판정하지 못함) 은 적기만 한다.
   이 분석기에는 알려진 오탐 둘이 있다 (KNOWN_ISSUES 12-01 — 과거 건강한 실행 넷 중 둘) — 걸리면 GATES "SV1" 에 미리 적은 반증 조건을 확인하고 `--engine-ok <tag>` 로 해제한다.
   해제는 기계적 선행 조건 (`engine_release`) 을 채울 때만 된다 — 그 판정은 종료 코드 3 이고, 꼬리가 "엔진 분석 수동 해제" 뿐인 판정은 근거를 붙여 결정에 쓴다 (GATES 에 미리 적음).
   선행 조건의 "간격" 은 누계가 늘었는가가 아니라 속도로 본다 (검토 4 차 H3): 그 간격의 생성 속도가 그 엔진의 평소 속도 (양 끝이 바쁜 120 초 이하 구간의 중앙값) × 0.25 × min(1, 그 간격의 부하 / 평소 부하) 이상이어야 한다.
⑨ 속도 한계: 에이전트 시간 초과가 유효 행의 5% 초과. 캐시를 켠 과거 측정 넷은 0 ~ 1.8% 이고 캐시를 끈 측정 하나는 40% 였다 (그 둘은 캐시 말고도 조건이 달랐다) —
   5% 는 그 사이에 둔 임의 상수다. 넘으면 능력이 아니라 처리 속도를 잰 것으로 보고 판정하지 않는다.
⑩ 채점 상태: resolved 와 reward 가 어긋나는 행 · 채점이 끝나지 않았는데 resolved 인 행 · 채점된 행인데 채점 보고서 (`report.json`) 가 없거나 보고서의 resolved 가 행과 다름 ·
   보고서의 시험 결과 (`tests_status`) 가 없음 · FAIL_TO_PASS · PASS_TO_PASS 시험 수가 입력 (`instance_dict`) 과 다름 · 시험 결과로 다시 계산한 resolved (패치 적용 + 두 목록에 실패 0) 가
   보고서와 다름 (실제 Verified 채점 170 행에서 셋 다 0 건) · 재채점 (--regrade) 이 원래 채점과 다른 행 + 재채점이 끝나지 않은 행이 실행마다 max(2, 0.5% × 패치가 있는 행) 초과
   (같은 패치를 두 번 채점한 실측은 0/761 — 그 안의 행은 "재채점이 뒤집은 행" 으로 표지 있는 의심 행이 된다. 원래 채점이 끝나지 않은 행은 견줄 결과가 없어 세지 않는다 — ⑬ 의 몫) ·
   재채점 결과가 없는 행 · 재채점한 패치가 그 실행의 패치와 다름 · 같은 재채점 실행을 두 실행에 줌. 대조 실행 (정답 패치 · 음성 · 재채점) 의 보고서도 같이 본다.
⑪ 정답 패치 검증 (--golden) · 음성 대조 (--noop): 검증 행이 정답 패치 모드가 아님 · 전 과제를 덮지 않음 · 채점이 끝나지 않은 과제가 1% 초과 (그 안이면 목록으로 내고 보조 값에서 뺀다) ·
   음성 대조 행에 표지 패치가 없음 (정답 패치 실행을 잘못 준 경우) · 아무것도 고치지 않았는데 통과한 과제가 1% 초과. 정답 패치가 실패한 과제와 음성 대조에서 통과한 과제는 목록으로 내고
   머리 숫자에서 빼지 않는다 (표준 분모 유지). 그 과제를 뺀 값은 보조로 낸다.
⑫ 측정 안정성 (--aa · --bb): 같은 체크포인트 두 실행의 차이의 99.5% 구간 (`CAP_Q` — 검토 5 차 N2: 95% 구간이면 건강한 묶음의 10 ~ 14% 가 여기서 걸린다. 한 실행에만 난 고장의 주 검출은
   아래 지표 검정이고 이 구간은 지표를 남기지 않는 고장의 뒷받침이다) 이 0 을 뺌 · 두 실행의 건강 지표 비율이 다름 (⑮ 의 열 지표에 편집했는데 빈 패치 · 표지 없는 빈 패치 ·
   의심 행 합계를 더한 열셋, 지표마다 Fisher p < 0.002). 한 실행에만 난 표지 없는 고장 (패치가 조용히 빈다) 은 여기서 걸린다 — 같은 모델이면 빈 패치 비율이 같아야 한다.
⑬ 채점 미완료: 패치를 냈는데 채점이 끝나지 않은 행이 1% 초과 (과거 측정 다섯 번은 0 ~ 0.5%)
⑭ 실행 건강: 결과가 돌아온 도구 호출이 하나도 없는 행이 1% 초과 (과거 0 ~ 0.2%) · 채점 보고서에서 패치 적용이 실패한 행이 채점된 행의 0.5% 초과 (과거 실행의 0/1,599 는 측정값이 아니다 — 그 실행들의 SWE-rebench 처리기는 `git apply … || true` 뒤
   `patch_successfully_applied: True` 를 고정으로 쓴다. Verified 의 값은 미측정이다 — 검토 4 차 H6) · 편집했는데 빈 패치가 5% 초과
   (편집에 성공했고 마지막 편집 뒤에 되돌림이 없는데 패치가 빈 행 — 검토 5 차 N1 로 "어디서든 한 번 되돌렸으면 뺀다" 를 "마지막 편집 뒤의 되돌림만 뺀다" 로 좁혔다).
   아래 넷은 고정 비율이 아니라 행 수의 상한으로 본다 (검토 4 차 H4): 참 비율이 과거 건강한 실행의 최댓값 `P0` 일 때 그 수를 넘을 확률이 0.5% 이하인 가장 작은 수 (`binom_cap`).
   `agent_error_kind` 가 other 인 행 (P0 3.2%) · OpenHands 가 건너뛰었거나 궤적 출력이 없는 행 (H1 — `trajectories/<과제>/output.jsonl` 의 `test_result.skipped`, 오류 표지 없이 빈 패치로 남는다. P0 1.8%) ·
   에이전트의 마지막 git 관찰 (`git status` · `git diff`) 에는 고친 것이 보였고 그 뒤에 작업 트리를 바꿀 사건이 없는데 패치가 빈 행 (H2 — 패치 추출이 조용히 빈 경우의 증인. P0 0.54%) ·
   편집 감지가 못 본 CodeAct 패치 행 (H5 — 편집했는데 빈 패치 지표를 믿을 수 있는가. P0 1.2%). 셋째의 증인은 패치 행의 39 ~ 62% 에만 있다 — 실행마다 그 비율과 검출 한계
   (증인 행이 90% 확률로 상한을 넘는 손실 행 수) 를 적고, 증인이 하나도 없는 실행은 "SV1 판정 아님" 꼬리가 붙는다. 표지 없는 빈 패치의 수가 과거 범위 (P0 18.1%) 밖이어도 꼬리가 붙는다.
⑱ OpenHands 가 뽑은 패치 (`git_patch`) 와 Gym 행의 패치 (`model_patch`) 가 다른 행이 하나라도 있음 — 과거 건강한 실행 넷에서 대조가 된 1,796 행 (궤적 출력에 `git_patch` 가 있는 행) 과 가짜 모델 대조 16 행에서 0 건. Gym 쪽에서 패치가 사라지는 고장은 여기서 걸린다.
⑮ 실행 간 비율 차이: 무효 · 채점 미완료 · 도구 호출 없음 · other · 시간 초과 · 인프라 오류 문구 · 패치 적용 실패 · 표지 있는 의심 행 합계의 비율이 B 와 A 사이에서 다름
   (지표마다 Fisher 정확 검정 p < 0.002 — 아래의 건너뜀 · git 증인 빈 패치까지 열을 합쳐 0.020 이하). 한쪽 모델의 실행에만 난 고장은 절대 임계 아래여도 여기서 걸리고, 종류마다는 임계 아래인 고장의 합계도 걸린다 (검토 3 차 R2).
   건너뜀 · git 증인 빈 패치도 이 검정에 든다. 빈 패치 계열 (표지 없는 빈 패치 · 편집했는데 빈 패치 · 의심 행 합계) 은 모델이 다르면 행동의 차이일 수 있어 적기만 한다 —
   표지 없는 빈 패치의 수 차이는 ⑯ ⓔ 의 최악 가정이, 편집했는데 빈 패치 행은 ⑯ ⓐ ~ ⓓ 가 행마다 본다 (검토 5 차 N1). 한도에 걸린 행 (턴 · 문맥) 의 비율도 적기만 한다.
⑰ 실행의 식별자: 한 실행 안에서 `agent_run_id` · `persistent_dir` 가 겹치거나 없음 · 실행끼리 (에이전트 · 대조 · 재채점) 겹침 — 한 실행의 산출물을 다른 실행이 읽었거나 덮어썼다.

판정을 "보류" 로 내리는 조건 (판정 불가가 아니라 판정이다 — 종료 코드 4)
⑯ 민감도 비교: 판정의 종류 (B 가 높다 · B 가 낮다 · 구분 안 됨) 가 아래 다섯 비교에서 모두 주 비교와 같아야 한다 (검토 4 차 H2 — 거짓 "구분됨" 만이 아니라 가려진 차이도 본다).
   하나라도 다르면 "보류" 로 내고 달라진 비교의 값을 적는다. 차이가 있다고도 없다고도 쓰지 않는다.
   ⓐ ⓑ 표지 있는 의심 행 (`marked` — 무효 · other · 메모리 · 시간 초과 · 도구 호출 없음 · 인프라 문구 · 적용 실패 · 건너뜀 · 궤적 없음 · git 증인 빈 패치 · 재채점이 뒤집은 행) 과
      편집했는데 빈 패치 행 (`lost_edit` — 검토 5 차 N1: ⓔ 는 수의 차이만 보아, 한쪽의 조용한 손실이 상대편의 행동 빈 패치와 같은 수면 상쇄된다) 을 그 과제의
      상대편 해결률로 바꾼 값 — B 쪽을 바꾼 것과 A 쪽을 바꾼 것. ⓒ ⓓ 같은 행을 빼고 남은 행으로 낸 과제별 해결률 — B 쪽, A 쪽 (남는 행이 없는 과제는 짝에서 빠진다).
   ⓔ 표지 없는 빈 패치 (`empty_clean`) 의 비율이 더 높은 쪽의 초과분이 전부 "풀었을 행의 패치가 조용히 빈 것" 이라는 최악의 가정 — 주 비교의 구간을 그 비율 차이만큼 옮긴다.
      빈 패치는 대부분 모델의 행동이라 행마다 바꿔 넣으면 바꾼 쪽이 늘 올라간다 (참고 값으로만 낸다). 그래서 수의 차이만 쓴다 — 두 모델에 같은 비율로 난 것은 차이를 만들지 않는다.
   모델의 행동으로 생긴 의심 행 · 빈 패치가 실제 차이의 일부일 때도 보류가 된다. 보류의 이유가 ⓔ 뿐이면 판정 줄에 그렇게 적는다.
   늘 보수적인 것은 아니다 (검토 5 차 N1): ⓔ 는 빈 패치 수의 순 차이만 보므로 한쪽의 조용한 손실이 상대편의 행동 빈 패치와 같은 수면 0 이 된다. 그 손실 행에 편집 흔적이 남으면
   ⓐ ~ ⓓ 가 행마다 본다 (과거 건강한 실행 넷에서 풀어낸 행의 대부분 — 비율은 GATES "SV1"). 편집 흔적도 git 증인도 남기지 않고 상쇄된 손실은 이 도구가 못 본다.
   다시 재기 (검토 5 차 N3 — GATES "SV1" 에 미리 적음): 보류나 ⑫ 로 판정을 못 받았을 때 다시 재는 것은 사용자의 결정이고, 다시 잴 때는 네 실행 (A 두 번 · B 두 번) 을 전부
   같은 조건으로 한 번만 다시 잰다. 새 묶음의 결과가 최종이다 — 앞 묶음과 섞거나 둘 중 고르지 않고, 두 번째 재측정은 없다 (그래도 판정이 안 나오면 값과 한계만 보고한다).
   남는 한계: 두 모델에 같은 수로 난 조용한 패치 손실 가운데 편집 흔적이 없는 것 · 증인도 수의 차이도 남기지 않는 손실 (실행당 검출 한계 아래) 은 이 도구가 못 본다.
스모크 (smoke) 는 ① ~ ⑥ · ⑧ · ⑩ · ⑬ · ⑭ · ⑰ 에 더해: 무효 행 0 · 모든 행에 결과가 돌아온 도구 호출 1 개 이상 · 패치를 낸 행이 1 개 이상이고 그 행이 전부 채점됨 ·
채점 보고서에서 패치가 적용된 행이 1 개 이상이고 적용이 실패한 행 0 · `/testbed` 를 고치고 패치가 빈 행 0 · 편집했는데 빈 패치가 1 개 이하 · 끝의 잔재 (컨테이너 · Gym 서버) 0.
스모크의 해결 수는 적기만 한다 (0 이어도 통과).
가짜 모델 대조 (stub) 는 `cmd_stub` 의 머리말 — 에이전트 경로의 양성 대조 (정답 패치를 적용하면 정답 패치 검증과 같은 채점이 나오는가) 와 메모리 상한 대조다.

이 도구가 보지 않는 것: 모델 서버가 낸 토큰의 정확성 (서빙 게이트의 몫) · 채점기 자체 (정답 패치 검증과 음성 대조의 몫) · 과제 난이도의 대표성 ·
채점 보고서를 에이전트가 바꿔 쓴 경우 (재채점의 몫) · 실행 도중 바뀌었다가 끝나기 전에 되돌아온 코드 (앞뒤 기록만 대조한다) · 실행 환경 기록이 덮지 않는 것
(컨테이너 안에서 내려받는 패키지 · 노드의 부하 · 커널) · 인프라 고장이 풀어낸 행이나 "패치를 냈고 채점도 됐는데 틀린 행" 으로 나타나는 경우 (예: 도구가 조용히 틀린 결과를 준다 —
가짜 모델 대조와 정답 패치 검증의 몫) · A 의 두 실행과 B 의 두 실행에 똑같이 난 표지 없는 고장 (⑫ 가 못 본다 — 양쪽 모델에 같은 비율이면 차이를 만들지 않고, 한쪽 모델에만 나면
⑭ 의 git 증인 · ⑱ · ⑯ ⓔ 가 본다. 증인이 없는 행만 골라 나고 빈 패치 수의 차이도 구간의 여유보다 작은 손실은 못 본다) · 순서 효과 (같은 날 네 실행의 순서 — 실행별 해결률을 잰 순서대로 적기만 한다) ·
엔진 로그로만 보이는 것 (⑧ 해제의 사람 확인 몫).
"""
import argparse
import collections
import glob
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys

NRL = os.environ.get("NRL_ROOT", "/home/work/vidsearch/tools/nemo_rl")
ANALYZER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze_swe_cache_run.py")
EXPECT = {  # 실행기 armed 줄 · overrides.yaml · 행의 instance_config 가 이 값이어야 한다 (RL_PLAN 결정 122 에서 정한 SV1 조건)
    "turns": "200", "agent_timeout": "1800", "mem_mb": "32768", "maxlen": "131072", "conc": "128",
    "prefix_cache": "1", "prompt_mix": "codeact", "model_cfg": "alpha_vllm_model_swe_8k_direct.yaml",
    "agent_cls": "CodeActAgent", "agent_ref": "swe_agents_val", "image": "swebench_sweb.eval.x86_64.",
    "prompt_tpl": "prompts/openhands/system_prompt.j2", "tests_status": "required",
}
GRADE_NODE = "main1:local"   # 채점 컨테이너가 뜨는 곳 (`grade:node` = 호스트 이름:RAY_HEAD) — 에이전트 실행 · 대조 실행 모두 main1 의 로컬 Ray (검토 3 차 R6)
EXPECT_SNAP = {"MEM_STOP_GIB": "1400", "RAY_HEAD": "local", "EVAL_NODE": "main1", "GPU_SCOPE": "node", "HARNESS_UNPATCHED_OK": "0", "DRY": "0", "STUB": "0"}   # 실행 환경 기록 (`runs/sv1_run.sh`) 이 이 값이어야 한다
LIM = {"invalid": 0.02, "ungraded": 0.01, "zero_exec": 0.01, "other": 0.03, "timeout": 0.05, "novalid": 0.05, "noop_pass": 0.01,
       "apply_fail": 0.005, "lost_edit": 0.05, "ctrl_ungraded": 0.01, "regrade_flip": 0.005}
# 실행별 상한 (⑭) 가운데 건강한 실행에서도 0 이 아닌 지표는 고정 비율이 아니라 이항 분위수로 건다 (검토 4 차 H4 — 고정 3% 는 과거 비율 2.5% 에 너무 가까워 건강한 실행의 5 ~ 19% 가 걸렸다):
# 참 비율이 P0 (과거 건강한 실행 넷의 실행 단위 최댓값 — 섞인 틀 전체와 CodeAct 부분 가운데 큰 쪽. 출처는 GATES "SV1" 의 임계 표) 인 건강한 실행이 넘을 확률이 CAP_Q 이하인 가장 작은 행 수
CAP_Q = 0.005
P0 = {"other": 0.032, "skip": 0.018, "seen_lost": 0.0054, "edit_miss": 0.012, "empty_clean": 0.181}
REGRADE_FLIP_MIN = 2    # ⑩ 재채점이 원래 채점과 달라도 되는 행 수의 바닥 — 실행마다 max(2, 올림(0.5% × 패치가 있는 행)). 같은 패치를 두 번 채점한 실측은 0/761 (95% 상한 0.39%)
P_DIFF = 0.002          # ⑮ ⑫ 지표 하나의 Fisher 정확 검정 유의수준 (⑮ 지표 열 → 합쳐 0.020 이하 · ⑫ 는 열셋 → 실행 쌍마다 0.026 이하)
# 도구 출력에 든 인프라 오류 문구 (디스크 · 파일 시스템 · 파일 핸들). 과거 측정 다섯 번에서 이 문구가 든 행은 0.2 ~ 1.4% (대부분 모델이 돌린 시험의 `Too many open files`)
# 검토 3 차 R1 로 런타임 오류 문구 (에이전트 런타임이 명령 결과를 돌려주지 못함 · 프로세스를 못 띄움) 를 더하고 출력의 꼬리 6,000 자도 본다. 바닥은 GATES "SV1" 의 임계 출처 줄.
INFRA_PAT = re.compile(r"No space left on device|Read-only file system|Input/output error|Transport endpoint is not connected|Stale file handle|Cannot allocate memory|Too many open files|Disk quota exceeded"
                       r"|AgentRuntime\w*Error|Runtime failed to return|fork: retry|Cannot fork|fork: Resource temporarily unavailable", re.I)
# 패치가 조용히 비는 고장의 표지 (검토 3 차 R1): 편집에 성공했고 되돌리지 않았는데 뽑힌 패치가 빈 행. Verified 는 `/workspace/<repo>` (`/testbed` 의 하드링크 사본) 에서 패치를 뽑는다.
OK_EDIT = re.compile(r"has been edited\.|The file .* has been edited|Edited file", re.I)     # 편집 도구 (str_replace · insert) 의 성공 관찰
OK_CREATE = re.compile(r"File created successfully|has been created", re.I)                 # 편집 도구 (create) 의 성공 관찰 — 뒤에 그 파일을 지우는 명령이 있으면 세지 않는다
BASH_EDIT = re.compile(r"\bsed\s+(-[\w-]+\s+)*-i|\bgit\s+apply\b|\bpatch\s+-p|\bperl\s+(-\w+\s+)*-p?i", re.I)   # 있는 파일을 제자리에서 고치는 셸 명령 (새 파일을 만드는 리다이렉트는 뺀다 — 대부분 시험 스크립트다)
UNDO = re.compile(r"git\s+(checkout|restore|stash|reset\s+--hard|clean)\b", re.I)          # 고친 것을 되돌리는 명령
EDIT_TOOLS = ("str_replace_editor", "edit", "str_replace_based_edit_tool"); BASH_TOOLS = ("execute_bash", "shell_command", "bash")
# git 증인 (검토 4 차 H2) — 에이전트 자신의 마지막 `git status` · `git diff` 관찰에 고친 것이 보였고 그 뒤로 작업 트리를 바꿀 수 있는 명령이 없었는데 패치가 빈 행을 찾는다.
# 패치 추출이 조용히 빈 고장을 행의 대화만으로 볼 수 있는 유일한 직접 증거다 (과거 건강한 실행 넷: 빈 패치 행에서 3/1,797 · 패치를 낸 행의 44 ~ 60% 에 이 증인이 있다)
GIT_OBS = re.compile(r"\bgit\s+(--no-pager\s+)?(status|diff)\b")
GIT_DIRTY = re.compile(r"^diff --git |Changes not staged for commit|Changes to be committed|Untracked files:|^\s?[MADRC?]{1,2} +\S|\|\s+\d+ [+-]+|\d+ files? changed", re.M)
GIT_CLEAN = re.compile(r"working tree clean|nothing to commit")
GIT_LATER = re.compile(r"\bgit\s+(checkout|restore|stash|reset|clean|rm|mv|apply|revert|cherry-pick|commit|switch|merge|rebase|pull)\b|(^|[;&|]\s*|\n\s*)(rm|mv|cp)\s|\bsed\s+(-[\w-]+\s+)*-i|\bpatch\s|\bperl\s+(-\w+\s+)*-p?i", re.I)
PY_WRITE = re.compile(r"open\([^)]*,\s*['\"][wa]\+?b?['\"]|\.write_text\(|\.write_bytes\(|\bfs\.writeFileSync\(|\bFile\.write\(")
REDIR = re.compile(r"(?<![0-9&>])>>?\s*(['\"]?)([~\w./${}-][\w./~${}@+-]*)\1"); TEE = re.compile(r"\btee\s+(?:-a\s+)?(['\"]?)([~\w./${}-][\w./~${}@+-]*)\1")
SCRATCH = re.compile(r"^(/dev/|/tmp/|/var/tmp/|/proc/|&)")
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?^\s*\2\s*$", re.S | re.M); QUOTED = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"", re.S)
# ⑧ 엔진 분석기의 알려진 오탐 문구 둘 (KNOWN_ISSUES 12-01) — `--engine-ok` 가 풀 수 있는 것은 문제 줄이 전부 이 둘일 때뿐이다
ENG_FP = (("gap", re.compile(r"^(\d+): 정지 의심 (\d+(?:\.\d+)?)s$")), ("flat", re.compile(r"^(\d+): 정지 의심 — 만부하 구간에서 누계가 (\d+(?:\.\d+)?)s 동안 그대로다")))
NOOP_MARK = "zz_alpha_noop_marker.txt"   # `make_noop_input.py` 가 넣는 아무것도 고치지 않는 패치의 파일 이름
NOOP_MARKS = (NOOP_MARK, "sv1_negative_control.txt")   # 둘째는 12-16 첫 음성 대조 (`golden_verified_negctl1`) 가 쓴 이름
SIG_KEYS = ("agent_framework", "agent_framework_commit", "agent_config", "agent_tools_file", "agent_max_turns", "swebench_agent_timeout", "swebench_tests_timeout",
            "command_exec_timeout", "apptainer_memory_limit_mb", "memory_watchdog_enabled", "memory_watchdog_poll_interval_s", "resolved_agent_cls",
            "resolved_system_prompt_template", "resolved_user_prompt_template", "resolved_camel_case_tool_names", "resolved_diversify_tool_names", "inference_params",
            "container_formatter", "skip_verification", "token_id_capture", "opencode_subagents_enabled", "opencode_patch_mode", "model_server_name")
SNAP_SKIP = ("tag", "time", "ck", "repo_head", "pai_head", "phase", "sif", "note:harness_residue")   # 실행끼리 달라도 되는 항목 (리포 HEAD 는 문서 커밋으로 바뀐다 — 코드는 파일 해시 · 변경 해시로 대조한다. sif 는 파일 단위로 따로 본다)
SNAP_SKIP_CTRL = SNAP_SKIP + ("CONC", "input_sha256")          # 대조 실행 (정답 패치 · 음성 · 재채점) 은 묶음마다 입력과 동시 수가 다르다
SNAP_SKIP_PHASE = ("time", "phase", "repo_head", "pai_head", "note:harness_residue")    # 한 실행의 앞 기록과 뒤 기록 사이에 달라도 되는 항목 (HEAD 는 실행 도중의 문서 커밋으로 바뀐다 — 코드는 파일 해시 · 변경 해시가 본다)
GRADE_KEYS = ("grade:GYM", "grade:gym_head", "grade:gym_dirty_sha", "grade:swe_agents_sha", "grade:harness_head", "grade:harness_dirty_sha", "grade:code:gym_patches",
              "grade:code:tools/apply_gym_patches.sh", "grade:venv:swe_agents", "grade:venv:harness_python", "grade:venv:harness", "grade:apptainer", "grade:node")   # 에이전트 실행과 대조 실행이 같아야 하는 채점 환경
TPL_KEYS = ("resolved_agent_cls", "resolved_system_prompt_template", "resolved_user_prompt_template")
HEALTH = (("invalid", "무효", "exp"), ("ungraded", "채점 미완료", "exp"), ("zero_exec", "도구 호출 없음", "exp"), ("other", "other", "exp"), ("timeout", "시간 초과", "nvalid"),
          ("infra", "인프라 오류 문구", "exp"), ("apply_fail", "패치 적용 실패", "ngraded"), ("skip", "건너뜀 · 궤적 출력 없음", "exp"), ("seen_lost", "git 에는 보였는데 빈 패치", "exp"),
          ("marked", "표지 있는 의심 행 합계", "exp"))
# 같은 체크포인트의 두 실행 (⑫) 에만 더 보는 것 — 빈 패치로 끝내는 비율은 건강한 실행에서도 모델마다 다르다 (과거 실행: 표지 없는 빈 패치 5.0 ~ 11.3% · 편집했는데 빈 패치 0.5 ~ 2.1%).
# 모델이 다른 ⑮ 에서는 적기만 하고, 그 행들이 차이를 만드는지는 ⑯ 이 본다
HEALTH_SAME = HEALTH + (("lost_edit", "편집했는데 빈 패치", "exp"), ("empty_clean", "표지 없는 빈 패치", "exp"), ("suspect", "의심 행 합계", "exp"))
INFRA_T = (("t_create", "컨테이너 생성"), ("t_connect", "런타임 연결"), ("t_init", "런타임 초기화"), ("t_gspin", "에이전트 컨테이너 기동"), ("t_espin", "채점 컨테이너 기동"), ("t_cmd", "호출당 명령 시간"))
IDS = {}           # 실행 (tag) → (agent_run_id 집합, persistent_dir 집합). ⑰ 실행끼리 겹치는지 본다. main() 이 비운다
SELFTEST = False   # selftest 에서만 참 — 합성 디렉토리의 SELFTEST_ENGINE_RC 를 엔진 분석 결과로 쓴다


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def mcnemar_p(n01, n10):
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def fisher_p(a, n1, b, n2):
    """2×2 표 (a/n1 대 b/n2) 의 양측 Fisher 정확 검정 — 관측한 표보다 확률이 크지 않은 표의 확률 합."""
    K = a + b; N = n1 + n2
    if N == 0 or K == 0 or K == N or n1 == 0 or n2 == 0:
        return 1.0
    tot = math.comb(N, K); pm = lambda x: math.comb(n1, x) * math.comb(n2, K - x) / tot
    p0 = pm(a)
    return min(1.0, sum(p for p in (pm(x) for x in range(max(0, K - n2), min(K, n1) + 1)) if p <= p0 * (1 + 1e-9)))


def boot(d, alpha=0.05):
    """짝 차이의 평균과 부트스트랩 구간 (과제 단위 · 10,000 번 · 시드 고정). alpha = 0.05 → 95% 구간 (주 비교 · ⑯), CAP_Q → 99.5% 구간 (⑫)."""
    rng = random.Random(0); m = sum(d) / len(d)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(10000)); k = int(round(10000 * alpha / 2))
    return m, bs[k], bs[9999 - k]


def read_tasks(path):
    tasks = [json.loads(l)["responses_create_params"]["metadata"]["instance_id"] for l in open(path)]
    assert len(set(tasks)) == len(tasks), "입력에 같은 과제가 두 번 있다"
    return tasks


def read_expected(path):
    """입력 행의 `instance_dict` 가 말하는 시험 수 — {과제: (FAIL_TO_PASS 수, PASS_TO_PASS 수)}. 목록이 없는 입력이면 빈 dict."""
    out = {}
    for line in open(path):
        m = json.loads(line)["responses_create_params"]["metadata"]; d = m.get("instance_dict")
        try:
            d = json.loads(d) if isinstance(d, str) else d
            f2p = d["FAIL_TO_PASS"]; p2p = d["PASS_TO_PASS"]
            out[m["instance_id"]] = (len(json.loads(f2p) if isinstance(f2p, str) else f2p), len(json.loads(p2p) if isinstance(p2p, str) else p2p))
        except (TypeError, KeyError, ValueError):
            continue
    return out


def binom_cap(n, p0, q=CAP_Q):
    """실행별 상한 — 참 비율이 p0 인 건강한 실행 (행 n 개) 이 넘을 확률이 q 이하인 가장 작은 행 수."""
    acc = 0.0
    for c in range(n + 1):
        acc += math.comb(n, c) * p0 ** c * (1 - p0) ** (n - c)
        if 1 - acc <= q:
            return c
    return n


def read_traj(pdir, iid):
    """OpenHands 가 과제마다 남기는 결과 (`<persistent_dir>/trajectories/<과제>/output.jsonl` 의 첫 줄) 에서 건너뜀 표지와 뽑은 패치를 읽는다. 읽지 못하면 None.
    OpenHands 는 런타임 오류로 과제를 다시 시도할 때 앞 시도의 모델 기록이 남아 있으면 그 과제를 건너뛰고 빈 패치를 낸다 (`skipped: True` · `error: None`) —
    Gym 행에는 오류 종류 없는 빈 패치로만 남는다 (검토 4 차 H1)."""
    try:
        with open(os.path.join(str(pdir), "trajectories", iid, "output.jsonl")) as h:
            j = json.loads(h.readline())
    except (OSError, ValueError):
        return None
    tr = j.get("test_result") if isinstance(j, dict) else None
    if not isinstance(tr, dict):
        return None
    return dict(skipped=tr.get("skipped") is True, git_patch=tr.get("git_patch"))


def git_witness(out):
    """'dirty' | 'clean' | 'none' — 에이전트 자신의 마지막 `git status` · `git diff` 관찰. 그 뒤에 작업 트리를 바꿀 수 있는 사건 (편집 도구 · 되돌림 · 파일 쓰기 · 지움) 이 있으면
    증언이 낡은 것이라 'none' 이다. here-doc 본문과 따옴표 안의 글은 셸 문법으로 읽지 않는다."""
    outs = {o.get("call_id"): str(o.get("output")) for o in out if o.get("type") == "function_call_output"}; state = "none"
    for o in out:
        if o.get("type") != "function_call" or o.get("call_id") not in outs: continue
        try: fa = json.loads(o.get("arguments") or "{}")
        except (TypeError, ValueError): fa = {}
        fa = fa if isinstance(fa, dict) else {}; nm = o.get("name"); cmd = str(fa.get("command", "")); ob = outs[o.get("call_id")]
        if nm in BASH_TOOLS:
            sk = QUOTED.sub("''", HEREDOC.sub(lambda m: m.group(0).split("\n", 1)[0] + "\n", cmd))
            if GIT_LATER.search(sk) or PY_WRITE.search(cmd) or any(not SCRATCH.match(m.group(2)) and not m.group(2).isdigit() for rx in (REDIR, TEE) for m in rx.finditer(sk)):
                state = "none"
            if GIT_OBS.search(sk) and "NOT executed" not in ob[:300] and not re.search(r"fatal:|not a git repository", ob[:400]):
                body = ob[:4000]
                if GIT_DIRTY.search(body): state = "dirty"
                elif GIT_CLEAN.search(body) or re.match(r"\s*(\[The command completed with exit code 0|$)", body): state = "clean"
        elif nm in EDIT_TOOLS and cmd != "view":
            state = "none"
        elif nm not in ("finish", "think", "str_replace_editor", "edit", "str_replace_based_edit_tool"):
            state = "none"     # 모르는 도구 — 작업 트리를 바꿨을 수 있다
    return state


def marked_core(x):
    """표지 있는 의심 행 (⑮ ⑫ 의 건강 지표 "표지 있는 의심 행 합계" 가 세는 것) — 풀지 못한 행 가운데 고장 때문일 수 있는 것 (무효 · other · 메모리 초과 · 시간 초과 · 도구 호출 없음 · 도구 출력의 인프라 오류 문구 ·
    채점 보고서의 패치 적용 실패), 그리고 재채점이 원래 채점과 달랐던 행 (풀었든 아니든 — 어느 쪽이 맞는지 모른다).
    모델의 행동일 수도 있다 (긴 명령 · 메모리를 잡는 명령). 풀어낸 행은 채점이 확인한 것이라 의심 행이 아니다 (재채점이 뒤집은 행만 예외)."""
    if x.get("unstable"):
        return True
    return not x["res"] and ((not x["valid"]) or x["kind"] in ("other", "oom") or x["timeout"] or x["oom"] or (x["model"] and x["executed"] == 0) or x["infra"]
                             or x.get("applied") is False or x.get("skipped") or x.get("notraj") or x.get("seen_lost"))


def marked(x):
    """민감도 비교 ⑯ ⓐ ~ ⓓ 가 바꾸거나 빼는 행 = 표지 있는 의심 행 + 편집했는데 빈 패치 행 (`lost_edit` — 검토 5 차 N1).
    편집에 성공했고 마지막 편집 뒤에 되돌리지 않았는데 패치가 빈 행은 "풀었을 행의 패치가 조용히 빈 것" 의 흔적일 수 있다. ⓔ 는 빈 패치의 수 차이만 보므로
    상대편 모델의 행동 빈 패치와 수가 같으면 상쇄된다 — 그래서 이 행들은 행마다 상대편 해결률로 바꿔 본다. 건강 지표의 합계 (⑮ ⑫) 에는 넣지 않는다 (모델마다 다른 행동일 수 있다)."""
    return marked_core(x) or bool(x.get("lost_edit"))


def suspect(x):
    """인프라 의심 행 = 표지 있는 의심 행 + 빈 패치 행 (도구를 쓰고 오류 종류 · 시간 초과 없이 끝났는데 패치가 없다 · 편집에 성공하고 되돌리지 않았는데 패치가 없다 — 검토 3 차 R1).
    빈 패치는 대부분 모델의 행동이다 (과거 측정 5.0 ~ 11.3%) — 패치 추출이 조용히 빈 경우와 행만 보고는 가르지 못하므로 민감도 비교 ⑯ 에서 상대편 값으로 둔다."""
    return marked(x) or x["empty_clean"]   # lost_edit 는 empty_clean 의 부분집합이고 marked 에 들어 있다


def conditions(root, tag, agent_ref):
    d = f"{root}/{tag}"; log = open(f"{d}/run.log", errors="replace").read()
    armed = [l for l in log.splitlines() if "] armed: " in l]
    kv = dict(re.findall(r"(\w+)=(\S+)", armed[-1].split("armed: ", 1)[1])) if armed else {}
    y = open(f"{d}/overrides.yaml").read()
    blk = re.split(rf"(?m)^{re.escape(agent_ref)}:\s*$", y, maxsplit=1)
    blk = re.split(r"(?m)^\S", blk[1], maxsplit=1)[0] if len(blk) == 2 else ""
    g = lambda key: (re.search(rf"(?m)^\s*{key}:\s*(\S+)", blk) or [None, None])[1]
    cond = {k: kv.get(k) for k in ("node", "gym_dir", "ray", "model_cfg", "prefix_cache", "prompt_mix", "input", "repeats", "conc", "turns", "agent_timeout", "mem_mb", "maxlen", "gym")}
    cond.update({f"yaml.{k}": g(k) for k in ("agent_max_turns", "concurrency", "swebench_agent_timeout", "apptainer_memory_limit_mb", "agent_prompt_override_random", "dataset_path")})
    cond["gym_patches"] = ",".join(sorted({f"{os.path.basename(p)}@{where}" for p, where in re.findall(r"(?m)^APPLIED\s+(\S+)\s+\((\S+)\)", log)})) or None
    return cond, kv.get("ck"), log


def engine(root, tag):
    """⑧ — 엔진 분석기를 돌려 (종료 코드, 요약, 분석기 출력 전문) 을 돌려준다. 자가 시험은 합성 디렉토리의 SELFTEST_ENGINE_RC (숫자 또는 {"rc", "stdout"}) 를 쓴다."""
    f = f"{root}/{tag}/SELFTEST_ENGINE_RC"
    if SELFTEST and os.path.exists(f):
        txt = open(f).read().strip()
        if txt.startswith("{"):
            j = json.loads(txt); return j["rc"], "", j.get("stdout", "")
        return int(txt), "", ""
    pr = subprocess.run([sys.executable, "-I", ANALYZER, tag], capture_output=True, text=True, env=dict(os.environ, SWE_MEASURE_ROOT=root))
    warn = [l.strip()[:170] for l in pr.stdout.splitlines() if "⚠" in l or "정지" in l or "판정" in l or "문제:" in l][:6]
    return pr.returncode, " / ".join(warn) if pr.returncode in (0, 2, 3) else pr.stderr.strip()[-200:], pr.stdout


def engine_release(root, tag, stdout):
    """⑧ `--engine-ok` 의 기계적 선행 조건 (검토 3 차 R3). 못 채운 조건의 목록을 돌려준다 — 비어야 해제할 수 있다.
    ⓐ 분석기의 문제 줄이 전부 알려진 오탐 둘의 문구다 (fleet 정지 · 느린 엔진 · 재기동 · 수집 누락은 풀지 못한다)
    ⓑ 그 엔진의 지표 (`fleet_metrics.tsv`) 가 오탐의 기전과 맞는다 — 표본 누락 문구: 문구의 시간과 같은 120 초 초과 표본 간격이 있고, 누계가 줄지 않았고, 그 간격에 생성 누계가 늘었거나
       간격 끝에 실행 · 대기 요청이 0 이고, 요청이 남아 있었다면 간격 뒤로 누계가 는다. 만부하 문구: 누계가 300 초 넘게 그대로인 구간마다 그 엔진의 실행 · 대기 요청이 내내 0 이다 (빈 엔진)
    ⓒ 분석기가 문제 줄 때문에 건너뛴 캐시 적중률 판정을 여기서 한다 — 예측이 프롬프트 토큰의 0.8 ~ 1.02 를 덮고 H ≥ 0.92 · P_hi − 0.002 ≤ H ≤ P_hi + 0.005 (분석기와 같은 기준)
    엔진 로그로 보는 나머지 조건 (GATES "SV1" 의 해제 표 — 10 초 통계 줄 · 첫 요청 지연) 은 사람이 확인해 보고한다. 그래서 해제한 판정은 종료 코드 3 이다."""
    why = []; probs = [l.split("문제:", 1)[1].strip() for l in stdout.splitlines() if l.strip().startswith("문제:")]
    if not probs:
        return ["분석기 출력에 문제 줄이 없다 (종료 코드 2 가 적중률 판정 자체에서 왔다 — 해제 대상이 아니다)"]
    S = collections.defaultdict(lambda: collections.defaultdict(list))
    try:
        for line in open(f"{root}/{tag}/fleet_metrics.tsv"):
            c = line.rstrip("\n").split("\t")
            try: S[c[1]][c[2]].append((float(c[0]), float(c[3])))
            except (IndexError, ValueError): continue
    except OSError:
        return ["fleet_metrics.tsv 를 읽지 못했다"]
    for pb in probs:
        hit = [(k, r.match(pb)) for k, r in ENG_FP]; hit = [(k, m) for k, m in hit if m]
        if not hit:
            why.append(f"알려진 오탐 문구가 아니다: {pb[:90]}"); continue
        kind, m = hit[0]; port = m.group(1); n = float(m.group(2))
        gen = sorted(S[port].get("vllm:generation_tokens_total", [])); prm = dict(S[port].get("vllm:prompt_tokens_total", []))
        run = dict(S[port].get("vllm:num_requests_running", [])); wait = dict(S[port].get("vllm:num_requests_waiting", [])); load = lambda t: run.get(t, 0) + wait.get(t, 0)
        if len(gen) < 3 or any(b[1] < a[1] for a, b in zip(gen, gen[1:])):
            why.append(f"{port}: 지표 표본이 모자라거나 누계가 줄었다 (재기동)"); continue
        if kind == "gap":
            gaps = [(ta, tb, ga, gb) for (ta, ga), (tb, gb) in zip(gen, gen[1:]) if tb - ta > 120 and abs((tb - ta) - n) <= 2]
            rates = sorted((g2 - g1) / (t2 - t1) for (t1, g1), (t2, g2) in zip(gen, gen[1:]) if 0 < t2 - t1 <= 120 and load(t1) > 0 and load(t2) > 0); typical = rates[len(rates) // 2] if rates else 0.0
            loads = sorted(load(t) for t, _ in gen if load(t) > 0); tl = loads[len(loads) // 2] if loads else 0.0   # 요청이 있던 표본의 중앙 속도와 중앙 부하 (분석기의 "평소 속도" 와 같은 정의)
            if not gaps: why.append(f"{port}: {n:.0f} 초짜리 표본 간격이 지표에 없다 — 표본 누락이 아니라 요청이 있는데 누계가 그대로였던 구간이거나 수집이 뒤처진 것이다")
            for ta, tb, ga, gb in gaps:
                Lg = max(load(ta), load(tb)); need = 0.25 * typical * min(1.0, Lg / tl) if tl > 0 and typical > 0 else float("inf")
                if Lg > 0 and (gb - ga) / (tb - ta) < need:
                    why.append(f"{port}: 표본 간격 {tb - ta:.0f} 초의 생성 속도 {(gb - ga) / (tb - ta):.1f} tok/s 가 그때의 부하 (실행 + 대기 {Lg:.0f}) 에서 기대하는 속도의 1/4 ({need:.1f} tok/s) 에 못 미친다 — 표본 누락이 아니라 느려진 엔진이다")
                elif load(tb) > 0 and not any(g2 > gb for t2, g2 in gen if t2 > tb): why.append(f"{port}: 표본 간격 뒤로 생성 누계가 늘지 않았다 (요청은 남아 있다)")
        else:
            runs = []; cur = None
            for (ta, ga), (tb, gb) in zip(gen, gen[1:]):
                if gb == ga and prm.get(tb, 0) == prm.get(ta, 0): cur = [ta, tb] if cur is None else [cur[0], tb]
                else:
                    if cur: runs.append(cur)
                    cur = None
            if cur: runs.append(cur)
            runs = [r for r in runs if r[1] - r[0] > 300]
            if not runs: why.append(f"{port}: 누계가 300 초 넘게 그대로인 구간이 지표에 없다 (분석기 문구와 맞지 않는다)")
            for a_, b_ in runs:
                busy = [t for t, _ in gen if a_ <= t < b_ and load(t) > 0]
                if busy: why.append(f"{port}: 누계가 그대로인 구간 {b_ - a_:.0f} 초 안에 실행 · 대기 요청이 있는 표본 {len(busy)} 개 — 빈 엔진이 아니라 멈춘 엔진이다")
    mh = re.search(r"fleet 적중률 ([\d.]+|nan)", stdout); mp = re.search(r"프롬프트 토큰의 ([\d.]+|nan)% 를 덮는다\): P_lo ([\d.]+|nan) · P_hi ([\d.]+|nan)", stdout)
    if not mh or not mp: why.append("분석기 출력에서 적중률 · 예측 적중률을 읽지 못했다")
    else:
        H = float(mh.group(1)); cover = float(mp.group(1)) / 100; hi = float(mp.group(3))
        if not 0.8 <= cover <= 1.02: why.append(f"예측이 프롬프트 토큰의 {cover:.1%} 를 덮는다 (0.8 ~ 1.02 밖) — 캐시 적중률을 판정하지 못한다")
        elif not (H >= 0.92 and hi - 0.002 <= H <= hi + 0.005): why.append(f"캐시 적중률 판정이 통과가 아니다 (H {H:.4f} · P_hi {hi:.4f} — 통과는 H ≥ 0.92 · P_hi − 0.002 ≤ H ≤ P_hi + 0.005)")
    return why


def find_report(pdir, iid):
    """채점 컨테이너가 남긴 report.json 에서 이 과제의 항목을 찾는다 (에이전트 실행 · 정답 패치 검증은 위치가 다르다)."""
    if not pdir or not os.path.isdir(pdir):
        return None
    base = glob.escape(pdir)
    pats = ("eval_results/report.json", f"*/golden_patch_verification/{glob.escape(iid)}/report.json", "*/report.json", "*/*/report.json", "*/*/*/report.json")
    seen = set()
    for paths in ([p for pat in pats for p in glob.glob(os.path.join(base, pat))], glob.iglob(os.path.join(base, "**", "report.json"), recursive=True)):
        for p in paths:
            if p in seen:
                continue
            seen.add(p)
            try:
                j = json.load(open(p))
            except (OSError, ValueError):
                continue
            if isinstance(j, dict) and isinstance(j.get(iid), dict):
                return j[iid]
    return None


def load_tag(root, tag, tasks, expect, problems, mode="agent", extra_ok=False):
    """한 실행의 행을 읽고 ① ⑤ ⑥ ⑩ (행 안에서 볼 수 있는 것) 을 problems 에 적는다. mode: agent | golden | noop"""
    d = f"{root}/{tag}"; T = dict(tag=tag, rows=[], n=0, nfail=0, refs=set(), sigs=collections.Counter(), mode=mode)
    if not os.path.exists(f"{d}/rollouts.jsonl"):
        problems.append(f"{tag}: rollouts.jsonl 이 없다"); return T
    tset = set(tasks); seen = set(); bad = collections.Counter(); ex = {}
    def flag(kind, example):
        bad[kind] += 1; ex.setdefault(kind, example)
    isnum = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    for line in open(f"{d}/rollouts.jsonl"):
        r = json.loads(line)
        iid = r["responses_create_params"]["metadata"]["instance_id"]; key = (r.get("_ng_task_index"), r.get("_ng_rollout_index"))
        if extra_ok and iid not in tset: continue   # 이 입력 밖의 과제 행은 보지 않는다
        T["n"] += 1
        if key in seen: flag("dup", iid)
        seen.add(key)
        out = (r.get("response") or {}).get("output") or []
        model_out = sum(o.get("type") in ("reasoning", "function_call") or (o.get("type") == "message" and o.get("role") == "assistant") for o in out)
        done_ids = {o.get("call_id") for o in out if o.get("type") == "function_call_output"}
        executed = sum(o.get("type") == "function_call" and o.get("call_id") in done_ids for o in out)
        texts = [str(o.get("output")) for o in out if o.get("type") == "function_call_output"]
        infra = any(INFRA_PAT.search(t[:6000]) or (len(t) > 6000 and INFRA_PAT.search(t[-6000:])) for t in texts)
        outs = {o.get("call_id"): str(o.get("output")) for o in out if o.get("type") == "function_call_output"}; fcs = [o for o in out if o.get("type") == "function_call"]
        ed = und = tb = 0; created = []; cmds = []; ev = []   # ev — 편집 ("e" · ("c", 만든 파일)) 과 되돌림 ("u") 을 일어난 순서로 (검토 5 차 N1 — 마지막 편집 뒤의 되돌림만 "되돌렸다" 로 본다)
        for o in fcs:   # 편집 흔적 — 결과가 돌아온 호출만 센다
            if o.get("call_id") not in outs: continue
            try: fa = json.loads(o.get("arguments") or "{}")
            except (TypeError, ValueError): fa = {}
            fa = fa if isinstance(fa, dict) else {}; nm = o.get("name"); cmd = str(fa.get("command", "")); path = str(fa.get("path", "")); obs = outs[o.get("call_id")][:400]
            if nm in EDIT_TOOLS:
                if cmd in ("str_replace", "insert") and OK_EDIT.search(obs): ed += 1; ev.append("e"); tb += path.startswith("/testbed")
                elif cmd == "create" and OK_CREATE.search(obs): created.append(path); ev.append(("c", path)); tb += path.startswith("/testbed")
                if cmd == "undo_edit": und += 1; ev.append("u")
            elif nm in BASH_TOOLS:
                cmds.append(cmd); mu = [m.start() for m in UNDO.finditer(cmd)]; me = [m.start() for m in BASH_EDIT.finditer(cmd)]; und += bool(mu)
                if me: ed += 1; tb += "/testbed" in cmd
                ev += ["u", "e"] if mu and me and max(mu) < max(me) else ["e"] * bool(me) + ["u"] * bool(mu)   # 한 명령 안에서는 마지막 되돌림과 마지막 편집의 자리로 순서를 정한다
        gone = lambda c: any(re.search(r"\brm\b", k) and os.path.basename(c) in k for k in cmds)
        ed += sum(1 for c in created if not gone(c))   # 만들고 지운 파일 (재현 스크립트) 은 편집이 아니다
        last_e = max((i for i, e in enumerate(ev) if e == "e" or (isinstance(e, tuple) and not gone(e[1]))), default=-1)
        und_after = "u" in ev[last_e + 1:]   # 마지막 편집 뒤에 되돌림이 있었는가. 앞에서 되돌리고 다시 고친 행은 "되돌리지 않았다" (과거 건강한 실행 넷의 CodeAct 행: 풀어낸 행의 76 ~ 84% → 88 ~ 93% · 패치 행 전체의 49 ~ 71% → 65 ~ 86% 가 조용히 비면 이 표지로 보인다)
        ncall = sum(o.get("type") == "function_call" for o in out); tcmd = r.get("total_command_exec_time")
        ic = r.get("instance_config") or {}; T["refs"].add((r.get("agent_ref") or {}).get("name"))
        patch = bool(r.get("patch_exists")); fe = r.get("final_eval_time"); sp = r.get("final_eval_apptainer_spinup_time")
        eoom = bool(r.get("eval_oom_killed")); eto = bool(r.get("eval_timed_out"))
        graded = "nopatch" if not patch else ("ok" if isnum(fe) and fe > 0 and isnum(sp) and sp >= 0 and not eoom and not eto and isinstance(r.get("resolved"), bool) else "ungraded")
        res = r.get("resolved") is True; rew = r.get("reward"); mp = r.get("model_patch") or ""
        if res != (rew == 1.0): flag("score", iid)
        if res and graded != "ok": flag("res_ungraded", f"{iid} ({graded})")
        if iid not in tset: flag("extra", iid)
        want = expect["image"] + iid.replace("__", "_1776_") + ".sif"
        if expect["image"] != "any" and os.path.basename(str(ic.get("container"))) != want: flag("image", f"{iid} → {os.path.basename(str(ic.get('container')))}")
        if bool(ic.get("verify_golden_patch")) != (mode != "agent"): flag("golden_mode", iid)
        if mode == "noop" and not any(m in mp for m in NOOP_MARKS): flag("noop_mark", iid)
        if mode == "golden" and any(m in mp for m in NOOP_MARKS): flag("golden_is_noop", iid)
        if mode == "agent":
            for ckey, ekey in (("agent_max_turns", "turns"), ("swebench_agent_timeout", "agent_timeout"), ("apptainer_memory_limit_mb", "mem_mb")):
                if str(ic.get(ckey)) != expect[ekey]: flag(ckey, f"{iid}: {ic.get(ckey)}")
            if ic.get("memory_watchdog_enabled") is not True: flag("watchdog", iid)
            if expect["agent_cls"] != "any" and ic.get("resolved_agent_cls") != expect["agent_cls"]: flag("agent_cls", f"{iid}: {ic.get('resolved_agent_cls')}")
            if expect["prompt_tpl"] != "any" and not str(ic.get("resolved_system_prompt_template")).endswith(expect["prompt_tpl"]): flag("prompt_tpl", f"{iid}: {ic.get('resolved_system_prompt_template')}")
            # 틀을 섞은 과거 실행 (--expect agent_cls=any) 은 틀 세 항목이 행마다 다르다 — 그때만 그 셋을 서명에서 뺀다
            T["sigs"][json.dumps([None if expect["agent_cls"] == "any" and k in TPL_KEYS else ic.get(k) for k in SIG_KEYS], sort_keys=True, default=str)] += 1
        kind = str(r.get("agent_error_kind")); to = bool(r.get("agent_timed_out")); oomk = bool(r.get("oom_killed")); agent = mode == "agent"
        ran = agent and model_out > 0 and executed > 0 and not patch and not to and not oomk   # 도구를 썼고 죽지 않았는데 패치가 없다
        traj = read_traj(ic.get("persistent_dir"), iid) if agent else None; wit = git_witness(out) if agent else "none"
        skipped = bool(traj and traj["skipped"])                                                               # OpenHands 가 재시도 끝에 건너뛴 과제 (H1)
        notraj = agent and not to and not oomk and (traj is None or not isinstance(traj["git_patch"], str))   # 죽지 않았는데 OpenHands 의 결과가 없다 (시간 초과 · 메모리 초과 행은 원래 없다)
        if agent and traj is not None and isinstance(traj["git_patch"], str) and traj["git_patch"].strip() != mp.strip():
            flag("gp_mismatch", f"{iid} (OpenHands {len(traj['git_patch'].strip())} 자 · 행 {len(mp.strip())} 자)")
        seen_lost = ran and not skipped and wit == "dirty"                                                     # 에이전트가 마지막으로 본 git 에는 고친 것이 있었는데 패치가 비었다
        plain = ran and kind not in ("other", "oom") and not skipped and not notraj and not seen_lost         # 표지 없는 빈 패치 — 한도 (턴 · 문맥) 에 걸린 행도 포함한다
        T["rows"].append(dict(tag=tag, iid=iid, model=model_out > 0, graded=graded, valid=(model_out > 0 or mode != "agent") and graded != "ungraded", res=res and graded == "ok", raw_res=res,
                              timeout=to, oom=oomk, eoom=eoom, etimeout=eto, kind=kind, patch=patch, has_patch_text=bool(mp.strip()),
                              fin=bool(fcs) and fcs[-1].get("name") == "finish", edits=ed, undo=und, undo_after=und_after, tb=agent and tb > 0, applied=None, unstable=False,
                              empty_clean=plain, empty_none=plain and kind == "None", lost_edit=plain and ed > 0 and not und_after, skipped=skipped, notraj=notraj, seen_lost=seen_lost, wit=wit, codeact=ic.get("resolved_agent_cls") == "CodeActAgent",
                              executed=executed, calls=sum(o.get("type") == "reasoning" for o in out), run=float(r.get("openhands_run_time") or 0), peak=float(r.get("agent_peak_rss_mb") or 0),
                              pdir=ic.get("persistent_dir"), run_id=ic.get("agent_run_id"), idx=r.get("_ng_task_index"), golden=bool(ic.get("verify_golden_patch")), infra=bool(infra), patch_text=mp,
                              t_create=r.get("create_runtime_time"), t_connect=r.get("connect_to_runtime_time"), t_init=r.get("initialize_runtime_time"), t_gspin=r.get("generation_apptainer_spinup_time"),
                              t_espin=sp if isnum(sp) and sp >= 0 else None, t_cmd=tcmd / ncall if isnum(tcmd) and ncall else None))
    msg = {"dup": "① (과제, 반복) 중복", "score": "⑩ resolved 와 reward 가 어긋나는 행", "res_ungraded": "⑩ 채점이 끝나지 않았는데 resolved 인 행", "extra": "① 입력에 없는 과제의 행",
           "image": "⑥ 컨테이너 이미지가 기대한 파일이 아닌 행", "golden_mode": "⑤ 정답 패치 모드가 켜진 행" if mode == "agent" else "⑪ 정답 패치 모드가 아닌 행",
           "noop_mark": "⑪ 음성 대조인데 아무것도 고치지 않는 패치의 표지가 없는 행", "golden_is_noop": "⑪ 정답 패치 검증인데 아무것도 고치지 않는 패치인 행",
           "agent_max_turns": "⑤ 턴 한도가 기대와 다른 행", "swebench_agent_timeout": "⑤ 시간 한도가 기대와 다른 행", "apptainer_memory_limit_mb": "⑤ 메모리 상한이 기대와 다른 행",
           "watchdog": "⑤ 메모리 감시가 꺼진 행", "gp_mismatch": "⑱ OpenHands 가 뽑은 패치 (`trajectories/<과제>/output.jsonl` 의 `git_patch`) 와 행의 패치가 다른 행", "agent_cls": "⑤ 에이전트 틀이 기대와 다른 행", "prompt_tpl": "⑤ 프롬프트 틀이 기대와 다른 행"}
    for kind, cnt in bad.items():
        problems.append(f"{tag}: {msg[kind]} {cnt} 개 (예: {ex[kind]})")
    if mode == "agent" and len(T["sigs"]) > 1:
        problems.append(f"{tag}: ④ 행의 실행 설정이 한 실행 안에서 {len(T['sigs'])} 가지다 (행 수 {sorted(T['sigs'].values(), reverse=True)})")
    ff = f"{d}/rollouts_failures.jsonl"; T["nfail"] = sum(1 for _ in open(ff)) if os.path.exists(ff) else 0
    if T["nfail"]: problems.append(f"{tag}: ① 실패 파일에 {T['nfail']} 행")
    register(tag, [x["run_id"] for x in T["rows"]], [x["pdir"] for x in T["rows"]], problems)
    return T


def register(tag, ids, pdirs, problems):
    """⑰ — 한 실행 안에서 행마다 `agent_run_id` · `persistent_dir` 가 달라야 하고 실행끼리 겹치지 않아야 한다 (겹치면 한 실행의 산출물을 다른 실행이 읽었거나 덮어쓴 것이다)."""
    if tag in IDS:
        return
    for name, v in (("agent_run_id", ids), ("persistent_dir", pdirs)):
        vs = [x for x in v if x is not None]
        if len(vs) != len(v): problems.append(f"{tag}: ⑰ {name} 이 없는 행 {len(v) - len(vs)} 개")
        if len(set(vs)) != len(vs): problems.append(f"{tag}: ⑰ 한 실행 안에서 {name} 이 겹치는 행 {len(vs) - len(set(vs))} 개")
    mine = (set(ids) - {None}, set(pdirs) - {None})
    for other, theirs in IDS.items():
        n = len(mine[0] & theirs[0]) + len(mine[1] & theirs[1])
        if n: problems.append(f"{tag}: ⑰ 실행 {other} 와 agent_run_id · persistent_dir 가 겹친다 ({n} 개)")
    IDS[tag] = mine


def load_model(root, spec, tasks, k, expect, problems, mode="agent"):
    """한 모델 (tag 또는 tag1+tag2). 행 수 · 과제별 행 수는 실행마다 본다."""
    tags = spec.split("+"); runs = []
    for tag in tags:
        T = load_tag(root, tag, tasks, expect, problems, mode); runs.append(T)
        if T["n"] != k * len(tasks): problems.append(f"{tag}: ① 행 수 {T['n']} ≠ 기대 {k * len(tasks)} (과제 {len(tasks)} × 반복 {k})")
        cnt = collections.Counter(x["iid"] for x in T["rows"]); over = [t for t in tasks if cnt[t] > k]
        if over: problems.append(f"{tag}: ① 반복보다 행이 많은 과제 {len(over)} 개 (예: {over[0]})")
    if len(set(tags)) != len(tags): problems.append(f"① 같은 실행을 두 번 합쳤다 ({spec})")
    by = collections.defaultdict(list)
    for T in runs:
        for x in T["rows"]:
            by[x["iid"]].append(x)
    return dict(name=tags[0], tags=tags, runs=runs, by=by, exp=k * len(tasks) * len(tags), k=k)


def check_logs(root, T, k, inp, expect, problems, smoke=False, engine_ok=(), lacking=None, fleet=True):
    """③ ④ ⑤ ⑧ — 한 실행의 로그 · 조건 · 엔진. (실행 조건 dict, 체크포인트) 를 돌려준다. 읽지 못하면 (None, None).
    fleet=False 는 가짜 모델 대조 (모델 서버가 fleet 이 아니다) — 끝의 fleet 수와 엔진 분석을 보지 않는다."""
    tag = T["tag"]
    ref = next(iter(T["refs"])) if len(T["refs"]) == 1 else None
    if ref is None:
        problems.append(f"{tag}: ④ 행의 agent_ref 가 하나가 아니다 {sorted(map(str, T['refs']))}"); return None, None
    if expect["agent_ref"] != "any" and ref != expect["agent_ref"]: problems.append(f"{tag}: ④ agent_ref {ref} ≠ 기대 {expect['agent_ref']}")
    try: cond, ck, log = conditions(root, tag, ref)
    except OSError as e:
        problems.append(f"{tag}: ③ 실행 로그 · 설정을 읽지 못했다 ({e})"); return None, None
    rc = re.findall(r"eval rc=(\d+)", log)
    if not rc or rc[-1] != "0": problems.append(f"{tag}: ③ eval rc = {rc[-1] if rc else '없음'}")
    if "MEM_STOP" in log or os.path.exists(f"{root}/{tag}/MEM_STOP"): problems.append(f"{tag}: ③ MEM_STOP (노드 메모리 중단 조건)")
    if "ABORT" in log: problems.append(f"{tag}: ③ 실행 로그에 ABORT")
    fl = re.findall(r"fleet at end: (\d)/8", log)
    if fleet and (not fl or fl[-1] != "8"): problems.append(f"{tag}: ③ 끝의 fleet {fl[-1] if fl else '?'}/8")
    if not re.search(r"(?m)\] DONE\s*$", log): problems.append(f"{tag}: ③ DONE 줄이 없다")
    for key in ("turns", "agent_timeout", "mem_mb", "maxlen", "prefix_cache", "prompt_mix", "model_cfg") + (() if smoke else ("conc",)):
        if cond.get(key) != expect[key]: problems.append(f"{tag}: ④ {key}={cond.get(key)} ≠ 기대 {expect[key]}")
    for ykey, ekey in (("yaml.agent_max_turns", "turns"), ("yaml.swebench_agent_timeout", "agent_timeout"), ("yaml.apptainer_memory_limit_mb", "mem_mb")) + (() if smoke else (("yaml.concurrency", "conc"),)):
        if cond.get(ykey) != expect[ekey]: problems.append(f"{tag}: ④ {ykey}={cond.get(ykey)} ≠ 기대 {expect[ekey]}")
    if cond.get("yaml.agent_prompt_override_random") != "false": problems.append(f"{tag}: ④ 틀이 롤아웃마다 무작위다 (agent_prompt_override_random={cond.get('yaml.agent_prompt_override_random')})")
    if os.path.realpath(cond.get("yaml.dataset_path") or "") != os.path.realpath(inp): problems.append(f"{tag}: ④ 설정의 입력 ({cond.get('yaml.dataset_path')}) 이 인자와 다르다")
    if cond.get("repeats") != str(k): problems.append(f"{tag}: ④ 반복 수 {cond.get('repeats')} ≠ {k}")
    try: envlog = open(f"{root}/{tag}/env_start.log", errors="replace").read()
    except OSError: envlog = None
    if envlog is None: problems.append(f"{tag}: ⑤ 서버 로그 (env_start.log) 를 읽지 못했다 — 메모리 감시가 도중에 꺼졌는지 볼 수 없다")
    elif "monitoring disabled" in envlog: problems.append(f"{tag}: ⑤ 메모리 감시가 도중에 꺼졌다 (서버 로그의 `monitoring disabled` {envlog.count('monitoring disabled')} 줄)")
    code, text, eout = engine(root, tag) if fleet else (0, "가짜 모델 대조 — 엔진 분석을 하지 않는다", "")
    print(f"엔진 분석 {tag}: 종료 코드 {code}" + (f" · {text}" if text else ""))
    if code == 2 and tag in engine_ok and lacking is not None:   # 사전에 적은 반증 조건 (GATES "SV1") 을 사람이 확인하고 준 것 — SV1 판정이 아니다. 기계로 볼 수 있는 선행 조건은 여기서 본다
        why = engine_release(root, tag, eout)
        if why: problems.append(f"{tag}: ⑧ 엔진 분석 종료 코드 2 — `--engine-ok` 를 줬지만 해제의 선행 조건을 못 채웠다: " + " / ".join(why[:4]))
        else:
            lacking.add(f"엔진 분석 수동 해제 ({tag})")
            print(f"  엔진 분석 해제의 기계적 선행 조건 통과 ({tag}): 문제 줄이 전부 알려진 오탐 문구 · 지표가 그 기전과 맞음 · 캐시 적중률 판정 통과. 엔진 로그로 보는 조건 (GATES 의 해제 표) 은 사람이 확인해 보고한다")
    elif code == 2: problems.append(f"{tag}: ⑧ 엔진 정지 · 느린 엔진 · 재기동 또는 캐시 깨짐 (analyze_swe_cache_run.py 종료 코드 2)")
    elif code not in (0, 3): problems.append(f"{tag}: ⑧ 엔진 분석이 실패했다 (종료 코드 {code}: {text})")
    if smoke:
        m = re.findall(r"잔재: containers main1 \[SWE_CONTAINERS sessions=\d+ left=(\d+)\] sub1 \[SWE_CONTAINERS sessions=\d+ left=(\d+)\].*gym_servers_left=(\d+)", log)
        if not m or m[-1] != ("0", "0", "0"): problems.append(f"{tag}: 스모크 — 끝의 잔재가 0 이 아니거나 잔재 줄이 없다 ({m[-1] if m else '없음'})")
    return cond, ck


def read_snap(snapdir, tag, ck, problems, kind="agent", expect_snap=None):
    """④ 실행 환경 기록 — 기동기 (`runs/sv1_run.sh` · 대조 실행은 `runs/sv1_ctrl.sh`) 가 실행의 앞뒤에 쓴다 (`tools/sv1_snapshot.py`). 앞 기록을 돌려준다 (없으면 None).
    앞 기록과 뒤 기록이 다르면 실행 도중 코드 · 이미지 · 환경이 바뀐 것이다."""
    f = f"{snapdir}/{tag}.json"
    try: s = json.load(open(f))
    except (OSError, ValueError):
        problems.append(f"{tag}: ④ 실행 환경 기록이 없다 ({f})"); return None
    try: e = json.load(open(f"{snapdir}/{tag}.end.json"))
    except (OSError, ValueError):
        problems.append(f"{tag}: ④ 실행 환경의 끝 기록이 없다 ({snapdir}/{tag}.end.json) — 실행 도중 코드 · 이미지가 바뀌지 않았는지 볼 수 없다"); e = None
    if e is not None:
        d = {k: (s.get(k), e.get(k)) for k in sorted(set(s) | set(e)) if k not in SNAP_SKIP_PHASE + ("sif",) and s.get(k) != e.get(k)}
        if d: problems.append(f"{tag}: ④ 실행 도중 환경이 바뀌었다 (앞, 뒤) {json.dumps(d, ensure_ascii=False, default=str)[:600]}")
        ss, es = s.get("sif") or {}, e.get("sif") or {}; ch = sorted(k for k in set(ss) | set(es) if ss.get(k) != es.get(k))
        if ch: problems.append(f"{tag}: ④ 실행 도중 SIF 가 바뀌었다 {len(ch)} 개 (예: {ch[0]})")
        if s.get("phase") != "start" or e.get("phase") != "end": problems.append(f"{tag}: ④ 실행 환경 기록의 앞뒤 표지가 맞지 않는다 ({s.get('phase')}, {e.get('phase')})")
    if s.get("tag") != tag: problems.append(f"{tag}: ④ 실행 환경 기록의 tag 가 다르다 ({s.get('tag')})")
    if s.get("kind") != kind: problems.append(f"{tag}: ④ 실행 환경 기록의 종류가 {s.get('kind')} 다 (기대 {kind} — 에이전트 실행은 sv1_run.sh, 대조 실행은 sv1_ctrl.sh 로 띄운다)")
    miss = [k for k in GRADE_KEYS if k not in s]
    if miss: problems.append(f"{tag}: ④ 실행 환경 기록에 채점 환경 항목이 없다 ({len(miss)} 개, 예: {miss[0]})")
    if not isinstance(s.get("sif"), dict): problems.append(f"{tag}: ④ 실행 환경 기록에 SIF 목록이 없다")
    if "grade:node" in s and s["grade:node"] != GRADE_NODE: problems.append(f"{tag}: ④ 채점이 돈 곳이 {s['grade:node']} 다 (기대 {GRADE_NODE} — 에이전트 실행과 대조 실행 모두 main1 의 로컬 Ray 에서 채점한다)")
    if kind == "agent":
        if ck is not None and s.get("ck") != ck: problems.append(f"{tag}: ④ 실행 환경 기록의 체크포인트 ({s.get('ck')}) 가 실행 로그 ({ck}) 와 다르다")
        for key, want in (expect_snap or EXPECT_SNAP).items():
            if str(s.get(key)) != want: problems.append(f"{tag}: ④ 실행 환경 기록의 {key}={s.get(key)} ≠ 기대 {want}")
    return s


def same_everywhere(items, what, problems, skip=()):
    """items: {tag: dict}. 첫 실행과 다른 값을 가진 실행을 problems 에 적는다 (skip 의 항목은 빼고)."""
    items = {t: {k: x for k, x in v.items() if k not in skip} for t, v in items.items() if v is not None}
    if not items:
        return
    first = next(iter(items)); ref = items[first]
    for tag, v in items.items():
        diff = {k: (v.get(k), ref.get(k)) for k in sorted(set(v) | set(ref)) if v.get(k) != ref.get(k)}
        if diff: problems.append(f"{tag}: ④ {what} {first} 와 다르다 (값, 기준) {json.dumps(diff, ensure_ascii=False, default=str)[:600]}")


def snap_checks(agent, ctrl, tasks, problems):
    """④ — 실행 환경 기록의 실행 간 대조. 에이전트 실행끼리는 전 항목, 대조 실행끼리는 입력 · 동시 수를 뺀 전 항목, 둘 사이는 채점 환경 (GRADE_KEYS) 과 SIF (파일 단위)."""
    same_everywhere(agent, "실행 환경 기록이", problems, SNAP_SKIP)
    same_everywhere(ctrl, "대조 실행의 환경 기록이", problems, SNAP_SKIP_CTRL)
    both = {t: {k: v.get(k) for k in GRADE_KEYS} for t, v in {**agent, **ctrl}.items() if v is not None}
    same_everywhere(both, "채점 환경이", problems)
    seen = {}; ch = []; gone = set()
    for tag, v in {**agent, **ctrl}.items():
        for name, val in ((v or {}).get("sif") or {}).items():
            if val == "없음": gone.add(name)
            elif seen.setdefault(name, (tag, val))[1] != val: ch.append(f"{name} ({tag} 대 {seen[name][0]})")
    if ch: problems.append(f"④ 실행끼리 SIF 가 다르다 {len(ch)} 개 (예: {ch[0]})")
    if gone: problems.append(f"④ 실행 환경 기록에 SIF 가 없는 과제 {len(gone)} 개 (예: {sorted(gone)[0]})")
    for tag, v in agent.items():
        want = {EXPECT["image"] + t.replace("__", "_1776_") + ".sif" for t in tasks}; have = set((v or {}).get("sif") or {})
        if v is not None and want - have: problems.append(f"{tag}: ④ 실행 환경 기록의 SIF 목록이 입력 과제를 다 덮지 않는다 ({len(want - have)} 개)")


def health(tag, rows, exp, problems, scripted=False, small=False):
    """실행 하나의 건강 지표 — 임계는 실행마다 건다 (② ⑨ ⑬ ⑭). 모델과 무관한 기동 시간의 중앙값도 적는다 (판정에는 쓰지 않는다)."""
    V = [x for x in rows if x["valid"]]
    h = dict(exp=exp, nvalid=len(V), invalid=max(0, exp - len(rows)) + sum(not x["valid"] for x in rows), ungraded=sum(x["graded"] == "ungraded" for x in rows),
             zero_exec=sum(x["model"] and x["executed"] == 0 for x in rows), other=sum(x["kind"] == "other" for x in rows), timeout=sum(x["timeout"] for x in V),
             nomodel=sum(not x["model"] for x in rows), missing=max(0, exp - len(rows)), infra=sum(x["infra"] for x in rows), suspect=max(0, exp - len(rows)) + sum(suspect(x) for x in rows),
             marked=max(0, exp - len(rows)) + sum(marked_core(x) for x in rows), ngraded=sum(x["graded"] == "ok" for x in rows), apply_fail=sum(x.get("applied") is False for x in rows),
             lost_edit=sum(x["lost_edit"] for x in rows), empty_clean=sum(x["empty_clean"] for x in rows), unstable=sum(bool(x.get("unstable")) for x in rows), tb=sum(x["tb"] for x in rows),
             empty_fin=sum(x["empty_clean"] and x["fin"] for x in rows), skip=sum(bool(x.get("skipped") or x.get("notraj")) for x in rows), skipped=sum(bool(x.get("skipped")) for x in rows),
             seen_lost=sum(bool(x.get("seen_lost")) for x in rows), empty_none=sum(bool(x.get("empty_none")) for x in rows), npatch=sum(x["patch"] for x in rows),
             wit_cov=sum(x["patch"] and x.get("wit") == "dirty" for x in rows), npatch_ca=sum(x["patch"] and bool(x.get("codeact")) for x in rows),
             edit_miss=sum(x["patch"] and x["edits"] == 0 and bool(x.get("codeact")) for x in rows))   # 편집 감지는 CodeAct 틀의 도구만 안다 — 다른 틀의 행은 세지 않는다
    rate = lambda key, den: h[key] / max(1, h[den])
    print(f"  실행 {tag}: 행 {len(rows)}/{exp} · 무효 {h['invalid']} ({rate('invalid', 'exp'):.1%}: 모델 출력 없음 {h['nomodel']} · 누락 {h['missing']} · 채점 미완료 {h['ungraded']}) · "
          f"도구 호출 없음 {h['zero_exec']} · other {h['other']} ({rate('other', 'exp'):.1%}) · 시간 초과 {h['timeout']} ({rate('timeout', 'nvalid'):.1%}) · 인프라 오류 문구 {h['infra']} · 인프라 의심 행 {h['suspect']}")
    print(f"    패치 적용 실패 {h['apply_fail']}/{h['ngraded']} · 편집했는데 빈 패치 {h['lost_edit']} · 표지 없는 빈 패치 {h['empty_clean']} ({rate('empty_clean', 'exp'):.1%} · 그중 finish 로 끝냄 {h['empty_fin']}) · "
          f"표지 있는 의심 행 {h['marked']} · 재채점이 뒤집은 행 {h['unstable']} · /testbed 를 고친 행 {h['tb']} (패치는 /workspace 사본에서 뽑는다 — 적기만 한다)")
    med = {}
    for key, _ in INFRA_T:
        v = sorted(x[key] for x in rows if isinstance(x[key], (int, float)) and not isinstance(x[key], bool) and x[key] >= 0); med[key] = v[len(v) // 2] if v else None   # 시간 초과 행의 기동 시간은 음수 (−1.8e9) 로 남는다
    h["med"] = med
    print(f"    기동 시간 중앙 (초, 판정에 쓰지 않는다): " + " · ".join(f"{name} {med[key]:.1f}" if med[key] is not None else f"{name} ?" for key, name in INFRA_T))
    if rate("invalid", "exp") > LIM["invalid"]: problems.append(f"{tag}: ② 무효율 {rate('invalid', 'exp'):.1%} > {LIM['invalid']:.0%}")
    if rate("ungraded", "exp") > LIM["ungraded"]: problems.append(f"{tag}: ⑬ 채점 미완료 — 패치를 냈는데 채점이 끝나지 않은 행 {h['ungraded']} 개 ({rate('ungraded', 'exp'):.1%} > {LIM['ungraded']:.0%})")
    if rate("zero_exec", "exp") > LIM["zero_exec"]: problems.append(f"{tag}: ⑭ 도구 호출이 한 번도 실행되지 않은 행 {h['zero_exec']} 개 ({rate('zero_exec', 'exp'):.1%} > {LIM['zero_exec']:.0%})")
    for key, name, n in (("other", "agent_error_kind=other 인 행", exp), ("skip", "OpenHands 가 건너뛰었거나 (재시도 뒤 빈 패치) 궤적 출력이 없는 행", exp),
                         ("seen_lost", "에이전트의 마지막 git 관찰에는 고친 것이 보였는데 패치가 빈 행", exp), ("edit_miss", "편집 감지가 못 본 CodeAct 패치 행 (편집했는데 빈 패치 지표를 믿을 수 없다)", h["npatch_ca"])):
        c = binom_cap(n, P0[key])
        if scripted and key == "edit_miss": continue   # 가짜 모델은 셸 명령으로 패치를 넣는다 — 편집 도구를 쓰는 CodeAct 의 행동이 아니다
        if h[key] > c: problems.append(f"{tag}: ⑭ {name} {h[key]} 개 > 상한 {c} (행 {n} · 참 비율이 과거 건강한 실행의 최댓값 {P0[key]:.1%} 일 때 넘을 확률 {CAP_Q:.1%} 이하인 수)")
    cov = h["wit_cov"] / max(1, h["npatch"]); kcap = binom_cap(exp, P0["seen_lost"])
    x90 = next((X for X in range(kcap + 1, exp + 1) if 1 - sum(math.comb(X, i) * cov ** i * (1 - cov) ** (X - i) for i in range(kcap + 1)) >= 0.9), None) if cov > 0 else None
    ecap = binom_cap(exp, P0["empty_clean"]); h["flags"] = []
    print(f"    건너뜀 {h['skipped']} · 궤적 출력 없음 {h['skip'] - h['skipped']} · git 에는 보였는데 빈 패치 {h['seen_lost']} (상한 {kcap}) · 표지 없는 빈 패치 가운데 오류 종류 없음 {h['empty_none']} · "
          f"패치 행 가운데 git 증인 {h['wit_cov']}/{h['npatch']} ({cov:.0%}) · 편집 감지가 못 본 CodeAct 패치 행 {h['edit_miss']}/{h['npatch_ca']} · "
          f"조용한 패치 손실의 검출 한계 (증인 행이 90% 확률로 상한을 넘는 손실 행 수): {x90 if x90 else '없음 — 이 실행의 패치 행에 git 증인이 없다'}")
    if x90 is None and not (scripted or small): h["flags"].append(f"조용한 패치 손실의 증인 검출력 없음 ({tag})")   # 가짜 모델 대조 · 16 행 스모크는 검출력을 말할 실행이 아니다
    if h["empty_clean"] > ecap and not (scripted or small): h["flags"].append(f"표지 없는 빈 패치 비율이 과거 범위 밖 ({tag}: {h['empty_clean']} 행 > {ecap})")
    if rate("timeout", "nvalid") > LIM["timeout"]: problems.append(f"{tag}: ⑨ 에이전트 시간 초과 {rate('timeout', 'nvalid'):.1%} > {LIM['timeout']:.0%} — 처리 속도를 잰 것이다")
    if rate("apply_fail", "ngraded") > LIM["apply_fail"]: problems.append(f"{tag}: ⑭ 채점 보고서에서 패치 적용이 실패한 행 {h['apply_fail']} 개 ({rate('apply_fail', 'ngraded'):.1%} > {LIM['apply_fail']:.1%} — 과거 0/1,599)")
    if rate("lost_edit", "exp") > LIM["lost_edit"]: problems.append(f"{tag}: ⑭ 편집에 성공하고 되돌리지 않았는데 패치가 빈 행 {h['lost_edit']} 개 ({rate('lost_edit', 'exp'):.1%} > {LIM['lost_edit']:.0%} — 과거 0.5 ~ 2.1%) — 패치 추출 경로를 본다")
    return h


def pool(hs):
    return {k: sum(h[k] for h in hs) for k in hs[0] if k not in ("med", "flags")}


def diff_checks(ha, hb, la, lb, num, problems, same=False):
    """⑮ ⑫ — 건강 지표의 비율이 두 쪽에서 다른가 (지표마다 Fisher 정확 검정). same: 같은 체크포인트의 두 실행 — 빈 패치 비율 · 의심 행 합계까지 본다.
    모델이 다르면 (⑮) 그 둘은 행동의 차이일 수 있어 적기만 한다 (빈 패치 행이 차이를 만드는지는 ⑯ 이 본다)."""
    for key, name, den in (HEALTH_SAME if same else HEALTH):
        p = fisher_p(ha[key], ha[den], hb[key], hb[den])
        if p < P_DIFF:
            problems.append(f"{num} {la} 와 {lb} 의 {name} 비율이 다르다 ({ha[key]}/{ha[den]} 대 {hb[key]}/{hb[den]}, Fisher p = {p:.5f} < {P_DIFF})")
    holds = []
    if not same:
        for key, name, den in HEALTH_SAME[len(HEALTH):]:
            p = fisher_p(ha[key], ha[den], hb[key], hb[den])
            print(f"  모델 간 비교 (참고 — 판정에 쓰지 않는다): {la} 와 {lb} 의 {name} {ha[key]}/{ha[den]} 대 {hb[key]}/{hb[den]} · Fisher p = {p:.4f}")
            if p < P_DIFF: holds.append(f"{la} 와 {lb} 의 {name} 비율이 다르다 ({ha[key]}/{ha[den]} 대 {hb[key]}/{hb[den]}, Fisher p = {p:.5f} < {P_DIFF}) — 모델의 행동 차이인지 패치가 조용히 빈 고장인지 행만 보고는 가르지 못한다")
    return holds


def summarize(M, tasks, problems, exclude=()):
    """모델 하나 (합친 실행) 의 머리 숫자와 실행별 건강 지표."""
    X = [x for t in tasks for x in M["by"].get(t, [])]; V = [x for x in X if x["valid"]]
    per = {t: (sum(x["res"] for x in M["by"].get(t, []) if x["valid"]), sum(x["valid"] for x in M["by"].get(t, []))) for t in tasks}
    novalid = [t for t in tasks if per[t][1] == 0]
    k = sum(x["res"] for x in V); lo, hi = wilson(k, M["exp"])
    gp = [t for t in tasks if t not in exclude]; kg = sum(x["res"] for t in gp for x in M["by"].get(t, []) if x["valid"]); ng = M["k"] * len(M["tags"]) * len(gp)
    q = lambda v, p: (sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan"))
    lim = [x for x in V if x["kind"] in ("max_iteration", "context_window")]
    print(f"{M['name']} | 행 {len(X)}/{M['exp']} (실패 파일 {sum(T['nfail'] for T in M['runs'])}) | 해결 {k}/{M['exp']} = {k / max(1, M['exp']):.1%} (95% {lo:.1%} ~ {hi:.1%})"
          + (f" · 정답 패치 · 음성 대조에 걸린 과제를 빼면 {kg}/{ng} = {kg / max(1, ng):.1%}" if exclude else "") +
          f" | 한도에 걸림 {len(lim)} · 그중 해결 {sum(x['res'] for x in lim)} · 메모리 초과 에이전트 {sum(x['oom'] for x in X)} 채점 {sum(x['eoom'] for x in X)} · "
          f"채점 시간 초과 {sum(x['etimeout'] for x in X)} | 패치 냄 {sum(x['patch'] for x in X)} | 호출 수 중앙 {q([x['calls'] for x in V], .5)} | 실행 시간 중앙 {q([x['run'] for x in V], .5):.0f} s | 컨테이너 메모리 최대 {max([x['peak'] for x in X] or [0]):.0f} MB")
    hs = [health(T["tag"], [x for x in T["rows"] if x["iid"] in per], M["k"] * len(tasks), problems, scripted=bool(M.get("scripted")), small=bool(M.get("small"))) for T in M["runs"]]
    if len(novalid) > LIM["novalid"] * len(tasks): problems.append(f"{M['name']}: ② 유효 행이 없는 과제 {len(novalid)} 개 > {LIM['novalid']:.0%}")
    return dict(per=per, X=X, V=V, hs=hs, h=pool(hs))


def check_reports(T, problems, expected, expect):
    """⑩ — 채점된 행마다 채점 보고서를 찾아 resolved 를 대조하고, 보고서의 시험 결과 (`tests_status`) 로 resolved 를 다시 계산한다 (SWE-bench 의 정의):
    패치가 적용됐고 FAIL_TO_PASS · PASS_TO_PASS 에 실패가 하나도 없을 때만 해결이다. 두 목록의 시험 수는 입력 (`instance_dict`) 과 같아야 한다
    (하니스가 목록을 잃으면 실패 0 으로 통과한다). 패치가 적용된 행 수를 돌려준다."""
    G = [x for x in T["rows"] if x["graded"] == "ok"]; miss = []; diff = []; nots = []; cnt = []; rec = []; applied = 0
    for x in G:
        rep = find_report(x["pdir"], x["iid"])
        if rep is None: miss.append(x["iid"]); continue
        ok = rep.get("patch_successfully_applied") is True; applied += ok; x["applied"] = ok
        if (rep.get("resolved") is True) != x["raw_res"]: diff.append(x["iid"])
        if expect["tests_status"] == "any": continue
        ts = rep.get("tests_status")
        if x["iid"] not in expected or (ok and not isinstance(ts, dict)): nots.append(x["iid"]); continue
        n = lambda key, w: len(((ts or {}).get(key) or {}).get(w) or [])
        ff, pf = n("FAIL_TO_PASS", "failure"), n("PASS_TO_PASS", "failure"); got = (n("FAIL_TO_PASS", "success") + ff, n("PASS_TO_PASS", "success") + pf)
        if ok and got != expected[x["iid"]]: cnt.append(f"{x['iid']} (보고서 {got} · 입력 {expected[x['iid']]})")
        if (ok and ff == 0 and pf == 0) != (rep.get("resolved") is True): rec.append(x["iid"])
    print(f"  채점 보고서 {T['tag']}: 채점된 행 {len(G)} · 보고서 {len(G) - len(miss)} · 패치 적용 {applied} · resolved 어긋남 {len(diff)}"
          + ("" if expect["tests_status"] == "any" else f" · 시험 결과 없음 {len(nots)} · 시험 수 어긋남 {len(cnt)} · 재계산 어긋남 {len(rec)}"))
    if miss: problems.append(f"{T['tag']}: ⑩ 채점 보고서를 찾지 못한 채점 행 {len(miss)} 개 (예: {miss[0]})")
    if diff: problems.append(f"{T['tag']}: ⑩ 행의 resolved 가 채점 보고서와 다른 행 {len(diff)} 개 (예: {diff[0]})")
    if nots: problems.append(f"{T['tag']}: ⑩ 채점 보고서에 시험 결과가 없거나 입력에 시험 목록이 없는 행 {len(nots)} 개 (예: {nots[0]})")
    if cnt: problems.append(f"{T['tag']}: ⑩ 채점 보고서의 시험 수가 입력과 다른 행 {len(cnt)} 개 (예: {cnt[0]})")
    if rec: problems.append(f"{T['tag']}: ⑩ 시험 결과로 다시 계산한 resolved 가 보고서와 다른 행 {len(rec)} 개 (예: {rec[0]})")
    return applied


def ctrl_snap(ctx, tag):
    """대조 실행 (정답 패치 · 음성 · 재채점) 의 실행 환경 기록을 읽어 ctx 에 모은다."""
    if ctx["a"].no_snap: ctx["lacking"].add("실행 환경 기록 대조 없음")
    elif tag not in ctx["ctrl_snaps"]: ctx["ctrl_snaps"][tag] = read_snap(ctx["a"].snap_dir, tag, None, ctx["problems"], kind="ctrl")


def check_regrade(ctx, T, rtag, tasks):
    """⑩ — `make_swe_verified_controls.py regrade` 로 만든 재채점 실행 (이 실행이 낸 패치를 정답 패치 자리에 넣어 CPU 로 다시 채점) 과 대조한다."""
    problems = ctx["problems"]
    if not os.path.exists(f"{ctx['a'].root}/{rtag}/rollouts.jsonl"):
        problems.append(f"{T['tag']}: ⑩ 재채점 실행 {rtag} 의 rollouts.jsonl 이 없다"); return
    R = load_tag(ctx["a"].root, rtag, tasks, ctx["expect"], problems, "golden"); ctrl_snap(ctx, rtag); check_reports(R, problems, ctx["expected"], ctx["expect"])
    reg = {x["idx"]: (x["iid"], x["raw_res"], x["graded"] == "ok", x["patch_text"], x["golden"]) for x in R["rows"]}
    src = [x for x in T["rows"] if x["has_patch_text"]]; same = 0; diff = []; miss = []; other = []; rung = []; ung = ung_res = 0
    for i, x in enumerate(src):     # 재채점 입력의 i 번째 행 (`_ng_task_index` = i) = 이 실행의 rollouts.jsonl 에서 패치가 있는 i 번째 행
        g = reg.get(i)
        if g is None or not g[4] or g[0] != x["iid"]: miss.append(x["iid"])            # 구조 어긋남 — 행이 없거나 다른 과제거나 정답 패치 모드가 아니다
        elif g[3].rstrip("\n") != x["patch_text"].rstrip("\n"): other.append(x["iid"])   # 정답 패치 모드의 행은 채점한 패치를 `model_patch` 에 그대로 남긴다 (실제 138/138)
        elif x["graded"] != "ok": ung += 1; ung_res += bool(g[2] and g[1])              # 원래 채점이 끝나지 않은 행 — 견줄 원래 결과가 없다 (그 행은 이미 무효 · 의심 행이다, ⑬)
        elif not g[2]: rung.append(x)                                                   # 재채점 쪽이 끝나지 않았다 (채점 시간 초과 등)
        elif g[1] == x["raw_res"]: same += 1
        else: diff.append(x)
    flips = diff + rung; allow = max(REGRADE_FLIP_MIN, math.ceil(LIM["regrade_flip"] * len(src)))
    for x in flips: x["unstable"] = True    # 어느 채점이 맞는지 모른다 — 민감도 비교 ⑯ 에서 의심 행으로 둔다 (풀었든 아니든)
    print(f"  재채점 {T['tag']} ← {rtag}: 패치가 있는 행 {len(src)} · 같음 {same} · 다름 {len(diff)} · 재채점 미완료 {len(rung)} (둘의 합 허용 {allow}) · 원래 채점 미완료 {ung} (그중 재채점은 해결 {ung_res}) · "
          f"결과 없음 {len(miss)} · 재채점 행 {len(reg)}" + (f" — 뒤집힌 행: {', '.join(x['iid'] + ('→' + str(not x['raw_res']) if x in diff else '→미완료') for x in flips[:6])}" if flips else ""))
    if len(flips) > allow:
        problems.append(f"{T['tag']}: ⑩ 재채점이 원래 채점과 다른 행 {len(diff)} 개 · 재채점이 끝나지 않은 행 {len(rung)} 개 — 합 {len(flips)} > 허용 {allow} (예: {flips[0]['iid']}) — 채점이 불안정하다")
    if miss: problems.append(f"{T['tag']}: ⑩ 재채점 결과가 없는 행 {len(miss)} 개 (예: {miss[0]}) — 재채점이 끝나지 않았거나 다른 실행의 재채점이다")
    if other: problems.append(f"{T['tag']}: ⑩ 재채점한 패치가 이 실행이 낸 패치와 다른 행 {len(other)} 개 (예: {other[0]}) — 다른 실행의 재채점이거나 순서가 어긋났다")
    if len(reg) != len(src): problems.append(f"{T['tag']}: ⑩ 재채점 행 수 {len(reg)} ≠ 패치가 있는 행 {len(src)}")


def load_ctrl(ctx, spec, tasks, mode, extra_ok=False):
    """⑪ — 정답 패치 검증 (golden) 또는 음성 대조 (noop). 여러 실행에 나눠 돌릴 수 있다. {과제: 그 과제의 행들} 과 기대와 다른 과제의 집합을 돌려준다 (golden: 실패, noop: 통과)."""
    if not spec:
        return None, None
    problems = ctx["problems"]; by = {}; name = "정답 패치 검증" if mode == "golden" else "음성 대조"
    for tag in spec.split(","):
        T = load_tag(ctx["a"].root, tag, tasks, ctx["expect"], problems, mode, extra_ok=extra_ok); ctrl_snap(ctx, tag); check_reports(T, problems, ctx["expected"], ctx["expect"])
        for x in T["rows"]:
            by.setdefault(x["iid"], []).append(x)
    missing = [t for t in tasks if t not in by]
    if missing: problems.append(f"⑪ {name}: 덮지 않은 과제 {len(missing)} 개 (예: {missing[0]})")
    ung = [t for t in tasks if t in by and any(x["graded"] != "ok" for x in by[t])]
    if len(ung) > LIM["ctrl_ungraded"] * len(tasks): problems.append(f"⑪ {name}: 채점이 끝나지 않은 과제 {len(ung)} 개 > {LIM['ctrl_ungraded']:.0%} (예: {ung[0]})")
    elif ung: print(f"{name}: 채점이 끝나지 않은 과제 {len(ung)} 개 ({LIM['ctrl_ungraded']:.0%} 이하 — 목록으로 내고 보조 값에서 뺀다): {', '.join(ung[:8])}")
    if mode == "golden":
        odd = sorted(t for t in tasks if t in by and not all(x["res"] for x in by[t])); word = "실패"
    else:
        odd = sorted(t for t in tasks if t in by and any(x["res"] for x in by[t])); word = "고치지 않았는데 통과"
        if len(odd) > LIM["noop_pass"] * len(tasks): problems.append(f"⑪ 음성 대조에서 통과한 과제 {len(odd)} 개 > {LIM['noop_pass']:.0%} — 채점기가 패치를 보지 않는다")
    ok = len(tasks) - len(missing) - len(odd)
    print(f"{name}: 과제 {len(tasks) - len(missing)}/{len(tasks)} · " + (f"통과 {ok} · 실패 {len(odd)}" if mode == "golden" else f"통과 {len(odd)}") + (f" — {word}: {', '.join(odd[:12])}{' …' if len(odd) > 12 else ''}" if odd else ""))
    return by, set(odd) | set(ung)


def paired(sa, sb, tasks, label, alpha=0.05):
    common = [t for t in tasks if sa["per"][t][1] > 0 and sb["per"][t][1] > 0]
    fa = lambda t: sa["per"][t][0] / sa["per"][t][1]; fb = lambda t: sb["per"][t][0] / sb["per"][t][1]
    if not common:   # 짝이 하나도 없으면 차이를 낼 수 없다 — 부르는 쪽이 판정 불가로 처리한다
        print(f"{label}: 짝 과제 0/{len(tasks)} — 차이를 낼 수 없다"); return None
    d = [fb(t) - fa(t) for t in common]; m, lo, hi = boot(d, alpha)
    up = sum(x > 0 for x in d); dn = sum(x < 0 for x in d)
    extra = f" · McNemar p = {mcnemar_p(dn, up):.3f}" if all(sa["per"][t][1] == 1 and sb["per"][t][1] == 1 for t in common) else ""
    print(f"{label}: {m:+.2%} ({1 - alpha:.1%} {lo:+.2%} ~ {hi:+.2%}) · 짝 과제 {len(common)}/{len(tasks)} · 더 푼 과제 {up} · 덜 푼 과제 {dn} · 같은 과제 {len(d) - up - dn}{extra}")
    return m, lo, hi


def sens_paired(MA, MB, sa, sb, tasks):
    """⑯ 민감도 비교 (머리말 ⑯) — 표지 있는 의심 행 (`marked`) 을 바꾸거나 뺀 네 비교와 표지 없는 빈 패치 수의 차이. 판정은 `cmd_compare` 가 낸다.
    B 쪽 대체: B 의 의심 행과 없는 행을 그 과제의 A 해결률 (주 비교의 값) 로 바꿔 넣는다 — "B 가 낮다" 가 B 실행의 고장 때문이 아닌가.
    A 쪽 대체: A 의 의심 행을 그 과제의 B 해결률로 — "B 가 높다" 가 기준 실행의 고장 때문이 아닌가.
    반대쪽의 의심 행은 주 비교 그대로 둔다 (그쪽을 올리면 주장이 더 세져 보수적이지 않다). 상대편에 유효 행이 없는 과제는 뺀다.
    상하한은 의심 행을 전부 B 에 불리하게 · 유리하게 둔 값이다 (적기만 한다). {방향: (차이, 하한, 상한, 바꾼 행 수)} 를 돌려준다."""
    rate = lambda S, t: S["per"][t][0] / S["per"][t][1]
    def one(M, other, pred=suspect):
        n = M["k"] * len(M["tags"]); out = {}; moved = 0
        for t in tasks:
            if other["per"][t][1] == 0: continue
            rows = M["by"].get(t, []); clean = [x for x in rows if not pred(x)]; slots = max(n, len(rows)); u = slots - len(clean); moved += u
            out[t] = (sum(x["res"] for x in clean) + u * rate(other, t)) / slots
        return out, moved
    b_imp, ub = one(MB, sa, marked); a_imp, ua = one(MA, sb, marked); nan = (float("nan"),) * 3
    dB = [b_imp[t] - rate(sa, t) for t in tasks if t in b_imp]; dA = [rate(sb, t) - a_imp[t] for t in tasks if t in a_imp]
    rB = boot(dB) if dB else nan; rA = boot(dA) if dA else nan
    bm, ubm = one(MB, sa, suspect); am, uam = one(MA, sb, suspect)   # 참고 — 표지 없는 빈 패치 행까지 바꾼 값. 빈 패치는 대부분 모델의 행동이라 바꾼 쪽이 늘 올라간다 — 판정에는 쓰지 않는다
    dBm = [bm[t] - rate(sa, t) for t in tasks if t in bm]; dAm = [rate(sb, t) - am[t] for t in tasks if t in am]
    rBm = boot(dBm) if dBm else nan; rAm = boot(dAm) if dAm else nan
    def cc(M):   # 의심 행을 뺀 과제별 해결률 — 남는 행이 없는 과제는 짝에서 빠진다 (의심 행이 없었다면 그 과제의 다른 행과 같았을 것이라는 가정)
        out = {}
        for t in tasks:
            clean = [x for x in M["by"].get(t, []) if not marked(x)]
            if clean: out[t] = sum(x["res"] for x in clean) / len(clean)
        return out
    bc, ac = cc(MB), cc(MA)
    dBc = [bc[t] - rate(sa, t) for t in tasks if t in bc and sa["per"][t][1] > 0]; dAc = [rate(sb, t) - ac[t] for t in tasks if t in ac and sb["per"][t][1] > 0]
    rBc = boot(dBc) if dBc else nan; rAc = boot(dAc) if dAc else nan
    na = MA["k"] * len(MA["tags"]); nb = MB["k"] * len(MB["tags"]); dlo = []; dhi = []
    for t in tasks:
        ra = [x for x in MA["by"].get(t, []) if not suspect(x)]; rb = [x for x in MB["by"].get(t, []) if not suspect(x)]
        ka = sum(x["res"] for x in ra); kb = sum(x["res"] for x in rb); ea = max(na, len(MA["by"].get(t, []))); eb = max(nb, len(MB["by"].get(t, [])))
        dlo.append(kb / eb - (ka + ea - len(ra)) / ea); dhi.append((kb + eb - len(rb)) / eb - ka / ea)
    bl = boot(dlo); bh = boot(dhi)
    print("민감도 비교 ⑯ 의 \"표지 있는 의심 행\" 에는 편집했는데 빈 패치 행 (마지막 편집 뒤에 되돌림 없음) 도 든다 (검토 5 차 N1)")
    print(f"민감도 비교 ⑯ — B 의 표지 있는 의심 행 {ub} 개를 그 과제의 A 해결률로: {rB[0]:+.2%} (95% {rB[1]:+.2%} ~ {rB[2]:+.2%}) · 과제 {len(dB)} | "
          f"A 의 표지 있는 의심 행 {ua} 개를 그 과제의 B 해결률로: {rA[0]:+.2%} (95% {rA[1]:+.2%} ~ {rA[2]:+.2%}) · 과제 {len(dA)}")
    print(f"  상하한 (판정에 쓰지 않는다) — 의심 행을 전부 B 에 불리하게 {bl[0]:+.2%} (95% {bl[1]:+.2%} ~ {bl[2]:+.2%}) · 전부 B 에 유리하게 {bh[0]:+.2%} (95% {bh[1]:+.2%} ~ {bh[2]:+.2%})")
    print(f"  참고 (판정에 쓰지 않는다) — 표지 없는 빈 패치 행까지 바꾸면 (모델의 행동이 섞여 바꾼 쪽이 올라간다): B 의 {ubm} 개 → {rBm[0]:+.2%} (95% {rBm[1]:+.2%} ~ {rBm[2]:+.2%}) | A 의 {uam} 개 → {rAm[0]:+.2%} (95% {rAm[1]:+.2%} ~ {rAm[2]:+.2%})")
    print(f"  표지 있는 의심 행을 빼고 — B 의 것을 뺀 과제별 해결률로: {rBc[0]:+.2%} (95% {rBc[1]:+.2%} ~ {rBc[2]:+.2%}) · 과제 {len(dBc)} | A 의 것을 뺀 과제별 해결률로: {rAc[0]:+.2%} (95% {rAc[1]:+.2%} ~ {rAc[2]:+.2%}) · 과제 {len(dAc)}")
    rowsA = [x for t in tasks for x in MA["by"].get(t, [])]; rowsB = [x for t in tasks for x in MB["by"].get(t, [])]
    eA = sum(bool(x["empty_clean"]) for x in rowsA); eB = sum(bool(x["empty_clean"]) for x in rowsB)
    ex = (eB / max(1, len(rowsB)) - eA / max(1, len(rowsA)), eA, len(rowsA), eB, len(rowsB))
    print(f"  표지 없는 빈 패치의 수 — A {eA}/{len(rowsA)} · B {eB}/{len(rowsB)} · 비율 차이 (B − A) {ex[0]:+.2%} — 많은 쪽의 초과분이 전부 풀었을 행의 패치가 조용히 빈 것이라는 최악의 가정이면 "
          f"주 비교가 그만큼 옮겨진다 (판정의 종류가 그래도 같아야 한다)")
    return {"B": rB + (ub,), "A": rA + (ua,), "Bm": rBm + (ubm,), "Am": rAm + (uam,), "Bc": rBc + (len(dBc),), "Ac": rAc + (len(dAc),), "ex": ex}


def parse_regrade(spec):
    out = {}
    for part in (spec or "").split(","):
        if part:
            t, r = part.split(":", 1); out[t] = r
    return out


def finish(problems, verdict, custom, lacking=(), hold=False):
    """종료 코드: 0 = SV1 판정 · 4 = SV1 판정 "보류" (⑯) · 2 = 판정 불가 (고장 또는 조건 어긋남) · 3 = 값은 냈지만 SV1 판정이 아니다 (빠진 대조가 있거나 기대 조건을 인자로 바꿨다)."""
    why = (["--expect 로 기대 조건을 바꿨다"] if custom else []) + sorted(lacking)
    tail = f" [SV1 판정 아님 — {' · '.join(why)}]" if why else ""
    if problems:
        print("판정: 판정 불가 — 고장 또는 조건 어긋남" + tail); [print("  !", p) for p in problems]
        return 2
    print("판정: " + verdict + tail)
    return 3 if why else 4 if hold else 0


def run_checks(ctx, M, tasks, smoke=False, fleet=True, expect_snap=None):
    """모델 하나의 실행마다 로그 · 환경 기록 · 채점 보고서 · 재채점을 본다. (조건, 체크포인트, 환경 기록, 패치가 적용된 행 수) 를 돌려준다. 빠진 대조는 ctx["lacking"] 에 쌓는다."""
    a = ctx["a"]; problems = ctx["problems"]; conds = {}; cks = {}; snaps = {}; applied = 0; rg = parse_regrade(a.regrade)
    dup = sorted(r for r, c in collections.Counter(rg.values()).items() if c > 1)
    if dup and not ctx.get("regrade_dup"): ctx["regrade_dup"] = True; problems.append(f"⑩ 같은 재채점 실행을 두 실행에 줬다 ({', '.join(dup)}) — 재채점은 실행마다 따로 한다")
    for T in M["runs"]:
        cond, ck = check_logs(a.root, T, M["k"], a.input, ctx["expect"], problems, smoke=smoke, engine_ok=set(a.engine_ok), lacking=ctx["lacking"], fleet=fleet)
        if cond is not None: conds[T["tag"]] = cond; cks[T["tag"]] = ck
        if a.no_snap: ctx["lacking"].add("실행 환경 기록 대조 없음")
        else: snaps[T["tag"]] = read_snap(a.snap_dir, T["tag"], ck, problems, expect_snap=expect_snap)
        applied += check_reports(T, problems, ctx["expected"], ctx["expect"])
        if T["tag"] in rg: check_regrade(ctx, T, rg[T["tag"]], tasks)
        else: ctx["lacking"].add("재채점 대조 없음")
    return conds, cks, snaps, applied


def new_ctx(a, expect, problems):
    return dict(a=a, expect=expect, problems=problems, expected=read_expected(a.input), ctrl_snaps={}, lacking=set())


def cmd_single(a, expect, custom):
    """smoke · check — 실행 하나."""
    smoke = a.cmd == "smoke"; k = 1 if smoke else a.k
    tasks = read_tasks(a.input); problems = []; ctx = new_ctx(a, expect, problems)
    print(f"입력 {a.input} · 과제 {len(tasks)} · 반복 {k} · sha256 {hashlib.sha256(open(a.input, 'rb').read()).hexdigest()[:16]}")
    M = load_model(a.root, a.tag, tasks, k, expect, problems)
    if len(M["tags"]) != 1: problems.append("실행 하나만 준다 (tag1+tag2 는 compare 에서)")
    M["small"] = smoke
    conds, cks, snaps, applied = run_checks(ctx, M, tasks, smoke=smoke)
    snap_checks(snaps, ctx["ctrl_snaps"], tasks, problems)
    s = summarize(M, tasks, problems)
    for h_ in s["hs"]: ctx["lacking"].update(h_["flags"])
    if not smoke:
        return finish(problems, f"실행 유효 — 행 {len(s['X'])} · 해결 {sum(x['res'] for x in s['X'])}", custom, ctx["lacking"])
    if s["h"]["invalid"]: problems.append(f"스모크 — 무효 행 {s['h']['invalid']} 개 (0 이어야 한다)")
    noexec = sum(x["executed"] == 0 for x in s["X"])
    if noexec: problems.append(f"스모크 — 결과가 돌아온 도구 호출이 없는 행 {noexec} 개")
    pat = [x for x in s["X"] if x["patch"]]
    if not pat: problems.append("스모크 — 패치를 낸 행이 없다 (패치 추출 · 채점 경로를 확인하지 못했다)")
    ung = sum(x["graded"] != "ok" for x in pat)
    if ung: problems.append(f"스모크 — 패치를 냈는데 채점되지 않은 행 {ung} 개 (채점 컨테이너가 죽었거나 시간 · 메모리 초과)")
    if pat and not applied: problems.append("스모크 — 채점 보고서에서 패치가 적용된 행이 없다 (패치 전달 경로를 확인하지 못했다)")
    le = [x["iid"] for x in s["X"] if x["lost_edit"]]; lt = [x["iid"] for x in s["X"] if x["lost_edit"] and x["tb"]]; af = [x["iid"] for x in s["X"] if x.get("applied") is False]
    if lt: problems.append(f"스모크 — /testbed 를 고치고 패치가 빈 행 {len(lt)} 개 (예: {lt[0]}) — 패치는 /workspace 사본에서 뽑는다. 모델이 /testbed 를 고치는 버릇이면 본 측정 전에 보고한다")
    elif len(le) >= 2: problems.append(f"스모크 — 편집에 성공하고 되돌리지 않았는데 패치가 빈 행 {len(le)} 개 (예: {le[0]}) — 패치 추출 경로를 본다 (과거 실행의 바닥은 0.5 ~ 2.1%)")
    elif le: print(f"  스모크 참고: 편집했는데 패치가 빈 행 1 개 ({le[0]}) — 과거 실행의 바닥 (0.5 ~ 2.1%) 안이다. 대화를 열어 본다")
    if af: problems.append(f"스모크 — 채점 보고서에서 패치 적용이 실패한 행 {len(af)} 개 (예: {af[0]})")
    sk = [x["iid"] for x in s["X"] if x.get("skipped") or x.get("notraj")]; sl = [x["iid"] for x in s["X"] if x.get("seen_lost")]
    if len(sk) >= 2: problems.append(f"스모크 — OpenHands 가 건너뛰었거나 궤적 출력이 없는 행 {len(sk)} 개 (예: {sk[0]}) — 런타임 오류 뒤 재시도가 빈 패치로 끝났다 (과거 실행의 바닥은 0.2 ~ 1.9%)")
    elif sk: print(f"  스모크 참고: OpenHands 가 건너뛰었거나 궤적 출력이 없는 행 1 개 ({sk[0]}) — 과거 실행의 바닥 (0.2 ~ 1.9%) 안이다. 에이전트 로그를 열어 본다")
    if sl: problems.append(f"스모크 — 에이전트의 마지막 git 관찰에는 고친 것이 보였는데 패치가 빈 행 {len(sl)} 개 (예: {sl[0]}) — 패치 추출 경로를 본다 (과거 실행의 바닥은 3/1,797)")
    return finish(problems, f"스모크 통과 — 행 {len(s['X'])} · 패치 {len(pat)} · 적용 {applied} · 해결 {sum(x['res'] for x in s['X'])} (해결 수는 판정에 쓰지 않는다)", custom, ctx["lacking"])


def patch_files(text):
    return set(re.findall(r"(?m)^diff --git a/(\S+) b/", text or ""))


def cmd_stub(a, expect, custom):
    """stub — 가짜 모델 대조 C7 (`tools/sv1_stub_model.py`) 의 판정. 에이전트 경로 (컨테이너 기동 → 도구 실행 → 패치 추출 → 채점) 가 Verified 이미지에서 맞게 이어지는가.
    mix: 과제 순번이 짝수면 가짜 모델이 정답 패치를 적용한다 → 뽑힌 패치의 파일 집합이 정답 패치와 같고 채점 결과가 같은 과제의 정답 패치 검증 (--golden) 과 같아야 한다.
         홀수면 아무것도 고치지 않는 파일 하나를 만든다 → 패치는 그 파일뿐이고 적용됐으며 해결이 아니어야 한다.
    memhog: 메모리를 계속 잡는 명령 → 모든 행이 컨테이너 메모리 상한에서 종료돼야 한다 (`oom_killed`), 노드 중단 조건은 걸리지 않아야 한다."""
    tasks = read_tasks(a.input); problems = []; ctx = new_ctx(a, expect, problems); expect = dict(expect, model_cfg="alpha_vllm_model_swe_8k.yaml"); ctx["expect"] = expect
    print(f"입력 {a.input} · 과제 {len(tasks)} · 가짜 모델 대조 ({a.mode}) · sha256 {hashlib.sha256(open(a.input, 'rb').read()).hexdigest()[:16]}")
    M = load_model(a.root, a.tag, tasks, 1, expect, problems); a.regrade = None
    M["scripted"] = True
    conds, cks, snaps, applied = run_checks(ctx, M, tasks, smoke=True, fleet=False, expect_snap=dict(EXPECT_SNAP, STUB="1")); ctx["lacking"].discard("재채점 대조 없음")
    rows = {x["iid"]: x for x in M["runs"][0]["rows"]}; mem = int(expect["mem_mb"])
    if a.mode == "memhog":
        s = summarize(M, tasks, [])   # 건강 지표의 임계는 걸지 않는다 (전 행이 메모리 초과여야 한다)
        bad = [t for t in tasks if t not in rows or not (rows[t]["oom"] and rows[t]["kind"] == "oom" and not rows[t]["res"])]
        if bad: problems.append(f"가짜 모델 (memhog) — 컨테이너 메모리 상한에서 종료되지 않은 과제 {len(bad)} 개 (예: {bad[0]})")
        low = [t for t in tasks if t in rows and rows[t]["peak"] < 0.9 * mem]
        if low: problems.append(f"가짜 모델 (memhog) — 최대 메모리가 상한의 90% ({0.9 * mem:.0f} MB) 에 못 미친 과제 {len(low)} 개 (예: {low[0]} {rows[low[0]]['peak']:.0f} MB) — 감시가 아니라 다른 이유로 끝났다")
        snap_checks(snaps, {}, tasks, problems)
        return finish(problems, f"가짜 모델 대조 (memhog) 통과 — {len(tasks)} 과제 전부 메모리 상한에서 종료 · 최대 {max([x['peak'] for x in rows.values()] or [0]):.0f} MB", custom, ctx["lacking"])
    gby, gf = load_ctrl(ctx, a.golden, tasks[::2], "golden", extra_ok=True)
    if gby is None: problems.append("가짜 모델 (mix) — --golden 이 없다 (짝수 순번 과제의 정답 패치 검증과 대조한다)"); gby = {}
    snap_checks(snaps, ctx["ctrl_snaps"], tasks, problems); s = summarize(M, tasks, problems)
    gold = {}
    for line in open(a.input):
        m = json.loads(line)["responses_create_params"]["metadata"]; d = m["instance_dict"]; d = json.loads(d) if isinstance(d, str) else d; gold[m["instance_id"]] = d.get("patch")
    same = 0
    for i, t in enumerate(tasks):
        x = rows.get(t)
        if x is None: problems.append(f"가짜 모델 — 행이 없는 과제 {t}"); continue
        if x["executed"] == 0: problems.append(f"가짜 모델 — 도구 호출이 실행되지 않은 과제 {t}")
        if not x["patch"] or x["graded"] != "ok": problems.append(f"가짜 모델 — 패치가 없거나 채점되지 않은 과제 {t} (패치 {x['patch']} · {x['graded']})"); continue
        rep = find_report(x["pdir"], t) or {}
        if rep.get("patch_successfully_applied") is not True: problems.append(f"가짜 모델 — 채점 보고서에서 패치가 적용되지 않은 과제 {t}")
        if i % 2 == 0:
            if patch_files(x["patch_text"]) != patch_files(gold[t]): problems.append(f"가짜 모델 — 뽑힌 패치의 파일 집합이 정답 패치와 다른 과제 {t} ({sorted(patch_files(x['patch_text']))[:3]} 대 {sorted(patch_files(gold[t]))[:3]})")
            g = gby.get(t)
            if g and x["res"] != all(r["res"] for r in g): problems.append(f"가짜 모델 — 에이전트 경로의 채점 ({x['res']}) 이 같은 과제의 정답 패치 검증 ({all(r['res'] for r in g)}) 과 다르다: {t}")
            elif g: same += 1
        else:
            if patch_files(x["patch_text"]) != {"sv1_noop_control.txt"}: problems.append(f"가짜 모델 — 아무것도 고치지 않은 과제의 패치가 표지 파일 하나가 아니다: {t} ({sorted(patch_files(x['patch_text']))[:3]})")
            if x["res"]: problems.append(f"가짜 모델 — 아무것도 고치지 않았는데 해결로 채점된 과제 {t}")
    n_even = len(tasks[::2]); solved = sum(rows[t]["res"] for t in tasks[::2] if t in rows)
    return finish(problems, f"가짜 모델 대조 (mix) 통과 — 정답 패치를 적용한 {n_even} 과제: 해결 {solved} · 정답 패치 검증과 같음 {same}/{n_even} | 고치지 않은 {len(tasks) - n_even} 과제: 해결 0", custom, ctx["lacking"])


def cmd_compare(a, expect, custom):
    tasks = read_tasks(a.input); problems = []; ctx = new_ctx(a, expect, problems); lacking = ctx["lacking"]
    print(f"입력 {a.input} · 과제 {len(tasks)} · 반복 {a.k} · sha256 {hashlib.sha256(open(a.input, 'rb').read()).hexdigest()[:16]}")
    MA = load_model(a.root, a.a, tasks, a.k, expect, problems); MB = load_model(a.root, a.b, tasks, a.k, expect, problems)
    if set(MA["tags"]) & set(MB["tags"]): problems.append(f"① 같은 실행이 A 와 B 에 모두 있다 ({sorted(set(MA['tags']) & set(MB['tags']))})")
    ca, cka, sna, _ = run_checks(ctx, MA, tasks); cb, ckb, snb, _ = run_checks(ctx, MB, tasks)
    allc = {**ca, **cb}
    if allc:
        first = next(iter(allc)); print("실행 조건 (" + first + "): " + " ".join(f"{k}={v}" for k, v in allc[first].items()))
    same_everywhere(allc, "실행 조건이", problems)
    sigs = {T["tag"]: next(iter(T["sigs"])) for M in (MA, MB) for T in M["runs"] if len(T["sigs"]) == 1}
    if len(set(sigs.values())) > 1:
        first = next(iter(sigs)); ref = json.loads(sigs[first])
        for tag, sg in sigs.items():
            d = {k: (v, r) for k, v, r in zip(SIG_KEYS, json.loads(sg), ref) if v != r}
            if d: problems.append(f"{tag}: ④ 행의 실행 설정이 {first} 와 다르다 (값, 기준) {json.dumps(d, ensure_ascii=False, default=str)[:500]}")
    for nm, cks in ((MA["name"], cka), (MB["name"], ckb)):
        if len(set(cks.values())) > 1: problems.append(f"{nm}: ⑦ 합친 실행의 체크포인트가 서로 다르다 {sorted(map(str, set(cks.values())))}")
    if set(cka.values()) & set(ckb.values()): problems.append(f"⑦ 두 모델의 체크포인트가 같다: {sorted(map(str, set(cka.values()) & set(ckb.values())))}")
    print("체크포인트: A " + " · ".join(sorted(map(str, set(cka.values())))) + " | B " + " · ".join(sorted(map(str, set(ckb.values())))))
    _, gf = load_ctrl(ctx, a.golden, tasks, "golden"); _, nf = load_ctrl(ctx, a.noop, tasks, "noop")
    snap_checks({**sna, **snb}, ctx["ctrl_snaps"], tasks, problems)
    excl = (gf or set()) | (nf or set())
    sa = summarize(MA, tasks, problems, excl); sb = summarize(MB, tasks, problems, excl)
    holds = diff_checks(sa["h"], sb["h"], "A", "B", "⑮", problems)
    for h_ in sa["hs"] + sb["hs"]: lacking.update(h_["flags"])
    for key, name in INFRA_T:   # 참고 — B 의 기동 시간이 기준 실행들의 범위 밖인가 (모델과 무관한 지표. 판정에는 쓰지 않는다)
        av = [h["med"][key] for h in sa["hs"] if h["med"][key] is not None]; bv = [h["med"][key] for h in sb["hs"] if h["med"][key] is not None]
        if len(av) >= 2 and bv and not (min(av) <= min(bv) and max(bv) <= max(av)):
            print(f"  참고: B 의 {name} 중앙 ({' · '.join(f'{v:.1f}' for v in bv)} 초) 이 A 실행들의 범위 ({min(av):.1f} ~ {max(av):.1f} 초) 밖이다")
    for flag, spec, M_, s_ in (("aa", a.aa, MA, sa), ("bb", a.bb, MB, sb)):   # ⑫ — 같은 체크포인트를 두 번 잰 실행 쌍 (A 와 B 각각)
        if not spec: continue
        t1, t2 = spec.split(","); idx = {T["tag"]: i for i, T in enumerate(M_["runs"])}
        if t1 not in idx or t2 not in idx or t1 == t2:
            problems.append(f"⑦ --{flag} 의 두 실행 ({t1}, {t2}) 은 --{flag[0]} 로 합친 서로 다른 두 실행이어야 한다")
        else:
            sub = lambda t: dict(per={x: (sum(r["res"] for r in M_["by"].get(x, []) if r["valid"] and r["tag"] == t), sum(r["valid"] for r in M_["by"].get(x, []) if r["tag"] == t)) for x in tasks})
            pr = paired(sub(t1), sub(t2), tasks, f"같은 모델 대조 {t2} − {t1}", alpha=CAP_Q)   # 검토 5 차 N2 — 95% 구간이면 건강한 묶음의 10 ~ 14% 가 여기서 판정 불가가 된다
            if pr is None: problems.append(f"⑫ 같은 체크포인트의 두 실행 ({t1}, {t2}) 에 짝 과제가 없다"); pr = (0.0, 0.0, 0.0)
            m, lo, hi = pr
            if lo > 0 or hi < 0: problems.append(f"⑫ 같은 체크포인트의 두 실행이 구분된다 ({m:+.2%}, {1 - CAP_Q:.1%} {lo:+.2%} ~ {hi:+.2%}) — {'기준' if flag == 'aa' else 'B 의 측정'}이 불안정하다")
            diff_checks(s_["hs"][idx[t1]], s_["hs"][idx[t2]], t1, t2, "⑫", problems, same=True)
    pr = paired(sa, sb, tasks, f"B − A ({MB['name']} − {MA['name']})")
    if pr is None: problems.append("② 두 모델 모두 유효 행이 있는 과제가 없다"); pr = (float("nan"), float("nan"), float("nan"))
    m, lo, hi = pr
    if excl:
        paired(sa, sb, [t for t in tasks if t not in excl], "  보조 — 정답 패치 · 음성 대조에 걸린 과제를 빼고")
    sens = sens_paired(MA, MB, sa, sb, tasks)
    cls = lambda lo_, hi_: 1 if lo_ > 0 else -1 if hi_ < 0 else 0   # NaN 이면 0 (주 비교가 NaN 이면 위에서 판정 불가다)
    c0 = cls(lo, hi); word = {1: "B 가 높다", -1: "B 가 낮다", 0: "구분 안 됨"}; low, high = c0 < 0, c0 > 0
    xr = sens["ex"][0]   # 표지 없는 빈 패치 비율의 차이 (B − A). B 에 더 많으면 B 를 올리고 A 에 더 많으면 A 를 올린다 — 어느 쪽이든 주 비교에 xr 을 더한 것이다
    sens["E"] = (m + xr, lo + xr, hi + xr, abs(sens["ex"][3] - sens["ex"][1]))
    how = {"B": "B 의 표지 있는 의심 행을 그 과제의 A 해결률로 바꾸면", "A": "A 의 표지 있는 의심 행을 그 과제의 B 해결률로 바꾸면", "Bc": "B 의 표지 있는 의심 행을 빼면", "Ac": "A 의 표지 있는 의심 행을 빼면",
           "E": f"표지 없는 빈 패치가 더 많은 쪽 ({'B' if xr > 0 else 'A'}) 의 초과분 ({abs(xr):.2%}) 이 전부 풀었을 행이었다면"}
    moved = [(key, sens[key]) for key in ("B", "A", "Bc", "Ac", "E") if cls(sens[key][1], sens[key][2]) != c0]   # ⑯ — 판정의 종류가 다섯 민감도 비교에서 모두 주 비교와 같아야 한다
    hold = bool(moved)
    for h_ in holds: print(f"  참고 (판정에 쓰지 않는다 — 빈 패치의 수 차이는 ⑯ ⓔ 의 최악 가정이, 편집했는데 빈 패치 행은 ⑯ ⓐ ~ ⓓ 가 행마다 본다): {h_}")
    if hold:
        why = [f"{how[key]} {word[cls(r[1], r[2])]} ({r[0]:+.2%}, 95% {r[1]:+.2%} ~ {r[2]:+.2%})" for key, r in moved]
        only_empty = all(key == "E" for key, _ in moved)
        verdict = (f"보류 — 주 비교 ({m:+.2%}, 95% {lo:+.2%} ~ {hi:+.2%}) 는 {word[c0]} 인데 " + " · ".join(why) + " — 인프라 의심 행이 차이를 만들었거나 가렸을 수 있다. 차이가 있다고도 없다고도 쓰지 않는다"
                   + (" (보류의 이유는 두 모델의 표지 없는 빈 패치 수 차이뿐이다 — 그것은 모델의 행동일 수 있다)" if only_empty else ""))
    else:
        verdict = (f"구분됨 — B 가 높다 ({m:+.2%})" if high else f"구분됨 — B 가 낮다 ({m:+.2%})" if low else f"구분 안 됨 ({m:+.2%}, 95% {lo:+.2%} ~ {hi:+.2%})")
    if gf is None: lacking.add("정답 패치 검증 없음")
    if nf is None: lacking.add("음성 대조 없음")
    if not a.aa: lacking.add("같은 모델 대조 없음")
    if not a.bb: lacking.add("B 반복 없음")   # B 를 한 번만 재면 B 실행에만 난 표지 없는 고장을 가를 대조가 없다 (검토 3 차 R1) — 값은 내지만 SV1 판정이 아니다
    return finish(problems, verdict, custom, lacking, hold=hold)


# ---------------------------------------------------------------- 자가 시험 (합성 실행에 고장을 하나씩 넣는다)
def _input(path, tasks):
    """합성 입력 — 과제마다 FAIL_TO_PASS 2 개 · PASS_TO_PASS 3 개와 정답 패치."""
    idd = lambda t: json.dumps({"instance_id": t, "FAIL_TO_PASS": json.dumps(["f1", "f2"]), "PASS_TO_PASS": json.dumps(["p1", "p2", "p3"]), "patch": "diff --git a/x.py b/x.py\n"})
    open(path, "w").write("".join(json.dumps({"responses_create_params": {"metadata": {"instance_id": t, "instance_dict": idd(t)}}}) + "\n" for t in tasks))


DEFAULT_EDIT_OBS = "The file /workspace/proj/x.py has been edited. (selftest)"
DEFAULT_GIT_OBS = "On branch main\nChanges not staged for commit:\n\tmodified:   x.py\n"   # 패치를 낸 행의 기본 대화는 git 증인으로 끝난다


def _mk(root, tag, tasks, solved, inp, ck, k=1, **o):
    d = f"{root}/{tag}"; os.makedirs(d); e = dict(EXPECT); e.update(o.get("cond", {})); mode_g = bool(o.get("golden") or o.get("noop"))
    rows = []
    for rep in range(k):
        for i, t in enumerate(tasks):
            out = [{"type": "reasoning"}, {"type": "function_call", "call_id": f"c{i}", "name": "str_replace_editor", "arguments": json.dumps({"command": "str_replace", "path": "/workspace/proj/x.py"})},
                   {"type": "function_call_output", "call_id": f"c{i}", "output": DEFAULT_EDIT_OBS},
                   {"type": "function_call", "call_id": f"g{i}", "name": "execute_bash", "arguments": json.dumps({"command": "cd /workspace/proj && git status"})},
                   {"type": "function_call_output", "call_id": f"g{i}", "output": DEFAULT_GIT_OBS}]
            res = t in solved[rep] if isinstance(solved, list) else t in solved
            ic = {"container": f"/sif/{EXPECT['image']}{t.replace('__', '_1776_')}.sif", "agent_max_turns": int(o.get("row_turns", 200)), "swebench_agent_timeout": 1800,
                  "apptainer_memory_limit_mb": 32768, "memory_watchdog_enabled": True, "resolved_agent_cls": "CodeActAgent", "verify_golden_patch": mode_g,
                  "resolved_system_prompt_template": "/gym/responses_api_agents/swe_agents/prompts/openhands/system_prompt.j2", "agent_framework_commit": "abc", "swebench_tests_timeout": o.get("tests_timeout", 1200),
                  "inference_params": {"temperature": 1.0, "top_p": 1.0}, "persistent_dir": f"{d}/pd/{rep}_{i}", "agent_run_id": f"{tag}-{rep}-{i}"}
            rows.append({"responses_create_params": {"metadata": {"instance_id": t}}, "response": {"output": out}, "reward": 1.0 if res else 0.0, "resolved": res, "patch_exists": True,
                         "model_patch": f"diff --git a/{NOOP_MARK} b/{NOOP_MARK}\n" if o.get("noop") else "diff --git a/x.py b/x.py\n",
                         "agent_timed_out": None, "oom_killed": None, "eval_oom_killed": None, "eval_timed_out": None, "agent_error_kind": None, "final_eval_time": 30.0, "final_eval_apptainer_spinup_time": 0.6,
                         "openhands_run_time": 600.0, "agent_peak_rss_mb": 1500.0, "_ng_task_index": i, "_ng_rollout_index": rep, "agent_ref": {"name": o.get("agent_ref", "swe_agents_val")}, "instance_config": ic,
                         "create_runtime_time": 5.0, "connect_to_runtime_time": 20.0, "initialize_runtime_time": 3.0, "generation_apptainer_spinup_time": 1.0, "total_command_exec_time": 4.0})
    if "mutate" in o: rows = o["mutate"](rows)
    for r in rows:   # 패치가 없는 행의 기본 대화에는 편집이 없다 (편집했는데 빈 패치는 고장을 넣는 쪽이 대화를 따로 준다)
        oo = r["response"]["output"]
        if not r.get("patch_exists") and len(oo) == 5 and oo[2].get("output") == DEFAULT_EDIT_OBS and oo[4].get("output") == DEFAULT_GIT_OBS:
            r["response"]["output"] = [{"type": "reasoning"}, {"type": "function_call", "call_id": oo[1]["call_id"]}, {"type": "function_call_output", "call_id": oo[1]["call_id"], "output": "ok"}]
    for j, r in enumerate(rows):   # 채점 보고서 — 고장을 넣은 뒤의 행에 맞춘다. o["report"](j, 행, 기본값) 이 dict 를 주면 그것을, None 을 주면 쓰지 않는다
        if not (r.get("patch_exists") and r.get("final_eval_time")): continue
        iid = r["responses_create_params"]["metadata"]["instance_id"]; ok = bool(r.get("resolved"))
        rep = {"resolved": ok, "patch_exists": True, "patch_successfully_applied": True,
               "tests_status": {"FAIL_TO_PASS": {"success": ["f1", "f2"] if ok else [], "failure": [] if ok else ["f1", "f2"]}, "PASS_TO_PASS": {"success": ["p1", "p2", "p3"], "failure": []}}}
        if "report" in o:
            rep = o["report"](j, r, dict(rep))
            if rep is None: continue
        pd = r["instance_config"]["persistent_dir"]; os.makedirs(f"{pd}/eval_results", exist_ok=True)
        json.dump({iid: rep}, open(f"{pd}/eval_results/report.json", "w"))
    for j, r in enumerate(rows if not mode_g else []):   # OpenHands 의 과제별 결과 — 고장을 넣은 뒤의 행에 맞춘다. o["traj"](j, 행, 기본값) 이 dict 를 주면 그것을, None 을 주면 쓰지 않는다
        iid = r["responses_create_params"]["metadata"]["instance_id"]; tj = {"instance_id": iid, "test_result": {"git_patch": r.get("model_patch") or ""}, "history": [{}], "error": None}
        if "traj" in o: tj = o["traj"](j, r, tj)
        if tj is None or r.get("agent_timed_out") or r.get("oom_killed"): continue
        pd = r["instance_config"]["persistent_dir"]; os.makedirs(f"{pd}/trajectories/{iid}", exist_ok=True); open(f"{pd}/trajectories/{iid}/output.jsonl", "w").write(json.dumps(tj) + "\n")
    open(f"{d}/rollouts.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
    open(f"{d}/rollouts_failures.jsonl", "w").write("".join("{}\n" for _ in range(o.get("failures", 0))))
    log = ("APPLIED  0001-x.patch  (/gym)\n" + ("" if o.get("fewer_patches") else "APPLIED  0002-y.patch  (/gym)\n") +
           f"[t] armed: tag={tag} node=main1 gym_dir=/g ray=local model_cfg={e['model_cfg']} prefix_cache={e['prefix_cache']} prompt_mix={e['prompt_mix']} ck={ck} input={len(tasks)} repeats={o.get('repeats', k)} "
           f"conc={e['conc']} turns={e['turns']} agent_timeout={e['agent_timeout']} mem_mb={e['mem_mb']} maxlen={e['maxlen']} repo={tag} gym=y\n"
           f"[t] eval rc={o.get('rc', 0)} (124 = 시간 한도) rollouts={len(rows)} failures=0 expected={len(rows)} seconds=1{' MEM_STOP: x' if o.get('memstop') else ''}\n"
           + ("" if o.get("nofleet") else f"[t] fleet at end: {o.get('fleet', 8)}/8 (모델 경로 일치)\n") +
           f"[t] 잔재: containers main1 [SWE_CONTAINERS sessions=0 left={o.get('left', 0)}] sub1 [SWE_CONTAINERS sessions=0 left=0] · fuse_orphans before=0+0 after=0+0 · gym_servers_left=0 · busy_gpus=0\n"
           + ("" if o.get("nodone") else "[t] DONE\n"))
    open(f"{d}/run.log", "w").write(log)
    if not o.get("noenvlog"): open(f"{d}/env_start.log", "w").write("servers up\n" + o.get("envlog", ""))
    blk = lambda nm: (f"{nm}:\n  responses_api_agents:\n    swe_agents:\n      agent_max_turns: {e['turns']}\n      concurrency: {e['conc']}\n      swebench_agent_timeout: {e['agent_timeout']}\n"
                      f"      apptainer_memory_limit_mb: {e['mem_mb']}\n      agent_prompt_override_random: {o.get('random', 'false')}\n      dataset_path: {o.get('dataset', inp)}\n")
    open(f"{d}/overrides.yaml", "w").write("cache_dir: /c\n" + blk("swe_agents_train") + blk("swe_agents_val"))
    open(f"{d}/SELFTEST_ENGINE_RC", "w").write(str(o.get("engine", 0)))
    if "metrics" in o: open(f"{d}/fleet_metrics.tsv", "w").write(o["metrics"])
    if not o.get("nosnap"):   # 실행 환경 기록 — 앞 · 뒤. o["snap"] 은 둘 다에, o["snap_end"] 는 뒤 기록에만 덮어쓴다
        os.makedirs(f"{root}/snap", exist_ok=True); grade = dict({key: "g0" for key in GRADE_KEYS}, **{"grade:node": GRADE_NODE}); sif = {f"{EXPECT['image']}{t.replace('__', '_1776_')}.sif": "100:1" for t in tasks}
        snap = (dict(kind="ctrl", tag=tag, time="t", CONC="32", input_sha256=tag, sif=sif, **grade, **{"ctrl:runs/sv1_ctrl.sh": "r0", "ctrl:ray": "local"}) if mode_g else
                dict(EXPECT_SNAP, kind="agent", tag=tag, time="t", ck=ck, code_sha="c0", sif=sif, **grade))
        snap.update(o.get("snap", {})); json.dump(dict(snap, phase="start"), open(f"{root}/snap/{tag}.json", "w"))
        if not o.get("noend"): json.dump(dict(snap, phase="end", time="t2", **o.get("snap_end", {})), open(f"{root}/snap/{tag}.end.json", "w"))


def cmd_selftest(root):
    global SELFTEST
    SELFTEST = True
    assert os.path.isdir(root) and not os.listdir(root), "빈 디렉토리를 준다"
    N = 60; tasks = [f"repo__proj-{i}" for i in range(N)]; inp = f"{root}/input.jsonl"; _input(inp, tasks)
    A = set(tasks[:10]); A2 = set(tasks[1:11]); Bsame = set(tasks[2:12]); Bup = set(tasks[:30]); Bdn = set(tasks[:1])
    sifn = lambda t: f"{EXPECT['image']}{t.replace('__', '_1776_')}.sif"
    def mut(fn):
        def f(rows):
            fn(rows); return rows
        return f
    def setk(i, **kw): return mut(lambda rows: rows[i].update(kw))
    def setic(i, **kw): return mut(lambda rows: rows[i]["instance_config"].update(kw))
    def many(a, n, **kw): return mut(lambda rows: [r.update(kw) for r in rows[a:a + n]])
    unsolved = dict(resolved=False, reward=0.0); nopatch = dict(patch_exists=False, final_eval_time=None, model_patch="", **unsolved)
    def fc(cid, name, args, obs): return [{"type": "function_call", "call_id": cid, "name": name, "arguments": json.dumps(args)}, {"type": "function_call_output", "call_id": cid, "output": obs}]
    fin = fc("z", "finish", {}, "ok"); edit = fc("e", "str_replace_editor", {"command": "str_replace", "path": "/workspace/proj/x.py"}, "The file /workspace/proj/x.py has been edited. Here's the result of running `cat -n` on a snippet")
    def silent(a, n, calls=()):   # 오류 종류 · 시간 초과 없이 finish 로 끝났는데 패치가 없는 행 (검토 3 차 R1). calls 를 주면 그 앞에 도구 호출을 둔다
        def f(rows):
            for r in rows[a:a + n]:
                r.update(**nopatch); r["response"]["output"] = [{"type": "reasoning"}] + [y for c in calls for y in c] + fin
        return f
    def both(*fs):
        def f(rows):
            for g in fs: g(rows)
        return mut(f)
    def ts(f_ok, f_bad, p_ok, p_bad): return {"FAIL_TO_PASS": {"success": f_ok, "failure": f_bad}, "PASS_TO_PASS": {"success": p_ok, "failure": p_bad}}
    def mk_rg(name, src, solved, drop=(), inp_=inp):   # 재채점 실행 — 패치 글이 있는 행만, 그 순서대로
        _mk(root, name, [t for i, t in enumerate(src) if i not in set(drop)], solved, inp_, "/ck/none", golden=True)
    _mk(root, "A", tasks, A, inp, "/ck/a"); _mk(root, "A2", tasks, A2, inp, "/ck/a"); _mk(root, "A_far", tasks, set(tasks[:40]), inp, "/ck/a")
    _mk(root, "Bsame", tasks, Bsame, inp, "/ck/b"); _mk(root, "Bup", tasks, Bup, inp, "/ck/b"); _mk(root, "Bdn", tasks, Bdn, inp, "/ck/b")
    Bup2 = set(tasks[1:31]); Bsame2 = set(tasks[3:13]); Bdn2 = set(tasks[1:2])   # 같은 모델의 둘째 실행 (B 반복 — 검토 3 차 R1)
    _mk(root, "Bup2", tasks, Bup2, inp, "/ck/b"); _mk(root, "Bsame2", tasks, Bsame2, inp, "/ck/b"); _mk(root, "Bdn2", tasks, Bdn2, inp, "/ck/b")
    _mk(root, "G", tasks, set(tasks) - {tasks[5], tasks[50]}, inp, "/ck/none", golden=True); _mk(root, "Ghalf", tasks[:30], set(tasks[:30]), inp, "/ck/none", golden=True)
    _mk(root, "Gnot", tasks, set(tasks), inp, "/ck/none")
    _mk(root, "G_nosnap", tasks, set(tasks), inp, "/ck/none", golden=True, nosnap=True); _mk(root, "G_othergrade", tasks, set(tasks), inp, "/ck/none", golden=True, snap={"grade:harness_head": "h9"})
    _mk(root, "G_noend", tasks, set(tasks), inp, "/ck/none", golden=True, noend=True)
    _mk(root, "G_cluster", tasks, set(tasks), inp, "/ck/none", golden=True, snap={"grade:node": "main1:main1:6379"}); _mk(root, "G_residue", tasks, set(tasks) - {tasks[5], tasks[50]}, inp, "/ck/none", golden=True, snap_end={"note:harness_residue": "1"})
    _mk(root, "G_badreport", tasks, set(tasks), inp, "/ck/none", golden=True, report=lambda j, r, rep: dict(rep, tests_status=ts(["f1", "f2"], [], ["p1", "p2"], ["p3"])) if j == 4 else rep)
    _mk(root, "NP", tasks, set(), inp, "/ck/none", noop=True); _mk(root, "NP_pass", tasks, {tasks[7]}, inp, "/ck/none", noop=True); _mk(root, "NP_half", tasks[:30], set(), inp, "/ck/none", noop=True)
    mk_rg("RG_A", tasks, A); mk_rg("RG_A2", tasks, A2); mk_rg("RG_Bup", tasks, Bup); mk_rg("RG_Bsame", tasks, Bsame); mk_rg("RG_Bdn", tasks, Bdn)
    mk_rg("RG_Bup_flip", tasks, Bup - {tasks[3]}); mk_rg("RG_Bup_short", tasks[:50], Bup)
    mk_rg("RG_Bup2", tasks, Bup2); mk_rg("RG_Bsame2", tasks, Bsame2); mk_rg("RG_Bdn2", tasks, Bdn2); mk_rg("RG_Bup_flip3", tasks, Bup - {tasks[3], tasks[4], tasks[6]})
    _mk(root, "RG_Bup_rung", tasks, Bup - {tasks[4]}, inp, "/ck/none", golden=True, mutate=setk(4, eval_timed_out=True))   # 재채점 쪽의 채점 시간 초과 한 행
    _mk(root, "RG_Bup_notgolden", tasks, Bup, inp, "/ck/none")
    faults = {   # 이름: (B 실행을 만드는 인자, 기대 문구)
        "missing_row": (dict(mutate=lambda rows: rows[:-1]), "① 행 수"),
        "dup_row": (dict(mutate=mut(lambda rows: rows[3].update(_ng_task_index=2))), "① (과제, 반복) 중복"),
        "failures_file": (dict(failures=2), "① 실패 파일"),
        "extra_task": (dict(mutate=mut(lambda rows: rows[0]["responses_create_params"]["metadata"].update(instance_id="other__x-1"))), "① 입력에 없는 과제"),
        "invalid_rows": (dict(mutate=mut(lambda rows: [r["response"].update(output=[]) for r in rows[40:44]])), "② 무효율"),
        "rc124": (dict(rc=124), "③ eval rc"),
        "memstop": (dict(memstop=True), "③ MEM_STOP"),
        "fleet7": (dict(fleet=7), "③ 끝의 fleet"),
        "nodone": (dict(nodone=True), "③ DONE"),
        "cond_turns": (dict(cond={"turns": "100"}, row_turns=100), "④ turns=100"),
        "cond_cache_off": (dict(cond={"prefix_cache": "0"}), "④ prefix_cache=0"),
        "cond_mix": (dict(cond={"prompt_mix": "all"}, random="true"), "④ prompt_mix"),
        "cond_conc": (dict(cond={"conc": "64"}), "④ conc=64"),
        "dataset_other": (dict(dataset="/elsewhere/input.jsonl"), "④ 설정의 입력"),
        "repeats_other": (dict(repeats=2), "④ 반복 수"),
        "gym_patches_differ": (dict(fewer_patches=True), "④ 실행 조건이 A 와 다르다"),
        "row_config_differs": (dict(tests_timeout=600), "④ 행의 실행 설정이 A 와 다르다"),
        "row_config_mixed": (dict(mutate=setic(9, agent_framework_commit="zzz")), "④ 행의 실행 설정이 한 실행 안에서 2 가지"),
        "snap_missing": (dict(nosnap=True), "④ 실행 환경 기록이 없다"),
        "snap_code_differs": (dict(snap={"code_sha": "c1"}), "④ 실행 환경 기록이 A 와 다르다"),
        "snap_memstop": (dict(snap={"MEM_STOP_GIB": "9999"}), "④ 실행 환경 기록의 MEM_STOP_GIB"),
        "snap_unpatched": (dict(snap={"HARNESS_UNPATCHED_OK": "1"}), "④ 실행 환경 기록의 HARNESS_UNPATCHED_OK"),
        "snap_stub": (dict(snap={"STUB": "1"}), "④ 실행 환경 기록의 STUB"),
        "snap_other_ck": (dict(snap={"ck": "/ck/zzz"}), "④ 실행 환경 기록의 체크포인트"),
        "snap_kind": (dict(snap={"kind": "ctrl"}), "④ 실행 환경 기록의 종류가 ctrl 다"),
        "snap_end_missing": (dict(noend=True), "④ 실행 환경의 끝 기록이 없다"),                                            # 검토 2 차 N3 — 시작 때 한 번만 찍은 기록
        "snap_changed_during_run": (dict(snap_end={"code_sha": "c9"}), "④ 실행 도중 환경이 바뀌었다"),
        "snap_grade_changed_during_run": (dict(snap_end={"grade:gym_dirty_sha": "d9"}), "④ 실행 도중 환경이 바뀌었다"),
        "snap_sif_changed_during_run": (dict(snap_end={"sif": {sifn(t): ("100:1" if i else "777:7") for i, t in enumerate(tasks)}}), "④ 실행 도중 SIF 가 바뀌었다 1 개"),
        "snap_grade_differs": (dict(snap={"grade:gym_dirty_sha": "d1"}), "④ 채점 환경이 A 와 다르다"),
        "snap_sif_differs": (dict(snap={"sif": {sifn(t): "999:9" for t in tasks}}), "④ 실행끼리 SIF 가 다르다 60 개"),
        "snap_sif_absent": (dict(snap={"sif": {sifn(t): ("100:1" if i != 3 else "없음") for i, t in enumerate(tasks)}}), "④ 실행 환경 기록에 SIF 가 없는 과제 1 개"),
        "snap_sif_not_covering": (dict(snap={"sif": {sifn(t): "100:1" for t in tasks[:50]}}), "④ 실행 환경 기록의 SIF 목록이 입력 과제를 다 덮지 않는다 (10 개)"),
        "row_turns": (dict(row_turns=100), "⑤ 턴 한도"),
        "watchdog_off": (dict(mutate=setic(7, memory_watchdog_enabled=False)), "⑤ 메모리 감시가 꺼진 행"),
        "watchdog_died": (dict(envlog="(swe) [MemoryWatchdog:x:agent] watchdog error, monitoring disabled: boom\n"), "⑤ 메모리 감시가 도중에 꺼졌다"),
        "no_server_log": (dict(noenvlog=True), "⑤ 서버 로그"),
        "agent_cls": (dict(mutate=setic(7, resolved_agent_cls="CodexAgent")), "⑤ 에이전트 틀"),
        "prompt_tpl": (dict(mutate=mut(lambda rows: [r["instance_config"].update(resolved_system_prompt_template="/gym/prompts/codex/system_prompt.j2") for r in rows])), "⑤ 프롬프트 틀"),
        "golden_mode_on": (dict(mutate=setic(7, verify_golden_patch=True)), "⑤ 정답 패치 모드"),
        "wrong_image": (dict(mutate=setic(7, container="/sif/swebench_sweb.eval.x86_64.repo_1776_proj-70.sif")), "⑥ 컨테이너 이미지"),
        "engine2": (dict(engine=2), "⑧ 엔진 정지"),
        "engine1": (dict(engine=1), "⑧ 엔진 분석이 실패"),
        "timeouts": (dict(mutate=many(20, 6, agent_timed_out=True)), "⑨ 에이전트 시간 초과"),
        "score_mismatch": (dict(mutate=setk(1, reward=0.0)), "⑩ resolved 와 reward"),
        "resolved_but_ungraded": (dict(mutate=setk(1, final_eval_apptainer_spinup_time=-1.79e9)), "⑩ 채점이 끝나지 않았는데 resolved"),
        "report_disagrees": (dict(report=lambda j, r, rep: dict(rep, resolved=False) if j == 2 else rep), "⑩ 행의 resolved 가 채점 보고서와 다른 행 1"),
        "report_missing": (dict(report=lambda j, r, rep: None if j in (2, 3) else rep), "⑩ 채점 보고서를 찾지 못한 채점 행 2"),
        "report_no_tests": (dict(report=lambda j, r, rep: {k: v for k, v in rep.items() if k != "tests_status"} if j == 2 else rep), "⑩ 채점 보고서에 시험 결과가 없거나 입력에 시험 목록이 없는 행 1"),   # 검토 2 차 N9
        "report_fewer_tests": (dict(report=lambda j, r, rep: dict(rep, tests_status=ts(["f1", "f2"], [], ["p1"], [])) if j == 2 else rep), "⑩ 채점 보고서의 시험 수가 입력과 다른 행 1"),
        "report_no_f2p_list": (dict(report=lambda j, r, rep: dict(rep, tests_status=ts([], [], ["p1", "p2", "p3"], [])) if j == 2 else rep), "⑩ 채점 보고서의 시험 수가 입력과 다른 행 1"),
        "report_resolved_despite_p2p_failure": (dict(report=lambda j, r, rep: dict(rep, tests_status=ts(["f1", "f2"], [], ["p1", "p2"], ["p3"])) if j == 2 else rep), "⑩ 시험 결과로 다시 계산한 resolved 가 보고서와 다른 행 1"),
        "report_resolved_despite_f2p_failure": (dict(report=lambda j, r, rep: dict(rep, tests_status=ts(["f1"], ["f2"], ["p1", "p2", "p3"], [])) if j == 2 else rep), "⑩ 시험 결과로 다시 계산한 resolved 가 보고서와 다른 행 1"),
        "report_unresolved_despite_all_pass": (dict(report=lambda j, r, rep: dict(rep, tests_status=ts(["f1", "f2"], [], ["p1", "p2", "p3"], [])) if j == 45 else rep), "⑩ 시험 결과로 다시 계산한 resolved 가 보고서와 다른 행 1"),
        "eval_crash": (dict(mutate=many(40, 4, final_eval_apptainer_spinup_time=-1.79e9, final_eval_time=12.0, **unsolved)), "⑬ 채점 미완료"),
        "eval_oom": (dict(mutate=many(40, 4, eval_oom_killed=True, **unsolved)), "⑬ 채점 미완료"),
        "spinup_none": (dict(mutate=many(40, 4, final_eval_apptainer_spinup_time=None, **unsolved)), "⑬ 채점 미완료"),
        "no_tool_ran": (dict(mutate=mut(lambda rows: [r.update(patch_exists=False, final_eval_time=None, **unsolved) or r["response"].update(output=[{"type": "reasoning"}]) for r in rows[40:42]])), "⑭ 도구 호출이 한 번도 실행되지 않은 행 2"),
        "kind_other": (dict(mutate=many(40, 8, agent_error_kind="other", patch_exists=False, final_eval_time=None, **unsolved)), "⑭ agent_error_kind=other 인 행 8 개 > 상한 6"),
        "runid_shared_with_a": (dict(mutate=setic(5, agent_run_id="A-0-5")), "⑰ 실행 A 와 agent_run_id · persistent_dir 가 겹친다 (1 개)"),                       # 검토 2 차 N10
        "pdir_shared_with_a": (dict(mutate=setic(5, persistent_dir=f"{root}/A/pd/0_5")), "⑰ 실행 A 와 agent_run_id · persistent_dir 가 겹친다 (1 개)"),
        "runid_dup_in_run": (dict(mutate=setic(5, agent_run_id="F_runid_dup_in_run-0-6")), "⑰ 한 실행 안에서 agent_run_id 이 겹치는 행 1 개"),
        "runid_missing": (dict(mutate=mut(lambda rows: rows[5]["instance_config"].pop("agent_run_id"))), "⑰ agent_run_id 이 없는 행 1 개"),
    }
    results = []
    def run(name, argv, want_rc, want_text, not_text=()):
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(argv + ["--root", root, "--snap-dir", f"{root}/snap"])
        ok = rc == want_rc and all(w in buf.getvalue() for w in want_text) and not any(w in buf.getvalue() for w in not_text)
        results.append(ok); print(("[OK]  " if ok else "[FAIL]") + f" {name}: rc {rc} (기대 {want_rc})" + ("" if ok else "\n" + buf.getvalue()))
    base = ["compare", "--input", inp, "--a", "A"]; nolack = ["대조 없음", "검증 없음", "SV1 판정 아님"]
    full = ["compare", "--input", inp, "--a", "A+A2", "--aa", "A,A2", "--golden", "G", "--noop", "NP"]; rgA = "A:RG_A,A2:RG_A2"
    # 깨끗한 실행 + 대조 전부 → 종료 코드 0 (SV1 판정)
    bp = lambda nm, rg=None: ["--b", f"{nm}+{nm}2", "--bb", f"{nm},{nm}2", "--regrade", rgA + f",{nm}:{rg or 'RG_' + nm},{nm}2:RG_{nm}2"]
    run("full_clean_up", full + bp("Bup"), 0,
        ["구분됨 — B 가 높다", "같은 모델 대조 A2 − A", "정답 패치 검증: 과제 60/60 · 통과 58 · 실패 2", "음성 대조: 과제 60/60 · 통과 0", "재채점 Bup ← RG_Bup: 패치가 있는 행 60 · 같음 60", "민감도 비교 ⑯"], not_text=nolack)
    run("full_clean_same", full + bp("Bsame"), 0, ["구분 안 됨", "같은 모델 대조 Bsame2 − Bsame"], not_text=nolack)
    run("full_clean_down", full + bp("Bdn"), 0, ["구분됨 — B 가 낮다"], not_text=nolack)
    # B 를 한 번만 재면 값은 내지만 SV1 판정이 아니다 (검토 3 차 R1 — B 실행에만 난 표지 없는 고장을 가를 대조가 없다)
    run("b_single_run_is_not_sv1", full + ["--b", "Bup", "--regrade", rgA + ",Bup:RG_Bup"], 3, ["구분됨 — B 가 높다", "SV1 판정 아님 — B 반복 없음"])
    run("bb_not_in_b", full + ["--b", "Bup", "--bb", "Bup,Bup2"], 2, ["⑦ --bb 의 두 실행"])
    run("bb_unstable", full + ["--b", "Bup+Bdn", "--bb", "Bup,Bdn"], 2, ["⑫ 같은 체크포인트의 두 실행이 구분된다", "B 의 측정이 불안정하다"])
    # 빠진 대조 · 바꾼 기대 조건 → 값은 내지만 종료 코드 3 (검토 2 차 N5)
    run("golden_only_is_not_sv1", base + ["--b", "Bup", "--golden", "G"], 3, ["구분됨 — B 가 높다", "SV1 판정 아님", "같은 모델 대조 없음", "음성 대조 없음", "재채점 대조 없음"])
    run("no_controls_flagged", base + ["--b", "Bup"], 3, ["정답 패치 검증 없음", "같은 모델 대조 없음", "음성 대조 없음", "재채점 대조 없음"])
    run("no_snap_flagged", full + ["--b", "Bup", "--regrade", rgA + ",Bup:RG_Bup", "--no-snap"], 3, ["실행 환경 기록 대조 없음"])
    run("expect_custom", full + ["--b", "Bup", "--regrade", rgA + ",Bup:RG_Bup", "--expect", "conc=128"], 3, ["SV1 판정 아님 — --expect 로 기대 조건을 바꿨다"])
    run("aa_unstable", ["compare", "--input", inp, "--a", "A+A_far", "--b", "Bup", "--aa", "A,A_far", "--golden", "G"], 2, ["⑫ 같은 체크포인트"])
    run("aa_not_in_a", base + ["--b", "Bup", "--aa", "A,A2", "--golden", "G"], 2, ["⑦ --aa 의 두 실행"])
    run("same_run_twice", ["compare", "--input", inp, "--a", "A+A", "--b", "Bup", "--golden", "G"], 2, ["① 같은 실행을 두 번 합쳤다"])
    run("same_run_both_sides", ["compare", "--input", inp, "--a", "A+A2", "--b", "A2", "--golden", "G"], 2, ["① 같은 실행이 A 와 B 에 모두 있다"])
    run("same_ckpt", base + ["--b", "A2", "--golden", "G"], 2, ["⑦ 두 모델의 체크포인트가 같다"])
    run("golden_partial", base + ["--b", "Bup", "--golden", "Ghalf"], 2, ["⑪ 정답 패치 검증: 덮지 않은 과제 30"])
    run("golden_not_golden", base + ["--b", "Bup", "--golden", "Gnot"], 2, ["⑪ 정답 패치 모드가 아닌 행", "Gnot: ④ 실행 환경 기록의 종류가 agent 다"])
    run("golden_is_noop", base + ["--b", "Bup", "--golden", "NP"], 2, ["⑪ 정답 패치 검증인데 아무것도 고치지 않는 패치인 행"])
    run("golden_without_snapshot", base + ["--b", "Bup", "--golden", "G_nosnap"], 2, ["G_nosnap: ④ 실행 환경 기록이 없다"])                                    # 검토 2 차 N6 — 대조 실행의 조건
    run("golden_without_end_snapshot", base + ["--b", "Bup", "--golden", "G_noend"], 2, ["G_noend: ④ 실행 환경의 끝 기록이 없다"])
    run("golden_other_grading_env", base + ["--b", "Bup", "--golden", "G_othergrade"], 2, ["G_othergrade: ④ 채점 환경이 A 와 다르다"])
    run("golden_two_runs_differ", base + ["--b", "Bup", "--golden", "Ghalf,G_othergrade"], 2, ["④ 대조 실행의 환경 기록이 Ghalf 와 다르다"])
    run("golden_graded_on_cluster_ray", base + ["--b", "Bup", "--golden", "G_cluster"], 2, ["G_cluster: ④ 채점이 돈 곳이 main1:main1:6379 다"])                          # 검토 3 차 R6 — 대조 실행이 두 노드에서 채점
    run("golden_harness_residue_file_is_not_a_change", base + ["--b", "Bup", "--golden", "G_residue"], 3, ["구분됨 — B 가 높다"], not_text=["④"])   # 검토 3 차 R5 — 채점 시간 초과가 남긴 보고 파일 수는 대조하지 않는다
    run("golden_report_inconsistent", base + ["--b", "Bup", "--golden", "G_badreport"], 2, ["G_badreport: ⑩ 시험 결과로 다시 계산한 resolved 가 보고서와 다른 행 1"])
    run("noop_passes", full + ["--b", "Bup", "--noop", "NP_pass"], 2, ["⑪ 음성 대조에서 통과한 과제 1 개"])
    run("noop_partial", full + ["--b", "Bup", "--noop", "NP_half"], 2, ["⑪ 음성 대조: 덮지 않은 과제 30"])
    run("noop_is_golden", full + ["--b", "Bup", "--noop", "G"], 2, ["⑪ 음성 대조인데 아무것도 고치지 않는 패치의 표지가 없는 행"])
    # 재채점이 뒤집은 행은 실행마다 max(2, 0.5%) 까지 의심 행으로 두고 넘어간다 (검토 3 차 R4) — 넘으면 판정 불가
    run("regrade_one_flip_is_marked_not_fatal", full + bp("Bup", "RG_Bup_flip"), 0, ["다름 1 · 재채점 미완료 0", "재채점이 뒤집은 행 1 ·", "구분됨 — B 가 높다"], not_text=nolack)
    run("regrade_timeout_row_is_marked", full + bp("Bup", "RG_Bup_rung"), 0, ["다름 0 · 재채점 미완료 1", "재채점이 뒤집은 행 1 ·"], not_text=nolack)
    run("regrade_three_flips", full + bp("Bup", "RG_Bup_flip3"), 2, ["⑩ 재채점이 원래 채점과 다른 행 3 개 · 재채점이 끝나지 않은 행 0 개 — 합 3 > 허용 2"])
    run("regrade_short", full + ["--b", "Bup", "--regrade", rgA + ",Bup:RG_Bup_short"], 2, ["⑩ 재채점 결과가 없는 행 10 개"])
    run("regrade_not_golden", full + ["--b", "Bup", "--regrade", rgA + ",Bup:RG_Bup_notgolden"], 2, ["⑩ 재채점 결과가 없는 행 60 개"])
    run("regrade_missing_run", full + ["--b", "Bup", "--regrade", rgA + ",Bup:RG_nope"], 2, ["⑩ 재채점 실행 RG_nope"])
    run("regrade_of_other_run", full + ["--b", "Bup", "--regrade", rgA + ",Bup:RG_A"], 2, ["⑩ 재채점이 원래 채점과 다른 행 20 개"])
    run("regrade_reused_for_two_runs", full + ["--b", "Bup", "--regrade", "A:RG_A,A2:RG_A,Bup:RG_Bup"], 2, ["⑩ 같은 재채점 실행을 두 실행에 줬다 (RG_A)"])
    _mk(root, "Bup_p2", tasks, Bup, inp, "/ck/b", mutate=mut(lambda rows: [r.update(model_patch="diff --git a/x.py b/x.py\n+other change\n") for r in rows[:4]]))
    run("regrade_of_other_patches_same_result", full + ["--b", "Bup_p2", "--regrade", rgA + ",Bup_p2:RG_Bup"], 2, ["⑩ 재채점한 패치가 이 실행이 낸 패치와 다른 행 4 개"])
    for name, (kw, text) in faults.items():
        _mk(root, "F_" + name, tasks, Bup, inp, "/ck/b", **kw)
        run("fault_" + name, base + ["--b", "F_" + name, "--golden", "G"], 2, [text])
    # ⑧ 수동 해제 (`--engine-ok`) 의 기계적 선행 조건 (검토 3 차 R3): 문제 줄이 전부 알려진 오탐 문구 · 지표가 그 기전과 맞음 · 캐시 적중률 판정 통과. 해제해도 종료 코드 3 이다
    tsv = lambda port, sm: "".join(f"{t}\t{port}\t{k}\t{v}\n" for t, g, pt, ru in sm for k, v in (("vllm:generation_tokens_total", g), ("vllm:prompt_tokens_total", pt), ("vllm:num_requests_running", ru), ("vllm:num_requests_waiting", 0)))
    hitln = lambda H: f"  fleet 적중률 {H:.4f} · 계산한 prefill 토큰 1.00M / 프롬프트 30.00M · 엔진 8 개\n  예측 적중률 (턴 기록이 있는 롤아웃 60/60 · 프롬프트 토큰의 99.0% 를 덮는다): P_lo 0.9600 · P_hi 0.9710\n"
    eng = lambda probs, H=0.9705: json.dumps({"rc": 2, "stdout": "".join(f"  문제: {x}\n" for x in probs) + hitln(H)})
    p_gap = "8000: 정지 의심 128s"; p_flat = "8003: 정지 의심 — 만부하 구간에서 누계가 480s 동안 그대로다 (다른 엔진은 진행)"
    gap_ok = tsv("8000", [(0, 0, 0, 4), (60, 100, 1000, 4), (188, 300, 3000, 4), (248, 400, 4000, 4)])                               # 표본 하나가 빠진 128 초 간격 — 그 사이 누계는 늘었다
    gap_busy = tsv("8000", [(0, 0, 0, 4), (60, 100, 1000, 4), (124, 100, 1000, 4), (188, 100, 1000, 4), (248, 100, 1000, 4)])        # 간격이 아니다 — 요청이 있는데 128 초 동안 누계가 그대로
    flat = lambda ru: tsv("8003", [(60 * i, 0 if i < 9 else 100 * (i - 8), 0 if i < 9 else 1000 * (i - 8), ru if i < 9 else 3) for i in range(14)])   # 480 초 동안 누계가 그대로 (ru = 그동안의 실행 요청 수)
    ecases = {"gap_ok": (eng([p_gap]), gap_ok, 3, ["엔진 분석 수동 해제 (E_gap_ok)", "기계적 선행 조건 통과", "구분됨 — B 가 높다"]),
              "gap_but_flat_and_busy": (eng([p_gap]), gap_busy, 2, ["선행 조건을 못 채웠다", "128 초짜리 표본 간격이 지표에 없다"]),
              "flat_idle_ok": (eng([p_flat]), flat(0), 3, ["엔진 분석 수동 해제 (E_flat_idle_ok)", "기계적 선행 조건 통과"]),
              "flat_but_busy": (eng([p_flat]), flat(3), 2, ["선행 조건을 못 채웠다", "빈 엔진이 아니라 멈춘 엔진이다"]),
              "other_problem_line": (eng([p_gap, "fleet 정지 의심 — 만부하 구간에서 엔진 절반 이상의 생성이 400s 동안 멈췄다 (엔진 또는 Gym 쪽)"]), gap_ok, 2, ["알려진 오탐 문구가 아니다"]),
              "slow_engine_line": (eng(["8001: 느린 엔진 — 만부하 구간에서 생성 속도가 엔진 중앙값의 1/4 미만으로 700s 이어졌다"]), gap_ok, 2, ["알려진 오탐 문구가 아니다"]),
              "cache_hit_low": (eng([p_gap], 0.9500), gap_ok, 2, ["캐시 적중률 판정이 통과가 아니다"]),
              "no_metrics_file": (eng([p_gap]), None, 2, ["fleet_metrics.tsv 를 읽지 못했다"]),
              "no_problem_lines": ("2", gap_ok, 2, ["분석기 출력에 문제 줄이 없다"])}
    for nm, (e_, m_, rc_, text) in ecases.items():
        _mk(root, "E_" + nm, tasks, Bup, inp, "/ck/b", engine=e_, **({} if m_ is None else {"metrics": m_}))
        run("engine_release_" + nm, base + ["--b", "E_" + nm, "--golden", "G", "--engine-ok", "E_" + nm], rc_, text, not_text=["⑧"] if rc_ == 3 else ())
    run("engine_clearance_of_other_run", base + ["--b", "F_engine2", "--golden", "G", "--engine-ok", "A"], 2, ["F_engine2: ⑧ 엔진 정지"])
    run("engine_failure_not_clearable", base + ["--b", "F_engine1", "--golden", "G", "--engine-ok", "F_engine1"], 2, ["⑧ 엔진 분석이 실패"])
    # 고장이 기준 실행 하나에만 있고 합치면 임계 아래인 경우 (검토 1 차 H2) — 임계는 실행마다 건다
    _mk(root, "A2_to", tasks, A2, inp, "/ck/a", mutate=many(20, 6, agent_timed_out=True, patch_exists=False, final_eval_time=None, **unsolved))
    _mk(root, "A2_inv", tasks, A2, inp, "/ck/a", mutate=mut(lambda rows: [r["response"].update(output=[]) for r in rows[40:42]]))
    run("per_run_timeouts_pooled_ok", ["compare", "--input", inp, "--a", "A+A2_to", "--b", "Bup", "--aa", "A,A2_to", "--golden", "G"], 2, ["A2_to: ⑨ 에이전트 시간 초과"])
    run("per_run_invalid_pooled_ok", ["compare", "--input", inp, "--a", "A+A2_inv", "--b", "Bup", "--aa", "A,A2_inv", "--golden", "G"], 2, ["A2_inv: ② 무효율"])
    # check — 실행 하나의 유효성
    run("check_ok", ["check", "--input", inp, "--tag", "Bup", "--regrade", "Bup:RG_Bup"], 0, ["실행 유효"], not_text=nolack)
    run("check_no_regrade_flagged", ["check", "--input", inp, "--tag", "Bup"], 3, ["실행 유효", "재채점 대조 없음"])
    run("check_fault", ["check", "--input", inp, "--tag", "F_eval_crash"], 2, ["⑬ 채점 미완료"])
    run("check_snapshot_changed", ["check", "--input", inp, "--tag", "F_snap_changed_during_run", "--regrade", "F_snap_changed_during_run:RG_Bup"], 2, ["④ 실행 도중 환경이 바뀌었다"])
    # 과제 500 의 합성 사례: 한쪽 실행에만 난 고장 · 절대 임계 아래의 차이 · 한도에 걸린 해결 행 (검토 1 차) · 임계 아래의 B 전용 인프라 고장 (검토 2 차 N1)
    N5 = 500; t5 = [f"big__proj-{i}" for i in range(N5)]; inp5 = f"{root}/input500.jsonl"; _input(inp5, t5)
    s5 = set(t5[:60])
    _mk(root, "L_A1", t5, s5, inp5, "/ck/a"); _mk(root, "L_A2", t5, set(t5[1:61]), inp5, "/ck/a"); _mk(root, "L_G", t5, set(t5), inp5, "/ck/none", golden=True)
    _mk(root, "L_NP", t5, set(), inp5, "/ck/none", noop=True)
    def b_broken(rows):
        for r in rows[0:40]: r.update(final_eval_time=12.0, final_eval_apptainer_spinup_time=-1.79e9, **unsolved)        # 채점 컨테이너가 죽었다 (풀었을 행 40 개)
        for r in rows[300:330]: r.update(agent_error_kind="other", patch_exists=False, final_eval_time=None, **unsolved)   # 첫 턴 뒤 모델 서버 오류
    def infra_phrase(rows):
        for r in rows[300:312]: r["response"]["output"][2]["output"] = "tar: ./x: Cannot write: No space left on device"
    _mk(root, "L_B_broken", t5, s5, inp5, "/ck/b", mutate=mut(b_broken))
    _mk(root, "L_B_other13", t5, s5, inp5, "/ck/b", mutate=many(300, 13, agent_error_kind="other"))                       # 2.6% — 절대 임계 3% 아래, A 는 0
    _mk(root, "L_B_invalid6", t5, s5, inp5, "/ck/b", mutate=mut(lambda rows: [r["response"].update(output=[]) for r in rows[300:306]]))   # 1.2% — 절대 임계 2% 아래, A 는 0
    _mk(root, "L_B_ungraded4", t5, s5, inp5, "/ck/b", mutate=many(300, 4, final_eval_apptainer_spinup_time=-1.79e9, **unsolved))        # 0.8% — 과거 잡음 바닥 (0 ~ 0.5%) 근처
    _mk(root, "L_B_limit", t5, s5, inp5, "/ck/b", mutate=many(0, 60, agent_error_kind="max_iteration"))
    _mk(root, "L_B_infra12", t5, s5, inp5, "/ck/b", mutate=mut(infra_phrase))                                             # 도구 출력의 디스크 오류 문구 12 행 (2.4%), A 는 0
    b5 = ["compare", "--input", inp5, "--a", "L_A1+L_A2", "--aa", "L_A1,L_A2", "--golden", "L_G"]
    run("review_F2_b_only_fault", b5 + ["--b", "L_B_broken"], 2, ["L_B_broken: ⑬ 채점 미완료", "L_B_broken: ⑭ agent_error_kind=other", "⑮ A 와 B 의 채점 미완료 비율이 다르다", "⑮ A 와 B 의 other 비율이 다르다"])
    run("b_only_other_below_abs_limit", b5 + ["--b", "L_B_other13"], 2, ["⑮ A 와 B 의 other 비율이 다르다"], not_text=["⑭ agent_error_kind=other"])
    run("b_only_invalid_below_abs_limit", b5 + ["--b", "L_B_invalid6"], 2, ["⑮ A 와 B 의 무효 비율이 다르다"], not_text=["② 무효율"])
    run("b_only_infra_phrase", b5 + ["--b", "L_B_infra12"], 2, ["⑮ A 와 B 의 인프라 오류 문구 비율이 다르다 (0/1000 대 12/500"])
    mk_rg("RG_L_B_ungraded4", t5, s5 | set(t5[300:304]), (), inp5)   # 원래 채점이 끝나지 않은 네 행을 재채점은 해결로 본다 — 견줄 원래 결과가 없으니 어긋남이 아니다 (검토 3 차 R4)
    run("ungraded_4_of_500_is_noise", b5 + ["--b", "L_B_ungraded4", "--regrade", "L_B_ungraded4:RG_L_B_ungraded4"], 3, ["구분 안 됨", "채점 미완료 4", "원래 채점 미완료 4 (그중 재채점은 해결 4)"], not_text=["⑩"])
    run("review_F3_limit_rows_count", b5 + ["--b", "L_B_limit"], 3, ["구분 안 됨", "한도에 걸림 60 · 그중 해결 60"])
    # 검토 2 차 N1 — 기준 실행에도 같은 종류의 고장이 바닥만큼 있어 ⑮ 가 가르지 못하는 경우. 고장 행 (other 9 · 도구 호출 없음 4 · 시간 초과 10 = 23 행, 전부 실행별 임계 아래)
    def infra_rows(a, kinds=(9, 4, 10)):
        def f(rows):
            for r in rows[a:a + kinds[0]]: r.update(agent_error_kind="other", **nopatch)
            for r in rows[a + kinds[0]:a + kinds[0] + kinds[1]]: r.update(**nopatch); r["response"].update(output=[{"type": "reasoning"}])
            for r in rows[a + kinds[0] + kinds[1]:a + sum(kinds)]: r.update(agent_timed_out=True, **nopatch)
        return mut(f), range(a, a + sum(kinds))
    base_m, base_i = infra_rows(300, (6, 2, 6)); hit_m, hit_i = infra_rows(0); miss_m, miss_i = infra_rows(300)
    for nm, sv in (("R_A1", s5), ("R_A2", set(t5[1:61]))):
        _mk(root, nm, t5, sv, inp5, "/ck/a", mutate=base_m); mk_rg("RG_" + nm, t5, sv, base_i, inp5)
    cases = {"R_B_clean": (s5, base_m, base_i),                              # 같은 모델 수준 · 바닥 고장만 → 구분 안 됨
             "R_B_infra23": (s5 - set(t5[:23]), hit_m, hit_i),               # 풀었을 23 과제의 행이 인프라 고장 → 주 비교는 "낮다", 민감도 비교는 구분 안 됨 → 보류
             "R_B_true_down": (set(t5[:25]), base_m, base_i),                # 실제로 덜 푼다 (의심 행과 무관) → 구분됨 — 낮다
             "R_B_true_up_infra23": (set(t5[:130]), miss_m, miss_i)}         # 실제로 더 푼다 + 못 푼 과제에 인프라 고장 23 → 구분됨 — 높다
    for nm, (sv, m, idx) in cases.items():
        _mk(root, nm, t5, sv, inp5, "/ck/b", mutate=m); mk_rg("RG_" + nm, t5, sv, idx, inp5)
        sv2 = {t5[t5.index(t) + 1] for t in sv}   # 같은 모델의 둘째 실행 — 풀어낸 과제를 한 칸 민다 (고장 행은 같은 자리)
        _mk(root, nm + "2", t5, sv2, inp5, "/ck/b", mutate=m); mk_rg("RG_" + nm + "2", t5, sv2, idx, inp5)
    pB = lambda x, y=None: ["--b", f"{x}+{y or x + '2'}", "--bb", f"{x},{y or x + '2'}", "--regrade", rgR + f",{x}:RG_{x},{y or x + '2'}:RG_{y or x + '2'}"]
    r5 = ["compare", "--input", inp5, "--a", "R_A1+R_A2", "--aa", "R_A1,R_A2", "--golden", "L_G", "--noop", "L_NP"]; rgR = "R_A1:RG_R_A1,R_A2:RG_R_A2"
    run("review2_N1_clean_b", r5 + pB("R_B_clean"), 0, ["판정: 구분 안 됨", "같은 모델 대조 R_B_clean2 − R_B_clean"], not_text=nolack)
    run("review2_N1_b_only_infra_23_rows_is_held", r5 + pB("R_B_infra23"), 4,
        ["판정: 보류 — 주 비교 (-4.60%", "는 B 가 낮다 인데 B 의 표지 있는 의심 행을 그 과제의 A 해결률로 바꾸면 구분 안 됨", "B 의 표지 있는 의심 행을 빼면 구분 안 됨"], not_text=nolack + ["판정: 구분됨", "판정: 구분 안 됨", "⑮", "⑭", "⑨"])
    run("review2_N1_true_down_stays", r5 + pB("R_B_true_down"), 0, ["판정: 구분됨 — B 가 낮다"], not_text=nolack)
    run("review2_N1_true_up_stays", r5 + pB("R_B_true_up_infra23"), 0, ["판정: 구분됨 — B 가 높다"], not_text=nolack)
    run("review3_single_b_is_not_sv1", r5 + ["--b", "R_B_clean", "--regrade", rgR + ",R_B_clean:RG_R_B_clean"], 3, ["판정: 구분 안 됨", "SV1 판정 아님 — B 반복 없음"])
    run("review2_N1_held_without_controls_is_rc3", ["compare", "--input", inp5, "--a", "R_A1+R_A2", "--b", "R_B_infra23"], 3, ["판정: 보류", "SV1 판정 아님"])
    # 반대 방향 — 기준 실행 둘에 같은 과제의 인프라 고장 (같은 모델 대조 ⑫ 는 통과한다) → "B 가 높다" 가 A 의 의심 행에 기댄다 → 보류
    for nm, sv in (("R_AH1", s5), ("R_AH2", set(t5[1:61]))):
        _mk(root, nm, t5, sv - set(t5[:23]), inp5, "/ck/a", mutate=hit_m); mk_rg("RG_" + nm, t5, sv - set(t5[:23]), hit_i, inp5)
    run("review2_N1_a_side_infra_is_held", ["compare", "--input", inp5, "--a", "R_AH1+R_AH2", "--aa", "R_AH1,R_AH2", "--golden", "L_G", "--noop", "L_NP", "--b", "R_B_clean+R_B_clean2", "--bb", "R_B_clean,R_B_clean2",
                                            "--regrade", "R_AH1:RG_R_AH1,R_AH2:RG_R_AH2,R_B_clean:RG_R_B_clean,R_B_clean2:RG_R_B_clean2"], 4,
        ["판정: 보류 — 주 비교 (+4.50%", "는 B 가 높다 인데 A 의 표지 있는 의심 행을 그 과제의 B 해결률로 바꾸면 구분 안 됨", "A 의 표지 있는 의심 행을 빼면 구분 안 됨"], not_text=nolack + ["판정: 구분됨", "판정: 구분 안 됨"])
    # 스모크
    sm = tasks[:16]; sinp = f"{root}/smoke.jsonl"; _input(sinp, sm)
    sbase = ["smoke", "--input", sinp, "--tag"]
    _mk(root, "S_ok", sm, set(), sinp, "/ck/b", cond={"conc": "16"}); mk_rg("RG_S_ok", sm, set(), (), sinp)
    run("smoke_ok_zero_solved", sbase + ["S_ok", "--regrade", "S_ok:RG_S_ok"], 0, ["스모크 통과", "적용 16"], not_text=nolack)
    run("smoke_no_regrade_flagged", sbase + ["S_ok"], 3, ["스모크 통과", "재채점 대조 없음"])
    def s_bad(rows):
        rows[3].update(eval_oom_killed=True, **unsolved)
        for r in rows[4:16]: r.update(final_eval_apptainer_spinup_time=-1.79e9)
    sf = {"noexec": (dict(mutate=mut(lambda rows: rows[2]["response"].update(output=[{"type": "reasoning"}]))), "결과가 돌아온 도구 호출이 없는 행"),
          "lost_edit_two_rows": (dict(mutate=mut(silent(5, 2, [edit]))), "편집에 성공하고 되돌리지 않았는데 패치가 빈 행 2 개"),
          "lost_edit_in_testbed": (dict(mutate=mut(silent(5, 1, [fc("e", "str_replace_editor", {"command": "str_replace", "path": "/testbed/x.py"}, "The file /testbed/x.py has been edited.")]))), "/testbed 를 고치고 패치가 빈 행 1 개"),
          "apply_fail_one": (dict(report=lambda j, r, rep: dict(rep, patch_successfully_applied=False) if j == 2 else rep), "패치 적용이 실패한 행 1 개"),
          "nopatch": (dict(mutate=mut(lambda rows: [r.update(patch_exists=False, final_eval_time=None) for r in rows])), "패치를 낸 행이 없다"),
          "ungraded": (dict(mutate=setk(4, final_eval_time=None)), "채점되지 않은 행 1 개"),
          "evaltimeout": (dict(mutate=setk(4, eval_timed_out=True)), "채점되지 않은 행 1 개"),
          "review_eval_crash_12_of_16": (dict(mutate=mut(s_bad)), "채점되지 않은 행 13 개"),
          "patch_never_applied": (dict(report=lambda j, r, rep: dict(rep, patch_successfully_applied=False)), "패치가 적용된 행이 없다"),
          "invalid": (dict(mutate=mut(lambda rows: rows[2]["response"].update(output=[]))), "무효 행 1 개"),
          "residue": (dict(left=3), "끝의 잔재"),
          "image": (dict(mutate=setic(1, container="/sif/r2egym_repo__proj-1.sif")), "⑥ 컨테이너 이미지"),
          "cache_off": (dict(cond={"prefix_cache": "0"}), "④ prefix_cache=0"),
          "snap_missing": (dict(nosnap=True), "④ 실행 환경 기록이 없다"),
          "snap_end_missing": (dict(noend=True), "④ 실행 환경의 끝 기록이 없다"),
          "fleet": (dict(fleet=6), "③ 끝의 fleet")}
    for name, (kw, text) in sf.items():
        c = dict(kw.pop("cond", {})); c.setdefault("conc", "16")
        _mk(root, "S_" + name, sm, set(), sinp, "/ck/b", cond=c, **kw); run("smoke_fault_" + name, sbase + ["S_" + name], 2, [text])
    # 가짜 모델 대조 (검토 2 차 N4) — 짝수 순번은 정답 패치를 적용 (정답 패치 검증 G 에서 tasks[5] 는 실패한다), 홀수 순번은 표지 파일만
    st = tasks[1:9]; stinp = f"{root}/stub.jsonl"; _input(stinp, st); even_ok = {tasks[1], tasks[3], tasks[7]}
    skw = dict(cond={"conc": "8", "model_cfg": "alpha_vllm_model_swe_8k.yaml"}, snap={"STUB": "1"}, nofleet=True)
    def stub_rows(extra=None):
        def f(rows):
            for i, r in enumerate(rows):
                if i % 2: r.update(model_patch="diff --git a/sv1_noop_control.txt b/sv1_noop_control.txt\n")
            if extra: extra(rows)
        return mut(f)
    hog = dict(oom_killed=True, agent_error_kind="oom", agent_peak_rss_mb=32700.0, **nopatch)
    stub = {"ok": (even_ok, stub_rows(), "mix", 0, "가짜 모델 대조 (mix) 통과 — 정답 패치를 적용한 4 과제: 해결 3 · 정답 패치 검증과 같음 4/4"),
            "even_task_not_solved": (even_ok - {tasks[7]}, stub_rows(), "mix", 2, "에이전트 경로의 채점 (False) 이 같은 과제의 정답 패치 검증 (True) 과 다르다"),
            "even_task_solved_but_golden_fails": (even_ok | {tasks[5]}, stub_rows(), "mix", 2, "에이전트 경로의 채점 (True) 이 같은 과제의 정답 패치 검증 (False) 과 다르다"),
            "odd_task_solved": (even_ok | {tasks[2]}, stub_rows(), "mix", 2, "아무것도 고치지 않았는데 해결로 채점된 과제"),
            "patch_files_differ": (even_ok, stub_rows(lambda rows: rows[0].update(model_patch="diff --git a/y.py b/y.py\n")), "mix", 2, "뽑힌 패치의 파일 집합이 정답 패치와 다른 과제"),
            "noop_patch_has_other_files": (even_ok, stub_rows(lambda rows: rows[1].update(model_patch="diff --git a/sv1_noop_control.txt b/sv1_noop_control.txt\ndiff --git a/z.py b/z.py\n")), "mix", 2, "패치가 표지 파일 하나가 아니다"),
            "empty_patch": (even_ok - {tasks[1]}, stub_rows(lambda rows: rows[0].update(**nopatch)), "mix", 2, "패치가 없거나 채점되지 않은 과제"),
            "patch_not_applied": (even_ok, stub_rows(), "mix", 2, "채점 보고서에서 패치가 적용되지 않은 과제"),
            "hog_ok": (set(), many(0, 8, **hog), "memhog", 0, "가짜 모델 대조 (memhog) 통과 — 8 과제 전부 메모리 상한에서 종료"),
            "hog_one_survived": (set(), mut(lambda rows: [r.update(**hog) for r in rows[:7]]), "memhog", 2, "컨테이너 메모리 상한에서 종료되지 않은 과제 1 개"),
            "hog_low_peak": (set(), mut(lambda rows: [r.update(**dict(hog, agent_peak_rss_mb=32700.0 if i else 5000.0)) for i, r in enumerate(rows)]), "memhog", 2, "최대 메모리가 상한의 90%"),
            "hog_memstop": (set(), many(0, 8, **hog), "memhog", 2, "③ MEM_STOP")}
    for name, (sv, m, mode, rc, text) in stub.items():
        kw = dict(skw); extra = {}
        if name == "patch_not_applied": extra["report"] = lambda j, r, rep: dict(rep, patch_successfully_applied=False) if j == 2 else rep
        if name == "hog_memstop": extra["memstop"] = True
        _mk(root, "ST_" + name, st, sv, stinp, "/ck/b", mutate=m, **kw, **extra)
        run("stub_" + name, ["stub", "--input", stinp, "--tag", "ST_" + name, "--mode", mode] + (["--golden", "G"] if mode == "mix" else []), rc, [text], not_text=nolack if rc == 0 else ())
    run("stub_without_golden", ["stub", "--input", stinp, "--tag", "ST_ok", "--mode", "mix"], 2, ["--golden 이 없다"])
    _mk(root, "ST_real_model", st, even_ok, stinp, "/ck/b", mutate=stub_rows(), **dict(skw, snap={}))
    def bash_only(rows):   # 실제 가짜 모델 (`sv1_stub_model.py`) 의 행 — 편집 감지가 모르는 셸 명령 하나로 패치를 넣고 끝낸다 (편집 도구 · git 관찰 없음. `git apply` 는 편집 감지가 안다 — 실제 대조 `sv1_c7_mix3` 은 16 행 중 8 행이 못 본 행이었다)
        for r in rows: r["response"]["output"] = [{"type": "reasoning"}] + fc("b", "execute_bash", {"command": "cd /workspace/proj && python3 /tmp/apply_fix.py"}, "ok") + fin
    _mk(root, "ST_bash", st, even_ok, stinp, "/ck/b", mutate=both(stub_rows(), bash_only), **skw)
    run("stub_scripted_rows_are_exempt_from_codeact_checks", ["stub", "--input", stinp, "--tag", "ST_bash", "--mode", "mix", "--golden", "G"], 0, ["가짜 모델 대조 (mix) 통과"], not_text=["⑭ 편집 감지가 못 본", "증인 검출력 없음"])
    _mk(root, "A_bash", tasks, set(tasks[:30]), inp, "/ck/b", mutate=mut(bash_only))   # 같은 행이 본 측정에 나오면 — 편집 감지가 패치 행을 못 본다
    run("agent_run_without_detected_edits_is_flagged", ["check", "--input", inp, "--tag", "A_bash"], 2, ["A_bash: ⑭ 편집 감지가 못 본 CodeAct 패치 행"])
    run("stub_run_was_not_a_stub", ["stub", "--input", stinp, "--tag", "ST_real_model", "--mode", "mix", "--golden", "G"], 2, ["④ 실행 환경 기록의 STUB=0 ≠ 기대 1"])
    # Fisher 검정의 값 (손 계산과 대조): 0/1000 대 5/500 → 500·499·498·497·496 / 1500·1499·1498·1497·1496 = 0.0040605
    p = fisher_p(0, 1000, 5, 500); ok = abs(p - 0.0040605) < 1e-6 and abs(fisher_p(3, 100, 3, 100) - 1.0) < 1e-9 and fisher_p(0, 10, 0, 10) == 1.0 and fisher_p(0, 1000, 6, 500) < P_DIFF
    results.append(ok); print(("[OK]  " if ok else "[FAIL]") + f" fisher_p: 0/1000 대 5/500 → {p:.7f} · 0/1000 대 6/500 → {fisher_p(0, 1000, 6, 500):.7f}")
    # ---- 검토 3 차 R1 · R2 — 표지 없는 고장 (빈 패치 · 편집했는데 빈 패치 · 패치 적용 실패) 과 임계 아래 표지 있는 고장의 합계. 과제 500 · B 는 두 번 잰다
    def mkB(nm, sv, m, nop, **kw):   # B 실행 + 재채점 (패치가 없는 행은 재채점 입력에서 빠진다)
        _mk(root, nm, t5, sv, inp5, "/ck/b", mutate=m, **kw); mk_rg("RG_" + nm, t5, sv, nop, inp5)
    sB = s5 - set(t5[:15]); sB2 = set(t5[1:61]) - set(t5[:15]); nop15 = list(base_i) + list(range(15))
    mkB("R_B_sil15", sB, both(base_m, silent(0, 15)), nop15); mkB("R_B_sil15b", sB2, both(base_m, silent(0, 15)), nop15)                     # 풀었을 15 과제의 패치가 조용히 빈다
    mkB("R_B_lost15", sB, both(base_m, silent(0, 15, [edit])), nop15); mkB("R_B_lost15b", sB2, both(base_m, silent(0, 15, [edit])), nop15)   # 같은 고장인데 편집 성공 관찰이 남았다
    run("review3_R1_silent_empty_in_one_b_run", r5 + pB("R_B_sil15", "R_B_clean2"), 2, ["⑫ R_B_sil15 와 R_B_clean2 의 표지 없는 빈 패치 비율이 다르다 (15/500 대 0/500"])
    run("review3_R1_silent_empty_in_both_b_runs_is_held", r5 + pB("R_B_sil15", "R_B_sil15b"), 4, ["판정: 보류 — 주 비교 (-2.90%", "는 B 가 낮다 인데 표지 없는 빈 패치가 더 많은 쪽 (B) 의 초과분 (3.00%) 이 전부 풀었을 행이었다면 구분 안 됨", "보류의 이유는 두 모델의 표지 없는 빈 패치 수 차이뿐이다"],
        not_text=nolack + ["판정: 구분됨", "판정: 구분 안 됨"])
    run("review3_R1_silent_empty_single_b", r5 + ["--b", "R_B_sil15", "--regrade", rgR + ",R_B_sil15:RG_R_B_sil15"], 3, ["판정: 보류", "SV1 판정 아님 — B 반복 없음"])
    run("review3_R1_lost_edit_in_one_b_run", r5 + pB("R_B_lost15", "R_B_clean2"), 2, ["⑫ R_B_lost15 와 R_B_clean2 의 편집했는데 빈 패치 비율이 다르다 (15/500 대 0/500"])
    run("review3_R1_lost_edit_in_both_b_runs_is_held", r5 + pB("R_B_lost15", "R_B_lost15b"), 4, ["판정: 보류 — 주 비교 (-2.90%", "편집했는데 빈 패치 15 ·"], not_text=nolack + ["판정: 구분됨", "판정: 구분 안 됨"])
    # ---- 검토 5 차 N1 — B 두 실행의 조용한 손실 (편집 흔적 있음 · 풀었을 15 과제) 이 A 의 행동 빈 패치 (고치고 되돌림 · 못 푼 15 과제) 와 같은 수다. ⓔ 의 순 차이는 0 — ⓐ 가 행마다 봐서 보류여야 한다
    undo5 = fc("u", "execute_bash", {"command": "cd /workspace/proj && git checkout -- . && git status"}, "On branch main\nnothing to commit, working tree clean\n")
    nopA = list(base_i) + list(range(100, 115))
    for nm, sv in (("R_AE1", s5), ("R_AE2", set(t5[1:61]))):
        _mk(root, nm, t5, sv, inp5, "/ck/a", mutate=both(base_m, silent(100, 15, [edit, undo5]))); mk_rg("RG_" + nm, t5, sv, nopA, inp5)
    r5e = ["compare", "--input", inp5, "--a", "R_AE1+R_AE2", "--aa", "R_AE1,R_AE2", "--golden", "L_G", "--noop", "L_NP"]; rgE = "R_AE1:RG_R_AE1,R_AE2:RG_R_AE2"
    pE = lambda x, y: ["--b", f"{x}+{y}", "--bb", f"{x},{y}", "--regrade", rgE + f",{x}:RG_{x},{y}:RG_{y}"]
    run("review5_N1_offsetting_lost_edit_is_held", r5e + pE("R_B_lost15", "R_B_lost15b"), 4,
        ["판정: 보류 — 주 비교 (-2.90%", "B 의 표지 있는 의심 행을 그 과제의 A 해결률로 바꾸면 구분 안 됨", "B 의 표지 있는 의심 행을 빼면 구분 안 됨"],
        not_text=nolack + ["판정: 구분됨", "판정: 구분 안 됨", "보류의 이유는 두 모델의 표지 없는 빈 패치 수 차이뿐이다", "의 초과분 (3.00%)"])
    # 같은 수의 편집했는데 빈 패치가 둘 다 못 푸는 과제에 나면 (모델의 행동) 바꿔 넣어도 값이 움직이지 않는다 — 보류가 아니다
    mkB("R_B_le100", s5, both(base_m, silent(100, 15, [edit])), nopA); mkB("R_B_le100b", set(t5[1:61]), both(base_m, silent(100, 15, [edit])), nopA)
    run("review5_N1_lost_edit_on_unsolved_tasks_is_not_held", r5e + pE("R_B_le100", "R_B_le100b"), 0, ["판정: 구분 안 됨", "편집했는데 빈 패치 15 ·"], not_text=nolack + ["판정: 보류", "판정: 구분됨"])
    # ---- 검토 4 차 H1 · H2 — 건너뜀 표지 · OpenHands 의 패치와 행의 패치 (⑱) · git 증인 · 표지 없는 빈 패치 수의 차이 (⑯ 의 최악 가정)
    gst = fc("g", "execute_bash", {"command": "cd /workspace/proj && git status"}, DEFAULT_GIT_OBS)
    skp = lambda n: (lambda j, r, tj: dict(tj, test_result={"git_patch": "", "skipped": True, "skip_reason": "completions_exist_no_result"}, history=[]) if j < n else tj)
    nopN = lambda n: list(base_i) + list(range(n)); sN = lambda n, sh=0: set(t5[sh:60 + sh]) - set(t5[:n])
    mkB("R_B_skip25", sN(25), both(base_m, silent(0, 25)), nopN(25), traj=skp(25))                                   # 풀었을 25 과제를 OpenHands 가 건너뛰었다 (상한 17)
    run("review4_H1_skipped_rows_over_cap", r5 + pB("R_B_skip25", "R_B_clean2"), 2, ["R_B_skip25: ⑭ OpenHands 가 건너뛰었거나 (재시도 뒤 빈 패치) 궤적 출력이 없는 행 25 개 > 상한 17"])
    mkB("R_B_skip4", sN(4), both(base_m, silent(0, 4)), nopN(4), traj=skp(4)); mkB("R_B_skip4b", sN(4, 1), both(base_m, silent(0, 4)), nopN(4), traj=skp(4))   # 상한 · ⑮ 아래 — 그래도 표지 있는 의심 행이다
    run("review4_H1_skipped_rows_below_cap_are_marked", r5 + pB("R_B_skip4", "R_B_skip4b"), 4,
        ["판정: 보류 — 주 비교 (-0.70%", "는 B 가 낮다 인데 B 의 표지 있는 의심 행을 그 과제의 A 해결률로 바꾸면 구분 안 됨"], not_text=nolack + ["판정: 구분됨", "⑭", "⑮"])
    mkB("R_B_notraj25", sN(25), both(base_m, silent(0, 25)), nopN(25), traj=lambda j, r, tj: None if j < 25 else tj)   # 궤적 출력이 아예 없다 (시간 초과 · 메모리 초과가 아닌데)
    run("review4_H1_no_trajectory_output_over_cap", r5 + pB("R_B_notraj25", "R_B_clean2"), 2, ["R_B_notraj25: ⑭ OpenHands 가 건너뛰었거나 (재시도 뒤 빈 패치) 궤적 출력이 없는 행 25 개 > 상한 17"])
    mkB("R_B_gp1", sN(1), both(base_m, silent(0, 1)), nopN(1), traj=lambda j, r, tj: dict(tj, test_result={"git_patch": "diff --git a/x.py b/x.py\n"}) if j == 0 else tj)   # OpenHands 는 패치를 뽑았는데 행에는 없다 — 한 행이어도
    run("review4_H1_openhands_patch_differs_from_row", r5 + pB("R_B_gp1", "R_B_clean2"), 2, ["R_B_gp1: ⑱ OpenHands 가 뽑은 패치"])
    mkB("R_B_wit15", sN(15), both(base_m, silent(0, 15, [edit, gst])), nopN(15)); mkB("R_B_wit15b", sN(15, 1), both(base_m, silent(0, 15, [edit, gst])), nopN(15))   # 마지막 git 관찰에 고친 것이 보였는데 패치가 비었다 (상한 8)
    run("review4_H2_git_witness_rows_over_cap", r5 + pB("R_B_wit15", "R_B_wit15b"), 2, ["R_B_wit15: ⑭ 에이전트의 마지막 git 관찰에는 고친 것이 보였는데 패치가 빈 행 15 개 > 상한 8", "⑮ A 와 B 의 git 에는 보였는데 빈 패치 비율이 다르다 (0/1000 대 30/1000"])
    mkB("R_B_wit4", sN(4), both(base_m, silent(0, 4, [edit, gst])), nopN(4)); mkB("R_B_wit4b", sN(4, 1), both(base_m, silent(0, 4, [edit, gst])), nopN(4))           # 상한 아래 — 표지 있는 의심 행
    run("review4_H2_git_witness_rows_below_cap_are_marked", r5 + pB("R_B_wit4", "R_B_wit4b"), 4, ["판정: 보류 — 주 비교 (-0.70%", "B 의 표지 있는 의심 행을 그 과제의 A 해결률로 바꾸면 구분 안 됨"], not_text=nolack + ["판정: 구분됨", "⑭", "⑮"])
    # 가려진 향상 — B 가 실제로 더 푸는데 (75 대 60) 풀었을 15 과제의 패치가 증인 없이 조용히 빈다 (두 실행 모두). 주 비교는 "구분 안 됨" 이고, 빈 패치가 많은 쪽을 올리면 "B 가 높다" 다
    mkB("R_B_mimp", set(t5[15:75]), both(base_m, silent(0, 15)), nopN(15)); mkB("R_B_mimpb", set(t5[16:76]), both(base_m, silent(0, 15)), nopN(15))
    run("review4_H2_improvement_masked_by_silent_empty_is_held", r5 + pB("R_B_mimp", "R_B_mimpb"), 4,
        ["판정: 보류 — 주 비교 (+0.00%", "는 구분 안 됨 인데 표지 없는 빈 패치가 더 많은 쪽 (B) 의 초과분 (3.00%) 이 전부 풀었을 행이었다면 B 가 높다"], not_text=nolack + ["판정: 구분됨", "판정: 구분 안 됨"])
    # 빈 패치 수가 달라도 판정의 종류가 그대로면 보류가 아니다 — B 가 크게 더 푼다 (130 대 60) + 못 푼 과제의 빈 패치 15 행
    mkB("R_B_upemp", set(t5[:130]), both(base_m, silent(300 + 20, 15)), list(base_i) + list(range(320, 335))); mkB("R_B_upempb", set(t5[1:131]), both(base_m, silent(300 + 20, 15)), list(base_i) + list(range(320, 335)))
    run("review4_H2_empty_count_difference_alone_is_not_a_hold", r5 + pB("R_B_upemp", "R_B_upempb"), 0, ["판정: 구분됨 — B 가 높다", "표지 없는 빈 패치의 수 — A 0/1000 · B 30/1000"], not_text=nolack)
    af = lambda j, r, rep: dict(rep, resolved=False, patch_successfully_applied=False, tests_status=ts([], ["f1", "f2"], [], ["p1", "p2", "p3"])) if j < 20 else rep
    mkB("R_B_af20", s5 - set(t5[:20]), base_m, base_i, report=af); mkB("R_B_af20b", set(t5[1:61]) - set(t5[:20]), base_m, base_i, report=af)   # 풀었을 20 과제의 패치가 채점 때 적용되지 않는다
    run("review3_R1_apply_failure_in_both_b_runs", r5 + pB("R_B_af20", "R_B_af20b"), 2, ["R_B_af20: ⑭ 채점 보고서에서 패치 적용이 실패한 행 20 개", "⑮ A 와 B 의 패치 적용 실패 비율이 다르다 (0/972 대 40/972"])
    # R2 — B 가 실제로 더 푸는데 (81 대 60) 풀었을 21 과제가 표지 있는 고장 (other 9 · 도구 호출 없음 3 · 시간 초과 9 — 종류마다 실행별 임계와 ⑮ 아래) 에 걸려 차이가 가려진다
    mk_m, mk_i = infra_rows(0, (9, 3, 9)); nopm = list(base_i) + list(mk_i)
    mkB("R_B_mask21", set(t5[21:81]), both(base_m, mk_m), nopm); mkB("R_B_mask21b", set(t5[22:82]), both(base_m, mk_m), nopm)
    run("review3_R2_true_difference_masked_by_marked_rows", r5 + pB("R_B_mask21", "R_B_mask21b"), 2, ["⑮ A 와 B 의 표지 있는 의심 행 합계 비율이 다르다 (28/1000 대 70/1000"], not_text=["⑭", "⑨", "② ", "other 비율", "시간 초과 비율", "도구 호출 없음 비율"])
    # 행 사실 — 인프라 문구 (꼬리) · 표지 없는 빈 패치 · 편집했는데 빈 패치 · /testbed · finish
    def facts(rows):
        seq = lambda *cs: [{"type": "reasoning"}] + [y for c in cs for y in c]
        rows[0]["response"]["output"] = seq(fc("a", "execute_bash", {"command": "ls"}, "x" * 7000 + " AgentRuntimeTimeoutError: Runtime failed to return execute_action before the requested timeout"), fin)   # 꼬리의 런타임 오류
        for i in range(1, 12): rows[i].update(**nopatch)
        rows[1]["response"]["output"] = seq(fc("a", "str_replace_editor", {"command": "create", "path": "/workspace/p/repro.py"}, "File created successfully at: /workspace/p/repro.py"),
                                            fc("b", "execute_bash", {"command": "python repro.py; rm repro.py"}, "ok"), fin)                                # 만들고 지운 파일 → 편집이 아니다
        rows[2]["response"]["output"] = seq(edit, fc("b", "execute_bash", {"command": "git checkout -- ."}, "ok"), fin)                                  # 고치고 되돌림 → 편집했는데 빈 패치가 아니다
        rows[3]["response"]["output"] = seq(fc("a", "execute_bash", {"command": "cd /testbed && sed -i 's/a/b/' x.py"}, ""), fin)                       # /testbed 를 셸로 고침
        rows[4]["response"]["output"] = seq(edit, fin)                                                                                                     # 편집했는데 빈 패치
        rows[5].update(agent_error_kind="max_iteration"); rows[5]["response"]["output"] = seq(edit)                                                        # 턴 한도 + 편집 + 빈 패치
        rows[6]["response"]["output"] = seq(fc("a", "execute_bash", {"command": "ls"}, "ok"), fin)                                                         # 표지 없는 빈 패치
        co = lambda i: fc(f"u{i}", "execute_bash", {"command": "git checkout -- ."}, "ok"); edit2 = [dict(o, call_id="e2") for o in edit]             # 검토 5 차 N1 — 되돌림은 마지막 편집 뒤의 것만 센다
        rows[7]["response"]["output"] = seq(co(1), edit, fin)                                                                                              # 되돌리고 나서 고침 → 편집했는데 빈 패치
        rows[8]["response"]["output"] = seq(edit, fc("v", "str_replace_editor", {"command": "undo_edit", "path": "/workspace/proj/x.py"}, "Last edit to /workspace/proj/x.py undone successfully."), edit2, fin)   # 고침 · 되돌림 · 다시 고침
        rows[9]["response"]["output"] = seq(fc("a", "execute_bash", {"command": "git stash && sed -i 's/a/b/' x.py"}, ""), fin)                           # 한 명령 안에서 되돌림이 먼저
        rows[10]["response"]["output"] = seq(fc("a", "execute_bash", {"command": "sed -i 's/a/b/' x.py && git checkout -- ."}, ""), fin)                  # 한 명령 안에서 되돌림이 나중 → 아니다
        rows[11]["response"]["output"] = seq(edit, co(1), edit2, co(2), fin)                                                                               # 마지막 편집 뒤에 되돌림 → 아니다
    _mk(root, "RF", tasks, set(), inp, "/ck/b", mutate=mut(facts)); IDS.clear(); prf = []; TF = load_tag(root, "RF", tasks, dict(EXPECT), prf)
    got = [(x["infra"], x["empty_clean"], x["lost_edit"], x["tb"], x["fin"]) for x in TF["rows"][:12]]
    want = [(True, False, False, False, True), (False, True, False, False, True), (False, True, False, False, True), (False, True, True, True, True), (False, True, True, False, True),
            (False, True, True, False, False), (False, True, False, False, True),
            (False, True, True, False, True), (False, True, True, False, True), (False, True, True, False, True), (False, True, False, False, True), (False, True, False, False, True)]
    ok_m = [marked(x) for x in TF["rows"][4:8]] == [True, True, False, True] and [marked_core(x) for x in TF["rows"][4:8]] == [False] * 4   # 편집했는데 빈 패치는 ⑯ 의 marked 에만 든다 (건강 지표의 합계에는 아니다)
    results.append(ok_m); print(("[OK]  " if ok_m else "[FAIL]") + " row_marked: 편집했는데 빈 패치 행은 ⑯ 의 의심 행이고 건강 지표의 표지 있는 의심 행 합계에는 들지 않는다")
    ok = got == want and not prf; results.append(ok); print(("[OK]  " if ok else "[FAIL]") + " row_facts: (인프라 문구, 표지 없는 빈 패치, 편집했는데 빈 패치, /testbed, finish) 열두 행" + ("" if ok else f" {got} {prf}"))
    print(f"자가 시험: {sum(results)}/{len(results)}" + (" — 전부 기대대로" if all(results) else " — 실패 있음"))
    return 0 if all(results) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("smoke", "check", "compare", "stub"):
        p = sub.add_parser(name); p.add_argument("--input", required=True); p.add_argument("--root", default=f"{NRL}/p0_measure/swe")
        p.add_argument("--snap-dir", default=f"{NRL}/p0_measure/swe_verified/snap"); p.add_argument("--no-snap", action="store_true")
        p.add_argument("--expect", action="append", default=[]); p.add_argument("--regrade"); p.add_argument("--engine-ok", action="append", default=[])
        if name != "compare": p.add_argument("--tag", required=True)
        if name == "check": p.add_argument("--k", type=int, default=1)
        if name == "stub": p.add_argument("--mode", required=True, choices=("mix", "memhog")); p.add_argument("--golden")
        if name == "compare":
            p.add_argument("--a", required=True); p.add_argument("--b", required=True); p.add_argument("--k", type=int, default=1); p.add_argument("--aa"); p.add_argument("--bb")
            p.add_argument("--golden"); p.add_argument("--noop")
    p = sub.add_parser("selftest"); p.add_argument("dir")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return cmd_selftest(os.path.abspath(a.dir))
    IDS.clear(); a.root = os.path.abspath(a.root); expect = dict(EXPECT)
    for kv in a.expect:
        key, val = kv.split("=", 1); assert key in EXPECT, f"모르는 기대 조건 {key}"; expect[key] = val
    if a.expect: print("기대 조건을 인자로 바꿨다: " + " ".join(a.expect))
    return {"compare": cmd_compare, "stub": cmd_stub}.get(a.cmd, cmd_single)(a, expect, bool(a.expect))


if __name__ == "__main__":
    sys.exit(main())
