# alpha RL — Known Issues & Fixes

alpha RL 단계(NeMo-RL)의 사고·수정 기록 전문이다 (최신순). [`../CLAUDE.md`](../CLAUDE.md) 의 "함정 표"가 이 문서의 한 줄 요약이다.
새 사고는 **여기에 서사를 쓰고 함정 표에는 한 줄만** 추가한다. 날짜는 절대 표기한다.
2026-10-07 이관: 워크스페이스 `project_s/NEMO_RL_SETUP.md` §4 원장 21건과 Pai `KNOWN_ISSUES.md` 10-06 항목의 RL 측 서사를 옮겼다.
pre-train·SFT·벤치 쪽 사고는 Pai `examples/alpha/docs/KNOWN_ISSUES.md` 가 정본이다.
2026-10-21 부터 새 항목은 증상·기전·대응·교훈에 더해 **선행 사례**(upstream · 프론티어 · Nemotron 3 Ultra)와 **독립 검증**(판정·반론 요지) 줄을 둔다 (`problem-diagnosis` skill).

2026-11-12 정리: **2026-10-07 이전 항목** (RL 준비 단계 — 스케줄러 재개 assert · HF 반출 토크나이저 · async_save · strict 도구 제약 디코딩 · batched tokens · 첫 턴 길이 · pidfd refit · R4 NaN · 장문맥 단편화 OOM · 턴 경계 · Gym 렌더 차이 · 엔진 동등성 · **GDN 재귀 상태 bf16** · zero-centered RMSNorm · **환경 원장 #1~#27**) 은 [`archive/KNOWN_ISSUES_2026-08_10-07.md`](archive/KNOWN_ISSUES_2026-08_10-07.md) 로 옮겼다.



## SWE-V 측정의 에이전트 시간 한도 걸림 (동시 128 에서 265/500 · 동시 16 에서도 재발) — 컨테이너의 모든 git 이 NFS 위 같은 git 시스템 설정 파일을 열고 닫아 NFS 클라이언트가 5 초 단위로 기다렸다 (2026-12-17, 진단 "확인 (범위 한정)" · 수정은 승인 대기)

- **증상**: 최종 평가의 SWE-bench Verified 측정 (Gym `swe_agents` + Apptainer, main1, 500 과제, 과제당 한도 1,800 초 — 준비 시간 포함, 결정 122). 체인 `r1217` (동시 128): `sv1_m1a_r1217` 265/500 · `sv1_m2a_r1217` 112/500 이 한도에 걸렸다. 체인 `c16` (동시 16, 결정 125): `sv1_m1a_c16` 0/500 (해결 68), `sv1_m2a_c16` 은 19:51 에 106 행 중 10. 한도에 걸린 행은 준비 (런타임 연결 + 초기화) 만 673 ~ 1,214 초였고 궤적 내용 (호출 수 · 명령 종류 · 반복) 은 끝난 행과 같다. 한도에 걸리면 패치가 0 이다. 느린 상태는 구간으로 나타났다 사라지기를 되풀이한다 (main1 표본에서 대기자 10 이상: 19:10 창 48/60 · 19:30 창 11/60 · 19:40 창 24/60).
- **기전 (독립 검증 "확인 (범위 한정)")**: ① 한도는 준비 시간을 포함한다 (`swe_agents/app.py:1977-1981`). ② OpenHands 설치 트리 (NFS) 의 miniforge git 은 시스템 설정 경로가 바이너리에 박혀 있다 — `$NRL_ROOT/gym_cache/swe_agents/swe_openhands_setup/nv-OpenHands-dd7d06ea/<sha>/miniforge3/etc/gitconfig` (402 B, HTTPS 인증서 경로 세 줄). 컨테이너 안의 모든 git 이 실행마다 이 파일을 2 ~ 4 번 열고 닫는다. ③ 한 NFSv4 클라이언트에서 같은 사용자 · 같은 파일의 OPEN 과 CLOSE 가 겹치면 커널이 open stateid 순서를 맞추려고 5 초 단위로 기다린다 (`nfs_set_open_stateid_locked`, 커널 6.5.0-15 · NFS 4.2 · 위임 없음). ④ 과제 저장소 초기화 (git 수백 번) 가 6 ~ 8 롤아웃 이상에서 겹치면 git 한 번이 5 ~ 15 초가 되고 준비가 수백 초로 는다. 근거: 열기 대기 중인 프로세스의 경로 판독 세 번이 전부 그 파일 (19:03 557/557 · 19:37 246/246 · 20:03 473/473), git 단독 명령의 중앙 지연이 준비 동시 수 0 ~ 3 에서 0.21 초 · 8 이상에서 13.6 초, 단순 비 git 명령은 전 구간 0.2 초.
- **반증 시험 (CPU, sub1)**: 같은 NFS git 을 동시 16 으로 되풀이 — 시스템 설정이 NFS 면 62 회 · 4.5 초 이상 멈춤 36, `GIT_CONFIG_NOSYSTEM=1` 이면 34,181 회 · 0, 로컬 디스크면 33,882 회 · 0 (`c16/falsify/arms_run1.out`). 검증자가 팔 순서 · 쉼 · 실제 저장소 명령으로 바꿔도 같았다. 실행기와 같은 Apptainer 옵션의 컨테이너 16 개에서도 같다: 그대로 48 회 · 멈춤 26 / 호스트 환경 `APPTAINERENV_GIT_CONFIG_NOSYSTEM=1` 30,323 회 · 0 / `APPTAINER_BIND` 로 로컬 사본을 NFS 경로 위에 덮으면 30,109 회 · 0 (`c16/falsify/container_arms_run2.out`).
- **확인하지 않은 범위 · 남는 경로**: 같은 기전이 다른 공유 NFS 파일에서도 난다 — OpenHands 저장소의 `.git/*` (롤아웃 시작마다 git 8 ~ 15 번, 운영 관측 `.git/config` 3 건, 공유 NFS 저장소 시험 30/31 멈춤) 와 NFS 파이썬 import (N16 에서 24/97). 검증자 추정 규모는 롤아웃당 한 번 60 ~ 180 초 상한이고 동시 시작 무리에서만 겹친다. 숨은 재시도 (`m2a` 6/120 로그, 시도당 51 ~ 216 초) 는 행 필드에 들어가지 않는다. `m2a` 가 `m1a` 보다 심한 이유 (NFS 왕복 시간 상승 대 한도 걸림의 동기화) 는 가르지 못했다. 동시 128 의 정체에서 이 파일이 차지한 몫은 경로를 읽지 않아 모른다.
- **진단 경과**: 진단서 v1 ~ v3 은 독립 검증에서 반박됐다 (v1 "NFS 5 초 대기가 주원인" 에는 같은 대기가 있던 과거 실행에 한도 걸림이 거의 없었다는 반론). v4 는 "동시 128 의 NFS 클라이언트 정체" 까지만 주장하고 "동시 16 이면 생기지 않는다" 를 예측으로 남겼다 — `m1a` 에서 맞고 `m2a` 에서 깨졌다. v5 가 촉발 파일을 짚었고 v6 이 2 단계의 최소 수정을 반영했다. 내 오류 셋: 19:10 보고의 "느린 상태가 75 분 넘게 풀리지 않는다" 와 v5 의 "18:46 이후 한도 0" (둘 다 끝난 행만 센 값 — 19:52 재집계 31 행 · 한도 1), v5 반증 시험 해설 "닫기가 없어서" (가르는 것은 한 프로세스가 같은 파일을 짧은 간격으로 여러 번 열고 닫는가다).
- **선행 사례**: 리눅스 NFS — open stateid 순서를 맞추려는 5 초 대기 (Trond Myklebust 2017 패치 · linux-nfs 2023 "Reoccurring 5 second delays during NFS calls" · "Fix a regression in nfs_set_open_stateid_locked"). upstream Gym · OpenHands 이슈에서는 찾지 못했다 (범위: Gym `swe_agents` 이슈 · Ultra 공개 SWE 레시피). Ultra 공개 SWE 레시피의 한도는 3,600 초 · Gym 기본 2,700 초다. 과거 gpu06 경로 (mini-swe-agent + Docker) 는 설치 트리 · 과제가 로컬 디스크라 이 대기가 생길 수 없었다.
- **독립 검증**: 새 에이전트 (opus · xhigh · 읽기 전용) 두 단계. 1 단계 (증상만): 후보 아홉 중 이 기전이 1 순위, 노드 자원 · 서버 지연 · 재채점 잔재 · 위임은 기각. 2 단계 판정 **확인 (범위 한정)** — "방향을 뒤집을 경로는 자료에 없다" (한도 10 행은 준비만 673 ~ 1,214 초, 준비 100 초 미만 37 행은 한도 0). 반론 다섯: 원인 문장의 "파일 하나" · 반증 시험 해설 · 증상 절의 생존 편향 · 표본 수의 계산 규칙 · 숨은 재시도. 고지: 검증자가 1 단계 전에 커밋 제목 (`0264dbc9a`) 을 봤다 (앵커링 위험). 진단서 `$NRL_ROOT/diag/swev_m1a_iowait_20261217/c16/DIAGNOSIS_v6.md`, 검증자 산출물 같은 곳 `verify5/`.
- **조치**: 아직 없다 — 수정안 (git 이 NFS 의 시스템 설정을 열지 않게 한다) 은 승인 대기다. 체인 `c16` 은 그대로 돌고 있다 (중단은 승인 대상).
- **교훈**: ① 동시 수를 낮춘 것은 원인을 없앤 것이 아니라 겹칠 확률만 줄였다 — 예측이 한 실행에서 맞았다고 조건을 확정하지 않는다. ② 끝난 행만 세는 중간 집계는 느린 행을 빠뜨린다 — 진행 중 판독은 "시작한 지 한도 시간이 지난 행" 으로 한다. ③ NFS 위 설치 트리를 여러 프로세스가 같이 쓰면 바이너리에 박힌 설정 경로가 공유 파일이 된다.

## 공용 외부 호스트 gpu06 이 전역 OOM 두 번 · load 714 로 응답 불능 — 우리 SWE-V 평가의 인스턴스 컨테이너 안 python 이 368 GB · 310 GB 까지 자랐다 (2026-12-16 14:40 ~ 15:33, ✅ 사용자 지시로 체인 중단 · 우리 컨테이너 60 개 제거 뒤 회복 — 평가는 컴퓨팅 노드로 옮긴다, 결정 121)

- **증상**: MOPD2 학생 (`mopd2/s2` step 120) 의 에이전틱 체인이 11:18 부터 gpu06 `alpha-eval` 컨테이너에서 SWE-bench Verified 예측을 만들고 있었다 (Pai `eval_sft/run_swe.sh`, mini-swe-agent 워커 96, 인스턴스마다 Docker 컨테이너). main1 fleet 로 오는 요청이 14:55 ~ 14:56 에 2 분 끊겼다 회복했고, 15:15:00 ~ 15:15:10 에 프롬프트 처리량이 20.6 만 → 0 tok/s 로 떨어진 뒤 회복하지 않았다. 15:15:38 부터 gpu06 접속은 TCP 는 되는데 SSH 배너가 오지 않았고, 15:22:32 에 역터널이 끊겼다. 사용자가 15:24 쯤 "gpu06 상태가 이상하다" 고 알렸다
- **확인한 것 (15:27 ~ 15:29, gpu06 커널 기록 · 프로세스 표 · 읽기만)**: ① 전역 OOM 이 14:40:02 · 15:09:57 두 번. 두 번 다 죽은 프로세스가 `alpha-eval` cgroup 안의 python 이다 — anon-rss 367,914,732 kB (368 GB) · 309,846,880 kB (310 GB). 호스트 RAM 은 503 GiB, swap 8 GB 는 가득 찼다 ② 15:27:58 load average 713.71 / 812.17 / 497.87 (64 코어), 메모리 압력 `some avg300=83.04 · full avg300=67.68` ③ 15:28:30 프로세스 표: `alpha-eval` 237 프로세스 · RSS 116.4 GiB · CPU 581%, 다른 컨테이너 전부 합쳐 73.2 GiB · 36.6% ④ 15:29:32 `alpha-eval` 안: 세 번째로 자라던 python3 가 93.2 GiB (분당 약 3 GiB, 14:42 쯤 시작 — 47 분째). 부모가 sympy 인스턴스 컨테이너의 `bash -c "cd /testbed && python3 << 'EOF' …"` 로, 모델이 낸 명령이다. 다른 sympy 컨테이너에는 `imageset` 을 `list()` 로 펼치는 python 셋이 각 4.9 ~ 5.9 GiB · CPU 60% 로 돌고 있었다 ⑤ 안쪽 Docker 의 컨테이너 66 개 중 64 개가 이번 런의 `minisweagent-*` (sympy 50 · sphinx 14), 나머지 둘은 이번 런 것이 아니다 ⑥ 예측 411 / 500 (빈 패치 150)
- **기전**: 인스턴스 컨테이너에 메모리 상한이 없다 (`run_swe.sh` · mini-swe-agent Docker 환경). 모델이 끝나지 않는 sympy 계산을 명령으로 내면 그 프로세스가 호스트 메모리를 다 쓸 때까지 자란다 — 커널이 전역 OOM 으로 죽이기 전까지 swap 과 회수 때문에 호스트 전체가 멈춘다. 47 분째 돌던 프로세스가 있었으므로 에이전트의 명령 시간 한도는 컨테이너 안 프로세스를 끝내지 못했다 (관측 1 건). 죽은 두 프로세스가 어떤 명령이었는지는 남아 있지 않다. gpu06 은 다른 사용자의 컨테이너와 함께 쓰는 호스트다
- **조치 (사용자 지시 15:30 "gpu06서버를 터지지 않게 하는게 중요해 … gpu06은 사용하지 말고")**: 15:32:01 ~ 15:32:07 main1 체인 프로세스 그룹과 역터널 유지기를 pid 로 종료 — 원격 생성이 죽으면 `run_swe.sh` 가 gpu06 에서 채점 (`swebench eval -j 96`) 과 TB-2.1 · τ³ 를 이어 띄우므로 부모부터 내렸다. 15:32:36 ~ 15:33:14 `alpha-eval` 안의 mini-swe-agent 실행기 · 그 부모 셸 · tau_proxy 를 종료하고, 실행 중이던 `minisweagent-*` 컨테이너 60 개를 제거했다 (93 GiB 프로세스가 든 것부터, 오류 0 줄). 이번 런 것이 아닌 컨테이너 둘 · 이미지 · 예측 디렉토리는 건드리지 않았다. 15:33:32 gpu06: load 11.54 · 메모리 사용 95 GiB / 여유 401 GiB · 메모리 압력 avg10 0.00. main1 에서 gpu06 으로 가는 ssh 는 0 개. 15:37 main1 fleet 를 Pai `stop_fleet.sh` 로 내렸다 (GPU 8 장 0 MiB)
- **영향**: ① gpu06 의 다른 사용자 작업이 14:40 ~ 15:33 사이에 멈추거나 느려졌을 수 있다 (우리 쪽에서 확인할 수 없다) ② MOPD2 `s2` 의 SWE-V 는 무효다 — 예측 생성이 411 / 500 에서 멈췄고, 두 번의 호스트 정지와 연결 끊김을 겪었고, 채점하지 않았다. TB-2.1 · τ³ 는 시작하지 않았다 ③ sub1 체인 (T1 · T3 · RULER · 시작점 T1) 은 gpu06 을 쓰지 않아 그대로 돈다 ④ 이전 gpu06 측정 (MOPD1 학생 SWE-V 12.0 등) 에서 같은 일이 있었는지는 확인하지 않았다 — 그때의 커널 기록을 보지 않았다
- **모르는 것**: 죽은 두 프로세스의 명령 · 그 인스턴스. 다른 사용자 부하의 몫 (15:28 에 73 GiB 로 OOM 크기와는 거리가 멀다). 명령 시간 한도가 프로세스를 못 끝낸 이유 (mini-swe-agent Docker 환경의 코드를 읽지 않았다)
- **교훈**: ① 모델이 낸 명령을 실행하는 평가는 컨테이너별 메모리 상한과 호스트 중단 조건 없이 돌리지 않는다. 기동 게이트 A3 은 디스크 여유만 봤다 (09-08 디스크 사고의 대책) — 메모리 · 부하는 보지 않았다 ② 공용 호스트에서는 우리 부하의 상한을 호스트 자원이 아니라 우리 몫으로 정한다 ③ 요청 도착이 끊기는 2 분짜리 정지 (14:55) 가 첫 OOM 의 흔적이었다 — fleet 쪽 지표만 보는 감시는 원격 호스트의 상태를 알려 주지 않는다 ④ 컴퓨팅 노드의 제공 경로 (Gym `swe_agents` + Apptainer) 는 컨테이너 프로세스 트리의 RSS 를 1 초마다 재서 상한 (`apptainer_memory_limit_mb`, 실행기 기본 32,768 MB) 을 넘으면 컨테이너를 죽이고 그 롤아웃을 `oom` 으로 표시한다 (`swe_agents/app.py` `_memory_watchdog`)
- **선행 사례**: Pai 함정 표 09-08 — SWE 수집이 gpu06 디스크를 고갈시킨 사고 (대책이 게이트 A3 의 디스크 여유 300 GB). upstream Gym 은 같은 문제를 메모리 감시로 다룬다 (위 ④). mini-swe-agent upstream 의 이슈는 찾아보지 않았다. 프론티어 · Ultra 의 평가 하니스 자원 한도는 조사하지 않았다
- **독립 검증**: 하지 않았다. 사용자가 원인 파악보다 gpu06 보호를 먼저 지시했고 (15:30), gpu06 쪽 원인은 커널 기록의 OOM 줄 두 개로 직접 읽힌다. 위 "기전" 의 명령 시간 한도 부분은 관측 1 건에 기댄 추정이다

## LCB 재측정이 서버 16/16 준비 뒤 롤아웃 0 건으로 멈춤 — 리포 밖 측정 스크립트에 남은 옛 노드 주소 (2026-12-16 10:09 ~ 10:41, ✅ 주소 교정 뒤 새 tag 로 재기동 · 생성 확인)

- **증상**: `runs/eval_lcb.sh lcb_mopd1_recheck_1216=<mopd1 120> lcb_mopd2_s2_120=<mopd2 hf_s2 120>` (10:09:05 기동, commit `edce2c1a3`, 결정 119). 10:12:11 `servers ready: 16/16`, 10:12:35 `servers up` 뒤 26 분 동안 `rollouts.jsonl` 0 바이트 · 두 노드 GPU 16 장 사용률 0%. `env_start.log`: `Waiting for 16 model endpoint(s) to answer: http://10.0.37.4:8000/v1 …` → 10:23 `Error: 16 model endpoint(s) never answered within 600s` → Gym 이 자기 Ray 와 서버를 내렸다. `eval_run.log`: `gym eval run` 클라이언트가 내려간 agent 서버 `127.0.0.1:10963` 에 `ClientOSError` 재시도만 반복 (retry 1,815 · 927 초 · 누적 479,100 건) — 실행기는 끝나지 않는다.
- **원인 (자명한 주소 오류 — 진단 절차의 독립 검증에서 제외)**: `$NRL_ROOT/p0_measure/run_measure.sh` 14 행이 노드 주소를 `10.0.37.4 10.0.37.2` 로 하드코딩하고 있었다 (수정 시각 10-08). 세션을 다시 만든 뒤 주소는 main1 10.0.45.4 · sub1 10.0.45.2 다. 확인: 옛 주소 :8000 연결 안 됨 · 지금 주소의 서버 16/16 응답. `eval_lcb.sh` 본체의 준비 확인은 역할 이름에서 풀도록 이미 고쳐져 있어 16/16 을 보고 측정으로 넘어갔다 — 실행기와 측정 스크립트가 서로 다른 주소를 봤다. 11-11 뒤로 LCB 를 돌린 적이 없어 드러나지 않았다.
- **조치**: 10:41:06 멈춘 실행기 (pid 2382640 의 프로세스 그룹 3 개) SIGTERM → fleet 내림 (main1 `stop_fleet.sh` · sub1 `ray_serve_alpha.py stop`, 10:42 GPU 16 장 해제) → `run_measure.sh` 14 행을 `getent hosts main1 · sub1` 풀이로 교정 (원본 `run_measure.sh.bak_20261216`, bash 로 16 주소 확인) → 10:42:52 새 tag `lcb_mopd1_recheck_1216b` 로 재기동. 10:44:42 `servers ready: 16/16`, 10:49 `Collecting rollouts 320/1288` · GPU 16 장 99% · 준비 검사 실패 문구 0 · `ClientOSError` 0. 공용 스크립트 수정을 먼저 하고 사용자에게 보고했다 (죽은 주소의 복원, 측정 조건 무변경). 실패한 tag 디렉토리 `lcb_mopd1_recheck_1216` (입력 사본 18 GB 포함) 는 그대로 둔다.
- **남은 것**: `gym eval run` 은 환경이 내려가도 재시도만 하며 끝나지 않는다 — 실행기에 "환경이 죽었는가" 검사가 없다. 감시는 `env_start.log` 의 `never answered` 와 GPU 사용률로 한다. `run_measure.sh` 는 리포 밖이라 git 이력이 없다 (`p03_orchestrate.sh` · `p04_measure.sh` · `p04b_measure.sh` 도 이 스크립트를 부른다).
- **같은 날 먼저 본 것**: main1 에 FlashInfer `gdn_prefill_sm90` 캐시가 없어 첫 서버 기동이 45 분 걸렸다 (GPU 1 장 선빌드 09:21:45 → 10:07:58, 함정 표 12-01). 한도는 `eval_lcb.sh` 30 분 · Pai `run_suite.sh` 20 분이다 — 세션을 다시 만든 노드에서는 벤치 전에 한 장으로 먼저 띄운다.
- **선행 사례**: 조사하지 않음 (주소 오류). **독립 검증**: 제외 — 오류 문구의 주소와 `getent` 결과의 대조로 원인이 정해진다.

## 본 런 `teacher_mixed/s1` 이 step 10 에서 오류 없이 멈춤 — Gym calendar 채점 서버의 이벤트 루프가 요청 하나에 묶였다 (2026-12-12 20:36 ~ 12-13 17:41, ✅ 고치기 전 실제 서버에서 재현 · Gym 패치 0005 로 수정 · `s1` 중단 뒤 `s2` 로 새로 기동 — 결정 112)

- **증상**: 미학습 풀 혼합 teacher 본 런 (`results/alpha/teacher_mixed/s1`, 17:02:45 기동, commit `bf5632f49`). step 9 는 314 초에 끝났고 step 10 머리글이 20:37 ~ 20:39 에 찍힌 뒤 진행이 없다 (2026-12-12 22:09 현재도 같다). 드라이버 로그에 오류 문구는 없고 대기 문구만 반복된다. `rollout_groups.jsonl`: target 9 는 해소 302 그룹 (calendar 31, 마지막 20:36:16) · 유지 88 / 128 (21:15 뒤로 증가 없음), target 10 은 해소 284 그룹 · calendar 0. 미해소 그룹 146 + 164 개는 전부 calendar 다 (롤아웃 837 + 2,624 = 3,461). sub1 학습 GPU 8 장 0%, 22:07 에는 main1 8 장도 0%.
- **기전 (독립 검증 "확인")**: ① Gym calendar 리소스 서버 (pid 2782282, 한 프로세스, uvloop) 의 주 스레드가 GIL 을 쥔 C 호출 한 번 안에 있다 — 상태 R, utime 초당 100 틱, 주 스레드 `voluntary_ctxt_switches` 165,581 고정, stime 은 85 분에 1 틱, 같은 프로세스의 python 보조 스레드는 자발적 문맥 전환 초당 약 197 회 (GIL 전환 간격 5 ms 의 상한). 순수 python 루프라면 주 스레드의 문맥 전환이 늘어야 한다 (검증자의 격리 대조). ② 서버가 accept · read 를 하지 않는다 — `/proc/net/tcp` 에서 :5083 의 연결 2,137 개 (accept 된 88 + accept 대기열 2,049 = uvicorn backlog 2,048 + 1) 에 읽지 않은 바이트 416,103,135, 5083 으로 가는 SYN_SENT 약 1,400. ③ Gym 클라이언트는 연결 오류를 상한 없이 재시도하고 (`nemo_gym/server_utils.py` 217 ~ 284, `_max_connection_retries` None) 응답 읽기에 한도가 없다 (168 `ClientTimeout()`). calendar agent 로그의 재시도는 21:37 에 retry 26 · 3,518 초 · 누적 36,700 건. ④ 학습기도 한도 없이 기다린다 (`nemo_rl/environments/nemo_gym.py` 642 ~ 645). ⑤ 수집기는 배치의 모든 그룹이 끝나야 target 예약을 놓는다 (`trajectory_collector.py` 1326 ~ 1327) — 예약 중인 target 9 에는 보충 생성이 뜨지 않는다 (415 ~ 416). ⑥ 학습 루프는 target 9 의 유지 128 그룹을 0.5 초 간격으로 한도 없이 기다린다 (`grpo.py` 4917 ~ 4984). target 10 의 유지 70 그룹은 쓸 수 없다.
- **원인 식별 (강한 추정 — 소거법, 직접 관측 불가)**: 묶인 호출은 `/verify` 의 `extract_json_list` (`3rdparty/Gym-workspace/Gym/resources_servers/calendar/utils.py` 71 ~ 74) 다. 패턴 `\[(?:[^\[\]]|\{[^}]*\})*\{(?:[^\[\]]|\{[^}]*\})*\}(?:[^\[\]]|\{[^}]*\})*\]` 은 `{…}` 한 덩어리를 두 대안으로 먹을 수 있어, `]` 에 닿기 전에 막히는 목록에서 객체당 약 2.2 ~ 2.3 배씩 느려지고 막힘 뒤 문자 수에도 비례한다. `async def verify` (`app.py` 49 → 73) 안에서 동기로 돈다. 근거: (가) 학습 전 측정의 실제 모델 답 2,239 건 (`p0_measure/mixed/s1b_1211` 2,047 + `s1a_1211` 192) 에 같은 정규식을 돌리면 닫히지 않은 목록 한 건이 0.56 초 (운영 파이썬 3.13.14 에서 0.558), 그 답의 객체를 13 · 15 · 18 개로 맞추면 0.54 · 2.56 · 27.9 초. (나) 커널 소켓 상태 (검증자, 21:50): 끝까지 읽혔으나 응답이 없는 요청은 하나이고 본문 4,613,720 B · 마지막 수신 20:36:17.8, 서버의 마지막 송신 20:36:17.0 — seed 요청은 최대 약 38 KB 라 `/verify` 다. (다) verify 경로의 다른 C 단계 (json · pydantic 검증 · 직렬화) 는 4.5 MB 에서 합 0.03 초로 선형이고, 라우팅 배열은 base64 문자열 하나라 `[` · `{` 가 없다.
- **저절로 풀리는가**: 정규식이 끝나면 대기 중인 요청이 이어서 처리돼 회복된다. 끝나는 시각은 걸린 답의 모양에 달려 있고 볼 수 없다 — 약 90 분 경과는 객체 16 ~ 25 개 (막힘 뒤 문자 수에 따라) 에 해당하고, 객체 하나마다 2.2 ~ 2.3 배가 더 든다. 정상 calendar 답은 객체 8 개 이하 (블렌드의 `exp_cal_state` 최대 8) 라 반복으로 무너진 답일 가능성이 있다 (추정).
- **빈도**: verify 를 끝낸 calendar 롤아웃 약 27,700 개에 1 건 (롤아웃당 약 3.6e-5, 95% 범위 0.9e-6 ~ 2e-4). 남은 96 step 의 기댓값 약 10 회 (0.25 ~ 55, 사건 1 건이라 근거 약함). step 1 ~ 9 에 calendar 가 짧게 멈춘 흔적은 없다.
- **다른 서버 (검증자 전수)**: 같은 정지가 날 서버는 없다. 모델 서버의 `<think>(.*?)</think>` 처리 (`nemo_gym/responses_converter.py` 146 ~ 156) 는 이차 시간 — 닫히지 않은 `<think>` 30,000 개에 56 초, 워커 8 개 중 하나만 막힌다. 구조화 출력 채점기는 중첩 깊이 500 이상에서 RecursionError 로 500 을 낸다 (정지 아님). math_with_judge 는 채점을 자식 프로세스에서 10 초 한도로 돌린다.
- **모르는 것**: 걸린 답의 본문과 스택 — ptrace 가 막혀 있고 (`ptrace_scope` 1), perf 가 없고 (`perf_event_paranoid` 4), 런 구성상 답이 남지 않는다 (`should_log_nemo_gym_responses: true` · W&B 표 끔). C 확장의 미지 결함은 반증할 수 없다 (정지가 4.6 MB verify 도착 1 초 안에 시작돼 우연일 가능성은 낮다).
- **대응 (12-12 시점의 기록)**: 결정 대기 (사용자 보고 2026-12-12 21:10). 런은 건드리지 않았다. 보고한 선택지 — 정체 대응: ① 런을 둔 채 채점기 수정 (같은 결과를 내는 선형 시간 추출기, Gym 패치) 을 CPU 로 준비 · 대조 시험 · 적대적 검토 뒤 멈추고 적용 (권고) ② 바로 멈춤 ③ 기다림. 다시 띄울 때의 구성은 아래 "step 시간 · 풀 구성 쏠림" 판정과 함께 정한다.
- **수정과 검증 (2026-12-13, 사용자 승인 "진행해" — `RL_PLAN.md` 결정 112)**: ① 패치 `gym_patches/0005-calendar-linear-time-json-list-extraction.patch` — `extract_json_list` 의 정규식을, 대괄호 · 중괄호만 토큰으로 뽑아 뒤에서 한 번 훑어 **같은 구간** (가장 왼쪽 시작 · 역추적 순서의 첫 일치) 을 돌려주는 함수로 바꿨다. 채점 결과는 그대로다. ② 대조 시험 `tools/calendar_extract_difftest.py` (운영 파이썬 3.13.14) PASS: 문자 부류 다섯의 길이 0 ~ 12 문자열 305,175,781 개 전수 불일치 0 · 틀린 구현 세 가지는 25 · 25 · 54 건으로 잡힘 · 무작위 3,999,744 개 0 · 실제 calendar 답 2,239 건의 구간 · 채점 · 기록된 보상 불일치 0 · 다른 풀의 답 11,039 건 0 (옛 정규식이 20 초 안에 못 끝낸 3 건은 제외 — 검토자가 독립 참조기로 일치 확인) · 닫히지 않은 목록 객체 20 만 개 (12 MB) 0.25 초. ③ **고치기 전 실제 서버에서 재현** (`tools/calendar_server_stalltest.py`, 12-13 17:43, 운영과 같은 `python app.py` · venv · 설정, 포트만 다름): 실제 채점 요청 256 건은 기록된 보상과 일치했고, 닫히지 않은 목록 (객체 30 개) 을 답으로 넣은 요청 하나가 15 초 한도에 걸렸으며 그 뒤 seed 요청 4 건이 전부 시간 초과, 서버는 살아 있고 주 스레드 CPU 비 1.0, SIGTERM 에 죽지 않아 SIGKILL — 12-12 의 증상과 같다. 정규식 식별은 이제 추정이 아니라 재현이다 (12-12 에 실제로 걸린 답의 본문은 여전히 모른다). ④ 패치 적용 (17:44, 두 체크아웃, `apply_gym_patches.sh check` 0, 파일 sha `2d792902…` = 시험한 파일) 뒤 같은 시험: 요청 256 건 일치 · 병리 요청 0.002 초 (객체 30 개) · 0.005 초 (객체 1,500 개) 에 보상 0 · seed 요청 32/32 (최대 0.005 초). ⑤ 가짜 모델 calendar 고리 (`mixed_pool_profile.sh` `STUB=1 POOLS=calendar`, tag `cpu_stub_cal0005`): 채점 대조 PASS (정답 16/16 보상 1 · 오답 세 갈래 보상 0). ⑥ `s1` 중단 (17:41:23 드라이버 SIGTERM → 17:41:29 rc 134, 10-14 선례와 같다): 런 액터 0 · GPU 16 장 해제. `gym_cleanup.py kill` 뒤 Gym 서버 14 개 중 묶인 calendar 서버 하나만 남아 (SIGTERM 처리 불가) pid 로 SIGKILL. `ckpt/step_5` · `s1.log` · `s1/nemo_gym/` 은 그대로 둔다. 20:37:39 이후의 엔진 지표 표본은 잃었다 (보고함). ⑦ `teacher_mixed/s2` 를 17:51:11 에 새로 기동 (commit `2ce0c9033`, python 도구 수학을 뺀 블렌드 20,325 행 · 90 step, 새 체크포인트 디렉토리 `ckpt_s2`). **남은 것**: Gym · 학습기에 시간 한도가 없는 구조 (고리 ②) 는 그대로다 — 다른 서버가 같은 식으로 묶이면 다시 선다. `is_event_conflicting` 은 사건 수의 제곱 시간이다 (상한 크기 답 약 1,490 사건에 약 1 초 — 정지는 아니다). upstream 은 여전히 같은 정규식이다 (알리지 않았다).
- **수정의 독립 검토 (2026-12-13, 새 에이전트 Opus 5.5 · xhigh · 읽기 전용, 산출물 `$NRL_ROOT/diag/mixed_s1_calendar_stall_20261212/fix/review/`)**: 1 차 — 패치 동치성 **신뢰 가능** (sre 구조를 `re.DEBUG` 로 확인 · 독립 참조기 (우선순위 NFA + 실패 상태 기억) 와 넓은 문자 집합 · 지수 시간 꼴 · 실제 답 18,618 건에서 불일치 0 · 400 만 자까지 크기 2 배에 시간 1.82 ~ 2.22 배) · 대조 시험 **신뢰 가능** (구간이 달라지는 파일 수준 변이 12 개 전부 FAIL, 기록된 실행 한정 — `--rollouts` 없이 돌리면 잘라내기를 깨뜨린 구현이 PASS 했다) · 서버 시험 설계 **보완 필요** (`stalled` 가 서버가 죽거나 연결이 거부돼도 나와 음성 대조가 정규식과 무관하게 PASS 할 수 있었다). 조치: `stalled` 는 시간 초과만 · 서버 생존 · CPU 비 0.8 이상을 요구, `--expect-sha` · 상한 크기 병리 요청 추가, 대조 시험의 `all` 모드는 `--rollouts` 필수. 2 차 — 서버 시험 **신뢰 가능** (남은 경로 하나: 다른 스레드가 CPU 를 쓰는 동안 주 스레드가 CPU 없이 막히는 경우 → CPU 를 주 스레드로 재게 고침). 판정 논리 자체 시험: 가짜 서버 여덟 경우 (죽는 서버 · CPU 없이 멈춘 서버 · 다른 스레드만 도는 서버는 `stalled` 로 읽히지 않는다) 전부 기대대로 (`…/fix/stalltest_selftest/selftest.out`). 검토자가 남긴 "나중에" 항목: 한도 초과 입력을 빼지 말고 참조기와 비교 · 시간 단계의 꼴 늘리기 · 파일 수준 변이를 음성 대조로 · 주 스레드의 자발적 문맥 전환 고정 조건.
- **교훈**: ① 오류 문구와 step 번호만 보는 감시는 이 정지를 잡지 못한다 — 20:42 보고에서 "step 9 진행 중 · 오류 표지 0" 이라고 썼을 때 이미 6 분째 멈춰 있었고, 정체는 다른 일을 하던 독립 검증자가 찾았다. 감시는 풀별 마지막 해소 시각과 유지 그룹 수의 진척을 함께 본다. ② Gym 의 리소스 서버 · agent 는 한 프로세스이고 요청 경로 어디에도 시간 한도가 없다 — 동기 호출 하나가 그 풀 전체를 세우고, 수집기의 target 예약을 거쳐 런 전체를 세운다. 실패하지 않으므로 `max_generation_failures` 도 걸리지 않는다. ③ 새 환경의 채점기는 병리 입력으로 시험한다 — 학습 전 측정 2,047 건의 최대는 0.56 초라 평균 입력으로는 드러나지 않았다. ④ 스레드 오프로드로는 풀리지 않는다 (sre 는 GIL 을 놓지 않는다 — 검증자의 격리 시험). ⑤ 옛 정규식은 지수 시간 뒤에 뒤쪽 목록을 돌려줄 수 있다 — 수정의 대조 시험에서 "시간 초과 = 불일치" 로 치면 채점이 달라진 것을 놓친다.
- **선행 사례**: upstream Gym `origin/main` (2026-12-09 `180978fde`) 의 `calendar/utils.py` 71 줄이 같은 패턴이다 — HEAD (3045a793) 와의 차이는 중복 event_id 거부 (#5384) 뿐. upstream 이력 검색 `redos · backtrack · catastrophic · regex.*hang · event loop.*block` 0 건, 이 노드에 `gh` 가 없어 이슈 검색은 하지 못했다. Nemotron 3 Ultra 공개 레시피도 같은 calendar 환경을 쓰고 (블렌드 몫 0.9%) 회피 설정은 없다. 이 fork: 낙오 한 건이 step 전체를 세운 2026-10-13 `main2r3` (버퍼가 시간 제한 없이 그룹 전부를 요구) 과 증폭 구조가 같다. 프론티어 보고서는 이 주제로 조사하지 않았다.
- **독립 검증** (Opus 5.5 · xhigh · 읽기 전용, 원자료 `$NRL_ROOT/diag/mixed_s1_calendar_stall_20261212/`): 정체는 step 시간 진단을 재검증하던 검증자가 먼저 찾아 정규식 가설을 세웠다. 가설을 주지 않은 새 검증자의 1 단계 (증상만) 가 같은 기전에 도달했고 — 다른 후보 (학습 고장 · 엔진 정체 · 과부하 · 네트워크 · python 루프 · 다른 C 호출 · 수집기 교착) 를 원자료와 격리 시험으로 배제 — 2 단계 판정은 **확인 (조건부)**: 고리 2 ~ 6 입증, 정규식의 지수 시간 재현, "묶인 호출 = 그 정규식" 은 소거로 얻은 강한 추정. 반론 요지 — 내 진단서의 "반증 시험" 은 정합성 점검이지 판별 시험이 아니다 · 객체 8 · 10 개의 시간은 재현되지 않는다 · "객체 23 개 이상" 은 틀렸다 (16 ~ 25) · 시간이 막힘 뒤 문자 수에 비례한다는 의존성이 빠졌다 · 고리 4 · 6 의 인용이 모자랐다. 수정 뒤 재발하면 식별이 틀린 것이고, 재발이 없다는 것은 약한 증거다.


## 시작 체크포인트 게이트 M1 이 대조 결과를 다 찍은 뒤 프로그램 종료 중 SIGSEGV 로 rc 139 — 체인 `GATES FAIL: M1`, 스모크 미기동 (2026-12-11 20:04, 🔶 원인은 12-12 독립 검증 확인 — Backend.AI CUDA 훅이 종료 때 libcuda 를 내린다 · 게이트는 재판정 통과 · 종료 충돌 대응은 결정 대기)

- **증상**: 미학습 풀 혼합 teacher 의 시작 체크포인트 (`mopd1/hf/hf_step_00120`) 게이트 체인 (`$NRL_ROOT/gates/mopd1_step120_drv580/`, main1, commit `0b10d5bd1`, 20:01:19 ~ 20:38:23). M1 (`verify_bridge_roundtrip.py`) 의 `gate_M1.log` 35 ~ 38 줄: `ALL WEIGHTS MATCHED EXACTLY` (일치 14,181 · 불일치 0 · 누락 0) → `ProcessGroupNCCL.cpp:1575 … destroy_process_group() was not called before program exit` → `[main1:1290018:0:1291365] Caught signal 11 (Segmentation fault: address not mapped to object at address 0x7f02063458d7)` → `timeout: the monitored command dumped core`. 판정 규칙이 "rc 0 이고 문구가 있음" 이라 FAIL. 같은 체인의 M2 3/3 · M4 3/3 · M3 0.0552 (기록) · R1 KL 0.0006 × 3 은 rc 0 으로 통과. 승인된 중단 조건대로 스모크 `mx1` 은 띄우지 않았다.
- **확정된 것**: ① 충돌은 본 작업이 끝난 뒤 인터프리터 종료 과정에서, 주 스레드가 아닌 스레드 (pid 1290018 ≠ tid 1291365) 에서 났다 — 판정 문구는 비교 루프와 누락 검사 뒤에만 찍히고 (도구 108 ~ 110 줄), 그 경고는 ProcessGroupNCCL 소멸자 첫머리에서 찍힌다. ② 대조 결과는 유효하다 — 같은 체크포인트의 11-12 M1 로그와 충돌 두 줄만 다르고, M1 일곱 번의 결과가 같다. ③ `Caught signal` 줄은 NCCL 이 `libnccl-net.so` 로 적재한 HPC-X 플러그인 (`/etc/ld.so.conf.d/hpcx.conf` → `/opt/hpcx/nccl_rdma_sharp_plugin`) 의 libucs 처리기가 찍었다 (nixl 은 M1 경로에 없다). backtrace 가 없는 것은 실행 흐름 (PC 나 복귀 주소) 이 매핑되지 않은 주소로 갔다는 뜻이다 — 검증자의 CPU 대조: 매핑 밖 주소로 점프하면 첫 줄만, 같은 주소를 읽으면 backtrace 가 다 찍힌다. ④ 코어 덤프는 남지 않는다 (`core_pattern` 이 호스트 apport · `ulimit -c` 0 · dmesg 권한 없음).
- **원인 (2026-12-12, 독립 검증 "확인")**: Backend.AI CUDA 훅 (`/opt/kernel/libcudahook.ubuntu18.04.x86_64.so`, `/etc/ld.so.preload`, SONAME `libcuda.so.1`) 이 프로세스 종료 때 자기 소멸자에서 compat `libcuda.so.595.91.07` 을 dlclose 해 메모리에서 내린다. 그 libcuda 가 만든 `cuda-EvtHandlr` 스레드는 그때도 `poll` 안에 있고, 프로세스가 끝나기 전에 `poll` 이 돌아오면 내려간 코드의 복귀 주소에서 죽는다. 근거는 12-12 진단 실행 셋 (`gates/mopd1_step120_drv580/m1_exit_diag/`, 결정 110) 이다. ① 3 회째 (`run_3.log` 177 줄) 의 충돌 tid 2396715 는 종료 직전 인벤토리 (`inv_3.txt`) 에서 `cuda-EvtHandlr`, syscall 7 (`poll`, 한도 100 ms) 이다 — 세 실행 모두 같은 스레드가 있다. ② 충돌 주소 0x7f745fb458d7 은 종료 직전 매핑에서 libcuda 595 의 파일 오프셋 0x3038d7 이고, `objdump` 로 `3038d2: call poll@plt` 바로 다음 명령이다. ③ 세 실행의 로더 기록 (`ld/ld_{1,2,3}.<pid>`, `LD_DEBUG=files`) 모두 6270 줄 `calling fini: /opt/kernel/libcudahook…` 바로 뒤 6273 줄이 `libcuda.so.595.91.07 … destroying link map` 이고 그 뒤 fini 가 173 개 남는다. libcuda 자신의 fini 는 5427 줄에서 이미 돌았다. ④ 훅 바이너리의 `dlclose` 호출 지점은 한 곳 (0x55b4a, `CUDAHook` 소멸자) 이고 `.fini_array` 경로로만 닿는다. libcuda 595 의 참조는 훅의 dlopen 하나뿐이다 (`direct_opencount=1`) — 앱의 `dlopen("libcuda.so.1")` 은 SONAME 이 같은 훅으로 풀린다. ⑤ 12-11 원 실행의 주소 0x7f02063458d7 은 하위 20 비트가 같다 (이 프로그램에서 libcuda 595 기준 주소의 1 MiB 나머지가 0x42000 으로 고정 — 같은 자리라는 것은 강한 추정). 배제: 종료 때 내려가는 것은 cutensor (적재 실패) · libsndfile · libmvec · libcuda 595 넷뿐이라 NCCL · UCX · cudart 의 언맵이 아니다. 580 쪽 libcuda 는 fini 만 돌고 남는다. 프로세스 그룹을 닫지 않은 것 (`destroy_process_group` 경고) 은 이 기전과 무관하다.
- **빈도**: 같은 venv · 같은 종료 꼴 (프로세스 그룹을 닫지 않는 종료) 은 17 회 중 1 회. 같은 계열 (단독 GPU 프로세스의 종료 시점 rc 139) 은 34 회 중 2 회 — 다른 한 건은 12-07 `s6_step35` 의 M2ref (시스템 python, NCCL · UCX 없음, 드라이버 교체 전). 드라이버 580 세션 안에서 같은 꼴은 2 회 중 1 회라 지금 환경의 빈도는 모른다. 두 충돌 모두 세션을 다시 만든 뒤의 첫 체인에서, 그 인터프리터 종류의 첫 프로세스였다 (그런 프로세스 9 개 중 2 개, 나머지 25 개 중 0 개 — 사후에 고른 구분이라 약한 신호, 우연 확률 0.064). **12-12 갱신**: 기전이 프로세스 그룹과 무관하므로 분모는 "CUDA 를 쓰고 정상 종료한 단독 프로세스" 다 — 이 세션 8 개 (M1 · M2ref · M2 · M4 · 판정용 재실행 · 진단 셋) 중 2 개, 이전 세션은 약 30 개 중 1 개. 세션 간 차이는 통계로 서지 않는다 (우연 확률 0.11). 훅 바이너리 날짜는 2025-10-24 라 이전 세션에도 같은 훅이었을 가능성이 높다 (추정). `poll` 한도는 상수가 아니어서 "창 / 100 ms" 모형은 증거 부족이다.
- **모르는 것** (12-12 갱신 — 12-11 에는 죽은 스레드와 라이브러리를 몰랐다): ① 진단 3 회째가 충돌 줄을 찍고도 rc 0 으로 끝난 경로 (UCX `freeze` 모드. 검증자의 CPU 재현 123 회에서 그 꼴은 0 회, 기본 모드에서는 "rc 0 + 충돌 줄" 이 1 회). ② 12-07 M2ref 가 같은 기전인지 — CUDA 를 쓰는 시스템 python 의 정상 종료이고 UCX 가 없어 맨 SIGSEGV 로 끝나는 꼴이 맞지만 주소가 없다. ③ 개입 시험 (dlclose 를 막으면 사라지는가) 은 하지 않았다. ④ Ray 가 액터를 죽일 때 vLLM async 엔진 자식 프로세스를 어떻게 끝내는지 (`kill_child_processes_on_worker_exit` 기본값).
- **학습 런에 대한 뜻**: Ray 학습 워커는 이 종료 경로를 타지 않는다 — `worker_groups.py` 가 항상 `ray.kill` 로 끝내고 Ray 2.56.1 의 `QuickExit` 는 `_Exit(1)` 이라 Python 해체 · 정적 소멸자 · `_dl_fini` 를 건너뛴다 (force kill → QuickExit 연결은 추정). 학습 도중의 안정성은 이 충돌과 별개로 드라이버 580 에서 **미측정** 이다 (R1 3 step 과 M3 뿐) — 본 런의 첫 step 들이 맡는다. 과거 학습 로그 79 개에 SEGV 표지가 없다는 관측은 전부 12-09 이전 것이라 지금 드라이버에 대해서는 말해 주지 않는다. 부수 사실: `NCCL_NET_PLUGIN` 을 정하지 않아 학습 워커도 HPC-X 플러그인과 UCX 처리기를 적재할 것으로 본다 — 워커 충돌이 UCX 형식으로 찍히고 backtrace 가 잘릴 수 있다. **12-12 갱신**: 훅의 dlclose 는 종료 때만 일어나므로 **학습 도중에는 이 기전으로 죽지 않는다** (독립 검증 확인). 노출되는 것은 CUDA 를 초기화하고 `exit()` 로 끝나는 프로세스의 종료다 — 단독 GPU 도구 (게이트 M1 · M2ref · M2 · M4, 반출 변환) 와 vLLM async 엔진 자식 프로세스의 해체 (미확인). 학습 드라이버는 코드상 CUDA 를 초기화하지 않는다 (`torch.cuda.empty_cache()` 는 초기화돼 있을 때만 동작 · `manual_seed_all` 은 지연 호출 — import 가 초기화할 가능성은 남는다. 실측은 기동 직후 `/proc/<드라이버 pid>/task/*/comm` 에 `cuda-EvtHandlr` 가 있는지). 과거 드라이버 로그 92 개에 `Caught signal 11` 은 0, `runs.log` 61 건에 rc 139 는 0 이다. 결과물: Python 출력과 닫은 파일은 충돌 전에 커널에 있다. 잘리는 것은 C stdio 버퍼에 남은 출력과 `set -e` 스크립트의 뒤 단계다 — `tools/export_rl_hf.sh` 는 변환기가 가중치를 쓴 뒤 rc 139 로 끝나면 메타데이터 복사 · `rl_export.json` · 대조가 빠지고, 재실행은 "출력이 이미 있음" 에 막힌다 (변환기가 CUDA 를 초기화하는지는 코드 추정).
- **대응**: 결정 대기 (사용자 보고 2026-12-11). 독립 검증의 권고 — ① 판정용: 바꾸지 않은 M1 명령 1 회 (rc 0 + 문구 + 결과 블록이 같음), 이번 체인의 M2 · M4 · R1 은 재사용 (commit 차이는 문서 둘뿐 · venv · ld 캐시 · compat 링크 불변) ② 진단용 (판정에 쓰지 않음): 차가운 캐시 조건으로 최대 3 회, UCX `freeze` + `PR_SET_PTRACER_ANY` + 형제 gdb 로 충돌 스택을 잡는다 (`gates/mopd1_step120_drv580/m1_exit_diag/m1_diag_wrap.py` · `m1_diag_watch.py`). 재실행이 통과해도 "충돌 해소" 가 아니다 — "M1 성질 PASS, 종료 충돌은 별도 미해결" 로 적는다. **12-12 결과 (결정 110)**: 판정용 재실행 (11:34:00 ~ 11:35:44) rc 0 · 일치 14,181 · 불일치 0 · 누락 0 · 결과 블록 동일 · 충돌 줄 0 → M1 성질 PASS, 이번 체인의 M2 · M4 · R1 과 합쳐 시작 체크포인트 게이트 통과 (독립 검증 확인). 진단 1 · 2 회는 충돌 없음, 3 회에서 재현 → 승인 조건대로 스모크 미기동. 종료 충돌의 대응은 결정 대기다. 후보 — (a) 절차: 결과가 찍힌 뒤 rc 139 이고 충돌 줄이 있으면 같은 명령 1 회 재실행 (서명이 없는 프로세스는 거를 수 없고 `set -e` 스크립트는 못 구한다) (b) 우리 단독 GPU 도구가 출력을 비운 뒤 `os._exit(rc)` 로 끝난다 (도구 변경 → 도구마다 재검증) (c) libcuda 595 에 `RTLD_NODELETE` 참조를 더한다 (검증자 비권고 — libcuda 의 fini 뒤에도 스레드가 돌고, 전역으로 넣으면 체인 전체 재검증) (d) 인프라 (Backend.AI) 에 훅 결함으로 알린다.
- **교훈**: ① `gdb -batch` 는 피감 프로세스가 SIGSEGV 로 죽어도 rc 0 을 낸다 (이 노드 GDB 15.1 에서 검증자가 시험) — gdb 아래의 실행을 rc 로 판정하지 않는다. 필요하면 마지막 명령을 `quit $_isvoid($_exitcode) ? 128 + $_siginfo.si_signo : $_exitcode` 로 둔다. ② 판정용 실행과 진단용 실행을 나눈다 — 계측이 운영 경로와 타이밍을 바꾸고, 여러 번 돌려 통과한 것을 고르는 일을 막는다. ③ "다시 돌리면 대부분 rc 0" 은 6% 짜리 결함과 다른 원인을 가르지 못한다 (3 회 모두 rc 0 일 확률 0.83) — 반증 시험은 실패할 수 있어야 한다. ④ CPU 일관성 검사 PASS 는 12-09 기전 (보조 라이브러리 판 섞임) 만 배제한다. ⑤ **rc 는 이 충돌의 지표가 아니다** — UCX `freeze` 모드에서는 충돌 줄을 찍고 rc 0 으로 끝났다. 충돌 여부는 로그의 `Caught signal` 줄로 본다 (감시 스크립트가 `Process frozen` 줄만 기다려 놓쳤다). ⑥ 스택을 못 잡아도 종료 직전의 스레드 목록 (`/proc/self/task/*/comm` · `syscall`) · 실행 매핑 · `LD_DEBUG=files` 로 죽은 스레드와 내려간 라이브러리를 특정할 수 있다. ⑦ "같은 자리" 의 근거로 든 "기준 주소가 페이지 경계" 는 자명한 사실이었다 — 근거는 실패할 수 있는 것이어야 한다.
- **선행 사례**: 이 환경의 12-07 M2ref rc 139 (아래 "M2 게이트가 참조의 세 토큰 동률 …" 항목 — 그때도 증거 부족). upstream: Megatron-Bridge 의 임시 분산 문맥은 `finally` 에서 `destroy_model_parallel()` · `destroy_process_group()` 을 부른다 (`training/model_load_save.py` 159 ~ 161 줄), alpha 검증 도구 여섯도 부르고 M1 · M2 도구만 부르지 않는다. Megatron-LM `db112786a` (2026-08-27) 는 닫지 않은 통신자가 남을 때의 SIGABRT · 종료 걸림을 다룬다 (SIGSEGV 는 아니다). PyTorch #150585 는 주 스레드의 `destroy_process_group` 중 SIGSEGV 라 기전이 다르다. 같은 경고 뒤 종료 시점 SIGSEGV 를 직접 다룬 글은 찾지 못했다 (검색어 `"destroy_process_group() was not called before program exit" segmentation fault` · `UCX "Caught signal 11" "address not mapped to object" exit python NCCL`). 프론티어 모델 · Nemotron 3 Ultra: 해당 없음 (프로세스 종료 · 컨테이너 런타임).
- **독립 검증** (Opus 5.5 · xhigh, 블라인드 2 단계, 원자료 `gates/mopd1_step120_drv580/m1_exit_diag/`): 1 단계에서 검증자가 증상만으로 "종료 과정의 비주 스레드 충돌 · 결과는 유효 · 구성요소는 가를 수 없음" 을 세웠다. 2 단계 판정 — 충돌 시점 **확인** · 대조 결과 유효 **확인** · "드문 경합" **증거 부족** (경합이라는 직접 증거 없음, 조건 의존 결함일 수 있음) · 근본 원인 **증거 부족** · 내가 낸 측정안 ("gdb 아래 3 회 모두 rc 0 이면 통과") **반박** (gdb 가 rc 를 가려 지금 조사 중인 충돌이 통과한다). 진단서 정정: UCX 처리기의 출처 (nixl → HPC-X 플러그인) · 처리기는 "보고만" 하지 않는다 (backtrace 시도가 두 번째 SEGV 를 낸다) · 빈도 14 회 중 1 회 → 17 회 중 1 회 · "드라이버 사용자 공간 섞임 배제" 는 12-09 기전으로 좁힌다 · "차가운 첫 실행" 기각이 12-07 반례를 빠뜨렸다 · 반증 시험의 "죽은 스레드가 본 작업 코드 안" 은 실패할 수 없는 시험이었다. **12-12 재검증** (같은 검증자, 진단서 `m1_exit_diag/diagnosis_v2.md`): 근본 원인 **확인** (고리 1 ~ 4 를 원자료와 바이너리로 직접 확인, 대안 배제) · "판정용 통과 + M2 · M4 · R1 재사용으로 게이트 통과" **확인** · "학습 도중에는 위협이 아니다" **확인** · "스모크 판정 P1a (드라이버 rc) 를 위협하지 않는다" **증거 부족** (드라이버의 CUDA 초기화 미확인). 정정된 것: 원 실행과 같은 자리라는 근거 · 3 회째의 rc 0 경로 ("추정" → "설명되지 않음") · 빈도의 분모 (6 → 8) · "세션 간 빈도 차이" 는 근거가 약함. 검증자 주장 중 내가 직접 다시 확인한 것: `dlclose` 호출 지점 1 곳 · 훅의 SONAME · `direct_opencount=1` · 로더 기록 5427 / 6270 / 6273 줄 · 언맵 넷.


## 미학습 풀 0 단계 (CPU) — 세션 안 코드 sandbox 와 통과율 측정 도구를 만들며 드러난 함정 여덟 가지 (2026-12-10, ✅ CPU 에서 수정 · 측정 도구는 독립 적대적 검토 6 회차 끝에 "신뢰 가능")

`RL_PLAN.md` 결정 105 의 0 단계에서 나온 것이다. GPU 는 쓰지 않았다. 아래 항목은 원인이 오류 문구나 코드 한 곳으로 바로 드러나 `problem-diagnosis` 절차에서 제외했고, 수정 전후 대조로 확인했다. 측정 도구 전체는 skill 부록의 적대적 검토를 받았다 (맨 아래).

- **① root-mapped 빌드 (`apptainer build --fakeroot`) 가 세 번 실패**: (가) mathlib 캐시를 푸는 tar 가 매핑되지 않은 uid 로 chown 하다 실패 (`tar: leantar: Cannot change ownership to uid 1001, gid 127: Invalid argument`) → `TAR_OPTIONS=--no-same-owner`. apt 도 같은 이유로 `APT::Sandbox::User "root"` 가 필요하다. (나) `%files` 로 `/tmp` 에 넣은 파일은 `%post` 에서 보이지 않는다 (빌드가 `/tmp` 를 따로 붙인다, `cc1: fatal error: /tmp/block_network.c: No such file or directory`) → 다른 경로에 둔다. (다) 아래 ②. 정의 파일 `tools/sandbox/nemo_skills_sandbox.def` 머리말에 Dockerfile 과 다른 점 다섯 가지를 적었다.
- **② bindproc 실행에서 Lean 이 전부 `error`**: 이 세션의 Apptainer 는 PID namespace 안에 바깥 `/proc` 을 붙인다 (`E2E_SANDBOX.md` §6). Lean 4 는 `/proc/<자기 pid>/exe` 로 자기 위치를 찾는데 그 `/proc` 에는 namespace 안 pid 가 없다 → `failed to locate application`. 첫 대조 (13:58) 에서 Lean 항목 여섯 개가 0.0 초에 `error` 였다. 수정: `/proc/<pid>` 를 `/proc/self` 로 바꿔 주는 preload 라이브러리 (`procself_exe.c`), 시간 초과 뒤 정리는 pid 조회 대신 프로세스 그룹 kill (`lean_timeout_killpg.patch`).
- **③ 고장 난 상태에서 대조가 통과했다**: 둘째 대조 (14:12) 는 실패 0 이었지만 Lean 단일 컴파일이 90 초, 동시 32 의 64 건이 p50 16.7 · 최대 42.8 초였다 — 채점 한도는 30 초다. 대조가 "끝났는가" 만 보고 "한도 안에 끝났는가" 를 보지 않았다. 원인은 SIF 를 바로 띄울 때의 FUSE 두 겹 (squashfuse + 단일 스레드 fuse-overlayfs) 이다 (초당 1.2 건). 수정: 이미지를 로컬 디스크에 풀어 디렉토리로 띄우고 (단일 2.6 ~ 2.9 초 · 초당 3.0 ~ 3.6 건), 대조는 한도 안에 끝난 건수 (`ok_within_timeout`) 로 판정하며 풀의 실제 정리 + 통과하는 증명으로 잰다. 그 뒤 실측: 동시 48 까지 전부 30 초 안, 64 는 192 건 중 2 건 초과 (`RL_DATA.md` §8.4).
- **④ 포트 확인이 빈 검사였다**: 이 노드에는 `ss` 가 없다. `ss … | grep` 식 확인은 늘 "비어 있음" 으로 나온다 → `/dev/tcp` 로 직접 붙어 본다 (`run_sandbox.sh` · `mixed_pool_profile.sh` `port_open`).
- **⑤ sandbox 주소가 설정 조회에 보이지 않는다**: Gym 설정의 `sandbox_host` 기본값은 환경변수 보간 (`${oc.env:NEMO_SKILLS_SANDBOX_HOST,127.0.0.1}`) 이고 head 서버의 설정 조회는 보간 전 문자열을 돌려준다 — 기동된 값을 대조할 수 없다 (`cpu_stub2` 가 여기서 멈춤). 학습 레시피처럼 주소를 명시 오버라이드로 준다. `ns_tools` 의 포트는 문자열이어야 한다 (10-10).
- **⑥ HF `Indirect-Prompt-Injection-v1` 행은 그대로는 Gym 이 읽지 못한다**: 도구 정의 형식 (958 행) · 필수 메타데이터 두 필드 없음 (전 행) · 최상위 `attack_category` 가 응답 조립 인자와 겹쳐 HTTP 500 (`cpu_stub3` 스모크 0/8). 공개 블렌드에 든 893 행은 문제없다. 정규화 세 가지는 `RL_DATA.md` §8.4 "0 단계 실측".
- **⑦ 대조의 기대값이 틀렸다 (채점기는 정상)**: calendar 의 "`<think>` 가 있으면 보상 0" 을 닫힌 블록으로 시험해 보상 1 이 나왔다 (`cpu_stub4`, 16/16). 모델 서버가 닫힌 블록을 본문에서 빼 reasoning 항목으로 옮기므로 채점기에 닿지 않는다 (`nemo_gym/responses_converter.py:146`). 닫힌 블록 갈래는 관찰로 두고 (전달 경로만 확인) 닫히지 않은 태그를 음성 대조로 쓴다. 검토자 지적대로 기대값을 1 로 뒤집어 통과시키지 않았다.
- **⑧ Gym 서버 기동이 venv 시드 패키지 충돌로 실패 (15:52, `cpu_stub6`)**: 2026-11-11 과 같은 결함이다 (아래 "LCB 측정이 Gym 서버 기동에서 실패"). 이번에는 pip 26.3 → 26.3.1. `simple_agent/.venv` 를 agent 여섯이, `alpha_vllm_model/.venv` 를 모델 서버 인스턴스 둘이 같이 쓴다. 바로 뒤의 실행은 통과했다 (venv 가 새 판으로 맞춰진 뒤). 수정: 실행기가 이 문구 (`Failed to install seed packages`) 로 실패한 때에 한해 두 번까지 다시 띄운다. 다른 이유의 기동 실패는 바로 멈춘다. GPU 측정에서 이 실패가 나면 모델 서버를 띄운 뒤라 기동 시간을 잃는다 — 재시도가 그것을 막는다.
- **선행 사례**: ⑧ 은 이 문서 2026-11-11. ③ 의 FUSE 지연은 `E2E_SANDBOX.md` §5 ~ §6 의 Apptainer 실측과 같은 계열 (FUSE 를 거치는 실행). upstream · 프론티어 · Ultra: 해당 없음 (세션 고유 제약 — Docker 없이 root-mapped namespace 에서 띄우는 구성은 공개 레시피에 없다. Ultra 는 k8s 배포의 sandbox 이미지를 쓴다).
- **독립 검증 (적대적 검토, 새 에이전트 Opus 5.5 · xhigh · 읽기 전용, 같은 검토자 6 회차)**: 판정은 1 회차 **보완 필요** → 2 회차 채점 대조 **신뢰 가능** · 측정 하네스 **보완 필요** → 3 ~ 6 회차 둘 다 **신뢰 가능**. 1 회차: 0 단계 채점 대조 (정답 1 · 오답 0) 는 튼튼하다고 봤다. 지적은 실제 모델 측정 쪽이었다 — 채점기 · sandbox 가 고장 나도 낮은 통과율로만 보인다 · Lean 동시 64 의 근거 없음 · 실패가 생성 상한 잘림 때문인지 행 단위로 가르지 못함 · python 도구 수학 필드를 잘못된 위치에서 읽음 · 반복 8 회의 "섞인 행" 비율은 그룹 16 의 하한 · 서빙 교착을 시간 상한까지 기다림 · 풀 하나의 시간 상한이 전체를 멈춤 · 측정 보상은 학습 보상 (벌점 포함) 이 아님 · 고유 행 균등 표본은 블렌드의 줄 수 가중과 다름 · ⑦ 의 기대값. 2 회차 (중 3 · 하 7): Lean 교정 턴 상한의 기본값 (상한 있음) 이 학습 경로 (상한 없음) 와 달라 측정값이 학습으로 옮겨지지 않는다 · 부하 없이 다시 컴파일해도 `error` 인 시도가 인프라 표지에서 빠진다 · 외삽값에 불확실성이 없다 · Lean 의 블렌드 가중이 어느 블렌드와도 맞지 않는다 · 해시가 풀 데이터 · 서버 venv (복사 설치된 Gym 코드) 를 덮지 못한다. 3 회차 (하 4): `LEAN_CORR_CAP=true` 같은 값은 상한 없는 경로로 재고 요약에는 상한 32,768 로 적힌다 (`True == 1`) · 대조가 돌지 않아도 종료 상세에 `controls_rc: 0`. 4 회차 (중 1 · 하 2): "그룹 범위가 문턱 아래 = 신호 부족 후보" 가 실패의 원인 (생성 상한 잘림 · 채점기 표기 · 표지되지 않은 인프라) 을 가르지 않는다 · 엔진 정체 시험이 가짜 지표를 넣기 전에 끝나 의도한 갈래를 타지 않았고, 기대 종료 코드와 실제가 다른 것이 출력 한 줄로만 드러났다. 5 회차: 잘림 판정이 절반 이상 잘린 행만 세어 시도의 3/8 이 잘린 풀도 "신호 부족" 으로 나온다 · 전부 통과로 포화한 풀이 같은 이름으로 나온다. 6 회차: 반사실 범위 (잘린 시도가 있는 행을 모두 섞인 행으로 쳐도 문턱 아래인가) 는 "생성 상한을 풀면 달라질 수 있는 최대치" 로 타당하다고 봤다. 지적 (하 2): 잘렸는데 통과한 시도가 있는 전부 통과 행이 빠진다 · 둘로 갈린 풀 (전부 통과 50% · 전부 실패 49%) 이 "포화" 이름을 받는다 → 그 행도 세고 분류 이름은 방향만 말하게 했다 (`below_mostly_fail` · `below_mostly_pass`). 이 두 건은 검토자의 최소 수정 그대로이고, 그 뒤 재검토 없이 자체 시험과 기준 실행으로 확인했다. 검토 밖에서 찾은 것: 전부 실패한 표본에서는 외삽의 bootstrap 구간 폭이 0 이라 16 행 표본도 "문턱 미만" 으로 단정했다 → 분포 가정 없는 범위 (그룹 16 의 값 ≤ 반복 8 회 측정 구간 상한의 2 배) 로만 판정한다. 닫지 못한 것: 실제 모델 경로의 채점 대조 없음 · 풀 사이 엔진 비움 확인은 가짜 모델로 실패 갈래만 시험 · FlashInfer 와 triton GDN prefill 의 수치 차이 미측정 · `gym env start` 가 정리 단계 (SIGINT 뒤) 에서 `Aborted (core dumped)` 를 남긴다 (정리는 끝나고 종료 코드에 영향 없음, 원인 미확인). 반영 내용은 `STATUS.md` 의 0 단계 행.
- **교훈**: 대조 시험은 "고장 난 상태에서도 통과하는가" 를 먼저 묻는다 — ③ 은 끝났는지만 봤고 ④ 는 없는 명령의 빈 출력을 "비어 있음" 으로 읽었다. 한도가 있는 채점 (30 초) 의 대조는 그 한도로 판정한다. 측정 도구는 통과율이 낮게 나오는 모든 경로 (잘림 · 시간 초과 · 인프라) 를 모델 탓과 갈라 낼 수 있어야 한다. 판정 규칙을 더하면 그 규칙도 같은 질문으로 다시 본다 — "신호 부족" 분류는 세 번 고쳤다 (구간 폭 0 · 실패 원인 미구분 · 일부만 잘린 행). 시험 스크립트의 기대값은 사람이 읽는 출력이 아니라 스크립트의 판정 (PASS / FAIL 줄 · 종료 코드) 으로 건다.

## 호스트 GPU 드라이버가 580.196.11 로 오른 뒤 복원 체인의 mock 스모크가 8 rank 모두 SIGSEGV — libcuda 595 와 JIT 컴파일러 580 이 한 프로세스에 섞였다 (2026-12-09 15:07, ✅ 독립 검증 확인 · 수정 main1 15:41 · sub1 16:09 · 두 노드 스모크 통과 · Ray 기동 16:18)

복원 기록 전문과 로그 경로는 `project_s/RESTORE_AFTER_REBOOT.md` §7.13 이 정본이다. 여기에는 RL 런타임에 필요한 것만 둔다.

- **증상**: 세션 재생성 9차 (보안 패치, 호스트 드라이버 535.230.02 → 580.196.11) 뒤 main1 의 Pai mock 스모크가 첫 학습 step 직전에 죽었다 (`rc=1 iters=0 saved=0`). 8 rank 의 스택이 같다 — TE `nvte_rmsnorm_fwd` → `cudnnCreate` → `libcudahook(cuModuleLoadData)` → `compat/lib.real/libcuda.so.595.91.07` → `/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1(__cuda_CallJitEntryPoint)` (호스트 580.196.11). 앞 단계 (핀 체크리스트 · `restore_bench_env.sh` · validate) 는 JIT 를 타지 않아 통과했다.
- **원인**: 이미지의 `/etc/shinit_v2` 는 이미지 compat (575.51.03) 로 CUDA 초기화가 될 때만 `/usr/local/cuda/compat/lib → lib.real` 링크를 만든다. 호스트 535 에서는 됐고, 580 에서는 575 가 드라이버보다 낡아 실패한다 (`_CUDA_COMPAT_STATUS=… cuInit()=803`). 복원 절차는 평소대로 `lib.real` 을 595.91.07 로 바꿨고, Backend.AI `libcudahook` (`/etc/ld.so.preload`) 은 compat 가 커널 모듈보다 새것이면 compat libcuda 를 쓴다. libcuda 는 JIT 컴파일러 · NVVM · 보조 라이브러리를 이름으로 여는데, 링크가 없어 이미지 `LD_LIBRARY_PATH` 와 ld.so.cache 어디에도 `lib.real` 이 없다 → 호스트 580 판이 잡히고 595 보조 라이브러리 (gpucomp · tileiras · pkcs11-openssl3 · nvvm70) 는 풀리지 않는다. `cudnnCreate` 는 호출마다 PTX 를 JIT 하므로 첫 cuDNN 사용에서 죽는다.
- **RL 런타임은 어디가 어긋났나**: `$NRL_ROOT/env.sh` 가 `LD_LIBRARY_PATH` 에 `lib.real` 을 직접 두므로 compat 교체를 마친 노드의 `clean_run.sh` 환경은 595 한 세트로 일관됐다 (main1, 수정 전에도 CPU 검사 PASS). 교체 전 노드는 반대로 어긋난다 — sub1 은 `lib.real` 이 575 라 훅이 호스트 580 을 쓰는데 JIT 는 575 가 잡힌다 (CPU 검사 FAIL 3 건). `ray_cluster.sh` 의 `compat_ok` 가드가 그 상태의 기동을 막는다.
- **대응** (사용자 승인 2026-12-09 "595 한 세트로 복원"): compat 595 교체 **뒤에** `cd /usr/local/cuda/compat && ln -sfn lib.real lib` + `sudo ldconfig` (`project_s/reboot_restore/compat_link_fix.sh` — `lib.real` 이 595 가 아니거나 훅이 compat 595 를 고르지 않으면 거부). `/etc/ld.so.conf.d/00-cuda-compat.conf` 가 이 경로를 맨 먼저 읽어 캐시의 compat 항목 10 개가 호스트 항목보다 앞에 선다 → 환경을 비운 프로세스도 595 를 쓴다. `lib.real` 안의 링크는 변하지 않았다. 세션을 다시 만들면 사라지므로 복원 체인의 단계로 넣었다 (`reboot_restore/logs/post_setup_chain_20261209b.sh` 2b ~ 2d). 공용 스크립트 (`restore_bench_env.sh`) 에 넣는 것은 결정 대기.
- **검증** (원자료 `project_s/reboot_restore/logs/jit_probe_20261209/`):

  | 시험 | 수정 전 | 수정 뒤 |
  |---|---|---|
  | CPU 일관성 검사 (`compat_consistency_check.py`, 4 환경) main1 | Pai 셸 FAIL 6 · `env -i` FAIL 6 · RL policy PASS · RL vLLM PASS | 4/4 PASS |
  | 1 GPU JIT 탐침 (`cuda_jit_probe.py`, 캐시 끔) main1 Pai 셸 | rc 139 × 2 (`cuModuleLoadData` 단독 · `cudnnCreate` 경로), 스모크와 같은 스택, `cuDriverGetVersion` 13020 | rc 0, 13020, 매핑된 JIT `lib.real/…ptxjitcompiler.so.595.91.07` |
  | 같은 탐침 `env -i` · RL policy venv · RL vLLM venv (`clean_run.sh`) | — | 셋 다 rc 0, 13020 |
  | 대조: sub1 교체 전 이미지 환경 (libcuda 580 + JIT 580) | rc 0, 13000 — 580 JIT 단독 결함이 아니다 | — |
  | mock 스모크 (8 GPU GBS 8, 명령 · 기준은 12-07 과 같음) main1 | SIGSEGV 8/8 | rc 0, 12.01052 → 12.01263 (12-07 과 일치), 저장 성공, SIGSEGV 0 |
  | sub1 (교체 + 링크 16:09): CPU 검사 4 환경 | 교체 전 RL policy FAIL 3 · RL vLLM FAIL 3 · 이미지 셸 PASS · `env -i` PASS | 4/4 PASS |
  | sub1: JIT 탐침 4 환경 · mock 스모크 | — | 4 환경 rc 0, 13020, ptxjit 595 · 스모크 rc 0, 12.01052 → 12.01263, SIGSEGV 0 (JIT 캐시 0 → 28 파일) |
  | Ray 워커 안에서 돌린 CPU 검사 (운영 경로, 두 노드) | — | 두 노드 PASS — 워커의 `LD_LIBRARY_PATH` 에는 compat 경로가 없고 ld.so.cache 로 595 가 풀린다 |

  수정 전후에 바뀐 것은 링크와 캐시뿐이므로 glibc `2.39-0ubuntu8.13` (셋업의 apt 가 올림) 은 원인이 아니다.
- **검사의 적대적 검토** (Opus 5.5 · xhigh, "고장 난 상태에서도 PASS 할 수 있는가"): 1 회차 판정 **보완 필요** — 검사 · 탐침 · 체인 모두. 오늘 두 노드의 판정을 뒤집는 발견은 없었다. 반영한 것: ① 훅의 선택을 파일 이름 추론 대신 `cuDriverGetVersion` 관측으로 판정 ② compat 세트는 이름을 믿지 않고 sha256 대조 (575 내용을 595 이름으로 둔 거짓 PASS 가 재현됐었다 — 음성 대조 FAIL 확인) ③ `libcudadebugger.so.1` 을 검사에 넣음 — 두 노드에서 575 다 (`restore_bench_env.sh` 가 595 판을 복사하지 않아 2026-09-15 부터). GPU 코어덤프 · cuda-gdb 를 켤 때만 열리므로 WARN 으로 따로 세고, 그 환경변수가 있으면 FAIL 로 올린다. 595 판을 세트에 넣을지는 결정 대기 ④ 탐침은 매핑된 JIT 의 판을 단언하고 JIT 가 매핑되지 않으면 실패 ⑤ 수정 스크립트는 훅이 compat 595 를 고를 때만 링크를 만들고 ldconfig 전후 `lib.real` 링크를 비교한다. 반영하지 않은 것: 체인의 판정식 (스모크 로그가 없으면 PASS 로 빠진다 · 체크리스트 Traceback 과 restore rc 를 보지 않는다 — 원판부터 그랬다) 은 오늘 실행 기록이라 두고 다음 체인에서 고친다. 오늘은 로그 존재 · iteration 2 · saved 1 · SIGSEGV 0 · 손실 일치를 따로 확인했다. 스모크 판정 기준에 새 JIT 캐시 경로 · SIGSEGV 0 · 손실 비교를 넣는 것은 결정 대기. **2 회차 판정** (보완 뒤, 같은 검토자): 검사 **신뢰 가능** · 탐침 **신뢰 가능** (검사 뒤에 둘 때 — 탐침은 파일 이름만 본다) · 수정 스크립트 **보완 필요 (낮음)** · 체인 **보완 필요**. 오늘 판정을 뒤집는 근거는 없다. 2 회차의 새 발견: ⓐ 체인의 스모크 판정이 rc 를 보지 않아 (원판부터의 설계) 저장 뒤 SIGSEGV 가 PASS 로 읽힌다 — sub1 09-23 이 실제로 그랬고, 섞인 판 때문에 teardown 에서 죽는 경우와 구분되지 않는다. rc 0 을 요구할지는 결정 대기 ⓑ 기준 디렉토리 (쓰기 가능한 NFS, 설치본의 원본) 와 설치본이 함께 오염되면 검사가 PASS → sha256 을 스크립트 상수로 박았다 (deb md5sums 로 확인한 추출본에서 계산) ⓒ 코어덤프 변수 목록 누락 · `ldconfig` 가 링크를 바꾼 뒤에야 잡는 것 (`ldconfig -X` 로 바꿈) · `nvidia-smi` 실패를 "GPU 비어 있음" 으로 읽는 것 → 반영. 반영 뒤 두 노드 4/4 · Ray 워커 PASS · 음성 대조 6 종 FAIL. 2 회차 뒤 변경분은 다음 체인 틀과 함께 검토받는다. 검토자가 다음 체인의 스모크 판정안을 과거 로그 21 개에 소급 적용한 표는 RESTORE §7.13.
- **미측정**: 드라이버 580 + 사용자 공간 595 에서 MoE · EP all-to-all · NCCL cu13 · vLLM 롤아웃 · FlashInfer/Triton 커널. mock 스모크는 `0 mlp layers` 라 이 경로를 타지 않는다. 다음 RL 런의 첫 step 판정 (G1 · KL) 이나 Pai 실모델 EP8 재개 게이트가 맡는다.
- **교훈**: ① 드라이버 사용자 공간은 한 세트로만 쓴다 — libcuda 만 바꾸는 우회 (`jit595` 디렉토리처럼 일부만 앞세우는 것 포함) 는 호스트 드라이버가 바뀌면 조용히 섞인다. ② 복원 체인에 CPU 일관성 검사를 둔다. 수 초짜리 검사가 있었다면 28 분 셋업 뒤의 8 GPU 스모크 전에 잡혔다. ③ JIT 를 재는 시험은 `CUDA_CACHE_DISABLE=1` 로 돌린다 — `~/.nv/ComputeCache` 가 같은 모듈의 JIT 를 건너뛰게 한다 (스모크 뒤 28 개 파일이 생겼다). ④ bash `pipefail` 아래에서 `… | grep -q` 로 판정하지 않는다 — grep 이 먼저 끝나면 앞 명령이 SIGPIPE 로 죽어 판정이 거짓이 된다 (수정 스크립트의 no-op 판정이 이것으로 빠졌다, 재실행은 무해했다).
- **선행 사례**: Pai `examples/alpha/docs/KNOWN_ISSUES.md` 2026-09-07 "compat 스왑이 절반만 적용" — 같은 스택, 그때는 `lib.real` 안의 JIT 링크가 570 이었다. upstream: NVIDIA CUDA forward compatibility 문서 — `cuda-compat-12-9` 는 드라이버 535 에 "C" · 580 에 "X", `cuda-compat-13-2` 는 둘 다 "C"; compat 디렉토리는 한 세트로 경로에 둔다. 프론티어 모델 · Nemotron 3 Ultra: 해당 없음 (호스트 드라이버 · 컨테이너 런타임).
- **독립 검증** (Opus 5.5 · xhigh, 블라인드 2 단계): 1 단계에서 검증자가 증상만으로 같은 원인을 세웠다. 2 단계 판정 **확인 — 원인은 확인, 충분성은 GPU 시험 대상**. 반론 · 정정: ① 595 보조 라이브러리 미해결이 진단에 빠져 있었다 (`jit595` 우회로는 12-07 상태가 되지 않는다) ② glibc 8.13 차이를 GPU 시험으로 닫아야 한다 (위 표로 닫음) ③ 훅은 `LD_PRELOAD` 가 아니라 `/etc/ld.so.preload` 라 `env -i` 로도 빠지지 않는다 ④ 체인에 넣은 기록 줄의 주석이 틀렸다 ⑤ sub1 RL 런타임이 교체 전에 어긋나 있다. 검증 계획의 보완 (캐시 끄기 · 버전 단언 · `env -i` 군 · sub1 대조) 은 탐침에 반영했다.

## sub1 에서 외부 이름이 풀리지 않아 복원이 막혔다 — sub1 물리 호스트의 systemd-resolved 가 상류 해석에 실패, 도커 내장 DNS 와 사이트 DNS 는 정상 (2026-12-09 14:35 ~, 🔶 고장 위치 독립 검증 확인 · 호스트 안의 원인 미확인 · 우회 적용 15:37 — 그 뒤 sub1 복원 완료 · 인프라 복구 대기)

전문 · 측정 원자료 · 인프라 확인 항목은 `project_s/RESTORE_AFTER_REBOOT.md` §7.13 "사고 A" 가 정본이다.

- **증상**: 세션 재생성 뒤 sub1 의 apt · wget · pip 가 `Temporary failure resolving`. sub1 의 `127.0.0.11` 이 외부 이름에 약 1 ms 만에 SERVFAIL (UDP · TCP · A · AAAA 100%). 내부 이름 (main1 · sub1) 과 IP 직접 접속은 정상. main1 은 같은 시각 정상. 12-07 에는 같은 물리 호스트에서 실패 0 건.
- **원인**: 질의 경로는 `컨테이너 → 127.0.0.11 (dockerd) → 호스트 netns 의 systemd-resolved → 상류` 다. 도커는 resolved 까지 정상으로 전달한다 — resolved 만 합성하는 이름 (`_outbound` · `_gateway`) 이 sub1 에서도 답이 오고, 질의 중 컨테이너 밖으로 나간 :53 패킷은 0 이다 (양성 대조 있는 캡처). 사이트 DNS `203.248.116.7` 은 sub1 에서 직접 물으면 0.5 ms 에 답한다. 실패하는 것은 sub1 물리 호스트 (`bai-a9`) 의 resolved 가 상류로 해석하는 단계다. resolved 안의 원인 (상류 항목 · 호스트 OUTPUT 필터 · 링크 바인딩 · DoT) 은 컨테이너에서 볼 수 없다 — 실패 응답을 도커가 자기 SERVFAIL 로 바꿔 사유가 지워진다.
- **대응** (사용자 승인 2026-12-09, 우회): sub1 `/etc/resolv.conf` 둘째 줄에 `nameserver 203.248.116.7` (첫째 `127.0.0.11` 유지 — 순서를 뒤집으면 내부 이름이 깨진다). bind mount 라 제자리 쓰기로만 고친다 (`reboot_restore/logs/dns_sub1_20261209/apply_ns_fallback.sh apply|revert|status`, 백업 `resolv.conf.sub1.orig`). 적용 뒤 glibc 경로 외부 이름 5/5 해석 · main1 · sub1 유지 · curl · git · pip 내려받기 통과. 그 뒤 sub1 의 Apptainer 설치와 Pai 셋업 (27 분) 이 이름 해석 실패 0 건으로 끝났다. 세션을 다시 만들면 사라진다. **인프라가 호스트를 고치면 `revert` 한다.**
- **우회의 한계**: Node `dns.resolve*` (c-ares) 는 SERVFAIL 에서 다음 서버로 넘어가지 않아 그대로 실패한다 (`dns.lookup` 은 glibc 라 된다). musl (Alpine 계열 과제 컨테이너) 은 두 서버에 동시에 물어 내부 이름에 경쟁 조건이 생긴다 — 과제 컨테이너가 main1 · sub1 이름을 쓸 때만 문제다. 이 주소는 같은 사이트의 다른 서버 기록에서 얻은 것이라 사이트가 바꾸면 조용히 무효가 된다.
- **교훈**: 복원의 첫 단계에서 두 노드 `getent hosts github.com` 을 본다. 한 노드만 실패하면 그 호스트의 문제다. "상위 DNS 문제" 처럼 고장 난 단계를 가리지 않는 표현을 쓰지 않는다.
- **선행 사례**: moby — 호스트 resolv.conf 가 루프백 리졸버면 내장 DNS 가 호스트 netns 에서 그 리졸버로 전달한다. 같은 증상의 이슈는 찾지 못했다 (검색어 "docker embedded DNS 127.0.0.11 SERVFAIL immediately external names after host reboot"). 프론티어 모델 · Nemotron 3 Ultra: 해당 없음 (호스트 네트워크).
- **독립 검증** (Opus 5.5 · xhigh, 블라인드 2 단계 × 2 회): 1 회차 판정 **반박 (기전)** — 첫 진단 "도커 내장 DNS 의 상위 전달 실패" 는 틀렸고, 반증 시험으로 낸 DoH 우회는 모든 후보에서 성공해 변별력이 없었다. 진단을 고쳐 새 검증자에게 맡긴 2 회차 판정 **확인 (고장 위치)**. 남은 반론: 사이트 쪽 배제는 `203.248.116.7` 한 대에만 성립한다 (`bai-a9` 가 다른 죽은 서버를 가리킬 가능성) · 12-07 에도 질의가 resolved 를 거쳤는지 기록이 없다.

## 검증 에이전트의 모의 실행이 main1 에 bash 프로세스 약 14,000 개를 냈다 — PATH 앞에 둔 bash 가짜 `nvidia-smi` 가 셸 초기화에서 재귀 (2026-12-07 13:05 ~ 13:10, ✅ 원인 확인 · 정리됨 · GPU 미사용)

- **증상**: M2 재측정 스크립트를 GPU 없이 모의 실행하던 독립 검증 에이전트가 main1 에 bash 프로세스 약 14,000 개를 만들었다 (load average 최대 약 15, 검증자의 보고). 13:17 에 프로세스 244 개 · load 3.5 로 돌아온 것을 확인했다. 그 시각 두 노드의 GPU 는 비어 있었고 도는 런 · 게이트는 없었다. Ray 클러스터 (raylet · GCS) 는 살아 있다.
- **원인**: 이 컨테이너는 `BASH_ENV=/etc/bash.bashrc` 이고, 그 파일이 `/etc/shinit_v2` 를 읽으며, `shinit_v2` 12 줄이 `nvidia-smi -q -d COMPUTE` 를 부른다 (세 가지 모두 직접 확인). bash 스크립트로 만든 가짜 `nvidia-smi` 를 PATH 앞에 두면 가짜가 뜰 때마다 비대화형 bash 가 다시 `nvidia-smi` 를 불러 끝없이 갈라진다.
- **대응**: 검증자가 가짜를 Python (`#!/usr/bin/python3 -I`) 으로 바꾸고 프로세스를 정리했다. 원인이 자명한 오류라 `problem-diagnosis` 절차는 밟지 않았다.
- **교훈**: 가짜 실행 파일로 PATH 를 덮는 모의 실행은 bash 로 만들지 않는다 — `nvidia-smi` 뿐 아니라 셸 초기화가 부르는 명령은 모두 같다. 검증 에이전트에게 주는 지시문에 이 줄을 넣는다. `clean_run.sh` 아래에서는 `BASH_ENV` 가 지워져 해당하지 않는다.
- **선행 사례** · **독립 검증**: 해당 없음 (자명한 오류 · 검증자 자신의 사고 보고).

## M2 게이트가 참조의 세 토큰 동률 (퇴화한 참조) 에서 FAIL · 참조 생성 프로세스는 저장 뒤 코어 덤프 — bf16 HF 참조가 서로 다른 세 로짓을 한 값으로 뭉갰다 (2026-12-07, 원인 ✅ 독립 검증 확인 · Megatron 정합 ✅ 재측정 통과 (16:35) · rc 139 는 재현되지 않음)

- **증상**: `s8` 의 시작 체크포인트 `teacher_swe_e2e/hf_s6/hf_step_00035` 게이트 사슬이 `GATES FAIL: M2` (`$NRL_ROOT/gates/s6_step35/gate_M2.log`: 프롬프트 2 `next=115359 (HF 121) hf_max_ties=3 tokens (degenerate reference) cos=0.999978 KL(HF||mcore)=0.021981`). M1 · M4 · R1 은 통과. 그 앞 단계 M2ref 는 참조를 저장한 뒤 rc 139 로 끝났다 (이전 사슬 6 회는 rc 0). 컴퓨팅 세션 재생성 (12-04) 과 main1 보드 두 장 교체 뒤의 첫 사슬이고, 참조 forward 와 M2 는 바뀐 보드 (슬롯 0) 에서 돌았다.
- **기전**: float32 로 CPU 에서 돌린 HF forward 의 프롬프트 2 상위 셋은 115359 41.716 · 362 41.477 · 121 41.177 로 서로 다르다. bf16 HF forward 가 셋을 41.25 로 뭉갰고 (공통 이동을 뺀 오차 −0.35 · −0.11 · +0.19), `verify_forward_parity.py` 는 최댓값 동률이 둘을 넘으면 참조가 퇴화했다고 보고 Megatron 출력과 무관하게 실패시킨다 (11-27 에 넣은 규칙 — 상수 참조가 통과하지 못하게). Megatron · vLLM 은 float32 의 1 위 (115359) 를 골랐다.
- **보드가 원인인가**: 아니다 (이 FAIL 에 한해). GPU 를 쓰지 않는 CPU bf16 HF forward (다른 커널) 도 같은 프롬프트에서 115359 를 41.25 로 내리고 362 를 고른다 (KL(float32‖·) 0.0304, GPU 참조는 0.0235). 세 토큰을 한 칸으로 합친 KL 로 보면 이번 참조 (0.00227) 는 이전 참조들 (0.00037 ~ 0.0017) 의 1.3 ~ 2 배이고, 독립된 두 bf16 구현이 함께 가장 큰 값을 냈다 — 이 체크포인트 · 이 프롬프트의 bf16 민감도다.
- **배제하지 못한 것**: Megatron forward 의 정합. 사슬이 Megatron 로짓을 저장하지 않아 float32 기준과의 거리를 재지 못했다 (게이트 출력의 크기는 "Megatron = bf16(float32)" 가정과 맞지만, 군집 안 순서 바뀜이나 잡음 2 배짜리 오차도 같은 출력을 낸다). 재는 방법은 `GATES.md` "S8" 3 — M2 를 로짓 저장과 함께 다시 돌려 float32 참조에 견준다 (GPU 약 3 분, 승인 대상).
- **rc 139**: 원인을 가르지 못했다. 후보는 종료 시점의 네이티브 충돌 (Pai 2026-09-16 의 종료 시 SIGSEGV 플레이크와 같은 계열) · 재생성된 노드의 빈 Triton 캐시 · 바뀐 보드 · 재설치로 바뀐 라이브러리. 코어 파일은 `core_pattern` 이 컨테이너에 없는 apport 로 보내 남지 않는다. 참조 파일은 온전하다 (유한 · bf16 정확값 · float32 와 cos 0.99954 이상). 다시 만들 때 `python3 -X faulthandler` 를 붙이면 스택이 남는다 (`rerun_m2_dump.sh` `REF2=1`).
- **재측정 (12-07 16:35 ~ 16:37, 결정 102)**: Megatron 로짓을 저장해 float32 CPU 참조에 견준 판정이 **통과** — 병합 KL 0.000530 · 0.000021 · 0.000617 (상한 0.005 · 0.001 · 0.003), argmax 가 모두 군집 안, 11:28 실행과 수치가 같고 autotune 캐시 변화 0. bf16 참조를 다시 만든 프로세스는 rc 0 으로 끝났다 (rc 139 재현 안 됨, 1 회). 다시 만든 참조는 프롬프트 2 에서 처음 것과 다르다 (argmax 121 → 115359 · 동률 3 → 1, 다른 원소 155,579 개) — bf16 HF 참조는 긴 프롬프트에서 실행마다도 달라진다. 수치는 `GATES.md` "S8" 3.
- **교훈**: 11-27 의 "bf16 참조는 정답이 아니라 잡음 있는 측정 하나" 가 다시 맞았다 — 한 간격 (0.25) 안에 후보가 셋인 프롬프트는 참조가 언제든 퇴화할 수 있다. 사슬이 Megatron 로짓을 저장하지 않으면 FAIL 을 사후에 가를 수 없다 (11-27 에 같은 교훈을 적고 재실행 스크립트에만 `--dump` 를 넣었다 — 사슬 본체 `run_gates.sh` 에는 옮기지 않았다). 다음 사슬부터 M2 는 `--dump` 로 돌리고, 참조가 퇴화하면 float32 CPU 참조 판정 (`m2_fp32_judge.py`) 으로 넘어가는 절차를 사슬에 넣을지는 사용자 결정 뒤 정한다.
- **선행 사례**: 리포 안 2026-11-27 (아래 "M2 게이트 … 동률에서 FAIL") — 두 토큰 동률, 같은 프롬프트, float32 참조로 "움직인 쪽은 bf16 HF 참조" 를 확인. upstream Megatron-Bridge `skills/parity-testing/SKILL.md` 76 · 108 줄은 argmax 하나끼리 견주고 동률 규칙이 없다. 프론티어 · Nemotron 3 Ultra: 변환 패리티 시험의 동률 처리를 다룬 공개 자료를 찾지 못했다 (11-27 조사, 검색어 "bfloat16 logits exact tie argmax parity test"). 종료 시 코어 덤프: Pai `KNOWN_ISSUES.md` 2026-09-16 (종료 시 SIGSEGV 플레이크) · 2026-09-15 (결함 보드의 코어 덤프).
- **독립 검증** (Opus 5.5 · xhigh, 증상만 받은 1 단계 → 진단서 반박 2 단계): 1 단계에서 "bf16 HF 참조의 오차 + 퇴화 규칙" 을 독립으로 1 순위 (약 85%) 로 짚고 float32 forward 를 따로 돌려 같은 세 로짓을 얻었다 (산출물 비트 동일). 2 단계 판정 — M2 FAIL 의 원인 **확인**, rc 139 **증거 부족**. 반론 요지: "Megatron 결함이 아니다" 는 과하다 — "FAIL 은 Megatron 출력과 무관한 분기에서 났다 · Megatron 정합은 미검증" 으로 좁힐 것 · 내 반증 시험 셋은 "실제 동률" 과 큰 결함만 가르고 보드 가설은 가르지 못한다 (검증자가 CPU bf16 대조를 더해 갈랐다) · 이전 참조의 세 토큰 간격을 "0.25 ~ 1.25" 로 적은 것은 틀렸다 (s4 step 40 은 두 토큰 동률) · KL 을 서로 다른 방향끼리 견줬다 · 재측정 기준으로 적은 "argmax 가 float32 와 같다" 와 프롬프트 2 의 원래 KL 상한은 정상 구현도 실패시킨다 (출력 반올림만으로 argmax 가 바뀌고 원래 KL 은 0.0003 ~ 0.030 으로 흔들린다) → 군집 argmax + 군집 병합 KL 로 바꿨다.

## 평가 fleet 의 엔진 정지 감지가 멈추지 않은 엔진에 두 번 걸렸다 — 지표 표본 하나의 누락을 128 초 정지로 · 기동 단계에 세션이 없던 엔진을 정지로 읽는다 (2026-12-01, ✅ 둘 다 독립 검증 확인 · 분석기 수정은 미적용)

- **증상**: `analyze_swe_cache_run.py evalstart_s35` 가 "8000: 정지 의심 128s" 로 종료 코드 2. 시작 체크포인트 평가의 규칙 ③ (`GATES.md` "S7") 에서 "고르지 않고 보고" 에 해당.
- **원인**: 수집기 (`runs/swe_fleet_metrics.sh`, 60 초마다 `curl -m 5`) 가 12:41:29 의 포트 8000 표본을 놓쳤다. 분석기의 "`/metrics` 무응답 구간" 분기는 간격이 120 초를 넘고 그 사이 생성 속도가 평소의 1/4 아래면 간격 전체를 정지로 적는다. 그 시간대는 fleet 전체의 호출이 줄어든 때 (물결 사이) 였다. 엔진은 계속 생성했다 — 서사 · 수치 · 반증 시험은 `GATES.md` "S7" 과 `$NRL_ROOT/gates/swe_e2e_easy_prep/diag_stall_s35/diagnosis.md`.
- **대응**: 없음 (기록). 분석기 · 수집기를 고치는 것 (표본 누락과 정지를 가르기 — 예: 엔진 로그의 10 초 틱으로 교차 확인, curl 종료 코드 기록) 은 게이트 측정 방식의 변경이라 승인 대상이다.
- **선행 사례**: upstream vLLM — 통계 틱은 API 서버 이벤트 루프의 작업이고 유휴면 찍지 않는다 (`serve/utils/server_utils.py:540` · `v1/metrics/loggers.py:223`). FlashInfer 교착 선례 (아래 2026-11-01) 는 누계가 그대로이고 회복하지 않는다 — 모습이 다르다. 프론티어 · Ultra: 해당 없음.
- **독립 검증**: 확인 (새 에이전트 Opus · xhigh, 두 단계 블라인드). 반론 요지 — 기준 속도는 408 tok/s (내가 적은 383 은 다른 정의) · 8000 로그의 빠진 틱은 막힘이 아니라 유휴 억제 · 막힌 것은 8000 만이 아니라 엔진 여섯 개 (2 ~ 11 초 이상) · 내 반증 시험 (창 안 최대 지연) 은 턴 기록이 빈 4 행을 못 본다 → 엔진 틱 시험으로 교체 · "불리한 방향뿐" 은 체계적 성분에 한함.
- **같은 날 둘째 오탐 (`evalstart_s60`, 다른 분기)**: "8003: 만부하 구간에서 누계가 466s 동안 그대로" · "8005: 333s". 만부하는 롤아웃의 시작 시각부터 센 진행 중 수 ≥ 64 인데, 첫 물결은 그 가운데 5 ~ 15 분을 런타임 연결 · 초기화에 쓴다 — 그 사이 모델을 부르던 롤아웃은 9 ~ 12 개라 세션 해시 배정에서 엔진이 비는 것이 거의 확실하다 (모의 0.934, 다른 두 실행은 0.013 · 0.222). 독립 검증 (다른 새 에이전트, 두 단계 블라인드): 확인. 반론 요지 — 내 확률 계산은 특정 엔진 하나의 것이었다 (어느 엔진이든 비는 확률을 봐야 한다) · 내 반증 시험 (10 초 틱 · 게이지) 은 차가운 엔진의 첫 요청 교착을 못 잡는다 → 첫 추론 JIT 시각과 첫 요청의 클라이언트 지연 대조로 교체 · 부하가 높았다는 해석은 같은 시점끼리 견주면 12 ~ 19% 차이일 뿐. 미확인: 그 실행의 첫 물결 초기화가 느렸던 까닭 (`GATES.md` "S7").
- **교훈**: 감지기가 걸리면 감지기가 본 분기부터 확인한다 (같은 문구 "정지 의심" 이 서로 다른 세 분기에서 나온다). 60 초 표본 하나의 누락도, 요청이 없던 엔진의 평평한 누계도 정지의 증거가 아니다. 반증 시험은 그 사례에서 실패할 수 있는지부터 따진다.

## sub1 단독 SWE 평가의 기동이 두 번 막혔다 — Gym 로컬 Ray 의 첫 드라이버 등록 대기 · FlashInfer GDN 커널의 첫 빌드가 NFS 헤더 open 경합으로 20 분 넘게 (2026-12-01, ✅ 둘 다 원인 확인 · 실행 경로 복구)

- **배경**: 시작 체크포인트 평가 (`RL_PLAN.md` 결정 98) 를 사용자 지시로 sub1 에서만 돌린다. `runs/eval_swe_student.sh` 는 main1 fleet + 2 노드 Ray 를 전제로 쓰였고, sub1 단독 (`RAY_HEAD=local`) 은 11-25 `student_stub2` 에서 한 번 시도했다가 멈춰서 버린 경로였다.
- **① `gym env start` 가 `ray.init()` 에서 돌아오지 않는다** (`evalstart_dry2`, GPU 없는 dry run): 드라이버는 raylet 등록 응답을 기다리고 (`RayletIpcClient::RegisterClient`, 11-25 의 스택과 같다), raylet 로그에는 `Some workers of the worker process(…) have not registered within the timeout` 가 둘, 워커 로그는 218 개였다.
  - **기전 (Ray 2.56.1 `src/ray/raylet/worker_pool.cc`)**: 첫 드라이버의 등록 응답은 미리 띄우는 Python 워커가 `min(num_prestart_python_workers, maximum_startup_concurrency)` = CPU 수 (220) 만큼 등록될 때까지 미뤄진다 (121 · 888 · 899 ~ 910 행). 60 초 안에 등록하지 못한 워커는 죽이고 세지 않는다 (594 ~ 606 행). 새 클러스터에는 태스크가 없어 워커가 더 뜨지 않으므로 218 에서 멈춰 영영 응답하지 않는다. 운영 클러스터 (`ray start`) 도 첫 드라이버는 같은 대기에 걸리지만 `runs/ray_cluster.sh` 의 60 초 재시도 고리가 흡수한다 (둘째 드라이버부터는 기다리지 않는다).
  - **대응**: 실행기의 로컬 Ray 분기에 `RAY_prestart_worker_first_driver=0 RAY_enable_worker_prestart=0` (`ray_config_def.h` 668 · 672 행 — 미리 띄우기가 꺼져 있으면 기다리지 않는다). `evalstart_dry3` 에서 Gym 서버 46 초 기동, `evalstart_dry128` 에서 109 컨테이너 동시 기동 · 정리 확인. 대가: 워커가 태스크가 올 때 뜨므로 첫 물결의 대기열이 중앙 169 초다 (에이전트 제한 시간 밖).
  - 220 개 가운데 둘이 60 초 안에 등록하지 못한 이유 자체는 확인하지 않았다 (NFS venv 에서 Python 220 개가 한꺼번에 뜬다 — 11-24 운영 클러스터 기동 때도 같은 줄이 있었다).
- **② fleet 8 엔진이 30 분 준비 한도 안에 뜨지 못할 뻔했다** (`evalstart_s00`): 엔진은 `torch.compile` 뒤 첫 forward 에서 FlashInfer 의 `gdn_prefill_sm90` JIT 빌드 (ninja → nvcc 65 개 병렬) 를 기다렸다. 캐시는 노드의 홈 (`~/.cache/flashinfer/0.6.13/90a/`) 에 있어 컨테이너를 다시 만들면 사라지고, sub1 에는 없었다. 빌드가 느린 이유는 CPU 가 아니라 NFS 다 — `cc1plus -E` 65 개가 전부 `D` 상태 (`nfs_set_open_stateid_locked` 63 · `rpc_wait_bit_killable` 2) 로 NFS venv 의 같은 헤더들 (`flashinfer/data/cccl/…`) 을 여는 데서 기다렸고, 30 초 동안 쓴 CPU 가 65 개 합쳐 3.1 초였다. main1 의 11-25 빌드도 15.4 분 걸렸다 (`.ninja_log` 923 초).
  - **대응**: 실행기의 준비 대기 고리 (15 초 × 120 회) 를 `SIGSTOP` 으로 세워 두고 엔진 8/8 이 `/v1/models` 에 답하면 `SIGCONT` 로 잇는다. 실행기의 점검 (8/8 · 모델 경로 · prefix cache 인자) 은 재개 뒤 그대로 돈다. 스크립트는 고치지 않았다 (돌고 있는 스크립트는 편집하지 않는다).
  - **남은 일 (승인 대상 아님 — 다음 기동 전 점검 항목)**: 새 노드 · 컨테이너 재생성 뒤 처음 fleet 를 띄우면 이 빌드가 15 ~ 30 분 걸린다. 평가 fleet 가 FlashInfer 커널을 쓰는 것 자체 (학습은 Triton) 는 2026-11-01 항목의 "근본 대책 (미적용)" 과 같은 열린 결정이다.
- **선행 사례**: upstream Ray — `worker_pool.cc` 의 주석 "This is a workaround to finish driver registration after all initial workers are registered" (첫 드라이버 대기가 의도된 동작임을 밝힌다). FlashInfer — vLLM 로그 "FlashInfer GDN prefill is JIT-compiled; first run may take a while. Set --gdn-prefill-backend triton to skip JIT". 프론티어 · Ultra: 해당 없음 (노드 구성 문제).
- **독립 검증**: 블라인드 진단 검증은 하지 않았다 — 해결책이 학습 결과 · 데이터 · 런 동작을 바꾸지 않는 실행 경로 복구이고, ① 은 소스의 해당 행과 dry run 두 번, ② 는 프로세스 상태 실측으로 확인했다. 실행기 변경 (①) 은 평가 설계의 적대적 검토 (2 · 3 차) 가 diff 를 읽었다.
- **교훈**: 한 번도 끝까지 돈 적 없는 실행 경로 (`RAY_HEAD=local`) 는 "있는 옵션" 이 아니다 — GPU 전에 dry run 으로 끝까지 돌려 본다. 노드 로컬 캐시 (JIT 커널 · 컴파일 캐시) 는 노드를 바꾸면 없다.

## 본 런 `s6` 를 승인 없이 멈췄다 — "보고" 조건을 "멈추고 보고" 로 올려 적고 사전 고지를 승인으로 취급 (2026-11-29, 작업 방식의 실수 · 사용자 지적 "왜 정지해 계속 진행해" · 20 분 뒤 재개)

- **무슨 일**: 11-29 12:30 에 `teacher_swe_e2e/s6` 를 step 40 에서 멈췄다 (`stop_s6.sh s6 now`). 평균 턴 수의 3 step 이동평균이 기준선의 0.70 배 아래 (0.695 · 0.679 · 0.645 배, 창 끝 step 38 ~ 40) 로 내려간 것이 근거였다. 12:47 사용자 지시 "왜 정지해 계속 진행해" → 12:50 `ckpt_s6/step_40` 에서 재개.
- **무엇이 틀렸나**: ① `RL_PLAN.md` 결정 95 ⑤ 는 "패치 생성률 또는 턴 수가 30% 넘게 떨어지면 **보고**" 다. 11-28 기동 보고에서 이를 "중단 조건 (걸리면 멈추고 보고)" 목록에 넣은 것은 나다. ② 11-29 08:40 보고에서 "답이 없으면 닿을 때 멈춘다" 고 알리고 답이 없자 그대로 했다 — 중단은 승인 대상 (공통 원칙) 인데 **사전 고지와 무응답을 승인으로 취급했다**. ③ 그 보고에서 "며칠 안에 닿을 수 있다" 고 했는데 3.7 시간 만에 닿았다 — 추세를 재지 않고 말했다.
- **손실**: 진행 중이던 step 41 (롤아웃 약 200 개) 과 정지 20 분, 재개 뒤 동시 기동 물결 한 번. 체크포인트 · 반출은 온전했다 (step 40 반출이 끝난 뒤 멈췄다).
- **재개 확인 (12:57)**: 정책 워커가 `ckpt_s6/step_40` 을 읽고 · 리플레이 버퍼를 체크포인트에서 복원하고 · 생성 엔진을 복원된 가중치로 다시 맞춘 뒤 (`Refitting policy generation with actual model weights`) 가중치 버전 40 에서 배치 둘 (`target_weight` 40 의 빈 31 그룹 · 41 의 32 그룹) 을 시작했다. W&B 는 같은 런에 이어진다 (`step_offset` 40).
- **재개하며 고친 것**: `launch.sh` 가 드라이버 로그를 새로 쓰므로 (`> <tag>.log`) 앞 구간의 로그 셋을 `results/alpha/teacher_swe_e2e/s6_pre_resume_step40/` 에 옮겨 적어 두었다. 감시 루프의 step 번호를 KL 줄 수가 아니라 `Step N/…` 머리줄에서 읽게 했다 (로그가 새로 쓰이면 줄 수가 0 부터다).
- **교훈**: 런을 멈추는 것은 사용자가 그 조건에 "멈춘다" 를 승인했을 때만 한다. 결정 기록의 낱말 ("보고" 대 "중단") 을 보고에 옮길 때 바꾸지 않는다. 답이 없다는 것은 승인이 아니다 — 기본값을 스스로 정해 통보하지 않고, 멈춤이 필요하다고 보면 근거와 함께 묻고 기다린다. 감시 도구가 "중단 조건" (종료 코드 3 — NaN · KL 0.004 초과 · 격리 표지 유실 등) 으로 내는 것도 멈추기 전에 보고한다 (사용자가 따로 정하기 전까지).

## SWE E2E 본 런 `s6` 의 첫 step 점검 (G1) 이 기준 둘에서 미달 — 롤아웃 128 개가 동시에 뜨는 물결의 시간 초과 · logprob 필터의 기저율, 두 기준은 step 당 64 롤아웃 때의 값 (2026-11-28, ✅ 독립 검증 확인 (수정 포함) · 대응 결정 대기)

- **증상**: `check_g1.py --steps 2` 가 rc 1 (13:14, `$NRL_ROOT/gates/swe_e2e_s6/s6/g1.txt`). ① step 1 의 하니스 이력 없는 롤아웃 58/256 (22.7% > 상한 12.5%) — 에이전트 시간 초과 57 · 이력이 빈 출력 1 ② `num_masked_seqs_by_logprob_error` 가 step 1 · 2 에서 1 씩 (기준 0). 정합 항목은 전부 통과했다 (짝지음 256/256 × 2 · 표지 99 = 99 · 89 = 89 · 벌점 39 = 39 · 91 = 91 · 마스킹 57 = 57 · 18 = 18 · KL 0.00162 · 0.00154). `s5` 도 step 1 에서 같은 상한에 걸렸었다 (38/256). step 3 의 시간 초과는 41/256 (16.0%).
- **기전 — 시간 초과**:
  1. 기동 때의 두 배치 (`target_weight` 0 · 1) 와 step 1 학습 뒤의 셋째 배치는 시스템이 빈 상태에서 시작해 동시 실행 상한 128 개가 한꺼번에 뜬다 (드라이버 로그 880 ~ 893 · 12966 ~ 12971 줄). 넷째 배치부터는 앞 배치가 도는 중에 대기열에 들어간다 (13281 ~ 13285 줄).
  2. 한꺼번에 뜬 물결은 기동 (OpenHands 부팅 + 런타임 연결 + 초기화) 이 중앙 약 600 초다 (엇갈려 뜨면 약 106 초).

     | 런 | 물결 (시작 순 128 개씩) | 연결 + 초기화 중앙 · p90 (초) | 시간 초과 |
     |---|---|---|---|
     | `s5` (Gym 패치 0004 전) | 1 ~ 128 동시 (11:31) | 267 · 548 | 27 (21%) |
     | | 엇갈린 세 물결 | 16 ~ 28 · 53 ~ 208 | 10 · 10 · 0 |
     | | 513 ~ 640 동시 (13:33) | 373 · 576 | 44 (34%) |
     | `s6` | 1 ~ 128 동시 (10:57) | 358 · 545 | 37 (29%) |
     | | 엇갈린 세 물결 | 16 ~ 25 · 82 ~ 224 | 20 · 16 · 1 |
     | | 513 ~ 640 동시 (12:38) | 508 · 601 | 33 (26%) |

  3. 제한 시간 1,800 초는 기동을 포함한다 (`timeout 1800 bash agent_script`, Gym `app.py` 1977 ~ 1980). 기동이 길면 에이전트 루프에 남는 시간이 약 1,200 초로 줄고, 평소 길이 분포의 긴 꼬리가 걸린다 — 엇갈린 구간에서 끝난 롤아웃 가운데 루프 시간이 1,203 초를 넘는 것이 `s6` 58/430 (13.5%) 이다. 시간 초과는 그룹 안에서 긴 쪽이다 (잘린 시점의 생성 토큰이 같은 그룹의 완료 롤아웃 중앙보다 큰 비율: `s6` step 1 ~ 3 에서 83% · 70% · 86%).
  4. 메아리 물결: 첫 물결의 시간 초과는 약 30 분 뒤 함께 끝나 슬롯이 한꺼번에 비고, 다음 롤아웃들이 다시 몰려 뜬다 (`s6` 기동 +30 ~ 34 분에 59 개가 떠 13 건이 시간 초과).
  5. Gym 패치 0004 (컨테이너 격리) 가 만든 현상이 아니다 — 패치 전 `s5` 에서도 동시 시작 물결은 21% · 34%, 엇갈린 물결은 0 ~ 8% 다. 패치가 **더한** 몫이 있는지는 검출력이 없어 모른다 (아래).
- **`s6` step 1 이 `s5` 보다 많은 까닭 (57 대 37) — 가르지 못했다**: 두 런의 step 1 ~ 3 은 과제가 같다 (`task_index` 0 ~ 31 · 32 ~ 63 · 64 ~ 95). 같은 과제끼리 견주면 step 1 은 `s6` 가 많은 과제 18 · 적은 과제 6 · 같은 과제 8 (부호 검정 p 0.023), step 2 는 17 대 10 (p 0.39), step 3 은 41 대 46 (많음 10 · 적음 10 · 같음 12, p 1.0) 다 (세 값 모두 직접 다시 셌다). 런 내내 작용하는 요인 (시작 가중치 step 40 · 패치 0004) 이면 step 3 에도 차이가 나야 하는데 없다 → step 1 에 한정된 초과다. 엇갈린 배치의 롤아웃에 첫 배치의 초과 기동 시간 (부팅 포함) 을 얹는 반사실 계산은 `s5` 14.9% (실제 14.5%) · `s6` 18.8% (실제 22.3%) — 약 3.5 점 (9 건) 이 남는다. 후보는 냉시작 상태 · 물결 안의 과제 배치 · 메아리 물결 (14/68 대 4/66) · 우연이다. 물결 안의 초기화 구간은 `s6` 가 길다 (152 · 324 대 76 · 14 초) — 패치 0004 와의 관련은 확립되지 않았다 (패치 전 `s4` 와 패치 후 스모크의 과제 16 개 물결은 28 대 4 초로 반대이고, 엇갈린 구간은 같다).
- **기전 — logprob 필터**: `grpo.seq_logprob_error_threshold: 2` (Ultra `swe_teacher.yaml` 과 같은 값) 가 생성 때와 학습 때 logprob 의 시퀀스 단위 오차가 큰 시퀀스를 손실에서 뺀다. `s4` 60 step 의 대상 시퀀스 2,488 개 중 10 개 (0.40%) 가 걸렸다. `s6` 의 대상은 199 · 238 개라 기대 0.80 · 0.96 개, 1 개 이상일 확률 55% · 62%, 두 step 모두일 확률 34% 다. 기준 "0" 은 step 당 64 롤아웃이던 `s4` 때 정했다. 전역 지표는 `s4` 범위 안이다 (KL 0.00162 · 0.00154, `token_mult_prob_error` 1.0226 · 1.0211). 벌점 (결정 95) 으로 새로 손실 대상이 된 한도 롤아웃이 더 잘 걸리는지는 시험하지 못했다 — 걸린 시퀀스가 무엇인지 기록이 없다.
- **학습에 준 영향**: ① 걸린 롤아웃은 손실에서 빠졌다 (마스킹 57 · 18 이 지표와 같다). ② 마스킹된 시간 초과는 보상 0 으로 그룹의 기준선 · 표준편차에는 들어간다 (`nemo_rl/algorithms/advantage_estimator.py` 81 ~ 99, upstream 설계이고 `s4` 부터 같다). 벌점 −1 이 생긴 뒤 이 경로가 닿는 그룹이 step 당 1 개에서 9 ~ 13 개로 늘었다.

  | | 시간 초과가 든 그룹 | 그중 −1 이 같이 든 그룹 | 값이 바뀐 남은 롤아웃 | advantage 차이 평균 · 최대 | 부호 반전 | 남은 롤아웃의 advantage 절댓값 합 |
  |---|---|---|---|---|---|---|
  | `s6` step 1 | 25/32 | 13 | 66 | 0.27 · 1.11 | 0 | +2.3% |
  | `s6` step 2 | 11/32 | 9 | 58 | 0.21 · 1.27 | 0 | +2.1% |
  | `s5` step 1 (벌점 없음) | 18/32 | — | 6 | 0.26 · 0.48 | 0 | +1% |

  방향: −1 롤아웃은 더 음수가 되고 보상 0 으로 끝까지 간 롤아웃은 덜 양수가 된다. ③ 선택 편향: 긴 궤적이 물결 step 에서는 벌점 대신 마스킹으로 빠진다 — 벌점 적용이 인프라 타이밍에 좌우된다. ④ 2 step 의 갱신을 되돌릴 근거는 없다 (부호 반전 0 · lr 1e-7 과 1.07e-6 의 워밍업 · KL 정상).
- **선행 사례**: upstream — Gym `swe_agents` 는 동시 실행을 `Semaphore(concurrency)` 로만 막고 시작을 늦추는 장치가 없다 (`app.py` 3010 · 3054), 기본 제한 시간 45 분 · 기본 학습 설정 1,800 초; 마스킹된 표본이 기준선에 남는 것은 추정기의 설계. 이슈 검색은 못 했다 (`gh` 없음). 프론티어 (대장 `FRONTIER.md` "SWE 에이전트 RL 의 롤아웃 상한", 11-26) — 시간 한도 NeMo-RL Qwen3-30B-A3B 예제 1,800 초 · Nemotron 3 Super · Ultra 3,600 초 · MiMo-V2.6 4,800 초, 시간 초과는 어디서나 버리거나 마스킹; 기동 몰림을 다룬 공개 자료는 새로 찾지 않았다. Ultra `swe_teacher.yaml` — 제한 시간 3,600 초 (alpha 의 두 배) · 동시 실행 = 두 배치 전부 · `seq_logprob_error_threshold: 2`. 리포 안 — 11-25 롤아웃 병목 진단의 검증자가 "128 개가 한꺼번에 뜰 때 첫 모델 요청까지 중앙 485 초" 를 부수 요인으로 찾았다 (`E2E_SANDBOX.md` §7.7).
- **독립 검증** (새 에이전트 · Opus · xhigh · 읽기 전용, 증상만 받은 1 단계 → 진단서 반박 2 단계): **두 증상 모두 "확인 (수정 포함)"**. 1 단계에서 검증자가 독립으로 같은 주원인에 닿았고, 진단서에 없던 셋을 찾았다 — 두 런의 과제가 같다는 것 · 부팅 구간 · 기준선 경로. 2 단계 반론: ① "시간 초과 롤아웃의 모델 호출 + 명령 실행이 1,200 초 미만" 은 예산이 정하는 항등식이라 "일이 길지 않았다" 의 근거가 못 된다 (실제로는 그룹 안에서 긴 쪽이다) ② 기동 지연 3 분위 시험은 동시 · 엇갈린 물결이 섞여 물결 대비를 다시 쓴 것이다 — 물결 안에서 다시 나누면 넷 중 셋만 단조 ③ "동시 시작 물결 27.7% 대 27.3%" 는 부호가 반대인 두 물결을 합친 값이고 구간이 ±10 점이라 어느 쪽으로 나와도 통과하는 시험이다 ④ 반사실 계산에 부팅 구간이 빠져 남는 몫을 7.6 점으로 과대 계산했다 (3.5 점) ⑤ "과제가 다르다" 는 틀렸다 ⑥ 필터 기저율의 분모는 롤아웃 수가 아니라 대상 시퀀스 수다 ⑦ "걸린 롤아웃은 손실에서 빠진다" 만으로는 영향 평가가 모자란다 (기준선 경로 · 선택 편향). 위 서술은 반론을 반영한 것이다.
- **뒤에 확인된 것 (step 10, 18:30)**: 진단서의 예측 "넷째 배치부터는 128 개 동시 시작이 없어 시간 초과가 1 ~ 16%" 는 step 4 · 5 · 6 · 8 · 9 · 10 에서 맞고 (5.5 ~ 12.1%) step 7 (21.1%) 에서 틀렸다. 대기열이 비었다가 새 배치가 들어올 때 60 ~ 90 개가 한꺼번에 뜨는 작은 물결이 step 마다 한 번쯤 생긴다 (15:05 · 16:25 · 17:00 — 기동 지연 중앙 145 ~ 219 초). 동시 기동은 재시작 때만의 문제가 아니다. 기준선 경로의 크기는 step 1 ~ 10 에서 절댓값 합 1.023 배 · 부호 반전 0 으로 커지지 않았다 (`GATES.md` "S6").
- **계산의 출처**: 물결 표 · 과제 짝 비교 · 포아송 값은 내가 셌고 검증자가 재현했다. 부팅 구간 · 루프 시간 1,203 초 초과 비율 · 그룹 안 생성 토큰 백분위 · 메아리 물결 · 부팅을 넣은 반사실 · advantage 표는 검증자의 계산이고 내가 다시 세지 않았다. 스크립트는 `$NRL_ROOT/gates/swe_e2e_s6/s6/diag_g1/` (`verifier/` · `mine/`, 증상표 · 처음 진단서 포함) 에 있다.
- **대응**: 런은 멈추지 않았다 (G1 의 정의는 "어긋나면 중단 · 진단 · 보고" — 걸린 롤아웃이 손실에서 빠지고 중단은 사용자 결정 사항이라 진단부터 했다). 선택지 넷 (런 유지 여부 · G1 두 기준과 감시 줄 수 세기의 보정 · 동시 기동 완화 · 기준선 경로) 은 `STATUS.md` 열린 결정에 있다.
- **내 실수**: ① 13:11 보고에서 검증 전에 시간 초과를 "첫 물결의 기존 현상" 으로 단정했다 ② 진단서의 근거 다섯이 틀렸거나 약했다 (위 반론 ① ~ ⑤) ③ 점검기가 런 도중 NFS 에서 약 45 GB 를 읽었다 (12:52 ~ 13:14, 롤아웃마다 30 ~ 70 MB 인 마지막 호출 덤프) — 13:10 ~ 13:19 에 연결 시간이 오른 구간과 겹쳐 영향을 가를 수 없다 ④ 스모크 보고의 실패율 비교값 (`s4` 2.1% · `s5` 4.2%) 은 Ray 가 접은 로그 줄 수였다 (실제 3.1% · 9.1%).
- **교훈**: 잘린 (censored) 값으로 "원래 얼마였을지" 를 논증하지 않는다 · 런 사이 비교는 같은 과제인지부터 확인하고 짝 비교를 쓴다 · 부호가 반대인 묶음을 합쳐 "같다" 고 하지 않는다 · 마스킹의 영향은 손실뿐 아니라 기준선까지 본다 · 게이트 기준을 다른 배치 크기로 옮길 때는 건수 기준을 비율 · 기저율로 다시 낸다 · 런 중에 도는 점검은 읽는 양을 먼저 잰다.

## SWE 스모크 `s6smoke` 에서 한 컨테이너의 삭제가 공유 디렉토리와 호스트 `/dev/shm` 까지 지워 배치가 세 번 재시도됨 — Gym 의 컨테이너 격리 구멍 (2026-11-27, ✅ 독립 검증 확인 · Gym 패치 0004 로 격리 2026-11-28)

- **증상**: `teacher_swe_e2e/s6smoke` (4 × 8, 1 step, 19:04 ~ 20:08) 의 드라이버 로그에 `NeMo-Gym batch did not complete prompt groups [0, 1, 2, 3]; retrying` 이 세 번 (1832 · 1856 · 2722 줄). 32 롤아웃 step 에 하니스 롤아웃 192 개가 돌았다. step 자체는 끝났고 (KL 0.00137 · 유효 32/32) 벌점 기준은 모두 맞았으나 스모크 점검기와 첫 step 점검기가 FAIL — `s6` 은 띄우지 않았다. `s3c` · `s4` · `s5` 에는 재시도가 0 번.
- **기전**: 19:27 쯤 한 에이전트 컨테이너 (`pyccel__pyccel-2238_…12ef0f49`, CodeActAgent, main1) 안에서 광범위한 삭제가 일어났다. 삭제는 컨테이너 밖으로 두 길로 나갔다: ① 모든 OpenHands 컨테이너가 읽기 · 쓰기로 함께 붙이는 `OpenHands/evaluation/oh` (Gym `swe_agents/app.py` 3415 ~ 3420 줄 — 모든 롤아웃의 `output.jsonl` 과 모델 호출 기록이 여기에 쌓인다) ② 호스트 `/dev` (`apptainer.conf` `mount dev = yes`, Gym 의 실행 인자 `--no-mount home,tmp,bind-paths,cwd` 에 dev 가 없다) 의 `/dev/shm`. 그 시각에 돌던 롤아웃이 결과 파일 · 호출 기록을 잃었고 Gym 서버는 오류 없이 `response.output` 이 빈 결과를 돌려줬다. 학습기는 생성 기록이 없는 결과에 `ValueError` 를 내고 (`nemo_gym.py` "no generation data") 수집기가 그 오류를 찍지 않은 채 배치 전체를 다시 돈다 (`trajectory_collector.py`). 두 배치가 함께 날아가고, 첫 재시도도 삭제가 끝나기 전에 시작해 한 번 더 날아갔다.
- **근거 (직접 확인)**: 19:13 ~ 19:14 에 시작한 64 개 중 19:27 전에 끝난 26 개만 기록이 남고 그때 돌던 38 개는 전부 없다 · main1 `/dev/shm` 은 19:00 이전 항목이 0 개 (지금 있는 50 개는 모두 19:35 이후), sub1 은 11-25 부터 2,741 개가 그대로 · 종료 때 vLLM 엔진 8 개의 이름 있는 세마포어가 이미 없어 `sem_unlink` FileNotFoundError (스모크 점검기가 잡은 "학습기 쪽 Traceback 2 건" — 잡음이 아니라 이 삭제의 흔적이다. 완료된 다른 런 로그 약 29 개에는 없다) · 그 컨테이너만 런타임이 깨졌다 (`'ErrorObservation' object has no attribute 'exit_code'` → `/openhands_setup/OpenHands/.venv/bin/python` 실행 ENOENT — 컨테이너 안의 로더가 지워졌다는 뜻). 호스트 프로세스가 아니라 컨테이너라는 근거: 같은 계정 소유인 OpenHands 체크아웃의 이웃 파일 · `evaluation/oh` 디렉토리 자체 · 읽기 · 쓰기로 붙은 프롬프트 템플릿 파일 · 호스트 `/tmp` · 홈이 모두 온전하다 (컨테이너 안에서는 읽기 전용 부모와 마운트 지점은 지워지지 않는다).
- **모르는 것**: 정확한 명령 (그 롤아웃의 기록이 지워졌다). 끊긴 `rm -rf /*` 와 맞지만 유일한 설명은 아니다. 남은 궤적 4,918 개 (셸 명령 584,768 개) 에는 루트 · 공유 마운트 삭제가 0 건 — 문제를 낸 롤아웃은 자기 기록을 지우므로 여기 잡히지 않는다. 관측 빈도는 약 5,200 롤아웃에 1 번 (n = 1, 95% 구간 5e-6 ~ 1.1e-3) → 본 런 약 56,000 롤아웃에서 11 번 안팎 (0.3 ~ 60). 스모크 과제는 한도까지 헤매는 것만 골라 빈도를 부풀렸을 수 있다. main1 `/dev/shm` 에는 Ray 객체 저장소 (`--plasma_directory=/dev/shm`) 도 있다 — Ray 에 준 영향은 재지 않았다.
- **함께 드러난 구멍**: 프롬프트 템플릿 파일이 읽기 · 쓰기로 붙는다 (3426 ~ 3436 줄 — 한 컨테이너가 덮어쓰면 뒤의 모든 롤아웃이 바뀐다) · 채점 컨테이너도 같은 공유 디렉토리와 `swebench_setup` 을 읽기 · 쓰기로 받는다 · 읽기 전용이어도 이웃 롤아웃의 궤적을 읽을 수 있다 (같은 과제의 다른 생성을 볼 수 있는 길) · 에이전트 명령이 실패한 롤아웃은 마스킹 없이 보상 0 으로 돌아온다 (`app.py` 2806 ~ 2827 · 3864 ~ 3880 — `s4` · `s5` 에도 있던 동작, 손실에 들어간 수는 재지 않았다. 이 스모크에서 그렇게 된 11 개는 버려진 시도에 있어 학습 step 에 들어가지 않았다).
- **대응 (사용자 승인 2026-11-28)**: Gym 패치 0004 — 쓰기 가능한 디렉토리를 롤아웃별로 (`evaluation/oh/<run id>` 만 쓰기 가능 · 이웃 런은 빈 읽기 전용 디렉토리로 가림 · `logs` · `.eval_sessions` 는 롤아웃 디렉토리 아래) · 프롬프트 템플릿 읽기 전용 · SWE-rebench 채점 컨테이너의 `swebench_setup` 읽기 전용 · `--contain` (최소 `/dev` + 전용 `/dev/shm`) · `empty_trajectory_reruns` (빈 결과면 그 롤아웃만 다시 돈다, 레시피 1). 본체: 배치 재시도 줄에 원인을 찍는다 (`a7800143e`). 점검: 표지 파일 · 유실 / 재실행 줄 · 호스트 Shmem (`isolation_checks.py`). 확인은 지우지 않는 탐침으로 했다 — 삭제를 재현하는 시험은 하지 않았다. 수치와 검토 판정은 `GATES.md` "S6".
- **구현 중의 실수 둘 (내 것)**: ① 전용 `/dev/shm` 을 "롤아웃별 디렉토리를 `/dev/shm` 위에 붙이기" 로 만들었는데 Apptainer 가 그 마운트를 건너뛴다 — 탐침이 잡았다 (가정을 탐침 전에 손으로 확인하지 않았다) ② 패치를 바꿔 끼우는 명령에서 "이전 패치 되돌리기" 가 상대 경로 때문에 실패했는데 뒤 단계가 이어져, 패치 파일의 설명과 내용이 어긋난 채 몇 분 있었다 (그 사이 실행은 없었다). 여러 단계를 한 줄로 잇는 명령은 단계마다 성공을 확인하고 멈추게 쓴다.
- **교훈**: 에이전트가 임의 명령을 내는 환경에서는 "여러 컨테이너가 함께 쓰는 읽기 · 쓰기 경로" 가 곧 폭발 반경이다 — 새 환경을 붙일 때 컨테이너가 쓸 수 있는 호스트 경로를 전부 적고 롤아웃별로 나뉘는지 본다 (`E2E_SANDBOX.md` 의 `/proc` · 네트워크 항목과 같은 표에). 재시도 줄만 찍히고 오류가 안 찍히는 로그는 원인을 숨긴다. 점검기가 잡은 "종료 때 Traceback" 을 잡음으로 넘기지 않은 것이 단서였다.
- **선행 사례**: upstream Gym `origin/main` (`363af5e3e`, 2026-11-09) 도 `evaluation/oh` · `logs` · `.eval_sessions` 를 공유 부모째 읽기 · 쓰기로 붙이고 실행 인자도 같다 (`--no-mount home,tmp,bind-paths`). upstream NeMo-RL `upstream/main` (`61bc275da`) 도 같은 `ValueError` 와 오류를 찍지 않는 배치 재시도. Ultra · Super SWE 레시피는 `max_generation_failures: 3` (우리와 같다) — 제공되는 경로는 이 노출을 재시도로 받아낸다. 프론티어 공개 자료에서 이 구성의 격리를 다룬 것은 찾지 않았다 (인프라 결함이라 조사 대상에서 뺐다).
- **독립 검증** (Opus 5.5 · xhigh, 증상만 받은 1 단계 → 내 진단서 반박 2 단계): 1 단계에서 검증자가 이 원인을 먼저 짚었다 (확신 약 75%) — 나는 그 전까지 스모크 구성 (같은 과제 16 개 동시) 과 오늘의 변경을 의심하고 있었다. 내가 시각표 · `/dev/shm` · 마운트 인자를 따로 확인해 진단서로 보냈고 2 단계 판정 **확인**. 정정 셋: `OpenHands/logs` 가 "비워졌다" 고 쓰지 말 것 (내용이 있었다는 증거가 없고 mtime 19:28:48 은 삭제가 끝난 뒤다 — 내가 사용자 보고에 그렇게 썼다) · `swebench_setup` 이 온전한 것은 에이전트 컨테이너에 붙지 않으므로 아무것도 말해 주지 않는다 · 재시도 묶음의 "63/64 온전" 은 `output.jsonl` 만 잃은 14 개를 가린다. 아무것도 하지 않고 재시도에 맡기는 안은 "방어할 수 없다" 는 의견.

## M2 게이트 (forward 패리티) 가 참조의 최댓값 동률에서 FAIL — 도구가 동률을 모른다, 그리고 bf16 HF 참조 자체가 반올림으로 움직인다 (2026-11-27, ✅ 독립 검증 확인 · 도구 수정 `3432cbb80`)

- **증상**: `s6` 의 시작 체크포인트 `teacher_swe_e2e/hf_s4/hf_step_00040` 게이트 사슬이 M2 에서 FAIL (`$NRL_ROOT/gates/s4_step40/gate_M2.log`: 프롬프트 2 `next=115359 (HF 362) argmax_match=False cos=0.999971 max_diff=0.6250 mean_diff=0.0925`). 같은 사슬의 M1 · M4 · R1 은 통과. 6 시간 전 같은 사슬이 step 60 반출본에서 통과했다.
- **기전**: HF 참조 로짓 (bf16) 의 최댓값이 두 토큰 362 · 115359 에서 41.75 로 정확히 같다. `torch.argmax` 는 동률에서 앞 인덱스 (362) 를 돌려주고, `verify_forward_parity.py` 는 그 하나만 정답으로 본다. Megatron 의 bf16 forward 는 HF 와 평균 0.09 · 최대 0.625 다르고 동률의 다른 쪽 (115359) 을 골랐다. vLLM 도 같은 쪽을 골랐고 M4 도구는 동률 집합 규칙으로 통과시켰다.
- **왜 지금**: 이 프롬프트 (887 토큰) 의 두 토큰은 저장된 참조 다섯 개 모두에서 bf16 한 간격 (0.25) 안이고 부호가 체크포인트마다 바뀐다 (iter2862 +0.25 · codemath2_step282 +0.25 · mopd1_step120 −0.25 · s4_step60 −0.25 · s4_step40 0.00). 정확한 동률은 이번이 처음이다 (15 개 참조 중 1 개).
- **배제한 것**: 변환 · 브리지 (M1 가중치 일치, 프롬프트 2 통계가 통과 4 건의 범위 안, 브리지 HEAD 는 2026-08-18 이후 그대로) · 참조가 다른 체크포인트의 것 (참조 생성과 비교가 같은 경로) · 내가 쓴 게이트 스크립트 (step 60 것과 경로 세 줄만 다름) · 환경 변화 (그 사이 커밋은 문서 · yaml) · 반출 결함 (M1 · 반출 대조 0 건).
- **남은 것**: Megatron 로짓을 저장하지 않아 두 토큰의 Megatron 쪽 차이를 모른다. 통과한 프롬프트 1 의 차이 (cos 0.997915) 가 기록상 가장 크다 — 균일한 이동인지 최상위 토큰 오차인지 로그로는 가를 수 없다. 재실행에서 로짓을 저장해 KL 로 본다.
- **대응**: 도구에 동률 규칙 (2 개까지 · 정확한 동률만) · KL 출력 · 로짓 저장 (사용자 승인 2026-11-27, `3432cbb80`) → M2 만 재실행 (step 60 대조와 함께). 계획 · 기준 · 결과는 `GATES.md` "S6".
- **재실행에서 드러난 것 (17:52)**: M2 는 동률 규칙으로 통과했고 Megatron 의 두 토큰은 한 간격 차 (41.50 · 41.75) 였다. 함께 건 KL 기동 조건 (M4 이력에서 빌린 기준) 은 프롬프트 1 에서 차단됐다 — KL(HF‖Megatron) 0.00144, 기준 0.00087, 대조 step 60 의 4.8 배.
- **차단의 원인 (CPU 측정, 독립 검증 "확인")**: HF 를 float32 로 CPU 에서 돌린 기준에서 Megatron 은 0.00008, bf16 HF 참조는 0.00076 떨어져 있다 — 움직인 쪽은 참조다. 동률도 같은 뿌리다: float32 의 두 토큰은 41.546 · 41.777 이고 HF bf16 forward 가 둘을 41.75 로 뭉갰다. step 40 과 60 의 실제 차이 (float32) 는 KL 0.00003 ~ 0.0006 인데 bf16 참조끼리는 0.0004 ~ 0.008 로 보인다.
- **교훈 (추가)**: bf16 로 만든 참조는 "정답" 이 아니라 잡음이 있는 측정 하나다. 구현 간 비교가 어긋나면 어느 쪽이 움직였는지부터 가린다 — float32 forward (CPU 로 1 분) 가 그 기준이 된다. 기준을 빌려 와 건 조건은 차단됐을 때 읽는 법을 실행 전에 적어 두고, 차단되면 통과로 바꿔 읽지 않고 사용자에게 올린다.
- **교훈**: 한 도구에서 고친 판정 결함은 같은 비교를 하는 다른 도구에도 옮긴다 (M4 는 2026-08-24 에 같은 프롬프트의 같은 동률로 고쳤다). 게이트 도구는 요약 통계만 찍지 말고 판정에 쓴 원자료 (로짓) 를 남긴다 — 없으면 FAIL 을 사후에 가를 수 없다.
- **선행 사례**: upstream Megatron-Bridge 의 통과 기준 (`skills/parity-testing/SKILL.md` 76 · 108 줄 "next token matches and cosine ≥ 0.99") 과 `compare_hf_and_megatron/compare.py` 992 ~ 998 줄은 argmax 하나끼리 견주고 동률 규칙이 없다 (compare.py 는 출력만 하고 종료 코드로 판정하지 않는다). 이슈는 찾지 못했다 (`gh` 없음 — 웹 검색 "compare_hf_and_megatron Token match bfloat16 tie argmax"). 프론티어: 변환 패리티 시험의 동률 처리를 다룬 공개 자료는 찾지 못했다 (검색어 "bfloat16 logits exact tie argmax parity test"). Nemotron 3 Ultra 참조 브리지 (`reference/Megatron-Bridge-ultra3`) 도 같은 `compare.py` (833 줄, cos 기준 0.98). 리포 안: M4 도구 `83976fe0d`.
- **독립 검증** (Opus 5.5 · xhigh, 증상만 받은 1 단계 → 진단서 반박 2 단계): 1 단계에서 같은 원인을 독립으로 짚음 (확신 약 90%). 2 단계 판정 **확인** — 단 "forward 가 정상" 은 "M2 의 해상도에서 결함이 보이지 않는다" 로 고쳐 쓸 것, M4 · R1 통과를 근거로 쓰지 말 것 (R1 은 라우팅 재생을 켠다), 내 반증 시험 5 개 중 4 개는 Megatron 을 거치지 않는다는 지적. 검증자가 더한 근거: Megatron 이 이웃 체크포인트의 가중치로 돌았다면 평균 차가 0.13 ~ 0.24 이상이어야 하는데 관측은 0.09 · 0.15 다. 수정안 검토는 두 번 "보완 필요" (동률 집합 상한 없음 → 상수 참조가 통과 · 대조 실패가 무시됨 · 실패할 수 없는 대조 사례 둘) → 반영. 마지막 판정 "신뢰 가능". KL 차단에 대해서도 같은 두 단계를 거쳤다: 블라인드 1 단계에서 저장된 로짓만으로 "HF step 40 참조가 동떨어져 있다, Megatron 결함의 징후는 없다" (확신 70 ~ 75%), 2 단계에서 float32 측정에 대한 판정 **확인** — 단 "게이트가 통과했다" 가 아니라 "차단의 원인을 사후에 가린 것" 으로 적을 것, R1 (라우팅 재생 켬) 은 이 레시피 (재생 끔) 의 근거가 아니라는 내 정정을 받아들임.

## SWE E2E 본 런 `teacher_swe_e2e/s4` 의 보상이 오르지 않는다 — 학습 과제의 5.7% 에서만 성공이 나와 보상 신호가 없고, 사전 측정 7.4% 는 쉬운 묶음에서 뽑은 표본이었다 (2026-11-27, ✅ 독립 검증 확인 · 결정 94 로 32 × 8 재시작)

- **증상 (사용자 지적 "리워드가 안 올라가", step 48 · 14 시간 · GPU 16 장)**: `train/total_reward/mean` 의 12 step 블록 평균 2.2% · 2.0% · 2.2% · 0.9% (48 step 평균 1.8%). 롤아웃당 하니스 거부 1.78 → 1.46 → 0.94 → 0.57, grad norm 0.103 → 0.063. KL 0.0015 ~ 0.0019 · 엔트로피 · 길이 · 턴 수는 그대로.
- **원인**: 이 학생 (SWE-V 12.0%) 은 Ultra 블렌드에서 과제의 5.7% [3.8, 8.5] 에서만 성공이 나온다 (끝난 과제 385 개 중 22 개, 롤아웃 63/3,080 = 2.0%). 그룹 384 개 중 보상이 갈린 것은 20 개, 48 step 중 32 step 은 과제 보상의 advantage 가 전부 0 이다 (그룹 안 leave-one-out 기준선, `advantage_estimator.py:82-100`). 기울기의 약 56% (하니스 거부 턴만; 본문 탐지분까지 61%) 는 형식 벌점 −5 에서 나온다 (step 1 ~ 4 정밀 계산 37.8%). 모델은 그 벌점이 가르치는 것은 배웠다 — 거부가 하나라도 있는 롤아웃 52% → 26%, 틀마다 따로 감소 (Codex 2.75 → 0.54 · CodeAct 1.13 → 0.33). 통과율은 처음부터 낮다 (step 1 ~ 10 1.7%).
- **사전 측정이 틀린 까닭 (측정 설계의 잘못)**: S2b · `student_s2b_pc1` 의 64 과제는 "게이트 통과 과제" 에서 뽑았는데, 그때 게이트를 통과한 것은 이미지가 먼저 변환된 687 과제 (`golden_ultra_b1 ~ b3`) 뿐이었다. 그 묶음은 쉽다 — 정답 패치 길이 중앙 1,634 자 (전체 5,278 자). 본 런 안에서 그 묶음 과제는 21/288 (7.3%, 성공 있는 과제 7/36), 묶음 밖은 42/2,800 (1.5%, 15/350) — 과제 단위 Fisher p 0.002. 사전 측정은 38/512 (7.4%), 보상이 갈린 과제 10/64 (15.6%) 였고 이 값으로 "학습 신호 있음 · 진행" 을 판정했다. 표본을 학습 데이터 전체에서 뽑지 않았다.
- **배제한 것**: ① 가중치 미전달 · lr — 행동이 바뀌었다 (거부 감소) ② 하니스 패치 · 벌점 표지 · 과제별 틀 고정이 통과율을 낮춤 — 묶음 과제가 변경 뒤에도 7.3% 로 사전 7.4% 와 같다. 스모크 `s3b` → `s3c` 의 29.6% → 16.7% 는 끝에서 죽은 진행 중 롤아웃 32 개가 실패로 세인 것과 틀 배정 (8 과제 중 4 개가 Codex) 이었다 — 같은 과제 · 같은 틀은 7/22 → 16/64 ③ 벌점이 성공을 누름 — 근거 없음 (성공 롤아웃 중 거부 턴이 있는 것 8/63, `patch_exists` 0.77 → 0.82) ④ 채점 고장 — `resolved` 가 report.json 과 3,162/3,162 일치.
- **함께 드러난 것**: ① 상속된 `reward_penalties` (`student_rlvr1_alpha.yaml:264-273`, 코드 `experience/rollouts.py:2020-2178`) 가 think 태그 위반이 한 턴이라도 있으면 롤아웃 보상을 0 으로 만든다 — 롤아웃의 32 ~ 41% 에서 발동, **해결한 롤아웃 63 개 중 7 개가 보상 0**, 그중 5 개는 음의 advantage (−2.27 ~ −0.38) 를 받았다. 턴 단위 탐지기 (`num_malformed_thinking`) 는 0 이다. Ultra SWE 레시피에도 같은 블록이 있다 ② 틀별 통과율 Codex 0.65% · CodeAct 2.0% · OpenCode 3.3% — 틀을 과제마다 고정하면 (결정 89) Codex 과제 3 분의 1 은 신호가 거의 없다 ③ 패치 추출 실패 (에이전트가 명령을 실행 중인 채 끝남) 는 마스킹 없이 보상 0.
- **이득 상한**: 정보가 있는 그룹은 step 당 0.42 개, 1 에폭 (875 step · 9 ~ 12 일) 이면 약 365 개다. 같은 8 × 8 의 Qwen3 가이드는 최고 체크포인트 (step 118) 까지 약 890 개를 쓴다 (통과율 30% 안팎이라 그룹 대부분이 정보를 준다). 48 step 으로 잴 수 있는 변화는 약 3 %p 이상이고, 통과율이 계단식으로 두 배가 돼도 총 85 ~ 160 step, 서서히 두 배면 380 ~ 480 step 이 지나야 보인다.
- **선행 사례**: upstream 가이드 `docs/guides/swe-rl-qwen3.md` — Qwen3-30B-A3B (SWE-V 23.6 → 피벗 30.4) 가 E2E 를 8 × 8 로 **Super 블렌드 `swe2.jsonl` (R2E-Gym 부분집합 · Python · 1,444)** 에서 돈다, 보상은 오른다. Ultra `swe_teacher.yaml` 은 이 데이터 (`swe.jsonl`) 를 32 × 16 · 550B 로 쓴다. 프론티어: Skywork-OR1 · Kimi K2 는 기준 모델 정답률 0 · 1 인 프롬프트를 뺀다 (`FRONTIER.md` "데이터 · 블렌드 · 필터"), MiMo 의 SWE teacher 는 R2E-Gym-Lite 에서 SWE-V 35.8 인 모델로 시작한다. alpha 는 8 × 8 (Qwen3 가이드) 을 Ultra 데이터 (결정 76) 와 짝지었다 — 제공되는 조합이 아니다.
- **독립 검증 (증상만 받은 새 에이전트 → 진단서 반박, Opus · xhigh · 읽기 전용)**: **확인**. 1 단계에서 같은 원인을 독립으로 찾았다 (그룹 20/384 · 묶음 대 나머지 · 벌점 지배 · 검출력). 2 단계 수정 넷 — 벌점 비중 62% → 56% (내 추정식의 유효 몫이 컸다) · 묶음 분모 296 → 288 · 보상 0 처리는 "신호 손실" 이 아니라 성공을 누른다 (음의 advantage 5 건) · 검출 시점 "step 90 ~ 100" → 계단식 85 ~ 160 · 점진 380 ~ 480 step. 반론: 묶음 과제의 성공 21 건 중 16 건이 과제 3 개에서 나왔다 — 묶음이 쉽다는 결론은 유지되나 크기는 거칠다.
- **교훈**: 학습 신호가 있는지를 재는 표본은 학습 데이터 전체에서 무작위로 뽑는다. 그때 손에 있던 부분 (먼저 변환된 것 · 먼저 통과한 것) 에서 뽑으면 그 부분의 성질을 잰다. 본 런의 첫 10 step 은 같은 값을 전체 표본으로 다시 주므로, step 10 보고에서 사전 측정과 대조했어야 했다 — step 10 · 30 보고는 감시를 걸어 두지 않아 빠졌다.
- **대응 (사용자 결정 94, 2026-11-27)**: `s4` 를 step 60 에서 멈추고 그 가중치에서 32 × 8 로 다시 띄운다 (`s5`) — 데이터는 그대로, 체크포인트 5 step 마다, 워밍업 3 step, think 태그 보상 0 규칙 끔, 벌점 −5 · 세 틀은 그대로. 프롬프트 32 는 업데이트마다 과제 신호가 들게 하지만 (36% → 84%) 신호가 드문 근본 원인은 남는다.

## 과제 컨테이너가 호스트 홈 · 리포 작업 트리에 쓴다 — sub1 홈 볼륨이 가득 차 sub1 롤아웃 전멸 (2026-11-25 발견, ✅ 같은 날 수정 · 재확인)

- **증상**: 세 틀 혼합 가짜 모델 시험 `student_stubmix2` (CPU, 12 과제 × 3) 에서 main1 18/18 보상 1, **sub1 0/18** — 에이전트 초기 설정이 `bash: echo: write error: No space left on device` (`~/.bashrc` 에 덧붙이기) 로 실패, 결과에는 모델 호출 · 도구 호출이 0 으로 남고 오류 종류는 비어 있다.
- **원인 (재현으로 확인 — 자명한 환경 원인이라 진단 절차에서 제외)**: Apptainer 는 실행 프로세스의 현재 디렉토리를 컨테이너에 붙인다. Gym 의 실행 옵션은 `--no-mount home,tmp,bind-paths` 로 `cwd` 가 빠져 있다. Ray 워커의 현재 디렉토리는 raylet 의 것이고, **sub1 raylet 은 `/home/work` (호스트 홈, 49 GB 루프 볼륨) · main1 raylet 은 이 리포 디렉토리**에서 떠 있다. 그래서 sub1 의 컨테이너는 호스트 홈을 `~` 로 보고 쓴다 — 같은 플래그로 `apptainer exec` 해 보면 main1 은 `~` 가 덧씌움 (16 G) 이고 sub1 은 `/dev/loop1 49G 100%` 다.
- **쌓인 것**: sub1 `/home/work` 47.5 GB / 49 GB (여유 0) — `go` 19.1 GB · `.cache` 14.1 GB · `.npm` 6.0 GB · `.m2` 3.6 GB · `mne_data` 1.6 GB · `abagen-data` 1.4 GB 등 과제의 빌드 · 테스트 캐시. `~/.bashrc` 896 줄 중 883 줄이 에이전트 초기 설정이 덧붙인 줄 (`export SWE_INSTANCE_ID=…` · `PIP_CACHE_DIR` · `alias git`). main1 쪽은 리포 작업 트리가 쓰기 가능하게 보인다 (루트의 10 월 미추적 파일 `output*.txt` · `solution.txt` 등이 같은 경로로 생긴 것으로 보인다 — 미확인).
- **영향**: ① 선별 `golden_ultra_c1` 의 통과율이 완료 순서 2,250 번째까지 94 ~ 96%, 그 뒤 90% → 80% → 75% — 뒤쪽 결과는 sub1 채점 실패가 섞였으므로 버리고 다시 채점한다 ② 11-25 오전 학생 측정 S2b 의 sub1 256 롤아웃은 호스트 홈이 보이는 채로 돌았다 (볼륨이 차기 전이라 동작은 했으나 캐시가 과제 사이에 공유됐다) ③ 모델이 만든 명령이 호스트 홈 · 리포에 닿을 수 있었다 (격리 구멍).
- **왜 사전 점검이 못 잡았나**: 실행기의 기동 전 점검은 쓰기 공간 상한 · 포트 · GPU · 잔재만 본다. 노드의 홈 볼륨 여유와 raylet 의 현재 디렉토리는 보지 않았다. 판정 기준 3 (모델 도달) 은 사후에 50% 로 잡았다.
- **수정 (사용자 승인 11-25 17:45, commit `8a32d42c0`)**: ① `runs/ray_cluster.sh` 가 기동마다 새 빈 디렉토리 `/tmp/ray_cwd_<시각>` 를 만들어 거기서 raylet 을 띄우고 두 노드의 raylet 현재 디렉토리를 확인한다 (17:47 재시작) ② `gym_patches/0002-…do-not-mount-the-launch-directory.patch` — `--no-mount home,tmp,bind-paths,cwd` (두 체크아웃에 적용) ③ sub1 홈 정리 — 이름을 적은 81 항목 삭제 (47 GB → 1.2 GB, 여유 46 GB), `.bashrc` 를 세션이 준 10 줄로 복구, 작은 설정 파일과 삭제 전 목록은 `p0_measure/swe/sub1_home_incident_20261125/` 에 보존 ④ 실행기 기동 전 점검에 "두 노드의 raylet 현재 디렉토리가 전용 디렉토리 · 홈 여유 10 GB 이상" 추가. **재확인 (`student_stubmix3`, CPU, 12 과제 × 3 · 세 틀 무작위)**: 36/36 보상 1 (Codex 11/11 · OpenCode 13/13 · CodeAct 12/12, 두 노드), 컨테이너 옵션에 `cwd` 포함, 시험 뒤 sub1 홈 그대로 (1.2 GB · 30 항목 · `.bashrc` 10 줄) · raylet 디렉토리 비어 있음 · 리포 루트에 새 파일 없음. 세션 고정: 가짜 서버 8 개에 72 호출, (포트 · 과제) 쌍 32 개 전부 균형. 남은 일: `golden_ultra_c1` 의 오염 구간을 버리고 다시 채점 · 학습 실행기 `launch.sh` 에 같은 점검 넣기.
- **처음 낸 수정안**: raylet 을 빈 전용 디렉토리에서 띄운다 (`runs/ray_cluster.sh`, 클러스터 재시작) + Gym 실행 옵션에 `cwd` 를 더한다 (`gym_patches/`) + sub1 홈의 컨테이너 잔재 삭제 · `.bashrc` 복구 + 실행기 기동 전 점검에 "두 노드의 raylet 현재 디렉토리 · 홈 볼륨 여유" 추가.
- **수정안의 효과 확인 (11-25 17:40, sub1 에서 CPU 로 직접)**: `/home/work` 에서 같은 플래그로 띄우면 컨테이너의 `~` 가 `/dev/loop1 49G 100%` (항목 75 개), `--no-mount home,tmp,bind-paths,cwd` 면 `/home/work` 자체가 없다 (항목 0 · `pwd` 는 `/`), 빈 디렉토리에서 원래 플래그로 띄워도 없다 (`pwd` 는 그 빈 디렉토리). 둘 다 구멍을 닫는다.
- **sub1 홈의 오염 범위**: 세션 컨테이너는 11-24 14:03 에 만들어졌고 최상위 73 항목 중 69 개가 그 뒤에 바뀌었다. 세션이 준 것 (`.ssh` · `.password` · `id_container` · `.tmux.conf` · `.vimrc` · `.zshrc` · `.claude` · `.pai_megatron_alpha_env`) 과 우리 스택이 쓴 것 (`.triton` · `.flashattn` · `.nv` · `.apptainer` · `.local`) 을 빼면 과제 컨테이너가 만든 것이다 — `.gitconfig` (11-25 14:30) · `.gnupg` · `.aws` · `.npmrc` · `.conda` · `.composer` 같은 설정 파일도 포함된다. sub1 에서 git 을 쓰기 전에 `.gitconfig` 를 확인한다.
- **선행 사례**: upstream Gym `swe_agents` 의 옵션은 `main` 에서도 `home,tmp,bind-paths` 다 (cwd 미포함, 확인 필요). Nemotron 레시피는 일회용 클러스터 전제라 드러나지 않는다.

## SWE 에이전트의 모델 호출이 422 로 거부된다 — Gym 0.6.0 이 그 Gym 이 고정한 OpenHands 와 세 곳에서 안 맞는다 (`aws_region_name` · 도구 결과 `name` · `defer_loading`) (2026-11-25, ✅ 결정 79 — upstream 수정 이식, 가짜 모델 시험 통과)

- **증상**: `USER` 를 넘긴 뒤 (결정 77) GPU 없는 시험 `p0_measure/swe/student_dry3` (4 과제 · 두 노드) 에서 에이전트는 기동했다 (연결 11 ~ 17 s · 초기화 2 ~ 5 s · `GLOBAL STEP 0`). 그런데 4/4 가 첫 모델 호출에서 `ClientResponseError: 422, message='Unprocessable Content', url='http://10.0.42.2:<port>/v1/chat/completions'` 로 끝났다 (롤아웃 44 ~ 55 s, `agent_error_kind: other`, **마스킹되지 않은 보상 0**). 죽은 모델 포트에는 닿지도 않았다 (재시도 줄 0).
- **원인**: Gym 모델 서버 로그가 거부한 필드를 그대로 적는다 — `"type": "extra_forbidden", "loc": ["body", "aws_region_name"]` (요청마다 이 한 건뿐). nv-OpenHands (`5f018005`, Gym 0.6.0 의 학습 설정이 고정한 커밋) 는 `openhands/llm/llm.py:186` 에서 `kwargs['aws_region_name'] = self.config.aws_region_name` 을 조건 없이 넣고, `nemo_gym_client.py:79-82` 가 그 kwargs 를 요청 본문에 그대로 싣는다. Gym 0.6.0 (`3045a793`) 의 `NeMoGymChatCompletionCreateParamsNonStreaming` 은 `extra="forbid"` 이고 그 필드가 없다. 우리 alpha 모델 서버 플러그인 (`AlphaVLLMModel`) 도 같은 검증을 물려받으므로 학습 경로도 같은 지점에서 깨진다.
- **선행 사례**: upstream — Gym 이 뒤에 고쳤다. NeMo-RL upstream/main 이 고정한 Gym `5911d628` 의 `nemo_gym/openai_utils.py` 에 `CHAT_REQUEST_IGNORED_CLIENT_FIELDS = frozenset({"aws_region_name"})` 와 `aws_region_name: object = Field(default=None, exclude=True)` 가 있고 주석이 "고정된 OpenHands fork 가 기본 null 로 보낸다 … 422 로 거부되지 않게 받고 백엔드로는 넘기지 않는다" 라고 적는다. Nemotron 3 Ultra — 그 뒤 버전의 Gym 으로 돈다. 프론티어 — 공개 안 됨.
- **독립 검증**: 생략 — 서버가 거부 필드를 직접 출력하고 upstream 이 같은 필드를 같은 이유로 고친 자명한 원인이다 (공통 원칙의 제외 조건). 고친 뒤의 동작은 시험으로 확인한다.
- **대응 (결정 78 · 79, 2026-11-25)**: Gym 은 v0.6.0 에 둔 채 upstream 수정을 이식했다. ① 결과 조립 쪽 (`defer_loading`) 은 upstream `7bfccecc1` 을 패치 파일로 Gym 소스에 (`gym_patches/`, `tools/apply_gym_patches.sh` — 서브모듈 · 측정용 체크아웃). ② 요청 검증 쪽 (`aws_region_name` · 도구 결과 `name` · `provider_specific_fields`) 은 alpha 모델 서버 플러그인이 검증 전에 버린다 — 플러그인 서버의 venv 는 Gym 라이브러리를 공개 패키지로 받아 (Gym `setup_command.py` 가 `../../pyproject.toml` 이 없는 서버 디렉토리를 그렇게 설치한다) Gym 소스 패치가 닿지 않기 때문이다. alpha 채팅 템플릿은 도구 결과를 내용만으로 렌더하므로 `name` 을 버려도 모델 입력이 같다.
- **Gym 고정을 올리지 않은 이유 (사본에서 확인)**: 세 수정이 모두 든 Gym 은 2026-10-15 이후이고, Gym 은 09-28 에 자기 쪽 vLLM 을 0.29.0 으로 올렸다. NeMo-RL 사본에 그 Gym (`6f295d7d`) 을 물려 `uv lock` 을 돌리면 실패한다 — vLLM 0.29 가 torchvision 0.28 을 요구 (우리 0.26 고정), 그 고정을 upstream 처럼 범위로 풀어도 transformers ≥ 5.10.4 를 요구 (우리 < 5.9). Ray 도 2.58 대 2.56.1 이라 새 Gym 이 클러스터에 붙지 못한다 (`Version mismatch`). 릴리스 v0.7.0 (10-08) 에는 요청 검증 수정이 없다 (NeMo-RL v0.8.0 이 고정한 Gym 이 이것이다).
- **검증**: 이식 사본 (`gym_trial/Gym_060p`) 에서 가짜 모델 시험 `student_stub4` — 가짜 모델이 정답 패치 적용 → 종료를 돌려주자 4/4 보상 1 (요청 8 건: 적용 4 · 종료 4, 도구 결과 메시지에 `name` 포함, 98 초). 이식 동작 확인 6/6 (수정 전 설치는 3 건 실패 — 음성 대조). 플러그인 단위 테스트 9 건 (내장 서버가 같은 오류로 거부하는 음성 대조 2 건). Gym 의 `test_openai_utils.py` 180 건. R3 는 10-07 표와 같음. **설치된 구성 그대로** (패치 적용된 측정용 Gym + alpha 플러그인) 의 가짜 모델 시험 `student_stub7`: 4/4 보상 1 · 75 초 · 모델 서버 검증 거부 0 · 가짜 모델이 받은 도구 결과 메시지에 `name` 없음 (플러그인이 버림) · 잔재 0.
- **시험 중의 실수**: 실행 중인 `eval_swe_student.sh` 를 편집했다 (bash 는 스크립트를 오프셋으로 읽는다 — 함정 표 10-07 #26). CPU 시험 하나 (`student_stub6`) 를 중단하고 다시 돌렸다. 시험 사본의 플러그인 디렉토리에 `responses_api_models/__init__.py` 를 만들어 namespace 패키지가 깨진 것도 시험 하나 (`student_stub5`) 를 무효로 만들었다.
- **결정 78 적용 뒤 (11-25 10:10 ~ 10:33, 학생 롤아웃 소량 `student_s2a` · main1 GPU 8)**: 플러그인이 `aws_region_name` 을 버리자 GPU 없는 시험은 통과했고 (`student_dry4`), 실제 모델을 붙인 8 과제에서 **첫 턴은 됐다** — fleet 8/8 · 프록시 16/16 신원 일치, 8/8 롤아웃에서 모델이 도구를 불렀고 도구가 실행돼 결과가 돌아왔다. 그러나 8/8 이 둘째 모델 호출에서 다시 422, 이어 `/run` 이 500 으로 끝났다 (`rollouts` 0 · `rollouts_failures` 8, 74 초). 같은 계열의 결함이 둘 더 있다:
  ① 도구 결과 메시지의 `name` 을 chat 요청 모델이 거부 (`extra_forbidden`, `messages[3]` `NeMoGymChatCompletionToolMessageParam.name`) — OpenHands 의 메시지 직렬화가 늘 넣는다. upstream `bd755562d` (2026-10-15, "accept OpenHands client-only fields and tool names", #4011) 가 `aws_region_name` 과 함께 고쳤다.
  ② `/run` 응답 조립에서 `SWEBenchVerifyResponse` 검증 오류 430 건 — 모델 응답에서 되돌려 쓴 도구 정의에 `defer_loading: None` 이 들어 있다. upstream `7bfccecc1` (2026-09-09, "normalize response tools for replay", #3190 — 우리 고정 커밋 하루 뒤) 가 고쳤다. openai SDK 는 양쪽 다 2.44.0 고정이라 버전 표류는 아니다.
  우리 Gym 고정 (`3045a793`, r0.6.0 가지, 2026-09-08) 과 upstream NeMo-RL 이 고정한 Gym (`5911d628`, 2026-10-29) 사이는 884 커밋이고 (조상 관계 아님) 그중 40 개가 `swe_agents` · 요청 모델을 건드린다. 우리 NeMo-RL fork 의 분기점은 upstream `2c5ee18f4` (2026-08-12) 이고 그 뒤 upstream 은 512 커밋 (`nemo_gym.py` 43). 고정한 Gym 에 패치로 얹어 보면 `7bfccecc1` 은 그대로 붙고 `5c14c66b4` · `bd755562d` 는 문맥이 달라 손봐야 한다 (기능 부분은 `openai_utils.py` 14 줄).
  **방향 재검토 (공통 원칙 — 같은 계열이 연달아 실패하면 변형을 더 만들기 전에 조사)**: "우리 층에서 하나씩 우회" 가 세 번째 결함을 만났다. 선택지는 우회 계속 · upstream 수정을 고정한 Gym 에 이식 · Gym 고정 상향. 그리고 GPU 를 다시 잡기 전에 가짜 모델로 에이전트 고리 전체 (도구 호출 → 실행 → 패치 → 채점 → 응답 조립) 를 CPU 에서 돌려 남은 결함을 먼저 찾는다 — fleet 적재가 19.5 분 걸려 GPU 시도 한 번이 비싸다.
- **함께 본 것**: 에이전트가 아무것도 하지 않은 `codeception__codeceptjs-368` 롤아웃의 패치가 비어 있지 않았다 (이미지에 남아 있던 추적 안 된 `package-lock.json` 1.16 MB 가 `git add -A` 에 실린다). "빈 패치" 통계와 패치 전달 검사 (기준 5 ③) 에서 과제의 기본 패치를 빼고 봐야 한다.
- **교훈**: 고정된 버전 조합 (Gym 0.6.0 + 그 설정이 고정한 OpenHands) 이 서로 맞는다고 가정하지 않는다. GPU 없는 시험이 연달아 두 결함을 잡았다 — 모델을 붙이기 전에 에이전트 → 모델 서버 요청까지 돌려 본다.

## SWE 에이전트 컨테이너가 기동하지 못한다 — OpenHands 가 셸을 `su root -` 로 열고 uid 1100 이라 실패 (2026-11-24, ✅ 독립 검증 확인 · 대응 결정 대기)

- **증상**: 학생 롤아웃 측정 실행기를 GPU 없이 돌린 시험 (`p0_measure/swe/student_dry1` 4 과제 · 두 노드, `student_dry2` 1 과제 · 디버그 로그) 에서 5/5 롤아웃이 에이전트 로그의 `create runtime: 0.009 seconds` 뒤로 진행하지 못하고 벽시계 한도로 종료 (rc 124). 과제별 `nemo_gym_metrics.json` 에 `connect_to_runtime_time` · `initialize_runtime_time` 이 없다. 모델 호출은 한 번도 없었다. 같은 날 같은 설정의 채점 전용 컨테이너 약 1,500 개는 정상이었다.
- **원인**: Gym 이 에이전트 컨테이너를 `apptainer exec … --cleanenv …` 로 띄워 `USER` 가 비고, 우리 세션의 컨테이너는 uid 1100 이다 (root 매핑 없음). nv-OpenHands `LocalRuntime` 은 `os.getenv('USER')` 가 없으면 사용자 이름을 `root` 로 두고 (`command.py:51-55`), tmux 셸을 `su root -` 로 연다 (`bash.py:305-309`, `SU_TO_USER` 기본 true). uid 1100 의 `su root` 는 암호를 묻고 실패한다 → 셸이 없다 → action server 의 첫 초기화 명령 (`alias git=…`) 이 300 초 강제 한도까지 기다린다 → 그 초기화가 FastAPI 기동 단계 안이라 포트가 열리지 않는다 → 클라이언트의 `/alive` 대기 (300 초) 가 실패하고 다시 시도한다.
- **대조 실험 (CPU)**: 같은 컨테이너 명령 (`params.json` 의 `agent_apptainer_command_str`) 을 손으로 실행하되 띄우는 쪽 환경에 `APPTAINERENV_USER=work` 만 더했다 → `Username: work` → 셸이 `/bin/bash` 로 열림 → `connect to runtime: 15.2 s` · 초기화 1.99 s → 에이전트 첫 step 까지 감. 직접 확인: 지금 방식의 컨테이너에서 `su root -c …` 는 `Password: su: Authentication failure`, root 만 매핑한 컨테이너 (`APPTAINER_FAKEROOT=1`, uid_map `0 1100 1`) 에서도 `su: cannot set groups: Operation not permitted`.
- **선행 사례**: upstream — Gym `swe_agents/README.md:693` 이 기준 환경을 "enroot/apptainer … fakeroot" 로 적는다 (컨테이너 안 uid 0 이라 `su root -` 가 그냥 통과). upstream OpenHands 의 `LocalRuntime` 은 현재 사용자로 도는 것을 전제하고 `USER` 로 이름을 정한다. Nemotron 3 Ultra — 그 기준 환경에서 돈다. 프론티어 — 공개 안 됨. upstream 이슈는 온라인으로 찾지 않았다.
- **독립 검증**: 새 에이전트 (Opus · xhigh, 읽기 전용) 가 1단계에서 증상과 원자료만으로 같은 원인에 도달했고, 2단계 판정 **확인**. 반론 요지: ① 대조 실험이 멈춘 곳은 죽은 모델 포트가 아니라 내려간 Gym 모델 서버였다 — 모델 호출 단계는 미측정 ② 모델이 없으면 고친 뒤에도 클라이언트가 끝없이 재시도해 rc 124 로 끝난다 — GPU 없는 시험의 통과 기준은 rc 가 아니라 단계 표지 (`connect_to_runtime_time` · `initialize_runtime_time` · `GLOBAL STEP 0`) 여야 한다 ③ 대조 실험이 `student_dry2` 의 `nemo_gym_metrics.json` 을 덮어썼다 (그 디렉토리의 값은 대조 실험의 것이다) ④ 고친 쪽은 main1 에서만 봤다 ⑤ root 만 매핑하는 fakeroot 는 해법이 아니다.
- **고친 뒤에도 남는 것 (실측 11-24)**: 이 세션은 컨테이너에 바깥 `/proc` 를 넘긴다 (결정 75). 컨테이너 안의 PID 는 namespace 번호 (셸 22) 인데 `/proc/self` 는 바깥 번호 (1262013) 를 가리키고 `/proc/<자기 배경 작업 pid>` 는 없다. OpenHands 가 psutil 로 하는 일 — 컨테이너 안 메모리 감시 (`TmuxMemoryMonitor`) 와 Ctrl-C 가 안 먹는 명령의 강제 종료 (`_kill_pane_processes`) — 은 대상을 못 찾는다. `kill` 은 namespace 안에서만 풀리므로 컨테이너 밖 프로세스는 죽지 않는다. 메모리는 Gym 의 바깥 감시가 본다. 측정에서 "Kill failed" 와 멈춘 pane 을 센다.
- **대응 (결정 대기)**: `E2E_SANDBOX.md` §7.7. 후보 — ① Ray 환경에 `APPTAINERENV_USER` (코드 변경 없음, 채점 컨테이너에도 들어가므로 게이트 재확인) ② Gym 플러그인 · 패치로 에이전트 컨테이너에만 ③ 다중 uid fakeroot 로 컨테이너 안을 root 로 (미시험).
- **교훈**: 정답 패치 검증은 채점 컨테이너만 탄다 — 에이전트 컨테이너 경로는 GPU 를 잡기 전에 따로 돌려 봐야 드러난다. GPU 없는 시험의 "실패" 가 기대한 실패인지 단계 표지로 확인한다 (처음엔 "모델이 없어서" 로 읽었다).

## Apptainer 요청 사양 리허설 — 시험 도구 교착 · 의도하지 않은 이미지 내려받기 · 근거 없는 결론 셋 (2026-11-20, ✅ 정리 · 결론 철회)

- **증상**: (1) gpu06 `alpha-eval` 에서 `strace -f -Z` 로 Apptainer 실행을 통째로 추적하던 시험이 멈췄다. 내 시험 프로세스 6개 (strace 는 D 상태, FUSE 데몬과 컨테이너 프로세스는 ptrace 정지) 가 약 11분 남았고 `docker kill` 로 죽지 않았다. (2) 읽기 전용으로 의도한 상태 확인에서 `docker run ubuntu:24.04` 가 이미지를 내려받았다 (공용 서버 디스크 117 MB). (3) 보고에 근거 없는 결론을 셋 적었다 — "다중 uid 매핑은 CAP_SYS_ADMIN 이 있어야만 된다" · "커널 6.5 에서는 커널 overlayfs 를 쓴다" · "실제 이미지 실행이 막힌 syscall 을 시도하지 않는다".
- **원인**: (1) strace 가 tracee 의 메모리를 읽을 때 그 페이지가 FUSE 위의 파일이면 FUSE 데몬이 응답해야 한다. 그 데몬은 같은 strace 의 ptrace 요청 중이라 얼어 있고 SIGKILL 도 받지 못한다. (2) `docker run` 은 로컬에 없는 이미지를 받는다. (3) 앞의 둘은 대조 실험 없이 실패 메시지에서 원인을 단정했다. 셋째는 방법이 틀렸다 — seccomp 필터가 여럿이면 ERRNO 가 TRACE 보다 우선하므로 `strace --seccomp-bpf` 는 Docker 필터가 막은 호출에서 멈추지 않는다. 일부러 일으킨 거부가 기록되는지 보는 양성 대조가 없었다.
- **대응**: (1) `alpha-eval` 에 fusectl 을 잠시 마운트해 해당 연결 (dev 0:398 · 소유 uid 1100, 보이는 연결은 내 것 둘뿐) 을 abort 했다. 프로세스 종료를 확인하고 마운트를 풀었다. (2) 사용자에게 보고했고 이미지는 남겼다 (삭제는 승인 대상). (3) 독립 검증이 반박했다. `newuidmap` 은 objdump 로 빌드를 확인하고 file capability 로 바꿔 다중 uid 매핑을 실측으로 통과시켰다. syscall 조사 결론은 철회했다 — 실제 세션의 기능 수용 시험이 판정한다.
- **교훈**: FUSE 를 쓰는 실행을 `strace -f` 로 통째로 추적하지 않는다. 공용 호스트의 상태 확인에 `docker run` 을 쓰지 않는다 (`docker image inspect`, 또는 이미 있는 이미지를 지정). 거부 · 실패를 세는 도구는 양성 대조부터 한다. 실패 원인은 대조로 가른 뒤에 적는다 (seccomp 를 끈 대조 · capability 를 더한 대조가 실제 원인을 갈랐다).
- **잘못 보고한 것 (같은 날, Terminal 조사)**: 조사 에이전트의 보고를 옮기며 "`harbor_agent` 는 이전 턴 사고를 자르지 않는 설정을 요구하는데 alpha 는 그 설정을 쓰지 않는다" 고 보고했다. 틀렸다 — alpha 는 에이전트 궤적의 이전 턴 사고를 보존하고 (Pai 설계 규칙 2026-09-14, NTC 는 `--keep-history-think`), 레시피 규약의 `chat_template_kwargs: null` 은 템플릿의 자동 판정에 맡긴다는 뜻이다. Terminus-2 는 도구를 선언하지 않아 그 판정이 틀리는 예외일 뿐이다. 사용자 지적으로 원문 (템플릿 14~28행 · Pai `SFT_BENCHMARKS.md` "TB-2 추론 복원") 을 읽고 정정했다. 교훈: 조사 보고에서 **이 프로젝트의 설계 규칙에 관한 문장** 은 원문을 직접 확인한 뒤 옮긴다.
- **선행 사례**: upstream · 프론티어 · Ultra 설정에 해당 없음 (리허설 방법의 문제). seccomp 동작 우선순위는 seccomp(2), `--seccomp-bpf` 의 한계는 strace(1) 에 적혀 있다.
- **독립 검증**: Opus 5.5 · xhigh 2회 (1차 증거 부족 → 2차 확인). (3) 의 세 결론은 검증자의 반박으로 드러났다. 자료 `$NRL_ROOT/apptainer_test/rehearsal_20261120/review/`, 정리 [`E2E_SANDBOX.md`](E2E_SANDBOX.md) §4.

## τ³ retail 을 Claude 판정기로 재면 판정 대화의 약 5% 가 인프라 오류로 빠진다 — 하니스가 temperature 0 을 보내고 응답 전체를 JSON 으로 읽는다 (2026-11-20, 🔶 하니스 대응 보류 — 사용자 결정 71)

- **증상**: (1) 판정기를 `anthropic/claude-opus-5-5` 로 바꾸자 사전 검사 T3 가 400 `temperature is deprecated for this model` (Sonnet 5.5 도 같다). (2) `temperature` 를 비워 T3 를 통과시킨 뒤의 실제 측정 (11-20 retail 114 × 4, 결과 Pai `eval_sft/results/tw_w1_s114_fp32pc0` · `mopd1_s3_iter120_fp32pc0`) 에서 NL 판정이 붙은 대화 160 중 8 · 9 가 `infrastructure_error` — `reward_info.info` 가 `JSONDecodeError: Expecting value: line 1 column 1 (char 0)`. 하니스는 이 대화를 지표에서 뺀다 (`Excluding N infrastructure error simulation(s) from metrics`).
- **원인**: vendored tau2 의 NL-assertion 평가기 (`evaluator_nl_assertions.py`) 가 `DEFAULT_LLM_NL_ASSERTIONS_ARGS` 에 `temperature: 0.0` 을 항상 넣고, 판정 응답 전체를 `json.loads` 로 읽는다. Claude 5.5 계열은 temperature 를 거부하고, 계산 · 개수 세기가 필요한 기대 결과 ("총액 $8,276.23 을 말해야 한다" · "가능한 옵션이 10 개라고 말해야 한다") 에서는 JSON 앞에 풀이 문장을 먼저 쓴다. Sonnet 5.5 를 같은 프롬프트로 직접 부른 표본 (재시도 없음) 에서 2/40 · 5/60 이 같은 실패였고 `response_format: {"type": "json_object"}` 로도 그대로였다. 모델 문제가 아니라 하니스의 엄격한 파싱 문제다.
- **대응 (현재)**: `TAU2_LLM_NL_ASSERTIONS_EXTRA_ARGS='{"temperature":null}'` 로 temperature 만 뺀다 (하니스 코드는 그대로). 파싱 실패는 **그대로 둔다** — 하니스를 고치는 것 (응답에서 JSON 객체만 뽑아 읽기) 은 측정 방식 변경이라 사용자가 판단을 보류했다. 판정 모델은 Sonnet 5.5 (결정 71).
- **결과에 미치는 영향**: 11-20 retail 의 하니스 수치 (22.4 → 26.0) 는 실패한 대화를 빼고 계산한 값이고, 과제별 짝 비교 (+3.3 pt) 는 0 점으로 넣었다. 두 모델의 실패 수가 9 대 8 이라 차이에 주는 영향은 0.2 pt 이내. 실패가 특정 과제 (계산 · 개수 세기) 에 몰리므로 그 과제들의 판정이 체계적으로 빠진다.
- **잘못 보고한 것**: 측정 직후 "Claude 판정 실패 0 건 · 인프라 오류는 판정기와 무관" 이라고 보고했다 — 오류 로그에서 가장 많은 줄 (정답 행동 재생 경고) 만 보고 인프라 오류 대화 자체를 열어 보지 않았다. 판정된 대화 수도 435~437 이 아니라 150 이다. 사용자가 그 보고를 근거로 판정 모델을 고르려 할 때 다시 확인해 바로잡았다.
- **교훈**: (1) `harness_fail` · `infrastructure_error` 가 0 이 아니면 그 대화를 열어 원인을 확인한 뒤 보고한다 — 로그의 빈도 순 요약으로 단정하지 않는다. (2) 판정기 사전 검사가 쉬운 예제 하나로 통과해도 실제 판정에서 형식이 깨질 수 있다. 판정기를 바꾸면 실제 대화 표본으로 파싱 성공률을 먼저 잰다. (3) 사용자가 비교 · 선택에 쓸 수치는 말하기 전에 원자료에서 다시 센다.
- **선행 사례**: Pai `run_tau.sh` 주석 (2026-09-27) — Gemini 도 `response_format=json_object` 없이는 판정을 코드 펜스로 감싸 `json.loads` 가 실패해, 판정기별 추가 인자로 막았다. 같은 계열의 문제다.
- **독립 검증**: 하지 않음 — 원인이 오류 문구와 응답 원문으로 직접 확인된다 (실패한 응답의 머리가 풀이 문장, 꼬리가 올바른 JSON).

## agentic teacher 단계에서 이미 제공되는 환경 · 레시피를 조사하지 않고 자체 방식으로 진행해 약 8일을 썼다 (2026-11-11 ~ 11-19, 작업 방식의 실수 — 사용자 지적 2026-11-19)

- **무엇을 했나**: 결정 59 (teacher 다섯) 뒤 SWE 피벗 단독 teacher (11-12 ~ 14, 폐기) → terminal 피벗 단독 teacher 두 번 (문자열 채점 `p1` · `p2` 11-13 ~ 16, 논문 방식 `j1` 11-16 ~ 18) → 대화형 도구 사용을 LLM 시뮬레이션 E2E 로 (11-19: 과제 7,783 개 역추출 · 스모크 9 회) 순서로 진행했다. 넷 다 벤치를 올리지 못했거나 보상을 믿을 수 없다는 판정으로 끝났다.
- **그때 이미 있었던 것** (11-19 조사에서야 확인, [`FRONTIER.md`](FRONTIER.md) 11-19 세 행 · [`RL_DATA.md`](RL_DATA.md) §7):
  1. NVIDIA 는 대화형 도구 사용 · terminal 을 단독 E2E 가 아니라 **혼합 블렌드 안의 단일 스텝 PivotRL** 로 학습했다 (공개 RLVR 레시피 전부 `max_rollout_turns: 1`). Ultra §3.3.5 는 에이전틱 과제 대부분에 단일 턴 롤아웃을 썼고 E2E 의 추가 이득은 미해결이라고 적는다. E2E 는 SWE teacher 뿐이다.
  2. `conversational_tool_use_simulation` (LLM 고객 · 도구 · judge) 은 NVIDIA 에게 SFT · 피벗 **데이터 생성 도구** 였다. 이것을 학습 환경으로 쓴 프론티어는 없다.
  3. Gym 에 도구를 실제로 실행하고 코드로 채점하는 환경이 있었다 — `workplace_assistant` (HF train 1,255 · val 545, NeMo-RL 에 기존 레시피, NVIDIA 학습 사용, 단독 GRPO 결과 공개) · `tau2` agent · `toolsandbox`.
  4. Ultra 가 피벗으로 올렸다고 보고한 도메인은 TauBench **Telecom** (55.7 → 82.7) 인데 alpha 는 retail · airline 만 재고 "피벗은 τ³ 를 못 올린다" 고 결론 냈다 (10-10 결정 26 의 근거).
- **왜 놓쳤나**: (1) teacher 마다 "어떤 데이터가 로컬에 있나" 부터 보고 방식 (피벗 단독 · 자체 블렌드) 을 정했다 — 기준선이 그 영역을 **어떤 환경 · 어떤 배치 구성으로** 학습했는지를 레시피와 보고서에서 먼저 확인하지 않았다. (2) 프론티어 조사를 결정마다 좁은 질문 (보상식 · 필터 · lr) 으로만 했다. "이 능력을 다른 곳은 어떤 환경에서 학습하나" 를 묻지 않았다. (3) Gym 환경 116 개를 전수로 본 적이 없었고, 10-08 에 `workplace_assistant` 를 "단일 스텝 도구 호출" 로 잘못 분류한 것 (`RL_DATA.md` §5.8) 을 다시 확인하지 않았다. (4) 한 방식이 실패하면 그 방식의 변형 (필터 · 채점기 · 시뮬레이터 모델 교체) 으로 내려가 진단과 보완을 반복했다 — 진단은 매번 정확했지만 방향 자체를 점검하는 단계가 없었다. (5) 평가가 건너뛰는 도메인 (Telecom) 을 "측정 안 함" 이 아니라 결과가 없는 것으로 취급했다.
- **비용**: GPU 16장 기준 본 런 세 번 (`teacher_swe_pivot/p1` 120 step · `teacher_terminal_pivot/p2` 200 step 약 22 h · `teacher_terminal_pivot_judge/j1` 68 step 약 6 h) 과 프로파일링 · 재채점 · TB-2.1 전량 측정 네 번 · SWE-V 측정, 그리고 독립 검토 약 20 회. 남은 산출물: 블렌드 · 도구 · 게이트 (TJ1 · TS1) · 진단 기록 — terminal 피벗의 실패 기전 (반복 · 조기 완료 선언) 과 LLM 시뮬레이션 환경의 결함 목록은 이후 판단의 근거로 남는다.
- **대응**: 규칙으로 고정 — 공통 원칙 "판단 원칙" (제공되는 경로 먼저) · `.claude/rules/alpha.md` "새 환경 · 방식 설계 전". 실행형 환경 조사 결과와 후보는 `RL_DATA.md` §7, 결정 70 으로 `workplace_assistant` 부터 진행.
- **교훈**: (1) 새 학습 방식 · 환경 · 데이터 구성을 설계하기 전에 프레임워크 (Gym 환경 · NeMo-RL 레시피 · 공개 데이터셋) 와 기준선 (Ultra 보고서 · 블렌드 카드) 이 **이미 제공하는 것을 전수로** 표로 만든다. 제공되는 경로가 기본안이다. (2) 프론티어 조사의 첫 질문은 값이 아니라 "어떤 환경에서, 어떤 구성으로" 다. (3) 두 번 연속 같은 계열의 방식이 실패하면 변형을 더 만들기 전에 방향을 다시 조사한다. (4) 벤치가 건너뛰는 부분은 "미측정" 으로 적고 결론의 범위에서 뺀다. (5) 예전 문서의 분류는 그것에 의존해 결정하기 전에 코드로 다시 확인한다.
- **선행 사례 · 독립 검증**: 해당 없음 (작업 방식의 실수). 사실 관계는 11-19 조사 에이전트 셋 (로컬 Gym 전수 · NVIDIA upstream · 프론티어) 의 결과다.

## terminal 피벗 teacher (논문 방식, `teacher_terminal_pivot_judge/j1` 1 에폭) 가 완료를 일찍 선언한다 — 반복 감소로 보인 것은 일찍 끝나서 생긴 구성 효과 (2026-11-18, ✅ 독립 검증 확인 · 대응 결정 대기)

- **증상** (TB-2.1 89 × 8, 시작점 A = MOPD1 `hf_step_00120` job `tb21f40571b2` → B = `hf_step_00068` job `tb21e63329e4`): 전부 통과 21 → 17/703 · 부분 통과 27.5 → 27.7% · 타임아웃 31.7 → 15.0% · 반복 step 23.8 → 14.1%. 같은 과제끼리 비교하면 86 과제 중 79 에서 B 가 먼저 완료를 선언 (중앙 10 step 이름), 선언 전 서로 다른 명령 −5.2 개. "완료 선언 시도 69.1 → 86.1%" 는 따로 볼 증상이 아니다 — 타임아웃이 아닌 시도는 두 모델 모두 전부 선언한다 (479/479 · 596/596).
- **기전**: 블렌드의 완료 정답 행 (8.8%) 이 "완료를 선언하라" 는 양의 신호를 주고, 반대쪽 (조기 선언 억제) 신호는 약하다 — 결정 수준 순이점 +1,032 대 −228. A 의 조기 선언 출력 86% 는 통과 0 그룹에 있어 GRPO 신호가 없다. B 는 빈 commands + 완료 선언이라는 가장 싼 보상 경로를 배웠다 (commands 가 있는 완료 출력 T1 61.6 → 0.5%). 결과는 완료 선언 문턱의 **전역 하강** 이다 — 직접 측정 (`tools/measure_terminal_tc_shift.py`, 학습에 안 쓴 행 950 × A 16회 · B 8회, `$NRL_ROOT/p0_measure/term_pivot/tc_probe/result.json`) 의 완료 출력률: 선별 기준과 같은 완료 상태 39.5 → 96.7% · 이미 잘 선언하던 완료 상태 80.8 → 98.0% · 완료 1~2 턴 전 28.6 → 65.2% (+36.6 pt, 95% 29.5 ~ 43.5) · 완료 6 턴 이상 전 4.1 → 21.8% (+17.7 pt). 깊이가 아니라 "끝나 보이는 상태" 일수록 크다 (궤적 상대 위치 < 0.5 +4.7 pt · ≥ 0.7 +33.1 pt).
- **반복은 줄지 않았다**: TB 궤적에서 첫 선언 전 같은 step 번호 구간끼리 비교하면 연속 반복률이 50 step 까지 A · B 가 같다 (1~10 step .012/.016 · 11~20 .043/.050 · 21~30 .094/.091 · 31~50 .207/.198). 직접 측정의 막힌 상태 (A 궤적에서 반복이 시작되는 지점) 에서도 반복류 55.7 → 56.5%, 글자 그대로 반복은 11.8 → 14.8%. TB 의 반복 step 감소는 B 가 일찍 선언해 반복이 몰리는 후반 step 에 들어가지 않은 구성 효과다. 결정 68 의 블렌드 선별 (반복 · 재실행 정답 제거) 이 반복을 줄였다는 근거는 없다 — 11-17 의 "반복이 뚜렷이 줄었다" 보고를 바로잡는다.
- **늘어난 것**: 학습에 안 쓴 과제의 명령 행에서 완료를 선언하지 않은 출력의 정답 유사도 ≥ 0.7 비율이 완료 직전 8.8 → 25.7% · 완료와 먼 곳 4.2 → 8.0% (전체 출력 대비 5.2 → 7.9% · 3.5 → 5.7%). 다음 명령 맞히기는 학습 밖 과제로 일부 일반화됐으나 TB 통과율로는 이어지지 않았다.
- **대응**: 미정 (사용자 결정 대기). 넓힌 전체 블렌드는 완료 선언 양의 몫이 9.6 → 23.2% 라 같은 현상을 키운다.
- **교훈**: (1) 종료 방식이 둘뿐인 벤치 (완료 선언 · 타임아웃) 에서 타임아웃 · 반복 · 시도당 step 감소는 "일찍 끝냄" 하나로 함께 움직인다 — 행동 지표는 같은 step 구간끼리 비교한다. 1 에폭 행동 점검의 판정 기준 (반복 step 비율 +5 pt 이내) 은 이 고장을 PASS 시켰다. (2) 단일 스텝 피벗 보상에서 출력 종류별 신호는 양 · 음을 결정 수준에서 따로 센다 (같은 그룹의 대비를 양쪽에서 세면 두 배가 된다). (3) 학습 끝 시점의 행 단위 결과를 남기지 않으면 원인을 계산으로 가를 수 없다 — 마지막 step 들의 전체 결과 표를 남긴다.
- **선행 사례**: upstream Gym 이슈 · PR 에 완료 선언 쏠림 없음 (검색어 `task_complete terminus` · `terminus_judge`). 프론티어 대장 PivotRL 항목에 완료 선언 행 처리 기록 없음. Nemotron 3 Ultra 는 terminal 피벗을 혼합 블렌드 안에서 문자열 채점으로 쓰고 완료 행의 별도 처리는 공개 설정에 없다.
- **독립 검증** (Opus 5.5 · xhigh, 블라인드 2단계 + 측정 하네스 검토 3회 + 결과 판정): 1차 판정 증거 부족 (부분 반박) — 내 주장 "평균 < 0.5 선별이 아직 선언하지 않는 얕은 완료 행만 골랐다" 는 선언 압력의 약 30% 만 설명 (프로파일 계산, 직접 측정으로는 검증 안 됨), 선언 쪽 대 억제 쪽 계산이 같은 대비를 두 번 셌다. 직접 측정 뒤 고친 주장 "완료 정답 행의 양의 신호가 완료 선언 문턱을 전역적으로 낮췄다, 억제 신호는 약하다" 는 **확인**. 측정의 유효성 조건 V4 (막힌 상태에서 B 의 반복이 줄어야 한다) 는 FAIL 로 기록 — 하네스가 둔해서가 아니라 전제가 틀렸음을 TB 원자료가 보여 줌 (위 step 구간 표). "막히면 포기하고 선언" 은 불성립 (S − S0 완료 차 +2.8 pt, TB 반복 직후 선언 0.3 → 0.8%). 검증자가 2단계에서 낸 "반복 · 재실행 감소가 단축의 1/3" 귀속은 철회.

## terminal 피벗 teacher 가 TB-2.1 에서 시작점보다 나쁘다 — 피벗 보상은 0.30 → 0.64 인데 타임아웃 31.7 → 78.5%, 같은 명령을 되풀이하는 고리 (2026-11-16, 🔶 독립 검증: 원인 귀속 반박 · 기전은 지지되나 반사실 실험 전 미확정)

- **증상** (`study/benchmark_results.md` §0.7; 궤적 전수 712 + 712, 시작점 job `tb21f40571b2` · step 200 job `tb2124826e42`): 직전과 같은 keystrokes 를 반복한 step 23.8 → 54.9%, 10회 이상 연속 반복 시도 127 → 417, 모델이 요청한 대기 합 39.5 → 122.3 h (반복 step 에서 8.4 → 74.7 h), 완료 선언을 한 시도 69.1 → 19.8%, step 당 사고 1,591 → 507 자. 끝난 시도의 부분 통과는 32.5 → 36.6% 로 같거나 높다. 늘어난 타임아웃 333 건 중 249 건 (75%) 이 반복 고리 주도 (검증자 집계). 서빙 지연 아님 (호출당 6.3 → 4.2 s).
- **처음 주장한 원인 (반박됨)**: "통과율 필터 (8회 중 1~7회) + 임계 0.7 로 고른 블렌드가 반복 · 대기 행을 농축했다".
- **독립 검증 (Opus 5.5 · xhigh, 블라인드 2단계, 2026-11-16)**: 1단계에서 진단 없이 같은 기전 (반복 고리 · 보상 구조) 을 찾음. 2단계 판정 **반박 (원인 귀속)** — GRPO 는 보상 분산 0 인 행에 기울기가 없어 31,111 행 전부로 학습해도 기울기가 실리는 행은 같다. 완료 선언이 아닌 행 중 "빈 대기 + 직전 반복" 비율: 원본 7.5% · 기울기 행 임계 0.9 **31.1%** · 0.8 23.1% · 0.7 17.3% · 0.6 13.0% · 블렌드 17.1% — 공개 설정 0.9 였다면 더 몰렸다. 이점 기준 들림 (양의 몫 ÷ 음의 몫, 임계 0.7): 빈 대기 11배 · 직전 반복 2.7배 · 완료 선언 1.9배 · 그 밖 0.9배. 완료 선언 상한 15% 는 기울기 몫을 반복 · 대기로 조금 옮겼다 (유일한 블렌드 고유 효과). 기전 사슬은 관측으로 지지되나 반사실 실험이 없어 **확정 아님**.
- **수정한 원인 문장**: "다음 행동 문자열 일치" 단일 스텝 보상에서 기울기가 실리는 행은 어떤 임계에서도 빈 대기와 직전 반복에 몰리고 그 출력이 강화됐다. 모델은 "관측이 그대로면 기다리거나 반복한다" 는 단서를 배웠고, 자기 실패 궤적에서는 같은 관측이 그 단서가 되어 고리가 스스로 이어진다.
- **근거 (학습 분포, 버퍼 2,752 샘플 매칭)**: 정답이 반복인 행에서 반복 출력 A 29~35% → B 95%; 정답이 그 밖인 행의 오탐 반복은 2.5~3.5 → 4.5% 로 작지만 "관측이 직전과 같은" 상태에 몰린다 (반복 8.1 → 26.0% · 빈 대기 2.4 → 13.5%, n=96). 벤치: 관측이 같을 때 빈 대기로 고리 시작 A 5.4% → B 48.3%, 이미 반복 중일 때 지속률 81 → 96%, 첫 20 step 반복률 2.5 → 17.3% (89 과제 중 83). 블렌드에서 흔한 정답 `''` 417 · `C-c` 85 · `C-c\n` 58.
- **별개 경로 — 사고 압축**: A 의 블렌드 롤아웃에서 사고가 길수록 보상이 낮다 (500 자 미만 0.388 → 4,000 자 이상 0.204), GRPO 는 사고 토큰에도 같은 이점을 건다. 같은 사고 길이에서도 고리 탈출률은 B 가 낮아 (500~1,000 자 4.1 → 1.5%) 이것만으로는 설명되지 않는다.
- **진단서 정정**: duration 모방을 배제한 근거가 틀렸다 — 정답 duration 평균 1.94 s 는 원본 값이고 블렌드는 3.80 s. 다만 같은 행 안의 보상-duration 차이는 0 이라 독립 원인은 아니다.
- **설명되지 않는 것**: 벤치의 JSON 무효 step 1.5 → 8.0 개/시도 (학습 분포 파싱 성공률은 98%).
- **선행 사례**: PivotRL (arXiv 2603.21383 A.2) 의 terminal 은 분산 > 0 ∧ 평균 < λ 필터 + **명령 중복 제거** + 스키마 · 유사도 · **"명령과 즉각 효과" 를 보는 등가 LLM judge**, 교사 Qwen3-Coder-480B · Kimi-K2 — 절제 실험이 없어 무엇이 열쇠인지는 모른다. 블렌드에 정답 문자열 중복 제거를 하면 4,928 행 (빈 대기 417 → 1), 반복+대기 10.5%. SWE 피벗 (§0.6) 과 같은 뿌리인지는 판단 불가 — SWE 쪽은 고리 흔적이 없고 (LimitsExceeded 127 → 94) 공통점은 "표면 일치 보상 · 결과 신호 없음" 수준. upstream: Ultra 는 terminal teacher 를 PivotRL + 재프로파일링으로 만들었고 수치 공개 안 됨.
- **확정에 필요한 것**: step 100 반출본의 고리율 (측정 중, 시작점과 step 200 사이여야 함) · 벤치 고리 상태를 A · B 에 똑같이 주는 반사실 실험 (GPU).

## terminal 피벗 `teacher_terminal_pivot/p1` 의 step 이 간헐적으로 30~60분 걸린다 — `</think>` 를 닫지 않은 응답을 Gym simple_agent 가 상한 없이 다시 부름 (2026-11-14, ✅ 독립 검증 확인 · `52309340b` 로 수정, `p2` 처음부터 재시작)

- **증상**: step 3 1,884 s · step 10 3,799 s (나머지 322~441 s). 느린 배치는 1,023/1,024 가 약 2분에 끝나고 마지막 1개가 43 · 66분 뒤에 끝났다. 드라이버는 "Buffer empty or not enough groups to form a full step, waiting..." 반복. `train/timing/rollout/await_results` 2,438 s (step 3) · 1,842 s (step 5, 버퍼 여유로 학습은 안 섬). 학습 시간 · 생성 KL 0.0009 · 보상은 정상. 런 2026-11-14 17:30 기동, commit `909e3ea05`, 학습 main1 · 롤아웃 sub1.
- **원인 (레시피 누락)**: `teacher_terminal_pivot_alpha.yaml` 이 도구 teacher 레시피를 상속하면서 simple_agent 의 `max_steps: 1` 가드 (10-20 항목, `96c83b052`) 를 넣지 않았다. 도구 teacher 와 SWE 피벗은 `tool_simulation_agent` 라 드러나지 않았고, terminal 은 `simple_agent` 를 쓴다.
- **기전**: 프롬프트가 `<think>\n` 으로 끝나 파서가 사고 상태로 시작 → 모델이 `</think>` 없이 JSON 을 쓰면 응답 전체가 사고로 분류돼 메시지가 없음 → `simple_agent/app.py:171` 종료 조건 불성립 → 재호출, `app.py:228` 의 상한은 `max_steps` 가 있을 때만. `ckpt/step_10/replay_buffer.pt` 3,072 샘플 중 2턴 이상 38 (1.24%), 턴 수 2 × 30 · 3 × 2 · 4 × 2 · 6 · 18 · 56 · 119; 마지막이 아닌 턴 235 개에 `</think>` 0. 정지 step 의 `turns_per_sample/max` 133 (step 3) · 150 (step 5) · 273 (step 10), 그 밖은 32 이하. 재호출마다 이전 턴의 프롬프트 토큰 ID 와 R3 라우팅 기록 (토큰당 base64 512 B) 이 요청에 누적돼 턴 간격이 4.5 → 27 초로 늘어난다 (회귀 R² 0.85~0.89 · sub1 메모리 진폭으로 추정, 요청 크기 직접 측정은 안 함). step 전체가 서는 것은 10-13 항목과 같은 버퍼 규칙 (그 step 용 64 그룹 전부 · 이월 없음).
- **학습 영향**: 정지 샘플이 학습 배치 생성 토큰의 2.5% (step 3 · 5) · 4.5% (step 10) 를 차지했다. 버퍼의 다중 턴 샘플 38 개는 전부 보상 0 (advantage 음수 37). 정지 샘플 3개의 실제 보상은 덤프가 없어 모른다.
- **프로파일링 영향 (작음)**: 학습 전 프로파일링도 같은 경로 — 248,888 롤아웃 중 다중 호출 2,637 (1.06%), 임계 0.7 통과율 16.3% (단일 호출 10.4%). 다중 호출을 실패로 치면 선별 행 7,703 → 7,722 (37 이탈 · 56 진입). 블렌드 재생성 불필요.
- **선행 사례**: 이 문서 10-13 · 10-14 (낙오 궤적 정체, 결정 31 `rollout_overprovision`) · 10-20 2차 위험 (simple_agent 재호출 → `max_steps 1`). upstream: `gh search issues` NVIDIA-NeMo/RL "replay buffer stall" 0건 · NVIDIA-NeMo/Gym "simple_agent max_steps" 는 무관한 #5139 뿐. Gym 의 `terminus_judge_simple.yaml:41` 은 `max_steps: 1` 인데 공개 데이터가 가리키는 `terminus_judge_string_only.yaml` 에는 없다. 프론티어: MiMo-V2.6 은 롤아웃 긴 꼬리를 부분 롤아웃으로 다룬다 (`FRONTIER.md`). Ultra 공개 레시피에는 terminal 행이 없다.
- **독립 검증 (Opus 5.5 · xhigh, 블라인드 2단계, 2026-11-14)**: 1단계에서 사고 원장 없이 재호출 기전 · 버퍼 정지 · 요청 누적을 원자료로 찾음. 2단계 판정 **확인 (수정안은 일부 반박)** — `max_steps: 1` 은 `env.nemo_gym.<agent>.responses_api_agents.simple_agent` 경로로 닿고 (같은 경로의 `teacher_general/s1` 640 step · `teacher_codemath_s3/s5` 66 step 에서 턴 수 전부 1) 그것만으로 충분. 우리가 함께 제안한 `rollout_overprovision: 4` 는 반박 — 이 런은 목표를 최대 나이에서 띄워 남는 4 그룹이 이월 직후 나이 초과로 버려지고 (생성 5.9% 낭비), 매 step 가장 늦은 4 그룹이 학습에서 빠진다. 진단서 정정: 정지를 가르는 지표는 `gen_tokens_per_sample/max` 가 아니라 `turns_per_sample/max`. 재개가 깨지는 경로는 못 찾음. 끊긴 샘플은 `MODEL_OUTPUT_INVALID` 보상 0 · `empty_final_answer_rate` 약 1.2% 가 될 것.
- **남는 문제**: 다중 턴 Gym 환경에서 R3 라우팅 기록과 토큰 ID 가 턴마다 다시 전송돼 요청이 커진다 — SWE E2E 에서 다시 나타난다. 10-13 의 "39초 주기 4초 버스트" 도 같은 기전일 수 있다 (미검증).
- **교훈**: `simple_agent` 를 쓰는 Gym 레시피는 agent 마다 `max_steps: 1` 을 넣는다. 새 레시피는 가장 오래된 부모가 아니라 가장 최근 레시피의 가드 목록과 대조한다. 첫 step 게이트에 `turns_per_sample/max` 를 넣는다.

## sub1 에서 돌린 에이전틱 벤치 (SWE-V · TB-2.1) 가 전부 BadRequestError — 컨테이너 :8199 를 main1 의 묵은 역터널이 잡고 있었다 (2026-11-11, ✅ main1 로 옮겨 재측정)

벤치 하니스 사고라 서사는 Pai `examples/alpha/docs/KNOWN_ISSUES.md` 2026-11-11 항목이 정본이다 (두 노드 운영 절차는 Pai `SFT_BENCHMARKS.md` §2.5 "두 노드로 나눠 돌리기").
요지: 게이트 A2 는 응답만 보고 어느 fleet 인지 보지 않는다 · 무효 결과는 `results/<TAG>/` 밖으로 (`summarize.py` 가 `rglob`) · W&B 의 지운 run id 는 재사용 불가 (`-r2` 로 재기록).

## LCB 측정이 Gym 서버 기동에서 실패 — 같은 venv 를 쓰는 agent 둘이 pip 시드 갱신을 동시에 해 충돌, 실행기는 실패를 DONE 으로 기록 (2026-11-11, ✅ 재시도로 통과 · 실행기 보완 대기)

- **증상**: `runs/eval_lcb.sh` (MOPD 학생 `lcb_mopd1_s3_120`) 가 05:37:52 `servers failed`. `env_start.log`: `(math_with_judge_simple_agent) error: Failed to install seed packages into virtual environment … Cannot uninstall package; RECORD file not found at: .venv/lib/python3.13/site-packages/pip-26.2.2.dist-info/RECORD` → `Process math_with_judge_simple_agent finished unexpectedly`. 그런데 실행기 로그는 `summary:` 빈 줄 뒤 `DONE` 으로 끝났다.
- **원인 (자명한 환경 오류라 진단 절차 제외)**: 측정용 Gym (`/home/work/vidsearch/tools/Gym`) 에서 `code_gen_simple_agent` · `math_with_judge_simple_agent` 는 같은 `responses_api_agents/simple_agent/.venv` 를 쓴다. 기동 때 둘이 동시에 "venv 생성 + 시드 설치" 를 돌렸고, 시드 pip 가 26.2.2 → 26.3 으로 바뀌는 중이라 한쪽이 지워진 26.2.2 를 지우려다 실패했다 (그 venv 의 `bin` · `pyvenv.cfg` 수정 시각 05:37, 지금 pip-26.3). 시드가 최신이 된 뒤 같은 명령 재시도 (05:39) 는 5/5 서버 기동.
- **대응**: 재시도. 실패 산출물은 `p0_measure/lcb_mopd1_s3_120.failed_0537` 로 보존. 남은 보완 (승인 대상): `eval_lcb.sh` 가 `servers failed` · 빈 summary 를 ABORT 로 처리하게 · 측정용 Gym 기동에 `UV_OFFLINE=1` (시드가 바뀌지 않게).
- **교훈**: 실행기의 `DONE` 만 보고 완료로 판정하지 않는다 — `summary` 와 결과 파일 (`lcb_summary.json`) 존재를 확인한다.

## MOPD `mopd1/s2` 의 natural_termination_rate 가 0.73 에서 움직이지 않는다 — Code·Math 학생 답 75% 가 32K 에서 잘리고, OPD 에는 끝맺기를 가르치는 신호가 없다 (2026-11-10, ✅ 독립 검증 확인 · 결함 아님 · 대응 결정 대기)

- **증상**: step 1~39 natural_termination_rate 0.704~0.772 (= 1 − truncation_rate, `rollout_manager.py:643`). 잘린 행의 83~88% 가 Code·Math 슬롯 — Code·Math 잘림 76.5% → 74.4% (기울기 +0.00015 ± 0.00068/step), 생성 길이 28.0K → 27.1K (+7 ± 16 tok/step).
  같은 기간 teacher−학생 차이는 네 teacher 모두 유의하게 줄었다 (step 당 Code·Math +0.0027 · STEM +0.0020 · General +0.0013 · 도구 +0.0011, ±0.0002). gen KL 0.0018 → 0.0016 · is_oob 5e-5 · 마스킹 0 — 불안정 없음.
- **기전 (독립 검증 확인)**: OPD 이점은 토큰별 즉시값 log π_T − log π_S 이고 미래 합 · 결과 보상 · 길이 항이 없다 (`advantage_estimator.py:611`, 보상은 skip_verification 으로 0). 그래서 끝맺기 신호가 어디에도 없다.
  ① 잘린 행 (75%) 은 `</think>` 를 한 번도 뽑지 않는다 (포함 0.2~0.4%) — 표본이 없다.
  ② 끝맺은 행에서 학생의 `</think>` 이점은 강한 음수다 (중앙값 −2.55 (step 1~5) → −1.40 (step 35~39), 행 평균의 7~9배; 수학은 생각이 짧을수록 더 반대 — 1K 미만 −3.1, 8K 이상 −0.4) — teacher 는 "여기서 끝내지 말라 (더 검증하라)" 고 민다. STEM · 도구 teacher 는 같은 위치에서 약 0 (위치 정렬 문제 아님).
  ③ 간접 신호는 학습된다 — "Wait/Alternatively" 차이 −0.70 → −0.14, 빈도 1.90 → 1.32 /1K 토큰 — 그러나 길이로 이어지지 않는다.
  반복 붕괴 아님 (32-gram 반복 0.00). 문항 난이도가 잘림을 정한다: teacher 계열 길이 5K 미만 문항 학생 잘림 2% · 15~20K 79% · 20~25K 89% (상관 0.58), 풀의 75% 가 teacher 도 15K 이상 쓰는 문항.
  같은 98문항에서 teacher (s2r 228) 자신은 평균 18.2K · 잘림 2%, 학생은 28.4K · 77.6%.
- **배제**: teacher 가 길다 (teacher 자신 잘림 2~4%) · 풀 불일치 (teacher 가 학습한 code_all · math_all) · 생성 상한 차이 (teacher 도 32K) · 시퀀스 평균 손실 (끝맺은 행이 짧아 오히려 `</think>` 가중이 5.85배 — 음의 압력을 키우는 쪽, 잘림 변화로는 안 드러남).
- **예측**: step 60 에 Code·Math 잘림 0.74 ± 0.014 · 길이 약 27.5K. 32K 벤치에서 teacher 가 15K 이상 쓰는 문항은 학생 79~92% 잘림 → Code·Math 전이는 쉬운 문항에 한정 (추정).
- **선행 사례**: 같은 SFT 에서 시작한 Code·Math RL (`teacher_codemath2/s1`, 결과 보상) 도 잘림이 step 30 까지 0.72~0.74 → step 60 0.49 → step 110 0.16 (`RL_PLAN.md:64`) — 동인은 "잘림 = 0 점" 결과 보상.
  Nemotron-Cascade 2 (30B-A3B, NeMo-RL) 는 MOPD 뒤에 RLHF 25 · LC 30 · Code 22 step 을 둔다. MiMo-V2-Flash 는 MOPD 손실에 +α·Â_ORM (α 공개 안 됨). Ultra MOPD 는 ORM 가중 0, teacher 와 SFT 가 다르면 경량 SFT warmup. MiMo-V2.6 MOPD2 는 Teacher-Prefix · SFT-Prefix OPD (`FRONTIER.md`).
- **독립 검증**: Opus xhigh 블라인드 2단계 — 1단계 (증상만) 에서 "결함 없음, 끝맺기 신호가 없는 구조적 정체" 를 독립 도출, 2단계 **진단서 전체 확인 · 기전 주장 반박** (진단서는 "끝맺은 25% 행에서 끝내는 위치가 학습되나 몫이 작다" 고 했으나 실측 부호가 반대 — 끝맺지 말라는 신호; 시퀀스 평균 가중 논거도 방향 반대; code · math 라운드 시작점을 s2 175 로 잘못 씀 — 실제 s2r 228 재개).
- **교훈**: MOPD 의 teacher−학생 차이 감소는 길이·종료 행동을 보장하지 않는다. 학생이 teacher 보다 길게 쓰는 영역은 natural_termination_rate 와 슬롯별 잘림을 따로 본다.

## Gym 런의 `train/gen_tokens_per_sample/max` 가 생성 상한 32,768 을 넘는다 (최대 57,645) — 한 샘플에 생성 턴이 여러 개라서 (2026-11-10 관찰, 결함 아님 · 일부 기전 미확인)

- **증상**: `mopd1/s2` step 1~6 `gen_tokens_per_sample/max` 57,645 · 51,690 · 32,768 · 32,768 · 41,916 · 32,768. `max_new_tokens: 32768`.
- **확인한 사실**: `train/max_gen_tokens_per_turn/max` 는 매 step 정확히 32,768 이다. 덤프 (s2 step 1~2, 2,048 행) 에서 생성 구간 하나가 32,768 을 넘는 행은 0개다.
  32K 를 넘는 행은 4개이고 모두 생성 구간이 여러 개다. 샘플 전체의 상한은 `max_total_sequence_length` 65,536 이다.
- **여러 턴이 생기는 경로** (Gym `responses_api_agents/simple_agent/app.py:167-172` — 루프는 "도구 호출 없음 + assistant 메시지 있음" 이거나 잘림 (`incomplete_details`) 일 때만 끝난다):
  ① 실제 도구 사용 — `ns_tools` 60행 중 8행, 구간 사이에 `<tool_response>` 가 있다 (정상).
  ② `<think>` 를 닫지 않은 턴 — 출력 전체가 reasoning 이고 메시지가 없어 루프가 모델을 다시 부른다. 환경 응답 없이 assistant 턴이 이어진다. reasoning_gym 100행 중 4행 · equivalence_llm_judge 128행 중 1행 (앞 턴에 `</think>` 없음, 덤프 디코드로 확인).
  ③ 도구 없는 mcqa 1행 — `</think>` 뒤에 `<tool_call>` 을 내고 도구 응답 없이 assistant 턴이 5번 이어졌다. 도구 응답이 왜 빠졌는지는 미확인.
  ②·③ 합계 6/2,048 행 (0.3%).
- **판단**: 턴당 상한은 지켜진다. 같은 Gym agent 를 teacher RL 에서도 썼다. 시퀀스 평균 손실 (결정 57) 이라 긴 행이 가중을 더 받지도 않는다. 조치 없음. 비율이 커지면 (② 는 학생이 `<think>` 를 닫지 못하는 퇴행 신호) 다시 본다.
- **판별 방법**: `max_gen_tokens_per_turn/max` 가 32,768 을 넘지 않으면 이 경우다. 덤프에서 `token_loss_mask` 구간과 구간 사이 토큰을 디코드해 `<tool_response>` 유무를 본다.

## MOPD 의 grad_norm 이 5~7 로 GRPO 런(0.03~0.22)의 30~200배다 — 결함이 아니라 OPD 목적 함수의 결과 (2026-11-09 관찰, ✅ 독립 검증 확인 · 조치 없음)

- **증상**: `mopd1/s1` step 1·2 grad_norm 6.61 · 6.67, ms1b 6.78 · 4.91 · 5.52. GRPO teacher 런 중앙값 0.042 (s2r) ~ 0.18 (도구). `clip_grad: 1.0` 이라 MOPD 는 매 step 클립된다.
- **기전 (독립 검증 확인)**: OPD 이점 A = clip(logπ_T − logπ_S, ±5) 는 모든 생성 토큰에 0 이 아니고 (100%), 학생 logprob 과 상관한다 (corr(A, log p) 0.39~0.48, 기울기 0.20~0.27 — teacher 분포 ≈ 학생 분포^1.2).
  그래서 모든 토큰에 공통인 "분포를 뾰족하게" 방향이 생겨 토큰 평균으로도 줄지 않는다 (신호 지배). GRPO 는 이점 0 토큰이 52~66%, corr ≈ 0, 노름이 1/√N 잡음으로 정해진다 (6개 런 norm×√N ≈ 100~190 일정, 지수 −0.44).
  판별: 프롬프트 64 → 1,024 (토큰 0.73M → 12.4M, 17배) 에도 노름이 그대로 — 토큰 평균 + 신호 지배 조합만 맞는다 (합 정규화 결함이면 4~17배, 잡음 지배면 0.24배). train/loss = −mean(clip A) 확인 (`loss_functions.py:763-767`). ms1b 노름 비 1 : 0.72 : 0.81 = 실제 teacher 토큰 비율 비 1 : 0.71 : 0.82.
- **클립의 영향**: 없음 (추정 포함). Muon 은 모멘텀을 Newton–Schulz 로 정규화하고 (‖X‖_F + 1e-7), Adam 은 m̂/√v̂ 라 일정한 클립 계수에 불변. s1 의 step 간 노름 변동 6.606~6.672 → 모멘텀 가중 왜곡 ≤ 1%. eps 영향은 4~5자리 아래 (추정). 부작용: grad_norm 이 spike 감지 지표 구실을 못 한다.
- **선행 사례**: Nemotron 3 Ultra MOPD 레시피도 같은 손실 설정 (`examples/nemo_gym/nemotron-3-ultra/mopd.yaml:148` `token_level_loss: true`, `:315` max_grad_norm 1.0, Adam 2e-6). Ultra · Cascade 2 의 grad norm 값은 공개 안 됨. upstream nightly MOPD 는 학생 = teacher 라 비교 불가.
- **독립 검증**: Opus xhigh 블라인드 2단계 — 1단계 (증상만) 에서 "결함 없음, 목적 함수 결과" 를 독립 도출, 2단계 **확인**. 반론 요지: 진단서의 "역 KL 이라 방향이 일관" 은 공통 성분 (corr(A, log p)) 없이는 입증이 안 된다 → 위 수치로 대체 · ms1b 실제 teacher 토큰 비율 58% → 3 step 합 68.9% (82 / 58 / 67%) 로 정정.
- **부수 발견 (확인)**: token_level_loss 의 정의 (Σ 토큰 ÷ 전역 토큰 수) 때문에 teacher 별 기울기 비중이 프롬프트 비중과 다르다 — s1 step 1~3: Code·Math 63~67% · STEM 23~28% · General 9~10% · 도구 0.3~0.4% (프롬프트 30 / 30 / 30 / 10%). 결정 대기 (STATUS).
- **교훈**: MOPD 에서는 grad_norm 크기로 이상을 판단하지 않는다. 볼 지표는 teacher−학생 차이의 감소, approx_entropy 급락, is_oob.

## MOPD 스모크 `ms1b` 가 정상 완료 뒤 rc=1 — 종료 GC 의 `TeacherWorkerGroup.__del__` 가 내려간 Ray 에 다시 접속해 CoreWorker CHECK (2026-11-09 MS1, ✅ 원인 확인 · ✅ 수정 `34ed1357b` — 실제 런 `mopd1/s3` (teacher 4) 2026-11-11 05:27 rc 0, 완료 뒤 Ray 재접속 0 · CHECK 0)

- **증상**: `mopd1/ms1b` (3 step) 가 "Async GRPO training complete!" 를 찍은 뒤 `Connecting to existing Ray cluster` 두 쌍, 이어서 `core_worker_process.cc:89 … Check failed: !core_worker_process` (`results/alpha/mopd1/ms1b.log` 15733-15760, 17:41:54) → `launch.sh` rc=1. C 스택 `_Py_Finalize → gc_collect_main → slot_tp_finalize` (파이썬 `__del__`). 1회 관측.
- **기전 (독립 검증 확인)**: ① `async_grpo_train` 의 종료 절 (`grpo.py:5775-5823`) 은 collector · env · vLLM · 학습 워커만 내리고 teacher 워커 그룹 4개는 내리지 않는다 (upstream main 도 같다). 다른 그룹은 명시 shutdown 뒤 `_workers=[]` (`worker_groups.py:1118-1119`) 라 `__del__` 가 Ray 를 부르지 않는다.
  ② Ray atexit 의 `ray.shutdown` 이 먼저 돌고, 그 뒤 종료 GC 가 teacher 의 `__del__` (`teacher_worker_group.py:315-318`, 가드 없음) → `shutdown()` → `worker.shutdown.remote()` 를 부른다. 액터 메서드 호출은 `@wrap_auto_init` 이라 `RAY_ADDRESS` 로 `ray.init()` 이 다시 돈다 (첫 접속).
  ③ 첫 init 은 CoreWorker 를 만든 뒤 listener thread 시작에서 `PythonFinalizationError` 로 실패해 `is_initialized()` 가 False 로 남는다 (Python 3.13.14 CPU 재현). ④ 두 번째 teacher 의 `__del__` 가 다시 init → CoreWorker 를 또 만들려다 CHECK → `_Exit(1)`.
  가드 없는 finalizer 가 2개 이상이면 접속은 정확히 2회, 1개면 크래시 없이 rc 0 이다. teacher 객체가 `main()` 반환 때 해제되지 않고 종료 GC 까지 남는 참조 경로는 찾지 못했다 (객체 사이 순환 없음).
- **배제**: vLLM 동기화기 shutdown 은 `pass` (collective) · `RayVirtualCluster`·GPU monitor 는 `ray.is_initialized()` 가드 · Logger `stop`·`flush` 에 Ray 호출 없음 · 스모크 override (저장 끔·덤프 끔) 는 종료 경로에 finalizer 를 더하지 않음.
  teacher 없는 async 런 16건은 "complete" 뒤 재접속 0회 (rc 0 다섯 건: main2r8 · lr3e6 · s1r5 · codemath2 s1 · code2 s1, 같은 venv-driver · Ray 2.56.1).
- **영향**: 체크포인트 손실 없음 — 마지막 step 은 `is_last_step` 으로 저장되고 (`grpo.py:5489-5492`) 종료 절 첫 줄 `checkpointer.shutdown()` 이 마무리를 기다린다 (`checkpoint.py:383`, `async_save: false`). 잃을 수 있는 것은 finalizer 안 print · TB writer 의 flush 안 된 꼬리. 실제 부작용은 rc=1 — rc 로 판정하는 게이트·후속 자동화가 정상 종료를 실패로 오판한다.
- **선행 사례**: upstream `89f5cdbdd` (#3148) "skip RayVirtualCluster.shutdown when Ray already torn down" — 같은 CHECK, 같은 기전 (주석: `__del__` during `_Py_Finalize` after Ray's atexit teardown), 클러스터에만 적용. upstream 이슈 검색 ("core_worker_process", "teacher shutdown") 없음. 프론티어 모델: 해당 없음 (프레임워크 종료 경로). Nemotron 3 Ultra: 같은 upstream 코드로 MOPD 를 돌리지만 이 종료 문제를 다룬 공개 기록 못 찾음.
- **독립 검증**: Opus xhigh 블라인드 2단계 — 1단계 (증상만) 에서 같은 원인을 독립 도출, 2단계 판정 **확인**. 반론 요지: 진단서의 "접속 = Ray API 호출 수" 예측은 틀림 (위 ③) · `_workers=[]` 줄 번호 정정 · code2 s1 의 경고 1줄은 NemoGym 이 아니라 vLLM 그룹 "Get timed out" · 수정 (a) 명시 shutdown 만으로는 부족 (teacher 액터가 죽어 있으면 `ActorDiedError` 가 `worker_groups.py:1087` 의 except 를 빠져나가 `_workers` 가 남는다; sync 경로 미포함) → (b) `ray.is_initialized()` 가드가 필수 · mock 단위 테스트와 "재접속 0 · rc 0" 스모크는 고장 난 채 PASS 할 수 있다 (패치 이름공간 오류 · teacher 1개 · 생존 경로 미확인) → 음성 대조 필수.
- **대응**: 사용자 승인 (2026-11-09) 으로 `TeacherWorkerGroup.shutdown` 에 `ray.is_initialized()` 가드 (`34ed1357b`, 단위 테스트 수정 전 FAIL → 7/7 PASS). CPU 로컬 Ray 재현은 미성립 (최소 스크립트에서 `torch` import 만으로 종료 시 순환 객체 finalizer 가 돌지 않음). 실제 런 확인: `mopd1/s3` 120 step 완료 rc 0, "complete" 뒤 재접속 0 · CHECK 0 — 다만 teacher 객체가 종료 GC 까지 살아남는 경로가 이번 런에서 생겼는지는 로그로 확인할 수 없다.

## 기동이 48초 만에 rc=2 — `uv run --locked` 가 GitHub 릴리스 휠 메타데이터를 확인하다 504 (2026-11-09 MS1, ✅ `EXTRA_ENV="UV_OFFLINE=1"` 로 우회)

- **증상**: `runs/launch.sh mopd1 ms1` 이 17:10:31 기동, 17:11:19 rc=2. 드라이버 로그 4줄: `Failed to generate package metadata for flash-attn==2.8.1+cu13torch2.10cxx11abitrue @ https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/...linux_aarch64.whl` · `HTTP status server error (504 Gateway Timeout)`. GPU 는 잡지 않았다.
- **원인 (자명한 외부 오류라 진단 절차 제외)**: 실행기는 매 기동마다 `uv run --locked` 를 부른다 (`runs/launch.sh:53`). 잠금 파일(`uv.lock`, 10-06 이후 변경 없음)에 aarch64 직접 URL 휠이 있어 uv 가 그 메타데이터를 다시 확인하는데,
  그 시각 `github.com/.../releases/download/...` 가 0.03초 만에 504 를 돌려줬다 (github.com · raw.githubusercontent.com 은 200).
- **대응**: 같은 명령을 `UV_OFFLINE=1` 로 돌리면 캐시만으로 통과한다 (GPU 없이 `uv run --locked python -c ...` 로 확인). 실행기의 `EXTRA_ENV="UV_OFFLINE=1"` 은 uv 환경변수로 그대로 들어간다 — 학습 동작은 바뀌지 않는다. `ms1b` 로 재기동 (17:14:11).
- **교훈**: 기동이 1분 안에 rc≠0 이면 드라이버 로그 첫 줄부터 본다. 네트워크 원인이면 `EXTRA_ENV="UV_OFFLINE=1"` 로 다시 띄운다 (Gym·워커 venv 가 이미 있을 때만 유효).

## s2r 228 · 수학 685 의 AIME·HMMT 를 Pai 가 금지한 조건(GDN 상태 fp32 + prefix caching 켬, 게이트 V2 미통과)에서 쟀다 (2026-11-08 발견, ✅ General 벤치부터 prefix caching 끔)

- **증상**: 수학 685 측정(2026-11-06) 서버 로그 `/home/work/vidsearch/tools/fleet_logs/serve_8005.log` 머리줄이 `prefix_cache=1 ssm_state=float32` 다.
  s2r 228 (2026-11-02) 도 같은 명령(`run_suite.sh … t1`, PREFIX_CACHE 미지정)으로 쟀다 — 서버 로그는 685 측정이 덮어써 직접 확인할 수 없다.
- **원인 (자명한 절차 누락이라 진단 절차에서 제외)**: `run_suite.sh` 는 `PREFIX_CACHE` 기본값 1 로 fleet 을 띄운다. Pai `SFT_BENCHMARKS.md` 표와
  Pai `KNOWN_ISSUES.md` GDN 재귀 상태 항목은 "fp32 + prefix caching(align) 은 `prefix_cache_check.py` 게이트(V1·V2) 재통과 전 벤치 금지" 로 정했고,
  이 게이트는 2026-10-21 부터 실행되지 않았다 (이 리포 `STATUS.md` 보류·추적 "배포·평가 GDN 재귀 상태 fp32" 행). 기동 때 이 금지를 확인하지 않았다.
- **영향**: 228 과 685 를 같은 조건에서 쟀으므로 둘의 비교(결정 48, Code·Math teacher = s2r 228)는 유지된다. 두 값의 절대 수준(AIME25 15.2 · 13.8)은 검증되지 않은
  서빙 경로의 수치다. 10-21 이전 bf16 계열(SFT 전 행 · 282 · 175)과는 dtype 도 다르다 (`study/benchmark_results.md` §5).
- **대응**: General 벤치(2026-11-08 사용자 승인 1번)부터 `PREFIX_CACHE=0 SSM_STATE_DTYPE=float32` 로 SFT 2862 · General step 400 · 640 을 같은 조건에서 잰다.
  서버 로그 `prefix_cache=0 ssm_state=float32` · vLLM `prefix_caching=False` 를 기동 직후 확인했다.
- **교훈**: Pai 스위트를 부를 때는 `run_suite.sh` 머리말의 환경변수 기본값을 Pai `SFT_BENCHMARKS.md` 서빙 조건 표와 대조한다.

## inverse_if 행 약 20% 의 judge 지시문이 Gym 파서가 못 읽는 `answer_score` 형식을 요구한다 (2026-11-06 JG1 스모크 FAIL 원인, ✅ 해당 행 제외 — 결정 53)

- **증상**: JG1 스모크에서 inverse_if 엄격 파싱 실패 121/836 (14.5%) — 기준 3% 초과. 다른 judge 경로는 모두 통과.
- **원인**: inverse_if 행은 판정 지시문(`judge_system_prompt`)을 행마다 들고 온다. 블렌드 924행 중 약 180행이 `[JSON]: {"answer_score": 0|1}` 형식을, 나머지가
  `{"result": "PASS"/"FAIL"}` 형식을 요구한다. Gym v0.6.0 `inverse_if/app.py` `_extract_verdict` 는 `result` 형식만 읽고, 못 읽으면 마지막 5줄에서 PASS·FAIL 낱말을
  찾고 없으면 FAIL 로 둔다. Gemma 는 지시문대로 `answer_score` 를 냈다 → 120/120 대체 판정 (PASS 46 · FAIL 74, "failed" 같은 낱말 우연). `result` 형식 행은 715/716 엄격 파싱.
- **영향**: 블렌드의 약 0.44% 가 낱말 우연으로 채점된다. 기준(3%)은 agent 단위라 FAIL.
- **선행 사례**: 확인 못 함 (Gym upstream 이슈 검색은 하지 않았다). 원인이 데이터와 파서 코드에서 직접 보이는 자명한 경우라 진단 절차는 생략했다.

## GenRM principle 을 system 메시지로 넣은 변경이 효과가 없었다 — "순위 3 → 1" 은 단일 표본 잡음 (2026-11-06 ✅ user 메시지 뒤로 옮김)

- **증상**: 49B GenRM (`nvidia/Llama-3_3-Nemotron-Super-49B-GenRM`, 결정 49) 은 principle 역할이 없다. identity 행 기준(principle)을 system 메시지로 넣으면
  "정답 정체성 vs '나는 ChatGPT'" 순위가 3 → 1 로 뚜렷해진다고 판단해 플러그인에 넣었다 (`4950cc6bf`).
- **원인**: GenRM chat template (리비전 `3160979`) 은 system 을 `'detailed thinking on'` 으로 고정하고, Conversation Context 에 user · assistant 역할만 그린다.
  system 메시지는 렌더링에서 조용히 버려진다 → 프롬프트가 기준 없음과 같았다. 판단 근거는 temperature 0.6 단일 표본 3쌍이었다 (같은 조건 "기준 없음" 도 3 이었다).
- **수정**: `alpha_genrm_model` 이 principle 을 마지막 user 메시지 뒤에 `[Evaluation criteria for judging the responses]` 로 붙인다 (`principle_as_user_suffix`).
  템플릿이 system 을 버린다는 사실을 테스트로 고정했다 (`tests/data/genrm49b_chat_template.jinja`). 같은 probe 의 "user 덧붙임" 은 순위 2 · 6 · 1 이었지만
  역시 단일 표본이라 효과 크기는 확정하지 않았다.
- **교훈**: 모델 서버의 chat template 을 읽기 전에 역할 주입 효과를 판단하지 않는다. 확률적 판정기 비교는 반복 표본으로 한다.
- **선행 사례**: Gym `genrm_compare` README — principle 은 템플릿이 `principle` 역할을 지원하는 GenRM 에만 쓴다 (Qwen3-Nemotron-235B GenRM 은 미지원 표기).

## LCB 벤치 서빙 엔진 1개가 FlashInfer GDN prefill 교착으로 멈춰 측정이 93% 에서 1시간 40분 정지 (2026-11-01 ✅ 정리 뒤 재측정, 근본 대책 미적용)

- **증상**: `eval_lcb.sh lcb_code2_1155` 가 1,203/1,288 에서 14:22 부터 진척 없음. sub1 엔진 :8007 이 요청 7개를 잡고 `vllm:generation_tokens_total` 1 (30 s 간격 불변), GPU 7 util 100% · 전력 116 W (유휴 수준), 나머지 15 엔진은 완료. 실행기에 시간 제한이 없어 저절로 끝나지 않음.
- **원인**: 10-11 함정 표 "FlashInfer 0.6.13 SM90 GDN prefill JIT 커널 mbarrier 교착" 과 같은 증상. 학습 레시피는 `vllm_kwargs.gdn_prefill_backend: triton` 으로 피했지만, 벤치 서빙 스크립트(Pai `eval_sft/serve_alpha.sh` · `p0_measure/serve_fleet.sh`)에는 그 설정이 없다. LCB 9회 중 1회. 이미 확인된 사고와 증상이 같아 독립 검증은 생략.
- **대응 (사용자 승인 11-01)**: gym eval 에 SIGTERM → 실행기가 fleet 정리 → 부분 결과는 `p0_measure/lcb_code2_1155_stuck_partial` 로 옮기고 재측정 (정상, 16:32). 재측정 중 감시 스크립트가 setsid 래퍼 PID 를 봐 "종료" 로 오판 → 같은 측정을 중복 기동 → 중복분은 fleet 기동 전 GPU 대기 단계에서 중지 (첫 실행 영향 없음). 교훈: 감시는 `pgrep` 으로 실제 bash 실행기 PID 를 잡는다.
- **근본 대책 (미적용, 측정 설정 변경이라 승인 대상)**: 벤치 서빙에도 `--gdn-prefill-backend triton` (또는 같은 의미의 vLLM 인자). 이전 LCB 와의 비교 가능성은 같은 체크포인트 재측정으로 확인해야 한다.

## 학습이 검증 뒤 27분(10-27)·refit 뒤 62분(10-23) 멈췄다 — 생성 코드의 SyntaxWarning 12만 줄이 W&B 콘솔 캡처를 막아 드라이버의 동기 W&B 호출이 기다림 (2026-10-27 ✅ 원인 확인, 해결책 승인 대기)

- **증상**: `teacher_codemath_code2/s1` step 620 검증 종료(TB `timing/validation/*` 13:15:08) 뒤 체크포인트 시작(13:42:01)까지 26.9분 드라이버 출력 없음 · GPU 16장 0% · 주 스레드 futex 대기 → 13:46 step 621 로 저절로 진행. 같은 step 의 드라이버 측 단계가 비정상으로 느렸다 (data_processing 156 s vs 평소 3 s, reward 63 s vs 0.5 s, advantage 54 s vs 0.1 s). 10-23 `teacher_codemath_s3/s5` step 62 refit 뒤 62분 18초 정지(위 10-23 항목)와 같은 기전.
- **기전 (독립 검증 확인)**: ① 모델이 생성한 프로그램 하나(채점 task #1354, main1 Ray 워커)가 짧은 식을 반복 `eval` 하며 `<string>:1: SyntaxWarning: 'int' object is not callable` 를 122,374줄 냈다 (12:46:26–12:48:26). ② Ray 로그 전달로 드라이버 stdout 에 12:46:50–12:47:40 도착 (지연 1분 미만, 한 프로세스 출력이라 Ray dedup 미적용). ③ 드라이버의 W&B 는 콘솔을 래핑(`redirect: wrap_raw`, code2 debug.log 09:57:04)해 줄마다 기록으로 만든다 — 기록 약 24.6만 개(경고 117,714 + 개행 122,896 + 기타). ④ **병목은 W&B 클라이언트(드라이버 안 asyncio 전송)** — CPython 3.13.14 `selector_events.py:921` 이 write 마다 `get_write_buffer_size = sum(map(len, deque))` 를 불러 비용이 O(n²) (재현 N=5k→40k 에 0.67→46 s). wandb-core 에는 54분 동안 약 2천 기록만 도착했고 core 는 배출 뒤 245,800 기록을 30 s 에 처리했다. 이 asyncio 스레드(tid 2183459, CPU 3,065 s)가 GIL 을 잡아 드라이버 측 단계가 느려졌다. ⑤ 검증 직후 주 스레드의 동기 호출 `run.log(val_metrics)` (logger.py:434, grpo.py:5377) 가 백로그 뒤에서 기다렸다 — TB `validation/accuracy` 기록 13:42:00. `timing/validation/*` 은 allowlist 에서 걸러져 `run.log` 를 부르지 않아 막히지 않았다.
- **판별 (음성 대조)**: 정지는 백로그가 남은 동안 동기 W&B 호출이 나갈 때만 생긴다 — s5 step 35 (58,782 기록) · 47 (26,019) 는 다음 동기 호출 전에 배출돼 정지 없음, step 62 (83,260) 는 배출(06:41:30) 전 refit 뒤 `log_histogram` (grpo.py:5660, allowlist 우회) 에서 막힘. 코드 라운드 1 은 경고 133줄 · 최대 오프로드 92 · 정지 없음. 정지 길이는 홍수 크기의 대략 제곱 (26k줄 1.5분 · 59k줄 8–12분 · 122k줄 55분 추정).
- **선행 사례**: upstream NeMo-RL·W&B 이슈 검색 안 함. CPython 에서 O(n) `get_write_buffer_size` 를 직접 다룬 이슈는 못 찾음 (관련: cpython#91166 · #103462 · CVE-2024-12254). 프론티어·Nemotron Ultra 레시피에 해당 기록 없음.
- **독립 검증**: Opus 5.5 xhigh 블라인드 2단계 (job `tmp/diag_stall/verifier/phase{1,2}.md`) — 인과 사슬 **확인**, 요청자 진단서 문안은 부분 반박 (병목을 wandb-core 로 적음 · 막힌 호출을 둘로 적음 · 13:42:22 해제와의 21 s 를 미해명으로 둠 → 모두 정정). 남은 한계: 백로그를 처음 촉발한 조건은 offline 재현 못 함 (offline SDK 로 122,377줄 → `run.log` 14 s 대기). `WANDB_CONSOLE=off` 실측: 출력 30.3 s → 1.3 s, `run.log` 대기 14.0 → 0.0 s, 콘솔 기록 0, debug.log `redirect: off`.
- **해결책 선택지 (승인 대기)**: (b) `WANDB_CONSOLE=off` — 출처와 무관하게 기전 전체와 GIL 부수 효과를 끊는 유일한 후보, `EXTRA_ENV` 로 넘겨 코드 수정 없음, 드라이버 재시작 필요 (W&B 의 Logs 탭만 사라짐, 드라이버 로그 파일은 그대로) · (a) Gym code_gen 채점에서 SyntaxWarning 억제 — 이 경고만 막음 · (c) code_gen 서버 log_to_driver 끄기 — 공유 코드 변경 · (d) 생성 프로그램 출력 상한 · (e) 탐지 지표만 추가.

## Codeforces 벤치를 만들었으나 적대적 검토 "신뢰 불가" — 공개 CF 시험셋은 SFT·RL 학습 데이터에 이미 들어 있다 (2026-10-27 🔶 기준선 미실행, 사용자 결정 대기)

- **배경**: 사용자 지시 "lcb, codeforce 벤치 테스트 진행해". LCB 322 는 AtCoder 198 · LeetCode 124 로 Codeforces 0 → 공개 HF `open-r1/codeforces` `verifiable_tests` test split (422문제, 2024-08~2025-02 대회) 로 `tools/build_cf_bench.py` 를 만들었다 (특수 채점기 45 · 학습 풀 13-gram 겹침 160 · 테스트 예산 초과 3 제외 → 214문제, 문제당 테스트 8 MB 상한). 채점 대조(조회표 통과 · 오답·근접오답·빈 출력·무한루프 실패) 20문제 100/100.
- **RL 학습 풀 오염 (요청자 측정)**: 422문제 중 180문제가 학습 코드 풀의 한 행과 13-gram 60% 이상 일치 (140문제 90% 이상) — 출처 `nano_v3_sft_profiled_comp_coding_50tests` 145 · `open-r1/codeforces` 27 · `super_v3_lcsft_step1000_comp_coding` 8. 학습 풀은 LCB v5 와만 대조했었다.
- **독립 검토 (Opus 5.5 xhigh, 읽기 전용, 기준선 실행 전) 판정: 신뢰 불가.** BLOCKER: 214문제 중 **212문제가 SFT 블렌드 멤버 cp_v2 (Nemotron-SFT-Competitive-Programming-v2) python 분할에 원문으로 있다** (13-gram 포함률 중앙값 0.927; 같은 스캔에서 LCB 322 는 0/322). HIGH: 입력을 무시한 상수 출력이 7문제 통과 · 제약 대비 테스트가 수백 바이트뿐인 9문제 (완전 탐색 통과) · 대소문자 불일치 7 + 다중 정답 7 (맞는 프로그램이 실패) — RL 체크포인트가 스스로 hardcode·fallback 이라 적은 프로그램 비율(s1 34% · s2 18% · code_500 8%)에 점수를 줄 수 있다. MEDIUM: 작은 테스트부터 채운 8 MB 예산으로 103문제가 잘림(잘린 문제는 테스트 23% 만 남음) · 대조 시험이 상수 출력·샘플 출력 대조를 빠뜨림 · 쌍대 차 SE 1.3~1.6 pp · 테스트당 10 s 벽시계 (CF TL 미사용). 정상: 비교기는 줄 추가·삭제·순서 교환 16/16 검출, 운영 Gym code_gen 과 diff 0, RL 풀 대조는 건전 (상용구 오제외 1). 보고 원문 job `tmp/cf_review/review.md`.
- **선행 사례**: 공개 Codeforces 시험셋(open-r1, CodeContests)은 Nemotron SFT·RL 데이터의 원천과 겹친다 — 공개 데이터로 만든 벤치는 학습 데이터 원천과 반드시 대조한다 (LCB 변환 때는 학습 풀만 대조했고 SFT 는 대조하지 않았다 — LCB 는 이번 스캔에서 SFT 0/322 로 확인).
- **대응**: 기준선 실행하지 않음. 도구 3개는 머리말에 판정을 적어 커밋. 선택지는 사용자 보고 (2026-10-27).

## Code·Math RL 의 보상 상승이 느리다 — 진단 "측정 구조·예산·entropy" 는 독립 검증에서 반박, 확인된 것은 "2단계까지는 빨랐고 그 뒤 문제당 개선 속도가 1/4 로 떨어졌다" (2026-10-26 🔶 원인 증거 부족, 판별 측정 대기)

- **증상 (사용자 2026-10-26)**: 학습 보상이 s2r 0.483 → 0.524, 코드 라운드 0.271 → 0.275 로 평탄. 프론티어 보고의 빠른 상승과 다르다. (사용자가 "DAPO 식 1~15/16 샘플링 부재" 설명은 제외하라고 지시.)
- **원자료 재확인 (검증자가 잡은 요청자 오류 2건)**: ① 2단계(s2) 검증은 평탄하지 않았다 — 0.445 → 0.607 (코드 0.414 → 0.699, 대응 표본 SE 0.030), 학습 보상 +0.089/100 step. ② 1단계 0.12 → 0.30 은 능력 상승이 아니라 잘림 회복이다 (학습 잘림 74% → 1%; 상승분 +0.177 중 잘림 감소 몫 +0.276, 조건부 정답률 몫 −0.099). 검증 잡음 바닥은 코드 기준 ±0.07 (같은 ckpt 00175 를 두 번 재면 0.605 / 0.672).
- **확인된 사실**: 벤치 LCB pass@1 10.0 (SFT) → 16.0 (1단계) → 21.1 (2단계), AIME25 13.1 → 17.4 — hf_step_00175 까지는 개선. 같은 문제 재방문 +0.081 (8,728 문제) 을 시기별로 회귀 분해하면 2단계 기간 +0.063/100 step (코드 +0.133), 롤백 기간 +0.015/100 (코드 +0.033, 수학 −0.009) — **설정·신호량(step 당 신호 그룹 56.7 vs 53.2)·예산이 같은데 속도가 1/4**. 코드 라운드 보상 수준은 풀 구성이 설명한다 (그룹 75% 가 정답률 0.05~0.17 층: s5 전부 오답 출신 25% · 미측정 49%). 길이 드리프트·잘림은 보상을 0.02~0.03 깎고 코드 라운드도 step 428 이후 회복(잘림 1.5~3.3%).
- **요청자 진단서 (`tmp/diag_reward/diagnosis.md`) 와 독립 검증 판정 (Opus 5.5 xhigh, 블라인드 2단계, `tmp/diag_reward/verifier/phase{1,2}.md`)**: 원인 1 "1 에폭 선별 블렌드 + 256 검증이 개선을 감춤" **반박** (시기 분해: 개선 자체가 느림; s2 는 같은 구조로 빨랐음) · 원인 2 "정책 이동 예산(업데이트 수·롤아웃당 1회·리셋·KL 0.001)" **반박/증거 부족** (`policy_kl_error` 는 생성·학습 정책 불일치 KL 이지 step 당 이동량이 아님 — age 0 과 2 에서 같음; 리셋한 s2 가 가장 빨랐고 옵티마이저를 이어받은 코드 라운드가 가장 평탄) · 원인 3 "entropy 감소로 탐색 상실" **반박** (같은 문제 pass@16 이 0.954 → 0.974 로 유지, 0/16 의 출처는 풀 구성) · 원인 4 길이·잘림 **부분 확인** · 원인 5 bf16 반영률 **증거 부족** (fp32 마스터 존재, s2·s2r 에 같이 적용돼 둔화를 못 가름).
- **검증자의 원인 순위 (증거 부족)**: H1 2단계까지의 일회성·광범위 이득(길이·형식·샤프닝) 소진 후 감속 (pass@16 은 그대로, 16/16 만 증가) › H2 코드 라운드 풀 구성 (보상 수준은 확인) › H4 수학 비일반화·간섭 (롤백 기간 수학 −0.009/100, 코드 라운드 수학 검증 −0.074±0.035) › H3 길이 › H5 갱신당 신호·잡음 (A/B 로만 가림). 배제: 옵티마이저 리셋 · entropy 붕괴 · clip/TIS/grad clip · KL·weight decay · 데이터 순서 · 48K→32K 선별 불일치 · 채점기 불일치 (library_reward 차 ≤ 0.003).
- **선행 사례**: 프론티어 곡선(DAPO 5K step·R1-Zero 8K step·Skywork 2,160 step)은 베이스 모델에서 다회 에폭으로 잰 것이라 시작 헤드룸·측정 정의가 다르다 (`FRONTIER.md`). upstream 이슈 검색은 하지 않았다. Nemotron Ultra teacher 는 128×16 롤아웃당 1회로 구조가 같고 곡선은 비공개.
- **남은 측정 (판별)**: M1 고정 문제의 ckpt 별 채점 판정 유형 분해 (GPU, 승인) · M2 s2r-228·코드 라운드 ckpt 의 LCB·AIME (GPU, 승인) · M3 수학 정답 라벨 감사 (CPU) · M7 코드·수학 기울기 cosine (GPU) · M8 lr·롤아웃당 갱신 수·프롬프트 수 A/B (GPU, 승인). 해결책은 판정 전이라 내지 않는다.

## `s5` 가 step 62 refit 뒤 W&B 그림 기록 단계에서 정확히 60분 멈췄다 — 드라이버 주 스레드 futex 대기, 보조 스레드 1개 CPU 100% (2026-10-23 🔶 저절로 풀림 · **2026-10-27 기전 확인: SyntaxWarning 홍수 → W&B 콘솔 캡처 백로그, 위 10-27 항목**; 실측 62분 18초)

- **증상** (`teacher_codemath_s3/s5`): step 62(헤더) 학습·refit 완료 → 수집기 "Updated weight version to 62" → 드라이버가 `log_generation_metrics_to_wandb` 의 첫 그림(`per_worker_inflight_batch_sizes_62`, 05:40:47) 만 쓰고 정지. 두 번째 그림 `average_inflight_batch_sizes_62` 가 **06:41:11** (60분 24초 뒤) 에 기록되고 나머지 6장은 4초 안에 끝나 06:44 "Step 63/167" 로 이어졌다. 정체 동안 sub1 학습 8장 0%, main1 은 메움 라운드 생성을 계속했다. step 62 총 3시간 54분 (평소 1시간 40분~2시간).
- **프로세스 관측** (ptrace 불가라 /proc 만): 주 스레드 CPU 0 · 문맥 전환 0 (`futex_wait`, 완전 정지). 스레드 1937532 (10-20 23:04:17 — `ray.init`·`wandb.init` 직전의 스레드 묶음에서 생성, wandb-core PID 1937535 바로 앞, 생애 CPU 162 core-min) 가 정체 동안만 user CPU 100% 로 돌다가 풀리자 0 이 됐다 — 둘은 결합돼 있다. Ray 대기 작업 없음(`ray list tasks`: Gym 롤아웃뿐), ReplayBuffer 0%, wandb-core 유휴, TB 큐는 GPU 모니터 샘플을 계속 받음, 드라이버 stdout 은 블록 버퍼(`PYTHONUNBUFFERED` 미설정 — 정지 중 출력 판정에 주의).
- **못 밝힌 것**: 컨테이너에 `CAP_SYS_PTRACE` 가 없어 py-spy·`/proc/*/stack`·`syscall` 이 root 로도 거부됨 → 파이썬 스택 없음. wandb 0.28.1 · TB writer · Ray `print_logs` 코드에서 3,600초 상수는 못 찾았다. 60분이라는 길이는 어떤 시간 제한(네트워크·NFS·라이브러리)이 풀어 준 것으로 보이나 후보를 특정하지 못했다.
- **선행 사례**: 이 리포 10-13 `main2r6` 가 같은 함수 `wandb run.log(figure)` 의 JSON 덤프에서 예외로 죽음 (디스크 가득 — 이번은 루트 399 GB 여유라 다름). 10-13 `main2r3` 1시간 정체·10-14 `main2r7` 6시간 정체는 리플레이 버퍼 낙오 궤적이라 기전이 다르다 (이번은 refit 뒤, 버퍼 131/128 로 충분). upstream·프론티어 조사는 하지 않았다.
- **독립 검증**: 하지 않았다 (해결책을 내지 않았으므로).
- **대응**: 06:00 푸시 알림, 06:44 회복 알림. 재발 감시를 걸었다 — W&B `media/plotly/generation_metrics` 에 한 step 의 그림이 8장 미만인 채 10분 이상 새 파일이 없으면 알림. 재발하면 그때 ① 그림 기록(`enable_vllm_metrics_logger`) 끄기 ② ptrace 가능한 호스트 셸에서 py-spy 확보 ③ 드라이버 `PYTHONUNBUFFERED=1` 을 선택지로 보고한다. `STATUS.md` 10-23 06:15·06:50 기록.

## 롤아웃 엔진이 2-step 마다 비고 step 시간이 20/100분으로 교대한다 — 원인은 DAPO 수집기의 첫 배치 크기·통째 예약, 나이 1 은 그것을 유휴로 바꾸는 문 (2026-10-22, 독립 검증 **반박** 뒤 정정)

- **증상** (`teacher_codemath_s3/s5`, step 44~51): total 101/20/93/20/102/21/118/20분, `exposed_generation` 84/2분 교대, 완료 0 구간 23~35분, GPU 0% 실측 17:18~17:30 (12분). 생성 노드 nvidia-smi 에서 사용자가 관찰.
- **처음 진단 (틀림)**: 나이 1 + 통째 물결 기동 → 물결 쌍이 함께 끝남 → 유휴 25~30% → 나이 2 로 해소. 검증 없이 보고했고 사용자가 "적대적 검증이 왜 안 돌았나, 직접 구현한 DAPO 가 원인일 가능성은" 이라고 지적.
- **확인된 기전** (블라인드 2단계 검증, Opus xhigh, 실제 수집기 루프·`ReplayBufferImpl` 을 가상 시간으로 돌린 CPU 시뮬레이션 + 로그 재구성):
  1. keep 0.41 에서 target 당 약 312 그룹이 필요한데 첫 배치는 N+k = 253 (`trajectory_collector.py` `_trajectories_to_launch`) → 51/52 target 이 메움 라운드를 요구 (첫 배치 kept 88~120).
  2. 메움은 첫 배치의 **마지막 그룹**이 끝나야 기동한다 — 예약 중인 target 은 건너뛰고(:415) 예약 해제는 batch worker 의 `finally`(:1327), 전체 수집 뒤(:1590~1596). 그룹의 17% 가 49K 시퀀스를 품는다.
  3. 선행 target 의 메움이 후행 target 의 4,048 시퀀스 물결 뒤에 줄을 서 첫 완료까지 16~39분 (후행 메움은 0.7~4.5분) → 두 target 이 8~16분 차이로 완료 → 학습기가 두 step 을 연달아 돌림.
  4. 나이 1 창 [v, v+1] (:346~352) 은 t+2 기동을 step t 의 refit 뒤로 미룬다 → 엔진 0% ≈ 학습 시간 − 후행 메움 꼬리. **실측 유휴 7.6~8.5%** (완료 공백은 새 물결의 첫 완료까지 13~47분 램프를 포함해 3배 과대).
  5. 시뮬레이션: 나이 1·DAPO 끔 k=125 → 39.9분 교대 없음 유휴 0 · k=185(동일 작업량) → 49.2분 유휴 0 · 나이 1·DAPO 켬 k=125 (s5) → 63.0분 96/30 교대 유휴 8.3% (실측 63.7분 100/20 7.6~8.5%) · 나이 2·DAPO 켬 → 58.9분 3주기 유휴 3.5% 묵음 ×1.9. 나이 1 단독은 교대를 만들지 않는다.
- **구현 결함은 아니다** (교착·lost wakeup 없음, 메움은 해제와 같은 초에 기동). 크기·구조 설계의 문제다: 첫 배치를 "낙오 대비 초과" 로만 잡았고 탈락률을 반영하지 않았다.
- **선택지 (시뮬, 기준 63.0분)**: (a) `rollout_overprovision` 125 → 200 (첫 배치 328) −5~13%, 묵음 불변, 설정만 · (b) 예측 메움(코드: 예약을 target 별 카운터로) −8.6% · (c) 나이 2 −6.5%, 묵음 ×1.9 · (a+b+c) −13.5%. 엔진 모델 주의: (a) 의 이득 대부분은 엔진이 만부하에서 약 40K tok/s 를 낸다는 가정이고 미측정, 하한은 유휴 제거분 −5~6%.
  (a) 부작용: 이월 폐기 1.5 → 9.1 그룹/step (kept 의 7%, 토큰 3%), 학습 길이/kept 길이 0.997 → 0.985 (긴 풀이에 약한 편향), 버퍼 피크 262 → 271 그룹 (≈ +2 GB).
- **GPU 사용률 4시간 실측 (17:16~21:25, 30초 표본, step 52~56)**: 평균 86.2%, 0~5% 구간 10.4% (창 17:18~17:30 · 19:25~19:38, 2-step 주기마다 12~13분), 5~50% 구간 1.5%, 90% 이상 84.4%. 검증자의 재구성값 7.6~8.5% 와 일치. 표본 CSV 는 `$NRL_ROOT/diag/async_collector_sim_20261022/`.
- **구조 수정 S (소배치 스트리밍, 시뮬 추가 2026-10-22 20:00)**: target 당 S 그룹 소배치를 "필요 kept − 버퍼 kept − 진행 중 × keep 추정" > 0 인 동안 계속 띄우고 예약을 소배치 단위로 해제. keep 0.41·나이 1: S16 55.8분(−10%) · S32 56.8(−8%) ≈ k=200 55.3(−11%), 유휴 2.4%, 폐기 10~12 그룹/step, 학습/kept 길이 0.98. **keep 0.60** (2바퀴 블렌드 갱신 뒤 예상): k=125 40.1분(유휴 0, 교대 없음, 그러나 폐기 22/step·길이비 0.959) · **k=200 51.3분(+28%, 폐기 66/step, 길이비 0.938 — 과다 기동)** · S32 39.2(−2%, 폐기 13, 길이비 0.979). 나이 2 는 S 위에 −5~7% 더, 토큰 묵음 ×1.2~1.6. 고정 k 는 한 keep 에서만 맞고 S 는 적응한다. 구현면: `_trajectories_to_launch`·`_get_next_target_for_generation`·`_should_pause_for_generation_limits` 의 예약 건너뜀 제거, `_generating_targets` 를 Counter 로, 새 `unresolved[t]` 카운터(드롭·버퍼·worker `finally` 에서 감소 — 드리프트하면 교착), `keep_batch_tail`, `set_weight_version` 정리, `grpo.py` 버퍼 크기(N+k 가정) 재산정, Gym 동시 batch 호출 수(S16 은 20~40개) 확인. 단위 테스트 8종 목록은 `$NRL_ROOT/diag/async_collector_sim_20261022/` 보고에.
- **선행 사례**: upstream `docs/guides/async-grpo.md` "age 1 에서 시작, 처리량이 필요하면 올려라" · MiMo-V2.6 §4.1 부분 롤아웃으로 엔진 포화 · E1 (10-08) 나이 2 +25~45% 는 64 프롬프트·DAPO 없음 조건이라 s5 에 그대로 옮길 수 없다.
- **독립 검증**: 1단계 블라인드(증상만) → 후보 순위·판별 관측·시뮬레이션, 2단계 진단서 반박 → 판정 반박. 산출물 `$NRL_ROOT/diag/async_collector_sim_20261022/` (sim.py · res_*.txt · symptoms.md · diagnosis.md).
- **교훈**: 현상 설명 요청도 진단 절차(증상표 → 블라인드 검증 → 판정)를 거친다. 직접 쓴 코드는 후보에 명시한다. 완료 공백을 유휴로 읽지 않는다 — 기동 램프가 섞인다.

## 초과 할당(결정 31)이 첫 본 런에서 켜지지 않았다 — 데이터로더 배치 64 가 목표당 68 을 한 번에 못 띄움 (2026-10-14 ✅ 수집기 루프 수정, `s1` 재기동으로 검증)

- **증상**: Code·Math 1단계 `s1` (`rollout_overprovision: 4`) 의 드라이버 로그에 "68 groups launched per target step" 은 찍혔지만, 수집기는 목표 0·1·2 에 각각 "batch worker for 64 prompt groups" 만 띄웠다. 결정 33 의 본 런 검증 항목(이월·"Keeping unused prompts")이 하나도 나오지 않았다.
- **원인**: `_process_batch` 가 `min(batch.size, needed)` 만 띄운다. 데이터로더 배치가 `num_prompts_per_step`(64) 라 68 중 64 만 launch 되고, 나머지 4 는 그 목표가 `_generating_targets` 에서 풀린 뒤(= 첫 worker 의 64 그룹이 모두 끝난 뒤)에야 gap fill 로 띄워진다. 그때는 이미 64 가 모여 학습이 나간 뒤라 "N+k 가 동시에 떠 있어야 낙오를 흡수한다" 는 전제가 성립하지 않았다. 단위 테스트는 루프를 mock `_process_batch` 로만 검사해 이 상호작용을 놓쳤다.
- **수정 (`alpha/async-overprovision` `eb49dfaad`)**: 초과 할당 모드에서 배치가 `needed` 보다 작으면 `_process_batch` 가 목표를 되돌려 주고 `-needed` 를 반환하고, 루프가 다음 배치를 `BatchedDataDict.from_batches` 로 이어 붙여(`batch_max_length` 재계산) 다시 시도한다. 데이터로더가 끝나면 남은 행으로 launch 한다 (`_allow_partial_launch`). 테스트 3개 추가 (이어 붙이기·끝에서 부분 launch·실제 BatchedDataDict 결합), 12/12 PASS.
- **운영**: 실행 중인 런이 import 하는 트리에는 병합하지 않고, `ckpt/step_5` 저장 뒤 `s1` 을 멈추고 병합·재개(`s1r1`)해 첫 step 로그에서 68 launch · 이월 · GBS 1,024 를 확인한다.

## `main2r7` 이 step 733 앞에서 6시간 멈췄다 — 낙오 궤적 정체 2번째 (2026-10-14 ✅ 사용자 승인으로 중단, `ckpt/step_730` 에서 `main2r8` 재개)

- **증상**: step 732 학습 완료 01:29:01 뒤 "STALLING: Need 256 trajectories for step 732, but only 255 are ready" (버퍼 767/768) 가 07:35 까지 반복. 엔진 6개 중 `vllm_policy-0-5` (main1 GPU 5) 만 생성 토큰이 늘었다 — 02:47 4.3 tok/s, 03:55 4.6 tok/s, 03:55~05:49 평균 1.5 tok/s, 05:49 이후 1분 창에서 0. 01:27 부터 누적 약 4.5만 토큰으로 턴당 상한 32K 를 넘겼으므로 멀티턴 행이다. 나머지 15장은 0% (GPU 5 는 15분 중 10~22% 표본에서만 버스트).
- **10-13 13:30 정체와의 차이**: 그때는 10~22 tok/s 로 55분 만에 저절로 풀렸다. 이번은 4 tok/s 이하로 느려지며 6시간 동안 풀리지 않았다. 256 배치에서는 step 마다 그룹 256개를 다 기다리므로 낙오 1개가 걸릴 확률이 64 배치의 4배다 (`RL_PLAN.md` 결정 29 위험 항목).
- **대응**: 01:53 · 02:48 · 03:56 알림, 07:35 사용자 지시("아직도 정체면 중단해")로 드라이버 SIGTERM (rc 134) → 07:37 `ckpt/step_730` 에서 `main2r8` 재개 (731·732 두 step 손실, 같은 오버라이드). GPU 16장 유휴 약 6시간.
- **대책 (결정 31, 2026-10-14 구현)**: 롤아웃 초과 할당 + 이월 — `grpo.async_grpo.rollout_overprovision` (기본 0). 수집기가 N+k 그룹을 띄우고 버퍼는 N 이 모이면 학습, 남은 그룹은 다음 step 으로 이월. 단위 테스트 PASS, GPU 스모크는 Code·Math 전 GPU 창에서. 남은 것: ② 턴당 생성 상한 축소 ③ 감시 신호 "스텝 무진척 + 엔진 1개만 토큰 증가" 자동화 (진단은 `$CLAUDE_JOB_DIR/tmp/engine_rate_probe.py` 방식 — 이름 붙은 액터 `vllm_policy-0-N` 의 `get_vllm_logger_metrics` 를 60초 간격 2회). 낙오자가 느린 기전은 여전히 미확정.

## 256 프롬프트 · 48K 런이 main1 호스트 메모리 부족으로 죽었다 — CP8/DP1 이라 학습 워커 8개가 전체 배치를 각자 보유 (2026-10-20 ✅ 128 로 재시작 `s4`)

- **증상**: `teacher_codemath_s3/s3` step 3 학습 시작 직후 `ray.exceptions.OutOfMemoryError: 11 worker(s) were killed … 1743.02GB / 1772.00GB`. raylet `threshold_memory_monitor`: 사용 1,855 GB > 임계 1,808 GB (95% of 1,903 GB). cgroup `memory.peak` 1,903 GB 로 실제 소진. 10-13 과 달리 디스크가 아니라 RAM.
- **기전**: OOM 보고서의 상위 사용자는 MegatronPolicyWorker 8개 각 145~160 GB. 학습 배치 객체는 84 GB (`bytes created by worker: 84,351,691,549`; 4,096 시퀀스 × 평균 17.5K 토큰 = 72M 토큰, 토큰당 약 1.2 KB — R3 라우팅 기록이 대부분). 레시피가 CP8·EP8 이라 DP=1 이고 NeMo-RL 은 DP 샤드 단위로 데이터를 나누므로 워커마다 전체 배치 + 변환 복사본을 호스트에 올린다. 여기에 raylet 77 GB · spill IO 워커 3개 약 180 GB(1.1 TB spill 처리 뒤 메모리를 반환하지 않음) · Pai shm 66 GB. 1·2단계(64, 21 GB 배치)와 10-13 STEM 256(응답 5K, 약 24 GB)은 임계 아래였다.
- **대응**: 사용자 결정으로 128 프롬프트(배치 42 GB → 워커당 약 80 GB)로 `hf_step_00175` 에서 새로 시작 (`61a1e8c4a`, 워밍업 0). 호스트 사용량 1.5 TB 경보를 watcher 에 추가. spill 디렉토리 이름 오류(함정 표 10-20)도 같이 바로잡음.
- **교차검증 (10-20 밤, 에이전트 2회, 2차는 Opus 5.5·xhigh)**: 객체 = 행 × 패딩 길이 × 416 B (raylet 로그 3개와 일치), 워커 역직렬화 피크 2.0배(zero-copy 텐서 직렬화 꺼짐), 드라이버 4.9배. s3 는 step 0 부터 99.1%. 위 서사의 정정: spill 1.1 TB 는 세션 누적값, spill 워커 RSS 는 공유 매핑, 66 GB 는 Ray plasma. **2차 위험**: Gym simple_agent 재호출(정상 종료 + 메시지 없음 → `max_steps` 무제한) 로 궤적이 131K 까지 → 128 에서도 한 행이 배치 전체를 패딩해 OOM. 가드 2개 병합 `96c83b052` (max_steps 1 · `drop_groups_over_gen_tokens`). R3 슬라이스 2중 피클(`nemo_gym.py:755,789`) 로 전송·드라이버 메모리 2배 — 후속.
- **보정 시험 추가 관측 (2026-10-21, 진단 검증 절차의 보정 시험 — 미교차검증)**: 증상과 원자료만 받은 새 검증자가 위 정정 6가지를 모두 다시 찾았고, 다음 셋을 더 보고했다.
  ① step 1 에서 이미 임계를 넘었다 (1,885.6 GB > 1,807.5 GB, raylet.out 6,761,379~6,761,409행) — 킬러가 워커를 고르지 않아 살았다.
  ② 10-13 STEM 256 배치도 48~80 GB 였다 (step 729 79.9 GB, raylet.out 2,851,713행) — 위 기전의 "약 24 GB" 는 틀렸다. STEM 이 안전했던 것은 학습 워커가 sub1 에 있어
  드라이버(약 4.9P)와 노드가 갈렸기 때문이고, s3 는 드라이버와 학습 워커가 main1 에 함께 있었다. ③ step 2 체크포인트(160 GiB) 직후 바닥 메모리가 +157 GiB 올랐다 (페이지 캐시인지 미확인).
- **교훈**: 프롬프트 수를 올릴 때 GPU 메모리만이 아니라 **호스트 메모리 = 배치 객체 크기 × CP 랭크 수(+ 복사본)** 를 먼저 계산한다. 배치 크기는 평균이 아니라 최대 길이(최악은 시퀀스 상한)로 잡고, 드라이버와 학습 워커가 같은 노드인지 함께 본다. 256 을 다시 쓰려면 CP4×DP2(64K 패킹) 로 워커당 배치를 절반으로 줄이거나(R4·G2 재실행), 워커가 자기 몫만 받도록 데이터 경로를 바꿔야 한다.

## DAPO 동적 샘플링이 async 수집기를 교착시켰다 — 배치가 짧게 끝나면 아무도 깨우지 않음 (2026-10-20 ✅ `57f86ee1e`, `teacher_codemath_s3/s1` → `s2`)

- **증상**: `teacher_codemath_s3/s1` (256 프롬프트 · 초과 할당 250 · `drop_zero_std_groups`) 이 step 0 검증 뒤 1,012 그룹을 생성하고(14:36) 학습을 시작하지 못했다. 드라이버는 "need 59 more trajectories for step 0" 로 대기, sub1 GPU 0%, 수집기는 "⏸️ Pausing collection: all target weights [0] … Waiting for weight update".
- **기전**: 실측 버림률 60% (전부 오답 57% · 전부 정답 3.6%) 라 목표 0 의 506 그룹 중 남은 것이 197 < 256. 수집기는 두 목표(0, 1)가 모두 진행 중일 때 생성 한도 일시정지에 들어갔고, 이 정지는 `set_weight_version`(학습 뒤) 으로만 풀린다 — 학습은 목표 0 이 차야 가능하므로 교착. 깨우더라도 `_calculate_target_weights(v)` 가 v+1..v+age 만 돌려줘 부족한 현재 목표 v 는 보충 후보가 아니었다. 버림이 없으면 자기 배치만으로 항상 N 을 넘어 드러나지 않던 경로.
- **수정** (`drop_zero_std_groups` 켤 때만): ① `_release_target` 이 생성 한도 이벤트를 set 해 루프를 깨운다 ② 목표 후보에 현재 목표 v 를 포함한다 (소비된 목표는 호출자가 거른다). 회귀 테스트 2개 (`test_async_dynamic_sampling.py`).
- **독립 검토 (10-20 16:00~16:15, 새 에이전트 2회)**: 1차가 수정 뒤에도 남은 ms 창의 깨우기 유실 경합(F1)과 보충 생성이 N+k 보유를 목표로 해 잉여가 나이 제한으로 폐기되는 낭비(F2, step 당 최대 1시간)를 찾았다 → `a3b6a3380` (clear→재확인→대기 · 무조건 깨움 · 첫 배치 N+k 이후 ceil((N−보유)/유지율) · 버퍼 (age+1)). 2차 검토 SAFE (LOW 6). `s3` 16:26 재시작.
- **교훈**: 수집기의 "목표당 N+k 생성 뒤 다음 목표" 설계는 그룹이 버려지지 않는다는 가정 위에 있다. 그룹을 버리는 기능을 넣으면 "목표가 N 에 이를 때까지 계속 생성" 이 보장되는지 코드 경로(일시정지·후보 목록·이월)를 모두 봐야 한다. 초과 할당 k 는 이월 깊이일 뿐 정확성 조건이 아니다. 손실: 생성 2시간 40분.

## `main2r6` (256 프롬프트) 가 step 729 에서 죽었다 — Ray 객체 spill 이 main1 루트 디스크를 채움 (2026-10-13 ✅ 디스크 정리 뒤 `main2r7` 재개, 근본 대책은 클러스터 재기동 때)

- **증상 (23:39, rc 1)**: step 729/735 학습 뒤 드라이버가 `log_generation_metrics_to_wandb` → `wandb run.log(figure)` 의 JSON 덤프에서 예외로 종료. 그 앞에 raylet 의 `OSError: [Errno 28] No space left on device: /tmp/ray/session_…/ray_spilled_objects/…` 4,822회, Ray 로그 싱크 기록 실패, 뒤이어 엔진 셧다운과 Gym 의 `ClientOSError` 334회·`ServerDisconnectedError` 72회 (후행 증상). 마지막 체크포인트 `ckpt/step_725` (22:52, NFS) 는 무사.
- **기전**: 256 배치는 리플레이 버퍼·DataPlane 에 궤적 12,288개(3 목표 × 256 × 16)를 Ray 객체 저장소(main1 `/dev/shm` 128 GB, Pai 가 65 GB 사용)에 올린다. 넘친 객체를 Ray 가 `/tmp/ray/…/ray_spilled_objects` (루트 overlay 878 GB) 로 흘렸고 이 런에서 누적 555 GB · 1,307 객체. 루트는 이미 617 GB 가 차 있었다 — 그중 257 GB 가 Claude 세션 scratchpad 잔재 (Pai 세션 `c0a8d222` 221 GB (10-07) · NeMo-RL 세션 `d08e8a82` 22 GB · `87daa8cf` 14 GB). 64 배치 `main2r3` 는 spill 0.
- **대응**: 사용자 승인 (23:47 "바로 진행해") 으로 scratchpad 삭제 — `nrl_probe` 183 GB · `87daa8cf/scratchpad` 14 GB 는 지웠고 (루트 617 → 420 GB 사용, 413 GB 여유), `gym060` 38 GB · `d08e8a82/scratchpad` 22 GB 는 자동 권한 분류기가 막아 사용자 직접 삭제 요청. `ckpt/step_725` 에서 `main2r7` 재개 (23:49, 같은 오버라이드, 726~729 의 4 step 손실). 안전망 cron 에 `df -h /` 150 GB 경고 추가.
- **근본 대책 (다음 Ray 클러스터 재기동 때)**: `ray start` 의 객체 저장소 크기 명시와 spill 경로를 NFS 로 (`object_spilling_config`). 지금 클러스터는 10-07 부터 Pai 세션과 공유라 재시작하지 않았다. 256 이상 배치를 쓰는 레시피는 기동 전 루트 여유 ≥ 300 GB 를 확인한다. 죽은 런의 spill 잔재 47 GB (`ray_spilled_objects`, 23:30) 는 Ray 소유라 두었다.

## 프롬프트 수를 64 → 256 으로 바꿔 `ckpt/step_710` 을 재개하자 두 번 즉시 종료됐다 — 스케줄러 샘플 수 assert · 에폭 클램프 (2026-10-13 ✅ 오버라이드 2개로 해결, `main2r6`)

- **배경**: 결정 29 (`RL_PLAN.md`) 로 `main2r3` 를 step 717 에서 멈추고 `grpo.num_prompts_per_step=256 grpo.max_num_steps=735 checkpointing.save_period=5` 로 재개했다. 레시피는 GBS 를 프롬프트 수 × 16 으로 묶어 두어 GBS 도 1,024 → 4,096 이 된다.
- **1차 `main2r4` (19:11, rc 1)**: 학습 워커 초기화의 `load_checkpoint` 에서 `OptimizerParamScheduler: class input value 40960 and checkpoint value 10240 for warmup iterations do not match`. Megatron-Bridge 는 `lr_warmup_iters: 10` 을 iters × GBS = 샘플 수로 바꿔 체크포인트에 저장하고, mcore 스케줄러는 `use_checkpoint_opt_param_scheduler`·`override_opt_param_scheduler` 가 둘 다 꺼져 있으면 값을 대조한다 (G7 의 wd 반복 수 불일치와 같은 기전, 이번엔 GBS 쪽). 대응: `++policy.megatron_cfg.scheduler.use_checkpoint_opt_param_scheduler=true` — 체크포인트 값(warmup 10,240 샘플 · decay 102.4M 샘플)을 그대로 쓴다. 누적 샘플 727,040 이 warmup 을 지났고 lr = min_lr = 5e-6 상수라 학습률은 바뀌지 않는다.
- **2차 `main2r5` (19:21, rc 0)**: 기동 직후 "Async GRPO training is already complete: current step 710 reached the effective limit of 205 steps". `async_grpo_train` 이 `max_num_steps = min(max_num_steps, max_num_epochs × len(dataloader))` 로 자르는데 (`grpo.py:4349~4362`), `len(dataloader)` 가 52,500 // 256 = 205 로 줄어 710 보다 작아졌다. 대응: `grpo.max_num_epochs=4` (4 × 205 = 820 ≥ 735). 실제 데이터 소비는 45,440 + 6,400 = 51,840 < 52,500 이라 1 에폭 안이고, `StatefulDataLoader` 상태는 샘플 단위(`samples_yielded`)라 위치가 이어진다 — gap fill 첫 task index 45,918 로 확인.
- **아찔했던 점**: rc 0 이라 P0-3 오케스트레이터가 정상 종료로 읽고 fleet 기동으로 넘어가기 직전이었다 (폴링 2분 주기, 19:28:23 수동 중단, fleet 미기동). 오케스트레이터에 "최종 ckpt `step_<final>` 이 없으면 ABORT" 가드를 넣었다.
- **3차 `main2r6` (19:29, commit `e6992924e`)**: 두 오버라이드를 더해 기동. 리플레이 버퍼 복원 221 그룹(64-배치 런이 711~713 용으로 모은 것) → 첫 256-step 용 192 그룹 gap fill. 결과는 `STATUS.md`.
- **교훈**: 프롬프트 수·GBS 를 바꿔 재개할 때는 (1) 스케줄러 플래그 (2) 에폭 클램프 (3) 데이터로더 위치 (4) 후속 자동화의 "정상 종료" 판정 네 가지를 먼저 본다. 함정 표 10-13.

## `main2r3` 가 step 647 뒤 약 1시간 멈췼다 — 낙오 궤적 1개가 엔진 1장에서 느리게 생성되는 동안 GPU 16장이 대기 (2026-10-13 🔶 저절로 풀림, 기전 미확정)

- **증상**: step 647 완료(13:30:25) 뒤 "Step 648/820" 머리글만 반복. 14:2x 에 저절로 풀려 step 648 학습이 이어졌다 (사용자가 GPU 재가동을 먼저 봄). 재시작하지 않았다.
- **멈춘 기전 (확정, `nemo_rl/algorithms/async_utils/replay_buffer.py`)**: 리플레이 버퍼는 "현재 스텝용(target weight)으로 지정된 그룹 64개가 전부" 있어야 샘플링한다.
  647 용은 63/64, 648·649 용은 64/64 로 버퍼 191/192 였고, 코드는 다른 스텝용으로 채우는 것을 금지하며 시간 제한도 없다 ("STALLING: Need 64 … only 63 are ready").
  버퍼(192 = 3 스텝분)가 차서 새 프롬프트도 나가지 않아 학습 8장·롤아웃 6장·judge 2장이 모두 0% (전력 112~126 W) 였다.
- **낙오자 (증거)**: sub1 엔진 `vllm_policy-0-4` 만 생성 토큰 누계가 늘었다 (45초 +430 = 9.6 tok/s, 60초 +1,311 = 21.8 tok/s), 나머지 5개는 0.
  GPU 4 는 약 39초 주기로 4초만 690 W 로 100% 돌고 나머지는 유휴 — 단일 시퀀스의 정상 디코드(40~65 tok/s 연속)와 다르다. 4초 버스트는 긴 문맥을 매 주기
  다시 prefill 하는 시간과 비슷하다. 후보는 (a) 멀티턴 루프가 매 턴 전체 문맥을 다시 보냄 (RL 엔진은 prefix caching 끔, D2) — 그러나 남은 행은 reasoning_gym
  (도구 없음) 이었고 sandbox 터널·reasoning_gym·judge 서버는 유휴였다, (b) vLLM 이 요청을 반복 선점·재계산 — 그러나 KV 는 거의 비어 있었다.
  확정 수단이 없었다: 엔진 서버는 `/v1/chat/completions`·`/tokenize` 만 열어 선점 지표를 못 읽고, `get_vllm_logger_metrics` 는 4개 키뿐, py-spy 는 컨테이너 ptrace 거부.
- **FlashInfer 교착(10-11)과 구별**: 그때는 엔진 1개가 SM 100%·전력 유휴로 영원히 돌았고, 이번은 느리게나마 토큰이 늘었다. 10-08 "in-flight 진척 0" 과도 다르다 (진척 0 아님).
- **빈도**: 647 스텝 × 1,024 ≈ 66만 샘플 중 1회. 턴당 32K 상한에 닿는 샘플은 매 스텝 있지만 (max_gen_tokens_per_turn max=32768) 정상 속도면 10~13분이라 스텝 안에 묻힌다.
- **대응 (사용자 판단 대기)**: ① 리플레이 버퍼에 대기 상한을 두고 넘으면 다른 스텝용 유효 궤적으로 채우거나 낙오 그룹을 버림 (본체 수정, 별도 커밋) ② 턴당 상한 축소
  ③ 정체 감시에 "스텝 무진척 + 엔진 1개만 토큰 증가" 신호 추가. 진단 명령은 `scratchpad` 의 `engine4_rate.py`·`gpu4_burst_probe.py` 방식 (액터 `get_vllm_logger_metrics` 의 `generation_tokens` 차분).

## `main2r2` 가 재개 첫 학습 스텝(step 41)에서 죽었다 — sub1 rank 2 의 NCCL all-reduce 가 `Cuda failure 2 'out of memory'` (2026-10-11 ✅ 옵티마이저 상태 재개 + 지연 생성 NCCL 통신자 버퍼; Pai 07-15 와 같은 결함 → `NCCL_MAX_NCHANNELS=16`)

**발견 경위**: `gdn_prefill_backend: triton` 으로 `ckpt/step_40` 에서 재개한 `main2r2` (12:37 기동) 가 12:52 step 41 머리글을 찍고 롤아웃 배치 1,024 개를 받아
(보상 평균 0.2715) logprob 까지 계산한 뒤, 학습(`policy.train`) 에서 12:58 에 죽었다 (rc 1). FlashInfer 교착과는 무관한 학습 노드 문제다.

**오류**: `MegatronPolicyWorker[rank=2]` (sub1, pid 2942071) 만 `torch.distributed.DistBackendError: NCCL error … unhandled cuda error … Cuda failure 2 'out of memory'`.
위치는 `finalize_model_grads → _update_router_expert_bias → get_updated_expert_bias → all_reduce(tokens_per_expert, group=tp_dp_cp_group)`
(`megatron/core/transformer/moe/moe_utils.py:1223`) — backward 가 끝난 직후, 옵티마이저 step 전이다. 다른 7 rank 는 정상이었다.
NCCL 2.30.7. 이 all-reduce 는 프로세스에서 **처음 쓰는 통신자 그룹**이라 NCCL 이 이 순간 채널 버퍼를 `cudaMalloc` 한다.

**관찰 (워커 `[GPU_DIAG] after_model_setup`, 체크포인트 로드 뒤 · 학습 전)**:

| 런 | 시작 방식 | rank 0 allocated / reserved | 다른 rank |
|---|---|---|---|
| `main2` (10-10) | iter2862 새로 시작 | 27.6 GB / 30.9 GB (rank 1) | rank 4 26.4 / 29.7 |
| `main2r1` (10-11 01:29) | `step_20` 재개 | 33.6 / 46.5 | rank 4·5 33.7~33.8 / 46.7~46.9 |
| `main2r2` (10-11 12:37) | `step_40` 재개 | 33.6 / 46.5 | **rank 2 37.4 / 52.9** (NVML used 55.5 GB, free 26.0 GB) |

- 새로 시작하면 바닥이 27 GB (R4 의 "고정 바닥 27.0 GB" 와 같다). 재개하면 Muon momentum 이 체크포인트에서 바로 올라와 allocated +6 GB, reserved +16 GB 다.
  새 런은 momentum 을 첫 옵티마이저 step 에서 지연 할당하므로, 첫 all-reduce 시점에는 아직 없다.
- R4 실측 (128K/CP8, expandable_segments) 의 peak reserved 59.5 GB 는 바닥 27 GB 위에 32.5 GB 를 더 쓴다. 재개 바닥 46.5~52.9 GB 에 이를 더하면 79~85 GB —
  rank 2 는 80 GB 를 넘는다. PyTorch 는 자기 할당이 막히면 캐시를 비우고 다시 시도하지만 NCCL 의 `cudaMalloc` 은 그런 재시도가 없어 먼저 죽는다.
- `main2r1` 의 step 21 재개가 살았던 것은 여유가 몇 GB 있었기 때문이고, 재개 뒤 통신자가 한 번 만들어지면 (step 22~40) 같은 all-reduce 는 문제가 없다.
  즉 **재개 직후 첫 학습 스텝만** 위험하다.
- rank 2 가 다른 rank 보다 6 GB 더 쓴 것은 우연이 아니다 — `main2r3` (학습 main1) 에서도 **rank 1·2 가 37.4 / 52.9 GB**, 나머지 6개는 33.6~33.8 / 46.5~46.9 GB 로
  같은 모양이다. EP8·CP8 분할에서 두 rank 가 더 큰 조각을 갖는 결정적 배치로 보인다 (어느 텐서인지는 미확인). 재개마다 이 두 rank 의 여유가 가장 작다.

**원인**: Pai `train.sh` 가 2026-07-15 에 같은 클러스터에서 확인한 결함과 같다 — "NCCL 기본 64 채널은 통신자마다 큰 GPU 버퍼를 할당한다. 재개 때는
로드된 옵티마이저 상태가 지연 생성 통신자보다 먼저 메모리를 채워 첫 collective 에서 NCCL 'out of memory' 가 난다. `NCCL_MAX_NCHANNELS=16` 이 그 발자국을
1/4 로 줄이고 스텝 시간 비용은 없다 (60.7 s vs 61.1 s, NVLink 포화 유지). 새 런은 영향 없다" (Pai `examples/alpha/train.sh:85-92`, Pai `CLAUDE.md` 07-15 행).
NeMo-RL 레시피에는 이 변수가 없었다 (`GATES.md` G5 때 "없이도 재개 OOM 은 없었다" 고 적었는데, 그때는 재개 뒤 첫 스텝의 여유가 있었던 경우다).

**대응 (사용자 승인 13:45 "승인할게 바로 실행해", 커밋 `f1321fe64` — 15:40 `f625acac4` 작성자 교정 재작성 전에는 `935270af7`, `runs.log` 의 `commit=` 은 옛 값)**: `student_rlvr1_alpha.yaml` `policy.megatron_cfg.env_vars` 에 `NCCL_MAX_NCHANNELS: "16"` 추가
(`lm_policy.py:147` → Ray runtime_env 로 학습 워커 8개에 전달; 검사기 ERROR 0 · WARN 4, 렌더링 확인). 13:47 `ckpt/step_40` 에서 `main2r3` 기동.
검증 계획: 학습 워커 `/proc/<pid>/environ` 에 변수가 있는지 · 재개 첫 스텝이 지나가는지 (NCCL 버퍼) · R1 (step 41~43 gen KL < 0.002, 마스킹 0) ·
스텝 시간이 step 21~40 과 같은지 (NCCL 채널 축소 비용). 롤아웃 노드의 vLLM 엔진에는 이 변수를 주지 않는다 (refit broadcast 는 eth0 TCP 라 채널 수와 무관).

**결과 (10-11 14:10)**: 이번 기동은 학습이 main1, 롤아웃이 sub1 에 배치됐다. 학습 워커 8개의 `/proc/<pid>/environ` 에 `NCCL_MAX_NCHANNELS=16` 확인.
**재개 첫 학습 스텝(step 41) 통과** — 13:48 첫 머리글 … 14:09 step 42 머리글. step 41: gen KL 0.0018 · 보상 0.2705 · 스텝 320 s · 학습 2,925 tok/s/GPU
(`main2r1` step 21 재개 때 2,564) · refit 거품 28.8 s. 같은 체크포인트·같은 rank 메모리 (rank 1·2 52.9 GB 예약) 에서 NCCL 버퍼 OOM 이 사라졌다.
**R1 PASS (14:17)**: step 41·42·43 gen KL 0.00177 / 0.00180 / 0.00198 · 마스킹 0 · 스텝 320 / 175 / 281 s (`GATES.md` R1 행). 두 변경 (Triton GDN prefill · NCCL 16채널) 이
정합과 처리량을 해치지 않는다. FlashInfer 교착의 재발 없음은 step 80 무렵 (이전 재발 간격 약 20스텝의 두 배) 까지 정지 없이 가야 확인된 것으로 본다.

## `main2r1` 이 step 41 배치 대기에서 멈췄다 — vLLM 엔진 하나의 EngineCore 가 GPU 100% 로 스핀, 3번째 재발 (2026-10-11 ✅ FlashInfer 0.6.13 GDN prefill 커널 교착 → `gdn_prefill_backend: triton`)

**발견 경위**: 사용자 보고 요청 (10:18) 으로 보다가 찾았다. step 40 은 04:16:40 에 끝났고 (ckpt/step_40 저장), step 41 은 6시간째 배치를 기다리고 있었다.
20분 정체 감시는 울리지 않았다 — 드라이버가 0.5초마다 "Step 41/820" 머리글과 버퍼 진단을 다시 찍어 (41,834회, 로그 92만 줄) 로그 mtime 이 계속 갱신됐다.
감시는 로그 mtime 이 아니라 스텝 번호 진척을 봐야 한다.

**관찰** (읽기만으로, Ray 작업으로 main1 컨테이너 안을 봤다):
- replay buffer 는 step 41 시작 약 3분 뒤 (04:20 무렵) 124 그룹에서 멈췄다. target 40 은 63/64, target 41 은 56/64, target 42 는 5/64. 이후 완료된 궤적 0.
- 이번 런은 롤아웃이 main1 이다. main1 GPU 5 만 사용률 100%, GPU 0~4 는 0% (policy 엔진 6개 = TP 1 × 6, GPU 6·7 은 judge TP 2).
- 엔진 6개 중 `VllmAsyncGenerationWorker` pid 1254251 의 자식 `VLLM::EngineCore` (pid 1255799) 만 상태 R, 메인 스레드가 5초에 499 틱 (코어 1개 100%), 자발적 문맥 전환 0.
  다른 5개 EngineCore 는 futex 대기. 생애 평균 CPU 도 88.8% 대 20% 로 혼자 높다. GPU 가 100% 인데 커널이 끝나지 않아 CUDA 동기화를 스핀 대기하는 모양이다.
- 오류·경고 로그 없음. vLLM 워커 로그는 모두 기동 직후 (01:3x) 가 마지막. `/proc/<pid>/{stack,syscall}` 은 권한 거부, py-spy 도 ptrace 거부 — 커널 이름은 못 봤다.
- Ray RUNNING: `NemoGym.run_rollouts` 3개 (03:56·04:02·04:08 시작, 롤아웃 배치 41·42·43), 수집기는 generation_limit_pause 로 새 프롬프트를 보내지 않는다 (버퍼 124/128 포화).
- 이번은 refit 일시정지가 아니라 생성 중에 멈췄다 (step 40 refit 28.7 s 정상 완료, version 40 궤적 5개 완료 뒤 정지). 10-08·10-10 은 일시정지에서 드러났지만 같은 상태다 —
  엔진 스텝이 끝나지 않으면 일시정지도 돌아오지 않는다.

**재발 간격**: 10-08 step 7 (첫 RLVR 런) · 10-10 step 22 (`main2`, sub1 GPU 2) · 10-11 step 41 (`main2r1`, main1 GPU 5). 노드·GPU 가 매번 다르다 → 하드웨어보다 소프트웨어 (커널·엔진) 쪽.
약 20스텝 (롤아웃 약 1,300 궤적) 마다 한 번. 820스텝 런은 이 상태로 끝까지 가지 못한다.

**추가 관찰 (10:40~11:30, 사용자 지시 "원인 분석·해결")**:
- GPU 5 는 SM 사용률 100% 인데 메모리 사용률 0%, 전력 120 W (유휴 GPU 0 은 126 W). 연산이 아니라 **깃발을 기다리며 스핀하는 커널**이다.
- 부모 액터 (`vllm_policy-0-5`) 안에서 `__ray_call__` 로 자식 `/proc` 을 읽었다 (ptrace_scope=1 은 조상만 허용): 메인 스레드 `syscall=running` (사용자 공간 스핀,
  cudaStreamSynchronize 폴링), CUDA 이벤트 스레드는 유휴. py-spy 는 부모가 띄워도 형제 프로세스라 거부됐고, ptrace 직접 호출은 분류기가 막았다.
- EngineCore 는 spawn 으로 떠서 faulthandler 가 없다 (SigCgt 에 SIGABRT 없음) — SIGABRT 로도 Python 스택은 안 나온다.

**원인 (upstream 확정, 우리 스택은 증상 일치)**: FlashInfer 0.6.13 (vLLM 0.25.1 고정 버전) 의 **SM90 GDN prefill JIT 커널 `FlatKernelTmaWarpSpecializedDeltaRule`** (`gdn_prefill_sm90`) 교착.
우리 엔진은 이 커널을 쓴다 (워커 로그 "Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128)"). decode 는 원래 Triton (`fused_recurrent_gated_delta_rule`).
- FlashInfer #3986 (2026-07-15, H100 · vLLM 0.21/0.25.0 · Qwen3.5 GDN · chunked prefill · 고동시성): 5~20분 또는 8~9시간 뒤 같은 정지. 관리자 (guangyunh-nv) 가
  `flat_collective_tma_warpspecialized_delta_rule.hpp` L959-961 의 옛 컴파일러 우회 코드를 원인으로 찍어 고쳤고 20시간 스트레스를 통과했다. **FlashInfer 0.6.15.post1 에 포함 — 0.6.13 에는 없다.**
  0 길이 시퀀스가 섞인 varlen 입력 (chunked prefill) 이 트리거다.
- FlashInfer #3329 (2026-05-14, H100 · 같은 커널): cuda-gdb 로 블록 하나가 mbarrier 대기에 멈춘 것을 확인했다. 확률적이다 (형상에 따라 0~100%).
  임시 조치 `--gdn-prefill-backend triton` 으로 0/35 정지, prefill 커널만 1.7~1.9배 느림.
- vLLM #50880 (2026-08-03, vLLM 0.25.1 · TP 1 · MoE · B300): SM 100% · 메모리 0% · 처리량 0 · EngineCore 메인 스레드 스핀 · Xid 없음 — 우리 관찰 목록과 같다. 미해결.
- 우리 관찰과의 대응: 블록 하나가 mbarrier 를 기다리면 커널은 상주 (SM 100%) 하되 메모리 접근·연산이 없고 (메모리 0%, 전력 유휴), 호스트는 동기화를 스핀한다.
  확률적 발생 (약 20스텝마다), 노드·GPU 무관. 10-10 의 "일시정지 무응답"도 같은 상태다 — 엔진 스텝이 끝나야 일시정지가 돌아온다.

**대응 (2026-10-11, 사용자 지시 "정확하게 원인 분석을 하고 해결해")**: `student_rlvr1_alpha.yaml` `vllm_kwargs.gdn_prefill_backend: triton` — FlashInfer 커널을 Triton/FLA
`chunk_gated_delta_rule` 로 바꾼다 (vLLM `arg_utils.py:730` → `additional_config`, `qwen_gdn_linear_attn._resolve_gdn_prefill_backend`). Triton 경로는 블록 간 mbarrier 파이프라인이 없다.
비용은 prefill 커널만 1.7~1.9배 — 이 워크로드는 프롬프트 평균 240 토큰 · 생성 8K 라 롤아웃 시간에 거의 안 보인다.
검증: 재개 첫 3스텝 gen KL < 0.002 (R1 기준) · 마스킹 0 · 엔진 로그 "Using Triton/FLA GDN prefill kernel (requested=triton)".
FlashInfer 0.6.15+ 로 올리는 것은 vLLM 0.25.1 의 고정 버전·JIT 캐시 패키지 (`flashinfer_jit_cache 0.6.13+cu130`) 와 어긋나 venv 재구축 (E1~E3) 이 필요 — 보류.
`main2r1` 은 중단하고 `ckpt/step_40` 에서 `main2r2` 로 재개한다. 정체 감시는 로그 mtime 이 아니라 스텝 번호 기준으로 바꿨다.

## STEM 본 런 `main2` 가 step 22 refit 에서 멈췄다 — vLLM 엔진 하나가 생성 일시정지에 답하지 않음 (2026-10-10, 10-08 7스텝 정지의 재발)

**발견 경위**: 정체 감시(30분)가 23:25 에 걸렸다. 드라이버 로그는 22:55:42 이후 한 줄도 없었다. 오류·경고도 없었다.

**관찰** (런을 멈추기 전, 읽기만으로):
- step 22 의 학습은 끝났다. main1 학습 GPU 8장은 0% 였다. 드라이버의 print 는 flush 하지 않는 것이 있어 로그 마지막 줄 ("Computing advantages") 은 실제 위치가 아니다.
- Ray 상태 API 에서 `AsyncTrajectoryCollector.prepare_for_refit` 와 `VllmAsyncGenerationWorker.pause_generation_async` 가 34분째 RUNNING 이었다.
  refit 전에 vLLM 엔진 6개에 `pause_generation(mode="keep")` 을 보냈고, 하나가 돌아오지 않았다 (`nemo_rl/models/generation/vllm/vllm_worker_async.py:1648`).
- sub1 GPU 8장 중 GPU 2 만 사용률 100% 이고 7장은 0% 였다. 롤아웃 수집도 690/1024 에서 함께 멈췄다.
- sub1 의 vLLM HTTP 포트별 ESTABLISHED 연결은 160 · 134 · 39 · 36 · 34 · 33 이었다. vLLM 워커 로그는 모두 기동 직후 (18:5x) 가 마지막이었다.
- py-spy 는 이번에도 ptrace 제한으로 "Permission Denied" 였다. 엔진 내부 스택은 보지 못했다.

**해석 (미확인)**: 10-08 사고와 증상이 같다 (엔진 하나만 GPU 100%, 진척 0, 오류 없음). 그때 이식한 원인 후보 수정 (교차 스레드 AsyncLLM · 문맥 초과 무응답) 뒤에도 재발했다.
GPU 를 100% 쓰면서 진척이 없으므로 끝나지 않는 GPU 연산 쪽이 더 유력하다. 일시정지는 엔진의 현재 스텝이 끝나야 돌아온다.

**대응**: 사용자 결정 (2026-10-10 23:35 무렵) 으로 중단하고 `ckpt/step_20` 에서 재개한다 (G7 경로, 태그 `main2r1` — 같은 태그는 `main2.log` 를 덮어쓴다). step 21~22 는 버린다.
중단은 2026-10-11 01:15:09 (rc 134, 사용자가 `kill -TERM` 실행 — Claude Code 자동 권한 분류기가 중단·기동 명령을 막았다). 정지 22:55 → 중단 01:15, GPU 16장 유휴 2시간 20분.
중단 뒤 런 액터 0, 멈춘 엔진의 GPU 2 점유도 풀렸다 (judge GPU 2장만 남음 — 실행기가 정리).
정체 감시를 20분으로 줄인다. 원인 조사는 재개 뒤 GPU 를 쓰지 않는 방법으로 병행한다 (upstream vLLM 의 같은 증상 수정 검색).

## J1 보충 j1c — rdkit 예/아니오 행이 맞는 답에 0 점 · 재판정 성공의 2/3 는 같은 답의 판정 뒤집힘 (2026-10-10 rdkit ✅ 수정 · 재판정 끔, 결정 27)

- **측정**: j1c (judge 128 + rdkit 64 행, W&B 오프라인 표, `tools/analyze_gym_full_results.py`) 의 첫 수집분 — equivalence 352 · ns_tools 368 · rdkit 304 표본. 표 파일은 같은 결과를 두 번씩 담는다 — 중복을 빼고 센 값이다 (처음 보고한 수치는 2배였다, 10-10 18:40 정정).
  J1 기준은 모두 충족했다 (판정 파싱 실패 0/1,129, 재판정 발생). 수집을 마친 17:24 에 중단했다 (rc 134 는 의도한 중단).
- **rdkit 예/아니오 행 채점 결함 (alpha 플러그인)**: property_type `bool` · `presence` 행(블렌드 172행)은 "Does this molecule …?" 를 묻고 정답은 1/0 인데,
  형식 예시가 `((42))` · `\boxed{42}` 라 모델은 `((No))` 로 답한다. 플러그인이 정수만 읽어 맞는 답도 0 점이었다 (예/아니오 표본 48개 중 맞는 답 24개).
  → 이 행만 yes · true → 1, no · false → 0 으로도 읽는다 (개수 행은 정수만). 단위 테스트 32건 PASS (기존 17 + 새 15, mcqa Gym venv `-o asyncio_mode=auto`).
  j1c 실제 출력 재채점: 예/아니오 정답 4 → 28 /48 (0 → 1 로 바뀐 24개 모두 이 행), 정수 행 11/256 그대로. rdkit 보상 4.9% → 12.8%.
  기록 보상과 옛 채점기 재채점은 303/304 일치 — 남은 1개는 추출이 정답과 같은데 기록 보상 0 (원인 미확인 — NeMo-RL 보상 감점으로 추정).
- **rdkit 은 대부분 생성 상한에 잘린다**: 304 표본 중 203 (67%) 이 reasoning 중 32K 에서 끝났다 (`status=incomplete`, 최종 답 없음). 끝난 표본도 출력 중앙값 23K 토큰.
  SMILES 고리 · 작용기 세기에서 생각이 끝나지 않는 모델 능력 문제다 — 채점 결함이 아니다. rdkit 그룹 대부분은 학습 신호가 없다 (블렌드 4.3%).
- **재판정 (결정 25) 의 실제 동작**: 0.5 보상 39개 중 **잘린 추출 복구는 13개뿐**이고, 26개는 첫 판정에 보낸 추출문이 이미 최종 답 전체였다 —
  같은 답을 응답 전체 문맥과 함께 다시 물어 judge 가 `[[A=B]]` 로 뒤집은 것이다. 표본에는 `A^{1}` 를 `A^{-1}` 로 읽어 준 경우 · 물리적으로 다른 설명을
  같다고 본 경우가 있다. judge 표본의 3.6% (블렌드 전체 약 1.1%) 가 반 점을 받는다. → **재판정 끔** (사용자 결정 2026-10-10, `RL_PLAN.md` 결정 27). 잘린 추출 복구 13개도 함께 잃는다. 10-10 17:32 기동한 본 런 `main` 은 켠 상태로 돈다.
  판별은 추출문 뒤에 닫는 문자만 남는지로 한다 (`analyze_gym_full_results.py` `rescue_kind`).
- **재판정 0.5 표본 수작업 감사 (2026-10-10 18:30, 사용자 요청 "재판정이 학습 잡음인지")**: j1c 의 0.5 보상 39개 (고유 37) 를 질문 · 정답 · 모델 답으로 직접 판정했다.
  기준선은 첫 판정이 맞다고 본 표본 40개 (고유). 결과 `results/alpha/teacher_stem/j1c/rescue_audit.json`. 판정자 1인 · 답 앞부분만 본 표본이 있어 근사치다.

  | 묶음 | 맞음 | 부분 (필수 요소 누락) | 오답 | 모호 | 형식 위반 |
  |---|---|---|---|---|---|
  | 재판정 0.5 전체 (39) | 16 (41%) | 15 (38%) | 2 | 4 | 2 (최종 답이 `**X**` 그대로) |
  | └ 판정 뒤집힘 (26) | 9 (35%) | 12 | 2 | 1 | 2 |
  | └ 잘린 추출 복구 (13) | 7 (54%) | 3 | 0 | 3 | 0 |
  | 기준선: 첫 판정 1 (판정 가능 32) | 28 (88%) | 4 | 0 | 0 | 0 |

  재판정 보상은 첫 판정 보상보다 정밀도가 크게 낮다 (분명히 맞음 41% 대 88%). 부분 정답에 반 점을 주고, 형식을 어긴 답에도 준다.

## judge 가 런 뒤 GPU 를 잡은 채 남는다 · J1 이 judge 판정 기록을 남기지 않았다 (2026-10-10 ✅ 실행기 순서 수정, j1c 로 보충)

- **증상 1**: j1b (rc 0, 16:19) 뒤 main1 GPU 6·7 에 75 GB 씩 남았다. 살아 있는 Ray 액터는 `LocalVLLMModelActor` · `EngineCoreActor` · `RayWorkerProc` 2개와
  배치 그룹 `judge_model_dp_rank_0` 뿐이었다 (NeMo-RL 런 액터 0). 실행기가 GPU 점유 검사 → Gym 서버 정리 순서라 다음 기동이 `BUSY_GPUS=2` 로 막힌다.
- **원인 1**: judge(`local_vllm_model`)의 vLLM 은 Gym judge 서버 프로세스(`python app.py`)가 띄운 Ray 액터다. Gym 서버는 별도 Ray 작업이라 드라이버가 끝나도 남고
  (2026-10-08 항목), judge 서버는 GPU 를 쥔 첫 Gym 서버다.
  → 실행기 순서를 바꿨다: 살아 있는 NeMo-RL 런 액터가 0 일 때만 (`runs/gpu_check.py` `NRL_RUN_ACTORS`) `gym_cleanup.py kill` → GPU 점유 검사 (60 초까지 재시도).
  런 액터가 있으면 정리하지 않고 기동을 멈춘다. 실측: sub1 Gym 서버 15개를 정리하자 GPU 가 10 초 안에 풀리고 남은 액터 0.
- **증상 2**: J1 판정 기준 중 "judge 판정 파싱 실패 ≤ 2%" · "재판정이 실제로 일어남" 을 j1b 산출물로 잴 수 없었다.
- **원인 2**: `env.should_log_nemo_gym_responses: true` (부모 레시피) 면 NeMo-RL 이 `train_data_step*.jsonl` 덤프를 건너뛰고, Gym 전체 결과는
  `logger.wandb.log_nemo_gym_full_result_tables` 를 켠 W&B 표로만 남는다 (`grpo.py` `_should_log_nemo_gym_responses` · `utils/logger.py:101`). 게이트는 W&B 를 끄고,
  부모의 `metric_allowlist` 도 표를 거른다. TensorBoard 의 agent 별 지표는 응답의 숫자 필드만 담는데, judge 응답에는 판정 · 재판정을 나타내는 숫자 필드가 없다.
  → 보충 스모크 j1c: `EXTRA_ENV="WANDB_MODE=offline"` (업로드 없음) + `logger.wandb.metric_allowlist=null` + `++logger.wandb.log_nemo_gym_full_result_tables=true`,
  smoke_v3 의 judge 행 128 + rdkit 행 64 (`teacher_stem_smoke_v3_j1c.jsonl`) 3스텝. `tools/analyze_gym_full_results.py` 가 오프라인 표에서
  파싱 실패 · 재판정 · rdkit 추출 실패를 센다. 본 런(820 스텝)은 표를 켜지 않는다 — 스텝당 1,024 개 전체 응답(평균 생성 17K 토큰)이라 크다.

## J1 첫 기동 실패 — ns_tools `sandbox_port` 타입 · judge Gym venv 의 torch CUDA 불일치 (2026-10-10 ✅ 둘 다 수정, j1b 재기동)

- **증상**: J1 (`teacher_stem` case `j1`, 14:47) 이 Gym 기동 중 rc=1 로 끝났다 — `RuntimeError: Process ns_tools finished unexpectedly!`
  (`ValidationError: NSToolsConfig sandbox_port — Input should be a valid string, input_value=6000`). 판정 분할 본체 수정은 의도대로 동작했다
  (롤아웃 노드 GPU 0~5 vLLM, 6·7 은 judge 몫으로 비움 — "2 GPUs per inference node left free for NeMo Gym GPU services").
- **원인 1**: 레시피가 `sandbox_port: 6000` (정수) 을 줬다. Gym 서버 설정은 기동 때 각 서버 venv 의 pydantic 클래스로 검증되므로 레시피 검사기가 보지 못했다.
  → `sandbox_port: "6000"` (`40a392280`). 검사기에 이 타입 검사를 넣었다.
- **원인 2 (같은 기동에서 발견)**: judge 서버(`local_vllm_model`)의 Gym venv 는 이번에 처음 만들어졌다. 그 서버의 `pyproject.toml` 은
  `[tool.uv.pip] torch-backend = "auto"` 라 uv 가 드라이버(535, CUDA 13.2 는 forward-compat)를 보고 `torch 2.11.0+cu129` 를 골랐는데
  `vllm 0.25.1` 은 cu13 빌드라 `import vllm` 이 `libcudart.so.13` 에서 죽는다 (NeMo-RL 본체도 같은 이유로 `pytorch-cu130` 인덱스를 고정한다, `pyproject.toml:113`).
  ns_tools 가 먼저 죽어 이 오류는 드러나지 않았지만, 설치가 중간에 끊긴 venv 는 `skip_venv_if_present` 로 다음 기동에 그대로 쓰인다 (Gym `cli/env.py:522-530` 이 경고하는 경우).
  → 끊긴 venv 를 `.venv.broken-cu129-20261010` 로 옮기고 Gym 과 같은 명령에 `UV_TORCH_BACKEND=cu130` 만 더해 다시 만들었다 (33 s, uv 캐시):

  ```bash
  cd 3rdparty/Gym-workspace/Gym/responses_api_models/local_vllm_model
  V=$NRL_ROOT/gates/gym_smoke/gym_venvs/responses_api_models/local_vllm_model/.venv
  export UV_CACHE_DIR=$NRL_ROOT/uv-cache UV_PYTHON_INSTALL_DIR=$NRL_ROOT/uv-python UV_TORCH_BACKEND=cu130 PATH=$NRL_ROOT/bin:$PATH
  uv venv --seed --allow-existing --python 3.13.14 $V && source $V/bin/activate \
    && uv pip install '-e .' 'ray[default]==2.56.1' 'openai==2.44.0'     # head_server_deps = 드라이버의 ray · openai 버전
  ```

  검증: `torch 2.11.0+cu130` · `vllm 0.25.1` · `from vllm.entrypoints.openai.api_server import run_server` OK.
- **기동 전 검증**: 병합한 ns_tools · judge_model 설정을 각 서버 venv 에서 Gym 설정 클래스(`NSToolsConfig` · `LocalVLLMModelConfig`)로 검증해 둘 다 OK,
  정수 포트 대조는 같은 오류를 재현했다. Gym 이 기동에서 만드는 서버 venv 는 새 서버를 처음 쓸 때 위처럼 따로 만들어 확인한다.

## Science-v1 정답이 자기 `output_regex` 에서 잘린다 — STEM 블렌드 636행 (2026-10-10 ✅ 교체 + 재판정 켬)

- **발견**: P0-4 judge 검증 중. Science-v1 행은 최종 답을 감쌀 형식(`(Answer: …)` · `((…))` · `[Answer: …]` 등)을 지시하고, Gym 은 그 행의
  `template_metadata.output_regex` 로 마지막 일치를 꺼내 judge 에게 보낸다 (`equivalence_llm_judge/app.py:144-200`). 정규식이 비탐욕(`.+?`)이라
  **첫 닫는 문자에서 멈춘다.** 정답 자체에 그 문자가 있으면 정답과 같은 표기로 쓴 맞는 답도 조각만 judge 에게 간다.

  | 정답 | judge 가 받는 것 |
  |---|---|
  | `…chain rule to \(U(N,T,V)=U(z,T,V)\).` | `…chain rule to \(U(N,T,V` |
  | `\([PXP,P]=i\hbar P^{2}=…\)` (`Answer is […]`) | `\([PXP,P` |
  | `\(U = \dfrac{m g h}{2}\) (because … at \(h/2\)).` (`((…))`) | `… at \(h/2\` |

- **실제 학습 경로에서 그대로다**: Gym 코드의 구제 장치 두 개(정답 120자 초과면 추출 생략 · 추출 판정 실패 시 응답 전체로 재판정 0.5점)는
  파이썬 기본값으로는 켜져 있지만 `equivalence_llm_judge.yaml` 이 끈다 (`null` · `false` · `0.0`). ns_tools 행도 행 전체를 equivalence judge 로
  넘겨 같은 경로를 탄다 (`ns_tools/app.py:437-441`). 정답을 요청 형식 그대로 넣은 탐침 60개 중 보상 14개 (`$NRL_ROOT/gates/p04_judge/truncation_probe.json`, 보상 0/1 만 — 재판정 꺼짐과 일치).
- **규모** (`teacher_stem_v1.jsonl` Science-v1 7,909행, `measure_judge_p04.gold_regex_defect`): 잘림 **636행** (python 도구 421 · 주관식 215).
  처음 집계한 662행 중 26행은 결함이 아니었다 — 중괄호가 너무 깊어 `\boxed{}` 정규식이 매치되지 않는 25행은 Gym 이 응답 전체를 판정하고, `400 J**.` 1행은 `400 J` 로 같다.

  | 원인 | 행 | 모델이 피할 수 있나 |
  |---|---|---|
  | `(Answer: …)` 안의 문장 괄호 | 257 | 문장을 바꾸면 |
  | `(Answer: …)` 안의 LaTeX `\)` | 157 | `$…$` 로 쓰면 |
  | `(Answer: …)` 안의 함수 괄호 `f(x)` · `U(N,T,V)` | 52 | 거의 불가 |
  | `[Answer: …]` · `Answer is […]` 안의 `]` (`\]` · `[A,B]` · 농도 `[A]`) | 77 | 거의 불가 |
  | `((…))` 안의 `))` | 63 | 일부 |
  | `**…**` 안의 굵은 글씨 · `\|\|…\|\|` | 29 · 1 | 쉬움 |

- **영향**: 0점이 확정되지는 않는다 — 모델이 닫는 문자를 피하면 보상을 받는다. 그래서 이 행의 기울기는 정답성보다 "괄호·LaTeX 를 피하라"를 가르치고,
  피할 수 없는 행(`f(x)` · `[A,B]`)은 늘 0 에 가깝다. 정답에 닫는 문자가 없는 행도 모델 답에 들어가면 똑같이 잘린다 — 데이터 교체로는 막지 못한다.
  NVIDIA 도 이 행들을 Ultra 에 썼지만 (`used_in: ultra_v3`) 그때의 judge 설정은 모른다.
- **수정 (사용자 결정 2026-10-10, `RL_PLAN.md` 결정 25)**:
  1. 636행을 같은 agent · 분야 · 정답 형식의 결함 없는 Science-v1 행으로 교체 — `teacher_stem_v2.jsonl` · `v2_val` (6행) · `smoke_v3` (16행),
     자리 · 행 수 · 비율 그대로 (`tools/fix_stem_sci_regex.py`). 교체 후보 2,609개는 벤치 12,612문항과 오염 검사 0건.
     독립 검증: 바뀐 줄 = 잘림 줄 (636/6/16) · 교체 행 = 원천 행 · agent · 분야 · verifier 분포 동일 · 세 파일 간 겹침 0 · D1 OK · 최대 프롬프트 9,352 토큰.
  2. 레시피 `teacher_stem_alpha.yaml` 에 `check_full_generation_on_fail: true` · `reward_if_full_generation_succeeds: 0.5` — 모델 답 쪽 잘림을 살린다.
     정규식이 없는 행(Ultra reasoning · ExamQA)에는 걸리지 않는다. judge 호출은 실패한 Science-v1 응답마다 1회 늘어난다 (스텝당 최대 약 150회).
     위험: 여러 답을 늘어놓은 응답이 전체 판정에서 통과할 수 있다 (상한 0.5) — J1 · 첫 스텝들에서 재판정 횟수와 0.5 보상 표본을 본다.
- **검사기**: `check_alpha_recipe.py` 가 데이터를 받으면 equivalence judge 로 채점되는 행의 정답 잘림을 ERROR, 재판정 꺼짐을 WARN 으로 낸다 (v1 ERROR 636·6 · v2 ERROR 0 · 재판정 끈 대조 WARN).

## bf16 가중치에 갱신이 반영되지 않는다 — lr 1e-6 도구 사용 teacher 의 보상 평탄 (2026-10-08 ✅ lr 3e-6 재시작, 10-09 반영 계수 0.33 확인)

- **증상**: `teacher_tool_alpha.yaml` (Muon lr 1e-6) 런의 보상이 42스텝 동안 평탄했다. 1~10스텝 평균 0.481, 31~40스텝 평균도 0.481 이다
  (추세 10스텝당 +0.0008 ± 0.0057). 환경 3종이 모두 평탄했다. 정합 지표는 정상이었다 (gen KL 0.00134 · 마스킹 0 · 잘림 0.5% 이하).
- **학습 경로 점검 (버그 없음)**:

  | 단계 | 결과 |
  |---|---|
  | 보상 채점 | step 50 리플레이 버퍼 120그룹 1,920샘플을 데이터셋 `expected_action` 과 대조. 보상 1 인 886개는 모두 도구 이름이 맞다. 인자까지 같은데 0 인 경우는 0건 (인자는 설계상 단어 Jaccard 비교) |
  | 학습 신호 | 그룹 192개 중 성공·실패가 섞인 그룹 153개 |
  | advantage | 최댓값 3.6148 = 16개 중 2개 성공 그룹의 LOO 정규화 해석값 |
  | 학습 토큰 | 스텝당 469K = 생성 토큰 전부 (프롬프트 제외) |
  | 옵티마이저 | 학습 파라미터 전부 상태 있음. 라우터는 동결돼 시작점과 비트 단위로 같다 |
  | fp32 갱신 | step 40→50 이 Muon 최대치(0.2 × lr × 스텝)의 62~94%. 방향은 momentum 반대 (하강) |
  | 저장·refit | bf16 = round(fp32 master) 100%. refit 매 스텝 28~30 s |

- **원인**: 시작점(HF iter2862) 대비 50스텝 누적 갱신 중 bf16 가중치에 반영된 것은 약 12% 다 (투영 계수 0.10~0.13). 바뀐 원소는 4.4~4.9% 다.
  시작 가중치가 bf16 HF 체크포인트라 fp32 master 가 bf16 격자점에서 출발한다. 누적 갱신이 반올림 경계를 넘어야 bf16 값이 바뀐다.
  경계는 가중치 0.025 근처에서 ulp/2 = 6e-5 이고, 스텝당 Muon 갱신 RMS 는 0.2 × lr = 2e-7 이다. 바뀐 원소 비율(4.42%)과 경계를 넘은 원소 비율(4.40%)이 같다.
  학습 forward 와 vLLM refit 이 모두 bf16 을 쓰므로 정책이 거의 그대로였다. 2스텝 묵은 롤아웃의 gen KL 이 같은 가중치 게이트값과 같다 (2스텝 드리프트 < 1e-4).
  norm·A_log 처럼 값이 큰 파라미터는 경계까지 수천~수만 스텝이 걸린다.
- **대응**: lr 3e-6 (사용자 결정 2026-10-08, `RL_PLAN.md` 결정 22, `b3115c226`). 같은 방향 1차 추정으로 누적 갱신이 3배면 반영 계수 0.34, 같은 스텝 실제 반영량은 약 8.5배다 (8배면 0.71).
  1e-6 런은 55스텝을 마치고 56스텝 중에 멈췄다 (23:23). 체크포인트는 `results/alpha/teacher_tool/ckpt_lr1e6_main/` (step_40·50) 에 보관했다가 10-09 검증 뒤 지웠다.
- **검증 도구**: `tools/measure_bf16_delivery.py <ckpt>/step_N <hfmodel>` (CPU 11 s). 1e-6 런 step_50 에서 위 수치를 재현한다.
- **검증 결과 (2026-10-09, lr 3e-6 런 `lr3e6`)**: 예측대로다. 보상 이득은 작다.

  | 지표 (step 50) | lr 1e-6 | lr 3e-6 |
  |---|---|---|
  | 반영 계수 (텐서 5개) | 0.10~0.13 | 0.30~0.36 (예측 0.34) |
  | 바뀐 원소 | 4.4~4.9% | 9.5~14.3% |
  | 라우터 (동결 대조) | 0 | 0 |
  | 짝지은 보상 차이 11~50스텝 (3e-6 − 1e-6) | — | +0.0088 ± 0.0028 (40스텝 중 26 양수) |
  | gen KL · 마스킹 · entropy (31~50스텝) | 0.00134 · 0 · 0.763 | 0.00135 · 0 · 0.764 |

  두 런은 seed 42 로 50스텝 모두 프롬프트가 같아 스텝끼리 짝지었다. 같은 스텝 실제 반영량은 평균 기준 약 8.7배다 (예측 8.5배).
  보상 차이는 10스텝 구간별로 +0.012 · +0.001 · +0.012 · +0.010 이고 커지는 추세는 아직 없다 (10스텝당 +0.002 ± 0.002).
- **정정**: 처음에는 "Muon 1e-6 = AdamW 1e-6 이라 Ultra teacher(Adam 2.5~3e-6)의 1/2.5~1/3" 이라고 보고했다. 그런데 이 런에서 Adam 으로 학습되는 output layer 는
  스텝당 0.10 × lr, Muon 행렬은 0.2 × lr 움직였다. Ultra 와의 갱신 크기 차이는 1.5배 정도일 수 있다. lr 근거는 Ultra 비교가 아니라 반영률 실측이다.
- **교훈**: 보상이 평탄하면 정합 지표만 보지 말고 체크포인트로 반영률을 잰다. RL lr 은 bf16 해상도 대비 갱신 크기로도 본다.

## STEM 블렌드의 rdkit 행은 Gym 0.6.0 에 서버가 없고, Science-v1 도구 행은 ns_tools 에 채점기가 등록돼 있지 않다 (2026-10-08 ✅ 플러그인·레시피·검사기)

- **발견 경위**: STEM 레시피를 쓰면서 블렌드의 agent 마다 Gym 설정을 찾았다. `rdkit_chemistry_agent` (2,262행, 4.3%)는 Gym v0.6.0 `3045a793` 어디에도 없다 — Ultra 블렌드에만 행이 있다.
  첫 RLVR 런은 이 환경을 쓰지 않아 드러나지 않았다. STEM judge 부분을 만들면서 Science-v1 python 도구 행의 `verifier_type: equivalence_llm_judge` 도 찾았다.
  `ns_tools` 는 `verifiers` 에 없는 채점기를 `ValueError("Unknown verifier")` 로 거부한다 (`resources_servers/ns_tools/app.py` verify). 기본 설정에는 math_with_judge 만 있다.
  둘 다 런을 띄워 롤아웃이 돌아야 드러나는 실패다.
- **대응**: rdkit 채점기를 alpha Gym 플러그인 `gym_plugins/resources_servers/rdkit_chemistry` 로 만들었다. 정답이 모두 정수라 지시한 형식(`\boxed{N}` 또는 `((N))`)의 마지막 값과 일치하면 1 이다 (테스트 17건).
  STEM 레시피가 `ns_tools.verifiers.equivalence_llm_judge` 를 등록한다. `check_alpha_recipe.py` 가 데이터 행의 agent·verifier_type 을 Gym 설정과 대조한다 — 음성 대조에서 rdkit 설정을 빼면 2,298행, verifier 를 빼면 5,301행을 ERROR 로 잡는다.
- **교훈**: 블렌드를 바꾸면 레시피 검사기를 데이터 경로와 함께 다시 돌린다. Ultra 블렌드 행이라고 우리 Gym 버전에 서버가 있는 것은 아니다.

## Code·Math 1단계 `s1r5` 가 step 205 부터 롤아웃·학습 정책 불일치로 무너졌다 (2026-10-16, 사후 분석 — CPU 재현으로 기전 확인)

- **증상** (STATUS 2026-10-16): DAPO 길이 감점으로 잘림 0.74 → 0 · 생성 26.7K → 6K · 보상 0.12 → 0.26 (step 151~175) 까지 간 뒤, 길이 재증가 (173) → think tag 형식 오류 (185~) → `policy_kl_error` 0.002 → 0.05~0.08 · threshold 2 마스킹 시퀀스 최대 39% (205~) → grad norm 0.3~0.6 → 보상 0.17 로 하락. 감점은 step 115 부터 어떤 샘플에도 걸리지 않았다.
- **확인된 사실 (CPU 분석, 보존 ckpt `ckpt_keep/step_200~280` · TensorBoard)**:
  - KL 두 방향의 비 (policy/gen) 가 1.0 → 2.1 (176) → 5 (178) → 6~25 (205~). 마스킹 수는 policy KL (r 0.96) · mult error (0.95) · TIS 범위 밖 (0.67) 과 함께 움직이고 think tag 오류와는 0.18. 시퀀스 하나에 Δlogp ≈ −10 인 토큰 하나면 마스킹되므로, "시퀀스 39% 에 학습기가 거의 불가능하다고 보는 토큰이 섞였다" 가 정확한 서술이다.
  - 리플레이 버퍼의 생성 샘플(step 200·230·282 각 약 2,200개)은 정상: 반복 루프 0.5% 이하, `routed_experts` 기록 100% 온전, 샘플 토큰 평균 logprob −0.8 → −1.0, logprob < −5 토큰 2% → 3%. `</think>` 중복은 붕괴 전 step 200 (8.6%) 이 가장 많았고 마스킹과 무관.
  - 5 step 간 파라미터 이동량 (‖Δθ‖/‖θ‖, DCP 직접 로드)은 200→205 6.1e-4 ~ 275→280 6.6e-4 로 붕괴 전·중·후가 같다. 라우터 0 (동결 확인), norm ≈ 0. **정정 (2026-10-16 12:40)**: 재학습 `teacher_codemath2` 의 정상 구간 10→15 (lr 은 이미 5e-6) 는 9.4e-5 로 **6.5배 작다**. Muon 은 모멘텀을 직교화하므로 걸음 크기가 기울기 크기에는 둔감하지만 유효 랭크에는 비례한다 — 잡음이 많은 고랭크 기울기일수록 걸음이 커진다. 따라서 s1r5 는 step 200 에 이미 초반의 6.5배로 걷고 있었고, 신호가 희소·손상될수록 걸음이 커지는 되먹임이 성립한다. 재학습 추적 결과 (2026-10-18): 25→30 2.3e-4 → 100→105 4.8e-4 → 200→205 6.0e-4 → 275→280 6.3e-4 로 **정상 런도 같은 값에 도달** — 걸음 크기는 학습 진행에 따른 자연 증가이며 붕괴를 가르는 지표가 아니다 (H2 최종 기각). 붕괴를 가르는 것은 같은 걸음에서 토큰 확률이 얼마나 변하는가(민감도)다.
  - 기각: 투기 디코딩(꺼짐) · 2 에폭 재방문(142~170 깨끗) · 길이 자체(25K 구간 KL 0.0019) · refit 실패(57회 정상, 점진 상승) · 형식 오류(증상) · 생성기 퇴행 · 라우팅 기록 누락 · 파라미터 이동 급증.
- **남은 가설**: 정책이 "같은 크기의 작은 가중치 변화(또는 엔진 수치 차이)가 샘플 토큰의 logprob 를 크게 바꾸는" 민감한 영역으로 들어갔다 — GDN 재귀 상태가 긴 시퀀스에서 작은 파라미터 차이를 증폭하는 경로가 유력 (10-06 의 "오차가 생성 위치를 따라 커짐" 과 같은 기전, 이번엔 수치가 아니라 민감도). 감점이 만든 급격한 길이 붕괴(entropy 최저 0.75, 발생 시점 일치)가 그 영역으로 밀어넣은 것으로 본다 (사용자 가설의 정밀화).
- **결정적 실험 (GPU 필요)**: ckpt_230 의 on-policy R1 게이트 (같은 가중치로 샘플링 → 학습기 logprob, 8-GPU 1노드 약 1시간). KL ≈ 0.002 면 stale 생성기 × 민감도, 0.07 수준이면 엔진 × 민감도. 덤프 위치별 KL 로 "뒤쪽 토큰에서 커지는지" 를 함께 본다. 실행 시점은 재학습(`teacher_codemath2`) GPU 창에 맞춰 결정.
- **CPU 재현 (2026-10-16 10:00~12:20, GPU 없이)**: 보존 ckpt 200·225·230 을 `tools/export_rl_hf.sh` 로 HF 반출(CPU, 3~8분) → 시스템 python(transformers 4.57, GDN torch 대체 경로, `use_cache=False` 금지·스레드 8 이하가 아니면 segfault) 으로 리플레이 버퍼 샘플을 채점. 스크립트 `$JOBTMP/pm/score_seqs_hf3.py`(자체 라우팅 / 기록 `routed_experts` 를 HF MoE 에 강제 재생) · `hf4.py`(라우팅 불일치율). 결과:
  - **step 200**: on-policy(v200) 극단 토큰 0. stale(v197, 3 step 전) 은 자체 라우팅에서 |Δ|>5 토큰 3개·마스킹 1/6 이지만 **기록 라우팅을 재생하면 전부 사라짐** (k3 3.58 → 0.0018). 즉 그 시점의 불일치는 전부 MoE 라우팅 뒤집힘이고 R3 가 막아 주던 것이다.
  - **step 230**: on-policy(v230) 는 재생으로 깨끗 (0/6). stale(v227) 은 **재생해도 3/6 마스킹** (k3_pol 50 · 1.9 · 19). 같은 v227 샘플을 **2 step 전 가중치 HF@225** 로 채점해도 재생 상태로 3/6 마스킹 (k3_pol 2565 · 10.5 · 1.1) — 시간 양방향으로 2~3 step 떨어진 가중치가 특정 토큰 확률을 10 nats 이상 다르게 본다.
  - 극단 토큰 위치는 어긋난 전문가 수가 평균의 4~15배인 **라우팅 연쇄 뒤집힘 지점**이지만, 전체 뒤집힘 빈도(stale 기준 토큰당 5~7)는 200 과 230 이 같다. 위치별 |Δ| 는 평탄 (GDN 누적 오차 아님).
  - 극단 토큰은 특수 토큰이 아니라 보통 텍스트(`?`·`But`·` points`·` Takah`[ashi]·`holders`)이고, 흩어진 희귀 토큰(` %#`·`aneous`·`سر`, 생성 p 1e-3~1e-5) 뒤의 문맥에 자주 있다.
- **기전 (확인된 범위)**: 파라미터 걸음은 일정한데 **토큰 확률 공간에서의 step 당 변화가 특정 문맥에서 10 nats 이상**으로 커졌다 (정책의 출력 민감도 상승). async 는 나이 1~2 의 샘플을 R3 재생으로 학습하므로, 그 샘플의 희소 토큰이 현재 가중치에서 "불가능" 이 되어 threshold 2 마스킹(최대 39%)·TIS 절단·유효 토큰 감소(grad norm 10배)로 이어지고, 손상된 신호가 드리프트를 더 키웠다. 민감도 상승의 유발 조건은 감점이 만든 급격한 분포 이동(길이 26K → 6K, entropy 최저 0.75 뒤 0.9~1.0 으로 반등, 희귀 토큰 비율 2% → 3.4%) 이다. 생성 중 refit(`in_flight_weight_updates: true`, 상태 재계산 없음)이 섞인 상태를 만들 가능성은 남지만, 궤적이 refit 을 넘는 비율(p95 궤적 시간/step 시간)은 71~100 구간 2.1배·붕괴 구간 1.3~1.5배·STEM 1.2~1.7배라 그것만으로는 설명되지 않는다 (GPU 창에서 `in_flight_weight_updates` 끄고 마스킹 비교로 확정 가능).
- **교훈**: (1) 감시 지표에 `policy_kl_error`·마스킹 수·KL 두 방향의 비를 넣는다 — gen KL 만 보면 0.004 로 평온해 보인다 (cron 에 반영, 2026-10-16). (2) 보상 설계를 런 중간에 바꾸지 않는다; 바꾸면 세기는 논문 상대값(0/1 보상이면 감점 0.5)으로, 처음부터. (3) 드리프트가 빨라지는 구간(entropy 급변·길이 급변)에서는 staleness 를 1 로 줄이거나 lr·KL 앵커로 속도를 제한한다 — Muon 에서는 grad norm 이 아니라 ‖Δθ‖(체크포인트 쌍으로 측정)가 걸음의 지표이고, 잡음 기울기는 걸음을 키운다. (4) 체크포인트 keep-2 는 최고 구간을 지운다 — 25 step 마다 하드링크 보존. (5) 학습 중 샘플(train_data 덤프 또는 샘플별 jsonl)이 없으면 사후 분석이 리플레이 버퍼(18 GB/ckpt)에만 의존한다. (6) in-loss 마스킹은 증상을 숨긴다 — 마스킹이 1% 를 넘으면 멈추고 본다.

## upstream `grpo.reward_shaping`(DAPO 길이 감점)은 async GRPO 경로에서 적용되지 않는다 (2026-10-08 조사 · 2026-10-15 ✅ 본체 패치, 결정 36)

- **사실**: `reward_shaping` 은 동기 `grpo_train` 에서만 호출된다 (`nemo_rl/algorithms/grpo.py:3131`). alpha 레시피가 쓰는 `async_grpo_train` 에는 호출이 없다. 원보상 기준 표준편차(`std_rewards`)도 동기 경로에서만 넘어간다 (3149행). 레시피에서 켜도 조용히 아무 일도 없다.
- **대응**: 길이 보상은 그룹이 모이는 `nemo_rl/experience/rollouts.py` 의 `_postprocess_single_nemo_gym_group` (effort shaping·페널티 계산 자리)에 넣는다. 설계·오프라인 검증은 `RL_DATA.md` §5.5 (Code·Math 차례에 구현).
- **대응 (2026-10-15, `RL_PLAN.md` 결정 36)**: 그룹 후처리(`rollouts.py`)가 아니라 **async 학습 스텝**에 넣었다 — `nemo_rl/algorithms/grpo.py` `apply_async_reward_shaping` 이 버퍼에서 뽑은 배치에 sync 루프와 같은 위치(롤아웃 지표 뒤 · advantage 앞)에서 upstream `apply_reward_shaping` 을 호출한다. 학습 시점 적용이라 체크포인트에서 복원한 버퍼 그룹에도 적용되고 버퍼 키가 늘지 않는다. 응답 길이는 턴별 최대 assistant 토큰 (`hit_max_tokens` 와 같은 호출 단위; data-plane 슬라이스의 `response_token_lengths` 가 있으면 그것). 브랜치 `alpha/async-dapo` (`bb0835bd2`), 테스트 `tests/unit/algorithms/test_async_reward_shaping.py`. **확인법**: 켜진 레시피에서 `train/reward_shaping/penalized_rate` 가 잘림률과 비슷해야 한다 — 0 이면 미적용 (TensorBoard · W&B allowlist 포함).
- **함정 (2026-10-15 `s1r4` 기동 실패)**: 두 진입 스크립트(`examples/run_grpo.py` · `examples/nemo_gym/run_grpo_nemo_gym.py`)가 async 에서 `reward_shaping.enabled` 를 `NotImplementedError` 로 막는다 — 학습 전 rc 1. `nemo_rl/` 만 grep 해서 놓쳤다. 감점 가드만 제거 (`2b069dbb6`), 동적 샘플링·`reward_scaling` 가드는 async 미구현이라 유지. 본체 기능을 켤 때는 `examples/` 진입 스크립트의 가드도 같이 본다.

## alpha vLLM 을 `--data-parallel-size 8` 로 띄우면 NCCL 초기화에서 `free(): double free detected in tcache 2` 로 죽는다 (2026-10-08, Pai 문서에 이미 있던 함정)

- **증상**: P0-3 사전 측정용으로 `vllm serve <hfmodel> --data-parallel-size 8` 을 main1·sub1 에 띄웠다. 두 노드 모두 `vLLM is using nccl==2.28.9` 직후 워커 8개가 `double free` 로 죽었다. 깨끗한 환경(sub1, Ray actor)에서도 같았으니 환경 누출(#18)이 원인이 아니다.
- **원인**: vLLM DP 모드 문제다. Pai 는 이미 우회하고 문서화했다 (Pai `SFT_BENCHMARKS.md` §2.6 "단일GPU 서버 N개 + 라운드로빈 프록시 (vLLM DP munmap 우회)").
- **대응**: alpha 단독 서빙은 Pai `eval_sft/serve_fleet.sh`(GPU 당 `serve_alpha.sh` 1개 + `lb_proxy.py`)로 띄우고 `stop_fleet.sh` 로 내린다. sub1 은 `$NRL_ROOT/p0_measure/ray_serve_alpha.py`(Ray detached actor 가 `serve_alpha.sh` N개를 띄움)로 띄웠다 — 당시 "ssh 가 막혔다" 고 적었으나 2026-11-10 `ssh sub1` 접속을 확인했다 (같은 NFS 경로), 이제 ssh 로 직접 띄워도 된다.
- **교훈**: 서빙·벤치 경로는 Pai 문서가 정본이다. 새 서빙 스크립트를 만들기 전에 Pai `SFT_BENCHMARKS.md` §2.5~2.6 과 `gym/README.md` 를 먼저 읽는다.

## NeMo-Skills sandbox 이미지 빌드가 `vedas==0.0.1` 을 찾지 못해 실패한다 (2026-10-08 ✅ 고정 줄 제거)

- **증상**: gpu06 `alpha-eval` 에서 NeMo-Skills `da85a881` 의 `dockerfiles/Dockerfile.sandbox` 빌드가 `uv pip install -r requirements/sandbox.lock` 단계에서 `vedas was not found in the package registry` 로 멈췄다.
- **원인**: `requirements/stem.txt` 가 넣은 `vedas==0.0.1` 이 PyPI 에서 사라졌다.
- **대응**: 체크아웃(`/opt/nemo-skills/Skills`)의 `sandbox.lock` 에서 그 줄만 지웠다 (원본 `sandbox.lock.orig`). SciCode 테스트 데이터(Google Drive) 내려받기는 `--build-arg GITHUB_CI=1` 로 건너뛴다. 이미지 `alpha-nemo-skills-sandbox:da85a88` 23.2 GB, 내보내기만 8.5분.
- 검증: Python 실행 p50 0.14 s · 동시 32 에서 초당 117건 (main1·sub1 모두), Lean 4 맞는 증명 통과·틀린 증명 실패 (`RL_DATA.md` §5.9).

## vLLM ngram 투기 디코딩(CPU 제안기)이 엔진 기동에서 죽는다 — `Numba needs NumPy 2.4 or less. Got NumPy 2.5.` (2026-10-08, `ngram_gpu` 로 우회)

**발견 경위**: rollout 속도 시험 T2 에서 `speculative_config.method=ngram` 으로 띄우자 vLLM EngineCore 가 기동 중 ImportError 로 죽었다 (rc 134).
**원인**: vLLM 0.25.1 의 CPU 용 ngram 제안기(`v1/spec_decode/ngram_proposer.py`)는 numba 를 import 한다. vLLM 워커 venv 의 NumPy 2.5 를 설치된 numba 가 지원하지 않는다.
**대응**: GPU 용 제안기 `method=ngram_gpu` (`ngram_proposer_gpu.py`, torch 만 쓴다)로 시험한다 (T2b). venv 의 NumPy·numba 를 바꾸는 것은 환경 재구축(E 게이트)이라 하지 않았다.

## Gym 경로 `truncation_rate` 가 생성 상한(max_new_tokens) 잘림을 세지 않는다 (2026-10-08 ✅ `78568c330` 병합)

**발견 경위**: E0(G8, 생성 상한 16K)에서 128개 중 68개가 정확히 16,384 토큰에서 끝났는데 `train/truncation_rate` 는 0 이었다.
E1a(상한 64K)도 덤프의 생성 구간 길이로 센 잘림 12.6~16.5% 가 지표로는 0 이었다.

**원인**: NeMo-Gym 후처리(`_postprocess_single_nemo_gym_group`)는 prompt+response 가 `max_model_len` 을 정확히 채운 샘플만 잘림으로 셌다.
모델 호출이 요청별 출력 상한(`max_output_tokens = min(행 상한, max_new_tokens)`, `_prepare_nemo_gym_rows`)에서 멈춘 경우는 정상 종료로 셌다.
비-Gym 경로는 생성의 `truncated` 플래그로 이 경우를 센다. upstream main 8bf6bd4ba 도 같은 코드다.

**영향**: 지표만 틀렸다 (`truncation_rate`·`natural_termination_rate`). 배치의 `truncated` 는 overlong filtering 에만 쓰이고 alpha 레시피는 끈다.
64K 상한(D7)의 잘림 비율을 본 런 내내 볼 수 없었을 것이다. 덧붙여 async 경로의 그룹별 지표 합산은 `max_` 로 시작하는 키를 그룹 간 최댓값으로 합친다
(`grpo.py` `aggregate_rollout_metrics`) — `max_gen_tokens_per_turn/mean` 같은 값은 잘림 비율로 쓸 수 없다.

**수정**: assistant 메시지 길이가 그 행의 `max_output_tokens` 이상이면 잘림으로 센다. NeMo-Gym 은 `generation_token_ids` 를 모델 호출의 마지막 출력 항목에만 붙이므로
assistant 메시지 하나가 호출 한 번의 생성 전체다 (`nemo_rl/environments/nemo_gym.py`). 브랜치 `alpha/gym-trunc-metric` (`6a6bad156`) → `78568c330` 병합.

**검증**: 새 테스트 `test_postprocess_nemo_gym_group_counts_output_cap_truncation` 이 수정 전 코드에서 `[False, False, True]` 로 실패하고 수정 뒤 통과한다.
관련 테스트 4개 통과 (`pytest --noconftest` — 운영 Ray 클러스터에 붙지 않는다). 본 런 구간 A 의 덤프 계수와 지표를 대조한다.

## 첫 RLVR 런이 7스텝에서 6.5시간 멈췄다 — Gym HTTP 경로의 vLLM 요청이 엔진 하나에서 끝나지 않았다 (2026-10-08, 원인 후보 이식)

**발견 경위**: 구간 1 의 6스텝이 01:13 에 끝난 뒤, 7스텝은 배치(target 6)를 기다렸다. 01:49 이후 replay buffer 가 87 그룹에서 멈췄다
(target 6 은 57/64, target 7 은 30/64). 07:40 사용자 결정으로 런을 멈출 때까지 진척이 없었다. 오류·경고 로그는 없었다.

**관찰** (런을 멈추기 전에 남긴 것):
- sub1 vLLM GPU 8장 중 GPU 6 만 사용률 100% 이고 7장은 0% 였다.
- sub1 의 vLLM HTTP 포트 8개 중 한 곳(38837)에만 ESTABLISHED 연결 67개가 있었다. 나머지 7개는 0 이었다 (`/proc/net/tcp`).
- Gym simple_agent 는 롤아웃마다 새 세션으로 시작하고, 엔드포인트는 세션 해시로 고른다 (`vllm_model/app.py:1500-1510`). 그래서 요청 67개가 한 엔진에 몰린 것은 해시 쏠림으로 설명되지 않는다.
- 진단 수단이 막혀 있었다. py-spy 는 ptrace 제한(CUDA IPC 와 같은 컨테이너 제약)으로 "Permission Denied" 였고, NeMo-RL 의 vLLM HTTP 서버는 `/metrics` 를 내놓지 않는다 (404).

**원인 후보**: upstream 04ed9a946 (#3968) 이 고친 결함이다. Gym 경로의 HTTP 서버는 별도 스레드의 이벤트 루프에서 `AsyncLLM.generate` 를 불렀다.
AsyncLLM 의 요청 상태는 액터의 엔진 루프에 속해, 교차 스레드 사용에서는 출력을 기다리는 요청이 깨어나지 못할 수 있다.
같은 계열의 1d33dba75 (#3844) 는 문맥 초과 요청에 응답 없이 끝나지 않고 HTTP 400 을 돌려준다. 확정은 하지 못했다 — 스택을 볼 수 없었다.
5스텝의 대기 1,767 s 도 같은 현상의 약한 형태일 수 있다.

**대응**: 두 커밋을 이식했다 (`4768471eb`·`7bc9c8d93`, 단위 테스트 8 passed). v2 런에서는 스텝이 일정 시간 이상 끝나지 않으면 경보를 띄워 다시 본다.
생성 상한 64K 와 chunked prefill(KV 약 2배)도 엔진 하나에 긴 요청이 몰릴 때의 압박을 줄인다.

**교훈**: async 런에는 "진척 없음" 감시가 필요하다. 이 런은 오류 없이 6.5시간을 기다렸다.

## NeMo-Gym 서버 프로세스가 런이 끝나도 남는다 — 132개 누적 (2026-10-08 ✅ 기동 전 정리)

**발견 경위**: 구간 1 을 멈춘 뒤 `ray list jobs` 에 RUNNING 작업이 많이 남았다. main1 에 `python app.py` 44개(약 13시간 전 G5 런), sub1 에 88개(G7 런 등)가 살아 있었다.
Gym 서버는 각자 별도 Ray 작업(드라이버)으로 떠서 NeMo-RL 드라이버가 끝나도 함께 정리되지 않는다. 런마다 22~44개씩 쌓여 메모리·포트·CPU 를 쓴다.

**대응**: `$NRL_ROOT/runs/rlvr1_alpha_v2/gym_cleanup.py` 가 두 노드의 남은 Gym 서버를 찾아 종료한다. v2 실행기(`launch.sh`)는 GPU 점유 검사(런 없음)를 통과한 뒤 기동 전에 이걸 부른다.
이번 정리 뒤 Ray 작업 231개가 모두 SUCCEEDED 가 됐다.

## 첫 RLVR 런이 레시피와 다른 보상으로 학습됐다 — async 경로의 upstream 결함 4건 (2026-10-08 ✅ 이식, 브랜치 `alpha/perf-fixes`)

**발견 경위**: 첫 RLVR 런 구간 1 의 병목 판정 뒤 최신 NeMo-RL(upstream main 8bf6bd4ba, 분기점 이후 268커밋)을 검토하다 찾았다.
네 건 모두 upstream 에 수정이 있고, 우리 브랜치(분기점 2026-08-12)에는 없었다. 코드로 직접 확인했다.

| # | 결함 | 영향 | upstream 수정 |
|---|---|---|---|
| 1 | async 수집기가 `run_async_nemo_gym_rollout` 에 `effort_config` 를 넘기지 않는다 (`trajectory_collector.py:818-840`, 동기 경로 `grpo.py:2957` 은 넘김) | 레시피의 `env.nemo_gym.effort_levels`(Ultra 계수)가 조용히 무시된다. 마커 프롬프트(블렌드 3,429행)의 긴 응답에 감점이 없었다 — 4스텝 "efficient" math 44,735 토큰 무감점 | 4c6e5c84e (#3885) |
| 2 | async 루프가 `max_num_steps` 만 본다 (`grpo.py:4499`) | 1에폭 런은 데이터가 떨어질 때 "dataloader exhausted" RuntimeError 로 끝나 마지막 저장 뒤 최대 9스텝을 잃는다. `training_info.json` 의 `total_steps` 도 0 이었다 | f49e41dda (#3248) |
| 3 | LOO + `normalize_rewards` 가 std 를 E[r²]−E[r]² 로 구한다 (`algorithms/utils.py:189-195`) | 그룹 보상이 모두 같은 비이진 값이면 fp32 잡음 std 로 나눠 advantage 가 튄다. #1 을 고치면 보상이 비이진이 된다 | 8535caefc (#4158) |
| 4 | in-flight refit 중 vLLM 을 멈추지 않는다 | upstream 은 refit 과 forward 의 경쟁 조건이 NaN logprob·KL 튐을 낸다고 설명한다. 우리 KL 은 정상이었다 (미검증) | 4f653c4dc (#3839) |

**대응**: 네 건을 `alpha/perf-fixes` 에 이식했다 (각 커밋에 REBASE NOTE). #2 는 upstream 이 기대는 재개 lookahead 인프라 없이 핵심만 옮겼다.
첫 런은 warmup 10스텝(lr 1e-7~1e-6) 뒤 처음부터 다시 시작한다 (사용자 결정 2026-10-08). 같은 검토에서 upstream #4171(loss 안 시퀀스 마스킹)도 이식했다.
충돌을 풀며 깨끗이 합쳐진 파일이 이 브랜치에 없는 모듈을 import 하는 경우를 찾았다 (`draft_config.coerce_draft_config` — 그대로면 `grpo.py` 전체 ImportError).
그래서 이식 뒤에는 바뀐 파일 전체를 `ruff --select F821,F401` 로 검사한다.

**교훈**: fork 가 upstream 에서 두 달 떨어지면 정확성 수정도 함께 놓친다. 큰 런 전에 분기점 이후 upstream 의 `fix(` 커밋을 우리 경로(async·Gym·Megatron) 기준으로 훑는다.

## NeMo-RL 단위 테스트가 실행 중인 운영 Ray 클러스터에 붙는다 (2026-10-08)

**발견 경위**: 이식 검증으로 main1 에서 `test_vllm_generation.py` 를 돌렸다. 통합 테스트 하나가 placement group 대기 시간 초과로 실패했는데,
`ray list placement-groups` 에 그 테스트의 `vllm-test-policy-cluster-separate-node0` 가 운영 클러스터 기록으로 남아 있었다 (REMOVED).
원인은 `tests/unit/conftest.py:403` 의 session autouse fixture `init_ray_cluster`(`init_ray()`)다. Ray 를 쓰지 않는 테스트를 골라 돌려도
세션마다 같은 노드의 실행 중 클러스터에 연결하고(로그 "Connecting to existing Ray cluster at address: 10.0.37.4:6379"), GPU 모니터(`ray_gpu_monitor`)도 띄운다.
`RAY_ADDRESS` 를 지워도 같다. 이번에는 GPU 가 모두 런에 잡혀 있어 테스트가 자원을 못 얻고 끝났다. 런이 끝나 GPU 가 비는 순간에 돌았다면 테스트가 GPU 를 가로챌 수 있었다.

**대응**: 운영 클러스터가 떠 있는 노드에서는 NeMo-RL pytest 를 돌리지 않는다 — 클러스터가 비어 있을 때만 돌린다. CPU 단위 테스트는 `CUDA_VISIBLE_DEVICES=""` 로 GPU 를 가린다.
운영 런이 쓰는 venv 도 건드리지 않는다 — pytest 는 scratchpad 의 별도 venv 에 드라이버 venv 의 site-packages 를 `.pth` 로 이어 붙여 쓴다.

**재발 (2026-10-08 21:3x, `--noconftest` 로도 붙음)**: 도구 teacher 런 중에 `--noconftest -k noncolocated` 로 `tests/unit/algorithms/test_grpo.py` 를 돌렸다.
출력에 `(pid=…, ip=10.0.37.2)` 워커 로그가 섞여 나왔다. 이 모듈 안의 autouse fixture `reset_env_calls` 가 `mock_env`·`mock_envs` 를 끌어오고,
그 fixture 들이 `MockEnvironment.remote()` 로 Ray 액터를 만든다. 첫 `.remote()` 가 Ray 를 자동 init 하면서 운영 클러스터(10.0.37.4:6379)에 붙었다.
액터는 `num_cpus=0` 이고 fixture 정리 때 지워졌다. 런은 영향이 없었다 (36/400 스텝, KL 0.0013).
- **격리 방법**: Ray 를 쓰는 테스트 모듈은 `RAY_ADDRESS=local RAY_TMPDIR=$(mktemp -d /tmp/rut.XXXX)` 로 새 로컬 Ray 에서 돌린다.
  `RAY_ADDRESS=local` 이면 새 인스턴스를 띄운다 (`ray/_private/services.py:705-708`). `RAY_TMPDIR` 는 소켓 경로 길이 제한(107자) 때문에 짧은 `/tmp` 경로를 쓰고 끝나면 지운다.
  pytest 는 `clean_run.sh env RAY_ADDRESS=… RAY_TMPDIR=… uv run --no-sync --with pytest python -m pytest --noconftest -p no:cacheprovider` 로 돌린다.
  `--no-sync` 는 운영 venv 동기화를 막는다 — worktree 에서 동기화하면 editable `nemo_rl` 이 worktree 를 가리키게 될 수 있다.
- **이 방식의 한계**: Ray 상태 API 의 자동 탐색은 운영·로컬 두 인스턴스를 보고 `ConnectionError: Found multiple active Ray instances` 로 실패한다. 연결은 하지 않는다.
  `test_grpo.py` 에서는 22개가 이렇게 실패하므로, 변경 전후 실행의 실패 집합을 비교해 판정한다 (`alpha/judge-split` 검증에서 같은 22개).
