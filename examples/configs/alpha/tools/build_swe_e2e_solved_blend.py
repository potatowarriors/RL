"""SWE E2E 의 "푼 적 있는 과제" 블렌드를 만든다 — 앞선 학습 런의 그룹 로그에서 한 번이라도 해결된 과제만 남긴다 (RL_PLAN 결정 98).

  build_swe_e2e_solved_blend.py <task_solve_map.json> <source blend.jsonl> <out.jsonl> [--drop-always] [--eval-out <eval.jsonl> --eval-n 48 --eval-min-task-index 2048 --seed 0]

task_solve_map.json: 과제별 측정 결과 (`rows`: instance · succ · tries · ti = 학습 때의 과제 순번). 만드는 방법은 `docs/GATES.md` "S7" 에 있다.
- 남기는 것: succ >= 1. `--drop-always` 면 모든 시도에서 푼 과제 (succ == tries) 는 뺀다 (보상이 갈리지 않는다 — 프론티어의 통과율 0 · 1 제거).
- 행은 원본 블렌드의 줄을 그대로 옮긴다 (순서는 원본 순서). 정확한 이름의 SIF 가 없는 과제는 빼고 그 수를 적는다.
- `--eval-out`: 시작 체크포인트 평가용 입력. 과제 순번이 `--eval-min-task-index` 이상인 것 (후보 체크포인트들이 학습에서 보지 않은 과제) 에서 seed 고정으로 N 개.
매니페스트 (`<out>.manifest.json`) 에 행 수 · sha256 · 언어 · 푼 횟수 분포 · 평가 과제 목록을 적는다.
"""
import argparse, collections, hashlib, json, os, random
ap = argparse.ArgumentParser()
ap.add_argument("solve_map"); ap.add_argument("source"); ap.add_argument("out"); ap.add_argument("--drop-always", action="store_true")
ap.add_argument("--eval-out"); ap.add_argument("--eval-n", type=int, default=48); ap.add_argument("--eval-min-task-index", type=int, default=2048); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--sif-dir", default="/home/work/vidsearch/tools/nemo_rl/sif/swe/swerebench")
A = ap.parse_args()
rows = json.load(open(A.solve_map))["rows"]
sel = {r["inst"].lower(): r for r in rows if r["succ"] >= 1 and not (A.drop_always and r["succ"] == r["tries"])}
out, lang, missing_sif = [], collections.Counter(), []
for line in open(A.source):
    md = json.loads(line)["responses_create_params"]["metadata"]; iid = md["instance_id"]
    if iid.lower() not in sel: continue
    if not os.path.isfile(os.path.join(A.sif_dir, iid + ".sif")): missing_sif.append(iid); continue
    out.append((iid, line)); lang[sel[iid.lower()]["lang"]] += 1
assert len({i for i, _ in out}) == len(out), "과제가 겹친다"
with open(A.out, "w") as f:
    for _, line in out: f.write(line if line.endswith("\n") else line + "\n")
dist = collections.Counter()
for iid, _ in out:
    r = sel[iid.lower()]; fr = r["succ"] / r["tries"]
    dist["once" if r["succ"] == 1 else "2+ and < half" if fr < 0.5 else "half or more" if fr < 1 else "always"] += 1
man = dict(out=A.out, rows=len(out), sha256=hashlib.sha256(open(A.out, "rb").read()).hexdigest(), source=A.source, solve_map=A.solve_map, drop_always=A.drop_always,
           selected=len(sel), missing_sif=missing_sif, language=dict(lang.most_common()), solved_distribution=dict(dist),
           rollout_solve_rate_when_measured=round(sum(sel[i.lower()]["succ"] for i, _ in out) / sum(sel[i.lower()]["tries"] for i, _ in out), 4))
if A.eval_out:
    pool = sorted(i for i, _ in out if sel[i.lower()]["ti"] >= A.eval_min_task_index); random.Random(A.seed).shuffle(pool); ev = set(pool[:A.eval_n])
    with open(A.eval_out, "w") as f:
        for iid, line in out:
            if iid in ev: f.write(line if line.endswith("\n") else line + "\n")
    man["eval"] = dict(out=A.eval_out, n=len(ev), pool=len(pool), min_task_index=A.eval_min_task_index, seed=A.seed, instances=sorted(ev),
                       rollout_solve_rate_when_measured=round(sum(sel[i.lower()]["succ"] for i in ev) / sum(sel[i.lower()]["tries"] for i in ev), 4))
json.dump(man, open(A.out + ".manifest.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in man.items() if k not in ("eval",)}, ensure_ascii=False)[:900])
if A.eval_out: print("eval:", {k: v for k, v in man["eval"].items() if k != "instances"})
