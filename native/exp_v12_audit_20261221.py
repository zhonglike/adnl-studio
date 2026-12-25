#!/usr/bin/env python3
"""Offline audit of v12 (seed23) + cross-seed curiosity allocation (seeds19-23).
No new simulation. Reads recorded JSONs only."""
import json, math, random, statistics as st

FILES = {19:"curiosity_v9_seed19_20261220.json",20:"curiosity_v9_seed20_20261220.json",
         21:"curiosity_v10_seed21_20261220.json",22:"curiosity_v11_seed22_20261220.json",
         23:"curiosity_v12_seed23_20261221.json"}

def boot_ci(diffs, n=20000, seed=7):
    rng=random.Random(seed); m=len(diffs); means=[]
    for _ in range(n):
        means.append(sum(diffs[rng.randrange(m)] for _ in range(m))/m)
    means.sort(); return [round(means[int(.025*n)],4), round(means[int(.975*n)],4)]

out={"audit":"v12 seed23 + cross-seed 19-23 allocation; offline, recorded JSON only, no new sim"}
rows=[]
for seed,f in FILES.items():
    d=json.load(open(f)); A,B,C=d["A_curiosity"],d["B_random"],d["C_sham"]
    def cp(x): return x["common_probe_after"]["mean"]
    def byobj(x): return [x["common_probe_after"]["by_object"][str(i)]["mean"] for i in range(6)]
    rows.append({"seed":seed,"A_visits":A["visits"],"B_visits":B["visits"],
        "A_common":round(cp(A),4),"B_common":round(cp(B),4),"C_common":round(cp(C),4),
        "A_vs_B_pct":round(100*(cp(A)/cp(B)-1),1),
        "A_byobj":[round(v,3) for v in byobj(A)],"B_byobj":[round(v,3) for v in byobj(B)],
        "A_min_visits":min(A["visits"]),"A_novel_share":A["novel_choice_share"],
        "A_tip_cov":A["tip_coverage"],"B_tip_cov":B["tip_coverage"],
        "teacher_dose":[A["teacher_dose"],B["teacher_dose"],C["teacher_dose"]],
        "reach_mean":[A["byproduct_reach_31337"]["mean"],B["byproduct_reach_31337"]["mean"],
                      C["byproduct_reach_31337"]["mean"]],
        "reach_succ":[A["byproduct_reach_31337"]["succ"],B["byproduct_reach_31337"]["succ"],
                      C["byproduct_reach_31337"]["succ"]]})
out["cross_seed"]=rows
# starvation: correlate A visits vs A-B per-object probe diff pooled
xs=[];ys=[]
for r in rows:
    for i in range(6):
        xs.append(r["A_visits"][i]); ys.append(r["A_byobj"][i]-r["B_byobj"][i])
mx,my=st.mean(xs),st.mean(ys)
cov=sum((x-mx)*(y-my) for x,y in zip(xs,ys))
corr=cov/math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
out["visit_vs_probe_gap_corr_pooled30"]=round(corr,3)
# recency: episodes since A's last visit to each object vs probe gap
rx=[];ry=[]
for seed,f in FILES.items():
    d=json.load(open(f)); A,B=d["A_curiosity"],d["B_random"]; last={}
    for e in A["episodes"]: last[e["obj"]]=e["ep"]
    for i in range(6):
        rx.append(59-last.get(i,0))
        ry.append(A["common_probe_after"]["by_object"][str(i)]["mean"]
                  -B["common_probe_after"]["by_object"][str(i)]["mean"])
mrx,mry=st.mean(rx),st.mean(ry)
out["recency_gap_corr_pooled30"]=round(sum((x-mrx)*(y-mry) for x,y in zip(rx,ry))/
    math.sqrt(sum((x-mrx)**2 for x in rx)*sum((y-mry)**2 for y in ry)),3)
out["A_common_wins_vs_random"]=[r["seed"] for r in rows if r["A_common"]<r["B_common"]]

d=json.load(open(FILES[23])); pf=d["planning_fork"]
plan={}
for dose in ("100","050","025"):
    p=pf[f"plan_dose{dose}"]
    entry={"plan_mean":p["mean"],"plan_succ":p["succ"],"plan_delta_norm":p["mean_plan_delta_norm"],
           "plan_lastq":p["last_quarter_mean_dist"]}
    for sham in ("untrained","motorperm","rowperm"):
        s=pf[f"sham_{sham}_dose{dose}"]
        diffs=[a-b for a,b in zip(p["last_quarter_per_episode"],s["last_quarter_per_episode"])]
        entry[sham]={"mean":s["mean"],"succ":s["succ"],"delta_norm":s["mean_plan_delta_norm"],
            "mean_diff_plan_minus_sham":round(p["mean"]-s["mean"],4),
            "lastq_paired_diff":round(st.mean(diffs),4),"lastq_boot_ci95":boot_ci(diffs),
            "lastq_wins":sum(1 for x in diffs if x<0)}
    plan[dose]=entry
out["v12_planning"]=plan
out["dose025_degenerate"]={
  "all_delta_norm_zero":all(pf[f"{m}_dose025"]["mean_plan_delta_norm"]==0.0
      for m in ("plan","sham_untrained","sham_motorperm","sham_rowperm")),
  "identical_lastq_all_arms":len({tuple(pf[f"{m}_dose025"]["last_quarter_per_episode"])
      for m in ("plan","sham_untrained","sham_motorperm","sham_rowperm")})==1,
  "note":"cap=spacing=0.375: smallest nonzero candidate penalty 0.02*1=0.02 exceeds "
         "predicted cost gains (half-dose mean gain 0.001); planner always picks d=0, "
         "so dose025 == noplan (0.2923m 0/40), not a dose point. Penalty normalisation "
         "by cap reintroduced a confound at the lowest cap."}
out["v12_gates"]=d["curiosity_gates_eval"]
out["verdict"]=("Curiosity main gate fails again on common probe (A worse than random "
  "seeds22,23; won 19-21). Novelty preference itself replicates (rank1, share .55). "
  "Planning full+half beat both new shams on mean (predeclared gate passes) but margin "
  "vs motorperm is tiny at full dose; dose025 degenerate=noplan. Reach byproduct 0/20 "
  "all arms, imitation ref 8/20. Curiosity NOT claimed established; reaching NOT VERIFIED.")
out["next_predeclared"]={
 "v13":"Allocation starvation is NOT the main cause (visit-gap corr -0.15; seed23 A "
       "loses 5/6 objects at 11-13 visits). Recency-gap corr +0.41 suggests FM "
       "forgetting/interference without replay (curiosity blocks visits, random "
       "interleaves). Single mechanism change: curiosity + FM episodic replay "
       "(reservoir of past transitions, interleaved updates, same total update "
       "budget split online/replay) vs curiosity-no-replay and random, fresh seed24, "
       "same gates; success requires common probe A<random and A<sham. "
       "Planning: replace dose025 with cap 0.5625 (spacing .1875) and penalty fixed "
       "0.02*|d/1.5|^2 across caps so dose varies amplitude only; keep motorperm as "
       "strongest sham gate. Do not tune on seed23."}
json.dump(out,open("v12_audit_20261221.json","w"),ensure_ascii=False,indent=1)
print(json.dumps(out,ensure_ascii=False,indent=1))
