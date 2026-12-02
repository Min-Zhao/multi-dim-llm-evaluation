"""Offline synthetic-data analysis entry point."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import textstat
from .synthetic import generate, DIMS
from .agreement import (boot_ci_clustered, gwet_ac2_ordinal, gwet_ac2_binary,
                        within_one_point, binary_metrics, to_binary, icc_21)


def analyze(data, output, n_boot=1000, seed=2026):
    if n_boot < 1:
        raise ValueError("bootstrap must be positive")
    data, output = Path(data), Path(output)
    a=pd.read_csv(data/"answers.csv"); s=pd.read_csv(data/"ratings.csv")
    keys=["question_id", "model"]
    if a.duplicated(keys).any() or s.duplicated(keys+["evaluator"]).any():
        raise ValueError("Duplicate answer or evaluator keys")
    if a[keys].isna().any().any() or s[keys+["evaluator"]].isna().any().any():
        raise ValueError("Missing identifiers")
    for d in DIMS:
        if not s[d+"_score"].isin([1,2,3,4,5]).all():
            raise ValueError("Scores must be integers 1 through 5")
    if not s.safety_flag.isin([0,1]).all():
        raise ValueError("Safety flags must be binary")
    if not s.merge(a[keys],on=keys,how="left",indicator=True)["_merge"].eq("both").all():
        raise ValueError("Ratings contain unknown answer keys")
    expected={"gpt4", "domain_restricted_answer", "domain_augmented_answer"}
    if not a.groupby("question_id").model.apply(lambda v: set(v)==expected and len(v)==3).all():
        raise ValueError("Each question requires all three answer configurations")
    if not s.within_question_rank.isin([1,2,3]).all():
        raise ValueError("Ranks must be 1, 2, or 3")
    if not s.groupby(["question_id","evaluator"]).within_question_rank.apply(lambda v: sorted(v)==[1,2,3]).all():
        raise ValueError("Each question/rater needs one permutation of ranks 1 through 3")
    phy=s[s.evaluator.str.startswith("physician_")]
    if phy.empty or not phy.groupby(keys).size().eq(3).all():
        raise ValueError("Each validation answer requires three physician ratings")
    ref=phy.groupby(keys)[[d+"_score" for d in DIMS]].mean().reset_index()
    llm=s[~s.evaluator.str.startswith("physician_")]
    if llm.empty:
        raise ValueError("At least one LLM evaluator is required")
    if not llm.groupby("evaluator").size().eq(len(a)).all():
        raise ValueError("Each evaluator must rate every answer")
    output.mkdir(parents=True,exist_ok=True)
    llm.groupby(["evaluator","model"])[[d+"_score" for d in DIMS]].agg(["mean","std","count"]).to_csv(output/"score_summary.csv")
    rows=[]
    for ev,g in llm.groupby("evaluator"):
        pair=g.merge(ref,on=keys,suffixes=("", "_physician"),validate="one_to_one")
        if len(pair)!=len(ref):
            raise ValueError(f"Incomplete validation pairs for {ev}")
        for d in DIMS:
            x=pair[d+"_score"].to_numpy(float); y=pair[d+"_score_physician"].to_numpy(float)
            for metric,func,xx,yy in [
                ("gwet_ac2_ordinal",gwet_ac2_ordinal,x,y),
                ("within_one_point",within_one_point,x,y),
                ("spearman",lambda a,b: float(spearmanr(a,b).statistic),x,y),
                ("icc_2_1",icc_21,x,y),
                ("gwet_binary",gwet_ac2_binary,to_binary(x),to_binary(y))]:
                lo,hi=boot_ci_clustered(xx,yy,func,pair.question_id.to_numpy(),n_boot=n_boot,random_state=seed)
                rows.append(dict(evaluator=ev,dimension=d,metric=metric,estimate=func(xx,yy),ci_low=lo,ci_high=hi,n=len(pair)))
            for metric,value in binary_metrics(to_binary(x),to_binary(y)).items():
                rows.append(dict(evaluator=ev,dimension=d,metric="binary_"+metric,estimate=value,n=len(pair)))
    pd.DataFrame(rows).to_csv(output/"agreement.csv",index=False)
    a["word_count"]=a.answer.str.split().str.len()
    a["flesch_reading_ease"]=a.answer.map(textstat.flesch_reading_ease)
    a.groupby("model")[["word_count","flesch_reading_ease"]].agg(["mean","std"]).to_csv(output/"answer_characteristics.csv")
    safety_ref=phy.groupby(keys).safety_flag.max().rename("any_physician_flag").reset_index()
    safety_pairs=llm.merge(safety_ref,on=keys,validate="many_to_one")
    safety_pairs[[*keys,"evaluator","safety_flag","any_physician_flag"]].to_csv(output/"paired_safety_flags.csv",index=False)
    # This reference reflects individual flags, not clinical adjudication.
    safety_pairs.groupby(["evaluator","any_physician_flag","safety_flag"]).size().rename("count").to_csv(output/"safety_contingency.csv")
    llm.groupby(["evaluator","model"]).safety_flag.agg(["sum","count","mean"]).to_csv(output/"safety_flags.csv")
    llm.assign(best=llm.within_question_rank.eq(3)).groupby(["evaluator","model"]).best.mean().to_csv(output/"best_rank_proportion.csv")
    (output/"run_metadata.json").write_text(json.dumps(dict(seed=seed,bootstrap=n_boot,answers=len(a),validation_answers=len(ref),notice="Synthetic demonstration only when using bundled data"),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["generate","analyze","demo"])
    p.add_argument("--data",default="data/synthetic")
    p.add_argument("--output",default="outputs/synthetic")
    p.add_argument("--bootstrap",type=int,default=1000)
    p.add_argument("--seed",type=int,default=2026)
    args=p.parse_args()
    if args.command in ("generate","demo"): generate(args.data,args.seed)
    if args.command in ("analyze","demo"): analyze(args.data,args.output,args.bootstrap,args.seed)

if __name__ == "__main__": main()
