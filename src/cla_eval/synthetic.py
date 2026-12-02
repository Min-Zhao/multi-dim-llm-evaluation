"""Generate fictional text and simulated scores without reading study data."""
import csv
import random
from pathlib import Path
DIMS = ["accuracy", "completeness", "relevance"]
MODELS = ["gpt4", "domain_restricted_answer", "domain_augmented_answer"]
EVALUATORS = ["gpt_oss_120b", "qwen3_32b", "deepseek_r1_70b", "gemma4_31b", "llama3_3_70b"]

def generate(destination, seed=2026):
    rng = random.Random(seed)
    answers, ratings = [], []
    for q in range(1, 153):
        ranks = {}
        for ev in EVALUATORS + ["physician_1", "physician_2", "physician_3"]:
            ranks[ev] = rng.sample([1,2,3],3)
        for order, model in enumerate(MODELS, 1):
            key = dict(question_id=q, model=model)
            answers.append(dict(**key, answer_order=order,
                question=f"SYNTHETIC: What information is available about fictional condition {q}?",
                answer=(f"SYNTHETIC EXAMPLE. Fictional condition {q} is invented for software testing. "
                        "This passage does not describe a real disease. " * (4-order))))
            latent = {d: rng.choices([2,3,4,5], weights=[3,12,40,45])[0] for d in DIMS}
            flag = int(rng.random() < .08)
            for ev in EVALUATORS + (["physician_1", "physician_2", "physician_3"] if q <= 15 else []):
                row = dict(**key, evaluator=ev, safety_flag=flag if rng.random()>.08 else 1-flag,
                           within_question_rank=ranks[ev][order-1])
                for d in DIMS:
                    row[d+"_score"] = max(1,min(5,latent[d]+rng.choices([-1,0,1],weights=[10,75,15])[0]))
                ratings.append(row)
    dest=Path(destination); dest.mkdir(parents=True, exist_ok=True)
    for name, rows in [("answers",answers),("ratings",ratings)]:
        with (dest/(name+".csv")).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/synthetic");p.add_argument("--seed",type=int,default=2026)
    a=p.parse_args();generate(a.data,a.seed)
