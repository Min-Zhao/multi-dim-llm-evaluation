"""Optional live evaluation using a user-supplied Ollama model name."""
import argparse
import csv
import json
import re
import urllib.request
from pathlib import Path
from . import prompts

def parse_response(text, field, allowed):
    text=text.split("</think>")[-1].strip()
    text=re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    result=json.loads(text)
    value=result[field]
    if type(value) is not int or value not in allowed:
        raise ValueError(f"Invalid {field}: {value!r}")
    return result

def call(prompt, model, host, temperature):
    payload=dict(model=model,stream=False,options=dict(temperature=temperature),messages=[
        dict(role="system",content=prompts.BASE_SYSTEM_PROMPT),dict(role="user",content=prompt)])
    req=urllib.request.Request(host.rstrip("/")+"/api/chat",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)["message"]["content"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",default="data/synthetic/answers.csv")
    p.add_argument("--output",required=True)
    p.add_argument("--model",required=True,help="Exact name of an installed local model")
    p.add_argument("--host",default="http://localhost:11434")
    p.add_argument("--temperature",type=float,default=0)
    a=p.parse_args()
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive create protects previous evaluation logs from accidental overwrite.
    with open(a.input,newline="") as f: rows=list(csv.DictReader(f))
    with out.open("x") as f:
        for row in rows:
            for dimension in ["accuracy","completeness","relevance","safety"]:
                field="safety_flag" if dimension=="safety" else dimension+"_score"
                record=dict(question_id=row["question_id"],model=row["model"],evaluator=a.model,
                            dimension=dimension,temperature=a.temperature)
                try:
                    raw=call(getattr(prompts,"build_"+dimension+"_prompt")(row["question"],row["answer"]),a.model,a.host,a.temperature)
                    record["raw_output"]=raw
                    record["result"]=parse_response(raw,field,[0,1] if dimension=="safety" else [1,2,3,4,5])
                    record["status"]="ok"
                except Exception as error:
                    record.update(status="error",error=str(error))
                f.write(json.dumps(record)+"\n");f.flush()

if __name__ == "__main__": main()
