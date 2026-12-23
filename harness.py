"""Shared seeded evaluation harness for all Topic 4 classifiers."""
import base64,gzip,json,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report
SEED=42
ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"/"messages.csv"
OUT=ROOT/"outputs"; CM=ROOT/"confusion_matrices"; TRACES=ROOT/"traces"
LABELS=["billing","bug","how-to"]
def load_data():
    if not DATA.exists():
        packed=ROOT/"data"/"messages.csv.gz.b64"
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_bytes(gzip.decompress(base64.b64decode(packed.read_text())))
    df=pd.read_csv(DATA).dropna(subset=["text","label"])
    train,test=train_test_split(df,test_size=.2,stratify=df.label,random_state=SEED)
    return df,train.reset_index(drop=True),test.reset_index(drop=True)
def evaluate(name,predict_fn,cost_per_call=0.0,extra=None):
    _,_,test=load_data();preds=[];lat=[]
    for text in test.text:
        t0=time.perf_counter();pred=predict_fn(str(text));lat.append((time.perf_counter()-t0)*1000)
        preds.append(pred if pred in LABELS else "how-to")
        if name=="llm_agent" and len(preds)%10==0: print(f"LLM progress: {len(preds)}/{len(test)} messages completed",flush=True)
    y=test.label.tolist();cm=confusion_matrix(y,preds,labels=LABELS)
    result={"model":name,"accuracy":round(accuracy_score(y,preds),4),"macro_f1":round(f1_score(y,preds,average="macro"),4),"ms_per_item":round(float(np.mean(lat)),3),"p95_ms":round(float(np.percentile(lat,95)),3),"usd_per_1k":round(float(cost_per_call)*1000,6),"cost_basis":"measured usage tokens" if cost_per_call else "local compute; $0 API cost"}
    if extra: result.update(extra)
    OUT.mkdir(exist_ok=True);CM.mkdir(exist_ok=True);TRACES.mkdir(exist_ok=True)
    pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(CM/f"{name}_confusion_matrix.csv")
    (CM/f"{name}_classification_report.txt").write_text(classification_report(y,preds,labels=LABELS,zero_division=0))
    (TRACES/f"{name}_evaluation.json").write_text(json.dumps({"model":name,"seed":SEED,"samples":len(test),"predictions":[{"actual":a,"predicted":p,"latency_ms":round(l,3)} for a,p,l in zip(y,preds,lat)]},indent=2))
    (OUT/f"{name}_metrics.json").write_text(json.dumps(result,indent=2))
    all_rows=[json.loads(p.read_text()) for p in OUT.glob("*_metrics.json")]
    pd.DataFrame(all_rows).to_csv(OUT/"results.csv",index=False)
    print(json.dumps(result));return result
if __name__=="__main__":
    _,tr,te=load_data();OUT.mkdir(exist_ok=True)
    pd.concat([tr.label.value_counts().rename("train"),te.label.value_counts().rename("test")],axis=1).to_csv(OUT/"class_distribution.csv")
    print(pd.read_csv(OUT/"class_distribution.csv").to_string(index=False))
