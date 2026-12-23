"""Small FastAPI dashboard for the Topic 4 results and SVM inference."""
from pathlib import Path
import json
from fastapi import FastAPI,HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel,Field
from m1_rules import predict as rule_predict
from m2_classic import predict as svm_predict
ROOT=Path(__file__).resolve().parent
app=FastAPI(title="Topic 4 - AI vs ML vs Deep Learning",version="1.0")
class Message(BaseModel):
    text:str=Field(min_length=2,max_length=2000)
    model:str="tfidf_svm"
@app.get("/health")
def health(): return {"status":"ok","project":"topic4-ai-ml-dl"}
@app.get("/",response_class=HTMLResponse)
def home(): return (ROOT/"static"/"index.html").read_text(encoding="utf-8")
@app.get("/api/results")
def results():
    p=ROOT/"outputs"/"results.csv"
    if not p.exists(): return {"results":[]}
    import pandas as pd
    return {"results":pd.read_csv(p).fillna("").to_dict(orient="records")}
@app.post("/api/classify")
def classify(body:Message):
    if body.model=="rules": label=rule_predict(body.text)
    elif body.model=="tfidf_svm": label=svm_predict(body.text)
    else: raise HTTPException(400,"Supported interactive models: rules, tfidf_svm")
    return {"label":label,"model":body.model}
