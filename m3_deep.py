"""Small PyTorch EmbeddingBag network and learning curve."""
import re,time,json,random
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from harness import load_data,evaluate,LABELS,SEED
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
_,train,_=load_data();VOCAB={"<pad>":0,"<unk>":1}
def tokens(s): return re.findall(r"[a-z0-9']+",str(s).lower())
for s in train.text:
    for tok in tokens(s): VOCAB.setdefault(tok,len(VOCAB))
class MsgDS(Dataset):
    def __init__(self,df): self.rows=[(self.enc(t),LABELS.index(y)) for t,y in zip(df.text,df.label)]
    def enc(self,s): return [VOCAB.get(t,1) for t in tokens(s)[:40]] or [1]
    def __len__(self): return len(self.rows)
    def __getitem__(self,i): return self.rows[i]
def collate(batch):
    xs,ys=zip(*batch);flat=torch.tensor([v for x in xs for v in x],dtype=torch.long)
    offs=torch.tensor(np.cumsum([0]+[len(x) for x in xs[:-1]]),dtype=torch.long)
    return flat,offs,torch.tensor(ys)
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.EmbeddingBag(len(VOCAB),64,mode="mean");self.drop=nn.Dropout(.2);self.fc=nn.Linear(64,len(LABELS))
    def forward(self,x,offs): return self.fc(self.drop(self.emb(x,offs)))
def fit(df,epochs=12):
    m=Net();opt=torch.optim.Adam(m.parameters(),lr=.01);lossfn=nn.CrossEntropyLoss();start=time.perf_counter()
    loader=DataLoader(MsgDS(df),batch_size=32,shuffle=True,collate_fn=collate)
    for _ in range(epochs):
        m.train()
        for x,o,y in loader: opt.zero_grad();lossfn(m(x,o),y).backward();opt.step()
    return m,time.perf_counter()-start
model,TRAIN_SECONDS=fit(train)
def predict_with(m,text):
    x=MsgDS.__new__(MsgDS).enc(text);m.eval()
    with torch.no_grad(): return LABELS[int(m(torch.tensor(x),torch.tensor([0])).argmax(1).item())]
def predict(text): return predict_with(model,text)
def learning_curve():
    rows=[]
    for n in [100,200,400]:
        counts={100:[34,33,33],200:[67,67,66],400:[134,133,133]}[n]
        subset=pd.concat([train[train.label==lab].sample(n=count,random_state=SEED) for lab,count in zip(LABELS,counts)]).sample(frac=1,random_state=SEED).reset_index(drop=True)
        m,secs=fit(subset);_,_,test=load_data();acc=sum(predict_with(m,t)==y for t,y in zip(test.text,test.label))/len(test)
        rows.append({"labels":len(subset),"accuracy":round(acc,4),"training_seconds":round(secs,3)})
    Path("outputs/learning_curve.json").write_text(json.dumps(rows,indent=2));return rows
if __name__=="__main__":
    evaluate("pytorch_embeddingbag",predict,extra={"training_seconds":round(TRAIN_SECONDS,3)})
    print(json.dumps(learning_curve(),indent=2))
