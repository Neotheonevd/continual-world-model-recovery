"""Check whether recovery slack improves held-seed prediction over matched baselines."""

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def data(path):
    records = []
    priors = {}
    for metric in sorted(path.glob("*/metrics.json")):
        meta=json.loads(metric.with_name("metadata.json").read_text())
        if meta["status"]!="ok":
            continue
        key = metric.parent.name
        observe=json.loads(metric.read_text())
        config=json.loads(metric.with_name("config.json").read_text())
        priors[key] = {}
        for method, report in observe["methods"].items():
            priors[key][method] = (sum(report["success"]),len(report["success"]))
            for episode, values in report.get("landmark",{}).items():
                i=int(episode)
                if report["success_steps"][i] is not None:
                    assert report["success_steps"][i]>config["landmark"]
                stamp=report["first_impossible"][i]
                assert stamp is None or stamp>config["landmark"]
                y=(int(not report["success"][i]),int(stamp is not None and stamp<config["budget"]))
                records.append((key,method,values,y))
    return records, priors


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-30,30)))


def fit_predict(train_x,train_y,test_x):
    means=train_x.mean(0)
    scales=train_x.std(0).clip(min=1e-8)
    train=np.column_stack((np.ones(len(train_x)),(train_x-means)/scales))
    test=np.column_stack((np.ones(len(test_x)),(test_x-means)/scales))
    penalty=np.eye(train.shape[1])*.1
    penalty[0,0]=1e-6
    weight=np.zeros(train.shape[1])
    for _ in range(18):
        p=sigmoid(train@weight)
        gradient=train.T@(p-train_y)/len(train_y)+penalty@weight
        hessian=((train.T * p*(1-p)) @ train)/len(train_y)+penalty
        weight-=np.linalg.solve(hessian,gradient)
    return sigmoid(test@weight)


def metrics(ys,pr):
    pos,neg=pr[ys],pr[~ys]
    if len(pos) and len(neg):
        delta=pos[:,None]-neg[None]
        auc=float(((delta>0)+.5*(delta==0)).mean())
    else:
        auc=None
    return {"auc":auc,"brier":float(np.square(ys-pr).mean()),"n":len(ys),"positive":int(ys.sum())}


def analyze(records,priors):
    labels=np.array([s for s,_,_,_ in records])
    target=np.array([target for *_,target in records],dtype=bool)
    pred = np.full((2,len(records),2),np.nan)
    by_seed={}
    for sid in sorted(priors):
        # Historical success is estimated from the outer training split only.
        rates={}
        for method in priors[sid]:
            keep=[v[method] for seed,v in priors.items() if seed!=sid]
            rates[method]=sum(p[0] for p in keep)/sum(p[1] for p in keep)
        features=np.asarray([[*x[:3],rates[m],x[-1]] for _,m,x,_ in records])
        test=labels==sid
        by_seed[sid]={}
        for j,n in enumerate(("failure","future_certificate")):
            by_seed[sid][n]={}
            for f,tag in enumerate(("base","including_slack"),4):
                pred[f-4,test,j]=fit_predict(features[~test,:f],target[~test,j],features[test,:f])
                by_seed[sid][n][tag]=metrics(target[test,j],pred[f-4,test,j])
    output={"by_seed":by_seed}
    for j,n in enumerate(("failure","future_certificate")):
        output[n] = {tag:metrics(target[:,j],pred[f,:,j]) for f,tag in enumerate(("base","including_slack"))}
        output[n]["has_minimum_size"]=bool(len(target)>=60 and 20<=target[:,j].sum()<=len(target)-20)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",default="S30-tworoom-diagnostic")
    args=parser.parse_args()
    records,priors=data(ROOT/"runs"/args.run)
    if len(priors)<2 or not records:
        raise RuntimeError("At least two completed seed runs with landmark cases are required")
    output=analyze(records,priors)
    dest=ROOT/"analysis"/"diagnostic_prediction.json"
    dest.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
