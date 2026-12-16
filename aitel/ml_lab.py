from __future__ import annotations
import json
from typing import Any
import inspect
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,precision_score,recall_score,confusion_matrix
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from aitel.db import connection, audit_in

def _logistic_regression(c_value:float,seed:int)->LogisticRegression:
    """Use the inverse-regularization parameter supported by installed sklearn."""
    options={"max_iter":1000,"random_state":seed}
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        options["alpha"]=1.0/c_value
    else:
        options["C"]=c_value
    return LogisticRegression(**options)

def persist_experiment(result:dict[str,Any],test_size:float,seed:int,c_value:float,actor:str)->int:
    if not actor.strip(): raise ValueError("Demo identity is required to save an experiment.")
    config={"seed":int(seed),"test_size":float(test_size),"C":float(c_value)}
    with connection() as c:
        cursor=c.execute("INSERT INTO experiments(name,dataset,config_json,metrics_json) VALUES(?,?,?,?)",
                         ("Logistic regression",result["dataset"],json.dumps(config),json.dumps(result)))
        experiment_id=int(cursor.lastrowid)
        audit_in(c,actor,"ran","experiment",experiment_id,result)
    return experiment_id

def classification_experiment(test_size:float=.25,seed:int=42,c_value:float=1.0)->dict[str,Any]:
    if not np.isfinite(test_size) or not .15<=test_size<=.4: raise ValueError("Test fraction must be between 0.15 and 0.40.")
    if isinstance(seed,bool) or not isinstance(seed,(int,np.integer)) or seed<0: raise ValueError("Random seed must be a non-negative integer.")
    if not np.isfinite(c_value) or c_value<=0: raise ValueError("Logistic regression C must be a finite positive value.")
    data=load_breast_cancer(); Xtr,Xte,ytr,yte=train_test_split(data.data,data.target,test_size=test_size,random_state=int(seed),stratify=data.target)
    model=make_pipeline(SimpleImputer(),StandardScaler(),_logistic_regression(c_value,int(seed))); model.fit(Xtr,ytr); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
    cv=cross_validate(model,Xtr,ytr,cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=int(seed)),scoring={"accuracy":"accuracy","f1":"f1"},n_jobs=1)
    coefficients=model.named_steps["logisticregression"].coef_[0]
    important=sorted(({"feature":str(name),"absolute_standardized_coefficient":float(abs(value))} for name,value in zip(data.feature_names,coefficients)),key=lambda item:item["absolute_standardized_coefficient"],reverse=True)[:10]
    train_accuracy=float(accuracy_score(ytr,model.predict(Xtr)))
    test_accuracy=float(accuracy_score(yte,pred))
    return {"dataset":"scikit-learn breast cancer Wisconsin (diagnostic)","source":"UCI dataset bundled with scikit-learn","n_train":len(ytr),"n_test":len(yte),"seed":int(seed),"test_size":test_size,"C":c_value,"accuracy":test_accuracy,"precision":float(precision_score(yte,pred,zero_division=0)),"recall":float(recall_score(yte,pred,zero_division=0)),"f1":float(f1_score(yte,pred)),"roc_auc":float(roc_auc_score(yte,prob)),"confusion_matrix":{"labels":[str(x) for x in data.target_names],"counts":confusion_matrix(yte,pred).tolist()},"cross_validation":{"folds":5,"accuracy_mean":float(np.mean(cv["test_accuracy"])),"accuracy_std":float(np.std(cv["test_accuracy"])),"f1_mean":float(np.mean(cv["test_f1"])),"f1_std":float(np.std(cv["test_f1"]))},"train_accuracy":train_accuracy,"train_test_accuracy_gap":train_accuracy-test_accuracy,"top_standardized_coefficients":important,"warning":"CPU-friendly logistic regression; imputation and scaling are fit inside the pipeline. Cross-validation uses only the training partition."}
def leakage_demo(seed:int=42)->dict[str,Any]:
    rng=np.random.default_rng(seed); X=rng.normal(size=(900,12)); y=(X[:,0]+.6*X[:,1]+rng.normal(size=900)>.35).astype(int); X[700:,0]+=1.4
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=seed,stratify=y)
    proper=make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(max_iter=500,random_state=seed)).fit(Xtr,ytr)
    scaler=StandardScaler().fit(X); leaky=LogisticRegression(max_iter=500,random_state=seed).fit(scaler.transform(Xtr),ytr)
    return {"seed":seed,"proper_pipeline_accuracy":float(accuracy_score(yte,proper.predict(Xte))),"leaky_preprocessing_accuracy":float(accuracy_score(yte,leaky.predict(scaler.transform(Xte)))),"note":"Synthetic teaching exercise. The difference may be small or reverse; test feature distribution influenced preprocessing, which invalidates evaluation."}

