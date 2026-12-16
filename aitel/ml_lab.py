from __future__ import annotations
from typing import Any
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
def classification_experiment(test_size:float=.25,seed:int=42,c_value:float=1.0)->dict[str,Any]:
    data=load_breast_cancer(); Xtr,Xte,ytr,yte=train_test_split(data.data,data.target,test_size=test_size,random_state=seed,stratify=data.target)
    model=make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(C=c_value,max_iter=1000,random_state=seed)); model.fit(Xtr,ytr); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
    return {"dataset":"scikit-learn breast cancer Wisconsin (diagnostic)","source":"UCI dataset bundled with scikit-learn","n_train":len(ytr),"n_test":len(yte),"seed":seed,"test_size":test_size,"C":c_value,"accuracy":float(accuracy_score(yte,pred)),"f1":float(f1_score(yte,pred)),"roc_auc":float(roc_auc_score(yte,prob)),"warning":"Single held-out split; illustrative result, not a deployment claim."}
def leakage_demo(seed:int=42)->dict[str,Any]:
    rng=np.random.default_rng(seed); X=rng.normal(size=(900,12)); y=(X[:,0]+.6*X[:,1]+rng.normal(size=900)>.35).astype(int); X[700:,0]+=1.4
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=seed,stratify=y)
    proper=make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(max_iter=500,random_state=seed)).fit(Xtr,ytr)
    scaler=StandardScaler().fit(X); leaky=LogisticRegression(max_iter=500,random_state=seed).fit(scaler.transform(Xtr),ytr)
    return {"seed":seed,"proper_pipeline_accuracy":float(accuracy_score(yte,proper.predict(Xte))),"leaky_preprocessing_accuracy":float(accuracy_score(yte,leaky.predict(scaler.transform(Xte)))),"note":"Synthetic teaching exercise. The difference may be small or reverse; test feature distribution influenced preprocessing, which invalidates evaluation."}

