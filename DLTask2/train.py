import json
import joblib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier,RandomForestClassifier,AdaBoostClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix

X,y=load_digits(return_X_y=True)
a,b,c,d=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
models={
'Decision tree':DecisionTreeClassifier(random_state=42),
'Bagging':BaggingClassifier(n_estimators=100,random_state=42),
'AdaBoost':AdaBoostClassifier(DecisionTreeClassifier(max_depth=4),n_estimators=100,random_state=42),
'Random forest':RandomForestClassifier(n_estimators=100,random_state=42)}
cv=StratifiedKFold(5,shuffle=True,random_state=42)
rows=[]
for name,m in models.items():
    scores=cross_val_score(m,a,c,cv=cv,scoring='f1_macro')
    rows.append(dict(name=name,mean=scores.mean(),sd=scores.std(),folds=scores.tolist()))
    print(rows[-1],flush=True)
winner=max(rows,key=lambda r:r['mean'])['name']
for row in rows:
    m=models[row['name']].fit(a,c)
    pred=m.predict(b)
    row.update(train=m.score(a,c),test=accuracy_score(d,pred),f1=f1_score(d,pred,average='macro'))
    if row['name']==winner:
        joblib.dump(m,'model.joblib',compress=3)
        matrix=confusion_matrix(d,pred).tolist()
json.dump(dict(rows=rows,winner=winner,matrix=matrix),open('scores.json','w'),indent=2)
json.dump({k:[[x.astype(int).tolist(),int(t)] for x,t in zip(xx,yy)] for k,xx,yy in [('train',a,c),('test',b,d)]},open('samples.json','w'))
