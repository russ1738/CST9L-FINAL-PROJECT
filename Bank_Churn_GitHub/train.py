"""Original PDF methodology: static SMOTE before standard classifiers."""
import argparse
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from scipy.stats import chi2

NUM = ['CreditScore','Age','Tenure','Balance','NumOfProducts','EstimatedSalary']
BINARY = ['HasCrCard','IsActiveMember']
FEATURES = NUM + BINARY + ['Gender','Geography']
NAMES = ['Logistic Regression', 'Decision Tree', 'Random Forest']
SEED = 42

def train(csv, out):
    df = pd.read_csv(csv)
    X, y = df[FEATURES], df['Exited'].astype(int)
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
    prep = ColumnTransformer([
        ('numeric',make_pipeline(SimpleImputer(strategy='mean'),StandardScaler()),NUM),
        ('binary',SimpleImputer(strategy='most_frequent'),BINARY),
        ('gender',make_pipeline(SimpleImputer(strategy='most_frequent'),OrdinalEncoder(categories=[['Female','Male']])),['Gender']),
        ('geography',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),['Geography'])
    ])
    xtr=prep.fit_transform(Xtr); xte=prep.transform(Xte)
    xb,yb=SMOTE(k_neighbors=5,random_state=SEED).fit_resample(xtr,ytr)
    models={}; rows=[]; stats=[]
    for name,constructor in zip(NAMES,[lambda: LogisticRegression(penalty='l2',C=1.0,solver='lbfgs',max_iter=1000,random_state=SEED),lambda: DecisionTreeClassifier(criterion='gini',random_state=SEED),lambda: RandomForestClassifier(n_estimators=100,criterion='gini',random_state=SEED,n_jobs=2)]):
        predictions=[]
        for cond,xx,yy in [('Baseline',xtr,ytr),('SMOTE',xb,yb)]:
            model=constructor().fit(xx,yy); models[f'{name} | {cond}']=model
            score=model.predict_proba(xte)[:,1]; pred=(score>=.5).astype(int); predictions.append(pred)
            tn,fp,fn,tp=confusion_matrix(yte,pred,labels=[0,1]).ravel()
            rows.append(dict(Model=name,Condition=cond,TN=tn,FP=fp,FN=fn,TP=tp,Accuracy=accuracy_score(yte,pred),Precision=precision_score(yte,pred,zero_division=0),Recall=recall_score(yte,pred,zero_division=0),F1=f1_score(yte,pred,zero_division=0),ROC_AUC=roc_auc_score(yte,score)))
        correct0=predictions[0]==yte.to_numpy(); correct1=predictions[1]==yte.to_numpy(); b=int((correct0&~correct1).sum()); c=int((~correct0&correct1).sum()); stat=max(0,abs(b-c)-1)**2/(b+c) if b+c else 0.
        stats.append(dict(Model=name,Baseline_only_correct=b,SMOTE_only_correct=c,Chi_square=stat,P_value=chi2.sf(stat,1)))
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    joblib.dump({'preprocessor':prep,'models':models},out/'model.joblib',compress=5)
    pd.DataFrame(rows).to_csv(out/'Table_I_Test_Performance.csv',index=False)
    pd.DataFrame(stats).to_csv(out/'Table_II_McNemar.csv',index=False)
    counts=lambda v:{str(k):int(n) for k,n in pd.Series(v).value_counts().sort_index().items()}
    (out/'training_summary.json').write_text(json.dumps({'seed':SEED,'train':counts(ytr),'after_smote':counts(yb),'test':counts(yte)},indent=2))
    print(pd.DataFrame(rows).to_string(index=False)); print('Saved to',out)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--csv',default='Churn_Modelling.csv'); p.add_argument('--out',default='churn_results'); a=p.parse_args(); train(a.csv,a.out)
