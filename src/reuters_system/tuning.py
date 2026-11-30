"""Repeated grouped holdout tuning entirely within the prepared fit partition."""
from pathlib import Path
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from .data import read_jsonl, split_training, text_hash, write_json
from .metrics import evaluate, tune_thresholds


def tune_regularization(data, output, c_values=(.5,4,16), repeats=3, max_features=40000, seed=100):
    data=Path(data)
    rows=read_jsonl(data/'fit.jsonl')
    labels=json.loads((data/'metadata.json').read_text(encoding='utf-8'))['labels']
    mlb=MultiLabelBinarizer(classes=labels); mlb.fit([labels])
    trials=[]
    for repeat in range(repeats):
        inner, outer=split_training(rows,.2,seed+repeat)
        fit, calibration=split_training(inner,.2,seed+100+repeat)
        if not outer or not calibration:
            raise ValueError('Insufficient grouped rows for nested calibration/evaluation')
        y=mlb.transform([r['labels'] for r in fit]); yc=mlb.transform([r['labels'] for r in calibration])
        yo=mlb.transform([r['labels'] for r in outer])
        vectorizer=TfidfVectorizer(ngram_range=(1,2),max_features=max_features,sublinear_tf=True,strip_accents='unicode')
        x=vectorizer.fit_transform([r['text'] for r in fit])
        xc=vectorizer.transform([r['text'] for r in calibration]); xo=vectorizer.transform([r['text'] for r in outer])
        for c in c_values:
            if c<=0:
                raise ValueError('Regularization C must be positive')
            model=OneVsRestClassifier(LogisticRegression(C=c,max_iter=400,solver='liblinear',random_state=seed+repeat),n_jobs=1).fit(x,y)
            _,thresholds=tune_thresholds(yc,model.predict_proba(xc))
            m=evaluate(yo,model.predict_proba(xo)>=thresholds,labels,y.sum(axis=0))
            trials.append({'repeat':repeat,'c':c,'macro_f1':m['macro_f1'],'micro_f1':m['micro_f1'],
                'fit_count':len(fit),'calibration_count':len(calibration),'evaluation_count':len(outer),
                'fit_min_support':int(y.sum(axis=0).min()),
                'evaluation_missing_labels':[l for l,n in zip(labels,yo.sum(axis=0)) if n==0],
                'duplicate_group_overlap':len({text_hash(r['text']) for r in fit}&{text_hash(r['text']) for r in outer+calibration})})
    means=[{'c':c,'mean_macro_f1':float(np.mean([t['macro_f1'] for t in trials if t['c']==c])),
            'mean_micro_f1':float(np.mean([t['micro_f1'] for t in trials if t['c']==c]))} for c in c_values]
    selected=max(means,key=lambda m:(m['mean_macro_f1'],m['mean_micro_f1']))
    result={'protocol':'nested calibration within repeated grouped holdouts of FIT ONLY; not disjoint k-fold CV',
        'seed':seed,'repeats':repeats,'trials':trials,'means':means,'selected_c':selected['c'],
        'rare_label_caveat':'Every training label retained in fit; validation gaps are disclosed. No use of main validation or final test.'}
    write_json(output,result)
    return result
