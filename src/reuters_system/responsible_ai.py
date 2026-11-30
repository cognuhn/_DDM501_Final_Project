"""Observable diagnostics, not demographic fairness claims."""
import numpy as np
from .metrics import evaluate


def diagnostic_slices(texts,y,pred,labels,fit_counts):
    lengths=np.array([len(t.split()) for t in texts])
    slices={}
    for name,mask in [('short',lengths<50),('medium',(lengths>=50)&(lengths<200)),('long',lengths>=200)]:
        slices[name]={'documents':int(mask.sum()),'metrics':evaluate(y[mask],pred[mask],labels,fit_counts) if mask.any() else None}
    return {'length_slices':slices,'frequency_slices':evaluate(y,pred,labels,fit_counts)['frequency_slices'],
        'protected_group_fairness':'unmeasured: no protected-attribute ground truth',
        'intended_use':'English financial news routing; human review required for uncertainty/OOD',
        'limitations':['Reuters does not represent enterprise email or demographic groups',
                      'Topic imbalance can suppress rare-topic recall; slices are diagnostic rather than fairness guarantees']}


def run_diagnostics(artifact,data,output,limit=100):
    from pathlib import Path
    from sklearn.preprocessing import MultiLabelBinarizer
    from .data import read_jsonl,write_json
    from .model import load_bundle,probabilities
    bundle=load_bundle(artifact)
    rows=read_jsonl(Path(data)/'validation.jsonl')
    texts=[r['text'] for r in rows]
    mlb=MultiLabelBinarizer(classes=bundle['labels'])
    y=mlb.fit_transform([r['labels'] for r in rows])
    scores=probabilities(bundle,texts); pred=scores>=bundle['thresholds']
    report=diagnostic_slices(texts,y,pred,bundle['labels'],bundle['fit_counts'])
    changed=['  '.join(t.lower().split()) for t in texts[:limit]]
    perturbed=probabilities(bundle,changed)
    report['case_whitespace_perturbation']={'documents':len(changed),
        'mean_absolute_score_delta':float(np.abs(scores[:len(changed)]-perturbed).mean()),
        'prediction_set_change_rate':float(((perturbed>=bundle['thresholds'])!=pred[:len(changed)]).any(axis=1).mean())}
    report['split']='validation only'
    write_json(output,report)
    return report
