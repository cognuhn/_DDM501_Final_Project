"""Trusted local model bundles and deterministic hierarchy-aware routing."""
import json
from pathlib import Path
import joblib
import numpy as np
from .taxonomy import closure


def resolve_artifact(path):
    """Resolve portable pointer references relative to their containing file."""
    path=Path(path).resolve()
    seen=set()
    while path.is_file() and path.suffix=='.json':
        if path in seen:
            raise ValueError('Cyclic artifact pointer')
        seen.add(path)
        pointer=json.loads(path.read_text(encoding='utf-8'))
        target=Path(pointer['artifact'])
        path=(target if target.is_absolute() else path.parent/target).resolve()
    return path


def load_bundle(path):
    path = resolve_artifact(path)
    if (path/'bert_config.json').exists():
        from .bert import load_bert
        return load_bert(path)
    return joblib.load(path/'bundle.joblib')


def probabilities(bundle, texts):
    if bundle.get('kind') == 'bert':
        from .bert import bert_probabilities
        return bert_probabilities(bundle,texts)
    return bundle['classifier'].predict_proba(bundle['vectorizer'].transform(texts))


def classify(bundle, text):
    scores = probabilities(bundle,[text])[0]
    labels = [l for l,s,t in zip(bundle['labels'],scores,bundle['thresholds']) if s>=t]
    ood = float(bundle['ood'].score([text])[0])
    status = 'review_ood' if ood>bundle['ood'].threshold else ('routed' if labels else 'review_low_confidence')
    parents = closure(labels,bundle['taxonomy'])
    return {'labels':labels,'parents':parents,
            'queues':sorted({bundle['taxonomy']['route_map'][p] for p in parents}) if status=='routed' else ['queue.manual_review'],
            'status':status,'model_version':bundle['version'], 'taxonomy_version':bundle['taxonomy']['version'],
            'raw_scores':dict(zip(bundle['labels'],map(float,scores))),
            'ood_score':ood,'ood_threshold':bundle['ood'].threshold,'ood_method':'centroid_distance_heuristic'}


def explain_linear(bundle, text, label, top_k=10):
    if bundle.get('kind') != 'baseline':
        raise ValueError('Linear explanation is available only for baseline bundles')
    if label not in bundle['labels']:
        raise ValueError('Unknown label')
    x = bundle['vectorizer'].transform([text])
    estimator = bundle['classifier'].estimators_[bundle['labels'].index(label)]
    if not hasattr(estimator,'coef_'):
        return {'label':label,'method':'linear_logit_contributions','features':[]}
    contributions = x.multiply(estimator.coef_).tocoo()
    order = np.argsort(np.abs(contributions.data))[::-1][:top_k]
    names = bundle['vectorizer'].get_feature_names_out()
    return {'label':label,'method':'linear_logit_contributions',
            'intercept':float(estimator.intercept_[0]),
            'features':[{'feature':str(names[contributions.col[i]]),'contribution':float(contributions.data[i])} for i in order]}


def explain_lime(bundle, text, label, samples=500):
    """Optional, slower local surrogate explanation of one sigmoid output."""
    from lime.lime_text import LimeTextExplainer
    if label not in bundle['labels']:
        raise ValueError('Unknown label')
    j=bundle['labels'].index(label)
    def binary_scores(texts):
        p=probabilities(bundle,texts)[:,j]
        return np.column_stack([1-p,p])
    explainer=LimeTextExplainer(class_names=['absent',label],random_state=bundle['seed'])
    explanation=explainer.explain_instance(text,binary_scores,labels=(1,),num_features=10,num_samples=samples)
    return {'label':label,'method':'LIME local surrogate; perturbation dependent',
            'local_surrogate_r2':float(explanation.score),'samples':samples,
            'features':[{'feature':f,'weight':float(w)} for f,w in explanation.as_list(label=1)]}
