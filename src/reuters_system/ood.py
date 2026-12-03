"""Representation-distance heuristic and held-out-topic simulation."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.preprocessing import normalize


class DistanceGate:
    def fit(self, texts, y):
        self.vectorizer = TfidfVectorizer(max_features=30000, sublinear_tf=True)
        x = self.vectorizer.fit_transform(texts)
        self.centroids = normalize(np.vstack([np.asarray(x[y[:,j].astype(bool)].mean(axis=0)).ravel()
            if y[:,j].any() else np.zeros(x.shape[1]) for j in range(y.shape[1])]))
        self.threshold = 1.0
        return self

    def score(self, texts):
        return 1 - np.asarray(self.vectorizer.transform(texts) @ self.centroids.T).max(axis=1)

    def calibrate(self, id_texts, false_rejection_budget=.05):
        if not 0 < false_rejection_budget < 1:
            raise ValueError('False rejection budget must be in (0,1)')
        self.threshold = float(np.quantile(self.score(id_texts), 1-false_rejection_budget, method='higher'))
        self.false_rejection_budget = false_rejection_budget
        return self


def partition_topics(rows, proxy_topics, unseen_topics):
    """Assign entire normalized-text groups before any known-class fitting.

    A group spanning row-level roles is quarantined, retaining every original
    ID and label set. No held-out copy can leave its known-only twin in fit.
    """
    from collections import defaultdict
    from .data import text_hash
    if proxy_topics & unseen_topics:
        raise ValueError('Proxy and unseen unknown topic sets must be disjoint')
    unknown = proxy_topics | unseen_topics
    result = {'known':[], 'proxy':[], 'unseen':[], 'mixed':[], 'conflict':[]}
    groups=defaultdict(list)
    for r in rows:
        groups[text_hash(r['text'])].append(r)
    def role(r):
        labels = set(r['labels'])
        if not labels & unknown:
            key = 'known'
        elif labels & (labels-unknown) or (labels & proxy_topics and labels & unseen_topics):
            key = 'mixed'
        elif labels <= proxy_topics:
            key = 'proxy'
        elif labels <= unseen_topics:
            key = 'unseen'
        else:
            key = 'mixed'
        return key
    for group in groups.values():
        roles={role(r) for r in group}
        key=next(iter(roles)) if len(roles)==1 else 'conflict'
        result[key].extend(group)
    return result


def detection_metrics(id_scores, unknown_scores, threshold, tpr=.95):
    y = np.r_[np.zeros(len(id_scores)), np.ones(len(unknown_scores))]
    scores = np.r_[id_scores,unknown_scores]
    fpr, recall, _ = roc_curve(y,scores)
    return {'auroc':float(roc_auc_score(y,scores)), 'aupr_ood_positive':float(average_precision_score(y,scores)),
            'fpr_at_tpr':float(fpr[np.flatnonzero(recall>=tpr)[0]]), 'specified_tpr':tpr,
            'id_rejection_rate':float((id_scores>threshold).mean()),
            'ood_recall_at_gate':float((unknown_scores>threshold).mean())}


def run_simulation(data_dir, proxy_topics, unseen_topics, output, seed=42):
    """Only official training data enters simulation, including its simulated test."""
    from pathlib import Path
    from sklearn.preprocessing import MultiLabelBinarizer
    from .data import read_jsonl, split_training, write_json, text_hash
    rows = read_jsonl(Path(data_dir)/'fit.jsonl') + read_jsonl(Path(data_dir)/'validation.jsonl')
    available = {l for r in rows for l in r['labels']}
    if not (proxy_topics | unseen_topics) <= available:
        raise ValueError('Unknown requested topics')
    p = partition_topics(rows, proxy_topics, unseen_topics)
    train, hold = split_training(p['known'], .3, seed)
    calibration, id_test = split_training(hold, .5, seed+1)
    unseen=p['unseen']
    known_hashes={text_hash(r['text']) for r in train+calibration+id_test}
    heldout_hashes={text_hash(r['text']) for key in ['proxy','unseen','mixed','conflict'] for r in p[key]}
    if known_hashes & heldout_hashes:
        raise ValueError('OOD normalized-text group isolation failed')
    if not all([train,calibration,id_test,p['proxy'],unseen]):
        raise ValueError('Insufficient rows for the requested held-out protocol')
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform([r['labels'] for r in train])
    gate = DistanceGate().fit([r['text'] for r in train],y).calibrate([r['text'] for r in calibration])
    # Proxy topics are development diagnostics only; ID budget fixes the gate.
    result = {'protocol':'held-out-topic simulation; no official final-test use',
        'score':'1 - maximum cosine similarity to train-only TF-IDF class centroids (heuristic)',
        'proxy_topics':sorted(proxy_topics),'unseen_topics':sorted(unseen_topics),
        'threshold':gate.threshold,'id_false_rejection_budget':.05,
        'counts':{**{k:len(v) for k,v in p.items()},'known_fit':len(train),
                  'id_calibration':len(calibration),'id_test':len(id_test),'unseen_test':len(unseen)},
        'partition_group_counts':{k:len({text_hash(r['text']) for r in group}) for k,group in p.items()},
        'known_heldout_normalized_overlap':len(known_hashes & heldout_hashes),
        'known_only_rows_quarantined':sum(not(set(r['labels'])&(proxy_topics|unseen_topics)) for r in p['conflict']),
        'known_labels_lost_to_group_quarantine':sorted({l for r in rows for l in r['labels'] if l not in proxy_topics|unseen_topics}-{l for r in p['known'] for l in r['labels']}),
        'conflict_documents':[{'id':r['id'],'labels':r['labels']} for r in p['conflict']],
        'proxy_development':detection_metrics(gate.score([r['text'] for r in calibration]),
                                            gate.score([r['text'] for r in p['proxy']]),gate.threshold),
        'unseen_test':detection_metrics(gate.score([r['text'] for r in id_test]),
                                      gate.score([r['text'] for r in unseen]),gate.threshold),
        'mixed_document_rejection_rate':float((gate.score([r['text'] for r in p['mixed']])>gate.threshold).mean()) if p['mixed'] else None,
        'conflicting_group_rejection_rate':float((gate.score([r['text'] for r in p['conflict']])>gate.threshold).mean()) if p['conflict'] else None,
        'quarantine_note':'Groups spanning known/proxy/unseen/mixed roles are excluded from primary OOD evaluation; rows and labels retained separately. Duplicate rows within one partition are dependent observations.'}
    write_json(output,result)
    return result
