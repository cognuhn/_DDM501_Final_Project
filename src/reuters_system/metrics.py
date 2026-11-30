import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, hamming_loss,
                             precision_recall_fscore_support)


def tune_thresholds(y, scores, min_support=5):
    grid = np.arange(.05, .801, .025)
    global_t = float(max(grid, key=lambda t: f1_score(y, scores >= t, average='micro', zero_division=0)))
    result = np.full(y.shape[1], global_t)
    for j in range(y.shape[1]):
        if y[:, j].sum() >= min_support:
            result[j] = max(grid, key=lambda t: f1_score(y[:,j], scores[:,j] >= t, zero_division=0))
    return global_t, result


def evaluate(y, pred, labels, fit_counts):
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, zero_division=0)
    out = {'micro_f1':float(f1_score(y,pred,average='micro',zero_division=0)),
           'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
           'samples_f1':float(f1_score(y,pred,average='samples',zero_division=0)),
           'hamming_loss':float(hamming_loss(y,pred)), 'exact_set_accuracy':float(accuracy_score(y,pred)),
           'per_label':{l:{'precision':float(precision[i]),'recall':float(recall[i]),
                            'f1':float(f1[i]),'support':int(support[i])} for i,l in enumerate(labels)}}
    counts = np.asarray(fit_counts)
    out['frequency_slices'] = {}
    for name, mask in [('rare',counts<20),('medium',(counts>=20)&(counts<100)),('frequent',counts>=100)]:
        out['frequency_slices'][name] = {'label_count':int(mask.sum()),
            'macro_f1':float(f1[mask].mean()) if mask.any() else None}
    return out


def parent_targets(y, labels, tax):
    out = np.zeros((len(y),len(tax['parents'])), dtype=int)
    for j, label in enumerate(labels):
        out[:,tax['parents'].index(tax['leaf_to_parent'][label])] |= y[:,j].astype(int)
    return out
