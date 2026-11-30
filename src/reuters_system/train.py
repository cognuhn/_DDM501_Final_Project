import json
import platform
import time
from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from .data import read_jsonl, write_json, text_hash
from .metrics import evaluate, tune_thresholds, parent_targets
from .taxonomy import taxonomy
from .ood import DistanceGate
from .model import load_bundle, probabilities


def train_baseline(data_dir, output, version, max_features=40000, seed=42, min_support=5, feedback=None, mlflow_uri=None, c=4.0):
    data_dir, output = Path(data_dir), Path(output)
    if output.exists():
        raise FileExistsError('Artifacts are immutable; choose a new output directory')
    metadata = json.loads((data_dir/'metadata.json').read_text(encoding='utf-8'))
    fit = read_jsonl(data_dir/'fit.jsonl')
    if feedback:
        from .feedback import validate_feedback
        for row in read_jsonl(feedback):
            validate_feedback(row,metadata)
            if row['decision']=='confirmed':
                fit.append({'id':row.get('document_id','feedback'),'text':row['text'],'labels':row['labels']})
    val = read_jsonl(data_dir/'validation.jsonl')
    labels = metadata['labels']
    mlb = MultiLabelBinarizer(classes=labels)
    y = mlb.fit_transform([r['labels'] for r in fit])
    yv = mlb.transform([r['labels'] for r in val])
    vectorizer = TfidfVectorizer(ngram_range=(1,2),max_features=max_features,sublinear_tf=True,strip_accents='unicode')
    x = vectorizer.fit_transform([r['text'] for r in fit])
    classifier = OneVsRestClassifier(LogisticRegression(C=c,max_iter=400,solver='liblinear',random_state=seed),n_jobs=1)
    start = time.perf_counter()
    classifier.fit(x,y)
    score = classifier.predict_proba(vectorizer.transform([r['text'] for r in val]))
    global_t, per = tune_thresholds(yv,score,min_support)
    tax = taxonomy(labels)
    bundle = {'kind':'baseline','version':version,'labels':labels,'taxonomy':tax,'vectorizer':vectorizer,
        'classifier':classifier,'thresholds':per,'global_threshold':global_t,'fit_counts':y.sum(axis=0),
        'ood':DistanceGate().fit([r['text'] for r in fit],y).calibrate([r['text'] for r in val]),
        'metadata':metadata,'seed':seed,'threshold_min_support':min_support}
    report = {'version':version,'fit_seconds':time.perf_counter()-start,'fit_count':len(fit),
        'validation_count':len(val),'global_threshold':global_t,'threshold_min_support':min_support,
        'threshold_fallback_labels':[l for l,n in zip(labels,yv.sum(axis=0)) if n<min_support],
        'validation_comparison':{name:evaluate(yv,score>=t,labels,y.sum(axis=0))
            for name,t in [('fixed_0.5',.5),('global',global_t),('support_aware',per)]},
        'selected_method':'support_aware (prespecified)', 'config':{'C':c,'max_features':max_features,'seed':seed}}
    output.mkdir(parents=True)
    joblib.dump(bundle,output/'bundle.joblib')
    write_json(output/'manifest.json',{'version':version,'kind':'baseline','labels':labels,'taxonomy':tax,
               'thresholds':per.tolist(),'archive_sha256':metadata.get('archive_sha256'),'config':report['config']})
    write_json(output/'training_report.json',report)
    if mlflow_uri:
        import mlflow
        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment('Reuters-topic9')
        with mlflow.start_run(run_name=version):
            mlflow.log_params(report['config'])
            mlflow.log_metrics({k:v for k,v in report['validation_comparison']['support_aware'].items() if isinstance(v,float)})
            mlflow.log_artifacts(str(output))
    return report


def evaluate_bundle(artifact, data_dir, output, split='test'):
    bundle = load_bundle(artifact)
    rows = read_jsonl(Path(data_dir)/f'{split}.jsonl')
    mlb = MultiLabelBinarizer(classes=bundle['labels'])
    y = mlb.fit_transform([r['labels'] for r in rows])
    pred = probabilities(bundle,[r['text'] for r in rows]) >= bundle['thresholds']
    result = {'split':split,'version':bundle['version'],'leaf':evaluate(y,pred,bundle['labels'],bundle['fit_counts'])}
    tax = bundle['taxonomy']
    result['parent'] = evaluate(parent_targets(y,bundle['labels'],tax),parent_targets(pred,bundle['labels'],tax),
                                tax['parents'],parent_targets(mlb.transform([r['labels'] for r in read_jsonl(Path(data_dir)/'fit.jsonl')]),bundle['labels'],tax).sum(axis=0))
    if split=='test':
        known = set(bundle['metadata']['train_hashes'])
        mask = np.array([text_hash(r['text']) not in known for r in rows])
        result['decontaminated_sensitivity'] = {'excluded':int((~mask).sum()),'remaining':int(mask.sum()),
            'leaf':evaluate(y[mask],pred[mask],bundle['labels'],bundle['fit_counts'])}
    write_json(output,result)
    return result


def benchmark(artifact, data_dir, output, repetitions=100):
    bundle = load_bundle(artifact)
    rows = read_jsonl(Path(data_dir)/'validation.jsonl')
    from .model import classify
    classify(bundle,rows[0]['text'])
    timings = []
    for i in range(repetitions):
        start = time.perf_counter()
        classify(bundle,rows[i%len(rows)]['text'])
        timings.append((time.perf_counter()-start)*1000)
    result = {'scope':'in-process single-document classification including OOD and routing, excluding HTTP',
        'repetitions':repetitions,'p50_ms':float(np.percentile(timings,50)),'p95_ms':float(np.percentile(timings,95)),
        'platform':platform.platform(),'processor':platform.processor(),'python':platform.python_version()}
    write_json(output,result)
    return result
