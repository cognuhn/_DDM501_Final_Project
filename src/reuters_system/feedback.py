"""Human feedback, replay retraining safeguards and immutable promotion gates."""
import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from .data import text_hash, write_json, write_jsonl


def validate_feedback(row, metadata):
    if not isinstance(row.get('text'),str) or not row['text'].strip() or len(row['text'])>100000:
        raise ValueError('Feedback text must contain 1..100000 characters')
    if not isinstance(row.get('reviewer'),str) or not row['reviewer'].strip():
        raise ValueError('A human reviewer is required')
    labels = row.get('labels')
    if not isinstance(labels,list) or any(not isinstance(l,str) for l in labels):
        raise ValueError('Labels must be a list of topic strings')
    if len(set(labels))!=len(labels) or not set(labels)<=set(metadata['labels']):
        raise ValueError('Unknown or duplicate labels')
    decision = row.get('decision')
    if decision not in ['confirmed','rejected_ood']:
        raise ValueError('Decision must be confirmed or rejected_ood')
    if (decision=='confirmed' and not labels) or (decision=='rejected_ood' and labels):
        raise ValueError('Confirmed feedback needs labels; OOD rejection must have no labels')
    blocked_ids = set(metadata.get('test_ids',[])) | set(metadata.get('validation_ids',[]))
    blocked_hashes = set(metadata.get('test_hashes',[])) | set(metadata.get('validation_hashes',[]))
    if row.get('document_id') in blocked_ids or text_hash(row['text']) in blocked_hashes:
        raise ValueError('Final-test and untouched-validation documents are blocked from feedback')


class Store:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY, payload TEXT NOT NULL, model_version TEXT NOT NULL, created_at TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS routing (id INTEGER PRIMARY KEY, document_id TEXT, status TEXT NOT NULL, queues TEXT NOT NULL, model_version TEXT NOT NULL, created_at TEXT NOT NULL)')

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=15)
        try:
            with db:
                yield db
        finally:
            db.close()

    def feedback(self, row, version):
        with self.connect() as db:
            cur=db.execute('INSERT INTO feedback(payload,model_version,created_at) VALUES(?,?,?)',
                (json.dumps(row,ensure_ascii=False),version,datetime.now(timezone.utc).isoformat()))
            return cur.lastrowid

    def feedback_rows(self):
        with self.connect() as db:
            return [json.loads(row[0]) for row in db.execute('SELECT payload FROM feedback ORDER BY id')]

    def event(self, document_id, result):
        with self.connect() as db:
            db.execute('INSERT INTO routing(document_id,status,queues,model_version,created_at) VALUES(?,?,?,?,?)',
                (document_id,result['status'],json.dumps(result['queues']),result['model_version'],datetime.now(timezone.utc).isoformat()))


def export_feedback(db, artifact, output):
    from .model import load_bundle
    bundle = load_bundle(artifact)
    confirmed, rejected = [], []
    seen = set()
    for row in Store(db).feedback_rows():
        validate_feedback(row,bundle['metadata'])
        key=(text_hash(row['text']),tuple(sorted(row['labels'])),row['decision'])
        if key in seen:
            continue
        seen.add(key)
        (confirmed if row['decision']=='confirmed' else rejected).append(row)
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists() or output.with_suffix('.rejected.jsonl').exists():
        raise FileExistsError('Choose a new feedback export path')
    write_jsonl(output,confirmed)
    write_jsonl(output.with_suffix('.rejected.jsonl'),rejected)
    return {'confirmed':len(confirmed),'rejected_ood':len(rejected),'output':str(output)}


def passes_gate(old, new, tolerance=.005):
    return new['macro_f1']+1e-12>=old['macro_f1'] and new['micro_f1']+tolerance+1e-12>=old['micro_f1']


def artifact_digest(path):
    from .model import resolve_artifact
    path=resolve_artifact(path)
    digest=hashlib.sha256()
    for p in sorted(Path(path).rglob('*')):
        if p.is_file():
            digest.update(p.relative_to(path).as_posix().encode())
            with p.open('rb') as f:
                for chunk in iter(lambda:f.read(1024*1024),b''):
                    digest.update(chunk)
    return digest.hexdigest()


def gate_candidate(incumbent, candidate, data, output, tolerance=.005):
    from .model import load_bundle, probabilities, resolve_artifact
    from .data import read_jsonl
    from .metrics import evaluate
    from sklearn.preprocessing import MultiLabelBinarizer
    incumbent,candidate=resolve_artifact(incumbent),resolve_artifact(candidate)
    old, new=load_bundle(incumbent),load_bundle(candidate)
    metadata=json.loads((Path(data)/'metadata.json').read_text(encoding='utf-8'))
    if old['labels']!=new['labels'] or old['taxonomy']!=new['taxonomy']:
        raise ValueError('Label order and taxonomy must match for promotion')
    for bundle in [old,new]:
        for key in ['validation_ids','validation_hashes','test_ids','test_hashes','archive_sha256']:
            if bundle['metadata'].get(key)!=metadata.get(key):
                raise ValueError('Candidate and incumbent must use the identical untouched evaluation partition')
    rows=read_jsonl(Path(data)/'validation.jsonl')
    if sorted(r['id'] for r in rows)!=sorted(metadata['validation_ids']) or sorted({text_hash(r['text']) for r in rows})!=sorted(metadata['validation_hashes']):
        raise ValueError('Validation partition integrity mismatch')
    mlb=MultiLabelBinarizer(classes=old['labels'])
    y=mlb.fit_transform([r['labels'] for r in rows])
    metrics=[]
    for bundle in [old,new]:
        m=evaluate(y,probabilities(bundle,[r['text'] for r in rows])>=bundle['thresholds'],bundle['labels'],bundle['fit_counts'])
        metrics.append({k:m[k] for k in ['macro_f1','micro_f1']})
    result={'passed':passes_gate(*metrics,tolerance),'incumbent':str(Path(incumbent).resolve()),
        'candidate':str(Path(candidate).resolve()),'incumbent_metrics':metrics[0],'candidate_metrics':metrics[1],
        'candidate_digest':artifact_digest(candidate),'incumbent_digest':artifact_digest(incumbent),
        'micro_tolerance':tolerance,'macro_tolerance':0,'evaluation_split':'untouched validation',
        'created_at':datetime.now(timezone.utc).isoformat()}
    write_json(output,result)
    return result


def atomic_pointer(pointer, value):
    pointer=Path(pointer)
    pointer.parent.mkdir(parents=True,exist_ok=True)
    temp=pointer.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    os.replace(temp,pointer)


def activate(candidate, gate, pointer):
    from .model import resolve_artifact
    report=json.loads(Path(gate).read_text(encoding='utf-8'))
    candidate=str(resolve_artifact(candidate))
    if not report.get('passed') or report.get('candidate')!=candidate:
        raise ValueError('A passing gate bound to this candidate is required')
    if artifact_digest(candidate)!=report.get('candidate_digest') or artifact_digest(report['incumbent'])!=report.get('incumbent_digest'):
        raise ValueError('Artifact changed after evaluation')
    if Path(pointer).exists():
        current=str(resolve_artifact(pointer))
        if current!=report['incumbent']:
            raise ValueError('Active incumbent changed; reevaluate candidate')
    base=Path(pointer).resolve().parent
    def portable(target):
        return Path(os.path.relpath(target,base)).as_posix()
    result={'artifact':portable(candidate),'previous':portable(report['incumbent']),'gate':portable(Path(gate).resolve()),
            'changed_at':datetime.now(timezone.utc).isoformat()}
    atomic_pointer(pointer,result)
    return result


def rollback(pointer):
    current=json.loads(Path(pointer).read_text(encoding='utf-8'))
    previous=current.get('previous')
    if not previous or not (Path(pointer).resolve().parent/previous).is_dir():
        raise ValueError('No previous artifact is available')
    result={'artifact':current['previous'],'previous':current['artifact'],
            'action':'rollback','changed_at':datetime.now(timezone.utc).isoformat()}
    atomic_pointer(pointer,result)
    return result
