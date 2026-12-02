import json
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient
from reuters_system.data import write_json, write_jsonl, text_hash
from reuters_system.train import train_baseline, evaluate_bundle, benchmark
from reuters_system.model import load_bundle, classify, explain_linear
from reuters_system.feedback import Store, export_feedback, gate_candidate, activate, rollback


@pytest.fixture
def trained(tmp_path):
    data=tmp_path/'data'; data.mkdir()
    fit=[{'id':f'training/{i}','text':f'petroleum oil crude energy producer number{i}' if i%2 else f'company profit earnings dividend stock number{i}',
          'labels':['crude'] if i%2 else ['earn']} for i in range(12)]
    val=[{'id':'training/20','text':'crude petroleum oil producers','labels':['crude']},
         {'id':'training/21','text':'company earnings profit dividend','labels':['earn']}]
    test=[{'id':'test/1','text':'company reports earnings profit stock','labels':['earn']},
          {'id':'test/2','text':'crude oil energy petroleum','labels':['crude']}]
    for name,rows in [('fit',fit),('validation',val),('test',test)]:
        write_jsonl(data/f'{name}.jsonl',rows)
    meta={'labels':['crude','earn'],'archive_sha256':'test-fixture','fit_support':{'crude':6,'earn':6},
          'train_hashes':[text_hash(r['text']) for r in fit+val]}
    for name,rows in [('test',test),('validation',val)]:
        meta[name+'_ids']=[r['id'] for r in rows]; meta[name+'_hashes']=sorted({text_hash(r['text']) for r in rows})
    write_json(data/'metadata.json',meta)
    artifact=tmp_path/'v1'
    train_baseline(data,artifact,'v1',max_features=200)
    return data,artifact,tmp_path


def test_trained_bundle_routes_explains_and_evaluates_all_labels(trained):
    data,artifact,tmp=trained
    bundle=load_bundle(artifact)
    result=classify(bundle,'company profit earnings dividend stock')
    assert result['status']=='routed'
    assert 'earn' in result['labels'] and 'corporate' in result['parents']
    assert result['queues']==['queue.corporate']
    explanation=explain_linear(bundle,'company profit earnings dividend stock','earn')
    assert any(x['contribution']>0 for x in explanation['features'])
    result=evaluate_bundle(artifact,data,tmp/'eval.json')
    assert result['leaf']['micro_f1']==1
    assert result['decontaminated_sensitivity']['excluded']==0
    assert benchmark(artifact,data,tmp/'latency.json',3)['p95_ms']>0
    with pytest.raises(FileExistsError):
        train_baseline(data,artifact,'v1')


def test_no_forced_top_one_and_distinct_ood_status(trained):
    _,artifact,_=trained
    bundle=load_bundle(artifact)
    bundle['thresholds']=np.ones(2)*1.01
    bundle['ood'].threshold=1.01
    low=classify(bundle,'oil petroleum')
    assert low['labels']==[] and low['status']=='review_low_confidence'
    bundle['ood'].threshold=-1
    assert classify(bundle,'oil petroleum')['status']=='review_ood'


def test_api_records_local_events_feedback_and_blocks_holdout(trained):
    from reuters_system.api import create_app
    _,artifact,tmp=trained
    with TestClient(create_app(str(artifact),str(tmp/'api.db'))) as client:
        assert client.get('/ready').status_code==200
        result=client.post('/v1/classify',json={'text':'oil petroleum crude energy','document_id':"quote' id"})
        assert result.status_code==200
        assert client.get('/metrics').status_code==200
        assert 'quote' not in client.get('/metrics').text
        row={'text':'new crude petroleum output news','labels':['crude'],'decision':'confirmed','reviewer':'human'}
        assert client.post('/v1/feedback',json=row).status_code==201
        assert client.post('/v1/feedback',json=row|{'document_id':'test/1'}).status_code==422
        assert client.post('/v1/explain',json={'text':'oil crude petroleum','label':'crude'}).status_code==200


def test_feedback_replay_gate_activation_rollback_and_tamper_detection(trained):
    data,artifact,tmp=trained
    store=Store(tmp/'review.db')
    row={'text':'new petroleum company oil production report','document_id':'new1','labels':['crude'],
         'decision':'confirmed','reviewer':'human'}
    store.feedback(row,'v1'); store.feedback(row,'v1')
    store.feedback(row|{'text':'poetry art and dance','labels':[],'decision':'rejected_ood'},'v1')
    exported=tmp/'feedback.jsonl'
    counts=export_feedback(tmp/'review.db',artifact,exported)
    assert counts['confirmed']==1 and counts['rejected_ood']==1
    candidate=tmp/'v2'
    report=train_baseline(data,candidate,'v2',max_features=200,feedback=exported)
    assert report['fit_count']==13
    gate=tmp/'gate.json'; pointer=tmp/'active.json'
    assert gate_candidate(artifact,candidate,data,gate)['passed']
    activate(candidate,gate,pointer)
    assert load_bundle(pointer)['version']=='v2'
    rollback(pointer)
    assert load_bundle(pointer)['version']=='v1'
    (candidate/'extra.txt').write_text('tamper')
    with pytest.raises(ValueError,match='changed after'):
        activate(candidate,gate,tmp/'other.json')


def test_retraining_revalidates_feedback_to_prevent_export_bypass(trained):
    data,artifact,tmp=trained
    row={'text':'company reports earnings profit stock','document_id':'fresh-id','labels':['earn'],
         'decision':'confirmed','reviewer':'human'}
    write_jsonl(tmp/'bypass.jsonl',[row])
    with pytest.raises(ValueError,match='blocked'):
        train_baseline(data,tmp/'bad','bad',feedback=tmp/'bypass.jsonl')


def test_auxiliary_transformer_source_and_notebook_are_syntax_valid():
    import ast
    root=Path(__file__).resolve().parents[1]
    ast.parse((root/'src/reuters_system/bert.py').read_text(encoding='utf-8'))
    notebook=json.loads((root/'notebooks/Reuters_BERT_Kaggle.ipynb').read_text(encoding='utf-8'))
    assert notebook['nbformat']==4
    assert any('train-bert' in ''.join(c['source']) for c in notebook['cells'])


def test_pointer_gate_and_portable_relocation_preserve_activation_and_rollback(trained):
    import shutil
    from reuters_system.feedback import artifact_digest
    data,artifact,tmp=trained
    candidate=tmp/'v2'
    train_baseline(data,candidate,'v2',max_features=200)
    pointer=tmp/'active.json'
    pointer.write_text(json.dumps({'artifact':'v1'}))
    assert load_bundle(pointer)['version']=='v1'
    gate=tmp/'portable_gate.json'
    report=gate_candidate(pointer,candidate,data,gate)
    assert report['incumbent_digest']==artifact_digest(artifact)
    assert report['incumbent']==str(artifact.resolve())
    activate(candidate,gate,pointer)
    assert json.loads(pointer.read_text())['artifact']=='v2'
    assert json.loads(pointer.read_text())['previous']=='v1'
    mounted=tmp/'container-mount'; mounted.mkdir()
    shutil.copytree(artifact,mounted/'v1'); shutil.copytree(candidate,mounted/'v2')
    shutil.copyfile(pointer,mounted/'active.json')
    assert load_bundle(mounted/'active.json')['version']=='v2'
    rollback(mounted/'active.json')
    assert load_bundle(mounted/'active.json')['version']=='v1'
    # A changed active incumbent still invalidates a previously evaluated gate.
    with pytest.raises(ValueError,match='incumbent changed'):
        activate(candidate,gate,pointer)


def test_compose_model_target_is_configurable():
    import yaml
    root=Path(__file__).resolve().parents[1]
    compose=yaml.safe_load((root/'docker-compose.yml').read_text())
    target=compose['services']['api']['environment']['REUTERS_ARTIFACT']
    assert target=='${REUTERS_ARTIFACT:-/app/artifacts/baseline-v1}'
