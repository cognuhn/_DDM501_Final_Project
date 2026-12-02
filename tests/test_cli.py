"""Exercise the public CPU CLI against real files and fitted tiny models."""
import json
import zipfile
import pytest
from reuters_system.__main__ import main
from reuters_system.data import read_jsonl
from reuters_system.feedback import Store
from reuters_system.model import load_bundle, classify


@pytest.fixture
def cli(monkeypatch,capsys):
    def run(*args):
        monkeypatch.setattr('sys.argv',['reuters-system',*map(str,args)])
        main()
        return json.loads(capsys.readouterr().out)
    return run


@pytest.fixture
def corpus(tmp_path):
    archive=tmp_path/'corpus.zip'
    texts={'crude':'oil petroleum crude energy producer', 'earn':'profit earnings dividend company stock',
           'coffee':'coffee beverage beans plantation crop','ship':'ship freight transport cargo vessel'}
    cats=[]
    with zipfile.ZipFile(archive,'w') as z:
        for label,text in texts.items():
            for i in range(12):
                doc=f'training/{len(cats)}'
                cats.append(f'{doc} {label}')
                z.writestr(f'reuters/reuters/{doc}',f'{text} bulletin unique{i}')
        for i,(label,text) in enumerate(texts.items()):
            doc=f'test/{i}'
            cats.append(f'{doc} {label}')
            z.writestr(f'reuters/reuters/{doc}',f'{text} official heldout report')
        z.writestr('reuters/reuters/cats.txt','\n'.join(cats))
    return archive


def test_public_cli_data_model_reports_and_review_lifecycle(cli,corpus,tmp_path):
    data=tmp_path/'prepared'; artifact=tmp_path/'v1'
    prepared=cli('prepare','--archive',corpus,'--out',data)
    assert sum(prepared['counts'].values())==52
    assert len(read_jsonl(data/'test.jsonl'))==4
    first=cli('train','--data',data,'--out',artifact,'--version','v1','--max-features',200)
    assert first['fit_count']==prepared['counts']['fit']
    manifest=json.loads((artifact/'manifest.json').read_text())
    assert manifest['labels']==['coffee','crude','earn','ship']
    assert len(manifest['thresholds'])==4
    assert classify(load_bundle(artifact),'oil petroleum crude energy producer')['status']=='routed'
    evaluation_path=tmp_path/'test_report.json'
    evaluation=cli('evaluate','--artifact',artifact,'--data',data,'--out',evaluation_path)
    assert evaluation['leaf']['micro_f1']==1
    detailed=json.loads(evaluation_path.read_text())
    assert detailed['decontaminated_sensitivity']['remaining']==4
    assert set(detailed['leaf']['per_label'])==set(manifest['labels'])
    latency=cli('benchmark','--artifact',artifact,'--data',data,'--out',tmp_path/'latency.json','--repetitions',3)
    assert latency['repetitions']==3 and latency['p95_ms']>=latency['p50_ms']>0
    rai_path=tmp_path/'rai.json'
    diagnostics=cli('responsible-ai','--artifact',artifact,'--data',data,'--out',rai_path,'--limit',3)
    assert diagnostics['split']=='validation only'
    assert diagnostics['case_whitespace_perturbation']['documents']==3
    assert diagnostics['case_whitespace_perturbation']['prediction_set_change_rate']==0
    assert sum(s['documents'] for s in json.loads(rai_path.read_text())['length_slices'].values())==prepared['counts']['validation']
    tuning_path=tmp_path/'tuning.json'
    tuned=cli('tune','--data',data,'--out',tuning_path,'--c-values',1,4,'--repeats',1,'--max-features',200)
    assert tuned['selected_c'] in [1,4]
    assert len(json.loads(tuning_path.read_text())['trials'])==2
    ood=cli('ood-evaluate','--data',data,'--out',tmp_path/'ood.json','--proxy-topics','coffee','--unseen-topics','ship')
    assert ood['proxy_topics']==['coffee'] and ood['unseen_topics']==['ship']
    assert 0<=ood['unseen_test']['auroc']<=1

    db=tmp_path/'review.sqlite3'; store=Store(db)
    row={'document_id':'human-new','text':'oil petroleum crude energy new reviewed bulletin','labels':['crude'],
         'decision':'confirmed','reviewer':'human'}
    store.feedback(row,'v1')
    store.feedback(row|{'text':'unrelated poem about dancing','labels':[],'decision':'rejected_ood'},'v1')
    exported=tmp_path/'reviewed.jsonl'
    result=cli('feedback-export','--db',db,'--artifact',artifact,'--out',exported)
    assert result['confirmed']==1 and result['rejected_ood']==1
    assert read_jsonl(exported)[0]['labels']==['crude']
    assert read_jsonl(exported.with_suffix('.rejected.jsonl'))[0]['decision']=='rejected_ood'
    candidate=tmp_path/'v2'
    second=cli('train','--data',data,'--feedback',exported,'--out',candidate,'--version','v2','--max-features',200)
    assert second['fit_count']==first['fit_count']+1
    gate=tmp_path/'gate.json'
    result=cli('gate','--incumbent',artifact,'--candidate',candidate,'--data',data,'--out',gate)
    assert result['passed'] and result['evaluation_split']=='untouched validation'
    pointer=tmp_path/'active.json'
    cli('activate','--candidate',candidate,'--gate',gate,'--pointer',pointer)
    assert load_bundle(pointer)['version']=='v2'
    cli('rollback','--pointer',pointer)
    assert load_bundle(pointer)['version']=='v1'
    assert (artifact/'bundle.joblib').exists() and (candidate/'bundle.joblib').exists()


def test_cli_bad_arguments_and_reused_outputs_leave_existing_artifacts_intact(cli,corpus,tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli('train','--data',tmp_path)
    assert exc.value.code==2
    data=tmp_path/'prepared'
    cli('prepare','--archive',corpus,'--out',data)
    before=(data/'metadata.json').read_bytes()
    with pytest.raises(FileExistsError):
        cli('prepare','--archive',corpus,'--out',data)
    assert (data/'metadata.json').read_bytes()==before
    artifact=tmp_path/'v1'
    cli('train','--data',data,'--out',artifact,'--version','v1','--max-features',200)
    before=(artifact/'bundle.joblib').read_bytes()
    with pytest.raises(FileExistsError):
        cli('train','--data',data,'--out',artifact,'--version','replacement')
    assert (artifact/'bundle.joblib').read_bytes()==before
    db=tmp_path/'review.sqlite3'; Store(db)
    exported=tmp_path/'reviewed.jsonl'
    cli('feedback-export','--db',db,'--artifact',artifact,'--out',exported)
    with pytest.raises(FileExistsError):
        cli('feedback-export','--db',db,'--artifact',artifact,'--out',exported)
    assert exported.read_bytes()==b''
