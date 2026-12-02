import json
import zipfile
import pytest
from reuters_system.data import prepare, read_archive, split_training, write_jsonl, write_json
from reuters_system.ood import DistanceGate, partition_topics, run_simulation


def test_preparation_writes_holdout_blocklists_and_compact_cli(tmp_path,monkeypatch,capsys):
    archive=tmp_path/'source.zip'
    with zipfile.ZipFile(archive,'w') as z:
        cats=[]
        for i in range(12):
            doc=f'training/{i}'; cats.append(doc+' '+('earn' if i%2 else 'crude'))
            z.writestr('reuters/reuters/'+doc,f'financial news {i}')
        cats.append('test/100 earn earn')
        z.writestr('reuters/reuters/test/100','final test text')
        z.writestr('reuters/reuters/cats.txt','\n'.join(cats))
    from reuters_system.__main__ import main
    monkeypatch.setattr('sys.argv',['reuters-system','prepare','--archive',str(archive),'--out',str(tmp_path/'prepared')])
    main()
    summary=json.loads(capsys.readouterr().out)
    assert summary['counts']['test']==1 and 'test_hashes' not in summary
    meta=json.loads((tmp_path/'prepared/metadata.json').read_text())
    assert meta['test_ids']==['test/100'] and len(meta['test_hashes'])==1
    assert not set(meta['validation_ids'])&set(meta['test_ids'])
    with pytest.raises(FileExistsError):
        prepare(archive,tmp_path/'prepared')


def test_bad_archive_and_invalid_split_fail_explicitly(tmp_path):
    archive=tmp_path/'empty.zip'
    with zipfile.ZipFile(archive,'w'):
        pass
    with pytest.raises(ValueError,match='cats'):
        read_archive(archive)
    with pytest.raises(ValueError):
        split_training([],1)
    with pytest.raises(ValueError):
        partition_topics([],{'a'},{'a'})


def test_ood_simulation_is_train_only_and_reports_mixed_behavior(tmp_path):
    rows=[]
    for label,words in [('known-a','oil energy'),('known-b','earnings profit'),('proxy','coffee beverage'),('unseen','shipping transport')]:
        for i in range(20):
            rows.append({'id':f'{label}/{i}','text':f'{words} report unique{i}', 'labels':[label]})
    rows.append({'id':'mixed','text':'oil coffee mixed story','labels':['known-a','proxy']})
    rows.extend([{'id':'singleton-known','text':'singleton conflicting content','labels':['rare-known']},
                 {'id':'singleton-mixed','text':'SINGLETON  conflicting content','labels':['rare-known','proxy']}])
    write_jsonl(tmp_path/'fit.jsonl',rows)
    write_jsonl(tmp_path/'validation.jsonl',[])
    write_json(tmp_path/'metadata.json',{'labels':['known-a','known-b','proxy','unseen']})
    # Official final test deliberately absent: the simulation must never open it.
    result=run_simulation(tmp_path,{'proxy'},{'unseen'},tmp_path/'ood.json')
    assert result['counts']['mixed']==1
    assert result['counts']['conflict']==2
    assert result['known_only_rows_quarantined']==1
    assert result['known_labels_lost_to_group_quarantine']==['rare-known']
    assert result['known_heldout_normalized_overlap']==0
    assert {r['id'] for r in result['conflict_documents']}=={'singleton-known','singleton-mixed'}
    assert result['counts']['known_fit']>0
    assert 0<=result['unseen_test']['auroc']<=1
    assert 0<=result['mixed_document_rejection_rate']<=1
    with pytest.raises(ValueError,match='Unknown'):
        run_simulation(tmp_path,{'missing'},{'unseen'},tmp_path/'bad.json')


def test_distance_gate_budget_validation():
    with pytest.raises(ValueError):
        DistanceGate().calibrate([],0)
