from itertools import combinations
from reuters_system.data import text_hash
from reuters_system.ood import partition_topics


def test_singleton_known_copy_of_mixed_unknown_never_enters_known_pool():
    rows=[{'id':'known-singleton','text':'singleton group unique','labels':['rare-known']},
          {'id':'mixed-copy','text':'SINGLETON  group unique','labels':['rare-known','proxy']},
          {'id':'ordinary','text':'ordinary known news','labels':['known']}]
    partition=partition_topics(rows,{'proxy'},{'unseen'})
    assert [r['id'] for r in partition['known']]==['ordinary']
    assert partition['conflict']==rows[:2]
    assert rows[0]['labels']==['rare-known'] and rows[1]['labels']==['rare-known','proxy']


def test_real_style_conflicting_currency_and_cross_unknown_copies_are_quarantined():
    rows=[{'id':'training/10659','text':'Dollar currency report','labels':['dlr','money-fx']},
          {'id':'training/10769','text':' DOLLAR currency   report ','labels':['dlr','money-fx','yen']},
          {'id':'proxy-pure','text':'Proxy news duplicate','labels':['yen']},
          {'id':'unseen-copy','text':'proxy NEWS duplicate','labels':['ship']},
          {'id':'mixed','text':'mixed standalone report','labels':['dlr','yen']},
          {'id':'proxy','text':'unique yen report','labels':['yen']},
          {'id':'unseen','text':'unique vessel report','labels':['ship']},
          {'id':'known','text':'unique dollar report','labels':['dlr']}]
    p=partition_topics(rows,{'yen'},{'ship'})
    assert len(p['conflict'])==4
    assert {r['id'] for r in p['conflict']}=={'training/10659','training/10769','proxy-pure','unseen-copy'}
    assert sorted(r['id'] for group in p.values() for r in group)==sorted(r['id'] for r in rows)
    for a,b in combinations(p,2):
        assert not {text_hash(r['text']) for r in p[a]} & {text_hash(r['text']) for r in p[b]}
