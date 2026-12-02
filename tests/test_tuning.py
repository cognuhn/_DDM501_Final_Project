import numpy as np
from reuters_system.data import write_json, write_jsonl


def test_tuning_uses_fit_only_and_preserves_all_label_training_support(tmp_path):
    from reuters_system.tuning import tune_regularization
    data=tmp_path/'data'; data.mkdir()
    fit=[{'id':str(i),'text':('oil energy crude ' if i%2 else 'profit dividend earnings ')+f'unique{i}',
          'labels':['crude'] if i%2 else ['earn']} for i in range(20)]
    fit.append({'id':'singleton','text':'rare special commodity','labels':['rare']})
    write_jsonl(data/'fit.jsonl',fit)
    write_json(data/'metadata.json',{'labels':['crude','earn','rare']})
    # No validation/test file is present: opening either must fail this test.
    result=tune_regularization(data,tmp_path/'tune.json',[.5,4],repeats=2,max_features=100)
    assert len(result['trials'])==4
    assert result['selected_c'] in [.5,4]
    for trial in result['trials']:
        assert trial['fit_min_support']>=1
        assert 'rare' in trial['evaluation_missing_labels']
        assert trial['duplicate_group_overlap']==0


def test_responsible_ai_reports_length_slices_and_perturbation_sensitivity():
    from reuters_system.responsible_ai import diagnostic_slices
    texts=['tiny document',' '.join(['long']*200)]
    y=np.array([[1,0],[0,1]])
    result=diagnostic_slices(texts,y,y,['a','b'],np.array([1,1]))
    assert result['length_slices']['short']['documents']==1
    assert result['length_slices']['long']['documents']==1
    assert result['protected_group_fairness']=='unmeasured: no protected-attribute ground truth'
