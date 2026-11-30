"""Optional two-head Transformer. Importing CPU modules never imports torch."""
import json
import random
from pathlib import Path
import joblib
import numpy as np
from .data import read_jsonl, write_json
from .metrics import evaluate, parent_targets, tune_thresholds
from .taxonomy import taxonomy
from .ood import DistanceGate


def build_model(encoder, leaf_count, parent_count):
    from torch import nn

    class HierarchicalEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=encoder
            self.dropout=nn.Dropout(.1)
            self.leaf=nn.Linear(encoder.config.hidden_size,leaf_count)
            self.parent=nn.Linear(encoder.config.hidden_size,parent_count)

        def forward(self, **inputs):
            hidden=self.encoder(**inputs).last_hidden_state
            mask=inputs['attention_mask'].unsqueeze(-1)
            pooled=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
            pooled=self.dropout(pooled)
            return self.leaf(pooled),self.parent(pooled)
    return HierarchicalEncoder()


def hierarchy_loss(leaf_logits, parent_logits, parent_index):
    """Penalize child probability exceeding its corresponding parent probability."""
    import torch
    return torch.relu(leaf_logits.sigmoid()-parent_logits.sigmoid()[:,parent_index]).square().mean()


def train_bert(data, out, version, model_name='google-bert/bert-base-uncased', epochs=3,
               batch_size=8, max_length=256, seed=42, min_support=5, learning_rate=2e-5,
               parent_weight=.3, consistency_weight=.1, positive_weight_cap=10):
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer
    from sklearn.preprocessing import MultiLabelBinarizer
    if epochs<1 or batch_size<1 or max_length<8 or positive_weight_cap<1:
        raise ValueError('Invalid BERT training parameters')
    output=Path(out)
    if output.exists():
        raise FileExistsError('Use a new immutable artifact directory')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data=Path(data)
    metadata=json.loads((data/'metadata.json').read_text(encoding='utf-8'))
    fit, val=read_jsonl(data/'fit.jsonl'),read_jsonl(data/'validation.jsonl')
    labels=metadata['labels']; tax=taxonomy(labels)
    mlb=MultiLabelBinarizer(classes=labels)
    y=mlb.fit_transform([r['labels'] for r in fit]); yv=mlb.transform([r['labels'] for r in val])
    yp=parent_targets(y,labels,tax)
    tokenizer=AutoTokenizer.from_pretrained(model_name)
    encoder=AutoModel.from_pretrained(model_name)
    model=build_model(encoder,len(labels),len(tax['parents'])).to(device)
    counts=y.sum(axis=0)
    positive_weight=torch.tensor(np.clip((len(y)-counts)/np.maximum(counts,1),1,positive_weight_cap),dtype=torch.float32,device=device)
    leaf_loss=nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    parent_loss=nn.BCEWithLogitsLoss()
    parent_index=torch.tensor([tax['parents'].index(tax['leaf_to_parent'][l]) for l in labels],device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)
    history=[]
    for epoch in range(epochs):
        model.train(); losses=[]
        order=np.random.permutation(len(fit))
        for start in range(0,len(order),batch_size):
            indices=order[start:start+batch_size]
            inputs=tokenizer([fit[int(i)]['text'] for i in indices],padding=True,truncation=True,max_length=max_length,return_tensors='pt').to(device)
            leaf,parent=model(**inputs)
            loss=leaf_loss(leaf,torch.tensor(y[indices],dtype=torch.float32,device=device))
            loss=loss+parent_weight*parent_loss(parent,torch.tensor(yp[indices],dtype=torch.float32,device=device))
            loss=loss+consistency_weight*hierarchy_loss(leaf,parent,parent_index)
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({'epoch':epoch+1,'mean_loss':float(np.mean(losses))})
    bundle={'kind':'bert','version':version,'labels':labels,'taxonomy':tax,'fit_counts':counts,
        'metadata':metadata,'seed':seed,'model':model,'tokenizer':tokenizer,'device':device,
        'max_length':max_length,'batch_size':batch_size,
        'ood':DistanceGate().fit([r['text'] for r in fit],y).calibrate([r['text'] for r in val])}
    score, parent_score=bert_probabilities(bundle,[r['text'] for r in val],return_parent=True)
    global_t,per=tune_thresholds(yv,score,min_support)
    bundle['thresholds']=per; bundle['global_threshold']=global_t
    config={'model_name':model_name,'epochs':epochs,'batch_size':batch_size,'max_length':max_length,
        'seed':seed,'learning_rate':learning_rate,'parent_weight':parent_weight,'consistency_weight':consistency_weight,
        'positive_weight_cap':positive_weight_cap,'min_support':min_support,'pooling':'attention-mask mean',
        'weights_note':'engineering defaults; effectiveness must be measured'}
    output.mkdir(parents=True)
    model.encoder.config.save_pretrained(output/'encoder_config')
    tokenizer.save_pretrained(output/'tokenizer')
    torch.save(model.state_dict(),output/'weights.pt')
    joblib.dump({k:v for k,v in bundle.items() if k not in ['model','tokenizer','device']},output/'metadata.joblib')
    write_json(output/'bert_config.json',config)
    write_json(output/'manifest.json',{'version':version,'kind':'bert','labels':labels,'taxonomy':tax,'thresholds':per.tolist(),'config':config})
    report={'version':version,'device':str(device),'history':history,'config':config,
        'validation_leaf':evaluate(yv,score>=per,labels,counts),
        'validation_auxiliary_parent_head':evaluate(parent_targets(yv,labels,tax),parent_score>=.5,tax['parents'],yp.sum(axis=0)),
        'validation_comparison':{name:evaluate(yv,score>=t,labels,counts) for name,t in [('fixed_0.5',.5),('global',global_t),('support_aware',per)]}}
    write_json(output/'training_report.json',report)
    return report


def load_bert(path):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    path=Path(path)
    bundle=joblib.load(path/'metadata.joblib')
    encoder=AutoModel.from_config(AutoConfig.from_pretrained(path/'encoder_config',local_files_only=True))
    model=build_model(encoder,len(bundle['labels']),len(bundle['taxonomy']['parents']))
    model.load_state_dict(torch.load(path/'weights.pt',map_location='cpu',weights_only=True))
    bundle.update(model=model.eval(),device=torch.device('cpu'),tokenizer=AutoTokenizer.from_pretrained(path/'tokenizer',local_files_only=True))
    return bundle


def bert_probabilities(bundle, texts, return_parent=False):
    import torch
    model=bundle['model']; model.eval()
    leaf_scores=[]; parent_scores=[]
    with torch.no_grad():
        for start in range(0,len(texts),bundle['batch_size']):
            inputs=bundle['tokenizer'](texts[start:start+bundle['batch_size']],padding=True,truncation=True,
                                       max_length=bundle['max_length'],return_tensors='pt').to(bundle['device'])
            leaf,parent=model(**inputs)
            leaf_scores.append(leaf.sigmoid().cpu().numpy()); parent_scores.append(parent.sigmoid().cpu().numpy())
    scores=np.concatenate(leaf_scores)
    return (scores,np.concatenate(parent_scores)) if return_parent else scores
