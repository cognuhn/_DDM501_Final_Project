import argparse
import json
from .data import prepare


def main():
    p = argparse.ArgumentParser(description='Reuters multi-label routing experiments')
    commands = p.add_subparsers(dest='command',required=True)
    c = commands.add_parser('prepare')
    c.add_argument('--archive',required=True); c.add_argument('--out',required=True)
    c.add_argument('--validation-fraction',type=float,default=.2); c.add_argument('--seed',type=int,default=42)
    for name in ['train','train-bert']:
        c = commands.add_parser(name)
        c.add_argument('--data',required=True); c.add_argument('--out',required=True); c.add_argument('--version',required=True)
        c.add_argument('--seed',type=int,default=42); c.add_argument('--min-support',type=int,default=5)
        if name=='train':
            c.add_argument('--max-features',type=int,default=40000); c.add_argument('--feedback'); c.add_argument('--mlflow-uri')
            c.add_argument('--c',type=float,default=4.0)
        else:
            c.add_argument('--model-name',default='google-bert/bert-base-uncased')
            c.add_argument('--epochs',type=int,default=3); c.add_argument('--batch-size',type=int,default=8)
            c.add_argument('--max-length',type=int,default=256); c.add_argument('--learning-rate',type=float,default=2e-5)
            c.add_argument('--parent-weight',type=float,default=.3); c.add_argument('--consistency-weight',type=float,default=.1)
            c.add_argument('--positive-weight-cap',type=float,default=10)
    c = commands.add_parser('evaluate')
    c.add_argument('--artifact',required=True); c.add_argument('--data',required=True); c.add_argument('--out',required=True)
    c.add_argument('--split',choices=['validation','test'],default='test')
    c = commands.add_parser('benchmark')
    c.add_argument('--artifact',required=True); c.add_argument('--data',required=True); c.add_argument('--out',required=True)
    c.add_argument('--repetitions',type=int,default=100)
    c = commands.add_parser('ood-evaluate')
    c.add_argument('--data',required=True); c.add_argument('--out',required=True)
    c.add_argument('--proxy-topics',nargs='+',default=['coffee','cocoa']); c.add_argument('--unseen-topics',nargs='+',default=['ship','rubber'])
    c = commands.add_parser('feedback-export')
    c.add_argument('--db',required=True); c.add_argument('--artifact',required=True); c.add_argument('--out',required=True)
    c = commands.add_parser('gate')
    c.add_argument('--incumbent',required=True); c.add_argument('--candidate',required=True)
    c.add_argument('--data',required=True); c.add_argument('--out',required=True); c.add_argument('--micro-tolerance',type=float,default=.005)
    c = commands.add_parser('activate')
    c.add_argument('--candidate',required=True); c.add_argument('--gate',required=True); c.add_argument('--pointer',required=True)
    c = commands.add_parser('rollback')
    c.add_argument('--pointer',required=True)
    c = commands.add_parser('tune')
    c.add_argument('--data',required=True); c.add_argument('--out',required=True)
    c.add_argument('--c-values',type=float,nargs='+',default=[.5,4,16]); c.add_argument('--repeats',type=int,default=3)
    c.add_argument('--max-features',type=int,default=40000); c.add_argument('--seed',type=int,default=100)
    c = commands.add_parser('responsible-ai')
    c.add_argument('--artifact',required=True); c.add_argument('--data',required=True); c.add_argument('--out',required=True)
    c.add_argument('--limit',type=int,default=100)
    args = vars(p.parse_args()); command = args.pop('command')
    if command=='prepare':
        result = prepare(args['archive'],args['out'],args['validation_fraction'],args['seed'])
    elif command=='train':
        from .train import train_baseline
        args['data_dir']=args.pop('data'); args['output']=args.pop('out')
        result = train_baseline(**args)
    elif command=='train-bert':
        from .bert import train_bert
        result = train_bert(**args)
    elif command=='evaluate':
        from .train import evaluate_bundle
        result = evaluate_bundle(args['artifact'],args['data'],args['out'],args['split'])
    elif command=='benchmark':
        from .train import benchmark
        result = benchmark(args['artifact'],args['data'],args['out'],args['repetitions'])
    elif command=='ood-evaluate':
        from .ood import run_simulation
        result = run_simulation(args['data'],set(args['proxy_topics']),set(args['unseen_topics']),args['out'])
    elif command=='tune':
        from .tuning import tune_regularization
        result=tune_regularization(args['data'],args['out'],args['c_values'],args['repeats'],args['max_features'],args['seed'])
    elif command=='responsible-ai':
        from .responsible_ai import run_diagnostics
        result=run_diagnostics(args['artifact'],args['data'],args['out'],args['limit'])
    else:
        from .feedback import export_feedback, gate_candidate, activate, rollback
        if command=='feedback-export':
            result = export_feedback(args['db'],args['artifact'],args['out'])
        elif command=='gate':
            result = gate_candidate(args['incumbent'],args['candidate'],args['data'],args['out'],args['micro_tolerance'])
        elif command=='activate':
            result = activate(args['candidate'],args['gate'],args['pointer'])
        else:
            result = rollback(args['pointer'])
    # Keep full provenance and per-label reports on disk, not in console logs.
    if command=='prepare':
        result={k:result[k] for k in ['counts','archive_sha256','validation_missing_labels']}
    elif command in ['train','train-bert']:
        result={k:result[k] for k in ['version','fit_count','validation_count','fit_seconds','global_threshold','device'] if k in result}
    elif command=='evaluate':
        result={'split':result['split'],'version':result['version'],
                'leaf':{k:v for k,v in result['leaf'].items() if isinstance(v,(int,float))}}
    elif command=='tune':
        result={k:result[k] for k in ['protocol','selected_c','means']}
    elif command=='responsible-ai':
        result={k:result[k] for k in ['split','case_whitespace_perturbation','protected_group_fairness']}
    print(json.dumps(result,default=str,ensure_ascii=False))


if __name__=='__main__':
    main()
