"""Canonical Reuters loading and deterministic duplicate-safe partitioning."""
import hashlib
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def text_hash(text: str) -> str:
    return hashlib.sha256(' '.join(text.lower().split()).encode('utf-8')).hexdigest()


def read_archive(path) -> list[dict]:
    with zipfile.ZipFile(path) as z:
        roots = [n[:-8] for n in z.namelist() if n.endswith('cats.txt')]
        if not roots:
            raise ValueError('Archive has no cats.txt')
        root = min(roots, key=lambda s: (s.count('/'), len(s)))
        rows = []
        for line in z.read(root + 'cats.txt').decode('iso-8859-2').splitlines():
            parts = line.split()
            if not parts:
                continue
            doc_id, *labels = parts
            if not re.fullmatch(r'(training|test)/\d+', doc_id):
                raise ValueError(f'Unexpected document identity: {doc_id}')
            rows.append({'id': doc_id, 'text': z.read(root + doc_id).decode('iso-8859-2'),
                         'labels': sorted(set(labels))})
        if len({r['id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate document identities')
        return sorted(rows, key=lambda r: r['id'])


def split_training(rows: list[dict], fraction=.2, seed=42) -> tuple[list, list]:
    """Greedy multilabel balancing over whole normalized-text groups.

    Never consumes the last fit positive of any label. Validation gaps for
    singleton labels are unavoidable and are reported by prepare().
    """
    if not 0 < fraction < 1:
        raise ValueError('Validation fraction must be between zero and one')
    groups = defaultdict(list)
    for row in rows:
        groups[text_hash(row['text'])].append(row)
    remaining = Counter(l for r in rows for l in r['labels'])
    targets = {l: n * fraction for l, n in remaining.items()}
    counts = Counter()
    candidates = list(groups.values())
    random.Random(seed).shuffle(candidates)
    val, fit = [], []
    target_n = round(len(rows) * fraction)
    while candidates and len(val) < target_n:
        best, best_score = None, -float('inf')
        for i, group in enumerate(candidates):
            gc = Counter(l for r in group for l in r['labels'])
            if any(remaining[l] - n < 1 for l, n in gc.items()):
                continue
            score = sum(min(n, max(0, targets[l]-counts[l])) / max(targets[l], 1)
                        for l, n in gc.items()) / len(group)
            if score > best_score:
                best, best_score = i, score
        if best is None:
            break
        group = candidates.pop(best)
        val.extend(group)
        for r in group:
            remaining.subtract(r['labels'])
            counts.update(r['labels'])
    for group in candidates:
        fit.extend(group)
    return sorted(fit, key=lambda r: r['id']), sorted(val, key=lambda r: r['id'])


def read_jsonl(path) -> list[dict]:
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def write_jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')


def prepare(archive, output, fraction=.2, seed=42):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = read_archive(archive)
    train = [r for r in rows if r['id'].startswith('training/')]
    test = [r for r in rows if r['id'].startswith('test/')]
    fit, val = split_training(train, fraction, seed)
    labels = sorted({l for r in train for l in r['labels']})
    counts = Counter(l for r in fit for l in r['labels'])
    for name, subset in [('fit', fit), ('validation', val), ('test', test)]:
        write_jsonl(output / f'{name}.jsonl', subset)
    metadata = {'labels': labels, 'seed': seed, 'validation_fraction': fraction,
                'archive_sha256': hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
                'counts': {'fit':len(fit),'validation':len(val),'test':len(test)},
                'fit_support': dict(counts),
                'validation_missing_labels': sorted(set(labels)-{l for r in val for l in r['labels']}),
                'test_ids': [r['id'] for r in test],
                'test_hashes': sorted({text_hash(r['text']) for r in test}),
                'validation_ids': [r['id'] for r in val],
                'validation_hashes': sorted({text_hash(r['text']) for r in val}),
                'train_hashes': sorted({text_hash(r['text']) for r in train}),
                'split_method': 'seeded greedy multilabel group balancing; preserve every fit label'}
    write_json(output/'metadata.json', metadata)
    return metadata
