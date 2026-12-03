import unittest
import tempfile
import zipfile
from pathlib import Path
tempfile.tempdir = str(Path(__file__).resolve().parents[1] / '.test-tmp')
Path(tempfile.tempdir).mkdir(exist_ok=True)


class DataTests(unittest.TestCase):
    def test_archive_preserves_ids_and_deduplicates_label_tokens(self):
        from reuters_system.data import read_archive
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'r.zip'
            with zipfile.ZipFile(p, 'w') as z:
                for root in ['reuters/reuters/', 'reuters/reuters/reuters/']:
                    z.writestr(root + 'cats.txt', 'training/1 earn earn\ntest/2 crude\n')
                    z.writestr(root + 'training/1', 'profit')
                    z.writestr(root + 'test/2', 'oil')
            rows = read_archive(p)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]['labels'] if rows[1]['id']=='training/1' else rows[0]['labels'], ['earn'])

    def test_group_split_keeps_rare_labels_in_fit_and_duplicate_groups_together(self):
        from reuters_system.data import split_training, text_hash
        rows = [{'id': str(i), 'text': text, 'labels': labels} for i, (text, labels) in enumerate([
            ('SAME text', ['a']), ('same   TEXT', ['b']), ('unique', ['singleton']),
            ('hello', ['a', 'b']), ('world', ['a', 'b']), ('extra', ['a', 'b'])])]
        fit, val = split_training(rows, .4, 42)
        self.assertEqual({x for r in fit for x in r['labels']}, {'a','b','singleton'})
        self.assertTrue(val)
        self.assertFalse({text_hash(r['text']) for r in fit} & {text_hash(r['text']) for r in val})
        self.assertEqual(len(fit)+len(val), len(rows))

    def test_taxonomy_maps_each_label_and_closes_parents(self):
        from reuters_system.taxonomy import taxonomy, closure
        t = taxonomy(['earn','crude','coffee','gold','cpi','ship','unknown'])
        self.assertEqual(len(t['leaf_to_parent']), 7)
        self.assertEqual(closure(['earn','crude'], t), ['corporate','energy'])

    def test_business_v2_explicitly_covers_corpus_and_routes_financial_topics(self):
        import json
        from reuters_system.taxonomy import taxonomy, GROUPS
        config=json.loads((Path(__file__).resolve().parents[1]/'config/taxonomy.json').read_text())
        labels=sorted(config['leaf_to_parent'])
        result=taxonomy(labels)
        self.assertEqual(result['version'],'business-v2')
        configured=[l for leaves in GROUPS.values() for l in leaves.split()]
        self.assertEqual(set(configured),set(labels))
        self.assertEqual(len(configured),90)
        for label,parent in {'instal-debt':'economy_finance','cpu':'economy_finance','ipi':'economy_finance',
                             'lei':'economy_finance','dfl':'economy_finance','nkr':'economy_finance',
                             'palladium':'metals','jet':'energy','rape-oil':'agriculture','sun-meal':'agriculture'}.items():
            self.assertEqual(result['leaf_to_parent'][label],parent)


if __name__ == '__main__':
    unittest.main()
