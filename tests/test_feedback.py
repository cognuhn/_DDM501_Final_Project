import json
import tempfile
import unittest
from pathlib import Path
from reuters_system.data import text_hash


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.meta = {'labels':['earn','crude'],'test_ids':['test/1'],'test_hashes':[text_hash('secret test')],
                     'validation_ids':['training/2'],'validation_hashes':[text_hash('untouched validation')]}
        self.row = {'text':'fresh feedback','document_id':'new','labels':['crude'],'decision':'confirmed','reviewer':'human'}

    def test_blocks_final_test_and_validation_by_identity_or_content(self):
        from reuters_system.feedback import validate_feedback
        for changes in [{'document_id':'test/1'},{'text':'SECRET   test'},{'document_id':'training/2'},
                        {'text':'untouched VALIDATION'},{'labels':['madeup']},{'labels':[]},{'reviewer':''}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_feedback(self.row|changes,self.meta)

    def test_rejected_ood_feedback_cannot_be_negative_training_row(self):
        from reuters_system.feedback import validate_feedback, Store
        rejected = self.row|{'labels':[],'decision':'rejected_ood'}
        validate_feedback(rejected,self.meta)
        with self.assertRaises(ValueError):
            validate_feedback(rejected|{'labels':['earn']},self.meta)
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d)/'f.db')
            store.feedback(rejected,'v1')
            self.assertEqual(store.feedback_rows()[0]['decision'],'rejected_ood')

    def test_atomic_activation_requires_matching_gate_and_rollback_restores_incumbent(self):
        from reuters_system.feedback import activate, rollback, artifact_digest
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); old=root/'old'; new=root/'new'; old.mkdir(); new.mkdir()
            (old/'manifest.json').write_text('{"version":"old"}')
            (new/'manifest.json').write_text('{"version":"new"}')
            pointer=root/'active.json'; gate=root/'gate.json'
            gate.write_text(json.dumps({'passed':False}))
            with self.assertRaises(ValueError):
                activate(new,gate,pointer)
            gate.write_text(json.dumps({'passed':True,'candidate':str(new.resolve()),'incumbent':str(old.resolve()),
                'candidate_digest':artifact_digest(new),'incumbent_digest':artifact_digest(old)}))
            activate(new,gate,pointer)
            self.assertEqual(json.loads(pointer.read_text())['artifact'],'new')
            rollback(pointer)
            self.assertEqual(json.loads(pointer.read_text())['artifact'],'old')

    def test_gate_rule_rejects_macro_regression_even_if_micro_improves(self):
        from reuters_system.feedback import passes_gate
        self.assertFalse(passes_gate({'macro_f1':.4,'micro_f1':.7},{'macro_f1':.39,'micro_f1':.8},.005))
        self.assertTrue(passes_gate({'macro_f1':.4,'micro_f1':.7},{'macro_f1':.41,'micro_f1':.697},.005))
