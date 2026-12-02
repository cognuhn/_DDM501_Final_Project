import unittest
import numpy as np


class LearningTests(unittest.TestCase):
    def test_threshold_fallback_and_empty_predictions(self):
        from reuters_system.metrics import tune_thresholds
        y = np.array([[1,0],[1,0],[0,1],[0,0]])
        scores = np.array([[.4,.2],[.45,.1],[.15,.3],[.1,.1]])
        global_t, per_label = tune_thresholds(y, scores, min_support=2)
        self.assertEqual(per_label[1], global_t)
        self.assertFalse((np.zeros((1,2)) >= per_label).any())

    def test_distance_gate_rejects_unrelated_zero_vector(self):
        from reuters_system.ood import DistanceGate
        gate = DistanceGate().fit(['oil crude energy','oil petroleum','bank loan money','bank finance'],
                                  np.array([[1,0],[1,0],[0,1],[0,1]]))
        gate.calibrate(['oil crude','bank loan'], .05)
        self.assertGreater(gate.score(['totally unrelated vocabulary'])[0], gate.threshold)

    def test_heldout_topics_exclude_whole_mixed_documents(self):
        from reuters_system.ood import partition_topics
        rows = [{'id':'1','text':'first','labels':['a']},{'id':'2','text':'second','labels':['a','b']},
                {'id':'3','text':'third','labels':['b']},{'id':'4','text':'fourth','labels':['c']}]
        p = partition_topics(rows, {'b'}, {'c'})
        self.assertEqual([r['id'] for r in p['known']], ['1'])
        self.assertEqual([r['id'] for r in p['mixed']], ['2'])
        self.assertEqual([r['id'] for r in p['proxy']], ['3'])

    def test_metrics_include_unsupported_labels(self):
        from reuters_system.metrics import evaluate
        m = evaluate(np.array([[1,0],[1,0]]), np.array([[1,0],[1,0]]), ['a','b'], [2,0])
        self.assertEqual(m['macro_f1'], .5)
        self.assertEqual(m['per_label']['b']['support'], 0)
