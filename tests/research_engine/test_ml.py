import tempfile
import unittest
from pathlib import Path
import joblib
from sklearn.dummy import DummyClassifier
from research_engine.fingerprinting import FEATURES
from research_engine.inference import infer

class InferenceTests(unittest.TestCase):
    def test_missing_features_abstain(self):
        self.assertEqual(infer({})['outcome'],'Inconclusive')
    def test_serialized_model_predicts_without_forcing_bot_subtype(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.joblib'
            model=DummyClassifier(strategy='most_frequent').fit([[1,1,1,1],[2,2,2,2]],['Bot','Human'])
            joblib.dump(model,path)
            result=infer({k:1 for k in FEATURES},path)
            self.assertEqual(result['outcome'],'Inconclusive')
            self.assertIn('human_probability',result)
