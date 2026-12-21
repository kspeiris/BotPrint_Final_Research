import unittest
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
import joblib
import tempfile
from pathlib import Path
from research_engine.v21 import pair_data, candidate_pair_data, mutual_groups
from research_engine.inference_v2_1 import infer_batch
from research_engine.fingerprinting import FEATURES

class IntegratedMethodTests(unittest.TestCase):
    def test_pair_labels_do_not_enter_numeric_features(self):
        rows=[{'id':'a','label':'Bot','group':'g','condition':'synchronized','x':np.array([1.,2.,3.,4.])},
              {'id':'b','label':'Bot','group':'g','condition':'synchronized','x':np.array([2.,3.,4.,5.])},
              {'id':'c','label':'Bot','group':'','condition':'concurrent_control','x':np.array([3.,4.,5.,6.])}]
        scaler=StandardScaler().fit(np.asarray([r['x'] for r in rows[:2]]))
        _,pairs,X,y=pair_data(rows,scaler)
        self.assertEqual(len(pairs),3)
        self.assertEqual(y.tolist(),[1,0,0])
        self.assertEqual(X.shape,(3,4))
        self.assertTrue(np.all(X>=0))
    def test_stage1_false_bot_stays_candidate(self):
        rows=[{'id':'human-misclassified','label':'Human','x':np.array([1.,2.,3.,4.])},
              {'id':'bot','label':'Bot','x':np.array([2.,3.,4.,5.])}]
        scaler=StandardScaler().fit(np.asarray([r['x'] for r in rows]))
        selected,pairs,X=candidate_pair_data(rows,scaler)
        self.assertEqual([r['id'] for r in selected],['human-misclassified','bot'])
        self.assertEqual(len(pairs),1)
    def test_mutual_neighbours_reduce_chaining(self):
        bots=[{'id':x} for x in 'abcd']
        pairs=[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
        groups,edges=mutual_groups(bots,pairs,[.9,.1,.1,.1,.1,.9],.8,k=1)
        self.assertEqual(sorted(len(g) for g in groups),[2,2])
        self.assertEqual(len(edges),2)
    def test_inference_abstains_on_bad_features_and_uses_peer_evidence(self):
        stage1=DummyClassifier(strategy='constant',constant='Bot').fit([[1]*4,[2]*4],['Bot','Human'])
        pair=DummyClassifier(strategy='constant',constant=1).fit([[0]*4,[1]*4],[0,1])
        session=DummyClassifier(strategy='constant',constant=True).fit([[1]*4,[2]*4],[False,True])
        scaler=StandardScaler().fit([[1]*4,[2]*4])
        artifact={'stage1':stage1,'pair_model':pair,'session_model':session,'pair_scaler':scaler,
                  'pair_threshold':.5,'feature_order':list(FEATURES),'units':['ms']*4,'version':'fixture'}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fixture.joblib';joblib.dump(artifact,path)
            rows=[{'SessionId':'a',**{k:1 for k in FEATURES}},
                  {'SessionId':'b',**{k:2 for k in FEATURES}},
                  {'SessionId':'c',**{k:float('nan') for k in FEATURES}}]
            result=infer_batch(rows,path)
            self.assertEqual([x['outcome'] for x in result],['Coordinated Bot','Coordinated Bot','Inconclusive'])
            self.assertEqual(result[0]['candidate_group_id'],result[1]['candidate_group_id'])
