import unittest
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from research_engine.fusion import decide
from research_engine.inference_v2_2 import infer_batch
from research_engine.fingerprinting import FEATURES

class FusionTests(unittest.TestCase):
    def setUp(self):
        self.scaler=StandardScaler().fit([[1]*4,[2]*4])
        self.pair=DummyClassifier(strategy='constant',constant=1).fit([[0]*4,[1]*4],[0,1])
    def test_ground_truth_label_cannot_remove_stage1_false_bot(self):
        rows=[{'id':'a','label':'Human','x':np.array([1.]*4)}, {'id':'b','label':'Bot','x':np.array([2.]*4)}]
        values,details=decide(rows,[.1,.1],[[.9,.1],[.9,.1]],self.scaler,self.pair,policy='original',pair_threshold=.5,k=1)
        self.assertEqual(details['candidate_sessions'],2)
        self.assertEqual(details['all_candidate_pairs'],1)
        self.assertEqual([v['outcome'] for v in values],['Coordinated Bot','Coordinated Bot'])
    def test_confirmation_respects_strong_individual_evidence(self):
        rows=[{'id':'a','x':np.array([1.]*4)}, {'id':'b','x':np.array([2.]*4)}]
        values,_=decide(rows,[.1,.1],[[.9,.1],[.9,.1]],self.scaler,self.pair,policy='confirm',pair_threshold=.5,k=1)
        self.assertEqual([v['outcome'] for v in values],['Individual Bot','Individual Bot'])
    def test_empty_and_single_candidate_batches(self):
        self.assertEqual(decide([],[],[],self.scaler,self.pair)[0],[])
        rows=[{'id':'a','x':np.array([1.]*4)}]
        self.assertEqual(decide(rows,[.1],[[.5,.5]],self.scaler,self.pair)[0][0]['outcome'],'Inconclusive')
    def test_serialized_batch_inference_uses_same_supporting_policy(self):
        stage1=DummyClassifier(strategy='constant',constant='Bot').fit([[1]*4,[2]*4],['Bot','Human'])
        primary=DummyClassifier(strategy='constant',constant='Individual Bot').fit([[1]*4,[2]*4],['Individual Bot','Coordinated Bot'])
        session=DummyClassifier(strategy='constant',constant=False).fit([[1]*4,[2]*4],[False,True])
        artifact={'stage1':stage1,'session_primary':primary,'session_model':session,'pair_scaler':self.scaler,'pair_model':self.pair,
                  'policy':{'policy':'confirm','human_threshold':.8,'pair_threshold':.5,'k':1,'weight':.5},
                  'feature_order':list(FEATURES),'units':['ms']*4,'version':'fixture'}
        records=[{'SessionId':str(i),**{k:i+1 for k in FEATURES}} for i in range(2)]
        predictions=infer_batch(records,artifact)
        self.assertEqual([r['outcome'] for r in predictions],['Individual Bot','Individual Bot'])
        self.assertEqual([r['supporting_policy_outcome'] for r in predictions],['Individual Bot','Individual Bot'])
        self.assertEqual(infer_batch([{'SessionId':'only'}],artifact)[0]['outcome'],'Inconclusive')
