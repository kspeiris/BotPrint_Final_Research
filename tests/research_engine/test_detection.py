import unittest
from research_engine.fingerprinting import fingerprint, Standardizer, FEATURES, relative_times
from research_engine.coordination import numeric_similarity, sequence_similarity, timing_similarity, candidate_components
from research_engine.detection import confusion

class DetectionTests(unittest.TestCase):
    def test_fingerprint_filters_events_and_missing(self):
        rows=[{'EventType':'click','ClickIntervalMs':x} for x in ('', '100','300')]
        rows += [{'EventType':'mousemove','ClickIntervalMs':'999'}]
        f=fingerprint(rows)
        self.assertEqual(f['ClickIntervalMs_mean'],200)
        self.assertIsNone(f['InterKeyIntervalMs_mean'])
    def test_training_only_normalizer(self):
        s=Standardizer(('x',))
        with self.assertRaises(ValueError):s.transform([{'x':2}])
        s.fit([{'x':0},{'x':2}])
        self.assertEqual(s.transform([{'x':10}])[0]['x'],9)
    def test_numeric_zero_and_missing(self):
        self.assertIsNone(numeric_similarity({'x':0},{'x':0},('x',),'cosine'))
        self.assertIsNone(numeric_similarity({'x':None},{'x':1},('x',)))
        self.assertEqual(numeric_similarity({'x':1},{'x':1},('x',)),1)
    def test_sequences_and_relative_timing(self):
        self.assertEqual(sequence_similarity(['a','b'],['a','b']),1)
        self.assertEqual(timing_similarity([0,10,20],[100,110,120]),1)
        self.assertEqual(relative_times([{'ElapsedMs':'100'},{'ElapsedMs':'110'}]),[0,10])
        self.assertEqual(relative_times([{'ElapsedMs':'110'},{'ElapsedMs':'100'}]),[])
    def test_graph_and_confusion(self):
        self.assertEqual(candidate_components(['a','b','c'],[('a','b',.9),('b','c',.1)],.8),[['a','b']])
        p=[{'score':.9,'same_coordinated_group':True},{'score':.1,'same_coordinated_group':False}]
        self.assertEqual(confusion(p,.5)['f1'],1)
