import unittest
from research_engine.v22 import metric

class MetricTests(unittest.TestCase):
    def test_binary_macro_f1_does_not_include_human(self):
        r=metric(['Individual Bot','Coordinated Bot'],['Individual Bot','Coordinated Bot'],labels=('Individual Bot','Coordinated Bot'))
        self.assertEqual(r['macro_f1'],1.0);self.assertEqual(r['labels'],['Individual Bot','Coordinated Bot'])
    def test_three_class_labels_are_explicit(self):
        r=metric(['Human','Individual Bot','Coordinated Bot'],['Human','Individual Bot','Coordinated Bot'],labels=('Human','Individual Bot','Coordinated Bot'))
        self.assertEqual(r['macro_f1'],1.0)
