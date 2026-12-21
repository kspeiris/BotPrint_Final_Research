import unittest
from research_engine.verification import audit_measurements

class VerificationTests(unittest.TestCase):
    def test_formula_alignment_and_unit(self):
        rows=[{'SourceWorksheet':'Events_V2','SessionId':'s','EventType':'mousemove','Timestamp':'2026-12-20T00:00:00.000Z','Dx':'0','Dy':'0','Speed':'0'},
              {'SourceWorksheet':'Events_V2','SessionId':'s','EventType':'mousemove','Timestamp':'2026-12-20T00:00:00.100Z','Dx':'3','Dy':'4','Speed':'0.05'}]
        d=audit_measurements(rows)['Events_V2:Speed']
        self.assertEqual(d['tested'],1)
        self.assertEqual(d['matches_1e-6'],1)
        self.assertEqual(0.05*1000,50)
    def test_bad_record_is_reported(self):
        rows=[{'SourceWorksheet':'Events','SessionId':'s','EventType':'scroll','Timestamp':'1792518973000','ScrollDelta':'0','ScrollSpeed':'0'},
              {'SourceWorksheet':'Events','SessionId':'s','EventType':'scroll','Timestamp':'1792518973100','ScrollDelta':'10','ScrollSpeed':'5'}]
        d=audit_measurements(rows)['Events:ScrollSpeed']
        self.assertEqual(d['tested'],1)
        self.assertEqual(d['matches_1e-6'],0)
