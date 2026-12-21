import unittest
from research_engine.pipeline import canon, stat
from research_engine.recovery import diagnostics, feature_eligibility, observations, timestamp
from research_engine.analysis import coverage, summary, matched

class EngineTests(unittest.TestCase):
    def test_schema_normalization(self):
        self.assertEqual(canon('\ufeffEventID'), 'EventId')
        self.assertEqual(canon('SessionID'), 'SessionId')
    def test_stats_preserve_zero(self):
        self.assertEqual(stat([0, 2])['n'], 2)
        self.assertEqual(stat(['', None])['n'], 0)
    def test_epoch_millisecond_timestamp(self):
        self.assertEqual(timestamp('1792518973669').year, 2026)
    def test_incomplete_historical_session_retains_mouse_feature(self):
        rows=[{'SessionId':'s','SourceWorksheet':'Events','UserType':'Human','Timestamp':'1792518973669','EventType':'mousemove','Speed':str(v)} for v in (0,100,200)]
        d=diagnostics(rows)
        self.assertEqual(d['structural_quality'],'incomplete')
        self.assertEqual(d['quality_tier'],'B')
        self.assertEqual(observations(rows,'Speed'),[100,200])
        self.assertTrue(next(x for x in feature_eligibility(d) if x['feature']=='Speed')['eligible'])
    def test_missing_measurement_not_zero(self):
        rows=[{'EventType':'scroll','ScrollDelta':x} for x in ('',0,'-5')]
        self.assertEqual(observations(rows,'ScrollDelta'),[0,-5])
    def test_iso_and_invalid_timestamps(self):
        self.assertEqual(timestamp('2026-12-20T12:00:00Z').year,2026)
        self.assertIsNone(timestamp('bad date'))
        self.assertIsNone(timestamp(''))
        self.assertIsNone(timestamp('17925189736'))
    def test_common_feature_intersection(self):
        fields=('Speed','ClickIntervalMs','InterKeyIntervalMs','ScrollSpeed')
        entries=[{'SourceWorksheet':'Events','SessionId':'a','feature':f,'eligible':True} for f in fields]
        entries += [{'SourceWorksheet':'Events','SessionId':'b','feature':f,'eligible':f!='ScrollSpeed'} for f in fields]
        rows,report=coverage({'Human':[],'Bot':[]},entries)
        self.assertEqual(report['core_complete_human_sessions'],1)
        self.assertEqual(sum(x['core_complete'] for x in rows),1)
    def test_quantiles_and_sample_sd(self):
        s=summary([0,2,4,6,8])
        self.assertEqual(s['median'],4)
        self.assertEqual(s['sd_sample'],3.1622776601683795)
    def test_matched_profile_mismatch(self):
        m=[{'MatchedPairId':'p','SessionId':'a','BehaviourProfile':'FastBot','condition':'independent','seed':1},
           {'MatchedPairId':'p','SessionId':'b','BehaviourProfile':'RandomBot','condition':'synchronized','seed':1}]
        rows,report=matched(m,{},[])
        self.assertFalse(rows[0]['behaviour_profile_consistent'])
