"""Measurement-backed fingerprints and training-only normalization."""
import math
import statistics
from research_engine.recovery import observations, numeric

FEATURES=('ClickIntervalMs_mean','ClickIntervalMs_median','InterKeyIntervalMs_mean','InterKeyIntervalMs_median')
CATEGORIES={'click':FEATURES[:2],'keyboard':FEATURES[2:]}

def fingerprint(events, subset=FEATURES):
    values={}
    for field in ('ClickIntervalMs','InterKeyIntervalMs'):
        samples=observations(events,field)
        values[field+'_mean']=statistics.mean(samples) if len(samples)>=2 else None
        values[field+'_median']=statistics.median(samples) if len(samples)>=2 else None
    return {name:values[name] for name in subset}

def sequence(events):
    ordered=sorted(enumerate(events),key=lambda x:(numeric(x[1].get('EventSequenceNumber')) if numeric(x[1].get('EventSequenceNumber')) is not None else x[0],x[0]))
    return [r.get('EventType','') for _,r in ordered if r.get('EventType')]

def relative_times(events):
    ordered=sorted(enumerate(events),key=lambda x:(numeric(x[1].get('EventSequenceNumber')) if numeric(x[1].get('EventSequenceNumber')) is not None else x[0],x[0]))
    elapsed=[numeric(r.get('ElapsedMs')) for _,r in ordered]
    valid=[v for v in elapsed if v is not None and v>=0]
    if len(valid)<2 or any(b<a for a,b in zip(valid,valid[1:])):return []
    origin=valid[0]
    return [v-origin for v in valid]

class Standardizer:
    def __init__(self, fields=FEATURES):self.fields=tuple(fields);self.fitted=False
    def fit(self, rows):
        self.mean={};self.scale={}
        for field in self.fields:
            values=[r.get(field) for r in rows if r.get(field) is not None]
            if not values:raise ValueError('No training observations for '+field)
            self.mean[field]=statistics.mean(values)
            self.scale[field]=statistics.pstdev(values) or 1.0
        self.fitted=True
        return self
    def transform(self, rows):
        if not self.fitted:raise ValueError('Fit on training partition first')
        return [{field:((r[field]-self.mean[field])/self.scale[field] if r.get(field) is not None else None) for field in self.fields} for r in rows]
