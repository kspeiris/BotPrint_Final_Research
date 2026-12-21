"""Cautious local inference from four interval measurements."""
import argparse
import json
from pathlib import Path
import joblib
from .fingerprinting import FEATURES
from .ml import MODEL_DIR

def infer(values,model_path=MODEL_DIR/'human_bot_interval_logistic.joblib'):
    if any(values.get(k) is None for k in FEATURES):
        return {'outcome':'Inconclusive','reason':'required interval measurements unavailable'}
    model=joblib.load(model_path)
    vector=[[float(values[k]) for k in FEATURES]]
    human=float(model.predict_proba(vector)[0][list(model.classes_).index('Human')])
    if human>=0.8:return {'outcome':'Human','human_probability':human,'scope':'exploratory internal baseline'}
    return {'outcome':'Inconclusive','human_probability':human,'reason':'session classifier cannot establish individual versus coordinated bot'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('features_json',type=Path,help='JSON object containing required interval feature names')
    a=p.parse_args();print(json.dumps(infer(json.loads(a.features_json.read_text())),indent=2))
