from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"
PROCESSED = ROOT / "datasets" / "processed"
FEATURES = ROOT / "datasets" / "features"
REPORTS = ROOT / "datasets" / "reports"
EXCLUDED = {"UserType", "BotType", "BotId", "SessionId", "CoordinationGroupId", "RunId", "MatchedPairId", "BehaviourProfile", "SessionSource", "StorageMode", "SchemaVersion"}
