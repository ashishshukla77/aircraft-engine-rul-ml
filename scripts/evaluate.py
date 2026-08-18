import argparse, json, joblib
from pathlib import Path
import pandas as pd
from src.data import load_split
from src.features import window_to_tabular
from src.metrics import regression_metrics

def main():
    p=argparse.ArgumentParser(); p.add_argument("--model",default="xgboost"); a=p.parse_args()
    meta=json.loads(Path("data/processed/FD001/metadata.json").read_text())
    te=load_split("test")
    X,names=window_to_tabular(te.X,meta["feature_cols"])
    bundle=joblib.load(Path("models")/f"{a.model}.joblib")
    pred=bundle["model"].predict(X)
    metrics=regression_metrics(te.y,pred)
    Path("reports/generated").mkdir(parents=True,exist_ok=True)
    Path("reports/generated/test_metrics.json").write_text(json.dumps(metrics,indent=2))
    pd.DataFrame({"unit":te.units,"cycle":te.cycles,"y_true":te.y,"y_pred":pred}).to_csv(
        "reports/generated/test_predictions.csv",index=False)
    print(json.dumps(metrics,indent=2))
if __name__=="__main__":
    main()
