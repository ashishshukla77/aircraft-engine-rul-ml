import argparse, json, joblib
from pathlib import Path
from src.data import load_split
from src.features import window_to_tabular
from src.models import build_model

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=["ridge","random_forest","xgboost"],default="xgboost")
    a=p.parse_args()
    meta=json.loads(Path("data/processed/FD001/metadata.json").read_text())
    tr=load_split("train"); va=load_split("val")
    Xtr,names=window_to_tabular(tr.X,meta["feature_cols"])
    Xva,_=window_to_tabular(va.X,meta["feature_cols"])
    model=build_model(a.model)
    model.fit(Xtr,tr.y)
    pred=model.predict(Xva)
    out=Path("models"); out.mkdir(exist_ok=True)
    joblib.dump({"model":model,"feature_names":names},out/f"{a.model}.joblib")
    print("Validation predictions generated. Model saved.")
if __name__=="__main__":
    main()
