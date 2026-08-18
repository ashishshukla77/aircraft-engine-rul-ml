import json, joblib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def main():
    bundle=joblib.load("models/xgboost.joblib")
    model=bundle["model"]
    names=bundle["feature_names"]
    importance=getattr(model,"feature_importances_",None)
    if importance is None: raise RuntimeError("Feature importance unavailable.")
    idx=np.argsort(importance)[-20:][::-1]
    plt.figure(figsize=(8,7))
    plt.barh(range(len(idx)),importance[idx])
    plt.yticks(range(len(idx)),[names[i] for i in idx])
    plt.gca().invert_yaxis()
    plt.title("XGBoost Feature Importance - FD001")
    plt.tight_layout()
    Path("reports/figures").mkdir(parents=True,exist_ok=True)
    plt.savefig("reports/figures/xgboost_feature_importance.png",dpi=250)
    plt.close()
    Path("reports/generated/feature_importance.json").write_text(
        json.dumps({names[i]:float(importance[i]) for i in idx},indent=2)
    )
if __name__=="__main__":
    main()
