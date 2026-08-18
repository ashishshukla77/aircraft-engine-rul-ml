from dataclasses import dataclass
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from .config import COLUMNS, FEATURE_CANDIDATES, RUL_CAP, WINDOW_SIZE, STRIDE, VAL_RATIO, SEED

@dataclass
class WindowSplit:
    X: np.ndarray
    y: np.ndarray
    units: np.ndarray
    cycles: np.ndarray

def read_file(path):
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if df.shape[1] != 26:
        raise ValueError(f"{path} has {df.shape[1]} columns; expected 26")
    df.columns = COLUMNS
    return df

def add_train_rul(df):
    out=df.copy()
    out["rul"]=out.groupby("unit")["cycle"].transform("max")-out["cycle"]
    out["rul"]=out["rul"].clip(upper=RUL_CAP)
    return out

def add_test_rul(df, rul_path):
    out=df.copy()
    truth=pd.read_csv(rul_path, sep=r"\s+", header=None).iloc[:,0]
    truth.index=np.arange(1,len(truth)+1)
    out["rul"]=(
        out.groupby("unit")["cycle"].transform("max")
        -out["cycle"]+out["unit"].map(truth)
    ).clip(upper=RUL_CAP)
    return out

def make_windows(df, feature_cols):
    X=[]; y=[]; units=[]; cycles=[]
    for unit, g in df.groupby("unit", sort=True):
        g=g.sort_values("cycle")
        values=g[feature_cols].to_numpy(np.float32)
        rul=g["rul"].to_numpy(np.float32)
        cycles_arr=g["cycle"].to_numpy(np.int32)
        for start in range(0,len(g)-WINDOW_SIZE+1,STRIDE):
            end=start+WINDOW_SIZE
            X.append(values[start:end])
            y.append(float(rul[end-1]))
            units.append(int(unit))
            cycles.append(int(cycles_arr[end-1]))
    return WindowSplit(np.stack(X),np.array(y,np.float32),np.array(units),np.array(cycles))

def prepare():
    train=add_train_rul(read_file(Path("data/raw/train_FD001.txt")))
    test=add_test_rul(read_file(Path("data/raw/test_FD001.txt")), Path("data/raw/RUL_FD001.txt"))
    ids=sorted(train.unit.unique())
    train_ids,val_ids=train_test_split(ids,test_size=VAL_RATIO,random_state=SEED)
    tr=train[train.unit.isin(train_ids)].copy()
    va=train[train.unit.isin(val_ids)].copy()

    variances=tr[FEATURE_CANDIDATES].var()
    feature_cols=variances[variances>1e-8].index.tolist()

    scaler=StandardScaler().fit(tr[feature_cols])
    for frame in (tr,va,test):
        frame[feature_cols]=scaler.transform(frame[feature_cols])

    PROCESSED=Path("data/processed/FD001")
    PROCESSED.mkdir(parents=True,exist_ok=True)
    joblib.dump(scaler,PROCESSED/"scaler.joblib")

    splits={
        "train":make_windows(tr,feature_cols),
        "val":make_windows(va,feature_cols),
        "test":make_windows(test,feature_cols)
    }
    for name,s in splits.items():
        np.savez_compressed(PROCESSED/f"{name}.npz",X=s.X,y=s.y,units=s.units,cycles=s.cycles)

    metadata={"feature_cols":feature_cols,"train_units":list(map(int,train_ids)),
              "val_units":list(map(int,val_ids)),"rul_cap":RUL_CAP,
              "window_size":WINDOW_SIZE,"n_train":len(splits["train"].y),
              "n_val":len(splits["val"].y),"n_test":len(splits["test"].y)}
    (PROCESSED/"metadata.json").write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2))
    return metadata

def load_split(name):
    d=np.load(Path("data/processed/FD001")/f"{name}.npz")
    return WindowSplit(d["X"],d["y"],d["units"],d["cycles"])
