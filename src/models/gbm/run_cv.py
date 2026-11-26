"""Run folds A/B/C, write OOF + test preds + registry row. Usage: python -m src.models.gbm.run_cv lgbm_v1"""
import sys, subprocess, hashlib, os
import pandas as pd
from src.common import cv
import importlib

name = sys.argv[1] if len(sys.argv) > 1 else "lgbm_v1"
kind = sys.argv[2] if len(sys.argv) > 2 else "lgbm"   # lgbm | xgb | cat
notes = sys.argv[3] if len(sys.argv) > 3 else "02 build_features leave-window-out + cal_*"
mod = importlib.import_module(f"src.models.gbm.{kind}")
Model = {"lgbm": "LGBMModel", "xgb": "XGBModel", "cat": "CatModel"}[kind]
df = pd.read_csv("data/raw/train.csv")
test = pd.read_csv("data/raw/test.csv")
oof, scores = [], {}
for k, f in cv.FOLDS.items():
    tr, va = cv.split(df, k)
    m = getattr(mod, Model)().fit(tr, f["origin"])
    p = m.predict(va)
    scores[k] = cv.fold_scores(va, p, k)
    oof.append(pd.DataFrame({"id": va["id"].values, "fold": k, "pred": p}))
    print(k, {a: round(b, 4) for a, b in scores[k].items()})
s = cv.summary(scores)
print("summary", round(s, 4))
os.makedirs("artifacts/oof", exist_ok=True); os.makedirs("artifacts/test", exist_ok=True)
pd.concat(oof).to_parquet(f"artifacts/oof/{name}.parquet", index=False)
m = getattr(mod, Model)().fit(df, cv.FINAL_ORIGIN)
pd.DataFrame({"id": test["id"].values, "pred": m.predict(test)}).to_parquet(f"artifacts/test/{name}.parquet", index=False)
sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
cfg = hashlib.md5(repr(sorted(mod.PARAMS.items())).encode()).hexdigest()[:8]
row = f"{name},{sha},{cfg},{scores['A']['all']:.4f},{scores['B']['all']:.4f},{scores['C']['all']:.4f},{s:.4f},{notes}\n"
with open("experiments/registry.csv", "a") as fh:
    fh.write(row)
