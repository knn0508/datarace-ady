"""Run folds A/B/C, write OOF + test preds + registry row. Usage: python -m src.models.gbm.run_cv lgbm_v1"""
import sys, subprocess, hashlib, os
import pandas as pd
from src.common import cv
import importlib

name = sys.argv[1] if len(sys.argv) > 1 else "lgbm_v1"
kind = sys.argv[2] if len(sys.argv) > 2 else "lgbm"   # lgbm | xgb | cat
notes = sys.argv[3] if len(sys.argv) > 3 else "02 build_features leave-window-out + cal_*"
notes = notes.replace(",", ";")
mod = importlib.import_module(f"src.models.gbm.{kind}")
Model = {"lgbm": "LGBMModel", "xgb": "XGBModel", "cat": "CatModel"}[kind]
EXTRA = (71, 72, 73, 74, 735, 736)   # extra trains, train-only; EXCL_EXTRA=1 drops them from the FIT
excl = os.environ.get("EXCL_EXTRA") == "1"
fitf = (lambda d: d[~d["train_n"].isin(EXTRA)]) if excl else (lambda d: d)
from src.models.gbm import lgbm as _l
_l.DEP = os.environ.get("DEP", "1") == "1"   # DEP=0 -> *_nodep variant (no dep_hour)
if os.environ.get("TUNED") == "1":   # use Optuna best params (src/models/gbm/best_<kind>.json)
    import json
    mod.PARAMS.update(json.load(open(f"src/models/gbm/best_{kind}.json")))
df = pd.read_csv("data/raw/train.csv")
test = pd.read_csv("data/raw/test.csv")
oof, scores, tt = [], {}, {}
for k, f in cv.FOLDS.items():
    tr, va = cv.split(df, k)
    m = getattr(mod, Model)().fit(fitf(tr), f["origin"])
    p = m.predict(va)
    scores[k] = cv.fold_scores(va, p, k)
    tt[k] = cv.fold_scores_tt(va, p, k)
    oof.append(pd.DataFrame({"id": va["id"].values, "fold": k, "pred": p}))
    print(k, {a: round(b, 4) for a, b in scores[k].items()})
s = cv.summary(scores)
s_tt = cv.summary(tt)
print("TT", {k: round(v["all"], 4) for k, v in tt.items()}, "summary_tt", round(s_tt, 4))
print("summary", round(s, 4))
os.makedirs("artifacts/oof", exist_ok=True); os.makedirs("artifacts/test", exist_ok=True)
pd.concat(oof).to_parquet(f"artifacts/oof/{name}.parquet", index=False)
m = getattr(mod, Model)().fit(fitf(df), cv.FINAL_ORIGIN)
pd.DataFrame({"id": test["id"].values, "pred": m.predict(test)}).to_parquet(f"artifacts/test/{name}.parquet", index=False)
sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
cfg = hashlib.md5(repr(sorted(mod.PARAMS.items())).encode()).hexdigest()[:8]
row = f"{name},{sha},{cfg},{scores['A']['all']:.4f},{scores['B']['all']:.4f},{scores['C']['all']:.4f},{s:.4f},{notes}; TT A/B/C/sum {tt['A']['all']:.4f}/{tt['B']['all']:.4f}/{tt['C']['all']:.4f}/{s_tt:.4f}{'; excl_extra_trains_in_fit' if excl else ''}\n"
with open("experiments/registry.csv", "a") as fh:
    fh.write(row)
