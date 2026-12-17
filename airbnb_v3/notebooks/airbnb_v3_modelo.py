"""Pipeline de modelado reutilizable (selección + elección + evaluación), idéntico al de 02/03.
Lo usan 06_experimentos y el master para comparar variantes con el MISMO procedimiento."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SAL, SIL = "churn: salió de la plataforma", "churn: silencioso"
HGB_BASE = dict(max_depth=4, learning_rate=0.05, max_iter=300)


def modelo(tipo, hgb=None):
    imp = SimpleImputer(strategy="median", add_indicator=True)
    if tipo == "logística":
        return make_pipeline(imp, StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    if tipo == "random forest":
        return make_pipeline(imp, RandomForestClassifier(n_estimators=300, min_samples_leaf=20, class_weight="balanced",
                                                         n_jobs=-1, random_state=42))
    return HistGradientBoostingClassifier(**(hgb or HGB_BASE), class_weight="balanced", early_stopping=False, random_state=42)


def log_cols(TR, cols):
    return [c for c in cols if TR[c].min() >= 0 and TR[c].skew() > 2]


def prep(df, cols, logc):
    return df[cols].apply(lambda s: np.log1p(s) if s.name in logc else s)


def lift(y, p, q=0.10):
    idx = np.argsort(-p)[: int(len(y) * q)]
    return y[idx].mean() / y.mean()


def metricas(df, p):
    m = ~df["inactivo_al_corte"].values
    y, pa, sg = df["churn"].values[m], p[m], df["segmento"].values[m]
    out = {"azar alerta": y.mean(), "PR-AUC alerta": average_precision_score(y, pa), "ROC-AUC alerta": roc_auc_score(y, pa),
           "lift @10 %": lift(y, pa), "ROC-AUC total": roc_auc_score(df["churn"], p)}
    for nom, seg in [("salió", SAL), ("silencioso", SIL)]:
        k = np.isin(sg, ["activo", seg])
        if (sg[k] == seg).any():
            out[f"PR-AUC {nom}"] = average_precision_score((sg[k] == seg).astype(int), pa[k])
    return out


def seleccion_redundancia(TR, cand):
    act = TR[~TR["inactivo_al_corte"]]
    fz = {}
    for c in cand:
        ok = act[c].notna()
        if act.loc[ok, c].nunique() < 2 or act[c].isna().mean() >= 0.5:
            continue
        fz[c] = abs(roc_auc_score(act.loc[ok, "churn"], act.loc[ok, c]) - 0.5)
    orden = sorted(fz, key=fz.get, reverse=True)
    cr = TR[orden].corr(method="spearman").abs()
    sel = []
    for c in orden:
        if all(cr.loc[c, k] < 0.9 for k in sel):
            sel.append(c)
    return sel


def pipeline(TR, TE, cand, tipos=("logística", "random forest", "gradient boosting"), hgb=None, semillas=2, fijo=None):
    """Selección (redundancia + curva de importancia) y elección del modelo SOLO con TR; mide en TE.
    fijo=(tipo, variables) salta la selección."""
    mA = ~TR["inactivo_al_corte"].values
    pr_al = lambda p: average_precision_score(TR["churn"].values[mA], p[mA])

    def oof(cols, tipo, s=0, logc=None):
        cv = StratifiedKFold(5, shuffle=True, random_state=s)
        return cross_val_predict(modelo(tipo, hgb), prep(TR, cols, logc), TR["churn"], cv=cv, method="predict_proba")[:, 1]

    if fijo:
        mejor, selv = fijo
        logc = log_cols(TR, selv)
        cvres = {mejor: np.mean([pr_al(oof(selv, mejor, s, logc)) for s in range(semillas)])}
    else:
        vars_ = seleccion_redundancia(TR, cand)
        logc = log_cols(TR, vars_)
        Xp = prep(TR, vars_, logc)
        imp = pd.DataFrame(index=vars_)
        for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(Xp, TR["churn"])):
            m = modelo("random forest").fit(Xp.iloc[a], TR["churn"].iloc[a])
            imp[k] = permutation_importance(m, Xp.iloc[b], TR["churn"].iloc[b], scoring="average_precision",
                                            n_repeats=3, random_state=0, n_jobs=-1).importances_mean
        orden = imp.mean(axis=1).sort_values(ascending=False).index.tolist()
        ks = sorted({k for k in [5, 8, 10, 12, 15, 20, 30, len(vars_)] if k <= len(vars_)})
        curva = {k: np.mean([pr_al(oof(orden[:k], "random forest", s, logc)) for s in range(semillas)]) for k in ks}
        K = min(k for k in ks if curva[k] >= max(curva.values()) - 0.005)
        selv = orden[:K]
        logc = log_cols(TR, selv)
        cvres = {t: np.mean([pr_al(oof(selv, t, s, logc)) for s in range(semillas)]) for t in tipos}
        mejor = max(cvres, key=cvres.get)
    fit = modelo(mejor, hgb).fit(prep(TR, selv, logc), TR["churn"])
    p = fit.predict_proba(prep(TE, selv, logc))[:, 1]
    return {"modelo": mejor, "variables": selv, "cv": cvres[mejor], "metricas": metricas(TE, p), "p": p, "fit": fit, "logc": logc}
