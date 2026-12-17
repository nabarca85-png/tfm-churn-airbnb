"""Funciones compartidas del caso airbnb_v3 (churn de hosts, Airbnb Buenos Aires).

Se usan en 01_eda, 02_features y 04_validacion_temporal para que la población, la etiqueta
y las variables se construyan EXACTAMENTE igual en cualquier corte.

Fuente: los 4 snapshots limpios (listings_limpio.parquet). No hay tabla de reseñas:
toda la dinámica sale de columnas agregadas del listing.
"""
import json
import numpy as np
import pandas as pd

SNAPS = ["2025-12-29", "2026-03-30", "2026-06-29", "2026-09-23"]   # nombre de carpeta (NO es la fecha real)


def fecha_corte(L, snap):
    """Fecha real del snapshot = máximo last_scraped (la extracción dura varios días)."""
    return pd.to_datetime(L.loc[L["snapshot"] == snap, "last_scraped"]).max().normalize()


def poblacion_etiqueta(L, s0, posteriores, excluir_transferidos=False):
    """Población en el corte s0 y etiqueta con los snapshots posteriores (el último es SF).

    - Población: hosts publicados en s0, >= 12 meses como host y >= 1 reseña antes del corte.
    - salió: host_id ausente en SF.
    - silencioso: sigue en SF, pero ningún anuncio suyo (en ningún snapshot posterior) tiene
      last_review > c0, es decir, 0 reseñas en el horizonte.
    - inactivo_al_corte: 0 reseñas en los 12 meses previos (number_of_reviews_ltm en s0).
    - excluir_transferidos=True (target principal v3): se sacan de la población los hosts con algún
      anuncio de s0 que sigue en SF bajo otro host_id (transferencia, no abandono).
    """
    c0 = fecha_corte(L, s0)
    sf = posteriores[-1]
    l0 = L[L["snapshot"] == s0]
    g = l0.groupby("host_id")
    P = pd.DataFrame({
        "antiguedad_meses": g["antig_host_meses"].max(),
        "hist_pre": g["number_of_reviews"].sum(),
        "frecuencia_12m": g["number_of_reviews_ltm"].sum(),
    }).reset_index()
    n0 = len(P)
    P = P[P["antiguedad_meses"] >= 12]
    n1 = len(P)
    P = P[P["hist_pre"] > 0].copy()
    n2 = len(P)
    n3 = None
    if excluir_transferidos:
        P = P[~P["host_id"].isin(transferidos(L, s0, sf))].copy()
        n3 = len(P)

    # reseñas posteriores al corte: last_review > c0 en cualquier anuncio del host en cada snapshot posterior
    for s in posteriores:
        ls = L[L["snapshot"] == s]
        con_post = set(ls.loc[ls["last_review"] > c0, "host_id"])
        P[f"resena_post_{s}"] = P["host_id"].isin(con_post)
    cols_post = [f"resena_post_{s}" for s in posteriores]
    P["con_resena_post"] = P[cols_post].any(axis=1)
    P["salio"] = ~P["host_id"].isin(set(L.loc[L["snapshot"] == sf, "host_id"]))
    P["segmento"] = np.select([P["salio"], ~P["con_resena_post"]],
                              ["churn: salió de la plataforma", "churn: silencioso"], default="activo")
    P["churn"] = (P["segmento"] != "activo").astype(int)
    P["inactivo_al_corte"] = P["frecuencia_12m"] == 0
    filtros = pd.Series({f"hosts publicados en {s0}": n0, "con >= 12 meses como host": n1,
                         "y con >= 1 reseña previa": n2,
                         **({"y sin anuncios transferidos a otro host": n3} if n3 is not None else {})}).to_frame("hosts")
    return P.reset_index(drop=True), c0, filtros


def _n_items(s):
    try:
        return float(len(json.loads(s)))
    except (TypeError, ValueError):
        return np.nan


BASE = ["antiguedad_meses", "frecuencia_12m", "diversidad", "anuncios_totales", "satisfaccion", "presion_mercado"]
DIN = ["hist_pre", "dias_ultima", "tendencia", "aceleracion", "antiguedad_resenas_dias", "resenas_30d",
       "pct_anuncios_con_resena_12m"]
FRIC = ["superhost", "foto_perfil", "identidad_verificada", "tiene_bio", "tiene_ubicacion", "antig_usuario_meses"]
RENOM = {"capacidad": "accommodates", "dormitorios": "bedrooms", "banos": "bathrooms_num", "camas": "beds",
         "noches_min": "minimum_nights", "noches_max": "maximum_nights", "disp_30": "availability_30",
         "disp_90": "availability_90", "disp_365": "availability_365", "ocupacion_est": "estimated_occupancy_l365d",
         "resenas_por_mes": "reviews_per_month", "punt_exactitud": "review_scores_accuracy",
         "punt_limpieza": "review_scores_cleanliness", "punt_checkin": "review_scores_checkin",
         "punt_comunicacion": "review_scores_communication", "punt_ubicacion": "review_scores_location",
         "punt_valor": "review_scores_value"}
ANUN = ["n_amenities", "largo_descripcion", "pct_casa_entera"] + list(RENOM)
BLOQ = {"base": BASE, "dinámica": DIN, "fricción": FRIC, "anuncio": ANUN}


def variables(L, s0, c0, P):
    """Variables por host medidas SOLO con el snapshot de corte s0 (sin fuga)."""
    d = L[L["snapshot"] == s0].copy()
    f = lambda s: s.astype("Float64").astype("float64")
    # --- dinámica a nivel anuncio
    d["dias_ult"] = (c0 - d["last_review"]).dt.days.astype("float64")
    d["dias_pri"] = (c0 - d["first_review"]).dt.days.astype("float64")
    d["con_resena_12m"] = (d["number_of_reviews_ltm"] > 0).astype("float64")
    # --- fricción
    d["superhost"] = f(d["host_is_superhost"])
    d["foto_perfil"] = f(d["host_has_profile_pic"])
    d["identidad_verificada"] = f(d["host_identity_verified"])
    d["tiene_bio"] = d["host_about"].notna().astype("float64")
    d["tiene_ubicacion"] = d["host_location"].notna().astype("float64")
    d["antig_usuario_meses"] = f(d["hosts_time_as_user_years"] * 12 + d["hosts_time_as_user_months"])
    # --- anuncio
    d["n_amenities"] = d["amenities"].map(_n_items)
    d["largo_descripcion"] = d["description"].str.len().astype("float64")
    d["pct_casa_entera"] = d["room_type"].eq("Entire home/apt").fillna(False).astype("float64")
    for nuevo, orig in RENOM.items():
        d[nuevo] = f(d[orig])
    d["anuncios_barrio"] = d.groupby("neighbourhood_cleansed")["id"].transform("count").astype("float64")
    for c in ["number_of_reviews", "number_of_reviews_ltm", "number_of_reviews_l30d", "host_listings_count"]:
        d[c] = f(d[c])

    g = d.groupby("host_id")
    A = g[FRIC + ANUN].mean()
    A["diversidad"] = g["id"].count()
    A["anuncios_totales"] = g["host_listings_count"].max()
    A["satisfaccion"] = g["review_scores_rating"].mean()
    A["presion_mercado"] = g["anuncios_barrio"].mean()
    A["resenas_30d"] = g["number_of_reviews_l30d"].sum()
    A["dias_ultima"] = g["dias_ult"].min()
    A["antiguedad_resenas_dias"] = g["dias_pri"].max()
    A["pct_anuncios_con_resena_12m"] = g["con_resena_12m"].mean()
    A = A.astype("float64").reset_index()

    X = P.merge(A, on="host_id", how="left")
    ltm, n = X["frecuencia_12m"].astype("float64"), X["hist_pre"].astype("float64")
    # tendencia: ritmo del último mes anualizado vs. último año (> 0 = en alza)
    X["tendencia"] = (12 * X["resenas_30d"] - ltm) / (ltm + 1)
    # aceleración: último año vs. promedio anual de los años anteriores (desde la primera reseña)
    anios_prev = (X["antiguedad_resenas_dias"] / 365.25 - 1).clip(lower=1)
    X["aceleracion"] = np.log1p(ltm) - np.log1p((n - ltm).clip(lower=0) / anios_prev)
    return X


def preparar_snapshots(L):
    """Columnas derivadas comunes (antigüedad como host en meses)."""
    L = L.copy()
    L["antig_host_meses"] = (L["hosts_time_as_host_years"] * 12 + L["hosts_time_as_host_months"]).astype("Float64").astype("float64")
    return L


# ---------------------------------------------------------------- reseñas individuales (reviews.csv)
RES = ["meses_con_resenas", "huespedes_unicos", "diversidad_huespedes", "huespedes_que_repiten",
       "tendencia_6m", "aceleracion_anual", "ritmo_3m", "gap_medio_dias", "atraso_relativo",
       "meses_desde_mes_activo", "largo_medio_12m", "pct_negativas_12m"]


def variables_resenas(R, L, snap, c0):
    """Variables de reseñas individuales visibles en el corte.

    R: reseñas del reviews.csv publicado junto con el snapshot `snap` (solo lo visible ese día),
    filtradas a date <= c0. Cada reseña se asigna al dueño del anuncio EN ese snapshot.
    """
    dueño = L.loc[L["snapshot"] == snap, ["id", "host_id"]].rename(columns={"id": "listing_id"})
    r = R[R["date"] <= c0].merge(dueño, on="listing_id")
    r["dias"] = (c0 - r["date"]).dt.days
    a = r[r["dias"] < 365]
    g, ga = r.groupby("host_id"), a.groupby("host_id")
    F = pd.DataFrame(index=g.size().index)
    F["meses_con_resenas"] = ga["date"].apply(lambda d: d.dt.to_period("M").nunique())
    F["huespedes_unicos"] = ga["reviewer_id"].nunique()
    n12 = ga.size()
    F["diversidad_huespedes"] = F["huespedes_unicos"] / n12
    rep = r.groupby(["host_id", "reviewer_id"]).size()
    F["huespedes_que_repiten"] = rep.gt(1).groupby("host_id").mean()
    h1 = r[r["dias"] < 182].groupby("host_id").size()
    h2 = r[(r["dias"] >= 182) & (r["dias"] < 365)].groupby("host_id").size()
    prev = r[(r["dias"] >= 365) & (r["dias"] < 730)].groupby("host_id").size()
    q1 = r[r["dias"] < 91].groupby("host_id").size()
    q2 = r[(r["dias"] >= 91) & (r["dias"] < 182)].groupby("host_id").size()
    F = F.join(pd.DataFrame({"h1": h1, "h2": h2, "prev": prev, "q1": q1, "q2": q2})).fillna(
        {"h1": 0, "h2": 0, "prev": 0, "q1": 0, "q2": 0, "meses_con_resenas": 0, "huespedes_unicos": 0})
    F["tendencia_6m"] = (F["h1"] - F["h2"]) / (F["h1"] + F["h2"] + 1)
    F["aceleracion_anual"] = np.log1p(F["h1"] + F["h2"]) - np.log1p(F["prev"])
    F["ritmo_3m"] = (F["q1"] - F["q2"]) / (F["q1"] + F["q2"] + 1)
    # regularidad: separación media entre reseñas del último año y cuánto se pasó la actual
    rs = a.sort_values("date")
    gap = rs.groupby("host_id")["date"].apply(lambda d: d.diff().dt.days.mean())
    F["gap_medio_dias"] = gap
    F["atraso_relativo"] = g["dias"].min() / gap.clip(lower=1)
    F["meses_desde_mes_activo"] = g["dias"].min() // 30
    F["largo_medio_12m"] = ga["largo"].mean()
    F["pct_negativas_12m"] = ga["negativa"].mean()
    return F[RES].astype("float64").reset_index()


def transferidos(L, s0, sf):
    """Hosts de s0 con algún anuncio que sigue en sf bajo otro host_id (transferencia)."""
    a = L.loc[L["snapshot"] == s0, ["id", "host_id"]]
    b = L.loc[L["snapshot"] == sf, ["id", "host_id"]].rename(columns={"host_id": "h2"})
    m = a.merge(b, on="id")
    return set(m.loc[m["host_id"] != m["h2"], "host_id"])
