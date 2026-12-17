"""Funciones para llevar los CRUDOS de otra ciudad (Inside Airbnb) al mismo formato que los snapshots
limpios de Buenos Aires, de modo que airbnb_v3_lib.py calcule población, etiqueta y variables igual.

La limpieza replica la de Buenos Aires (Desktop/datasets/data/interim/log):
  1. Quitar filas sin id y duplicadas por id (antes y después de alinear columnas).
  2. Alinear al esquema común de Buenos Aires (esquema_comun.json): mismas columnas y mismo tipo.
     Las columnas que no vienen en el crudo quedan vacías; las que sobran se descartan.
  3. Tipos: enteros (Int64), decimales (Float64, precio sin "$" ni ","), booleanos (t/f), fechas.
  4. bathrooms_num = número que aparece en bathrooms_text ("Half-bath" = 0,5), porque `bathrooms`
     a veces viene vacío.
No se borran columnas ni se imputan nulos (BA tampoco lo hizo).
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

NEG = ("sucio|sucia|suciedad|dirty|filthy|cucaracha|cockroach|ruido|noisy|noise|no funciona|not working|broken|roto|rota|"
       "terrible|horrible|p[eé]sim|decepci|disappoint|no recomiendo|not recommend|estafa|scam|mal olor|smell|humedad|mold|moho")


def _banos(txt):
    if pd.isna(txt):
        return np.nan
    t = str(txt).lower()
    m = re.search(r"\d+(\.\d+)?", t)
    if m:
        return float(m.group())
    return 0.5 if "half" in t else np.nan


def limpiar_listings(ruta_csv, esquema, snapshot):
    """Crudo listings.csv(.gz) -> tabla con las mismas columnas y tipos que listings_limpio.parquet de BA."""
    crudo = pd.read_csv(ruta_csv, low_memory=False)
    n0 = len(crudo)
    d = crudo[crudo["id"].notna()].drop_duplicates("id")
    n1 = len(d)
    out = pd.DataFrame(index=d.index)
    for col, tipo in esquema.items():
        s = d[col] if col in d.columns else pd.Series(pd.NA, index=d.index)
        if tipo == "Int64":
            out[col] = pd.to_numeric(s, errors="coerce").round().astype("Int64")
        elif tipo == "Float64":
            if s.dtype == object:
                s = s.astype("string").str.replace(r"[$,]", "", regex=True)
            out[col] = pd.to_numeric(s, errors="coerce").astype("Float64")
        elif tipo == "boolean":
            out[col] = s.map({"t": True, "f": False, True: True, False: False}).astype("boolean")
        elif tipo.startswith("datetime"):
            out[col] = pd.to_datetime(s, errors="coerce")
        else:
            out[col] = s.astype("string")
    out["bathrooms_num"] = d["bathrooms_text"].map(_banos).astype("Float64") if "bathrooms_text" in d else pd.NA
    out["snapshot"] = pd.Timestamp(snapshot)
    out = out.drop_duplicates("id").reset_index(drop=True)
    faltan = [c for c in esquema if c not in crudo.columns]
    resumen = {"filas crudo": n0, "sin id / duplicadas": n0 - n1, "filas limpias": len(out),
               "columnas del esquema BA": len(esquema), "columnas que no vienen (quedan vacías)": len(faltan)}
    return out, resumen, faltan


def preparar_resenas(ruta_csv, destino):
    """reviews.csv(.gz) -> parquet de una fila por reseña SIN texto: largo del comentario y marca de queja
    (mismo léxico que 00_datos de airbnb_v3)."""
    import duckdb
    src, dst = Path(ruta_csv).as_posix(), Path(destino).as_posix()
    duckdb.sql(f"""COPY (SELECT listing_id, id, CAST(date AS DATE) AS date, reviewer_id,
                   length(coalesce(comments, '')) AS largo,
                   regexp_matches(lower(coalesce(comments, '')), '({NEG})') AS negativa
                 FROM read_csv('{src}', header=true, quote='"', escape='"', ignore_errors=true))
                 TO '{dst}' (FORMAT PARQUET)""")
    return duckdb.sql(f"SELECT count(*) AS reseñas, min(date) AS desde, max(date) AS hasta, "
                      f"round(avg(negativa::int), 3) AS pct_negativas FROM '{dst}'").df().iloc[0].to_dict()


def leer_esquema(ruta):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))
