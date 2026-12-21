#!/usr/bin/env python3
"""
estratificar_identidad.py
Desempeno de CRISPR-UNet en prueba estratificado por la similitud de cada
region con el entrenamiento (comentario 3 del arbitraje).

Cada region de prueba se asigna a un intervalo segun la identidad maxima
de sus DR con cualquier DR de entrenamiento o validacion (columna
identidad_max de identidad_dr_test.tsv, generada por particiones_y_homologia.py):
la region toma el valor de su DR MAS parecida, de modo que una region solo
cae en un intervalo bajo si ninguna de sus DR se parece al entrenamiento.

Los conteos por region (crispr_unet_por_region.tsv de calcular_metricas_v4.py)
se suman dentro de cada intervalo y las metricas se calculan con las mismas
formulas del protocolo de evaluacion. Con varias semillas se reporta media y
desviacion estandar.

USO
  python estratificar_identidad.py --particion genero \\
      --identidad particiones/genero/identidad_dr_test.tsv \\
      --por_region metricas_test/genero_s{1,2,3}/crispr_unet_por_region.tsv \\
      --out_dir figuras_datos/estratificacion_identidad

Los valores de identidad_max vienen de rapidfuzz con dtype float32, de modo
que una identidad de exactamente 0.90 se guarda como 0.8999999762 y caeria en
el intervalo 0.80 a < 0.90. Por eso se redondea a 6 decimales antes de asignar
el intervalo (cambio del 2026-12-10).

Autora: Edna Cruz
Fecha: 2026-10-12 / 2026-12-10 (redondeo de identidad_max antes de los intervalos)
       / 2026-12-11 (TSV con 6 decimales y precision DR en pantalla, para redondear la Tabla 4 sin ambiguedad)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from calcular_metricas_v4 import CLAVES_CONTEO, resumir

INTERVALOS = [("identidad = 1.00", 1.0, 1.01), ("0.90 a < 1.00", 0.90, 1.0),
              ("0.80 a < 0.90", 0.80, 0.90), ("< 0.80", 0.0, 0.80)]
METRICAS = ["f1_nt", "prec_dr", "rec_dr", "f1_dr", "rec_locus", "f1_locus",
            "prec_arr", "rec_arr", "f1_arr"]


def intervalo(x):
    for nombre, lo, hi in INTERVALOS:
        if lo <= x < hi:
            return nombre
    return "sin DR"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--particion", required=True)
    ap.add_argument("--identidad", required=True)
    ap.add_argument("--por_region", nargs="+", required=True)
    ap.add_argument("--out_dir", default="figuras_datos/estratificacion_identidad")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ide = pd.read_csv(a.identidad, sep="\t", usecols=["region_id", "identidad_max"])
    ide["identidad_max"] = ide["identidad_max"].round(6)   # float32 -> 0.9 exacto
    maxreg = ide.groupby("region_id")["identidad_max"].max()
    bins = maxreg.map(intervalo)

    filas = []
    for k, ruta in enumerate(a.por_region, 1):
        d = pd.read_csv(ruta, sep="\t")
        d["intervalo"] = d["reg_id"].map(bins).fillna("sin DR")
        for nombre, g in d.groupby("intervalo"):
            conteos = {c: int(g[c].sum()) for c in CLAVES_CONTEO if c in g.columns}
            for c in CLAVES_CONTEO:
                conteos.setdefault(c, 0)
            r = resumir(conteos)
            filas.append(dict(particion=a.particion, semilla=k, intervalo=nombre,
                              regiones=len(g), drs_ref=int(g["n_drs_real"].sum()),
                              arreglos_ref=int(g["n_arrs_real"].sum()),
                              **{m: r[m] for m in METRICAS}))
    df = pd.DataFrame(filas)
    df.to_csv(out / f"estratificacion_{a.particion}_por_semilla.tsv", sep="\t",
              index=False, float_format="%.6f")

    orden = [n for n, _, _ in INTERVALOS] + ["sin DR"]
    res = df.groupby("intervalo").agg(
        regiones=("regiones", "first"), drs_ref=("drs_ref", "first"),
        arreglos_ref=("arreglos_ref", "first"),
        **{f"{m}_media": (m, "mean") for m in METRICAS},
        **{f"{m}_de": (m, "std") for m in METRICAS}).reindex(
        [o for o in orden if o in set(df["intervalo"])]).reset_index()
    res.insert(0, "particion", a.particion)
    res.to_csv(out / f"estratificacion_{a.particion}.tsv", sep="\t", index=False,
               float_format="%.6f")

    print(f"\n{a.particion}: {len(a.por_region)} semilla(s) | regiones de prueba con DR: {len(maxreg):,} | "
          f"con identidad maxima exactamente 0.90: {(maxreg == 0.9).sum():,}")
    print(f"{'intervalo':<18}{'regiones':>9}{'DR ref':>9}{'F1 NT':>9}{'F1 DR':>9}"
          f"{'Prec DR':>9}{'Rec DR':>9}{'Rec locus':>11}{'F1 ARR':>9}")
    for _, r in res.iterrows():
        print(f"{r['intervalo']:<18}{r['regiones']:>9,}{r['drs_ref']:>9,}"
              f"{r['f1_nt_media']:>9.4f}{r['f1_dr_media']:>9.4f}{r['prec_dr_media']:>9.4f}{r['rec_dr_media']:>9.4f}"
              f"{r['rec_locus_media']:>11.4f}{r['f1_arr_media']:>9.4f}")


if __name__ == "__main__":
    main()
