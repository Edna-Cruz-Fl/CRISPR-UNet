#!/usr/bin/env python3
"""
Reune los resultados de entrenamiento (ablacion y modelos finales) en tablas
listas para graficar. Lee runs/<grupo>/<corrida>/resumen.json y
training_log.tsv; el nombre de la corrida debe ser <variante>_s<semilla>.

Salidas en --out_dir (por defecto figuras_datos/):
  entrenamiento_por_corrida.tsv  una fila por corrida (metricas de validacion)
  entrenamiento_resumen.tsv      media y desviacion estandar por variante
  curvas_entrenamiento.tsv       formato largo: corrida, epoca, metrica, valor

Uso:
  python recopilar_entrenamientos.py --runs runs/ablacion runs/final --out_dir figuras_datos

Autora: Edna Cruz
Fecha: 2026-10-11
"""

import argparse
import json
from pathlib import Path

import pandas as pd

DESCRIPCION = {
    "V0": "Completo (borrador)", "V1": "+ complemento reverso",
    "V2": "Sin dilataciones", "V3": "BatchNorm", "V4": "Cuello de 1 bloque",
    "V5": "Sin conexiones de salto", "V6": "CNN plana", "V7": "Ventana 512 nt",
    "V8": "+ autoatencion", "C1": "RC + ventana 512 (final)",
}
METRICAS = ["f1", "precision", "recall", "mcc", "pr_auc", "f1_max", "umbral_f1_max", "loss"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out_dir", default="figuras_datos")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    filas, curvas = [], []
    for base in a.runs:
        for res in sorted(Path(base).glob("*/resumen.json")):
            corrida = res.parent.name
            variante, _, semilla = corrida.rpartition("_s")
            js = json.loads(res.read_text())
            particion = Path(js["data_dir"]).name
            fila = dict(grupo=Path(base).name, corrida=corrida, variante=variante,
                        descripcion=DESCRIPCION.get(variante, variante),
                        particion=particion, semilla=int(semilla),
                        mejor_epoca=js["mejor_epoca"], n_parametros=js["n_parametros"],
                        minutos=js["minutos"], ventana=js["modelo"]["max_len"],
                        rc_aug=js["rc_aug"])
            fila.update({m: js["val"][m] for m in METRICAS})
            filas.append(fila)
            log = res.parent / "training_log.tsv"
            if log.exists():
                df = pd.read_csv(log, sep="\t")
                for col in ["train_loss", "val_loss", "val_f1", "val_pr_auc", "lr"]:
                    for ep, v in zip(df["epoch"], df[col]):
                        curvas.append(dict(corrida=corrida, variante=variante,
                                           particion=particion, semilla=int(semilla),
                                           epoca=ep, metrica=col, valor=v))

    df = pd.DataFrame(filas).drop_duplicates("corrida")
    df.to_csv(out / "entrenamiento_por_corrida.tsv", sep="\t", index=False)
    agg = {m: ["mean", "std"] for m in METRICAS + ["mejor_epoca", "minutos"]}
    res = df.groupby(["variante", "descripcion", "particion", "n_parametros"]).agg(agg)
    res.columns = [f"{m}_{s}" for m, s in res.columns]
    res = res.reset_index()
    ref = res.loc[(res["variante"] == "V0"), "f1_mean"]
    if len(ref):
        res["delta_f1_vs_V0"] = res["f1_mean"] - ref.iloc[0]
    res.sort_values("f1_mean", ascending=False).to_csv(
        out / "entrenamiento_resumen.tsv", sep="\t", index=False, float_format="%.5f")
    pd.DataFrame(curvas).to_csv(out / "curvas_entrenamiento.tsv", sep="\t", index=False)
    print(f"{len(df)} corridas -> {out}/")


if __name__ == "__main__":
    main()
