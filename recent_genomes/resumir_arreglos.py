#!/usr/bin/env python3
"""
resumir_arreglos.py
Copia de resumir_negcontrol.py con nombres neutros, para cualquier conjunto
de genomas preparado con preparar_secuencias.py (p. ej. genomas bacterianos
recientes, seccion 2.6). El criterio de arreglo, la conversion de
coordenadas y la eliminacion de repetidos en los solapes son los mismos;
solo cambian los nombres de las salidas (arreglos_*.tsv en lugar de
negcontrol_*.tsv). Reporta arreglos por genoma, por grupo y por megabase.

ENTRADAS
  --genomas     genomas_<etiqueta>.tsv     (preparar_secuencias.py)
  --secuencias  secuencias_<etiqueta>.tsv  (reg_id -> genoma y secuencia)
  --dir_pred    carpeta con <herramienta>_drs.tsv y <herramienta>_arrays.tsv
  --tools       ccf crisprdetect pilercr crispridentify crispr_unet_s1 ...

CONTROLES (el script se detiene en lugar de contar cero)
  - falta el archivo de arreglos o de repeticiones de una herramienta
  - una herramienta reporta un reg_id que no esta en la tabla de secuencias
  - una herramienta reporta arreglos pero ninguno conserva >= 3 repeticiones
    dentro de su intervalo (identificadores o coordenadas incompatibles
    entre sus dos tablas)

CRITERIO
  Arreglo = >= 3 DR de la misma secuencia con al menos el 50 % de su longitud
  dentro de [arr_start, arr_end]. La tolerancia cubre que PILER-CR reporta a
  veces el fin del arreglo 1-8 nt antes del fin de su ultima DR; en CCF,
  CRISPRidentify, CRISPRDetect y CRISPR-UNet da el mismo resultado que la
  contencion estricta (diag_contencion_stdout_20261026.log).

SALIDAS (--out_dir)
  arreglos_por_genoma.tsv     herramienta x genoma: arreglos, repeticiones, arreglos/Mbp
  arreglos_por_grupo.tsv      herramienta x grupo
  arreglos.tsv       lista de todos los arreglos predichos, con la secuencia original
                                (en genomas fragmentados, coordenadas ya en la secuencia original)

GENOMAS FRAGMENTADOS
  Si la tabla de secuencias tiene fragmentos (inicio0 > 0), las coordenadas se
  pasan a la secuencia original y los arreglos repetidos en los solapes se
  cuentan una sola vez (deduplicar_fragmentos).
  resumen.txt

Autora: Edna Cruz
Fecha: 2026-10-26
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

MIN_DRS = 3
FRACCION_DR = 0.5   # una DR cuenta para el arreglo si >= 50 % de su longitud cae en el intervalo


def detener(msg):
    sys.exit(f"ERROR: {msg}")


def deduplicar_fragmentos(df):
    """Pasa las coordenadas a la secuencia original (inicio0 del fragmento) y,
    cuando dos arreglos de FRAGMENTOS DISTINTOS se traslapan (la misma region
    vista en el solape, o un arreglo cortado en el borde de un fragmento),
    conserva solo el de mas repeticiones. Los arreglos de un mismo fragmento se
    dejan como los reporta la herramienta."""
    if df.empty:
        return df
    df = df.copy()
    df["arr_start"] += df["inicio0"]
    df["arr_end"] += df["inicio0"]
    conservar = []
    for _, g in df.groupby(["prefijo", "secuencia_original"], sort=False):
        g = g.sort_values(["arr_start", "n_drs"], ascending=[True, False])
        elegidos = []
        for i, r in g.iterrows():
            rival = next((j for j in elegidos[::-1]
                          if df.at[j, "reg_id"] != r.reg_id and df.at[j, "arr_end"] >= r.arr_start), None)
            if rival is None:
                elegidos.append(i)
            elif r.n_drs > df.at[rival, "n_drs"]:
                elegidos[elegidos.index(rival)] = i
        conservar += elegidos
    return df.loc[sorted(conservar)]


def cargar(dir_pred, t, seqs):
    rutas = {k: Path(dir_pred) / f"{t}_{k}.tsv" for k in ("drs", "arrays")}
    for k, r in rutas.items():
        if not r.exists():
            detener(f"{t}: no existe {r}")
    drs = pd.read_csv(rutas["drs"], sep="\t")
    arr = pd.read_csv(rutas["arrays"], sep="\t")
    for k, d in (("drs", drs), ("arrays", arr)):
        if len(d):
            ajenos = set(d["reg_id"].astype(str)) - set(seqs.index)
            if ajenos:
                detener(f"{t}_{k}.tsv tiene {len(ajenos)} reg_id que no estan en la tabla de "
                        f"secuencias, p. ej. {sorted(ajenos)[:3]}")
    # Criterio comun: arreglos con >= 3 repeticiones dentro de su intervalo. Una DR
    # cuenta si al menos la mitad de su longitud cae en el intervalo: PILER-CR
    # reporta a veces el fin del arreglo 1-8 nt antes del fin de su ultima DR.
    filas = []
    por_reg = {r: g for r, g in drs.groupby("reg_id")} if len(drs) else {}
    for r in arr.itertuples(index=False):
        dd = por_reg.get(r.reg_id)
        if dd is None:
            continue
        dentro = (dd["dr_end"].clip(upper=r.arr_end) - dd["dr_start"].clip(lower=r.arr_start) + 1).clip(lower=0)
        dd = dd[dentro >= FRACCION_DR * (dd["dr_end"] - dd["dr_start"] + 1)]
        if len(dd) >= MIN_DRS:
            filas.append(dict(reg_id=r.reg_id, arr_start=int(r.arr_start), arr_end=int(r.arr_end),
                              n_drs=len(dd), dr_len_mediana=float((dd["dr_end"] - dd["dr_start"] + 1).median())))
    df = pd.DataFrame(filas, columns=["reg_id", "arr_start", "arr_end", "n_drs", "dr_len_mediana"])
    if len(arr) and df.empty:
        detener(f"{t}: {len(arr)} arreglos en la tabla, pero ninguno con >= {MIN_DRS} repeticiones "
                f"dentro de su intervalo; revisar identificadores y coordenadas")
    df["prefijo"] = df["reg_id"].map(seqs["prefijo"])
    df["secuencia_original"] = df["reg_id"].map(seqs["secuencia_original"])
    df["inicio0"] = df["reg_id"].map(seqs["inicio0"]).fillna(0).astype(int) if "inicio0" in seqs else 0
    n_frag = len(df)
    if seqs["inicio0"].gt(0).any() if "inicio0" in seqs else False:
        df = deduplicar_fragmentos(df)
    extra = f" | sin repetidos de solapes: {len(df):>6}" if len(df) != n_frag else ""
    print(f"  {t:<16} arreglos en la tabla: {len(arr):>6} | con >= {MIN_DRS} repeticiones: {n_frag:>6}{extra}")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genomas", required=True)
    ap.add_argument("--secuencias", required=True)
    ap.add_argument("--dir_pred", required=True)
    ap.add_argument("--tools", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen = pd.read_csv(a.genomas, sep="\t")
    seqs = pd.read_csv(a.secuencias, sep="\t").set_index("reg_id")

    por_genoma, todos = [], []
    for t in a.tools:
        herramienta = "crispr_unet" if t.startswith("crispr_unet") else t
        arr = cargar(a.dir_pred, t, seqs)
        todos.append(arr.assign(herramienta=herramienta, corrida=t))
        cnt = arr.groupby("prefijo").agg(arreglos=("reg_id", "size"), repeticiones=("n_drs", "sum"))
        g = gen.set_index("prefijo").join(cnt).fillna({"arreglos": 0, "repeticiones": 0}).reset_index()
        g["herramienta"], g["corrida"] = herramienta, t
        g["arreglos_por_mbp"] = g["arreglos"] / (g["longitud_bp"] / 1e6)
        por_genoma.append(g)
    pg = pd.concat(por_genoma, ignore_index=True)
    pg.to_csv(out / "arreglos_por_genoma.tsv", sep="\t", index=False, float_format="%.4f")
    pd.concat(todos, ignore_index=True).to_csv(out / "arreglos.tsv", sep="\t", index=False)

    grp = pg.groupby(["herramienta", "corrida", "grupo", "grupo_nombre"], as_index=False).agg(
        genomas=("prefijo", "size"), mbp=("longitud_bp", lambda x: x.sum() / 1e6),
        arreglos=("arreglos", "sum"), genomas_con_arreglos=("arreglos", lambda x: int((x > 0).sum())))
    grp["arreglos_por_mbp"] = grp["arreglos"] / grp["mbp"]
    grp.to_csv(out / "arreglos_por_grupo.tsv", sep="\t", index=False, float_format="%.4f")

    tot = pg.groupby(["herramienta", "corrida"], as_index=False).agg(
        arreglos=("arreglos", "sum"), mbp=("longitud_bp", lambda x: x.sum() / 1e6),
        genomas_con_arreglos=("arreglos", lambda x: int((x > 0).sum())), genomas=("prefijo", "size"))
    tot["arreglos_por_mbp"] = tot["arreglos"] / tot["mbp"]
    tot = tot.groupby("herramienta").agg(
        arreglos=("arreglos", "mean"), arreglos_de=("arreglos", "std"), mbp=("mbp", "first"),
        por_mbp=("arreglos_por_mbp", "mean"), genomas_con=("genomas_con_arreglos", "mean"),
        genomas=("genomas", "first"))
    lineas = ["=" * 76, "Arreglos predichos (>= 3 repeticiones)", "=" * 76,
              f"{'herramienta':<16}{'arreglos':>10}{'por Mbp':>10}{'genomas con arreglos':>24}"]
    for h, r in tot.sort_values("por_mbp").iterrows():
        de = f" ± {r.arreglos_de:.1f}" if pd.notna(r.arreglos_de) else ""
        lineas.append(f"{h:<16}{r.arreglos:>8.1f}{de:<8}{r.por_mbp:>8.4f}"
                      f"{r.genomas_con:>14.1f} de {int(r.genomas)}")
    lineas += ["", "Por grupo (arreglos; media de semillas para CRISPR-UNet):"]
    tabla = grp.groupby(["grupo", "grupo_nombre", "herramienta"])["arreglos"].mean().unstack("herramienta")
    lineas.append(tabla.round(1).to_string())
    lineas += ["", "Por genoma (solo genomas con algun arreglo):"]
    tg = pg.groupby(["prefijo", "herramienta"])["arreglos"].mean().unstack("herramienta")
    lineas.append(tg[(tg > 0).any(axis=1)].round(1).to_string())
    texto = "\n".join(lineas)
    print(texto)
    (out / "resumen.txt").write_text(texto + "\n")


if __name__ == "__main__":
    main()
