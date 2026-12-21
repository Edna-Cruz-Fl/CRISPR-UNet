#!/usr/bin/env python3
"""
buscar_espaciadores_uhvdb.py
Secciones 2.7 / 3.8 - busqueda de los espaciadores de los loci consenso
metagenomicos contra los representantes de genomovar de UHVDB (Miller et al.,
NAR 2026;54:gkag1283), con control barajado.

PROCEDIMIENTO
  1. Consultas: los espaciadores del conjunto de analisis (loci predichos por
     CRISPR-UNet y confirmados por al menos otra herramienta), de TODAS las
     herramientas, de modo que se pueda comparar dentro de cada locus que
     espaciadores recupera cada una. Se buscan secuencias unicas; cada acierto
     se propaga despues a todas sus apariciones.
  2. Control: una version barajada de cada espaciador que conserva sus conteos
     de dinucleotidos (misma funcion que verificar_especificidad_barajado.py,
     convencion de la Tabla S3d), con la misma busqueda.
  3. blastn-short contra la base de UHVDB.
  4. Dos criterios:
       estricto  : alineamiento de la longitud completa del espaciador, sin
                   huecos y con <= --max_desaciertos desacierto(s), que es la
                   convencion de UHVDB para la asignacion de hospedero.
       permisivo : identidad >= --id_min sobre >= --cob_min de la longitud.
  5. Resumenes por herramienta, por locus y por muestra, con la tasa de
     aciertos real y la del control.

ENTRADAS
  --espaciadores  consenso/espaciadores_metagenomica.tsv
  --db            base de datos de blast ya construida (prefijo), o
  --fasta_uhvdb   FASTA de los representantes de genomovar (se construye la base)
  --metadatos     (opcional) tabla de UHVDB con una fila por genoma; se usa para
                  reportar cuantos clusteres de especie se alcanzan y para
                  separar los hospederos asignados solo por PHIST
  --col_genoma / --col_cluster / --col_hospedero / --col_metodo_hospedero
                  nombres de columna de esa tabla

SALIDAS (--out_dir)
  consultas.fasta, consultas_barajadas.fasta
  hits_crudos.tsv              salida de blastn de las dos busquedas
  aciertos_por_espaciador.tsv  un renglon por espaciador unico y criterio
  aciertos_por_herramienta.tsv real y control, por herramienta y criterio
  aciertos_por_locus.tsv       por locus y herramienta
  aciertos_por_muestra.tsv
  concordancia_aciertos.tsv    por locus: aciertos de CRISPR-UNet vs cada comparadora
  concordancia_aciertos_resumen.tsv
  busqueda_uhvdb.log
"""
import argparse
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

def _cargar_barajador():
    """Toma barajar_dinucleotidos de verificar_especificidad_barajado.py sin
    ejecutar el resto de ese script (importa calcular_metricas_v4, que vive en
    script_resnet). Se compila UNICAMENTE esa funcion, con su codigo tal cual,
    para no duplicarla aqui."""
    import ast
    import textwrap
    from collections import defaultdict
    ruta = Path(__file__).resolve().parent / "verificar_especificidad_barajado.py"
    if not ruta.exists():
        sys.exit(f"ERROR: no se encontro {ruta}; se necesita para el control barajado")
    arbol = ast.parse(ruta.read_text())
    for nodo in arbol.body:
        if isinstance(nodo, ast.FunctionDef) and nodo.name == "barajar_dinucleotidos":
            ambito = {"defaultdict": defaultdict}
            exec(compile(ast.Module(body=[nodo], type_ignores=[]),
                         str(ruta), "exec"), ambito)
            return ambito["barajar_dinucleotidos"]
    sys.exit(f"ERROR: barajar_dinucleotidos no esta en {ruta}")


barajar_dinucleotidos = _cargar_barajador()

CAMPOS = ["qseqid", "sseqid", "pident", "length", "mismatch", "gapopen",
          "qstart", "qend", "sstart", "send", "evalue", "bitscore", "qlen", "slen"]

registro = []


def log(msg=""):
    print(msg, flush=True)
    registro.append(msg)


def guardar_log(out):
    (out / "busqueda_uhvdb.log").write_text("\n".join(registro) + "\n")


def detener(msg, out):
    log(f"ERROR: {msg}")
    guardar_log(out)
    sys.exit(1)


def correr_blast(consultas, db, salida, a, out):
    cmd = [a.blastn, "-task", "blastn-short", "-query", str(consultas), "-db", str(db),
           "-dust", "no", "-soft_masking", "false", "-evalue", str(a.evalue),
           "-word_size", str(a.word_size), "-max_target_seqs", str(a.max_target_seqs),
           "-num_threads", str(a.jobs), "-outfmt", "6 " + " ".join(CAMPOS),
           "-out", str(salida)]
    log("  " + " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        detener(f"blastn fallo: {r.stderr.strip()[:400]}", out)
    if r.stderr.strip():
        log("  aviso de blastn: " + r.stderr.strip()[:200])


def clasificar(h, a):
    """Marca cada hit como estricto y/o permisivo."""
    completo = (h["length"] == h["qlen"]) & (h["gapopen"] == 0)
    h["estricto"] = completo & (h["mismatch"] <= a.max_desaciertos)
    h["permisivo"] = (h["pident"] >= a.id_min) & (h["length"] >= a.cob_min / 100 * h["qlen"])
    return h


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--espaciadores", required=True)
    ap.add_argument("--db")
    ap.add_argument("--fasta_uhvdb")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--metadatos")
    ap.add_argument("--col_genoma", default="uhvdb_id")
    ap.add_argument("--col_cluster", default="species_cluster_id")
    ap.add_argument("--col_hospedero", default="final_host_pred")
    ap.add_argument("--col_metodo_hospedero", default="metodo_hospedero")
    ap.add_argument("--blastn", default="blastn")
    ap.add_argument("--makeblastdb", default="makeblastdb")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--evalue", type=float, default=1.0)
    ap.add_argument("--word_size", type=int, default=7)
    ap.add_argument("--max_target_seqs", type=int, default=5000)
    ap.add_argument("--max_desaciertos", type=int, default=1)
    ap.add_argument("--id_min", type=float, default=95.0)
    ap.add_argument("--cob_min", type=float, default=95.0)
    ap.add_argument("--largo_min", type=int, default=20)
    ap.add_argument("--largo_max", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--todos_los_loci", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Si las dos tablas de hits ya estan en --out_dir (por ejemplo las que salieron
    # de blastn en teopanzolco), no hay que alinear nada y la base no hace falta.
    reutiliza = ((out / "hits_real.tsv").exists()
                 and (out / "hits_barajado.tsv").exists())
    if not reutiliza and not a.db and not a.fasta_uhvdb:
        detener("hay que dar --db o --fasta_uhvdb (o dejar hits_real.tsv y "
                "hits_barajado.tsv en --out_dir para reutilizarlos)", out)

    # ---------------- consultas ----------------
    esp = pd.read_csv(a.espaciadores, sep="\t")
    n0 = len(esp)
    if not a.todos_los_loci and "en_analisis" in esp.columns:
        esp = esp[esp["en_analisis"]].copy()
    esp["seq"] = esp["seq"].str.upper()
    fuera = esp[(esp["largo"] < a.largo_min) | (esp["largo"] > a.largo_max)]
    conN = esp[esp["frac_n"] > 0]
    esp = esp.drop(index=fuera.index.union(conN.index))
    log("=" * 78)
    log(f"Espaciadores: {n0:,} en la tabla; {len(esp):,} en la busqueda")
    log(f"  Descartados por largo fuera de {a.largo_min}-{a.largo_max} nt: {len(fuera):,}; "
        f"con bases ambiguas: {len(conN):,}")
    log(f"  Por herramienta: " + str(esp.groupby("herramienta").size().to_dict()))

    unicos = sorted(set(esp["seq"]))
    log(f"  Secuencias unicas a buscar: {len(unicos):,}")
    idx = {s: f"S{i:07d}" for i, s in enumerate(unicos, 1)}
    rng = random.Random(a.seed)   # misma clase que verificar_especificidad_barajado.py
    with open(out / "consultas.fasta", "w") as f1, open(out / "consultas_barajadas.fasta", "w") as f2:
        for s in unicos:
            f1.write(f">{idx[s]}\n{s}\n")
            f2.write(f">{idx[s]}\n{barajar_dinucleotidos(s, rng)}\n")

    # ---------------- base de datos ----------------
    db = a.db
    if not db:
        db = str(out / "uhvdb")
        if (not reutiliza and a.fasta_uhvdb
                and not Path(db + ".nin").exists() and not Path(db + ".nal").exists()):
            log("=" * 78)
            log(f"Construyendo la base de datos desde {a.fasta_uhvdb}")
            r = subprocess.run([a.makeblastdb, "-in", a.fasta_uhvdb, "-dbtype", "nucl",
                                "-out", db], capture_output=True, text=True)
            if r.returncode != 0:
                detener(f"makeblastdb fallo: {r.stderr.strip()[:400]}", out)
            log("  " + r.stdout.strip().replace("\n", " | ")[:400])

    # ---------------- busquedas ----------------
    log("=" * 78)
    log("Busqueda con blastn-short")
    hits = []
    for etiqueta, consulta in [("real", out / "consultas.fasta"),
                               ("barajado", out / "consultas_barajadas.fasta")]:
        salida = out / f"hits_{etiqueta}.tsv"
        if not salida.exists():
            correr_blast(consulta, db, salida, a, out)
        h = pd.read_csv(salida, sep="\t", names=CAMPOS)
        h["conjunto"] = etiqueta
        log(f"  {etiqueta}: {len(h):,} alineamientos en {h['qseqid'].nunique():,} espaciadores")
        hits.append(h)
    h = pd.concat(hits, ignore_index=True)
    h = clasificar(h, a)
    h.to_csv(out / "hits_crudos.tsv", sep="\t", index=False)

    # ---------------- aciertos por espaciador ----------------
    filas = []
    for (conjunto, q), g in h.groupby(["conjunto", "qseqid"]):
        for criterio in ["estricto", "permisivo"]:
            gg = g[g[criterio]]
            if not len(gg):
                continue
            mejor = gg.sort_values(["mismatch", "bitscore"], ascending=[True, False]).iloc[0]
            filas.append({"conjunto": conjunto, "consulta": q, "criterio": criterio,
                          "genomas": gg["sseqid"].nunique(), "mejor_genoma": mejor["sseqid"],
                          "desaciertos": int(mejor["mismatch"]), "identidad": float(mejor["pident"]),
                          "largo": int(mejor["length"]), "qlen": int(mejor["qlen"])})
    ac = pd.DataFrame(filas)
    inv = {v: k for k, v in idx.items()}
    if len(ac):
        ac["seq"] = ac["consulta"].map(inv)
    ac.to_csv(out / "aciertos_por_espaciador.tsv", sep="\t", index=False)

    # clusteres de especie alcanzados
    if a.metadatos and len(ac):
        m = pd.read_csv(a.metadatos, sep=None, engine="python")
        faltan = [c for c in [a.col_genoma, a.col_cluster] if c not in m.columns]
        if faltan:
            log(f"  AVISO: la tabla de metadatos no trae {faltan}; se omite el resumen por cluster. "
                f"Columnas: {list(m.columns)[:15]}")
        else:
            hh = h[h["estricto"] & (h["conjunto"] == "real")].merge(
                m, left_on="sseqid", right_on=a.col_genoma, how="left")
            log(f"  Clusteres de especie alcanzados (criterio estricto): "
                f"{hh[a.col_cluster].nunique():,}")
            if a.col_metodo_hospedero in m.columns:
                log("  Hospedero por metodo de asignacion: "
                    + str(hh.drop_duplicates(a.col_genoma)[a.col_metodo_hospedero]
                          .value_counts(dropna=False).to_dict()))
            hh.to_csv(out / "hits_con_metadatos.tsv", sep="\t", index=False)

    # ---------------- resumenes ----------------
    esp["consulta"] = esp["seq"].map(idx)
    resumenes = {}
    for criterio in ["estricto", "permisivo"]:
        for conjunto in ["real", "barajado"]:
            con = set(ac.loc[(ac["criterio"] == criterio) & (ac["conjunto"] == conjunto),
                             "consulta"]) if len(ac) else set()
            esp[f"{criterio}_{conjunto}"] = esp["consulta"].isin(con)

    def tasa(g):
        d = {"espaciadores": int(len(g)), "unicos": int(g["seq"].nunique())}
        for criterio in ["estricto", "permisivo"]:
            for conjunto in ["real", "barajado"]:
                c = f"{criterio}_{conjunto}"
                d[f"aciertos_{c}"] = int(g[c].sum())
                d[f"tasa_{c}"] = round(g[c].mean(), 4)
        return pd.Series(d)

    for nombre, clave in [("aciertos_por_herramienta.tsv", "herramienta"),
                          ("aciertos_por_muestra.tsv", "muestra")]:
        r = esp.groupby(clave).apply(tasa, include_groups=False).reset_index()
        for c in [x for x in r.columns if x.startswith(("espaciadores", "unicos", "aciertos_"))]:
            r[c] = r[c].astype(int)
        r.to_csv(out / nombre, sep="\t", index=False)
        resumenes[clave] = r
    rl = esp.groupby(["locus", "herramienta"]).apply(tasa, include_groups=False).reset_index()
    rl.to_csv(out / "aciertos_por_locus.tsv", sep="\t", index=False)

    # ---- comparacion dentro de cada locus: CRISPR-UNet vs cada comparadora ----
    comp = []
    for criterio in ["estricto", "permisivo"]:
        col = f"{criterio}_real"
        for locus, g in esp.groupby("locus"):
            if "crispr_unet" not in " ".join(sorted(set(g["herramienta"]))):
                continue
            unet = set(g.loc[g["herramienta"].str.startswith("crispr_unet") & g[col], "seq"])
            for h, gh in g.groupby("herramienta"):
                if h.startswith("crispr_unet"):
                    continue
                otra = set(gh.loc[gh[col], "seq"])
                comp.append({"criterio": criterio, "locus": locus, "herramienta": h,
                             "aciertos_unet": len(unet), "aciertos_herramienta": len(otra),
                             "compartidos": len(unet & otra),
                             "solo_unet": len(unet - otra),
                             "solo_herramienta": len(otra - unet),
                             "identicos": unet == otra})
    cmp_df = pd.DataFrame(comp)
    cmp_df.to_csv(out / "concordancia_aciertos.tsv", sep="\t", index=False)
    if len(cmp_df):
        res_cmp = (cmp_df.groupby(["criterio", "herramienta"])
                   .agg(loci=("locus", "nunique"),
                        loci_identicos=("identicos", "sum"),
                        protoespaciadores_solo_unet=("solo_unet", "sum"),
                        protoespaciadores_solo_herramienta=("solo_herramienta", "sum"))
                   .reset_index())
        res_cmp["prop_identicos"] = (res_cmp["loci_identicos"] / res_cmp["loci"]).round(4)
        res_cmp.to_csv(out / "concordancia_aciertos_resumen.tsv", sep="\t", index=False)

    log("=" * 78)
    log("Aciertos por herramienta (tasa real y del control barajado)")
    for linea in resumenes["herramienta"].to_string(index=False).splitlines():
        log("  " + linea)
    log("Aciertos por muestra")
    for linea in resumenes["muestra"].to_string(index=False).splitlines():
        log("  " + linea)
    if len(cmp_df):
        log("Aciertos compartidos con CRISPR-UNet dentro del mismo locus")
        for linea in res_cmp.to_string(index=False).splitlines():
            log("  " + linea)
    tot = tasa(esp)
    log("Total: " + str({k: (int(v) if float(v).is_integer() else v) for k, v in tot.to_dict().items()}))
    log(f"  Salidas en {out}")
    guardar_log(out)


if __name__ == "__main__":
    main()
