#!/usr/bin/env python3
"""
loci_consenso_recientes.py
Seccion 2.6 / 3.7 - Fase 3, paso 3.5: loci consenso de los arreglos predichos
por CRISPR-UNet y las cuatro herramientas en los 20 genomas recientes.

PROCEDIMIENTO
  1. Arreglos de todas las herramientas (resumir_arreglos.py: >= 3 DR,
     coordenadas en la secuencia original, sin repetidos de los solapes).
  2. Loci consenso: enlace simple de intervalos que se traslapan (>= 1 nt) en
     el mismo replicon, de cualquier herramienta, de modo que las llamadas
     fragmentadas del mismo locus forman una unidad.
  3. Arreglo representativo: el de mas DR (empate: el de mayor intervalo y,
     despues, el primero por nombre de herramienta). DR y espaciadores del
     locus = los de ese arreglo (espaciadores = DR - 1).
  4. DR representativa: la secuencia de DR mas frecuente del arreglo
     representativo (empate: la primera en el arreglo), extraida del FASTA
     analizado con las coordenadas de la herramienta.
  5. Identidad: maxima similitud de Levenshtein normalizada (rapidfuzz) de la
     DR representativa contra las DR de entrenamiento y validacion de la
     particion aleatoria, en ambas hebras; mismo calculo que
     particiones_y_homologia.py (identidad_maxima).
  6. Adyacencia cas: numero de genes (Prodigal, Fase 2) entre el locus y el
     locus cas mas cercano del mismo replicon; cas-adyacente si <= 10.
     Los replicones se tratan como lineales. Tipos = los de todos los loci cas
     a <= 10 genes.
  7. Cada locus cas de la Fase 2 (genomas seleccionados): genes hasta el locus
     CRISPR consenso mas cercano (loci_cas_adyacencia.tsv).
  8. Nivel de evidencia de CCF (Evidence_Level de result.json, 1-4) de cada
     arreglo de CCF; el del locus es el maximo entre sus arreglos de CCF.

ENTRADAS
  --arreglos      resumen/arreglos.tsv            (resumir_arreglos.py)
  --por_genoma    resumen/arreglos_por_genoma.tsv
  --dir_pred      pred/ con <corrida>_drs.tsv
  --fasta         recientes.fasta                 (preparar_secuencias.py)
  --secuencias    secuencias_recientes.tsv
  --seleccion     fase2/seleccion_final.tsv
  --lista         lista_ordenada.tsv              (fecha de liberacion y GC)
  --fase2         carpeta fase2 (loci_cas.tsv y proteinas/genes_<acc>.tsv)
  --repeats_csv   validated_clean/crispr_repeats_validated.csv
  --regiones      particiones/regiones_genero.tsv (region_id y coordenadas)
  --ids_ref       particiones/aleatoria/train_ids.txt particiones/aleatoria/val_ids.txt
  --ccf_json      result_ok.json de cada parte de CCF (<out_dir de ccf>/trabajo/ccf_*/)

SALIDAS (--out_dir)
  loci_consenso.tsv          un renglon por locus consenso
  loci_consenso_arreglos.tsv cada arreglo con su locus consenso
  loci_cas_adyacencia.tsv    un renglon por locus cas de la Fase 2
  tabla_S6a.tsv              un renglon por genoma (Supplementary Table S6a)
  loci_consenso.log
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

VENTANA_CAS = 10
BLOQUE = 200
COMPLEMENTO = str.maketrans("ACGTN", "TGCAN")
INTERVALOS = [("identidad = 1.00", 1.0, 1.01), ("0.90 a < 1.00", 0.90, 1.0),
              ("0.80 a < 0.90", 0.80, 0.90), ("< 0.80", 0.0, 0.80)]
FRACCION_DR = 0.5      # mismo criterio que resumir_arreglos.py

registro = []


def log(msg=""):
    print(msg, flush=True)
    registro.append(msg)


def detener(msg, out):
    log(f"ERROR: {msg}")
    (out / "loci_consenso.log").write_text("\n".join(registro) + "\n")
    sys.exit(1)


def revcomp(s):
    return s.translate(COMPLEMENTO)[::-1]


def identidad_maxima(consultas, referencia):
    """Igual que particiones_y_homologia.py: identidad maxima, ambas hebras."""
    ref = list(referencia)
    choices = ref + [revcomp(s) for s in ref]
    choices_set = set(choices)
    resultado, pendientes = {}, []
    for q in consultas:
        if q in choices_set:
            resultado[q] = 1.0
        else:
            pendientes.append(q)
    for i in range(0, len(pendientes), BLOQUE):
        lote = pendientes[i:i + BLOQUE]
        m = process.cdist(lote, choices, scorer=Levenshtein.normalized_similarity,
                          dtype=np.float32, workers=-1, score_cutoff=0.5)
        for q, v in zip(lote, m.max(axis=1)):
            resultado[q] = float(v)
    return resultado


def intervalo(x):
    for nombre, lo, hi in INTERVALOS:
        if lo <= x < hi:
            return nombre
    return "sin DR"


def leer_fasta(ruta):
    seqs, cab, partes = {}, None, []
    for linea in open(ruta):
        linea = linea.rstrip()
        if linea.startswith(">"):
            if cab is not None:
                seqs[cab] = "".join(partes)
            cab, partes = linea[1:].split()[0], []
        elif linea:
            partes.append(linea)
    if cab is not None:
        seqs[cab] = "".join(partes)
    return seqs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ["arreglos", "por_genoma", "dir_pred", "fasta", "secuencias", "seleccion",
              "lista", "fase2", "repeats_csv", "regiones", "out_dir"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--ids_ref", nargs="+", required=True)
    ap.add_argument("--ccf_json", nargs="+", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- DR de referencia ----------------
    log("=" * 70)
    log("DR de referencia (entrenamiento + validacion, particion aleatoria)")
    ids = set()
    for f in a.ids_ref:
        s = {l.strip() for l in open(f) if l.strip()}
        log(f"  {f}: {len(s):,} regiones")
        ids |= s
    reg = pd.read_csv(a.regiones, sep="\t",
                      usecols=["region_id", "assembly_id", "contig_id", "region_start", "region_end"])
    reg = reg[reg["region_id"].isin(ids)]
    if len(reg) != len(ids):
        detener(f"{len(ids) - len(reg)} regiones de --ids_ref no estan en --regiones", out)
    drs = pd.read_csv(a.repeats_csv, usecols=["assembly_id", "contig_id", "start", "end", "sequence"])
    drs["sequence"] = drs["sequence"].str.upper()
    drs = drs.merge(reg, on=["assembly_id", "contig_id"])
    drs = drs[(drs["start"] >= drs["region_start"]) & (drs["end"] <= drs["region_end"])]
    ref = set(drs["sequence"])
    log(f"  DR: {len(drs):,} (comparar con train + val de particiones_y_homologia.log: "
        f"530,487 + 58,317 = 588,804); secuencias unicas: {len(ref):,}")

    # ---------------- Arreglos ----------------
    log("=" * 70)
    log("Arreglos por herramienta")
    arr = pd.read_csv(a.arreglos, sep="\t")
    sel = pd.read_csv(a.seleccion, sep="\t")
    sel["prefijo"] = sel["clase"].map({"cas+": "G1", "cas-": "G2"}) + "_" + sel["accession"]
    if set(arr["prefijo"]) - set(sel["prefijo"]):
        detener(f"prefijos fuera de la seleccion: {sorted(set(arr['prefijo']) - set(sel['prefijo']))[:5]}", out)
    arr["accession"] = arr["prefijo"].str.replace(r"^G\d+_", "", regex=True)
    log("  " + str(arr.groupby("corrida").size().to_dict()))

    # ---------------- DR de cada arreglo ----------------
    fasta = leer_fasta(a.fasta)
    drs_pred = {}
    for c in arr["corrida"].unique():
        d = pd.read_csv(Path(a.dir_pred) / f"{c}_drs.tsv", sep="\t")
        drs_pred[c] = {r: g for r, g in d.groupby("reg_id")} if len(d) else {}

    def drs_de(r):
        """DR del arreglo r (coordenadas del fragmento), mismo criterio que resumir_arreglos.py."""
        ini, fin = r.arr_start - r.inicio0, r.arr_end - r.inicio0
        dd = drs_pred[r.corrida].get(r.reg_id)
        if dd is None:
            return []
        dentro = (dd["dr_end"].clip(upper=fin) - dd["dr_start"].clip(lower=ini) + 1).clip(lower=0)
        dd = dd[dentro >= FRACCION_DR * (dd["dr_end"] - dd["dr_start"] + 1)].sort_values("dr_start")
        s = fasta[r.reg_id]
        return [s[x - 1:y].upper() for x, y in zip(dd["dr_start"], dd["dr_end"])]

    # nivel de evidencia de CCF
    import json
    filas_ev = []
    for f in a.ccf_json:
        for sq in json.load(open(f)).get("Sequences", []):
            for c in sq.get("Crisprs", []):
                if "Evidence_Level" not in c:
                    detener(f"{f}: arreglo sin Evidence_Level", out)
                filas_ev.append((str(sq["Id"]).strip(), int(c["Start"]), int(c["End"]), int(c["Evidence_Level"])))
    ev = pd.DataFrame(filas_ev, columns=["reg_id", "s0", "e0", "nivel_evidencia_ccf"]).drop_duplicates()
    if ev.duplicated(["reg_id", "s0", "e0"]).any():
        detener("CCF: mismo arreglo con dos niveles de evidencia", out)
    arr["s0"], arr["e0"] = arr["arr_start"] - arr["inicio0"], arr["arr_end"] - arr["inicio0"]
    arr = arr.merge(ev, on=["reg_id", "s0", "e0"], how="left").drop(columns=["s0", "e0"])
    sin = ((arr["herramienta"] == "ccf") & arr["nivel_evidencia_ccf"].isna()).sum()
    if sin:
        detener(f"{sin} arreglos de CCF sin nivel de evidencia en --ccf_json", out)
    log(f"  CCF: {len(ev)} arreglos en result.json; niveles de los {(arr['herramienta'] == 'ccf').sum()} "
        f"arreglos usados: " + str(arr.loc[arr['herramienta'] == 'ccf', 'nivel_evidencia_ccf']
                                   .astype(int).value_counts().sort_index().to_dict()))

    arr["drs_seq"] = [drs_de(r) for r in arr.itertuples()]
    malos = arr[arr["drs_seq"].map(len) != arr["n_drs"]]
    if len(malos):
        detener(f"{len(malos)} arreglos con un numero de DR distinto al de resumir_arreglos.py", out)
    log("  Verificacion: DR extraidas = n_drs de resumir_arreglos.py en todos los arreglos: OK")

    # ---------------- Loci consenso ----------------
    arr = arr.sort_values(["accession", "secuencia_original", "arr_start", "arr_end"]).reset_index(drop=True)
    locus, k, fin_act, clave_act = [], 0, -1, None
    for r in arr.itertuples():
        clave = (r.accession, r.secuencia_original)
        if clave != clave_act or r.arr_start > fin_act:
            k += 1
            fin_act, clave_act = r.arr_end, clave
        else:
            fin_act = max(fin_act, r.arr_end)
        locus.append(f"L{k:04d}")
    arr["locus"] = locus

    genes = {}
    loci_cas = pd.read_csv(Path(a.fase2) / "loci_cas.tsv", sep="\t")
    loci_cas = loci_cas[loci_cas["accession"].isin(set(sel["accession"]))].reset_index(drop=True)
    loci_cas["tipos_perfiles"] = loci_cas["tipos_perfiles"].fillna("")

    def genes_entre(gc, i1, f1, i2, f2):
        """Genes estrictamente entre dos intervalos; 0 si se traslapan."""
        if f1 >= i2 and i1 <= f2:
            return 0
        if f1 < i2:
            return int(((gc["inicio"] > f1) & (gc["fin"] < i2)).sum())
        return int(((gc["inicio"] > f2) & (gc["fin"] < i1)).sum())
    filas = []
    for lid, g in arr.groupby("locus", sort=False):
        g = g.assign(largo=g["arr_end"] - g["arr_start"]).sort_values(
            ["n_drs", "largo", "corrida"], ascending=[False, False, True])
        rep = g.iloc[0]
        conteo = Counter(rep.drs_seq)
        mx = max(conteo.values())
        dr_rep = next(s for s in rep.drs_seq if conteo[s] == mx)
        acc, contig = rep.accession, rep.secuencia_original
        ini, fin = int(g["arr_start"].min()), int(g["arr_end"].max())
        # adyacencia cas
        if acc not in genes:
            genes[acc] = pd.read_csv(Path(a.fase2) / "proteinas" / f"genes_{acc}.tsv", sep="\t")
        gc = genes[acc][genes[acc]["contig"] == contig]
        dist, tipos = None, set()
        for lc in loci_cas[(loci_cas["accession"] == acc) & (loci_cas["contig"] == contig)].itertuples():
            n = genes_entre(gc, ini, fin, lc.inicio_nt, lc.fin_nt)
            if dist is None or n < dist:
                dist = n
            if n <= VENTANA_CAS:
                tipos |= {t for t in lc.tipos_perfiles.split(",") if t} or {"sin tipo"}
        niveles = g.loc[g["herramienta"] == "ccf", "nivel_evidencia_ccf"]
        herr = sorted(set(g["herramienta"]))
        filas.append({
            "locus": lid, "accession": acc, "contig": contig, "inicio": ini, "fin": fin,
            "herramientas": ";".join(herr), "n_herramientas": len(herr),
            "crispr_unet": "crispr_unet" in herr, "n_arreglos": len(g),
            "herramienta_representativa": rep.herramienta, "n_drs": int(rep.n_drs),
            "n_espaciadores": int(rep.n_drs) - 1, "dr_representativa": dr_rep, "largo_dr": len(dr_rep),
            "genes_a_locus_cas": dist, "cas_adyacente": dist is not None and dist <= VENTANA_CAS,
            "tipos_locus_cas": ",".join(sorted(tipos)),
            "nivel_evidencia_ccf": int(niveles.max()) if len(niveles) else None,
        })
    lc = pd.DataFrame(filas)
    ident = identidad_maxima(sorted(set(lc["dr_representativa"])), ref)
    lc["identidad_max"] = lc["dr_representativa"].map(ident).round(4)
    lc["intervalo_identidad"] = lc["identidad_max"].map(intervalo)
    info = sel.set_index("accession")
    lc.insert(2, "organismo", lc["accession"].map(info["organismo"]))
    lc.insert(3, "filo", lc["accession"].map(info["filo"]))
    lc.insert(4, "clase_genoma", lc["accession"].map(info["clase"]))
    lc.to_csv(out / "loci_consenso.tsv", sep="\t", index=False)
    arr.drop(columns=["drs_seq"]).to_csv(out / "loci_consenso_arreglos.tsv", sep="\t", index=False)

    # adyacencia desde cada locus cas
    fc = []
    for c in loci_cas.itertuples():
        gc = genes[c.accession] if c.accession in genes else pd.read_csv(
            Path(a.fase2) / "proteinas" / f"genes_{c.accession}.tsv", sep="\t")
        gc = gc[gc["contig"] == c.contig]
        cand = lc[(lc["accession"] == c.accession) & (lc["contig"] == c.contig)]
        d = [(genes_entre(gc, c.inicio_nt, c.fin_nt, x.inicio, x.fin), x.locus) for x in cand.itertuples()]
        n, loc = min(d) if d else (None, "")
        fc.append({"accession": c.accession, "contig": c.contig, "inicio_nt": c.inicio_nt, "fin_nt": c.fin_nt,
                   "familias": c.familias, "tipos_perfiles": c.tipos_perfiles,
                   "genes_a_locus_crispr": n, "locus_crispr_mas_cercano": loc,
                   "con_arreglo_adyacente": n is not None and n <= VENTANA_CAS})
    fc = pd.DataFrame(fc)
    fc.to_csv(out / "loci_cas_adyacencia.tsv", sep="\t", index=False)

    # ---------------- Resumen ----------------
    log("=" * 70)
    log(f"Loci consenso: {len(lc)} en {lc['accession'].nunique()} genomas "
        f"({(lc['clase_genoma'] == 'cas+').sum()} en cas+, {(lc['clase_genoma'] == 'cas-').sum()} en cas-)")
    log(f"  cas-adyacentes: {lc['cas_adyacente'].sum()}   huerfanos: {(~lc['cas_adyacente']).sum()}")
    log("  Loci por numero de herramientas: "
        + str(lc["n_herramientas"].value_counts().sort_index().to_dict()))
    for h in ["crispr_unet", "ccf", "crisprdetect", "crispridentify", "pilercr"]:
        con = lc["herramientas"].str.split(";").map(lambda x: h in x)
        solo = con & (lc["n_herramientas"] == 1)
        log(f"  {h:<15} loci {con.sum():>4}  ({con.mean():6.1%})  solo esta herramienta {solo.sum():>3}  "
            f"cas-adyacentes {(con & lc['cas_adyacente']).sum():>3}")
    log("  Identidad de la DR representativa: "
        + str(lc["intervalo_identidad"].value_counts().to_dict()))
    log(f"  Loci cas (Fase 2, genomas seleccionados): {len(fc)}; con locus CRISPR a <= {VENTANA_CAS} genes: "
        f"{fc['con_arreglo_adyacente'].sum()}; sin: {(~fc['con_arreglo_adyacente']).sum()}")
    log("    sin arreglo adyacente por tipo: "
        + str(fc.loc[~fc["con_arreglo_adyacente"], "tipos_perfiles"].replace("", "sin tipo").value_counts().to_dict()))
    log("=" * 70)
    log("Loci por soporte (1 herramienta / >= 2 herramientas)")
    lc["soporte"] = np.where(lc["n_herramientas"] >= 2, ">=2", "1")
    for k, g in lc.groupby("soporte"):
        log(f"  {k:>3}: {len(g):>3} loci | cas+ {(g['clase_genoma'] == 'cas+').sum():>3}, "
            f"cas- {(g['clase_genoma'] == 'cas-').sum():>3} | cas-adyacentes {g['cas_adyacente'].sum():>3} | "
            f"con CRISPR-UNet {g['crispr_unet'].sum():>3} | DR por locus mediana {g['n_drs'].median():.0f} "
            f"(min {g['n_drs'].min()}, max {g['n_drs'].max()}) | largo DR mediana {g['largo_dr'].median():.0f} "
            f"({g['largo_dr'].min()}-{g['largo_dr'].max()}) | identidad mediana {g['identidad_max'].median():.4f}")
    for h in ["ccf", "crispr_unet", "crispridentify", "pilercr", "crisprdetect"]:
        g = lc[lc["herramientas"] == h]
        if len(g):
            log(f"  solo {h}: {len(g)} loci | cas- {(g['clase_genoma'] == 'cas-').sum()} | DR mediana "
                f"{g['n_drs'].median():.0f} ({g['n_drs'].min()}-{g['n_drs'].max()}) | largo DR "
                f"{g['largo_dr'].min()}-{g['largo_dr'].max()} | identidad max {g['identidad_max'].max():.4f}")
    log("  Nivel de evidencia de CCF por soporte del locus:")
    t_ev = pd.crosstab(lc["soporte"], lc["nivel_evidencia_ccf"].fillna(0).astype(int).replace(0, "sin CCF"))
    for linea in t_ev.to_string().splitlines():
        log("    " + linea)
    log("  Identidad de la DR representativa por soporte:")
    for linea in pd.crosstab(lc["soporte"], lc["intervalo_identidad"]).to_string().splitlines():
        log("    " + linea)
    lc.drop(columns=["soporte"]).to_csv(out / "loci_consenso.tsv", sep="\t", index=False)

    # ---------------- Tabla S6a ----------------
    lista = pd.read_csv(a.lista, sep="\t").set_index("accession")
    pg = pd.read_csv(a.por_genoma, sep="\t")
    pg["accession"] = pg["prefijo"].str.replace(r"^G\d+_", "", regex=True)
    piv = pg.pivot_table(index="accession", columns="corrida", values="arreglos", aggfunc="sum")
    piv.columns = [f"arreglos_{c}" for c in piv.columns]
    t = sel[["orden", "accession", "organismo", "filo", "clase", "n_loci_cas", "longitud_bp", "n_secuencias"]].copy()
    t["fecha_liberacion"] = t["accession"].map(lista["fecha_liberacion"])
    t["gc_pct"] = t["accession"].map(lista["gc_pct"])
    t = t.join(piv, on="accession")
    t[piv.columns] = t[piv.columns].fillna(0).astype(int)
    t["loci_consenso"] = t["accession"].map(lc.groupby("accession").size()).fillna(0).astype(int)
    t["loci_consenso_cas_adyacentes"] = t["accession"].map(
        lc[lc["cas_adyacente"]].groupby("accession").size()).fillna(0).astype(int)
    t.sort_values("orden").to_csv(out / "tabla_S6a.tsv", sep="\t", index=False)
    log(f"  Salidas: loci_consenso.tsv, loci_consenso_arreglos.tsv, loci_cas_adyacencia.tsv, tabla_S6a.tsv ({len(t)} genomas)")
    (out / "loci_consenso.log").write_text("\n".join(registro) + "\n")


if __name__ == "__main__":
    main()
