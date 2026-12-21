#!/usr/bin/env python3
"""
loci_consenso_metagenomica.py
Secciones 2.7 / 3.8 - loci consenso en contigs metagenomicos a partir de los
arreglos predichos por CRISPR-UNet (semilla 1 de la particion aleatoria) y las
cuatro herramientas comparadoras, y extraccion de los espaciadores de cada
herramienta dentro de cada locus.

Mismo procedimiento que loci_consenso_recientes.py (seccion 2.6/3.7), con tres
diferencias propias de los metagenomas:
  - la unidad es el contig de una muestra, no el replicon de un ensamblaje;
  - no hay anotacion cas todavia (se agrega despues, con otro script);
  - se extraen los espaciadores de TODOS los arreglos de cada locus, para poder
    comparar entre herramientas los espaciadores del mismo locus.

PROCEDIMIENTO
  1. Arreglos de las cinco herramientas con >= --min_drs DR (coordenadas
     1-based locales al contig).
  2. Loci consenso: enlace simple de intervalos que se traslapan (>= 1 nt) en
     el mismo contig de la misma muestra, de cualquier herramienta, de modo que
     las llamadas fragmentadas del mismo locus forman una unidad.
  3. Arreglo representativo: el de mas DR (empate: el de mayor intervalo y,
     despues, el primero por nombre de herramienta). DR y espaciadores del
     locus = los de ese arreglo (espaciadores = DR - 1).
  4. DR representativa: la secuencia de DR mas frecuente del arreglo
     representativo (empate: la primera en el arreglo), extraida del FASTA con
     las coordenadas de la herramienta.
  5. Identidad: maxima similitud de Levenshtein normalizada (rapidfuzz) de la
     DR representativa contra las DR de entrenamiento y validacion de la
     particion aleatoria, en ambas hebras; mismo calculo que
     particiones_y_homologia.py (identidad_maxima).
  6. Conjunto de analisis (criterio de Edna, 2026-12-15): loci predichos por
     CRISPR-UNet y confirmados por al menos otra herramienta.
  7. Espaciadores: en cada locus, de cada arreglo de cada herramienta, las
     secuencias entre DR consecutivas (ordenadas por coordenada).

ENTRADAS
  --extracted_dir  carpeta con {tool}_{drs,arrays}_metagenomica.tsv de
                   extraer_predicciones_metagenomica.py (ccf, crisprdetect,
                   crispridentify, pilercr)
  --unet_drs       pred/crispr_unet_s1_drs.tsv    (formato benchmark)
  --unet_arrays    pred/crispr_unet_s1_arrays.tsv
  --fasta_dir      carpeta con los 10 FASTA de contigs
  --repeats_csv    validated_clean/crispr_repeats_validated.csv
  --regiones       particiones/regiones_genero.tsv
  --ids_ref        particiones/aleatoria/train_ids.txt val_ids.txt

SALIDAS (--out_dir)
  loci_consenso_metagenomica.tsv       un renglon por locus consenso
  loci_consenso_arreglos_metagenomica.tsv  cada arreglo con su locus
  espaciadores_metagenomica.tsv        un renglon por espaciador
  arreglos_drs_por_coordenada.tsv      arreglos cuyas DR se asignaron por coordenada
  espaciadores_concordancia.tsv        espaciadores compartidos con CRISPR-UNet
                                       en cada locus, por herramienta
  espaciadores_<herramienta>.fasta     espaciadores del conjunto de analisis
  espaciadores_analisis.fasta          todos los anteriores juntos
  resumen_por_muestra.tsv              un renglon por muestra
  loci_consenso_metagenomica.log
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

HERRAMIENTAS = ["crispr_unet", "ccf", "crisprdetect", "crispridentify", "pilercr"]
COMPARADORAS = ["ccf", "crisprdetect", "crispridentify", "pilercr"]
BLOQUE = 200
FRACCION_DR = 0.5      # mismo criterio que la seccion 2.6 al asignar DR por coordenada
COMPLEMENTO = str.maketrans("ACGTNacgtn", "TGCANtgcan")
INTERVALOS = [("identidad = 1.00", 1.0, 1.01), ("0.90 a < 1.00", 0.90, 1.0),
              ("0.80 a < 0.90", 0.80, 0.90), ("< 0.80", 0.0, 0.80)]

FASTA_A_MUESTRA = {
    "S201_contigs_pe.fasta":          "s201",
    "Meta_Normal03_contigs_pe.fasta": "normal03",
    "Meta_Normal05_contigs_pe.fasta": "normal05",
    "17DM_contigs_pe.fasta":          "17dm",
    "4DM_contigs_pe.fasta":           "4dm",
    "Meta_Normal10_contigs_pe.fasta": "normal10",
    "Meta_Obese02_contigs_pe.fasta":  "obese02",
    "Meta_Obese10_contigs_pe.fasta":  "obese10",
    "S2817_contigs_pe.fasta":         "s2817",
    "S329_contigs_pe.fasta":          "s329",
}

registro = []


def log(msg=""):
    print(msg, flush=True)
    registro.append(msg)


def guardar_log(out):
    (out / "loci_consenso_metagenomica.log").write_text("\n".join(registro) + "\n")


def detener(msg, out):
    log(f"ERROR: {msg}")
    guardar_log(out)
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


def leer_fasta_filtrado(ruta, necesarios):
    """Devuelve {contig: secuencia} solo de los contigs en 'necesarios', y el
    numero total de contigs del archivo."""
    seqs, cab, partes, n = {}, None, [], 0

    def cerrar():
        if cab is not None and cab in necesarios:
            seqs[cab] = "".join(partes)

    with open(ruta) as fh:
        for linea in fh:
            if linea.startswith(">"):
                cerrar()
                cab, partes = linea[1:].split()[0], []
                n += 1
            elif linea.strip() and cab in necesarios:
                partes.append(linea.strip())
    cerrar()
    return seqs, n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ["extracted_dir", "unet_drs", "unet_arrays", "fasta_dir",
              "repeats_csv", "regiones", "out_dir"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--ids_ref", nargs="+", required=True)
    ap.add_argument("--min_drs", type=int, default=3)
    ap.add_argument("--sin_identidad", action="store_true",
                    help="omitir el calculo de identidad contra las DR de referencia")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- Arreglos y DR de cada herramienta ----------------
    log("=" * 78)
    log(f"Arreglos por herramienta (>= {a.min_drs} DR)")
    arrays, drs = [], []
    for h in HERRAMIENTAS:
        if h == "crispr_unet":
            d = pd.read_csv(a.unet_drs, sep="\t")
            r = pd.read_csv(a.unet_arrays, sep="\t")
            d["muestra"], r["muestra"] = pd.NA, pd.NA
        else:
            pd_ = Path(a.extracted_dir)
            fd, fa = pd_ / f"{h}_drs_metagenomica.tsv", pd_ / f"{h}_arrays_metagenomica.tsv"
            if not fd.exists() or not fa.exists():
                detener(f"faltan las salidas de {h} en {a.extracted_dir}", out)
            d = pd.read_csv(fd, sep="\t")
            r = pd.read_csv(fa, sep="\t")
        for df in (d, r):
            df["herramienta"] = h
            df["reg_id"] = df["reg_id"].astype(str)
            df["array_id"] = df["array_id"].astype(str)
        n0 = len(r)
        r = r[r["n_drs"] >= a.min_drs].copy()
        log(f"  {h:<15} arreglos {n0:>6} -> {len(r):>6} (>= {a.min_drs} DR)   DR {len(d):>7}")
        arrays.append(r)
        drs.append(d)
    arr = pd.concat(arrays, ignore_index=True)
    dr = pd.concat(drs, ignore_index=True)
    for c in ["arr_start", "arr_end", "n_drs"]:
        arr[c] = arr[c].astype(int)
    for c in ["dr_start", "dr_end"]:
        dr[c] = dr[c].astype(int)

    # ---------------- Muestra de cada contig (desde los FASTA) ----------------
    log("=" * 78)
    log("Contigs con arreglos y su muestra (verificado contra los FASTA)")
    necesarios = set(arr["reg_id"])
    secuencias, de_muestra, n_contigs = {}, {}, {}
    for fa_nombre, m in FASTA_A_MUESTRA.items():
        ruta = Path(a.fasta_dir) / fa_nombre
        if not ruta.exists():
            detener(f"no existe {ruta}", out)
        seqs, n = leer_fasta_filtrado(ruta, necesarios)
        n_contigs[m] = n
        for cid, s in seqs.items():
            if cid in de_muestra:
                detener(f"el contig {cid} aparece en {de_muestra[cid]} y en {m}", out)
            de_muestra[cid] = m
            secuencias[cid] = s.upper()
        log(f"  {m:<9} {n:>8,} contigs en el FASTA; con arreglos: {len(seqs):>4}")
    faltan = sorted(necesarios - set(de_muestra))
    if faltan:
        detener(f"{len(faltan)} contigs con arreglos no estan en ningun FASTA: {faltan[:5]}", out)

    # la columna 'muestra' de las herramientas debe coincidir con el FASTA
    tiene = arr["muestra"].notna()
    mala = arr[tiene & (arr["reg_id"].map(de_muestra) != arr["muestra"])]
    if len(mala):
        detener(f"{len(mala)} arreglos con 'muestra' distinta a la del FASTA "
                f"(ej. {mala.iloc[0]['reg_id']}: {mala.iloc[0]['muestra']})", out)
    log(f"  Verificacion: la columna 'muestra' de las 4 herramientas coincide con el FASTA "
        f"en los {int(tiene.sum())} arreglos que la traen: OK")
    arr["muestra"] = arr["reg_id"].map(de_muestra)
    dr["muestra"] = dr["reg_id"].map(de_muestra)

    # ---------------- DR de cada arreglo ----------------
    dr = dr.sort_values(["herramienta", "reg_id", "array_id", "dr_start"])
    por_arreglo = {k: g for k, g in dr.groupby(["herramienta", "reg_id", "array_id"], sort=False)}
    por_contig = {k: g for k, g in dr.groupby(["herramienta", "reg_id"], sort=False)}
    arr_por_contig = {k: sorted(zip(g["arr_start"], g["arr_end"]))
                      for k, g in arr.groupby(["herramienta", "reg_id"], sort=False)}
    coords, faltantes, por_coordenada, descuadre = [], 0, [], []
    for r in arr.itertuples():
        g = por_arreglo.get((r.herramienta, r.reg_id, r.array_id))
        if g is None:
            # PILER-CR numera los arreglos por separado en la seccion de detalle
            # y en la tabla SUMMARY BY SIMILARITY, que ademas los ordena por
            # grupo de similitud, asi que el array_id de una tabla no es el de
            # la otra. Cuando el identificador no existe en la tabla de DR se
            # asignan por coordenada dentro del mismo contig, con el criterio de
            # la seccion 2.6 (al menos la mitad de la DR dentro del arreglo).
            g = por_contig.get((r.herramienta, r.reg_id))
            if g is None:
                coords.append(None)
                faltantes += 1
                continue
            dentro = (g["dr_end"].clip(upper=r.arr_end) - g["dr_start"].clip(lower=r.arr_start) + 1).clip(lower=0)
            g = g[dentro >= FRACCION_DR * (g["dr_end"] - g["dr_start"] + 1)]
            # Una DR pertenece a un solo arreglo: si dos arreglos de la misma
            # herramienta se traslapan en el contig, cada DR se queda con aquel
            # con el que mas se traslapa (empate: el de inicio menor).
            if len(g):
                vecinos = arr_por_contig.get((r.herramienta, r.reg_id), [])
                if len(vecinos) > 1:
                    propias = []
                    for s0, e0 in zip(g["dr_start"], g["dr_end"]):
                        mejor, mejor_k = None, -1
                        for a0, b0 in vecinos:
                            k = min(e0, b0) - max(s0, a0) + 1
                            if k > mejor_k:
                                mejor, mejor_k = (a0, b0), k
                        propias.append(mejor == (r.arr_start, r.arr_end))
                    g = g[propias]
            if not len(g):
                coords.append(None)
                faltantes += 1
                continue
            por_coordenada.append((r.herramienta, r.reg_id, r.array_id, r.n_drs, len(g)))
        else:
            g = g[(g["dr_end"] >= r.arr_start) & (g["dr_start"] <= r.arr_end)]
        coords.append(list(zip(g["dr_start"], g["dr_end"])))
        if len(g) != r.n_drs:
            descuadre.append((r.herramienta, r.reg_id, r.array_id, r.n_drs, len(g)))
    arr["dr_coords"] = coords
    if por_coordenada:
        pc = pd.DataFrame(por_coordenada, columns=["herramienta", "reg_id", "array_id",
                                                   "n_drs", "drs_por_coordenada"])
        pc.to_csv(out / "arreglos_drs_por_coordenada.tsv", sep="\t", index=False)
        log(f"  {len(pc)} arreglos cuyo array_id no esta en la tabla de DR: sus DR se asignaron "
            f"por coordenada (arreglos_drs_por_coordenada.tsv); por herramienta: "
            + str(pc.groupby("herramienta").size().to_dict()))
        log(f"    de ellos, con el mismo numero de DR que la tabla de arreglos: "
            f"{int((pc['n_drs'] == pc['drs_por_coordenada']).sum())} de {len(pc)}")
    if faltantes:
        log(f"  AVISO: {faltantes} arreglos sin ninguna DR, ni por identificador ni por "
            f"coordenada; se excluyen")
        arr = arr[arr["dr_coords"].notna()].copy()
    if descuadre:
        d0 = pd.DataFrame(descuadre, columns=["herramienta", "reg_id", "array_id", "n_drs", "drs_halladas"])
        d0.to_csv(out / "arreglos_descuadre_drs.tsv", sep="\t", index=False)
        log(f"  AVISO: {len(d0)} arreglos con un numero de DR distinto al de la tabla de arreglos "
            f"(arreglos_descuadre_drs.tsv); por herramienta: "
            + str(d0.groupby("herramienta").size().to_dict()))
        log("    se usa el numero de DR realmente halladas en la tabla de DR")
    else:
        log("  Verificacion: DR halladas = n_drs de la tabla de arreglos en todos los arreglos: OK")
    arr["n_drs"] = arr["dr_coords"].map(len)
    arr = arr[arr["n_drs"] >= a.min_drs].copy()

    def seq_de(cid, x, y):
        return secuencias[cid][x - 1:y]

    # ---------------- Loci consenso ----------------
    arr = arr.sort_values(["muestra", "reg_id", "arr_start", "arr_end"]).reset_index(drop=True)
    locus, k, fin_act, clave_act = [], 0, -1, None
    for r in arr.itertuples():
        clave = (r.muestra, r.reg_id)
        if clave != clave_act or r.arr_start > fin_act:
            k += 1
            fin_act, clave_act = r.arr_end, clave
        else:
            fin_act = max(fin_act, r.arr_end)
        locus.append(f"M{k:05d}")
    arr["locus"] = locus

    filas, filas_esp = [], []
    for lid, g in arr.groupby("locus", sort=False):
        g = g.assign(largo=g["arr_end"] - g["arr_start"]).sort_values(
            ["n_drs", "largo", "herramienta"], ascending=[False, False, True])
        rep = g.iloc[0]
        cid = rep.reg_id
        drs_rep = [seq_de(cid, x, y) for x, y in rep.dr_coords]
        conteo = Counter(drs_rep)
        mx = max(conteo.values())
        dr_rep = next(s for s in drs_rep if conteo[s] == mx)
        herr = sorted(set(g["herramienta"]))
        ini, fin = int(g["arr_start"].min()), int(g["arr_end"].max())
        filas.append({
            "locus": lid, "muestra": rep.muestra, "contig": cid, "inicio": ini, "fin": fin,
            "largo_nt": fin - ini + 1,
            "herramientas": ";".join(herr), "n_herramientas": len(herr),
            "crispr_unet": "crispr_unet" in herr,
            "confirmado": ("crispr_unet" in herr) and len(herr) >= 2,
            "n_arreglos": len(g), "herramienta_representativa": rep.herramienta,
            "n_drs": int(rep.n_drs), "n_espaciadores": int(rep.n_drs) - 1,
            "dr_representativa": dr_rep, "largo_dr": len(dr_rep),
        })
        # espaciadores de cada arreglo del locus
        for r in g.itertuples():
            cs = sorted(r.dr_coords)
            for i, ((_, f1), (i2, _)) in enumerate(zip(cs, cs[1:]), start=1):
                s0, s1 = f1 + 1, i2 - 1
                if s1 < s0:
                    continue
                s = seq_de(r.reg_id, s0, s1)
                filas_esp.append({
                    "espaciador_id": f"{lid}_{r.herramienta}_{r.array_id}_{i:02d}",
                    "locus": lid, "muestra": r.muestra, "contig": r.reg_id,
                    "herramienta": r.herramienta, "array_id": r.array_id, "idx": i,
                    "inicio": s0, "fin": s1, "largo": len(s),
                    "frac_n": round(sum(c not in "ACGT" for c in s) / len(s), 4),
                    "seq": s,
                })
    lc = pd.DataFrame(filas)
    esp = pd.DataFrame(filas_esp)

    # ---------------- Identidad de la DR representativa ----------------
    if a.sin_identidad:
        lc["identidad_max"], lc["intervalo_identidad"] = np.nan, "no calculada"
    else:
        log("=" * 78)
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
        dref = pd.read_csv(a.repeats_csv, usecols=["assembly_id", "contig_id", "start", "end", "sequence"])
        dref["sequence"] = dref["sequence"].str.upper()
        dref = dref.merge(reg, on=["assembly_id", "contig_id"])
        dref = dref[(dref["start"] >= dref["region_start"]) & (dref["end"] <= dref["region_end"])]
        ref = set(dref["sequence"])
        log(f"  DR: {len(dref):,} (comparar con particiones_y_homologia.log: 530,487 + 58,317 = 588,804); "
            f"secuencias unicas: {len(ref):,}")
        ident = identidad_maxima(sorted(set(lc["dr_representativa"])), ref)
        lc["identidad_max"] = lc["dr_representativa"].map(ident).round(4)
        lc["intervalo_identidad"] = lc["identidad_max"].map(intervalo)

    lc.to_csv(out / "loci_consenso_metagenomica.tsv", sep="\t", index=False)
    arr.assign(dr_coords=arr["dr_coords"].map(len)).rename(
        columns={"dr_coords": "n_drs_halladas"}).to_csv(
        out / "loci_consenso_arreglos_metagenomica.tsv", sep="\t", index=False)

    # ---------------- Espaciadores del conjunto de analisis ----------------
    analisis = set(lc.loc[lc["confirmado"], "locus"])
    esp["en_analisis"] = esp["locus"].isin(analisis)
    esp.to_csv(out / "espaciadores_metagenomica.tsv", sep="\t", index=False)
    ea = esp[esp["en_analisis"]]
    with open(out / "espaciadores_analisis.fasta", "w") as todos:
        for h in HERRAMIENTAS:
            g = ea[ea["herramienta"] == h]
            with open(out / f"espaciadores_{h}.fasta", "w") as fh:
                for r in g.itertuples():
                    linea = (f">{r.espaciador_id} locus={r.locus} muestra={r.muestra} "
                             f"contig={r.contig} herramienta={h} coords={r.inicio}-{r.fin} "
                             f"largo={r.largo}\n{r.seq}\n")
                    fh.write(linea)
                    todos.write(linea)

    # ---------------- Resumen ----------------
    log("=" * 78)
    log(f"Loci consenso: {len(lc)} en {lc['contig'].nunique()} contigs de "
        f"{lc['muestra'].nunique()} muestras; arreglos agrupados: {len(arr)}")
    log(f"  Con CRISPR-UNet: {int(lc['crispr_unet'].sum())}   "
        f"conjunto de analisis (CRISPR-UNet + >= 1 comparadora): {int(lc['confirmado'].sum())}")
    log("  Loci por numero de herramientas: "
        + str(lc["n_herramientas"].value_counts().sort_index().to_dict()))
    for h in HERRAMIENTAS:
        con = lc["herramientas"].str.split(";").map(lambda x: h in x)
        solo = con & (lc["n_herramientas"] == 1)
        log(f"  {h:<15} loci {con.sum():>5}  ({con.mean():6.1%})  solo esta herramienta {solo.sum():>5}  "
            f"representativa en {int((lc['herramienta_representativa'] == h).sum()):>5}")
    if not a.sin_identidad:
        log("  Identidad de la DR representativa: "
            + str(lc["intervalo_identidad"].value_counts().to_dict()))
        log("  Identidad por conjunto (analisis / resto):")
        for linea in pd.crosstab(lc["confirmado"], lc["intervalo_identidad"]).to_string().splitlines():
            log("    " + linea)
    log("=" * 78)
    log(f"Espaciadores: {len(esp)} en total; {len(ea)} en el conjunto de analisis")
    if len(ea):
        log("  Por herramienta (conjunto de analisis): " + str(ea.groupby("herramienta").size().to_dict()))
        log(f"  Largo: mediana {ea['largo'].median():.0f} nt (min {ea['largo'].min()}, "
            f"max {ea['largo'].max()}); con N: {int((ea['frac_n'] > 0).sum())}")
        log("  Espaciadores unicos por herramienta: "
            + str(ea.groupby("herramienta")["seq"].nunique().to_dict()))
        comp = ea[ea["herramienta"].isin(COMPARADORAS)]
        su = set(ea.loc[ea["herramienta"] == "crispr_unet", "seq"])
        sc = set(comp["seq"])
        log(f"  Secuencias de espaciador: CRISPR-UNet {len(su)}, comparadoras {len(sc)}, "
            f"identicas en ambos {len(su & sc)} ({len(su & sc) / max(len(su), 1):.1%} de los de CRISPR-UNet)")

    # ---------------- Concordancia de espaciadores entre herramientas ----------------
    if len(ea):
        conj = {k: set(g["seq"]) for k, g in ea.groupby(["locus", "herramienta"])}
        filas_c = []
        for lid in sorted(analisis):
            su = conj.get((lid, "crispr_unet"), set())
            for h in COMPARADORAS:
                sh = conj.get((lid, h))
                if sh is None:
                    continue
                inter, union = su & sh, su | sh
                filas_c.append({
                    "locus": lid, "herramienta": h,
                    "n_crispr_unet": len(su), "n_herramienta": len(sh),
                    "identicos": len(inter), "solo_crispr_unet": len(su - sh),
                    "solo_herramienta": len(sh - su),
                    "jaccard": round(len(inter) / len(union), 4) if union else np.nan,
                    "identicos_todos": len(su) == len(sh) == len(inter),
                })
        conc = pd.DataFrame(filas_c)
        conc.to_csv(out / "espaciadores_concordancia.tsv", sep="\t", index=False)
        log("=" * 78)
        log("Concordancia de espaciadores con CRISPR-UNet dentro del mismo locus "
            f"({len(analisis)} loci del conjunto de analisis)")
        for h, g in conc.groupby("herramienta"):
            log(f"  {h:<15} loci comparables {len(g):>5}  identicos en todo el locus "
                f"{int(g['identicos_todos'].sum()):>5} ({g['identicos_todos'].mean():6.1%})  "
                f"Jaccard mediana {g['jaccard'].median():.4f}  "
                f"espaciadores identicos {int(g['identicos'].sum()):>6} de "
                f"{int(g['n_crispr_unet'].sum()):>6} de CRISPR-UNet")

    res = lc.groupby("muestra").agg(
        contigs_con_locus=("contig", "nunique"), loci=("locus", "size"),
        loci_crispr_unet=("crispr_unet", "sum"), loci_analisis=("confirmado", "sum"),
        drs_mediana=("n_drs", "median"), largo_dr_mediana=("largo_dr", "median")).reset_index()
    res["contigs_totales"] = res["muestra"].map(n_contigs)
    res["espaciadores_analisis"] = res["muestra"].map(
        ea.groupby("muestra").size()).fillna(0).astype(int)
    res = res[["muestra", "contigs_totales", "contigs_con_locus", "loci", "loci_crispr_unet",
               "loci_analisis", "espaciadores_analisis", "drs_mediana", "largo_dr_mediana"]]
    res.to_csv(out / "resumen_por_muestra.tsv", sep="\t", index=False)
    log("=" * 78)
    for linea in res.to_string(index=False).splitlines():
        log("  " + linea)
    log(f"  Salidas en {out}: loci_consenso_metagenomica.tsv, "
        f"loci_consenso_arreglos_metagenomica.tsv, espaciadores_metagenomica.tsv, "
        f"espaciadores_concordancia.tsv, espaciadores_<herramienta>.fasta, "
        f"espaciadores_analisis.fasta, resumen_por_muestra.tsv")
    guardar_log(out)


if __name__ == "__main__":
    main()
