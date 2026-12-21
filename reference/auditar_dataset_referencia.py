#!/usr/bin/env python3
"""
Auditoria del dataset de referencia de CRISPR-UNet (respuesta al arbitraje).

No modifica ningun archivo del pipeline: solo lee y genera tablas.

Bloques:
  1. Replica de Makarova et al. (2025): cuantos de sus arreglos recupera
     CRISPRCasFinder (CCF), con que diferencia de limites y con que
     correspondencia (1:1, dividido, fusionado, no recuperado).
  2. Los arreglos de CCF sin solapamiento con Makarova (rechazados):
     nivel de evidencia, numero de DR, distancia al arreglo de Makarova mas
     cercano, posicion (flanco 5'/3' o entre arreglos), similitud de su DR
     consenso con el arreglo validado vecino y conjunto (train/test).
  3. Espaciadores fuera del intervalo 20-120 pb usado en el agrupamiento.
  4. Longitud de DR por subtipo (subtipo asignado por el arreglo de
     Makarova que solapa, no por contig).
  5. Verificacion de mascaras: posiciones etiquetadas como DR frente a la
     suma esperada de longitudes de DR validadas.

Entradas:
  --makarova    crispr_arrays_extracted.csv
  --regions     intermediate_outs/regions_to_extract.csv
  --ccf-json    result_fixed.json (salida de CCF reparada)
  --train-seqs  validated_train_test/train_sequences.fasta
  --test-seqs   validated_train_test/test_sequences.fasta
  --train-masks validated_train_test/train_masks.fasta   (bloque 5)
  --test-masks  validated_train_test/test_masks.fasta    (bloque 5)
  --output-dir  directorio de salida

Autor: Edna Cruz
Fecha: 2026-10-11
"""

import argparse
import json
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

SPACER_MIN = 20
SPACER_MAX = 120
COMPLEMENTO = str.maketrans("ACGTNacgtn", "TGCANtgcan")


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def solapamiento(s1, e1, s2, e2):
    """Solapamiento en pb entre intervalos 1-based inclusivos."""
    return max(0, min(e1, e2) - max(s1, s2) + 1)


def revcomp(seq):
    return seq.translate(COMPLEMENTO)[::-1]


def similitud_dr(a, b):
    """Similitud maxima entre dos DR considerando ambas hebras (0-1)."""
    if not a or not b:
        return np.nan
    a, b = a.upper(), b.upper()
    return max(SequenceMatcher(None, a, b).ratio(),
               SequenceMatcher(None, a, revcomp(b)).ratio())


def leer_ids_fasta(ruta):
    """Devuelve el region_id (primer campo del encabezado) de cada registro."""
    ids = []
    with open(ruta) as fh:
        for linea in fh:
            if linea.startswith(">"):
                ids.append(linea[1:].split("|")[0].strip())
    return ids


def contar_unos_mascaras(ruta):
    total_unos, total_pos = 0, 0
    with open(ruta) as fh:
        for linea in fh:
            if not linea.startswith(">"):
                linea = linea.strip()
                total_unos += linea.count("1")
                total_pos += len(linea)
    return total_unos, total_pos


# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------

def cargar_arreglos_ccf(ruta_json, regiones):
    """Convierte cada arreglo de CCF a coordenadas absolutas del contig."""
    with open(ruta_json) as fh:
        datos = json.load(fh)

    region_info = regiones.set_index("region_id")
    filas, drs, espaciadores = [], [], []
    secuencias = datos["Sequences"]
    ids_en_json = set()
    sin_region = 0

    for seq in secuencias:
        region_id = seq["Id"]
        ids_en_json.add(region_id)
        if region_id not in region_info.index:
            sin_region += 1
            continue
        r = region_info.loc[region_id]
        desplaz = int(r["region_start"]) - 1
        for c in seq.get("Crisprs", []):
            arr_name = c["Name"]
            dr_largos = []
            sp_largos = []
            for reg in c.get("Regions", []):
                tipo = reg.get("Type", "")
                if tipo == "DR":
                    dr_largos.append(len(reg.get("Sequence", "")))
                    drs.append({
                        "ccf_name": arr_name,
                        "region_id": region_id,
                        "start": int(reg["Start"]) + desplaz,
                        "end": int(reg["End"]) + desplaz,
                        "largo": len(reg.get("Sequence", "")),
                    })
                elif tipo == "Spacer":
                    sp_largos.append(len(reg.get("Sequence", "")))
                    espaciadores.append({
                        "ccf_name": arr_name,
                        "largo": len(reg.get("Sequence", "")),
                    })
            filas.append({
                "ccf_name": arr_name,
                "region_id": region_id,
                "assembly_id": r["assembly_id"],
                "contig_id": r["contig_id"],
                "start": int(c["Start"]) + desplaz,
                "end": int(c["End"]) + desplaz,
                "dr_consensus": c.get("DR_Consensus", ""),
                "dr_length": c.get("DR_Length", np.nan),
                "n_dr": len(dr_largos),
                "n_spacers": len(sp_largos),
                "evidence_level": c.get("Evidence_Level", np.nan),
                "dr_min": min(dr_largos) if dr_largos else np.nan,
                "dr_max": max(dr_largos) if dr_largos else np.nan,
                "sp_min": min(sp_largos) if sp_largos else np.nan,
                "sp_max": max(sp_largos) if sp_largos else np.nan,
            })

    return (pd.DataFrame(filas), pd.DataFrame(drs), pd.DataFrame(espaciadores),
            len(secuencias), ids_en_json, sin_region)


# ---------------------------------------------------------------------------
# Bloque 1: replica de Makarova
# ---------------------------------------------------------------------------

def mapear_makarova_ccf(mak, ccf):
    """Relaciones de solapamiento >=1 pb en el mismo ensamblaje y contig."""
    ccf_por_contig = defaultdict(list)
    for i, r in ccf.iterrows():
        ccf_por_contig[(r["assembly_id"], r["contig_id"])].append(i)

    mak_a_ccf = defaultdict(list)
    ccf_a_mak = defaultdict(list)
    for j, m in mak.iterrows():
        for i in ccf_por_contig.get((m["assembly_id"], m["contig_id"]), []):
            c = ccf.loc[i]
            if solapamiento(m["start"], m["end"], c["start"], c["end"]) >= 1:
                mak_a_ccf[j].append(i)
                ccf_a_mak[i].append(j)
    return mak_a_ccf, ccf_a_mak


def bloque_replica(mak, ccf, mak_a_ccf, ccf_a_mak, regiones, ids_en_json):
    # Contigs cuya region se descargo y entro a CCF
    contigs_descargados = set(
        regiones[regiones["region_id"].isin(ids_en_json)]
        .apply(lambda r: (r["assembly_id"], r["contig_id"]), axis=1)
    )
    filas = []
    for j, m in mak.iterrows():
        lista = mak_a_ccf.get(j, [])
        if not lista:
            if (m["assembly_id"], m["contig_id"]) in contigs_descargados:
                cat = "no_recuperado"
            else:
                cat = "region_no_descargada"
            filas.append({"idx_mak": j, "categoria": cat, "n_ccf": 0})
            continue
        if len(lista) >= 2:
            cat = "dividido"
        elif len(ccf_a_mak[lista[0]]) >= 2:
            cat = "fusionado"
        else:
            cat = "1:1"
        # Mejor coincidencia: mayor solapamiento
        mejor = max(lista, key=lambda i: solapamiento(
            m["start"], m["end"], ccf.loc[i, "start"], ccf.loc[i, "end"]))
        c = ccf.loc[mejor]
        ov = solapamiento(m["start"], m["end"], c["start"], c["end"])
        largo_m = m["end"] - m["start"] + 1
        largo_c = c["end"] - c["start"] + 1
        filas.append({
            "idx_mak": j, "categoria": cat, "n_ccf": len(lista),
            "ccf_name": c["ccf_name"],
            "delta_start": int(c["start"] - m["start"]),
            "delta_end": int(c["end"] - m["end"]),
            "solap_reciproco": ov / max(largo_m, largo_c),
            "n_dr_makarova_est": m["estimated_num_repeats"],
            "n_dr_ccf": c["n_dr"],
            "evidence_level": c["evidence_level"],
        })
    res = pd.DataFrame(filas)
    res = mak[["assembly_id", "contig_id", "start", "end", "system_subtype",
               "source_file"]].join(res.set_index("idx_mak"))
    return res


# ---------------------------------------------------------------------------
# Bloque 2: arreglos rechazados
# ---------------------------------------------------------------------------

def bloque_rechazados(ccf, mak, regiones, ccf_a_mak, conjunto_region):
    mak_por_contig = defaultdict(list)
    for _, m in mak.iterrows():
        mak_por_contig[(m["assembly_id"], m["contig_id"])].append(
            (m["start"], m["end"]))
    region_info = regiones.set_index("region_id")
    validados = ccf[ccf.index.isin(ccf_a_mak.keys())]
    val_por_region = defaultdict(list)
    for _, v in validados.iterrows():
        val_por_region[v["region_id"]].append(v)

    filas = []
    for i, c in ccf[~ccf.index.isin(ccf_a_mak.keys())].iterrows():
        mk = mak_por_contig.get((c["assembly_id"], c["contig_id"]), [])
        if mk:
            dist = min(max(s - c["end"], c["start"] - e) for s, e in mk)
        else:
            dist = np.nan
        r = region_info.loc[c["region_id"]]
        if c["end"] < r["cluster_start"]:
            pos = "flanco_5p"
        elif c["start"] > r["cluster_end"]:
            pos = "flanco_3p"
        else:
            pos = "entre_arreglos"
        # DR consenso frente al arreglo validado mas cercano en la misma region
        vecinos = val_por_region.get(c["region_id"], [])
        if vecinos:
            vec = min(vecinos, key=lambda v: max(v["start"] - c["end"],
                                                 c["start"] - v["end"]))
            sim = similitud_dr(c["dr_consensus"], vec["dr_consensus"])
            dist_vec = max(vec["start"] - c["end"], c["start"] - vec["end"])
        else:
            sim, dist_vec = np.nan, np.nan
        filas.append({
            "ccf_name": c["ccf_name"], "region_id": c["region_id"],
            "conjunto": conjunto_region.get(c["region_id"], "fuera_dataset"),
            "assembly_id": c["assembly_id"], "contig_id": c["contig_id"],
            "start": c["start"], "end": c["end"],
            "n_dr": c["n_dr"], "dr_length": c["dr_length"],
            "evidence_level": c["evidence_level"],
            "posicion": pos, "dist_makarova_pb": dist,
            "dist_validado_vecino_pb": dist_vec,
            "similitud_dr_vecino": sim,
            "dr_consensus": c["dr_consensus"],
        })
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--makarova", required=True)
    ap.add_argument("--regions", required=True)
    ap.add_argument("--ccf-json", required=True)
    ap.add_argument("--train-seqs", required=True)
    ap.add_argument("--test-seqs", required=True)
    ap.add_argument("--train-masks")
    ap.add_argument("--test-masks")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    resumen = []

    def log(txt=""):
        print(txt)
        resumen.append(txt)

    mak = pd.read_csv(args.makarova)
    regiones = pd.read_csv(args.regions)
    ccf, drs, esp, n_seq_json, ids_en_json, sin_region = cargar_arreglos_ccf(
        args.ccf_json, regiones)

    conjunto_region = {}
    for rid in leer_ids_fasta(args.train_seqs):
        conjunto_region[rid] = "train"
    for rid in leer_ids_fasta(args.test_seqs):
        conjunto_region[rid] = "test"

    log("=" * 70)
    log("AUDITORIA DEL DATASET DE REFERENCIA")
    log("=" * 70)
    log(f"Arreglos de Makarova:              {len(mak):,}")
    log(f"Regiones planificadas:             {len(regiones):,}")
    log(f"Secuencias en el JSON de CCF:      {n_seq_json:,}")
    log(f"Secuencias del JSON sin region:    {sin_region:,}")
    log(f"Arreglos detectados por CCF:       {len(ccf):,}")
    log(f"Regiones train / test:             "
        f"{sum(v == 'train' for v in conjunto_region.values()):,} / "
        f"{sum(v == 'test' for v in conjunto_region.values()):,}")

    # ---------------- Bloque 1 ----------------
    mak_a_ccf, ccf_a_mak = mapear_makarova_ccf(mak, ccf)
    n_val = len(ccf_a_mak)
    log("\n--- 1. REPLICA DE MAKAROVA ---")
    log(f"Arreglos CCF que solapan Makarova (validados): {n_val:,}  "
        f"(esperado 37,295)")
    log(f"Arreglos CCF sin solapamiento (rechazados):    {len(ccf) - n_val:,}  "
        f"(esperado 211)")

    rep = bloque_replica(mak, ccf, mak_a_ccf, ccf_a_mak, regiones, ids_en_json)
    rep.to_csv(out / "replica_makarova_por_arreglo.tsv", sep="\t", index=False)
    cats = rep["categoria"].value_counts()
    for cat in ["1:1", "dividido", "fusionado", "no_recuperado",
                "region_no_descargada"]:
        n = int(cats.get(cat, 0))
        log(f"  {cat:<22}{n:>8,}  ({100 * n / len(mak):.2f} %)")
    recup = rep["n_ccf"] > 0
    log(f"  Recuperados (>=1 pb):  {recup.sum():,} de {len(mak):,} "
        f"({100 * recup.mean():.2f} %)")

    uno = rep[rep["categoria"] == "1:1"]
    if len(uno):
        exacto = ((uno["delta_start"] == 0) & (uno["delta_end"] == 0)).mean()
        dmax = uno[["delta_start", "delta_end"]].abs().max(axis=1)
        log(f"  Entre los 1:1 ({len(uno):,}):")
        log(f"    limites identicos:          {100 * exacto:.2f} %")
        for k in [1, 5, 10, 50]:
            log(f"    |delta| <= {k:<3} pb:            {100 * (dmax <= k).mean():.2f} %")
        log(f"    solap. reciproco mediano:   {uno['solap_reciproco'].median():.4f}")
        log(f"    solap. reciproco >= 0.5:    {100 * (uno['solap_reciproco'] >= 0.5).mean():.2f} %")
        coinc_dr = (uno["n_dr_makarova_est"] == uno["n_dr_ccf"]).mean()
        log(f"    mismo numero de DR:         {100 * coinc_dr:.2f} %")

    # ---------------- Nivel de evidencia ----------------
    ccf["validado"] = ccf.index.isin(ccf_a_mak.keys())
    ev = (ccf.groupby(["validado", "evidence_level"]).size()
          .unstack(0, fill_value=0)
          .rename(columns={True: "validados", False: "rechazados"}))
    ev.to_csv(out / "nivel_evidencia.tsv", sep="\t")
    log("\nNivel de evidencia de CCF (validados / rechazados):")
    for lvl, r in ev.iterrows():
        log(f"  nivel {lvl}: {int(r.get('validados', 0)):>8,} / "
            f"{int(r.get('rechazados', 0)):>5,}")

    # ---------------- Bloque 2 ----------------
    rech = bloque_rechazados(ccf, mak, regiones, ccf_a_mak, conjunto_region)
    rech.to_csv(out / "arreglos_rechazados.tsv", sep="\t", index=False)
    log("\n--- 2. ARREGLOS RECHAZADOS ---")
    log(f"Total: {len(rech):,}")
    if len(rech):
        log("Por conjunto:  " + ", ".join(
            f"{k}={v}" for k, v in rech["conjunto"].value_counts().items()))
        log("Por posicion:  " + ", ".join(
            f"{k}={v}" for k, v in rech["posicion"].value_counts().items()))
        log("Numero de DR:  " + ", ".join(
            f"{k}={v}" for k, v in rech["n_dr"].value_counts().sort_index().items()))
        log(f"Distancia mediana a un arreglo de Makarova: "
            f"{rech['dist_makarova_pb'].median():,.0f} pb")
        sim = rech["similitud_dr_vecino"].dropna()
        log(f"Con arreglo validado vecino en la region: {len(sim):,}")
        log(f"  DR consenso con similitud >= 0.9 al vecino: {(sim >= 0.9).sum():,}")
        log(f"  DR consenso identica (o rev. comp.):        {(sim == 1.0).sum():,}")
        drs_rech = drs[drs["ccf_name"].isin(set(rech["ccf_name"]))].copy()
        drs_rech["conjunto"] = drs_rech["region_id"].map(conjunto_region)
        pos_test = drs_rech.loc[drs_rech["conjunto"] == "test", "largo"].sum()
        log(f"Posiciones DR de rechazados en regiones test (a enmascarar): "
            f"{int(pos_test):,}")

    # ---------------- Bloque 3 ----------------
    log("\n--- 3. ESPACIADORES FUERA DE 20-120 pb (arreglos validados) ---")
    esp_val = esp[esp["ccf_name"].isin(set(ccf.loc[ccf["validado"], "ccf_name"]))]
    n_corto = int((esp_val["largo"] < SPACER_MIN).sum())
    n_largo = int((esp_val["largo"] > SPACER_MAX).sum())
    log(f"Espaciadores validados: {len(esp_val):,}")
    log(f"  < {SPACER_MIN} pb:  {n_corto:,} ({100 * n_corto / len(esp_val):.3f} %)")
    log(f"  > {SPACER_MAX} pb: {n_largo:,} ({100 * n_largo / len(esp_val):.3f} %)")
    val = ccf[ccf["validado"]].copy()
    afect = val[(val["sp_min"] < SPACER_MIN) | (val["sp_max"] > SPACER_MAX)]
    log(f"Arreglos validados con >=1 espaciador fuera del intervalo: "
        f"{len(afect):,} ({100 * len(afect) / len(val):.2f} %)")

    # Subtipo por arreglo: el del arreglo de Makarova con mayor solapamiento
    sub = {}
    for i, lst in ccf_a_mak.items():
        c = ccf.loc[i]
        j = max(lst, key=lambda j: solapamiento(
            c["start"], c["end"], mak.loc[j, "start"], mak.loc[j, "end"]))
        sub[i] = mak.loc[j, "system_subtype"]
    val["subtipo"] = val.index.map(sub)
    afect = val.loc[afect.index]
    (afect.groupby("subtipo").size().sort_values(ascending=False)
     .to_csv(out / "espaciadores_fuera_intervalo_por_subtipo.tsv", sep="\t",
             header=["n_arreglos"]))

    # ---------------- Bloque 4 ----------------
    tabla = val.groupby("subtipo").agg(
        n_arreglos=("ccf_name", "size"),
        dr_mediana=("dr_length", "median"),
        dr_min=("dr_min", "min"),
        dr_max=("dr_max", "max"),
        frac_dr_20_22=("dr_length", lambda x: ((x >= 20) & (x <= 22)).mean()),
    ).sort_values("n_arreglos", ascending=False)
    tabla.to_csv(out / "longitud_dr_por_subtipo.tsv", sep="\t")
    log("\n--- 4. LONGITUD DE DR POR SUBTIPO ---")
    log("Ver longitud_dr_por_subtipo.tsv (frac_dr_20_22 = arreglos con DR "
        "consenso de 20-22 nt, cerca del umbral -minDR 20)")

    # ---------------- Bloque 5 ----------------
    if args.train_masks and args.test_masks:
        log("\n--- 5. VERIFICACION DE MASCARAS ---")
        drs_val = drs[drs["ccf_name"].isin(set(val["ccf_name"]))]
        drs_val = drs_val[drs_val["region_id"].isin(conjunto_region.keys())]
        esperado = int((drs_val["end"] - drs_val["start"] + 1).sum())
        unos_tr, pos_tr = contar_unos_mascaras(args.train_masks)
        unos_te, pos_te = contar_unos_mascaras(args.test_masks)
        observado = unos_tr + unos_te
        log(f"DR validadas en regiones del dataset: {len(drs_val):,}")
        log(f"Posiciones DR esperadas (inclusivas): {esperado:,}")
        log(f"Posiciones '1' en mascaras:           {observado:,}")
        log(f"Diferencia (esperado - observado):    {esperado - observado:,}")
        log(f"Posiciones totales en mascaras:       {pos_tr + pos_te:,}")
        log("Si la diferencia es ~igual al numero de DR, cada DR quedo 1 nt corta.")
        drs_rech_ds = drs[drs["ccf_name"].isin(set(rech["ccf_name"]))
                          & drs["region_id"].isin(conjunto_region.keys())]
        log(f"(Si se hubieran incluido los rechazados, sumarian "
            f"{int((drs_rech_ds['end'] - drs_rech_ds['start'] + 1).sum()):,} "
            f"posiciones mas.)")

    (out / "resumen_auditoria.txt").write_text("\n".join(resumen) + "\n")
    print(f"\nResultados en: {out}")


if __name__ == "__main__":
    main()
