#!/usr/bin/env python3
"""
parsear_resultados_negcontrol.py
===============================================================================
Extrae y consolida los resultados de especificidad del control negativo para
las 5 herramientas evaluadas en los 3 genomas representativos.

A diferencia del benchmark con ground truth, aquí NO hay TP ni FN:
todos los arreglos detectados son FALSOS POSITIVOS (FP), ya que los genomas
evaluados no contienen arreglos CRISPR-Cas nativos.

Aplica los filtros estándar de cada herramienta:
  SeqUNet v6     : n_drs >= 3  (arreglos_resumen.tsv)
  CCF            : Evidence_Level >= 3  (result.json)
  CRISPRDetect   : quality_score >= 3 interno — output principal directamente
  PILER-CR       : n_repeats >= 3 (SUMMARY BY POSITION del .txt)
  CRISPRidentify : output de Complete_summary.csv directamente

SALIDAS en --out_dir:
  fp_por_genoma_herramienta.tsv   (tabla principal)
  fp_arrays_detalle.tsv           (cada arreglo FP con coordenadas)
  reporte_especificidad.txt       (resumen legible)

USO:
  python parsear_resultados_negcontrol.py \\
      --base_dir /home/ecruzf/crispr_resnet/negative_control \\
      --out_dir  /home/ecruzf/crispr_resnet/negative_control/analisis_especificidad_comparativa

Autor: Edna Cruz / SeqUNet v6 pipeline - IBt UNAM
Fecha: 2026-06
===============================================================================
"""

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd


# =============================================================================
# CONFIGURACIÓN
# =============================================================================

GENOMAS = {
    "candida": {
        "nombre":    "Candida albicans SC5314",
        "accession": "GCF_000182965.3",
        "fasta_tag": "G1_GCF_000182965.3_genomic.fna",
        "mbp":       28.0,
        "grupo":     "G1 Ascomycota_levadura",
    },
    "yarrowia": {
        "nombre":    "Yarrowia lipolytica CLIB89",
        "accession": "GCF_000223395.1",
        "fasta_tag": "G1_GCF_000223395.1_genomic.fna",
        "mbp":       20.0,
        "grupo":     "G1 Ascomycota_levadura",
    },
    "arabidopsis": {
        "nombre":    "Arabidopsis thaliana Col-0",
        "accession": "GCF_000001735.4",
        "fasta_tag": "G8_GCF_000001735.4_genomic.fna",
        "mbp":       135.0,
        "grupo":     "G8 Planta_nuclear",
    },
}

MIN_DRS = 3   # umbral mínimo de DRs para arreglo reportable (estándar comunidad)
CCF_MIN_EVIDENCE = 3  # Evidence Level mínimo de CCF


# =============================================================================
# Utilidades
# =============================================================================

def fmt_time(s):
    return f"{int(s//3600):02d}:{int((s%3600)//60):02d}:{int(s%60):02d}"


def setup_logging(log_path):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger(__name__)


# =============================================================================
# EXTRACCIÓN SeqUNet v6
# =============================================================================

def extraer_sequnet(base_dir, logger):
    """
    Lee arreglos_resumen.tsv y filtra por fasta_tag del genoma y n_drs >= MIN_DRS.
    Columnas relevantes: array_id, archivo(col2), grupo(col3), contig(col4),
    confianza(col5), n_drs(col6), inicio(col7), fin(col8)
    """
    tsv = Path(base_dir) / "resultados_eval" / "arreglos_resumen.tsv"
    logger.info(f"SeqUNet v6 — leyendo: {tsv}")

    cols = ["array_id", "archivo", "grupo", "contig", "confianza", "n_drs",
            "inicio", "fin", "largo_bp", "dr_len_mean", "dr_len_min",
            "dr_len_max", "dr_gc", "sp_len_min", "sp_len_max",
            "sim_jaccard", "dr_consenso"]

    df = pd.read_csv(tsv, sep="\t", header=None, names=cols)
    df["n_drs"] = pd.to_numeric(df["n_drs"], errors="coerce").fillna(0).astype(int)

    rows = []
    for gkey, gmeta in GENOMAS.items():
        tag   = gmeta["fasta_tag"]
        subset = df[df["archivo"] == tag].copy()
        brutos = len(subset)
        ge3    = subset[subset["n_drs"] >= MIN_DRS]

        logger.info(f"  {gkey}: {brutos} brutos → {len(ge3)} con ≥{MIN_DRS} DRs")

        for _, r in ge3.iterrows():
            rows.append({
                "herramienta":  "SeqUNet_v6",
                "genoma":       gkey,
                "accession":    gmeta["accession"],
                "contig":       r["contig"],
                "arr_start":    r["inicio"],
                "arr_end":      r["fin"],
                "n_drs":        r["n_drs"],
                "dr_consenso":  r["dr_consenso"],
                "confianza":    r["confianza"],
                "filtro":       f"n_drs>={MIN_DRS}",
                "brutos":       brutos,
            })

    return pd.DataFrame(rows)


# =============================================================================
# EXTRACCIÓN CCF
# =============================================================================

def extraer_ccf(base_dir, logger):
    """
    Lee result.json de cada genoma y filtra por Evidence_Level >= CCF_MIN_EVIDENCE.
    """
    rows = []
    for gkey, gmeta in GENOMAS.items():
        json_path = (Path(base_dir) /
                     "benchmark_genomas" / "ccf" /
                     f"results_negcontrol_{gkey}" / "result.json")

        if not json_path.exists():
            logger.warning(f"  CCF {gkey}: NO ENCONTRADO — {json_path}")
            continue

        with open(json_path) as f:
            data = json.load(f)

        brutos = 0
        for seq in data.get("Sequences", []):
            for c in seq.get("Crisprs", []):
                brutos += 1
                ev = int(c.get("Evidence_Level", 0))
                if ev >= CCF_MIN_EVIDENCE:
                    n_drs = sum(
                        1 for r in c.get("Regions", []) if r.get("Type") == "DR"
                    )
                    rows.append({
                        "herramienta":  "CCF",
                        "genoma":       gkey,
                        "accession":    gmeta["accession"],
                        "contig":       str(seq.get("Id", "")),
                        "arr_start":    int(c.get("Start", 0)),
                        "arr_end":      int(c.get("End",   0)),
                        "n_drs":        n_drs,
                        "dr_consenso":  str(c.get("DR_Consensus", "")),
                        "confianza":    f"EvidenceLevel={ev}",
                        "filtro":       f"Evidence_Level>={CCF_MIN_EVIDENCE}",
                        "brutos":       brutos,
                    })

        ge3 = sum(1 for r in rows
                  if r["herramienta"] == "CCF" and r["genoma"] == gkey)
        logger.info(f"  CCF {gkey}: {brutos} brutos → {ge3} con Evidence≥{CCF_MIN_EVIDENCE}")

    return pd.DataFrame(rows)


# =============================================================================
# EXTRACCIÓN CRISPRDetect
# =============================================================================

def extraer_crisprdetect(base_dir, logger):
    """
    Lee el archivo .gff de CRISPRDetect (output principal, ya filtrado
    internamente por quality_score >= 3). Cuenta directamente lo que reportó.
    """
    rows = []
    for gkey, gmeta in GENOMAS.items():
        gff_path = (Path(base_dir) /
                    "benchmark_genomas" / "crisprdetect" / gkey /
                    f"crisprdetect_{gkey}.gff")

        if not gff_path.exists():
            logger.warning(f"  CRISPRDetect {gkey}: NO ENCONTRADO — {gff_path}")
            continue

        arr_starts = {}   # {arr_id: start}
        arr_ends   = {}
        arr_drs    = {}   # {arr_id: count}
        arr_contig = {}
        arr_conseq = {}

        with open(gff_path) as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                cols = line.split("\t")
                if len(cols) < 9:
                    continue
                seq_id  = cols[0].strip()
                feature = cols[2].strip()
                start   = int(cols[3])
                end     = int(cols[4])
                attrs   = {k.strip(): v.strip()
                           for kv in cols[8].strip().split(";")
                           if "=" in kv
                           for k, v in [kv.strip().split("=", 1)]}

                if feature == "repeat_region":
                    aid = attrs.get("ID", f"{seq_id}_{start}")
                    arr_starts[aid]  = start
                    arr_ends[aid]    = end
                    arr_drs[aid]     = 0
                    arr_contig[aid]  = seq_id
                    arr_conseq[aid]  = attrs.get("Note", "")
                elif feature == "direct_repeat":
                    parent = attrs.get("Parent", "")
                    if parent in arr_drs:
                        arr_drs[parent] += 1

        brutos = len(arr_starts)
        for aid in arr_starts:
            rows.append({
                "herramienta":  "CRISPRDetect",
                "genoma":       gkey,
                "accession":    gmeta["accession"],
                "contig":       arr_contig[aid],
                "arr_start":    arr_starts[aid],
                "arr_end":      arr_ends[aid],
                "n_drs":        arr_drs[aid],
                "dr_consenso":  arr_conseq[aid],
                "confianza":    "quality_score>=3 (interno)",
                "filtro":       "output_principal",
                "brutos":       brutos,
            })

        logger.info(f"  CRISPRDetect {gkey}: {brutos} arreglos en output principal")

    return pd.DataFrame(rows)


# =============================================================================
# EXTRACCIÓN PILER-CR
# =============================================================================

def extraer_pilercr(base_dir, logger):
    """
    Lee el .txt de PILER-CR y extrae arreglos con n_repeats >= MIN_DRS
    del SUMMARY BY POSITION (columnas: n°, contig, start, largo, n_repeats,
    dr_len, spacer_len, [dist], dr_consenso).
    """
    rows = []
    for gkey, gmeta in GENOMAS.items():
        txt_path = (Path(base_dir) /
                    "benchmark_genomas" / "pilercr" / gkey /
                    f"pilercr_{gkey}.txt")

        if not txt_path.exists():
            logger.warning(f"  PILER-CR {gkey}: NO ENCONTRADO — {txt_path}")
            continue

        with open(txt_path) as f:
            lines = f.readlines()

        # Encontrar sección SUMMARY BY POSITION (la segunda sección SUMMARY)
        sum_idx = []
        for i, line in enumerate(lines):
            if "SUMMARY" in line.upper():
                sum_idx.append(i)

        if len(sum_idx) < 2:
            logger.warning(f"  PILER-CR {gkey}: no se encontró SUMMARY BY POSITION")
            continue

        # Leer desde el segundo SUMMARY hasta el final
        # Formato de cada arreglo:
        #   N  contig_name  start  largo  n_repeats  dr_len  spacer_avg  [dist]  consenso
        brutos   = 0
        ge3      = 0

        # Parseo robusto del SUMMARY BY POSITION de PILER-CR
        # Formato: "  N  Sequence_name [espacios]  Position  Length  #Copies  Repeat  Spacer  [Distance]  Consensus"
        # La columna Sequence puede tener espacios internos → split() desplaza índices.
        # Estrategia: extraer todos los tokens puramente numéricos de la línea.
        # El orden fijo es: [idx, Position, Length, #Copies, Repeat, Spacer, (Distance)]
        # n_copies = nums[3] siempre, independientemente de si existe Distance.
        for line in lines[sum_idx[1]+1:]:
            line_s = line.rstrip()
            if not line_s.strip():
                continue
            parts = line_s.split()
            if not parts or not parts[0].isdigit():
                continue

            # Extraer todos los tokens numéricos enteros de la línea
            numeric = [int(p) for p in parts if p.isdigit()]
            if len(numeric) < 4:
                continue

            brutos    += 1
            arr_start  = numeric[1]
            largo      = numeric[2]
            n_repeats  = numeric[3]   # #Copies = 4° número, siempre
            dr_len     = numeric[4] if len(numeric) > 4 else 0
            contig     = parts[1]     # primer token tras el índice (puede ser nombre truncado)
            # Consenso: último token que sea solo letras mayúsculas/DNA
            dr_consenso = ""
            for tok in reversed(parts):
                if tok.replace("-", "").isalpha():
                    dr_consenso = tok
                    break

            if n_repeats >= MIN_DRS:
                ge3 += 1
                rows.append({
                    "herramienta":  "PILER-CR",
                    "genoma":       gkey,
                    "accession":    gmeta["accession"],
                    "contig":       contig,
                    "arr_start":    arr_start,
                    "arr_end":      arr_start + largo - 1,
                    "n_drs":        n_repeats,
                    "dr_consenso":  dr_consenso,
                    "confianza":    f"n_repeats={n_repeats}",
                    "filtro":       f"n_repeats>={MIN_DRS}",
                    "brutos":       brutos,
                })

        logger.info(f"  PILER-CR {gkey}: {brutos} brutos → {ge3} con ≥{MIN_DRS} repeats")

    return pd.DataFrame(rows)


# =============================================================================
# EXTRACCIÓN CRISPRidentify
# =============================================================================

def extraer_crispridentify(base_dir, logger):
    """
    Lee Complete_summary.csv de cada genoma.
    Reporta todos los arreglos presentes (Bona-fide + Possible).
    Si el archivo está vacío o no existe → 0 arreglos.
    """
    rows = []
    for gkey, gmeta in GENOMAS.items():
        csv_path = (Path(base_dir) /
                    "benchmark_genomas" / "crispridentify" / gkey /
                    f"Results_negcontrol_{gkey}" / "Complete_summary.csv")

        if not csv_path.exists():
            logger.warning(f"  CRISPRidentify {gkey}: NO ENCONTRADO — {csv_path}")
            continue

        if csv_path.stat().st_size <= 50:  # solo cabecera o vacío
            logger.info(f"  CRISPRidentify {gkey}: 0 arreglos (archivo vacío)")
            continue

        df = pd.read_csv(csv_path)
        logger.info(f"  CRISPRidentify {gkey}: {len(df)} arreglos en Complete_summary.csv")

        for _, r in df.iterrows():
            # columnas: Name,Global ID,ID,Region index,Start,End,Length,
            #           Consensus repeat,Repeat Length,Average Spacer Length,
            #           Number of spacers,Strand,Category,Score
            n_spacers = int(r.get("Number of spacers", 0))
            n_drs     = n_spacers + 1
            rows.append({
                "herramienta":  "CRISPRidentify",
                "genoma":       gkey,
                "accession":    gmeta["accession"],
                "contig":       str(r.get("Name", "")),
                "arr_start":    int(r.get("Start", 0)),
                "arr_end":      int(r.get("End", 0)),
                "n_drs":        n_drs,
                "dr_consenso":  str(r.get("Consensus repeat", "")),
                "confianza":    str(r.get("Category", "")),
                "filtro":       "Complete_summary.csv output",
                "brutos":       len(df),
            })

    return pd.DataFrame(rows)


# =============================================================================
# TABLA CONSOLIDADA Y REPORTE
# =============================================================================

def generar_tabla_resumen(dfs, logger):
    """Genera la tabla principal: herramienta × genoma → n_fp_reportables."""
    herramientas = ["SeqUNet_v6", "CRISPRDetect", "CRISPRidentify", "CCF", "PILER-CR"]
    genomas_ord  = ["candida", "yarrowia", "arabidopsis"]

    rows = []
    for h in herramientas:
        row = {"herramienta": h}
        for g in genomas_ord:
            df_h = dfs.get(h, pd.DataFrame())
            if df_h.empty:
                row[g] = 0
            else:
                row[g] = len(df_h[df_h["genoma"] == g])
            mbp = GENOMAS[g]["mbp"]
            row[f"{g}_fp_mbp"] = round(row[g] / mbp, 4)
        rows.append(row)

    return pd.DataFrame(rows)


def escribir_reporte(df_resumen, dfs, out_dir, logger):
    reporte = out_dir / "reporte_especificidad_comparativa.txt"
    lineas  = [
        "=" * 72,
        "  ESPECIFICIDAD COMPARATIVA — CONTROL NEGATIVO",
        "  SeqUNet v6 vs CCF, CRISPRDetect, PILER-CR, CRISPRidentify",
        "=" * 72,
        f"  Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"  Filtro mínimo: ≥{MIN_DRS} DRs / Evidence Level ≥{CCF_MIN_EVIDENCE} (CCF)",
        "",
        "  GENOMAS EVALUADOS:",
    ]
    for gkey, gmeta in GENOMAS.items():
        lineas.append(
            f"    {gkey:<12} {gmeta['nombre']:<35} {gmeta['mbp']:>7.1f} Mbp"
        )

    lineas += [
        "",
        "  TABLA PRINCIPAL — FP REPORTABLES POR HERRAMIENTA Y GENOMA",
        f"  {'Herramienta':<17} {'Criterio':<35} "
        f"{'Candida':>8} {'Yarrowia':>9} {'Arabidopsis':>12} {'Total':>6}",
        "  " + "─" * 82,
    ]

    criterios = {
        "SeqUNet_v6":     f"≥{MIN_DRS} DRs predichos (post-procesado)",
        "CRISPRDetect":   "quality_score ≥ 3 (filtro interno)",
        "CRISPRidentify": "Bona-fide + Possible (Complete_summary.csv)",
        "CCF":            f"Evidence Level ≥ {CCF_MIN_EVIDENCE}",
        "PILER-CR":       f"≥{MIN_DRS} repeats (SUMMARY BY POSITION)",
    }

    for _, row in df_resumen.iterrows():
        h    = row["herramienta"]
        c    = row["candida"]
        y    = row["yarrowia"]
        a    = row["arabidopsis"]
        tot  = c + y + a
        crit = criterios.get(h, "—")
        lineas.append(
            f"  {h:<17} {crit:<35} {c:>8} {y:>9} {a:>12} {tot:>6}"
        )

    lineas += [
        "",
        "  FP POR Mbp EVALUADO",
        f"  {'Herramienta':<17} {'FP/Mbp Candida':>15} "
        f"{'FP/Mbp Yarrowia':>16} {'FP/Mbp Arabidopsis':>19} {'FP/Mbp global':>14}",
        "  " + "─" * 82,
    ]
    mbp_total = sum(g["mbp"] for g in GENOMAS.values())
    for _, row in df_resumen.iterrows():
        h = row["herramienta"]
        c_r = row["candida_fp_mbp"]
        y_r = row["yarrowia_fp_mbp"]
        a_r = row["arabidopsis_fp_mbp"]
        tot = row["candida"] + row["yarrowia"] + row["arabidopsis"]
        g_r = round(tot / mbp_total, 4)
        lineas.append(
            f"  {h:<17} {c_r:>15.4f} {y_r:>16.4f} {a_r:>19.4f} {g_r:>14.4f}"
        )

    with open(reporte, "w") as f:
        f.write("\n".join(lineas) + "\n")
    logger.info(f"Reporte guardado: {reporte}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Extrae y consolida resultados de especificidad del control negativo"
    )
    parser.add_argument("--base_dir", required=True,
                        help="Directorio raíz del control negativo "
                             "(ej. /home/ecruzf/crispr_resnet/negative_control)")
    parser.add_argument("--out_dir",  default="analisis_especificidad_comparativa",
                        help="Directorio de salida")
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fecha   = datetime.now().strftime("%Y%m%d")
    logger  = setup_logging(out_dir / f"parseo_negcontrol_{fecha}.log")

    t0 = time.time()
    logger.info("=" * 68)
    logger.info("PARSEO RESULTADOS CONTROL NEGATIVO — 5 HERRAMIENTAS × 3 GENOMAS")
    logger.info("=" * 68)
    logger.info(f"  base_dir : {base_dir}")
    logger.info(f"  out_dir  : {out_dir}")
    logger.info(f"  MIN_DRS  : {MIN_DRS}")
    logger.info(f"  CCF_MIN_EVIDENCE: {CCF_MIN_EVIDENCE}")

    # Extraer cada herramienta
    extractores = {
        "SeqUNet_v6":     lambda: extraer_sequnet(base_dir, logger),
        "CCF":            lambda: extraer_ccf(base_dir, logger),
        "CRISPRDetect":   lambda: extraer_crisprdetect(base_dir, logger),
        "PILER-CR":       lambda: extraer_pilercr(base_dir, logger),
        "CRISPRidentify": lambda: extraer_crispridentify(base_dir, logger),
    }

    dfs = {}
    for nombre, fn in extractores.items():
        logger.info(f"\n{'─'*50}")
        logger.info(f"Extrayendo: {nombre}")
        try:
            df = fn()
            dfs[nombre] = df
            # Guardar detalle por herramienta
            out_tsv = out_dir / f"fp_{nombre.lower().replace('-','').replace(' ','_')}.tsv"
            df.to_csv(out_tsv, sep="\t", index=False)
            logger.info(f"  → {len(df)} arreglos FP guardados en {out_tsv.name}")
        except Exception as e:
            logger.error(f"  ERROR en {nombre}: {e}")
            import traceback; traceback.print_exc()
            dfs[nombre] = pd.DataFrame()

    # Concatenar todos los detalles
    df_all = pd.concat([df for df in dfs.values() if not df.empty], ignore_index=True)
    detalle_path = out_dir / "fp_arrays_detalle.tsv"
    df_all.to_csv(detalle_path, sep="\t", index=False)
    logger.info(f"\nDetalle completo: {detalle_path} ({len(df_all)} filas)")

    # Tabla resumen herramienta × genoma
    df_resumen = generar_tabla_resumen(dfs, logger)
    resumen_path = out_dir / "fp_por_genoma_herramienta.tsv"
    df_resumen.to_csv(resumen_path, sep="\t", index=False)
    logger.info(f"Tabla resumen: {resumen_path}")

    # Reporte de texto
    escribir_reporte(df_resumen, dfs, out_dir, logger)

    elapsed = time.time() - t0
    logger.info(f"\nTiempo total: {fmt_time(elapsed)}")
    logger.info("=" * 68)

    # Imprimir tabla a consola
    print("\n" + "=" * 60)
    print("RESULTADOS — FP REPORTABLES POR HERRAMIENTA Y GENOMA")
    print("=" * 60)
    print(df_resumen[["herramienta", "candida", "yarrowia",
                       "arabidopsis"]].to_string(index=False))
    print("=" * 60)
    print(f"\nArchivos en: {out_dir}")


if __name__ == "__main__":
    main()
