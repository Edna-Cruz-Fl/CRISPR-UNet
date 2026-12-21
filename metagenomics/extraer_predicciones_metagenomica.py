#!/usr/bin/env python3
"""
extraer_predicciones_metagenomica.py
===============================================================================
Extrae los DRs individuales y arreglos CRISPR predichos por cada una de las 5
herramientas sobre las 10 muestras metagenomicas, y los combina en TSV
estandarizados (uno por herramienta, con columna 'muestra') para poder
comparar detecciones entre herramientas y entre muestras.

Los parsers de CCF, CRISPRDetect, PILER-CR y CRISPRidentify son los MISMOS
que ya usaste en extraer_predicciones_benchmark.py -- no cambian, porque el
formato de salida de cada herramienta no depende de si la entrada es una
region de prueba o un contig metagenomico. Solo SeqUNet v6 tiene un parser
nuevo (extraer_sequnet_metagenomica), porque el output metagenomico
(arreglos_candidatos.tsv de predict_crispr_arrays_general_metagenomica.py)
no tiene nada que ver con el formato de comparacion contra ground truth de
batch_eval_sequnet_v6.py (tabla_real_vs_pred.tsv / falsos_positivos.tsv).

SALIDAS (en out_dir/):
  {tool}_drs_metagenomica.tsv
    Columnas: muestra | reg_id | array_id | dr_start | dr_end | dr_len | dr_seq
  {tool}_arrays_metagenomica.tsv
    Columnas: muestra | reg_id | array_id | arr_start | arr_end | n_drs | dr_consensus

  reg_id aqui es el contig_id (no una region de prueba). Las coordenadas son
  1-based, locales al contig (igual que antes eran locales a la region).

RUTAS DE ENTRADA ESPERADAS (ajustar las constantes si difieren):
  CCF            : {CCF_BASE}/results_metagenomica_{muestra}/result.json
  CRISPRDetect   : {CRISPRDETECT_BASE}/{muestra}/crisprdetect_{muestra}.gff
  PILER-CR       : {PILERCR_BASE}/{muestra}/pilercr_{muestra}.txt
  CRISPRidentify : {CRISPRIDENTIFY_BASE}/{muestra}/  (una subcarpeta por contig)
  SeqUNet v6     : {SEQUNET_BASE}/arreglos_candidatos.tsv  (las 10 muestras juntas)

USO:
  python extraer_predicciones_metagenomica.py --tool all --out_dir extracted_metagenomica
  python extraer_predicciones_metagenomica.py --tool crispridentify --muestra s201 --out_dir extracted_metagenomica

Autor: Edna Cruz / SeqUNet v6 pipeline - IBt UNAM
Fecha: 2026-09
===============================================================================
"""

import argparse
import json
import logging
import re
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

# =============================================================================
# CONFIGURACION -- ajustar si alguna ruta real difiere
# =============================================================================

BASE            = "/home/ecruzf/crispr_resnet/metagenomica/benchmark_muestras"
CCF_BASE            = f"{BASE}/ccf"
CRISPRDETECT_BASE   = f"{BASE}/crisprdetect"
PILERCR_BASE        = f"{BASE}/pilercr"
CRISPRIDENTIFY_BASE = f"{BASE}/crispridentify"
SEQUNET_ARREGLOS    = f"{BASE}/sequnet/all/arreglos_candidatos.tsv"

# archivo FASTA -> clave de muestra corta, para tagear cada fila (igual que
# en los 5 scripts de lanzamiento)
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
MUESTRAS = list(FASTA_A_MUESTRA.values())


def setup_logging(log_path):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )
    return logging.getLogger(__name__)


# =============================================================================
# CCF -- identico a extraer_predicciones_benchmark.py
# =============================================================================

def extraer_ccf(result_json, logger):
    logger.info(f"  CCF: {result_json}")
    with open(result_json) as f:
        data = json.load(f)

    drs_rows = []
    arrays_rows = []

    for seq in data.get("Sequences", []):
        reg_id = str(seq.get("Id", "")).strip()

        for crispr in seq.get("Crisprs", []):
            arr_name     = str(crispr.get("Name", ""))
            arr_start    = int(crispr.get("Start", 0))
            arr_end      = int(crispr.get("End", 0))
            dr_consensus = str(crispr.get("DR_Consensus", ""))
            array_id     = f"{reg_id}_{arr_name}" if arr_name else f"{reg_id}_{arr_start}"

            n_drs = 0
            for region in crispr.get("Regions", []):
                if region.get("Type") == "DR":
                    dr_s = int(region.get("Start", 0))
                    dr_e = int(region.get("End", 0))
                    drs_rows.append({
                        "reg_id": reg_id, "array_id": array_id,
                        "dr_start": dr_s, "dr_end": dr_e,
                        "dr_len": dr_e - dr_s + 1,
                        "dr_seq": str(region.get("Sequence", "")),
                    })
                    n_drs += 1

            arrays_rows.append({
                "reg_id": reg_id, "array_id": array_id,
                "arr_start": arr_start, "arr_end": arr_end,
                "n_drs": n_drs, "dr_consensus": dr_consensus,
            })

    logger.info(f"    DRs: {len(drs_rows):,}  Arreglos: {len(arrays_rows):,}")
    return pd.DataFrame(drs_rows), pd.DataFrame(arrays_rows)


# =============================================================================
# CRISPRDetect -- identico a extraer_predicciones_benchmark.py
# =============================================================================

def extraer_crisprdetect(gff_file, logger):
    logger.info(f"  CRISPRDetect: {gff_file}")
    drs_rows = []
    repeat_regions = {}

    with open(gff_file) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            cols = line.split("\t")
            if len(cols) < 9:
                continue
            seq_id, feature = cols[0].strip(), cols[2].strip()
            start, end = int(cols[3]), int(cols[4])
            attrs = cols[8].strip()

            attr_dict = {}
            for attr in attrs.split(";"):
                attr = attr.strip()
                if "=" in attr:
                    k, v = attr.split("=", 1)
                    attr_dict[k.strip()] = v.strip()

            if feature == "repeat_region":
                arr_id = attr_dict.get("ID", f"{seq_id}_{start}")
                repeat_regions[arr_id] = {
                    "reg_id": seq_id, "array_id": arr_id,
                    "arr_start": start, "arr_end": end,
                    "dr_consensus": attr_dict.get("Note", ""), "n_drs": 0,
                }
            elif feature == "direct_repeat":
                parent = attr_dict.get("Parent", "")
                drs_rows.append({
                    "reg_id": seq_id, "array_id": parent,
                    "dr_start": start, "dr_end": end,
                    "dr_len": end - start + 1,
                    "dr_seq": attr_dict.get("Note", ""),
                })
                if parent in repeat_regions:
                    repeat_regions[parent]["n_drs"] += 1

    arrays_rows = list(repeat_regions.values())
    logger.info(f"    DRs: {len(drs_rows):,}  Arreglos: {len(arrays_rows):,}")
    return pd.DataFrame(drs_rows), pd.DataFrame(arrays_rows)


# =============================================================================
# PILER-CR -- identico a extraer_predicciones_benchmark.py
# =============================================================================

def extraer_pilercr(pilercr_txt, logger):
    logger.info(f"  PILER-CR: {pilercr_txt}")
    drs_rows = []
    arrays_rows = []

    with open(pilercr_txt) as f:
        lines = f.readlines()

    sum_sim_idx = sum_pos_idx = None
    for idx, line in enumerate(lines):
        if line.strip().upper().startswith("SUMMARY") and sum_sim_idx is None:
            sum_sim_idx = idx
        elif line.strip().upper().startswith("SUMMARY") and sum_sim_idx is not None:
            sum_pos_idx = idx
            break
    if sum_sim_idx is None:
        logger.warning("    No se encontraron secciones SUMMARY -- archivo vacio o sin arreglos")
        return pd.DataFrame(), pd.DataFrame()
    if sum_pos_idx is None:
        sum_pos_idx = len(lines)

    current_reg = current_arr = None
    en_detail = False
    drs_en_bloque = 0
    arr_counter = 0

    for line in lines[:sum_sim_idx]:
        line_s = line.rstrip()
        if line_s.startswith("Array") and len(line_s.split()) >= 2:
            try:
                int(line_s.split()[1])
                arr_counter += 1
                current_arr = f"ARRAY_{arr_counter:06d}"
                current_reg = None
                en_detail = False
                drs_en_bloque = 0
            except (ValueError, IndexError):
                pass
            continue
        if line_s.startswith(">"):
            current_reg = line_s[1:].strip()
            en_detail = False
            drs_en_bloque = 0
            continue
        if "%id" in line_s and "Spacer" in line_s:
            en_detail = True
            continue
        if line_s.startswith("====="):
            # El bloque de detalle termina en el segundo separador: la linea
            # siguiente es el resumen del arreglo (copias, longitud de la
            # repeticion y consenso), con el mismo formato que una DR.
            if en_detail and drs_en_bloque:
                en_detail = False
            continue
        if not line_s.strip():
            continue
        if en_detail and current_reg and current_arr:
            parts = line_s.split()
            if len(parts) >= 2:
                try:
                    pos = int(parts[0])
                    dr_len = int(parts[1])
                    drs_rows.append({
                        "reg_id": current_reg, "array_id": current_arr,
                        "dr_start": pos, "dr_end": pos + dr_len - 1,
                        "dr_len": dr_len, "dr_seq": "",
                    })
                    drs_en_bloque += 1
                except ValueError:
                    pass

    en_tabla = False
    arr_counter_s = 0
    for line in lines[sum_sim_idx:sum_pos_idx]:
        line_s = line.rstrip()
        if "Copies" in line_s and "Consensus" in line_s and "Position" in line_s:
            en_tabla = True
            continue
        if line_s.startswith("=====") or not line_s.strip():
            continue
        if line_s.strip().upper().startswith("SUMMARY"):
            continue
        if en_tabla:
            parts = line_s.split()
            if len(parts) >= 8:
                try:
                    seq_name = parts[1]
                    position = int(parts[2])
                    length_bp = int(parts[3])
                    n_copies = int(parts[4])
                    consensus = ""
                    for idx_p in range(7, len(parts)):
                        if parts[idx_p] in ("+", "-"):
                            consensus = parts[idx_p + 1] if idx_p + 1 < len(parts) else ""
                            break
                    arr_counter_s += 1
                    arrays_rows.append({
                        "reg_id": seq_name, "array_id": f"ARRAY_{arr_counter_s:06d}",
                        "arr_start": position, "arr_end": position + length_bp - 1,
                        "n_drs": n_copies, "dr_consensus": consensus,
                    })
                except (ValueError, IndexError):
                    pass

    logger.info(f"    DRs: {len(drs_rows):,}  Arreglos: {len(arrays_rows):,}")
    return pd.DataFrame(drs_rows), pd.DataFrame(arrays_rows)


# =============================================================================
# CRISPRidentify -- identico a extraer_predicciones_benchmark.py.
# "reg_dir" es aqui una carpeta por CONTIG (dividir_fasta() + --input_folder),
# en vez de una carpeta por region de prueba -- misma estructura de salida.
# =============================================================================

def extraer_crispridentify(results_dir, logger):
    logger.info(f"  CRISPRidentify: {results_dir}")
    drs_rows = []
    arrays_rows = []

    results_path = Path(results_dir)
    re_header = re.compile(
        r"CRISPR:\s*(\d+),\s*(\d+)-(\d+),\s*number of Repeats:\s*(\d+),"
        r"\s*avg\. length of Repeat:\s*(\d+)"
    )
    re_dr_line = re.compile(r"^\s*(\d+)\s+([.ACGTNacgtn]+)\s")

    for reg_dir in sorted(results_path.iterdir()):
        if not reg_dir.is_dir():
            continue
        reg_id = reg_dir.name
        arr_idx = 0

        for cand_file in ["Bona-Fide_Candidates.txt", "Possible_Candidates.txt"]:
            cand_path = reg_dir / cand_file
            if not cand_path.exists() or cand_path.stat().st_size < 50:
                continue

            category = "bona-fide" if "Bona" in cand_file else "possible"
            current_arr_id = None
            current_dr_len = None
            current_arr_drs = []

            def flush_array():
                nonlocal current_arr_drs, current_arr_id
                if current_arr_id and current_arr_drs:
                    all_starts = [r["dr_start"] for r in current_arr_drs]
                    all_ends = [r["dr_end"] for r in current_arr_drs]
                    arrays_rows.append({
                        "reg_id": reg_id, "array_id": current_arr_id,
                        "arr_start": min(all_starts), "arr_end": max(all_ends),
                        "n_drs": len(current_arr_drs), "dr_consensus": "",
                    })
                    drs_rows.extend(current_arr_drs)
                current_arr_drs = []

            with open(cand_path) as f:
                for line in f:
                    line = line.rstrip()
                    m = re_header.search(line)
                    if m:
                        flush_array()
                        arr_idx += 1
                        crispr_n = m.group(1)
                        current_dr_len = int(m.group(5))
                        current_arr_id = f"{reg_id}_{category}_{crispr_n}"
                        current_arr_drs = []
                        continue
                    if current_dr_len is not None:
                        m2 = re_dr_line.match(line)
                        if m2:
                            pos = int(m2.group(1))
                            current_arr_drs.append({
                                "reg_id": reg_id, "array_id": current_arr_id,
                                "dr_start": pos, "dr_end": pos + current_dr_len - 1,
                                "dr_len": current_dr_len, "dr_seq": m2.group(2),
                            })
            flush_array()

    df_drs = pd.DataFrame(drs_rows)
    if not df_drs.empty:
        df_drs = df_drs.drop_duplicates(subset=["reg_id", "dr_start", "dr_end"]).reset_index(drop=True)

    logger.info(f"    DRs: {len(df_drs):,}  Arreglos: {len(arrays_rows):,}")
    return df_drs, pd.DataFrame(arrays_rows)


# =============================================================================
# SeqUNet v6 -- NUEVO para el caso metagenomico (sin ground truth).
# Lee arreglos_candidatos.tsv de predict_crispr_arrays_general_metagenomica.py
# (las 10 muestras ya vienen juntas ahi, diferenciadas por la columna 'archivo').
# =============================================================================

def extraer_sequnet_metagenomica(arreglos_tsv, logger):
    logger.info(f"  SeqUNet v6: {arreglos_tsv}")
    df = pd.read_csv(arreglos_tsv, sep="\t", dtype=str)

    for col in ["pred_inicio", "pred_fin", "pred_largo"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["pred_inicio", "pred_fin"])
    df["muestra"] = df["archivo"].map(FASTA_A_MUESTRA)

    sin_mapear = df[df["muestra"].isna()]["archivo"].unique()
    if len(sin_mapear) > 0:
        logger.warning(f"    Archivos sin mapeo a muestra (revisar FASTA_A_MUESTRA): {list(sin_mapear)}")

    drs_rows = []
    for _, row in df.iterrows():
        drs_rows.append({
            "muestra": row["muestra"], "reg_id": row["contig_id"],
            "array_id": row["array_id"],
            "dr_start": int(row["pred_inicio"]), "dr_end": int(row["pred_fin"]),
            "dr_len": int(row["pred_largo"]) if pd.notna(row.get("pred_largo")) else 0,
            "dr_seq": str(row.get("pred_seq", "")),
        })
    df_drs = pd.DataFrame(drs_rows)

    arrays_rows = []
    for (muestra, array_id), grupo in df.groupby(["muestra", "array_id"]):
        arrays_rows.append({
            "muestra": muestra, "reg_id": grupo["contig_id"].iloc[0],
            "array_id": array_id,
            "arr_start": int(grupo["pred_inicio"].min()),
            "arr_end": int(grupo["pred_fin"].max()),
            "n_drs": len(grupo), "dr_consensus": "",
        })
    df_arrays = pd.DataFrame(arrays_rows)

    logger.info(f"    DRs: {len(df_drs):,}  Arreglos: {len(df_arrays):,}  "
                f"Muestras: {df['muestra'].nunique()}")
    return df_drs, df_arrays


# =============================================================================
# Orquestacion: recorre las 10 muestras por herramienta y combina
# =============================================================================

def rutas_por_muestra(tool, muestra):
    if tool == "ccf":
        return Path(CCF_BASE) / f"results_metagenomica_{muestra}" / "result.json"
    if tool == "crisprdetect":
        return Path(CRISPRDETECT_BASE) / muestra / f"crisprdetect_{muestra}.gff"
    if tool == "pilercr":
        return Path(PILERCR_BASE) / muestra / f"pilercr_{muestra}.txt"
    if tool == "crispridentify":
        return Path(CRISPRIDENTIFY_BASE) / muestra
    raise ValueError(tool)


def procesar_tool(tool, muestras, logger):
    extractor = {
        "ccf": extraer_ccf,
        "crisprdetect": extraer_crisprdetect,
        "pilercr": extraer_pilercr,
        "crispridentify": extraer_crispridentify,
    }[tool]

    todos_drs, todos_arrays = [], []
    for muestra in muestras:
        ruta = rutas_por_muestra(tool, muestra)
        if not ruta.exists():
            logger.warning(f"  [{tool}] {muestra}: no encontrado en {ruta} -- se omite")
            continue
        df_drs, df_arrays = extractor(str(ruta), logger)
        if not df_drs.empty:
            df_drs.insert(0, "muestra", muestra)
            todos_drs.append(df_drs)
        if not df_arrays.empty:
            df_arrays.insert(0, "muestra", muestra)
            todos_arrays.append(df_arrays)

    df_drs_final = pd.concat(todos_drs, ignore_index=True) if todos_drs else pd.DataFrame()
    df_arrays_final = pd.concat(todos_arrays, ignore_index=True) if todos_arrays else pd.DataFrame()
    return df_drs_final, df_arrays_final


def main():
    parser = argparse.ArgumentParser(description="Extrae y combina predicciones metagenomicas de las 5 herramientas")
    parser.add_argument("--tool", default="all",
                         choices=["ccf", "crisprdetect", "pilercr", "crispridentify", "sequnet", "all"])
    parser.add_argument("--muestra", default="all", choices=MUESTRAS + ["all"])
    parser.add_argument("--out_dir", default="extracted_metagenomica")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_dir / "extraccion_metagenomica.log")
    t0 = time.time()

    muestras = MUESTRAS if args.muestra == "all" else [args.muestra]
    tools = ["ccf", "crisprdetect", "pilercr", "crispridentify", "sequnet"] if args.tool == "all" else [args.tool]

    logger.info("=" * 68)
    logger.info("EXTRACCION DE PREDICCIONES METAGENOMICAS")
    logger.info(f"  Herramientas: {tools}")
    logger.info(f"  Muestras    : {muestras}")
    logger.info("=" * 68)

    for tool in tools:
        logger.info(f"\n--- {tool.upper()} ---")
        if tool == "sequnet":
            if not Path(SEQUNET_ARREGLOS).exists():
                logger.warning(f"  No encontrado: {SEQUNET_ARREGLOS} -- se omite")
                continue
            df_drs, df_arrays = extraer_sequnet_metagenomica(SEQUNET_ARREGLOS, logger)
            if args.muestra != "all":
                df_drs = df_drs[df_drs["muestra"] == args.muestra]
                df_arrays = df_arrays[df_arrays["muestra"] == args.muestra]
        else:
            df_drs, df_arrays = procesar_tool(tool, muestras, logger)

        drs_path = out_dir / f"{tool}_drs_metagenomica.tsv"
        arrays_path = out_dir / f"{tool}_arrays_metagenomica.tsv"
        df_drs.to_csv(drs_path, sep="\t", index=False)
        df_arrays.to_csv(arrays_path, sep="\t", index=False)
        logger.info(f"  Guardado: {drs_path} ({len(df_drs):,} DRs)")
        logger.info(f"  Guardado: {arrays_path} ({len(df_arrays):,} arreglos)")

    logger.info(f"\nTiempo total: {time.time() - t0:.1f}s")
    logger.info("=" * 68)


if __name__ == "__main__":
    main()
