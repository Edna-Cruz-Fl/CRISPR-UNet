#!/usr/bin/env python3
"""
extraer_predicciones_benchmark.py
===============================================================================
Extrae los DRs individuales y arreglos CRISPR predichos por cada herramienta
en el benchmark y los guarda en formato TSV estandarizado para calcular
metricas comparables.

SALIDAS (en out_dir/):
  {tool}_drs.tsv
    Columnas: reg_id | array_id | dr_start | dr_end | dr_len | dr_seq

  {tool}_arrays.tsv
    Columnas: reg_id | array_id | arr_start | arr_end | n_drs | dr_consensus

  Las coordenadas son 1-based, locales a la region del FASTA de prueba.

HERRAMIENTAS:
  --tool ccf           result.json
  --tool crisprdetect  .gff
  --tool pilercr       .txt (DETAIL REPORT + SUMMARY BY SIMILARITY)
  --tool crispridentify directorio Results_benchmark
  --tool sequnet       tabla_real_vs_pred.tsv + falsos_positivos.tsv

USO:
  python extraer_predicciones_benchmark.py --tool ccf \\
      --input /ruta/result.json --out_dir /ruta/extracted

Autor: Edna Cruz / SeqUNet v6 pipeline - IBt UNAM
Fecha: 2026-06-09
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
# Logging
# =============================================================================

def setup_logging(log_path):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()]
    )
    return logging.getLogger(__name__)


# =============================================================================
# CCF
# =============================================================================

def extraer_ccf(result_json, logger):
    logger.info(f'Extrayendo CCF: {result_json}')
    with open(result_json) as f:
        data = json.load(f)

    drs_rows    = []
    arrays_rows = []

    for seq in data.get('Sequences', []):
        reg_id = str(seq.get('Id', '')).strip()

        for crispr in seq.get('Crisprs', []):
            # Array ID desde el nombre del CRISPR
            arr_name    = str(crispr.get('Name', ''))
            arr_start   = int(crispr.get('Start', 0))
            arr_end     = int(crispr.get('End',   0))
            dr_consensus= str(crispr.get('DR_Consensus', ''))
            n_spacers   = int(crispr.get('CrisprNumber', 0))
            array_id    = f"{reg_id}_{arr_name}" if arr_name else f"{reg_id}_{arr_start}"

            n_drs = 0
            for region in crispr.get('Regions', []):
                if region.get('Type') == 'DR':
                    dr_s = int(region.get('Start', 0))
                    dr_e = int(region.get('End',   0))
                    dr_seq = str(region.get('Sequence', ''))
                    drs_rows.append({
                        'reg_id'  : reg_id,
                        'array_id': array_id,
                        'dr_start': dr_s,
                        'dr_end'  : dr_e,
                        'dr_len'  : dr_e - dr_s + 1,
                        'dr_seq'  : dr_seq,
                    })
                    n_drs += 1

            arrays_rows.append({
                'reg_id'      : reg_id,
                'array_id'    : array_id,
                'arr_start'   : arr_start,
                'arr_end'     : arr_end,
                'n_drs'       : n_drs,
                'dr_consensus': dr_consensus,
            })

    logger.info(f'  DRs: {len(drs_rows):,}  Arreglos: {len(arrays_rows):,}')
    return pd.DataFrame(drs_rows), pd.DataFrame(arrays_rows)


# =============================================================================
# CRISPRDetect
# =============================================================================

def extraer_crisprdetect(gff_file, logger):
    logger.info(f'Extrayendo CRISPRDetect: {gff_file}')
    drs_rows    = []
    arrays_rows = []

    # Indexar repeat_region para conocer el array_id de cada DR (via Parent)
    # El ID de repeat_region se referencia en Parent de direct_repeat
    repeat_regions = {}  # {ID_value: {reg_id, arr_start, arr_end, consensus}}

    with open(gff_file) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            cols = line.split('\t')
            if len(cols) < 9:
                continue
            seq_id  = cols[0].strip()
            feature = cols[2].strip()
            start   = int(cols[3])
            end     = int(cols[4])
            attrs   = cols[8].strip()

            attr_dict = {}
            for attr in attrs.split(';'):
                attr = attr.strip()
                if '=' in attr:
                    k, v = attr.split('=', 1)
                    attr_dict[k.strip()] = v.strip()

            if feature == 'repeat_region':
                arr_id   = attr_dict.get('ID', f'{seq_id}_{start}')
                note     = attr_dict.get('Note', '')
                repeat_regions[arr_id] = {
                    'reg_id'      : seq_id,
                    'array_id'    : arr_id,
                    'arr_start'   : start,
                    'arr_end'     : end,
                    'dr_consensus': note,
                    'n_drs'       : 0,
                }

            elif feature == 'direct_repeat':
                parent   = attr_dict.get('Parent', '')
                dr_seq   = attr_dict.get('Note', '')
                drs_rows.append({
                    'reg_id'  : seq_id,
                    'array_id': parent,
                    'dr_start': start,
                    'dr_end'  : end,
                    'dr_len'  : end - start + 1,
                    'dr_seq'  : dr_seq,
                })
                if parent in repeat_regions:
                    repeat_regions[parent]['n_drs'] += 1

    arrays_rows = list(repeat_regions.values())
    logger.info(f'  DRs: {len(drs_rows):,}  Arreglos: {len(arrays_rows):,}')
    return pd.DataFrame(drs_rows), pd.DataFrame(arrays_rows)


# =============================================================================
# PILER-CR
# =============================================================================

def extraer_pilercr(pilercr_txt, logger):
    logger.info(f'Extrayendo PILER-CR: {pilercr_txt}')
    drs_rows    = []
    arrays_rows = []
 
    with open(pilercr_txt) as f:
        lines = f.readlines()
 
    # Encontrar indices de las dos secciones SUMMARY
    sum_sim_idx = sum_pos_idx = None
    for idx, line in enumerate(lines):
        if line.strip().upper().startswith('SUMMARY') and sum_sim_idx is None:
            sum_sim_idx = idx
        elif line.strip().upper().startswith('SUMMARY') and sum_sim_idx is not None:
            sum_pos_idx = idx
            break
    if sum_pos_idx is None:
        sum_pos_idx = len(lines)
 
    # ── DETAIL REPORT: extraer DRs individuales ──────────────────────────────
    current_reg  = None
    current_arr  = None
    en_detail    = False
    drs_en_bloque = 0
    arr_counter  = 0
 
    for line in lines[:sum_sim_idx]:
        line_s = line.rstrip()
        if line_s.startswith('Array') and len(line_s.split()) >= 2:
            # "Array N": nuevo arreglo. El >reg_id viene DESPUES en el archivo.
            try:
                int(line_s.split()[1])
                arr_counter += 1
                current_arr  = f"ARRAY_{arr_counter:06d}"
                current_reg  = None  # se asigna en la sig linea >reg_id
                en_detail    = False
                drs_en_bloque = 0
            except (ValueError, IndexError):
                pass
            continue
        if line_s.startswith('>'):
            # >reg_id viene DESPUES de "Array N": NO resetear current_arr
            current_reg = line_s[1:].strip()
            en_detail   = False
            drs_en_bloque = 0
            continue
        if '%id' in line_s and 'Spacer' in line_s:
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
                    pos    = int(parts[0])
                    dr_len = int(parts[1])
                    dr_end = pos + dr_len - 1
                    drs_rows.append({
                        'reg_id'  : current_reg,
                        'array_id': current_arr,
                        'dr_start': pos,
                        'dr_end'  : dr_end,
                        'dr_len'  : dr_len,
                        'dr_seq'  : '',  # PILER no reporta secuencia de DR en DETAIL
                    })
                    drs_en_bloque += 1
                except ValueError:
                    pass
 
    # ── SUMMARY BY SIMILARITY: extraer arreglos ───────────────────────────────
    en_tabla   = False
    arr_map    = {}   # array_num -> array_id (para relacionar con DETAIL)
    arr_counter_s = 0
 
    for line in lines[sum_sim_idx:sum_pos_idx]:
        line_s = line.rstrip()
        if 'Copies' in line_s and 'Consensus' in line_s and 'Position' in line_s:
            en_tabla = True
            continue
        if line_s.startswith('=====') or not line_s.strip():
            continue
        if line_s.strip().upper().startswith('SUMMARY'):
            continue
        if en_tabla:
            parts = line_s.split()
            if len(parts) >= 8:
                try:
                    arr_num    = int(parts[0])
                    seq_name   = parts[1]
                    position   = int(parts[2])
                    length_bp  = int(parts[3])
                    n_copies   = int(parts[4])
                    dr_len     = int(parts[5])
                    spacer_len = int(parts[6])
                    consensus  = ''
                    for idx_p in range(7, len(parts)):
                        if parts[idx_p] in ('+', '-'):
                            consensus = parts[idx_p+1] if idx_p+1 < len(parts) else ''
                            break
                    arr_counter_s += 1
                    array_id = f"ARRAY_{arr_counter_s:06d}"
                    arrays_rows.append({
                        'reg_id'      : seq_name,
                        'array_id'    : array_id,
                        'arr_start'   : position,
                        'arr_end'     : position + length_bp - 1,
                        'n_drs'       : n_copies,
                        'dr_consensus': consensus,
                    })
                except (ValueError, IndexError):
                    pass
 
    logger.info(f'  DRs: {len(drs_rows):,}  Arreglos: {len(arrays_rows):,}')
    return pd.DataFrame(drs_rows), pd.DataFrame(arrays_rows)
 

# =============================================================================
# CRISPRidentify
# =============================================================================

def extraer_crispridentify(results_dir, logger):
    logger.info(f'Extrayendo CRISPRidentify: {results_dir}')
    drs_rows    = []
    arrays_rows = []

    results_path = Path(results_dir)
    re_header    = re.compile(
        r'CRISPR:\s*(\d+),\s*(\d+)-(\d+),\s*number of Repeats:\s*(\d+),'
        r'\s*avg\. length of Repeat:\s*(\d+)'
    )
    re_dr_line   = re.compile(r'^\s*(\d+)\s+([.ACGTNacgtn]+)\s')

    for reg_dir in sorted(results_path.iterdir()):
        if not reg_dir.is_dir():
            continue
        reg_id   = reg_dir.name
        arr_idx  = 0

        for cand_file in ['Bona-Fide_Candidates.txt', 'Possible_Candidates.txt']:
            cand_path = reg_dir / cand_file
            if not cand_path.exists() or cand_path.stat().st_size < 50:
                continue

            category      = 'bona-fide' if 'Bona' in cand_file else 'possible'
            current_arr_id   = None
            current_dr_len   = None
            current_arr_drs  = []

            def flush_array():
                nonlocal current_arr_drs, current_arr_id
                if current_arr_id and current_arr_drs:
                    all_starts = [r['dr_start'] for r in current_arr_drs]
                    all_ends   = [r['dr_end']   for r in current_arr_drs]
                    arrays_rows.append({
                        'reg_id'      : reg_id,
                        'array_id'    : current_arr_id,
                        'arr_start'   : min(all_starts),
                        'arr_end'     : max(all_ends),
                        'n_drs'       : len(current_arr_drs),
                        'dr_consensus': '',
                    })
                    drs_rows.extend(current_arr_drs)
                current_arr_drs = []

            with open(cand_path) as f:
                for line in f:
                    line = line.rstrip()
                    m = re_header.search(line)
                    if m:
                        flush_array()
                        arr_idx       += 1
                        crispr_n       = m.group(1)
                        current_dr_len = int(m.group(5))
                        current_arr_id = f"{reg_id}_{category}_{crispr_n}"
                        current_arr_drs = []
                        continue

                    if current_dr_len is not None:
                        m2 = re_dr_line.match(line)
                        if m2:
                            pos    = int(m2.group(1))
                            dr_end = pos + current_dr_len - 1
                            current_arr_drs.append({
                                'reg_id'  : reg_id,
                                'array_id': current_arr_id,
                                'dr_start': pos,
                                'dr_end'  : dr_end,
                                'dr_len'  : current_dr_len,
                                'dr_seq'  : m2.group(2),
                            })

            flush_array()

    # Deduplicar DRs (Bona-fide puede solapar con Possible)
    df_drs = pd.DataFrame(drs_rows)
    if not df_drs.empty:
        df_drs = df_drs.drop_duplicates(
            subset=['reg_id', 'dr_start', 'dr_end']).reset_index(drop=True)

    logger.info(f'  DRs: {len(df_drs):,}  Arreglos: {len(arrays_rows):,}')
    return df_drs, pd.DataFrame(arrays_rows)


# =============================================================================
# SeqUNet v6
# =============================================================================

def extraer_sequnet(input_dir, logger):
    """
    Construye drs.tsv y arrays.tsv de SeqUNet desde:
      - tabla_real_vs_pred.tsv  (DRs con MATCH: pred_inicio, pred_fin, pred_seq)
      - falsos_positivos.tsv    (DRs FP: pred_inicio, pred_fin, pred_seq)

    El campo 'region' en ambos archivos tiene el formato:
      reg_000006|GCA_000017245.1|CP000746.1|434472-444903|arrays_1
    El arrays_N al final es el identificador del arreglo.
    El reg_id es el primer campo (reg_000006).
    """
    logger.info(f'Extrayendo SeqUNet: {input_dir}')
    input_path = Path(input_dir)

    drs_rows    = []
    arrays_dict = defaultdict(list)  # array_key -> [dr_rows]

    def parse_region_field(region_str):
        parts   = str(region_str).split('|')
        reg_id  = parts[0] if parts else ''
        arr_tag = parts[-1] if len(parts) > 1 else ''
        return reg_id, arr_tag

    # ── MATCH DRs (tabla_real_vs_pred.tsv) ───────────────────────────────────
    tabla_path = input_path / 'tabla_real_vs_pred.tsv'
    if tabla_path.exists():
        tabla = pd.read_csv(tabla_path, sep='\t', dtype=str)
        tabla['pred_inicio'] = pd.to_numeric(tabla['pred_inicio'], errors='coerce')
        tabla['pred_fin']    = pd.to_numeric(tabla['pred_fin'],    errors='coerce')
        match_df = tabla[tabla['estado'] == 'MATCH'].dropna(
            subset=['pred_inicio', 'pred_fin'])

        for _, row in match_df.iterrows():
            reg_id, arr_tag = parse_region_field(row['region'])
            array_id = f"{reg_id}|{arr_tag}"
            dr_row = {
                'reg_id'  : reg_id,
                'array_id': array_id,
                'dr_start': int(row['pred_inicio']),
                'dr_end'  : int(row['pred_fin']),
                'dr_len'  : int(row['pred_largo']) if pd.notna(row.get('pred_largo')) else 0,
                'dr_seq'  : str(row.get('pred_seq', '')),
                'tipo'    : 'MATCH',
            }
            drs_rows.append(dr_row)
            arrays_dict[array_id].append(dr_row)

        logger.info(f'  MATCH DRs: {len(match_df):,}')
    else:
        logger.warning(f'  No encontrado: {tabla_path}')

    # ── FP DRs (falsos_positivos.tsv) ────────────────────────────────────────
    fp_path = input_path / 'falsos_positivos.tsv'
    if fp_path.exists():
        fp_df = pd.read_csv(fp_path, sep='\t', dtype=str)
        fp_df['pred_inicio'] = pd.to_numeric(fp_df['pred_inicio'], errors='coerce')
        fp_df['pred_fin']    = pd.to_numeric(fp_df['pred_fin'],    errors='coerce')
        fp_df = fp_df.dropna(subset=['pred_inicio', 'pred_fin'])

        for _, row in fp_df.iterrows():
            reg_id, arr_tag = parse_region_field(row['region'])
            array_id = f"{reg_id}|{arr_tag}"
            dr_row = {
                'reg_id'  : reg_id,
                'array_id': array_id,
                'dr_start': int(row['pred_inicio']),
                'dr_end'  : int(row['pred_fin']),
                'dr_len'  : int(row['pred_largo']) if pd.notna(row.get('pred_largo')) else 0,
                'dr_seq'  : str(row.get('pred_seq', '')),
                'tipo'    : 'FP',
            }
            drs_rows.append(dr_row)
            arrays_dict[array_id].append(dr_row)

        logger.info(f'  FP DRs: {len(fp_df):,}')
    else:
        logger.warning(f'  No encontrado: {fp_path}')

    # ── Construir arrays ──────────────────────────────────────────────────────
    arrays_rows = []
    for array_id, drs in arrays_dict.items():
        reg_id   = drs[0]['reg_id']
        starts   = [d['dr_start'] for d in drs]
        ends     = [d['dr_end']   for d in drs]
        arrays_rows.append({
            'reg_id'      : reg_id,
            'array_id'    : array_id,
            'arr_start'   : min(starts),
            'arr_end'     : max(ends),
            'n_drs'       : len(drs),
            'dr_consensus': '',
            'n_match'     : sum(1 for d in drs if d['tipo'] == 'MATCH'),
            'n_fp'        : sum(1 for d in drs if d['tipo'] == 'FP'),
        })

    logger.info(f'  DRs totales: {len(drs_rows):,}  Arreglos: {len(arrays_rows):,}')
    return pd.DataFrame(drs_rows), pd.DataFrame(arrays_rows)


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Extrae DRs y arreglos predichos en formato estandarizado'
    )
    parser.add_argument('--tool', required=True,
                        choices=['ccf', 'crisprdetect', 'pilercr',
                                 'crispridentify', 'sequnet'])
    parser.add_argument('--input',   required=True,
                        help='Archivo o directorio de salida de la herramienta')
    parser.add_argument('--out_dir', default='benchmark_extracted')
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_dir / f'{args.tool}_extraccion.log')
    t0 = time.time()

    logger.info('=' * 68)
    logger.info(f'EXTRACCION DE PREDICCIONES - {args.tool.upper()}')
    logger.info('=' * 68)

    if args.tool == 'ccf':
        df_drs, df_arrays = extraer_ccf(args.input, logger)
    elif args.tool == 'crisprdetect':
        df_drs, df_arrays = extraer_crisprdetect(args.input, logger)
    elif args.tool == 'pilercr':
        df_drs, df_arrays = extraer_pilercr(args.input, logger)
    elif args.tool == 'crispridentify':
        df_drs, df_arrays = extraer_crispridentify(args.input, logger)
    elif args.tool == 'sequnet':
        df_drs, df_arrays = extraer_sequnet(args.input, logger)

    # Guardar
    drs_path    = out_dir / f'{args.tool}_drs.tsv'
    arrays_path = out_dir / f'{args.tool}_arrays.tsv'
    df_drs.to_csv(drs_path,    sep='\t', index=False)
    df_arrays.to_csv(arrays_path, sep='\t', index=False)

    elapsed = time.time() - t0
    logger.info(f'\nGuardado:')
    logger.info(f'  {drs_path}    ({len(df_drs):,} DRs)')
    logger.info(f'  {arrays_path} ({len(df_arrays):,} arreglos)')
    logger.info(f'Tiempo: {elapsed:.1f}s')
    logger.info('=' * 68)

    print(f'\n{"="*60}')
    print(f'EXTRACCION COMPLETADA - {args.tool.upper()}')
    print(f'  DRs predichos    : {len(df_drs):,}')
    print(f'  Arreglos predichos: {len(df_arrays):,}')
    print(f'  Archivos en: {out_dir}')
    print(f'{"="*60}\n')


if __name__ == '__main__':
    main()
