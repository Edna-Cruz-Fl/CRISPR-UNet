#!/usr/bin/env python3
"""
preparar_benchmark_fasta.py
===============================================================================
Genera el FASTA de prueba con headers limpios para el benchmarking contra
CCF, PILER-CR, CRISPRDetect y CRISPRidentify, y su tabla de mapeo completa.

PROBLEMA QUE RESUELVE:
  El archivo test_sequences.fasta tiene headers con '|' que rompen CCF y
  CRISPRDetect. Este script genera un FASTA con headers simples (reg_ID)
  y una tabla de mapeo que permite reconstruir la metadata completa para
  el parseo posterior de resultados.

ENTRADAS:
  --test_fasta    test_sequences.fasta (headers originales)
  --test_masks    test_masks.fasta (mismo orden que test_fasta)
  --out_dir       directorio de salida

SALIDAS:
  test_sequences_clean.fasta   FASTA con headers limpios: >reg_000006
  test_masks_clean.fasta       Mascaras con mismos headers limpios
  id_mapping.tsv               Mapeo: reg_clean | reg_original | assembly_id
                               | contig_id | reg_start | reg_end | arrays_tag
  benchmark_info.txt           Resumen del dataset de benchmarking

FORMATO DEL HEADER ORIGINAL:
  >reg_000006|GCA_000017245.1|CP000746.1|434472-444903|arrays_1
  campo 0: reg_id (reg_000006)
  campo 1: assembly_id (GCA_000017245.1)
  campo 2: contig_id (CP000746.1)
  campo 3: coordenadas (434472-444903)
  campo 4: arrays_tag (arrays_1)

USO:
  python preparar_benchmark_fasta.py \\
      --test_fasta /ruta/test_sequences.fasta \\
      --test_masks /ruta/test_masks.fasta \\
      --out_dir    /ruta/benchmark_results

Autor: Edna Cruz / SeqUNet v6 pipeline - IBt UNAM
Fecha: 2026-06-04 (actualizado 2026-10-12: resumen sin valores fijos, mascaras 0/1/2)
"""

import argparse
import logging
import time
from pathlib import Path

import pandas as pd


def setup_logging(log_path):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def parsear_header(header_line: str) -> dict:
    """
    Parsea el header original y devuelve un dict con sus campos.
    Header: >reg_000006|GCA_000017245.1|CP000746.1|434472-444903|arrays_1
    """
    raw = header_line.lstrip('>').strip()
    campos = raw.split('|')
    reg_id      = campos[0] if len(campos) > 0 else raw
    assembly_id = campos[1] if len(campos) > 1 else ''
    contig_id   = campos[2] if len(campos) > 2 else ''
    coords      = campos[3] if len(campos) > 3 else ''
    arrays_tag  = campos[4] if len(campos) > 4 else ''

    reg_start, reg_end = '', ''
    if '-' in coords:
        parts = coords.split('-')
        if len(parts) == 2:
            reg_start, reg_end = parts[0].strip(), parts[1].strip()

    return {
        'reg_clean'    : reg_id,
        'reg_original' : raw,
        'assembly_id'  : assembly_id,
        'contig_id'    : contig_id,
        'reg_start'    : reg_start,
        'reg_end'      : reg_end,
        'arrays_tag'   : arrays_tag,
        'coords'       : coords,
    }


def procesar_fasta(fasta_path: str, out_path: str, logger,
                   generar_mapeo: bool = False):
    """
    Lee un FASTA, limpia los headers y escribe el FASTA limpio.
    Si generar_mapeo=True, devuelve lista de dicts con el mapeo.
    """
    mapeo = []
    n_seqs = 0
    n_duplicados = 0
    ids_vistos = set()
    largo_total = 0

    with open(out_path, 'w') as fout:
        header_actual = None
        seq_parts = []

        def flush(hdr, parts):
            nonlocal n_seqs, n_duplicados, largo_total
            if hdr is None:
                return
            parsed = parsear_header(hdr)
            clean_id = parsed['reg_clean']

            if clean_id in ids_vistos:
                logger.warning(f'Header duplicado: {clean_id}')
                n_duplicados += 1
                return
            ids_vistos.add(clean_id)

            seq = ''.join(parts)
            largo_total += len(seq)

            # Escribir header limpio
            fout.write(f'>{clean_id}\n')
            for i in range(0, len(seq), 70):
                fout.write(seq[i:i+70] + '\n')

            if generar_mapeo:
                parsed['largo_bp'] = len(seq)
                mapeo.append(parsed)
            n_seqs += 1

        with open(fasta_path) as f:
            for line in f:
                line = line.rstrip()
                if line.startswith('>'):
                    flush(header_actual, seq_parts)
                    header_actual = line
                    seq_parts = []
                else:
                    seq_parts.append(line)
        flush(header_actual, seq_parts)

    return mapeo, n_seqs, n_duplicados, largo_total


def main():
    parser = argparse.ArgumentParser(
        description='Prepara FASTA limpio para benchmarking de herramientas CRISPR'
    )
    parser.add_argument('--test_fasta', required=True,
                        help='test_sequences.fasta con headers originales')
    parser.add_argument('--test_masks', required=True,
                        help='test_masks.fasta con headers originales')
    parser.add_argument('--out_dir', default='benchmark_results',
                        help='Directorio de salida')
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(out_dir / 'preparacion_benchmark.log')
    t0 = time.time()

    logger.info('=' * 68)
    logger.info('PREPARACION DEL DATASET DE BENCHMARKING')
    logger.info('=' * 68)
    logger.info(f'  test_fasta : {args.test_fasta}')
    logger.info(f'  test_masks : {args.test_masks}')
    logger.info(f'  out_dir    : {out_dir}')

    # ------------------------------------------------------------------
    # 1. Procesar test_sequences.fasta -> test_sequences_clean.fasta
    # ------------------------------------------------------------------
    logger.info('\nProcesando test_sequences.fasta...')
    fasta_clean = out_dir / 'test_sequences_clean.fasta'
    mapeo, n_seqs, n_dup, largo_total = procesar_fasta(
        args.test_fasta, str(fasta_clean),
        logger, generar_mapeo=True
    )
    logger.info(f'  Secuencias procesadas : {n_seqs:,}')
    logger.info(f'  Duplicados encontrados: {n_dup:,}')
    logger.info(f'  Nucleotidos totales   : {largo_total:,} bp')

    # ------------------------------------------------------------------
    # 2. Procesar test_masks.fasta -> test_masks_clean.fasta
    # ------------------------------------------------------------------
    logger.info('\nProcesando test_masks.fasta...')
    masks_clean = out_dir / 'test_masks_clean.fasta'
    _, n_masks, _, _ = procesar_fasta(
        args.test_masks, str(masks_clean),
        logger, generar_mapeo=False
    )
    logger.info(f'  Mascaras procesadas   : {n_masks:,}')
    # Conteo de DR (tramos de 1) y posiciones excluidas (2) en las mascaras
    n_drs_ref, pos_dr, pos_excl = 0, 0, 0
    with open(masks_clean) as fm:
        mascara = []
        for line in list(fm) + ['>fin']:
            if line.startswith('>'):
                m = ''.join(mascara)
                n_drs_ref += sum(1 for i, c in enumerate(m)
                                 if c == '1' and (i == 0 or m[i - 1] != '1'))
                pos_dr += m.count('1')
                pos_excl += m.count('2')
                mascara = []
            else:
                mascara.append(line.strip())
    logger.info(f'  DR de referencia      : {n_drs_ref:,} | posiciones DR {pos_dr:,} | '
                f'excluidas {pos_excl:,}')

    # Verificar consistencia
    if n_seqs != n_masks:
        logger.warning(f'INCONSISTENCIA: {n_seqs} secuencias vs {n_masks} mascaras')
    else:
        logger.info(f'  Consistencia OK: {n_seqs} secuencias == {n_masks} mascaras')

    # ------------------------------------------------------------------
    # 3. Guardar tabla de mapeo
    # ------------------------------------------------------------------
    logger.info('\nGuardando tabla de mapeo...')
    mapeo_path = out_dir / 'id_mapping.tsv'
    df_mapeo = pd.DataFrame(mapeo, columns=[
        'reg_clean', 'reg_original', 'assembly_id', 'contig_id',
        'reg_start', 'reg_end', 'arrays_tag', 'coords', 'largo_bp'
    ])
    df_mapeo.to_csv(mapeo_path, sep='\t', index=False)
    logger.info(f'  Guardado: {mapeo_path}')
    logger.info(f'  Filas en mapeo: {len(df_mapeo):,}')

    # Estadisticas del mapeo
    genomas_unicos = df_mapeo['assembly_id'].nunique()
    contigs_unicos = df_mapeo['contig_id'].nunique()
    largo_medio    = df_mapeo['largo_bp'].astype(float).mean()
    largo_min      = df_mapeo['largo_bp'].astype(float).min()
    largo_max      = df_mapeo['largo_bp'].astype(float).max()

    # ------------------------------------------------------------------
    # 4. Escribir resumen del dataset
    # ------------------------------------------------------------------
    elapsed = time.time() - t0
    resumen_path = out_dir / 'benchmark_info.txt'
    with open(resumen_path, 'w') as f:
        sep = '=' * 68
        f.write(f'{sep}\n')
        f.write('  DATASET DE BENCHMARKING - CRISPR-UNet vs herramientas CRISPR\n')
        f.write(f'{sep}\n\n')

        f.write('DESCRIPCION\n')
        f.write(f'  Conjunto de prueba: {args.test_fasta}\n')
        f.write('  Regiones genomicas recortadas alrededor de loci CRISPR-Cas\n')
        f.write('  anotados en Makarova et al. 2025 (Data_File_8), con 2,000 nt\n')
        f.write('  de padding upstream y 8,000 nt downstream.\n\n')

        f.write('ESTADISTICAS DEL DATASET\n')
        f.write(f'  Regiones totales      : {n_seqs:,}\n')
        f.write(f'  Genomas unicos        : {genomas_unicos:,}\n')
        f.write(f'  Contigs unicos        : {contigs_unicos:,}\n')
        f.write(f'  Nucleotidos totales   : {largo_total:,} bp '
                f'({largo_total/1e6:.1f} Mbp)\n')
        f.write(f'  Largo medio/region    : {largo_medio:,.0f} bp\n')
        f.write(f'  Largo min/max         : {largo_min:.0f} / {largo_max:.0f} bp\n\n')

        f.write('GROUND TRUTH\n')
        f.write('  Archivo: test_masks_clean.fasta\n')
        f.write('  Formato: mascara por region (1 = DR, 0 = fondo, 2 = excluida)\n')
        f.write(f'  DR de referencia (tramos de 1): {n_drs_ref:,}\n')
        f.write(f'  Posiciones DR: {pos_dr:,} | posiciones excluidas: {pos_excl:,}\n\n')

        f.write('HERRAMIENTAS\n')
        f.write('  Parametros y recursos: ver run_herramientas_benchmark.py y\n')
        f.write('  recursos_<herramienta>.json en la carpeta de cada corrida.\n')
        f.write('\nARCHIVOS GENERADOS\n')
        f.write(f'  test_sequences_clean.fasta  FASTA con headers limpios (reg_XXXXXX)\n')
        f.write(f'  test_masks_clean.fasta      Mascaras con headers limpios\n')
        f.write(f'  id_mapping.tsv              Mapeo ID limpio -> metadata completa\n')
        f.write(f'  benchmark_info.txt          Este archivo\n\n')

        f.write(f'Tiempo de preparacion: {elapsed:.1f}s\n')
        f.write(f'{sep}\n')

    logger.info(f'\n  Resumen guardado: {resumen_path}')
    logger.info(f'  Tiempo total: {elapsed:.1f}s')
    logger.info('=' * 68)

    with open(resumen_path) as f:
        print(f.read())


if __name__ == '__main__':
    main()
