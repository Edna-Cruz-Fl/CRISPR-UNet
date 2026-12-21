#!/usr/bin/env python3
"""
pilercr_ids_cortos.py
Vuelve a correr PILER-CR en las muestras cuyos nombres de contig superan los
16 caracteres, usando identificadores cortos, y devuelve la salida con los
nombres originales.

POR QUE
  PILER-CR recorta la etiqueta de cada secuencia a 16 caracteres, tambien en la
  seccion de detalle de la que se leen los arreglos. En las cinco muestras de
  MCPOMS los contigs se llaman Meta_Normal03_36_se, asi que la etiqueta queda en
  Meta_Normal03_36, que es prefijo de 1,111 contigs distintos
  (Meta_Normal03_36_se, Meta_Normal03_360_se, Meta_Normal03_3600_se, ...): el
  nombre recortado ya no identifica el contig. En S201, S329, S2817, 17DM y 4DM
  los nombres caben en 16 caracteres y no hay problema.
  Es la misma razon por la que el resto del manuscrito usa identificadores
  cortos (sq_XXXXXX en preparar_secuencias.py).

QUE HACE, por muestra
  1. Escribe <etiqueta>_short.fasta con identificadores pc000001, pc000002, ...
     (8 caracteres) y mapa_<etiqueta>.tsv con id_corto y nombre original. La
     secuencia no se toca.
  2. Corre pilercr -in ... -out ... -noinfo -minarray 3, los mismos parametros
     de run_pilercr_metagenomica.py.
  3. Reescribe las etiquetas de la salida a los nombres originales, de modo que
     extraer_predicciones_metagenomica.py la lea sin cambios.

Con --solo_preparar hace 1 y se detiene. Con --salida_previa reescribe una
salida que ya existe (paso 3 solo).

USO
  conda activate piler
  python pilercr_ids_cortos.py --muestras normal03 normal05 normal10 obese02 obese10 \\
      --fasta_dir /home/ecruzf/crispr_resnet/metagenomic_dataset \\
      --out_dir   /home/ecruzf/crispr_resnet/metagenomica/pilercr_ids_cortos

Autora: Edna Cruz
Fecha: 2026-12-15
"""

import argparse
import os
import re
import subprocess
import sys
import time

MUESTRAS = {
    "s201": "S201_contigs_pe.fasta",
    "s329": "S329_contigs_pe.fasta",
    "s2817": "S2817_contigs_pe.fasta",
    "normal03": "Meta_Normal03_contigs_pe.fasta",
    "normal05": "Meta_Normal05_contigs_pe.fasta",
    "normal10": "Meta_Normal10_contigs_pe.fasta",
    "obese02": "Meta_Obese02_contigs_pe.fasta",
    "obese10": "Meta_Obese10_contigs_pe.fasta",
    "17dm": "17DM_contigs_pe.fasta",
    "4dm": "4DM_contigs_pe.fasta",
}
LARGO_MAX_PILERCR = 16


def renombrar(fasta_in, fasta_out, mapa_out):
    """Copia el FASTA con identificadores pcNNNNNN y escribe el mapa."""
    n = 0
    recortables = 0
    with open(fasta_in) as fi, open(fasta_out, "w") as fo, open(mapa_out, "w") as fm:
        fm.write("id_corto\tnombre_original\n")
        for linea in fi:
            if linea.startswith(">"):
                original = linea[1:].strip()
                corto = f"pc{n + 1:06d}"
                n += 1
                if len(original.split()[0]) > LARGO_MAX_PILERCR:
                    recortables += 1
                fm.write(f"{corto}\t{original}\n")
                fo.write(f">{corto}\n")
            else:
                fo.write(linea)
    return n, recortables


def correr_pilercr(fasta, salida, binario):
    cmd = f"{binario} -in {fasta} -out {salida} -noinfo -minarray 3"
    print(f"    {cmd}")
    t0 = time.time()
    proc = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    dur = time.time() - t0
    if proc.returncode != 0:
        print(proc.stdout)
    return proc.returncode, dur


def traducir(salida_in, salida_out, mapa_path):
    """Devuelve los nombres originales a las etiquetas de la salida."""
    mapa = {}
    with open(mapa_path) as fh:
        next(fh)
        for linea in fh:
            corto, original = linea.rstrip("\n").split("\t", 1)
            mapa[corto] = original
    patron = re.compile(r"pc\d{6}")
    cuenta = {"cambiados": 0, "sin_mapa": 0}

    def reemplazo(coincidencia):
        corto = coincidencia.group(0)
        if corto in mapa:
            cuenta["cambiados"] += 1
            return mapa[corto]
        cuenta["sin_mapa"] += 1
        return corto

    with open(salida_in) as fi, open(salida_out, "w") as fo:
        for linea in fi:
            fo.write(patron.sub(reemplazo, linea))
    return cuenta["cambiados"], cuenta["sin_mapa"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--muestras", nargs="+", required=True, help=f"Claves: {sorted(MUESTRAS)}")
    ap.add_argument("--fasta_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pilercr", default="pilercr", help="Ejecutable de PILER-CR")
    ap.add_argument("--solo_preparar", action="store_true",
                    help="Escribe el FASTA renombrado y el mapa, sin correr PILER-CR")
    ap.add_argument("--salida_previa", help="Traduce una salida que ya existe y termina "
                                            "(requiere una sola muestra)")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    for m in a.muestras:
        if m not in MUESTRAS:
            print(f"Muestra desconocida: {m}")
            return 1

    if a.salida_previa:
        if len(a.muestras) != 1:
            print("--salida_previa requiere una sola muestra")
            return 1
        m = a.muestras[0]
        mapa = os.path.join(a.out_dir, f"mapa_{m}.tsv")
        destino = os.path.join(a.out_dir, f"pilercr_{m}.txt")
        cambiados, sin_mapa = traducir(a.salida_previa, destino, mapa)
        print(f"  {m}: {cambiados:,} lineas traducidas, {sin_mapa:,} etiquetas sin mapa")
        print(f"  Escrito: {destino}")
        return 0

    resumen = []
    for m in a.muestras:
        ruta = os.path.join(a.fasta_dir, MUESTRAS[m])
        if not os.path.exists(ruta):
            print(f"  FASTA no encontrado: {ruta}")
            return 1
        print(f"\n  {m} ({MUESTRAS[m]})")
        fasta_corto = os.path.join(a.out_dir, f"{m}_short.fasta")
        mapa = os.path.join(a.out_dir, f"mapa_{m}.tsv")
        n, recortables = renombrar(ruta, fasta_corto, mapa)
        print(f"    {n:,} contigs; {recortables:,} con nombre de mas de "
              f"{LARGO_MAX_PILERCR} caracteres")
        if a.solo_preparar:
            resumen.append((m, n, recortables, None, None))
            continue
        cruda = os.path.join(a.out_dir, f"pilercr_{m}_short.txt")
        ret, dur = correr_pilercr(fasta_corto, cruda, a.pilercr)
        if ret != 0:
            print(f"    PILER-CR termino con codigo {ret}; se detiene")
            return 1
        destino = os.path.join(a.out_dir, f"pilercr_{m}.txt")
        cambiados, sin_mapa = traducir(cruda, destino, mapa)
        print(f"    PILER-CR: {dur / 60:.1f} min | {cambiados:,} lineas traducidas, "
              f"{sin_mapa:,} etiquetas sin mapa")
        print(f"    Salida con nombres originales: {destino}")
        resumen.append((m, n, recortables, dur, cambiados))

    print("\n" + "=" * 70)
    for m, n, rec, dur, cam in resumen:
        t = f"{dur / 60:.1f} min" if dur else "no se corrio"
        print(f"  {m:10s} contigs {n:8,}  nombres largos {rec:8,}  PILER-CR {t}")
    print("=" * 70)
    print("Siguiente: apuntar PILERCR_BASE de extraer_predicciones_metagenomica.py")
    print("a este directorio, o copiar pilercr_<muestra>.txt donde esa ruta espera,")
    print("y volver a extraer las predicciones de PILER-CR.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
