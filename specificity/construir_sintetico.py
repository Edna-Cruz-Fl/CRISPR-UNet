#!/usr/bin/env python3
"""
construir_sintetico.py
Construye el conjunto sintetico de arreglos con repeticiones generadas por un
modelo de Markov (control negativo de arquitectura).

DISENO
  Cada secuencia contiene un arreglo con arquitectura de tipo CRISPR cuya
  repeticion NO proviene de un sistema CRISPR: secuencias generadas por un
  modelo de Markov de primer orden (random.fasta de CRF; Wang y Liang, 2017).
    - 4 a 8 copias de la repeticion; la primera copia es la semilla y cada
      copia adicional recibe una sustitucion al azar con probabilidad 0.30
    - espaciadores de 26 a 38 nt y flancos de 2,000 nt, ambos fragmentos de
      los genomas del panel negativo (contigs >= 5 kb, muestreo proporcional
      a la longitud del contig)
  Solo se usan repeticiones de 20 a 55 nt sin bases ambiguas.
  Para cada repeticion usada se calcula la identidad maxima con las
  repeticiones de entrenamiento y validacion de la particion aleatoria, igual
  que en particiones_y_homologia.py (1 - distancia de edicion / longitud de la
  secuencia mas larga, ambas hebras).

VERIFICACION (se detiene si falla)
  - todos los genomas de --lista_genomas existen en --genomas_dir
  - todos los flancos y espaciadores provienen de genomas de la lista
  - ningun fragmento proviene de los ensamblajes de DESCARTADOS

SALIDAS (--out_dir)
  sintetico_neg.fasta, sintetico_neg_masks.fasta (1 = repeticion insertada)
  referencia_repeats_neg.csv, referencia_arrays_neg.csv (formato de calcular_metricas_v4.py)
  id_mapping_neg.tsv
  metadata_sintetico.tsv   una fila por arreglo: repeticion, identidad, andamiaje y
                           origen de flancos y espaciadores (archivo:contig:inicio)
  resumen_construccion.txt

Requiere particiones_y_homologia.py en la misma carpeta (funcion identidad_maxima).

Autora: Edna Cruz
Fecha: 2026-11-19
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from particiones_y_homologia import identidad_maxima

BASES = "ACGT"
GRUPO = "neg"
DESCARTADOS = ["G1_GCF_000223395.1", "G5_GCA_001768355.1", "G5_GCA_001769135.1",
               "G5_GCF_001704495.1", "G5_GCF_001704515.1", "G5_GCF_001767235.1",
               "G7_GCF_000008765.1", "G7_GCF_000283015.1"]


def leer_fasta(ruta):
    regs, cab, partes = [], None, []
    with open(ruta) as fh:
        for linea in fh:
            linea = linea.strip()
            if linea.startswith(">"):
                if cab is not None:
                    regs.append((cab, "".join(partes).upper()))
                cab, partes = linea[1:].split()[0], []
            elif linea:
                partes.append(linea)
    if cab is not None:
        regs.append((cab, "".join(partes).upper()))
    return regs


def drs_entrenamiento(repeats_csv, regiones_tsv, ids):
    reg = pd.read_csv(regiones_tsv, sep="\t")
    reg = reg[reg["region_id"].isin(ids)]
    rep = pd.read_csv(repeats_csv, usecols=["assembly_id", "contig_id", "start", "end", "sequence"])
    rep = rep.merge(reg[["assembly_id", "contig_id", "region_start", "region_end"]],
                    on=["assembly_id", "contig_id"])
    rep = rep[(rep["start"] >= rep["region_start"]) & (rep["end"] <= rep["region_end"])]
    return set(rep["sequence"].str.upper())


class Fondo:
    """Fragmentos aleatorios de genomas reales (solo A, C, G, T)."""

    def __init__(self, rutas, rng):
        self.contigs = []
        for r in rutas:
            for cab, s in leer_fasta(r):
                if len(s) >= 5000:
                    self.contigs.append((Path(r).name, cab, s))
        self.pesos = np.array([len(c[2]) for c in self.contigs], dtype=float)
        self.pesos /= self.pesos.sum()
        self.rng = rng

    def fragmento(self, largo):
        for _ in range(1000):
            i = self.rng.choice(len(self.contigs), p=self.pesos)
            g, cab, s = self.contigs[i]
            ini = int(self.rng.integers(0, len(s) - largo))
            f = s[ini:ini + largo]
            if set(f) <= set(BASES):
                return f, f"{g}:{cab}:{ini + 1}"
        raise RuntimeError("No se encontro un fragmento sin bases ambiguas")


def mutar(dr, prob, rng):
    if rng.random() >= prob:
        return dr
    i = int(rng.integers(len(dr)))
    nueva = rng.choice([b for b in BASES if b != dr[i]])
    return dr[:i] + nueva + dr[i + 1:]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--random", required=True, help="random.fasta de CRF")
    ap.add_argument("--repeats_csv", required=True, help="crispr_repeats_validated.csv")
    ap.add_argument("--regiones", required=True, help="particiones/regiones_genero.tsv")
    ap.add_argument("--train_ids", required=True, help="particiones/aleatoria/train_ids.txt")
    ap.add_argument("--val_ids", required=True, help="particiones/aleatoria/val_ids.txt")
    ap.add_argument("--genomas_dir", required=True)
    ap.add_argument("--lista_genomas", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_arreglos", type=int, default=1000)
    ap.add_argument("--dr_min", type=int, default=20)
    ap.add_argument("--dr_max", type=int, default=55)
    ap.add_argument("--n_drs_min", type=int, default=4)
    ap.add_argument("--n_drs_max", type=int, default=8)
    ap.add_argument("--spacer_min", type=int, default=26)
    ap.add_argument("--spacer_max", type=int, default=38)
    ap.add_argument("--flanco", type=int, default=2000)
    ap.add_argument("--prob_mutacion", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    resumen = []

    def log(t=""):
        print(t, flush=True)
        resumen.append(t)

    # Lista de genomas del panel: existencia y ausencia de ensamblajes descartados
    lista = [l.strip() for l in open(a.lista_genomas) if l.strip()]
    faltan = [g for g in lista if not (Path(a.genomas_dir) / g).exists()]
    en_lista_desc = [g for g in lista if any(g.startswith(d) for d in DESCARTADOS)]
    if faltan or en_lista_desc:
        raise SystemExit(f"ERROR lista de genomas | faltan: {faltan} | descartados: {en_lista_desc}")
    log(f"Lista de genomas: {len(lista)} archivos, todos presentes; ningun ensamblaje descartado")

    # Repeticiones de Markov
    seqs = sorted({s for _, s in leer_fasta(a.random)})
    ok = [s for s in seqs if a.dr_min <= len(s) <= a.dr_max and set(s) <= set(BASES)]
    log(f"Repeticiones de Markov: {len(seqs):,} unicas; {len(ok):,} de "
        f"{a.dr_min}-{a.dr_max} nt sin bases ambiguas")
    idx = rng.choice(len(ok), size=a.n_arreglos, replace=False)
    semillas = [ok[i] for i in idx]

    # Identidad con entrenamiento + validacion (particion aleatoria)
    ids = set(Path(a.train_ids).read_text().split()) | set(Path(a.val_ids).read_text().split())
    ref = drs_entrenamiento(a.repeats_csv, a.regiones, ids)
    ident = identidad_maxima(sorted(set(semillas)), ref)
    log(f"Repeticiones unicas de entrenamiento y validacion: {len(ref):,}")

    # Fondo genomico (panel negativo)
    fondo = Fondo([str(Path(a.genomas_dir) / g) for g in lista], rng)
    n_gen_fondo = len({c[0] for c in fondo.contigs})
    log(f"Fondo genomico: {len(lista)} genomas en la lista, {n_gen_fondo} con contigs >= 5 kb, "
        f"{len(fondo.contigs):,} contigs, {sum(len(c[2]) for c in fondo.contigs) / 1e6:,.1f} Mbp")

    seqs_out, masks_out, reps_out, arrs_out, mapa, meta = [], [], [], [], [], []
    for i, semilla in enumerate(semillas, 1):
        sid = f"{GRUPO}_{i:05d}"
        n = int(rng.integers(a.n_drs_min, a.n_drs_max + 1))
        flanco_izq, orig_izq = fondo.fragmento(a.flanco)
        flanco_der, orig_der = fondo.fragmento(a.flanco)
        esp = [fondo.fragmento(int(rng.integers(a.spacer_min, a.spacer_max + 1))) for _ in range(n - 1)]
        partes, reps, pos = [flanco_izq], [], len(flanco_izq)
        for k in range(n):
            dr = semilla if k == 0 else mutar(semilla, a.prob_mutacion, rng)
            reps.append((pos + 1, pos + len(dr), dr))
            partes.append(dr)
            pos += len(dr)
            if k < n - 1:
                partes.append(esp[k][0])
                pos += len(esp[k][0])
        partes.append(flanco_der)
        seq = "".join(partes)
        mask = np.zeros(len(seq), dtype=np.uint8)
        for s, e, _ in reps:
            mask[s - 1:e] = 1
        seqs_out.append((sid, seq))
        masks_out.append((sid, "".join(map(str, mask))))
        for s, e, dr in reps:
            reps_out.append(dict(assembly_id=f"sintetico_{GRUPO}", contig_id=sid, start=s,
                                 end=e, length=e - s + 1, sequence=dr))
        arrs_out.append(dict(assembly_id=f"sintetico_{GRUPO}", contig_id=sid,
                             start=reps[0][0], end=reps[-1][1]))
        mapa.append(dict(reg_clean=sid, reg_original=sid, assembly_id=f"sintetico_{GRUPO}",
                         contig_id=sid, reg_start=1, reg_end=len(seq), arrays_tag="arrays_1",
                         coords=f"1-{len(seq)}", largo_bp=len(seq)))
        meta.append(dict(id=sid, semilla=semilla, largo_dr=len(semilla), identidad_max=ident[semilla],
                         n_drs=n, arreglo_inicio=reps[0][0], arreglo_fin=reps[-1][1],
                         largo_seq=len(seq), flanco_izq=orig_izq, flanco_der=orig_der,
                         espaciadores=";".join(o for _, o in esp)))

    # Verificacion del origen de todos los fragmentos
    md = pd.DataFrame(meta)
    origenes = list(md["flanco_izq"]) + list(md["flanco_der"]) + \
        [o for e in md["espaciadores"] for o in e.split(";") if o]
    genomas_usados = pd.Series([o.split(":")[0] for o in origenes])
    fuera = sorted(set(genomas_usados) - set(lista))
    desc = sorted({g for g in genomas_usados if any(g.startswith(d) for d in DESCARTADOS)})
    if fuera or desc:
        raise SystemExit(f"ERROR origen de fragmentos | fuera de la lista: {fuera} | descartados: {desc}")
    log(f"Verificacion: {len(origenes):,} fragmentos (flancos y espaciadores) de "
        f"{genomas_usados.nunique()} genomas; fuera de la lista: 0; ensamblajes descartados: 0")

    with open(out / f"sintetico_{GRUPO}.fasta", "w") as f:
        f.writelines(f">{i}\n{s}\n" for i, s in seqs_out)
    with open(out / f"sintetico_{GRUPO}_masks.fasta", "w") as f:
        f.writelines(f">{i}\n{m}\n" for i, m in masks_out)
    pd.DataFrame(reps_out).to_csv(out / f"referencia_repeats_{GRUPO}.csv", index=False)
    pd.DataFrame(arrs_out).to_csv(out / f"referencia_arrays_{GRUPO}.csv", index=False)
    pd.DataFrame(mapa).to_csv(out / f"id_mapping_{GRUPO}.tsv", sep="\t", index=False)
    md.to_csv(out / "metadata_sintetico.tsv", sep="\t", index=False, float_format="%.4f")

    log(f"Arreglos: {len(md):,} | secuencia total {md['largo_seq'].sum() / 1e6:.2f} Mbp | "
        f"longitud mediana {md['largo_seq'].median():,.0f} nt")
    log(f"Copias por arreglo: " + ", ".join(f"{k}: {v}" for k, v in
                                            md["n_drs"].value_counts().sort_index().items()))
    log(f"Longitud de la repeticion: mediana {md['largo_dr'].median():.0f} nt "
        f"(intervalo {md['largo_dr'].min()}-{md['largo_dr'].max()})")
    log(f"Identidad maxima con el entrenamiento: mediana {md['identidad_max'].median():.3f}, "
        f"maxima {md['identidad_max'].max():.3f}")
    (out / "resumen_construccion.txt").write_text("\n".join(resumen) + "\n")


if __name__ == "__main__":
    main()
