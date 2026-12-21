#!/usr/bin/env python3
"""
Particiones del dataset CRISPR-UNet y analisis de homologia de DR
(comentario 3 del arbitraje).

Particiones (todas a nivel de region; listas de identificadores guardadas):
  aleatoria : prueba = el conjunto de prueba original (division aleatoria por
              region, semilla 42). Validacion = 10 % aleatorio del
              entrenamiento (semilla 42).
  genero    : prueba ~20 % y validacion ~10 % del entrenamiento, por genero:
              todas las regiones de un genero quedan en un solo conjunto.
              En validacion ningun genero puede ocupar mas del 5 %.

Homologia: para cada DR de prueba se calcula la identidad maxima con
cualquier DR de entrenamiento o validacion (ambas hebras), definida como
1 - distancia de edicion / longitud de la secuencia mas larga
(rapidfuzz, Levenshtein normalizado).

Input:
  --sequences   extracted_regions_oneline.fasta  (salida de generate_crispr_masks_dataset.py)
  --masks       crispr_masks.fasta               (idem)
  --repeats-csv crispr_repeats_validated.csv
  --makarova    crispr_arrays_extracted.csv      (organismo por ensamblaje)
  --test-orig   test_sequences.fasta de la division original
  --output-dir  directorio de salida
  --write-fasta escribir train/val/test (secuencias y mascaras) por particion

Requiere: pip install rapidfuzz

Autor: Edna Cruz
Fecha: 2026-10-11
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

SEMILLA = 42
FRAC_TEST = 0.20
FRAC_VAL = 0.10
MAX_FRAC_GRUPO_VAL = 0.05   # ningun genero puede ocupar >5 % de la validacion
COMPLEMENTO = str.maketrans("ACGTN", "TGCAN")
BLOQUE = 500


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def leer_encabezados(ruta):
    filas = []
    with open(ruta) as fh:
        for linea in fh:
            if linea.startswith(">"):
                p = linea[1:].strip().split("|")
                ini, fin = (int(x) for x in p[3].split("-"))
                filas.append({"region_id": p[0], "assembly_id": p[1],
                              "contig_id": p[2], "region_start": ini,
                              "region_end": fin, "largo": fin - ini + 1})
    return pd.DataFrame(filas)


def genero(organismo):
    """Primer token del nombre; 'Candidatus X' se conserva completo."""
    if not isinstance(organismo, str) or not organismo:
        return "desconocido"
    t = organismo.replace("[", "").replace("]", "").split("_")
    if t[0] == "Candidatus" and len(t) > 1:
        return f"Candidatus {t[1]}"
    return t[0]


def dividir_por_grupo(df, frac, semilla, max_frac_grupo=None):
    """Elige grupos completos al azar hasta acercarse a frac del total de regiones.

    max_frac_grupo: si se indica, un grupo solo puede entrar al conjunto si su
    tamano es <= max_frac_grupo * tamano objetivo (evita que un genero domine).
    """
    rng = np.random.RandomState(semilla)
    tam = df.groupby("genero").size()
    grupos = tam.index.to_numpy().copy()
    rng.shuffle(grupos)
    objetivo = frac * len(df)
    tope = max_frac_grupo * objetivo if max_frac_grupo else np.inf
    elegidos, acumulado = set(), 0
    for g in grupos:
        if acumulado >= objetivo:
            break
        if tam[g] <= tope and acumulado + tam[g] <= objetivo * 1.02:
            elegidos.add(g)
            acumulado += tam[g]
    return set(df.loc[df["genero"].isin(elegidos), "region_id"])


def revcomp(s):
    return s.translate(COMPLEMENTO)[::-1]


def identidad_maxima(consultas, referencia):
    """Identidad maxima de cada consulta contra la referencia (ambas hebras)."""
    ref = list(referencia)
    ref_set = set(ref)
    choices = ref + [revcomp(s) for s in ref]
    choices_set = set(choices)
    resultado = {}
    pendientes = []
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
    del ref_set
    return resultado


def escribir_fasta_particion(seq_path, mask_path, asignacion, carpeta):
    carpeta.mkdir(parents=True, exist_ok=True)
    salidas = {}
    for conj in ["train", "val", "test"]:
        salidas[conj] = (open(carpeta / f"{conj}_sequences.fasta", "w"),
                         open(carpeta / f"{conj}_masks.fasta", "w"))
    with open(seq_path) as fs, open(mask_path) as fm:
        while True:
            hs, s = fs.readline(), fs.readline()
            hm, m = fm.readline(), fm.readline()
            if not hs:
                break
            rid = hs[1:].split("|")[0].strip()
            assert rid == hm[1:].split("|")[0].strip(), f"Desfase en {rid}"
            conj = asignacion[rid]
            salidas[conj][0].write(hs + s)
            salidas[conj][1].write(hm + m)
    for a, b in salidas.values():
        a.close()
        b.close()


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--repeats-csv", required=True)
    ap.add_argument("--makarova", required=True)
    ap.add_argument("--test-orig", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--write-fasta", action="store_true")
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    resumen = []

    def log(t=""):
        print(t)
        resumen.append(t)

    # Regiones y genero
    reg = leer_encabezados(args.sequences)
    mak = pd.read_csv(args.makarova, usecols=["assembly_id", "organism"])
    org = mak.drop_duplicates("assembly_id").set_index("assembly_id")["organism"]
    reg["organismo"] = reg["assembly_id"].map(org)
    reg["genero"] = reg["organismo"].map(genero)
    reg.to_csv(out / "regiones_genero.tsv", sep="\t", index=False)

    # DR por region
    drs = pd.read_csv(args.repeats_csv,
                      usecols=["assembly_id", "contig_id", "start", "end", "sequence"])
    drs["sequence"] = drs["sequence"].str.upper()
    drs = drs.merge(reg[["region_id", "assembly_id", "contig_id",
                         "region_start", "region_end"]],
                    on=["assembly_id", "contig_id"])
    drs = drs[(drs["start"] >= drs["region_start"]) & (drs["end"] <= drs["region_end"])]
    drs = drs[["region_id", "start", "end", "sequence"]]

    log("=" * 70)
    log("PARTICIONES Y HOMOLOGIA DE DR")
    log("=" * 70)
    log(f"Regiones: {len(reg):,}   DR: {len(drs):,}   "
        f"DR unicas: {drs['sequence'].nunique():,}   Generos: {reg['genero'].nunique():,}")
    log("Generos con mas regiones: " + ", ".join(
        f"{g} ({n})" for g, n in reg["genero"].value_counts().head(8).items()))
    log(f"Regiones sin organismo: {(reg['genero'] == 'desconocido').sum():,}")

    # ---------------- Particion aleatoria ----------------
    test_orig = set(leer_encabezados(args.test_orig)["region_id"])
    resto = reg.loc[~reg["region_id"].isin(test_orig), "region_id"].to_numpy().copy()
    rng = np.random.RandomState(SEMILLA)
    rng.shuffle(resto)
    n_val = int(round(FRAC_VAL * len(resto)))
    asign_aleat = {r: "test" for r in test_orig}
    asign_aleat.update({r: "val" for r in resto[:n_val]})
    asign_aleat.update({r: "train" for r in resto[n_val:]})

    # ---------------- Particion por genero ----------------
    test_gen = dividir_por_grupo(reg, FRAC_TEST, SEMILLA)
    resto_df = reg[~reg["region_id"].isin(test_gen)]
    val_gen = dividir_por_grupo(resto_df, FRAC_VAL, SEMILLA,
                                max_frac_grupo=MAX_FRAC_GRUPO_VAL)
    asign_gen = {r: "test" for r in test_gen}
    asign_gen.update({r: "val" for r in val_gen})
    asign_gen.update({r: "train" for r in resto_df["region_id"] if r not in val_gen})

    for nombre, asign in [("aleatoria", asign_aleat), ("genero", asign_gen)]:
        carpeta = out / nombre
        carpeta.mkdir(exist_ok=True)
        reg["conjunto"] = reg["region_id"].map(asign)
        assert reg["conjunto"].notna().all(), f"Regiones sin asignar en {nombre}"
        for conj in ["train", "val", "test"]:
            ids = reg.loc[reg["conjunto"] == conj, "region_id"]
            (carpeta / f"{conj}_ids.txt").write_text("\n".join(ids) + "\n")

        log(f"\n--- PARTICION: {nombre.upper()} ---")
        drs["conjunto"] = drs["region_id"].map(asign)
        for conj in ["train", "val", "test"]:
            r = reg[reg["conjunto"] == conj]
            log(f"  {conj:<5} regiones {len(r):>6,} ({100 * len(r) / len(reg):5.1f} %)  "
                f"{r['largo'].sum() / 1e6:7.1f} Mbp  "
                f"DR {(drs['conjunto'] == conj).sum():>8,}  generos {r['genero'].nunique():>5,}")
        gen_tr = set(reg.loc[reg["conjunto"] != "test", "genero"])
        gen_te = set(reg.loc[reg["conjunto"] == "test", "genero"])
        reg_te = reg[reg["conjunto"] == "test"]
        log(f"  Generos de prueba presentes en train/val: {len(gen_te & gen_tr):,} de {len(gen_te):,}")
        for conj in ["train", "val", "test"]:
            vc = reg.loc[reg["conjunto"] == conj, "genero"].value_counts()
            n = vc.sum()
            log(f"  Generos principales en {conj}: " + ", ".join(
                f"{g} {100 * k / n:.1f} %" for g, k in vc.head(5).items()))
        log(f"  Regiones de prueba de esos generos: "
            f"{reg_te['genero'].isin(gen_tr).sum():,} de {len(reg_te):,}")

        # Homologia
        ref = set(drs.loc[drs["conjunto"] != "test", "sequence"])
        dt = drs[drs["conjunto"] == "test"].copy()
        ident = identidad_maxima(sorted(set(dt["sequence"])), ref)
        dt["identidad_max"] = dt["sequence"].map(ident)
        dt.to_csv(carpeta / "identidad_dr_test.tsv", sep="\t", index=False)

        uni = pd.Series(ident)
        log(f"  DR de prueba: {len(dt):,} ({len(uni):,} unicas) frente a {len(ref):,} unicas de train/val")
        for etiqueta, cond_o, cond_u in [
            ("identidad = 1.00", dt["identidad_max"] == 1.0, uni == 1.0),
            ("identidad >= 0.90", dt["identidad_max"] >= 0.9, uni >= 0.9),
            ("identidad >= 0.80", dt["identidad_max"] >= 0.8, uni >= 0.8),
            ("identidad <  0.80", dt["identidad_max"] < 0.8, uni < 0.8),
        ]:
            log(f"    {etiqueta}: {100 * cond_o.mean():6.2f} % de las DR   "
                f"{100 * cond_u.mean():6.2f} % de las secuencias unicas")
        max_reg = dt.groupby("region_id")["identidad_max"].max()
        log(f"  Regiones de prueba cuya DR mas similar tiene identidad < 0.90: "
            f"{(max_reg < 0.9).sum():,} de {len(max_reg):,}")

        if args.write_fasta:
            escribir_fasta_particion(args.sequences, args.masks, asign, carpeta)
            log(f"  FASTA escritos en {carpeta}")

    (out / "resumen_particiones.txt").write_text("\n".join(resumen) + "\n")


if __name__ == "__main__":
    main()
