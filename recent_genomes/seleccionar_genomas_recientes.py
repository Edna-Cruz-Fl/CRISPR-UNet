#!/usr/bin/env python3
"""
seleccionar_genomas_recientes.py
Seccion 3.7 - Fase 1, pasos 1.1 a 1.5: genera la lista ordenada al azar de
ensamblajes candidatos (un ensamblaje por genero, generos ausentes de la
referencia). La descarga (paso 1.6) y la anotacion cas (Fase 2) van aparte.

PASOS
  1.1  Generos de la referencia: columna 'genero' de regiones_genero.tsv
       (salida de particiones_y_homologia.py; las 21,617 regiones).
  1.2  Metadatos de NCBI: candidatos_refseq_raw.jsonl
       (datasets summary genome taxon bacteria --assembly-source refseq
        --assembly-level complete --released-after 2025-01-01
        --exclude-atypical --as-json-lines).
  1.3  Taxonomia: taxonomia_candidatos.jsonl
       (datasets summary taxonomy taxon --inputfile taxids.txt --as-json-lines).
       Genero, filo, dominio y codigo genetico de cada taxid.
  1.4  Exclusion: se elimina un ensamblaje si su genero de NCBI Taxonomy O el
       genero derivado de su nombre con genero() (misma funcion que
       particiones_y_homologia.py, con espacios -> '_') estan en la
       referencia. Tambien si no tiene genero o filo, o si su dominio no es
       Bacteria. Los generos se comparan sin 'Candidatus ' ni ' (SeqCode)'
       (funcion norm), en la referencia y en los candidatos.
  1.5  Orden aleatorio (semilla 42): un ensamblaje al azar por genero y
       generos en orden aleatorio. Sin cupos aqui; los cupos (15 cas+,
       5 cas-, max. 4 por filo) se aplican en la Fase 2 recorriendo esta lista.

SALIDAS (en --out_dir)
  generos_referencia.txt
  candidatos_con_taxonomia.tsv   todos los candidatos, con generos, filo,
                                 codigo genetico y motivo de exclusion
  lista_ordenada.tsv             candidatos elegibles en orden de muestreo
  seleccion_fase1.log            conteos y verificaciones de cada paso

Uso:
  python seleccionar_genomas_recientes.py \
      --regiones /home/ecruzf/Data_Makarova2025/AnnotatedCRISPRCas/particiones/regiones_genero.tsv \
      --candidatos candidatos_refseq_raw.jsonl \
      --taxonomia taxonomia_candidatos.jsonl \
      --out_dir .

Autor: Edna Cruz
Fecha: 2026-12-02
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEMILLA = 42
FECHA_CORTE = "2025-01-01"
NIVEL = "Complete Genome"

registro = []


def log(t=""):
    print(t)
    registro.append(t)


def detener(msj):
    log(f"ERROR: {msj}")
    sys.exit(1)


def genero(organismo):
    """Copia exacta de particiones_y_homologia.py: primer token del nombre;
    'Candidatus X' se conserva completo."""
    if not isinstance(organismo, str) or not organismo:
        return "desconocido"
    t = organismo.replace("[", "").replace("]", "").split("_")
    if t[0] == "Candidatus" and len(t) > 1:
        return f"Candidatus {t[1]}"
    return t[0]


def norm(g):
    """Clave de comparacion de generos: sin el prefijo 'Candidatus ' ni el
    sufijo ' (SeqCode)'. Evita que el mismo genero cuente como distinto
    (p. ej. 'Candidatus Blochmannia' frente a 'Blochmannia')."""
    if not isinstance(g, str):
        return g
    return g.replace("Candidatus ", "").replace(" (SeqCode)", "").strip()


def campo(d, ruta, linea):
    """Lee un campo anidado; si falta, detiene mostrando las claves disponibles."""
    actual = d
    for i, k in enumerate(ruta):
        if not isinstance(actual, dict) or k not in actual:
            disp = list(actual.keys()) if isinstance(actual, dict) else type(actual).__name__
            detener(f"linea {linea}: falta '{'.'.join(ruta[:i + 1])}'. Claves disponibles: {disp}")
        actual = actual[k]
    return actual


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regiones", required=True)
    ap.add_argument("--candidatos", required=True)
    ap.add_argument("--taxonomia", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- 1.1 Generos de la referencia ----------------
    log("=" * 70)
    log("PASO 1.1  Generos de la referencia")
    reg = pd.read_csv(a.regiones, sep="\t", usecols=["region_id", "genero"])
    if len(reg) != 21617:
        detener(f"se esperaban 21,617 regiones y hay {len(reg):,}")
    gen_ref = set(reg["genero"])
    gen_ref_norm = {norm(g) for g in gen_ref}
    (out / "generos_referencia.txt").write_text("\n".join(sorted(gen_ref)) + "\n")
    log(f"  Regiones: {len(reg):,}   Generos: {len(gen_ref):,} "
        f"(comparar con 'Generos:' de resumen_particiones.txt)")
    log(f"  'desconocido' en la referencia: {'desconocido' in gen_ref}")

    # ---------------- 1.2 Metadatos de NCBI ----------------
    log("=" * 70)
    log("PASO 1.2  Metadatos de NCBI")
    filas = []
    with open(a.candidatos) as fh:
        for n, linea in enumerate(fh, 1):
            d = json.loads(linea)
            filas.append({
                "accession": campo(d, ["accession"], n),
                "organismo": campo(d, ["organism", "organism_name"], n),
                "taxid": int(campo(d, ["organism", "tax_id"], n)),
                "fecha_liberacion": campo(d, ["assembly_info", "release_date"], n),
                "nivel": campo(d, ["assembly_info", "assembly_level"], n),
                "longitud_bp": int(campo(d, ["assembly_stats", "total_sequence_length"], n)),
                "gc_pct": float(campo(d, ["assembly_stats", "gc_percent"], n)),
                "n_secuencias": int(campo(d, ["assembly_stats", "number_of_component_sequences"], n)),
            })
    cand = pd.DataFrame(filas)
    log(f"  Ensamblajes: {len(cand):,}")
    if cand["accession"].duplicated().any():
        detener(f"accesiones repetidas: {cand.loc[cand['accession'].duplicated(), 'accession'].tolist()[:5]}")
    if not cand["accession"].str.startswith("GCF_").all():
        detener("hay accesiones que no son RefSeq (GCF_)")
    if (cand["fecha_liberacion"] < FECHA_CORTE).any():
        detener(f"{(cand['fecha_liberacion'] < FECHA_CORTE).sum()} ensamblajes anteriores a {FECHA_CORTE}")
    if (cand["nivel"] != NIVEL).any():
        detener(f"niveles distintos de '{NIVEL}': {cand['nivel'].unique().tolist()}")
    log(f"  Verificacion: accesiones unicas GCF_, fechas >= {FECHA_CORTE}, nivel '{NIVEL}': OK")
    log(f"  Fechas de liberacion: {cand['fecha_liberacion'].min()} a {cand['fecha_liberacion'].max()}")

    # ---------------- 1.3 Taxonomia ----------------
    log("=" * 70)
    log("PASO 1.3  Taxonomia (NCBI Taxonomy)")
    tax = {}
    with open(a.taxonomia) as fh:
        for n, linea in enumerate(fh, 1):
            d = json.loads(linea)
            if "taxonomy" not in d:
                continue   # taxid sin registro; se reporta abajo
            consulta = int(campo(d, ["query"], n)[0])
            t = d["taxonomy"]
            cl = t.get("classification", {})
            tax[consulta] = {
                "genero_ncbi": cl.get("genus", {}).get("name"),
                "filo": cl.get("phylum", {}).get("name"),
                "dominio": cl.get("domain", {}).get("name"),
                "codigo_genetico": t.get("genetic_code", {}).get("primary", {}).get("id"),
            }
    sin_registro = sorted(set(cand["taxid"]) - set(tax))
    log(f"  Taxid unicos: {cand['taxid'].nunique():,}   con registro: {len(tax):,}   "
        f"sin registro: {len(sin_registro):,} {sin_registro[:10]}")
    for col in ["genero_ncbi", "filo", "dominio", "codigo_genetico"]:
        cand[col] = cand["taxid"].map(lambda x: tax.get(x, {}).get(col))
    cand["genero_nombre"] = cand["organismo"].str.replace(" ", "_").map(genero)
    log(f"  Sin genero NCBI: {cand['genero_ncbi'].isna().sum():,}   "
        f"sin filo: {cand['filo'].isna().sum():,}   "
        f"sin codigo genetico: {cand['codigo_genetico'].isna().sum():,}")
    dif = cand[cand["genero_ncbi"].notna() & (cand["genero_ncbi"] != cand["genero_nombre"])]
    log(f"  Genero NCBI distinto del derivado del nombre: {len(dif):,} ensamblajes; ejemplos:")
    for _, r in dif.drop_duplicates("genero_nombre").head(8).iterrows():
        log(f"    {r.accession}  nombre='{r.organismo}'  ->  NCBI={r.genero_ncbi} / nombre={r.genero_nombre}")
    log(f"  Codigos geneticos: {cand['codigo_genetico'].value_counts(dropna=False).to_dict()}")

    # ---------------- 1.4 Exclusion ----------------
    log("=" * 70)
    log("PASO 1.4  Exclusion de generos de la referencia")

    def motivo(r):
        if r.taxid not in tax:
            return "sin_registro_taxonomia"
        if r.dominio != "Bacteria":
            return "dominio_no_bacteria"
        if pd.isna(r.genero_ncbi):
            return "sin_genero"
        if pd.isna(r.filo):
            return "sin_filo"
        if norm(r.genero_ncbi) in gen_ref_norm:
            return "genero_ncbi_en_referencia"
        if norm(r.genero_nombre) in gen_ref_norm:
            return "genero_nombre_en_referencia"
        return ""

    cand["motivo_exclusion"] = cand.apply(motivo, axis=1)
    for m, k in cand["motivo_exclusion"].replace("", "elegible").value_counts().items():
        log(f"  {m:<30} {k:>7,}")
    eleg = cand[cand["motivo_exclusion"] == ""].copy()
    eleg["genero_clave"] = eleg["genero_ncbi"].map(norm)
    inter = ({norm(g) for g in eleg["genero_ncbi"]} | {norm(g) for g in eleg["genero_nombre"]}) & gen_ref_norm
    if inter:
        detener(f"generos elegibles presentes en la referencia: {sorted(inter)[:10]}")
    log(f"  Verificacion: interseccion con la referencia vacia: OK")
    log(f"  Elegibles: {len(eleg):,} ensamblajes de {eleg['genero_clave'].nunique():,} generos "
        f"y {eleg['filo'].nunique():,} filos")
    cand.sort_values("accession").to_csv(out / "candidatos_con_taxonomia.tsv", sep="\t", index=False)

    # ---------------- 1.5 Orden aleatorio ----------------
    log("=" * 70)
    log(f"PASO 1.5  Orden de muestreo aleatorio (semilla {SEMILLA})")
    rng = np.random.RandomState(SEMILLA)
    elegidos = []
    for g in sorted(eleg["genero_clave"].unique()):
        accs = sorted(eleg.loc[eleg["genero_clave"] == g, "accession"])
        elegidos.append(accs[rng.randint(len(accs))])
    elegidos = np.array(elegidos)
    rng.shuffle(elegidos)
    lista = eleg.set_index("accession").loc[elegidos].reset_index()
    lista.insert(0, "orden", range(1, len(lista) + 1))
    lista = lista.drop(columns=["motivo_exclusion"])
    if lista["genero_clave"].duplicated().any():
        detener("hay generos repetidos en la lista ordenada")
    ruta = out / "lista_ordenada.tsv"
    lista.to_csv(ruta, sep="\t", index=False)
    md5 = hashlib.md5(ruta.read_bytes()).hexdigest()
    log(f"  Lista ordenada: {len(lista):,} ensamblajes (uno por genero)")
    log(f"  MD5 de lista_ordenada.tsv: {md5} (al repetir con la misma semilla debe ser igual)")
    log("  Primeros 10:")
    for _, r in lista.head(10).iterrows():
        log(f"    {r.orden:>3}  {r.accession}  {r.organismo}  [{r.filo}]  "
            f"{r.longitud_bp / 1e6:.2f} Mbp  {r.n_secuencias} sec.  codigo {r.codigo_genetico}")
    log("  Filos en los primeros 60: " + ", ".join(
        f"{f} {k}" for f, k in lista.head(60)["filo"].value_counts().items()))

    (out / "seleccion_fase1.log").write_text("\n".join(registro) + "\n")


if __name__ == "__main__":
    main()
