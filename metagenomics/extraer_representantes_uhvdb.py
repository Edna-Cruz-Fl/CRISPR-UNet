#!/usr/bin/env python3
"""
extraer_representantes_uhvdb.py
Saca del FASTA de UHVDB (uhvdb_unique_reps.fna.gz) el subconjunto de secuencias
que se va a usar como blanco de la busqueda de espaciadores, y una tabla de
metadatos reducida a esas secuencias.

Modos:
  --columnas            solo imprime las columnas de la tabla de metadatos y los
                        valores distintos de las que parecen marcar representantes
                        (util antes de decidir el filtro)
  --nivel especie|genomovar
                        usa las columnas detectadas para quedarse con los
                        representantes de ese nivel
  --col <columna> [--valor <valor>]
                        filtro explicito: conserva las filas cuya columna tiene
                        ese valor (por omision, valores verdaderos: true, t, yes,
                        y, 1) o, si la columna contiene identificadores, las
                        filas cuyo identificador es igual al de la secuencia
  --todas               no filtra: copia el FASTA entero (descomprimido)

El FASTA se lee en flujo, asi que no hace falta descomprimirlo aparte.
"""
import argparse
import gzip
import sys

CAND_ID = ["uhvdb_id", "genome_id", "sequence_id", "seq_id", "virus_id", "id", "contig_id"]
CAND_ESP = ["species_rep", "species_representative", "is_species_rep", "specie_rep",
            "species_representative_id", "species_rep_id", "species_cluster_rep"]
CAND_GEN = ["genomovar_rep", "genomovar_representative", "is_genomovar_rep",
            "genomovar_representative_id", "genomovar_rep_id", "genomovar_cluster_rep"]
VERDAD = {"true", "t", "yes", "y", "1", "si", "sí"}


def abrir(ruta):
    return gzip.open(ruta, "rt") if str(ruta).endswith(".gz") else open(ruta)


def encabezado(ruta):
    with abrir(ruta) as f:
        return f.readline().rstrip("\n").split("\t")


def elegir(cols, candidatas):
    bajo = {c.lower(): c for c in cols}
    for c in candidatas:
        if c in bajo:
            return bajo[c]
    for c in cols:                      # busqueda laxa
        l = c.lower()
        if any(p in l for p in ("rep",)) and any(p in l for p in candidatas[0].split("_")[:1]):
            return c
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadatos", required=True)
    ap.add_argument("--fasta")
    ap.add_argument("--out_fasta")
    ap.add_argument("--out_metadatos")
    ap.add_argument("--columnas", action="store_true")
    ap.add_argument("--nivel", choices=["especie", "genomovar"])
    ap.add_argument("--col")
    ap.add_argument("--valor")
    ap.add_argument("--col_id")
    ap.add_argument("--todas", action="store_true")
    a = ap.parse_args()

    cols = encabezado(a.metadatos)
    col_id = a.col_id or elegir(cols, CAND_ID) or cols[0]

    if a.columnas:
        print(f"Columnas de {a.metadatos} ({len(cols)}):")
        for c in cols:
            print("  " + c)
        print(f"\nColumna de identificador elegida: {col_id}")
        for nombre, cand in [("especie", CAND_ESP), ("genomovar", CAND_GEN)]:
            c = elegir(cols, cand)
            print(f"Columna de representante de {nombre}: {c or '(no detectada)'}")
            if c:
                i = cols.index(c)
                vistos, n = {}, 0
                with abrir(a.metadatos) as f:
                    f.readline()
                    for linea in f:
                        p = linea.rstrip("\n").split("\t")
                        if len(p) > i:
                            vistos[p[i]] = vistos.get(p[i], 0) + 1
                            n += 1
                        if len(vistos) > 12 and n > 200000:
                            break
                muestra = sorted(vistos.items(), key=lambda x: -x[1])[:6]
                print(f"  valores mas frecuentes (de {n:,} filas leidas): {muestra}")
        return

    if not a.fasta or not a.out_fasta:
        sys.exit("ERROR: hacen falta --fasta y --out_fasta")

    col = a.col
    if not col and a.nivel:
        col = elegir(cols, CAND_ESP if a.nivel == "especie" else CAND_GEN)
        if not col:
            sys.exit("ERROR: no se detecto la columna de representantes; "
                     "corre con --columnas y pasa --col")
    if not col and not a.todas:
        sys.exit("ERROR: da --nivel, --col o --todas")

    ids = set()
    filas = []
    COL_PHIST, COL_CRISPR = "phist_gtdb_r226_species", "crispr_gtdb_r220_species"
    i_ph = cols.index(COL_PHIST) if COL_PHIST in cols else None
    i_cr = cols.index(COL_CRISPR) if COL_CRISPR in cols else None
    if not a.todas:
        i_id, i_col = cols.index(col_id), cols.index(col)
        with abrir(a.metadatos) as f:
            f.readline()
            for linea in f:
                p = linea.rstrip("\n").split("\t")
                if len(p) <= max(i_id, i_col):
                    continue
                v = p[i_col].strip()
                if a.valor is not None:
                    ok = v == a.valor
                else:
                    ok = v.lower() in VERDAD or v == p[i_id]
                if ok and p[i_id] not in ids:
                    ids.add(p[i_id])
                    if i_ph is not None or i_cr is not None:
                        ph = (p[i_ph].strip() if i_ph is not None and len(p) > i_ph else "")
                        cr = (p[i_cr].strip() if i_cr is not None and len(p) > i_cr else "")
                        vacio = {"", "na", "nan", "none", "null"}
                        hay_ph = ph.lower() not in vacio
                        hay_cr = cr.lower() not in vacio
                        metodo = ("PHIST+CRISPR" if hay_ph and hay_cr else
                                  "PHIST" if hay_ph else "CRISPR" if hay_cr else "ninguno")
                        linea = linea.rstrip("\n") + "\t" + metodo + "\n"
                    filas.append(linea)
        print(f"Secuencias seleccionadas por {col}: {len(ids):,}", flush=True)
        if not ids:
            sys.exit("ERROR: el filtro no selecciono ninguna secuencia; revisa --col/--valor")

    escritas = total = 0
    with abrir(a.fasta) as f, open(a.out_fasta, "w") as o:
        guardar = False
        for linea in f:
            if linea.startswith(">"):
                total += 1
                nombre = linea[1:].split()[0].strip()
                guardar = a.todas or nombre in ids
                if guardar:
                    escritas += 1
            if guardar:
                o.write(linea)
    print(f"Secuencias en el FASTA: {total:,}; escritas: {escritas:,}")
    if not a.todas and escritas != len(ids):
        print(f"AVISO: {len(ids) - escritas:,} identificadores de la tabla no "
              f"aparecieron en el FASTA; revisa que la columna {col_id} sea la "
              f"que corresponde al encabezado del FASTA")

    if a.out_metadatos and not a.todas:
        with open(a.out_metadatos, "w") as o:
            extra = ["metodo_hospedero"] if (i_ph is not None or i_cr is not None) else []
            o.write("\t".join(cols + extra) + "\n")
            o.writelines(filas)
        print(f"Metadatos reducidos: {a.out_metadatos} ({len(filas):,} filas)")
        if i_ph is not None or i_cr is not None:
            from collections import Counter
            c = Counter(l.rstrip("\n").rsplit("\t", 1)[-1] for l in filas)
            print("  metodo de asignacion de hospedero: " + str(dict(c)))


if __name__ == "__main__":
    main()
