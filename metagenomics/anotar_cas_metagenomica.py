#!/usr/bin/env python3
"""
anotar_cas_metagenomica.py
Secciones 2.7 / 3.8 - contexto cas de los loci CRISPR consenso en los contigs
metagenomicos.

Usa las MISMAS reglas que la seccion 2.6 (anotar_cas_genomas.py, Fase 2), de
hecho importando sus funciones, con tres diferencias propias de los contigs:

  - Prodigal corre en modo metagenomico (-p meta), que predice los genes de
    cada secuencia de forma independiente y elige por si mismo entre los
    codigos geneticos; en 2.6 era -p single con el codigo de NCBI Taxonomy.
  - Solo se anotan los contigs que llevan un locus CRISPR consenso (por
    omision, los del conjunto de analisis), no el metagenoma completo.
  - Se agrega la categoria "no evaluable": en un contig corto, la ventana de
    diez genes a cada lado del locus no cabe entera, de modo que la ausencia de
    un locus cas no se puede interpretar como locus huerfano.

PROCEDIMIENTO
  1. Contigs con locus CRISPR consenso, extraidos de los FASTA de las muestras.
  2. Prodigal -p meta sobre esos contigs (una sola corrida: en modo
     metagenomico cada secuencia se procesa por separado).
  3. PSI-BLAST de cada alineamiento de Makarova et al. 2025 contra las
     proteinas de CADA contig, con una base de datos por contig, de modo que el
     resultado de un contig no dependa de los demas (igual que en 2.6 con los
     genomas). e-value <= 1e-4.
  4. Mejores hits no superpuestos por proteina; un hit cuenta como familia
     nucleo si cubre >= 50 % del perfil; locus cas = >= 2 familias ANCLA
     distintas en genes distintos a <= 10 genes (reglas de la Fase 2).
  5. Contexto de cada locus CRISPR consenso: genes hasta el locus cas mas
     cercano del mismo contig; cas-adyacente si <= 10 genes. Si no hay locus
     cas y la ventana de diez genes no cabe entera en el contig, el locus queda
     como "no evaluable" en lugar de huerfano.

ENTRADAS
  --loci       consenso/loci_consenso_metagenomica.tsv
  --fasta_dir  carpeta con los 10 FASTA de contigs
  --fase2      carpeta fase2 de la seccion 2.6 (se reutiliza perfiles/)
  --out_dir    carpeta de salida (metagenomica/cas)

SALIDAS (--out_dir)
  contigs_loci.fasta, proteinas/ (faa, gff, genes_contigs.tsv), blastdb/,
  hits/<contig>.tsv, asignacion/<contig>.tsv
  loci_cas_metagenomica.tsv            un renglon por locus cas
  loci_consenso_cas_metagenomica.tsv   cada locus CRISPR con su contexto cas
  anotacion_cas_metagenomica.log
"""
import argparse
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anotar_cas_genomas import (ANCLAS, EVALUE, VENTANA, asignar, buscar, leer_fasta,
                                loci_cas)

registro = []


def log(msg=""):
    print(msg, flush=True)
    registro.append(msg)


def guardar_log(out):
    (out / "anotacion_cas_metagenomica.log").write_text("\n".join(registro) + "\n")


def detener(msg, out):
    log(f"ERROR: {msg}")
    guardar_log(out)
    sys.exit(1)


def extraer_contigs(contigs, fasta_dir, destino, out):
    """Escribe los contigs pedidos, leyendo cada FASTA una sola vez."""
    pendientes, escritos = set(contigs), 0
    with open(destino, "w") as fh:
        for ruta in sorted(Path(fasta_dir).glob("*.fasta")):
            cab, guardar = None, False
            for linea in open(ruta):
                if linea.startswith(">"):
                    cab = linea[1:].split()[0]
                    guardar = cab in pendientes
                    if guardar:
                        pendientes.discard(cab)
                        escritos += 1
                        fh.write(f">{cab}\n")
                elif guardar:
                    fh.write(linea)
    if pendientes:
        detener(f"{len(pendientes)} contigs no se hallaron en {fasta_dir}: {sorted(pendientes)[:5]}", out)
    return escritos


def predecir_genes_meta(a, out):
    """Prodigal -p meta sobre todos los contigs juntos (independiente por secuencia)."""
    dp = out / "proteinas"
    dp.mkdir(parents=True, exist_ok=True)
    faa, gff, tsv = dp / "contigs.faa", dp / "contigs.gff", dp / "genes_contigs.tsv"
    if not tsv.exists():
        subprocess.run([a.prodigal, "-i", str(out / "contigs_loci.fasta"), "-p", "meta",
                        "-a", str(faa) + ".tmp", "-f", "gff", "-o", str(gff), "-q"], check=True)
        nombres, seqs = leer_fasta(str(faa) + ".tmp")
        filas = []
        with open(faa, "w") as fh:
            for i, (n, s) in enumerate(zip(nombres, seqs), 1):
                campos = [c.strip() for c in n.split("#")]
                gen, ini, fin, hebra = campos[0], int(campos[1]), int(campos[2]), int(campos[3])
                contig, idx = gen.rsplit("_", 1)
                pid = f"p{i:06d}"
                fh.write(f">{pid}\n{s.rstrip('*')}\n")
                filas.append((pid, contig, int(idx), ini, fin, hebra, len(s.rstrip("*"))))
        os.remove(str(faa) + ".tmp")
        pd.DataFrame(filas, columns=["proteina", "contig", "idx", "inicio", "fin", "hebra", "largo_aa"]
                     ).to_csv(tsv, sep="\t", index=False)
    return pd.read_csv(tsv, sep="\t")


def base_por_contig(genes, faa_todas, a, out):
    """Un .faa y una base de datos por contig, a partir del .faa de Prodigal."""
    db = out / "blastdb"
    db.mkdir(exist_ok=True)
    nombres, seqs = leer_fasta(faa_todas)
    seq = dict(zip(nombres, seqs))
    for contig, g in genes.groupby("contig"):
        f = db / f"{contig}.faa"
        if (db / f"{contig}.phr").exists() or (db / f"{contig}.pin").exists():
            continue
        with open(f, "w") as fh:
            for p in g["proteina"]:
                fh.write(f">{p}\n{seq[p]}\n")
        subprocess.run([a.makeblastdb, "-in", str(f), "-dbtype", "prot", "-parse_seqids",
                        "-out", str(db / contig)], check=True, stdout=subprocess.DEVNULL)


def genes_entre(gc, i1, f1, i2, f2):
    """Genes estrictamente entre dos intervalos; 0 si se traslapan (igual que 2.6)."""
    if f1 >= i2 and i1 <= f2:
        return 0
    if f1 < i2:
        return int(((gc["inicio"] > f1) & (gc["fin"] < i2)).sum())
    return int(((gc["inicio"] > f2) & (gc["fin"] < i1)).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ["loci", "fasta_dir", "fase2", "out_dir"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--prodigal", default="prodigal")
    ap.add_argument("--psiblast", default="psiblast")
    ap.add_argument("--makeblastdb", default="makeblastdb")
    ap.add_argument("--cpus", type=int, default=32)
    ap.add_argument("--todos_los_loci", action="store_true",
                    help="anotar todos los loci consenso, no solo el conjunto de analisis")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for exe in (a.prodigal, a.psiblast, a.makeblastdb):
        v = subprocess.run([exe, "-v" if exe == a.prodigal else "-version"],
                           capture_output=True, text=True)
        log(f"  {exe}: {(v.stdout + v.stderr).strip().splitlines()[0]}")

    # perfiles de la Fase 2 (no se vuelven a preparar)
    perfiles_f2 = Path(a.fase2) / "perfiles"
    tabla = perfiles_f2 / "tabla_perfiles.tsv"
    if not tabla.exists():
        detener(f"no existe {tabla} (corre primero anotar_cas_genomas.py)", out)
    destino = out / "perfiles"
    if not destino.exists():
        destino.symlink_to(perfiles_f2.resolve())
    tab = pd.read_csv(tabla, sep="\t").set_index("profile")
    tab["nucleo"] = tab["nucleo"].astype(bool)
    n_msa = len(list((destino / "msa").glob("*.fa")))
    log(f"  Perfiles de la Fase 2: {len(tab):,} ({int(tab['nucleo'].sum())} nucleo); "
        f"alineamientos en perfiles/msa: {n_msa:,}")
    if n_msa != len(tab):
        detener(f"perfiles/msa tiene {n_msa} alineamientos y la tabla {len(tab)}", out)

    # ---------------- contigs con locus CRISPR ----------------
    lc = pd.read_csv(a.loci, sep="\t")
    if not a.todos_los_loci:
        lc = lc[lc["confirmado"]].copy()
    if not len(lc):
        detener("la tabla de loci no trae ningun locus con el filtro pedido", out)
    contigs = sorted(set(lc["contig"]))
    log("=" * 78)
    log(f"Loci CRISPR a anotar: {len(lc)} en {len(contigs)} contigs de "
        f"{lc['muestra'].nunique()} muestras"
        + ("" if a.todos_los_loci else " (conjunto de analisis: CRISPR-UNet + >= 1 comparadora)"))
    n = extraer_contigs(contigs, a.fasta_dir, out / "contigs_loci.fasta", out)
    log(f"  contigs_loci.fasta: {n} contigs")

    genes = predecir_genes_meta(a, out)
    sin_genes = set(contigs) - set(genes["contig"])
    log(f"  Prodigal -p meta: {len(genes):,} genes en {genes['contig'].nunique()} contigs"
        + (f"; {len(sin_genes)} contigs sin ningun gen predicho" if sin_genes else ""))
    base_por_contig(genes, out / "proteinas" / "contigs.faa", a, out)

    # ---------------- PSI-BLAST y loci cas por contig ----------------
    log(f"  PSI-BLAST: {len(tab):,} perfiles por contig, e-value <= {EVALUE}, "
        f"{a.cpus} procesos")
    (out / "asignacion").mkdir(exist_ok=True)
    ns = Namespace(psiblast=a.psiblast, cpus=a.cpus)
    todos, hechos = [], 0
    for contig in contigs:
        g = genes[genes["contig"] == contig]
        if not len(g):
            continue
        h = buscar(contig, list(tab.index), ns, out)
        s = asignar(h, tab)
        s.to_csv(out / "asignacion" / f"{contig}.tsv", sep="\t", index=False)
        loci, _ = loci_cas(contig, g, s)
        todos.extend(loci)
        hechos += 1
        if hechos % 25 == 0:
            log(f"    {hechos}/{len(contigs)} contigs; loci cas hasta ahora: {len(todos)}")
    cas = pd.DataFrame(todos)
    if len(cas):
        # loci_cas() escribe el contig tanto en 'accession' (el acc que se le pasa)
        # como en 'contig' (el de la tabla de genes): aqui son el mismo valor
        assert (cas["accession"] == cas["contig"]).all()
        cas = cas.drop(columns=["accession"])
        cas.insert(0, "muestra", cas["contig"].map(lc.set_index("contig")["muestra"].to_dict()))
    cas.to_csv(out / "loci_cas_metagenomica.tsv", sep="\t", index=False)
    log(f"  Loci cas: {len(cas)} en {cas['contig'].nunique() if len(cas) else 0} contigs")

    # ---------------- contexto de cada locus CRISPR ----------------
    filas = []
    for r in lc.itertuples():
        gc = genes[genes["contig"] == r.contig]
        izq = int((gc["fin"] < r.inicio).sum())
        der = int((gc["inicio"] > r.fin).sum())
        dist, tipos, fams = None, set(), set()
        if len(cas):
            for c in cas[cas["contig"] == r.contig].itertuples():
                k = genes_entre(gc, r.inicio, r.fin, c.inicio_nt, c.fin_nt)
                if dist is None or k < dist:
                    dist = k
                if k <= VENTANA:
                    tipos |= {t for t in str(c.tipos_perfiles).split(",") if t and t != "nan"} or {"sin tipo"}
                    fams |= {f for f in str(c.familias).split(";") if f}
        adyacente = dist is not None and dist <= VENTANA
        ventana_completa = izq >= VENTANA and der >= VENTANA
        filas.append({
            "locus": r.locus, "muestra": r.muestra, "contig": r.contig,
            "inicio": r.inicio, "fin": r.fin, "n_drs": r.n_drs,
            "herramientas": r.herramientas, "n_herramientas": r.n_herramientas,
            "genes_en_contig": len(gc), "genes_rio_arriba": izq, "genes_rio_abajo": der,
            "ventana_completa": ventana_completa,
            "genes_a_locus_cas": dist, "cas_adyacente": adyacente,
            "familias_cas": ";".join(sorted(fams)), "tipos_locus_cas": ",".join(sorted(tipos)),
            "categoria": ("cas-adyacente" if adyacente
                          else ("huerfano" if ventana_completa else "no evaluable")),
        })
    ctx = pd.DataFrame(filas)
    ctx.to_csv(out / "loci_consenso_cas_metagenomica.tsv", sep="\t", index=False)

    log("=" * 78)
    log("Categoria de los loci CRISPR consenso: " + str(ctx["categoria"].value_counts().to_dict()))
    log("  Por muestra:")
    for linea in pd.crosstab(ctx["muestra"], ctx["categoria"]).to_string().splitlines():
        log("    " + linea)
    if ctx["cas_adyacente"].any():
        log("  Tipos de locus cas en los loci cas-adyacentes: "
            + str(ctx.loc[ctx["cas_adyacente"], "tipos_locus_cas"]
                  .replace("", "sin tipo").value_counts().to_dict()))
        log("  Familias ancla observadas: "
            + str(sorted({f for v in ctx["familias_cas"] for f in str(v).split(";")
                          if f in ANCLAS})))
    log(f"  Genes por contig: mediana {ctx['genes_en_contig'].median():.0f} "
        f"(min {ctx['genes_en_contig'].min()}, max {ctx['genes_en_contig'].max()}); "
        f"loci con la ventana de {VENTANA} genes completa a ambos lados: "
        f"{int(ctx['ventana_completa'].sum())} de {len(ctx)}")
    log(f"  Salidas en {out}: loci_cas_metagenomica.tsv, loci_consenso_cas_metagenomica.tsv, "
        f"proteinas/genes_contigs.tsv, hits/, asignacion/")
    guardar_log(out)


if __name__ == "__main__":
    main()
