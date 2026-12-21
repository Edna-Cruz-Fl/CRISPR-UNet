#!/usr/bin/env python3
"""
comparar_crass_uhvdb.py
Seccion 3.8: cruce de los aciertos espaciador-protoespaciador contra la base de
fagos de las mismas diez muestras (crass_db, corrida en teopanzolco) y contra
UHVDB (corrida en aleph). Responde dos preguntas:
  1) cuantos espaciadores del conjunto de analisis recuperan un protoespaciador
     en los fagos de las propias muestras, y cuantos de esos tambien lo
     recuperan en UHVDB;
  2) si los aciertos en fagos caen en la MISMA muestra de la que salio el
     espaciador o en otra (solo con --mapa_muestras).

Ninguna cifra se toma de un log: todo se recalcula de las tablas.

ENTRADAS
  --espaciadores  consenso/espaciadores_metagenomica.tsv
  --hits_crass    crass/hits_crudos.tsv        (de buscar_espaciadores_uhvdb.py
                  corrido sobre los hits de teopanzolco), o bien
                  --aciertos_crass crass/aciertos_por_espaciador.tsv
  --aciertos_uhvdb uhvdb/aciertos_por_espaciador.tsv
  --mapa_muestras (opcional) TSV con la secuencia de fago y su muestra
  --taxonomia     (opcional) crass_query_to_taxonomy.map
SALIDAS en --out_dir
  espaciadores_cruce.tsv, cruce_resumen.tsv, cruce_por_herramienta.tsv,
  cruce_por_muestra.tsv, cruce_taxonomia.tsv (si se da --taxonomia)
"""
import argparse
import re
from pathlib import Path

import pandas as pd


def ids_consulta(seqs):
    """Mismos identificadores que buscar_espaciadores_uhvdb.py: S0000001..."""
    unicos = sorted(set(seqs))
    return {s: f"S{i:07d}" for i, s in enumerate(unicos, 1)}


def leer_tabla(ruta):
    """TSV por omision: el sniffer de csv puede confundirse con los ';' que
    llevan columnas como 'lineage' o 'phagcn_score'."""
    ruta = str(ruta)
    if ruta.endswith((".tsv", ".tab", ".txt")):
        return pd.read_csv(ruta, sep="\t")
    return pd.read_csv(ruta, sep=None, engine="python")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--espaciadores", required=True)
    ap.add_argument("--hits_crass")
    ap.add_argument("--aciertos_crass")
    ap.add_argument("--aciertos_uhvdb", required=True)
    ap.add_argument("--mapa_muestras")
    ap.add_argument("--col_fago", default="fago")
    ap.add_argument("--col_muestra_fago", default="muestra")
    ap.add_argument("--taxonomia")
    ap.add_argument("--col_fago_tax", default="object")
    ap.add_argument("--col_taxon", default="family")
    ap.add_argument("--criterio", default="estricto", choices=["estricto", "permisivo"])
    ap.add_argument("--largo_min", type=int, default=20)
    ap.add_argument("--largo_max", type=int, default=100)
    ap.add_argument("--todos_los_loci", action="store_true")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    if not a.hits_crass and not a.aciertos_crass:
        raise SystemExit("ERROR: hay que dar --hits_crass o --aciertos_crass")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- espaciadores buscados ----------------
    esp = pd.read_csv(a.espaciadores, sep="\t")
    n0 = len(esp)
    if not a.todos_los_loci and "en_analisis" in esp.columns:
        esp = esp[esp["en_analisis"]].copy()
    esp["seq"] = esp["seq"].str.upper()
    esp = esp[(esp["largo"] >= a.largo_min) & (esp["largo"] <= a.largo_max)]
    if "frac_n" in esp.columns:
        esp = esp[esp["frac_n"] == 0]
    idx = ids_consulta(esp["seq"])
    esp["consulta"] = esp["seq"].map(idx)
    print(f"Espaciadores: {n0:,} en la tabla; {len(esp):,} en el cruce "
          f"({esp['seq'].nunique():,} secuencias unicas)")

    # ---------------- aciertos en UHVDB ----------------
    au = pd.read_csv(a.aciertos_uhvdb, sep="\t")
    au = au[(au["criterio"] == a.criterio) & (au["conjunto"] == "real")]
    con_uhvdb = set(au["consulta"])

    # ---------------- aciertos en los fagos de las muestras ----------------
    if a.hits_crass:
        h = pd.read_csv(a.hits_crass, sep="\t")
        h = h[(h["conjunto"] == "real") & (h[a.criterio])]
        fagos = (h.groupby("qseqid")["sseqid"].apply(lambda s: sorted(set(s)))
                 .to_dict())
        barajado = pd.read_csv(a.hits_crass, sep="\t")
        barajado = barajado[(barajado["conjunto"] == "barajado") & (barajado[a.criterio])]
        con_barajado = set(barajado["qseqid"])
    else:
        ac = pd.read_csv(a.aciertos_crass, sep="\t")
        real = ac[(ac["criterio"] == a.criterio) & (ac["conjunto"] == "real")]
        fagos = {q: [g] for q, g in zip(real["consulta"], real["mejor_genoma"])}
        con_barajado = set(ac.loc[(ac["criterio"] == a.criterio)
                                  & (ac["conjunto"] == "barajado"), "consulta"])
    con_crass = set(fagos)

    esp["acierto_crass"] = esp["consulta"].isin(con_crass)
    esp["acierto_uhvdb"] = esp["consulta"].isin(con_uhvdb)
    esp["acierto_crass_barajado"] = esp["consulta"].isin(con_barajado)
    esp["fagos"] = esp["consulta"].map(lambda q: ";".join(fagos.get(q, [])))

    # ---------------- misma muestra o no ----------------
    mapa_df = None
    if a.mapa_muestras:
        m = leer_tabla(a.mapa_muestras)
        faltan = [c for c in [a.col_fago, a.col_muestra_fago] if c not in m.columns]
        if faltan:
            print(f"  AVISO: el mapa de muestras no trae {faltan}; se omite el "
                  f"analisis de misma muestra. Columnas: {list(m.columns)[:10]}")
            a.mapa_muestras = None
        else:
            # Los nombres de muestra del mapa del colaborador y los de nuestras
            # tablas no tienen por que escribirse igual (17DM / 17dm,
            # Meta_Obese02 / obese02), asi que se comparan normalizados.
            def norm(x):
                x = str(x).strip().lower()
                for pref in ("meta_", "meta-", "meta"):
                    if x.startswith(pref) and len(x) > len(pref):
                        x = x[len(pref):]
                        break
                return re.sub(r"[^a-z0-9]", "", x)

            de_muestra = {str(k): norm(v)
                          for k, v in zip(m[a.col_fago], m[a.col_muestra_fago])}

            # blastn reescribe los identificadores que llevan '|' en el FASTA
            # (17DM|102975_se sale como pdb|17DM|102975_se), asi que antes de
            # darlos por ausentes se prueban las formas equivalentes.
            def nf(x):
                x = re.sub(r"^(pdb|gnl|lcl|ref|gb|emb|dbj|tpg|sp|tr)\|", "", str(x))
                return x.strip("|").replace("|", "_")

            canon = {}
            for k in de_muestra:
                canon.setdefault(nf(k), k)
            rescatados = {}
            for fs in esp["fagos"]:
                for f in fs.split(";"):
                    if f and f not in de_muestra and f not in rescatados:
                        c = canon.get(nf(f))
                        if c:
                            rescatados[f] = c
            if rescatados:
                print(f"  {len(rescatados)} identificadores de fago se resolvieron "
                      f"contra el mapa quitando el prefijo de blastn "
                      f"(p. ej. {list(rescatados)[0]} -> {list(rescatados.values())[0]})")
                esp["fagos"] = esp["fagos"].map(
                    lambda fs: ";".join(rescatados.get(f, f)
                                        for f in fs.split(";") if f))
            sin_mapa = sorted({f for fs in esp["fagos"] for f in fs.split(";")
                               if f and f not in de_muestra})
            if sin_mapa:
                print(f"  AVISO: {len(sin_mapa)} fagos con acierto no estan en el mapa "
                      f"(p. ej. {sin_mapa[:3]}); revisa que la columna "
                      f"--col_fago traiga el identificador de la base de datos")
            nuestras = {norm(x) for x in esp["muestra"].dropna().unique()}
            suyas = set(de_muestra.values())
            if nuestras and suyas and not (nuestras & suyas):
                print(f"  AVISO: ningun nombre de muestra del mapa coincide con los "
                      f"nuestros: {sorted(suyas)[:5]} contra {sorted(nuestras)[:5]}")

            def clasificar(fila):
                ms = {de_muestra.get(f) for f in fila["fagos"].split(";") if f}
                ms.discard(None)
                if not ms:
                    return ""
                return "misma" if norm(fila["muestra"]) in ms else "otra"

            esp["muestra_del_fago"] = esp.apply(clasificar, axis=1)
            mapa_df = m

    esp.to_csv(out / "espaciadores_cruce.tsv", sep="\t", index=False)

    # ---------------- resumenes ----------------
    def resumir(g):
        d = {
            "espaciadores": int(len(g)),
            "unicos": int(g["seq"].nunique()),
            "acierto_en_fagos": int(g["acierto_crass"].sum()),
            "acierto_en_uhvdb": int(g["acierto_uhvdb"].sum()),
            "acierto_en_ambas": int((g["acierto_crass"] & g["acierto_uhvdb"]).sum()),
            "solo_fagos": int((g["acierto_crass"] & ~g["acierto_uhvdb"]).sum()),
            "solo_uhvdb": int((~g["acierto_crass"] & g["acierto_uhvdb"]).sum()),
            "sin_acierto": int((~g["acierto_crass"] & ~g["acierto_uhvdb"]).sum()),
            "acierto_en_fagos_barajado": int(g["acierto_crass_barajado"].sum()),
        }
        d["tasa_fagos"] = round(d["acierto_en_fagos"] / len(g), 4)
        d["tasa_uhvdb"] = round(d["acierto_en_uhvdb"] / len(g), 4)
        d["tasa_fagos_barajado"] = round(d["acierto_en_fagos_barajado"] / len(g), 4)
        if d["acierto_en_fagos"]:
            d["prop_de_los_fagos_tambien_en_uhvdb"] = round(
                d["acierto_en_ambas"] / d["acierto_en_fagos"], 4)
        else:
            d["prop_de_los_fagos_tambien_en_uhvdb"] = None
        if "muestra_del_fago" in g.columns:
            d["aciertos_misma_muestra"] = int((g["muestra_del_fago"] == "misma").sum())
            d["aciertos_otra_muestra"] = int((g["muestra_del_fago"] == "otra").sum())
        return pd.Series(d)

    enteras = ["espaciadores", "unicos", "acierto_en_fagos", "acierto_en_uhvdb",
               "acierto_en_ambas", "solo_fagos", "solo_uhvdb", "sin_acierto",
               "acierto_en_fagos_barajado", "aciertos_misma_muestra",
               "aciertos_otra_muestra"]

    def a_enteros(r):
        for c in [x for x in enteras if x in r.columns]:
            r[c] = r[c].astype("int64")
        return r

    total = a_enteros(resumir(esp).to_frame().T)
    total.insert(0, "conjunto", "todos")
    total.to_csv(out / "cruce_resumen.tsv", sep="\t", index=False)
    print(f"Criterio {a.criterio}: {int(total['acierto_en_fagos'].iloc[0]):,} espaciadores "
          f"con acierto en los fagos de las muestras, "
          f"{int(total['acierto_en_uhvdb'].iloc[0]):,} en UHVDB, "
          f"{int(total['acierto_en_ambas'].iloc[0]):,} en ambas; control barajado "
          f"{int(total['acierto_en_fagos_barajado'].iloc[0]):,}")

    for nombre, clave in [("cruce_por_herramienta.tsv", "herramienta"),
                          ("cruce_por_muestra.tsv", "muestra")]:
        if clave in esp.columns:
            r = a_enteros(esp.groupby(clave).apply(resumir, include_groups=False)
                          .reset_index())
            r.to_csv(out / nombre, sep="\t", index=False)

    # ---- lista de fagos alcanzados, para cruzarla despues con las muestras ----
    filas_f = []
    for _, fila in esp[esp["acierto_crass"]].iterrows():
        for f in fila["fagos"].split(";"):
            if f:
                filas_f.append({"fago": f, "muestra_del_espaciador": fila.get("muestra"),
                                "herramienta": fila.get("herramienta"),
                                "locus": fila.get("locus"), "consulta": fila["consulta"]})
    if filas_f:
        d = pd.DataFrame(filas_f)
        r = (d.groupby("fago")
             .agg(espaciadores=("consulta", "size"),
                  espaciadores_unicos=("consulta", "nunique"),
                  loci=("locus", "nunique"),
                  muestras_del_espaciador=("muestra_del_espaciador",
                                           lambda s: ";".join(sorted(set(map(str, s))))))
             .reset_index().sort_values("espaciadores", ascending=False))
        if mapa_df is not None:
            extra = [c for c in ["sample", "muestra", "length_bp", "prokaryotic_virus",
                                 "confidence", "phamer_score", "family", "genus",
                                 "species", "deepest_taxon"] if c in mapa_df.columns]
            if extra:
                r = r.merge(mapa_df[[a.col_fago] + extra].drop_duplicates(a.col_fago),
                            left_on="fago", right_on=a.col_fago, how="left")
                if a.col_fago != "fago":
                    r = r.drop(columns=[a.col_fago])
                if "length_bp" in extra:
                    r["length_bp"] = r["length_bp"].astype("Int64")
                if "prokaryotic_virus" in extra:
                    pv = r["prokaryotic_virus"].dropna().astype(str).str.upper()
                    noproc = int((pv != "Y").sum())
                    print(f"  De los {len(pv):,} que estan en el mapa, {noproc:,} no "
                          f"estan anotados como virus de procariota "
                          f"(columna prokaryotic_virus)")
        r.to_csv(out / "fagos_alcanzados.tsv", sep="\t", index=False)
        print(f"  Fagos con al menos un acierto: {len(r):,} "
              f"(fagos_alcanzados.tsv, para cruzar con la muestra de origen de cada fago)")

    # ---------------- taxonomia de los fagos alcanzados ----------------
    if a.taxonomia:
        t = leer_tabla(a.taxonomia)
        if a.col_fago_tax not in t.columns or a.col_taxon not in t.columns:
            print(f"  AVISO: la tabla de taxonomia no trae "
                  f"{[a.col_fago_tax, a.col_taxon]}; columnas: {list(t.columns)[:10]}")
        else:
            de_taxon = dict(zip(t[a.col_fago_tax], t[a.col_taxon]))
            filas = []
            for _, fila in esp[esp["acierto_crass"]].iterrows():
                for f in fila["fagos"].split(";"):
                    if f:
                        filas.append({"herramienta": fila.get("herramienta"),
                                      "muestra": fila.get("muestra"),
                                      "fago": f, "taxon": de_taxon.get(f, "Unk")})
            if filas:
                d = pd.DataFrame(filas)
                r = (d.groupby("taxon")
                     .agg(espaciadores=("fago", "size"), fagos=("fago", "nunique"))
                     .reset_index().sort_values("espaciadores", ascending=False))
                r.to_csv(out / "cruce_taxonomia.tsv", sep="\t", index=False)
                print(f"  Fagos alcanzados: {d['fago'].nunique():,} en "
                      f"{r['taxon'].nunique():,} taxones")

    print(f"Escrito en {out}")


if __name__ == "__main__":
    main()
