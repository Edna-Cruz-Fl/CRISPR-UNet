#!/usr/bin/env python3
"""
limpiar_dr_falsa_pilercr.py
Quita la DR de sobra por arreglo de una tabla pilercr_drs.tsv ya extraida, sin
volver a extraer nada.

Sirve cuando no se sabe con certeza de que salida cruda vino una tabla, o
cuando hay varias copias de la carpeta de resultados: la DR falsa se reconoce
dentro de la propia tabla.

COMO SE RECONOCE
  Cada bloque del DETAIL REPORT de PILER-CR termina con una linea de resumen
  cuyo primer campo es el numero de copias del arreglo y el segundo la longitud
  de la repeticion, con el mismo formato que una DR. En la tabla extraida esa
  linea queda como el ULTIMO renglon del grupo (reg_id, array_id), en orden de
  archivo, y cumple dos cosas a la vez:
    1. rompe el orden ascendente de las posiciones (su dr_start es menor que el
       del renglon anterior del mismo grupo), y
    2. su dr_start es igual al numero de DR reales del grupo, es decir, al
       numero de renglones del grupo menos ella misma.
  Solo se quita el renglon que cumple las dos; cualquier otro caso se reporta y
  se deja como esta.

USO
  python limpiar_dr_falsa_pilercr.py pilercr_drs.tsv            # escribe pilercr_drs.tsv.limpio
  python limpiar_dr_falsa_pilercr.py pilercr_drs.tsv --en_sitio # reemplaza, con copia .bak_dr_falsa
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tabla")
    ap.add_argument("--en_sitio", action="store_true")
    a = ap.parse_args()

    p = Path(a.tabla)
    d = pd.read_csv(p, sep="\t")
    claves = [c for c in ["muestra", "reg_id", "array_id"] if c in d.columns]
    d["_orden"] = range(len(d))

    quitar, raros = [], []
    for k, g in d.groupby(claves, sort=False):
        g = g.sort_values("_orden")
        if len(g) < 2:
            continue
        ult, prev = g.iloc[-1], g.iloc[-2]
        rompe = ult["dr_start"] < prev["dr_start"]
        cuenta = ult["dr_start"] == len(g) - 1
        if rompe and cuenta:
            quitar.append(ult["_orden"])
        elif rompe or cuenta:
            raros.append({**dict(zip(claves, k if isinstance(k, tuple) else (k,))),
                          "dr_start_ultima": int(ult["dr_start"]),
                          "dr_start_anterior": int(prev["dr_start"]),
                          "renglones": len(g),
                          "rompe_orden": bool(rompe), "coincide_cuenta": bool(cuenta)})

    print(f"{p.name}: {len(d):,} renglones, {d.groupby(claves).ngroups:,} grupos "
          f"(reg_id, array_id)")
    print(f"  DR falsas identificadas: {len(quitar):,}")
    if raros:
        r = pd.DataFrame(raros)
        r.to_csv(str(p) + ".casos_dudosos.tsv", sep="\t", index=False)
        print(f"  Casos que cumplen solo una de las dos condiciones y NO se tocan: {len(r)} "
              f"(ver {p.name}.casos_dudosos.tsv)")
    if not quitar:
        print("  No hay nada que quitar: la tabla ya esta limpia")
        return

    limpio = d[~d["_orden"].isin(quitar)].drop(columns="_orden")
    if a.en_sitio:
        shutil.copy2(p, str(p) + ".bak_dr_falsa")
        limpio.to_csv(p, sep="\t", index=False)
        print(f"  Escrito en {p} ({len(limpio):,} renglones); copia en {p.name}.bak_dr_falsa")
    else:
        salida = str(p) + ".limpio"
        limpio.to_csv(salida, sep="\t", index=False)
        print(f"  Escrito en {salida} ({len(limpio):,} renglones)")


if __name__ == "__main__":
    main()
