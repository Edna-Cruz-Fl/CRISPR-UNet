#!/usr/bin/env bash
# unet_s1_metagenomica.sh
# CRISPR-UNet (modelo de la semilla 1 de la particion aleatoria) sobre las diez
# muestras metagenomicas, con la configuracion de inferencia y posprocesamiento
# seleccionada en validacion (derivacion_posproceso_ref3_081226.log), igual que
# en la seccion 2.6.
#
# RUTAS
#   El checkpoint vive bajo script_resnet/runs/final/, porque asi lo escribio
#   crisprunet_C1_train_final.sh, que se corrio desde script_resnet (ver tambien
#   ejemplo_ejecutar_tools.txt, donde --ckpt runs/final/aleatoria_s1/best.pth es
#   relativo a ese directorio). El script se mueve ahi antes de ejecutar.
#
# Las cuatro herramientas comparadoras NO se repiten: sus resultados de
# septiembre siguen siendo validos y los loci consenso se arman con ellos.
#
# Ningun contig supera 1 Mb (el maximo es 659,984 nt), asi que no hay que
# fragmentar ni remapear coordenadas: el motor procesa los FASTA tal cual, con
# los mismos encabezados que vieron las otras herramientas.
#
# USO
#   conda activate crispr_unet
#   bash unet_s1_metagenomica.sh            # las diez muestras
#   bash unet_s1_metagenomica.sh s201       # una muestra (clave del script de extraccion)
#
# Autora: Edna Cruz
# Fecha: 2026-12-15
set -euo pipefail

BASE=/home/ecruzf/crispr_resnet
SCRIPT_DIR=$BASE/script_resnet
PREDICT=$SCRIPT_DIR/crispr_unet_predict.py
CKPT=$SCRIPT_DIR/runs/final/aleatoria_s1/best.pth
FASTA_DIR=$BASE/metagenomic_dataset
OUT_BASE=$BASE/metagenomica/unet_s1
PRED_DIR=$BASE/metagenomica/pred
LISTAS=$BASE/metagenomica/listas_temp

# Configuracion seleccionada en validacion (identica a la de la seccion 2.6)
PP="--combinar centro --tta_rc --sigma 1.0 --threshold 0.4 \
--min_one_run 1 --min_zero_run 1 --spacer_min 22 --spacer_max 93 \
--dr_len_tol_pct 0.15 --sim_small 0.19 --sim_large 0.5 --min_drs 3"

declare -A FASTAS=(
  [s201]=S201_contigs_pe.fasta
  [s329]=S329_contigs_pe.fasta
  [s2817]=S2817_contigs_pe.fasta
  [normal03]=Meta_Normal03_contigs_pe.fasta
  [normal05]=Meta_Normal05_contigs_pe.fasta
  [normal10]=Meta_Normal10_contigs_pe.fasta
  [obese02]=Meta_Obese02_contigs_pe.fasta
  [obese10]=Meta_Obese10_contigs_pe.fasta
  [17dm]=17DM_contigs_pe.fasta
  [4dm]=4DM_contigs_pe.fasta
)
ORDEN=(normal03 normal05 normal10 obese02 obese10 s201 s329 s2817 17dm 4dm)

ETIQUETA=${1:-all}
mkdir -p "$LISTAS" "$OUT_BASE/$ETIQUETA" "$PRED_DIR"

LISTA=$LISTAS/lista_unet_s1_$ETIQUETA.txt
: > "$LISTA"
if [[ $ETIQUETA == all ]]; then
  for m in "${ORDEN[@]}"; do echo "${FASTAS[$m]}" >> "$LISTA"; done
else
  [[ -v FASTAS[$ETIQUETA] ]] || { echo "Muestra desconocida: $ETIQUETA"; exit 1; }
  echo "${FASTAS[$ETIQUETA]}" >> "$LISTA"
fi

while read -r f; do
  [[ -f $FASTA_DIR/$f ]] || { echo "FASTA no encontrado: $FASTA_DIR/$f"; exit 1; }
done < "$LISTA"
[[ -f $PREDICT ]] || { echo "No se encontro $PREDICT"; exit 1; }
if [[ ! -f $CKPT ]]; then
  echo "No se encontro el checkpoint $CKPT"
  echo "Copias de best.pth bajo $BASE (para ajustar CKPT):"
  find "$BASE" -name best.pth -path '*aleatoria_s1*' 2>/dev/null | head
  exit 1
fi

echo "Muestras  : $(wc -l < "$LISTA")"
echo "Checkpoint: $CKPT"
echo "Salida    : $OUT_BASE/$ETIQUETA"

cd "$SCRIPT_DIR"
# shellcheck disable=SC2086
python "$PREDICT" \
  --lista "$LISTA" \
  --dir_fasta "$FASTA_DIR" \
  --ckpt "$CKPT" \
  --out_dir "$OUT_BASE/$ETIQUETA" \
  $PP --formato_benchmark

# Mismos nombres que en la seccion 2.6, para el paso de loci consenso
cp "$OUT_BASE/$ETIQUETA/crispr_unet_drs.tsv"    "$PRED_DIR/crispr_unet_s1_drs.tsv"
cp "$OUT_BASE/$ETIQUETA/crispr_unet_arrays.tsv" "$PRED_DIR/crispr_unet_s1_arrays.tsv"

echo
echo "Arreglos  : $OUT_BASE/$ETIQUETA/arreglos_candidatos.tsv"
echo "Formato de comparacion: $PRED_DIR/crispr_unet_s1_{drs,arrays}.tsv"
echo "Tiempos   : $OUT_BASE/$ETIQUETA/resumen_por_genoma.tsv (para la seccion 3.9)"
echo "Reporte   : $OUT_BASE/$ETIQUETA/reporte_final.txt"
