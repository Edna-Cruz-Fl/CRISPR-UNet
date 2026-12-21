#!/bin/bash
# Estudio de ablacion de CRISPR-UNet: 9 variantes x 3 semillas (particion por genero)

P=/home/ecruzf/Data_Makarova2025/AnnotatedCRISPRCas/particiones/genero
OUT=runs/ablacion
mkdir -p $OUT

declare -A V=(
  [V0]=""
  [V1]="--rc_aug"
  [V2]="--sin_dilataciones"
  [V3]="--norm batch"
  [V4]="--bloques_cuello 1"
  [V5]="--sin_skip"
  [V6]="--arch cnn_plana"
  [V7]="--max_len 512"
  [V8]="--atencion 1"
  [C1]="--rc_aug --max_len 512"
)

for v in V0 V1 V2 V3 V4 V5 V6 V7 V8 C1; do
  for s in 1 2 3; do
    if [ -f $OUT/${v}_s${s}/resumen.json ]; then
      echo "$(date '+%F %T') ${v}_s${s} ya existe, se omite"
      continue
    fi
    echo "$(date '+%F %T') inicio ${v}_s${s}"
    python train_crispr_unet.py --data_dir $P --out_dir $OUT/${v}_s${s} \
        --seed $s ${V[$v]} > $OUT/${v}_s${s}.log 2>&1
    echo "$(date '+%F %T') fin ${v}_s${s} (codigo $?)"
  done
done
