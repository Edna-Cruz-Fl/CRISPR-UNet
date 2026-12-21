#!/bin/bash
# Modelo final CRISPR-UNet (C1: complemento reverso + ventana 512), particion aleatoria

P=/home/ecruzf/Data_Makarova2025/AnnotatedCRISPRCas/particiones/aleatoria
OUT=runs/final
mkdir -p $OUT

for s in 1 2 3; do
  if [ -f $OUT/aleatoria_s${s}/resumen.json ]; then continue; fi
  echo "$(date '+%F %T') inicio aleatoria_s${s}"
  python train_crispr_unet.py --data_dir $P --out_dir $OUT/aleatoria_s${s} \
      --seed $s --rc_aug --max_len 512 > $OUT/aleatoria_s${s}.log 2>&1
  echo "$(date '+%F %T') fin aleatoria_s${s} (codigo $?)"
done

# Los modelos finales de la particion por genero son los de la ablacion C1
for s in 1 2 3; do
  ln -sfn "$(realpath runs/ablacion/C1_s${s})" $OUT/genero_s${s}
done
