#!/usr/bin/env python3
"""Reparacion completa de result.json - Version final"""

import re
import json

input_file = '/home/ecruzf/Data_Makarova2025/AnnotatedCRISPRCas/crisprcasfinder_0326/Result_extracted_regions_clean_1773602854/result.json'
output_file = '/home/ecruzf/Data_Makarova2025/AnnotatedCRISPRCas/crisprcasfinder_0326/Result_extracted_regions_clean_1773602854/result_fixed.json'

print("="*70)
print("REPARACION DE result.json")
print("="*70)

with open(input_file, 'r') as f:
    content = f.read()

print(f"\nTamano original: {len(content):,} caracteres")

# Reparaciones
fixes_applied = []

# Fix 1: "Cas":[} -> "Cas":[]
pattern1 = r'"Cas":\[\s*\}'
matches1 = len(re.findall(pattern1, content))
if matches1 > 0:
    content = re.sub(pattern1, '"Cas":[]', content)
    fixes_applied.append(f'Cas array vacio mal formado: {matches1} casos')
    print(f"  Fix 1: {matches1} casos de Cas array vacio")

# Fix 2: "Crisprs":[} -> "Crisprs":[]
pattern2 = r'"Crisprs":\[\s*\}'
matches2 = len(re.findall(pattern2, content))
if matches2 > 0:
    content = re.sub(pattern2, '"Crisprs":[]', content)
    fixes_applied.append(f'Crisprs array vacio mal formado: {matches2} casos')
    print(f"  Fix 2: {matches2} casos de Crisprs array vacio")

# Fix 3: }]\n,\n"Cas":[] -> }]\n,"Cas":[]
# Eliminar salto de linea despues de coma
pattern3 = r'\}\]\s*,\s*"Cas"'
matches3 = len(re.findall(pattern3, content))
if matches3 > 0:
    content = re.sub(pattern3, '}]\n,"Cas"', content)
    fixes_applied.append(f'Formato de coma corregido: {matches3} casos')
    print(f"  Fix 3: {matches3} casos de formato de coma")

# Fix 4: EL CRITICO - Agregar cierre de objeto faltante
# }],"Cas":[],\n{ -> }],"Cas":[]}\n,{
# Este patron detecta cuando falta el } despues de "Cas":[]
pattern4 = r'(\],"Cas":\[\]),(\s*\{)'
matches4 = len(re.findall(pattern4, content))
if matches4 > 0:
    content = re.sub(pattern4, r'\1}\n,\2', content)
    fixes_applied.append(f'Cierre de objeto agregado: {matches4} casos')
    print(f"  Fix 4: {matches4} casos de cierre de objeto faltante")

print(f"\nTotal de tipos de reparaciones: {len(fixes_applied)}")

# Validar
print("\n" + "="*70)
print("VALIDANDO JSON...")
print("="*70)

try:
    data = json.loads(content)
    print("\nJSON COMPLETAMENTE VALIDO")
    print(f"\nEstadisticas:")
    print(f"  Secuencias totales: {len(data.get('Sequences', []))}")
    
    # Contar CRISPRs
    total_crisprs = 0
    for seq in data.get('Sequences', []):
        total_crisprs += len(seq.get('Crisprs', []))
    print(f"  Arreglos CRISPR: {total_crisprs}")
    
    # Guardar
    print(f"\nGuardando en: {output_file}")
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    print("\n" + "="*70)
    print("REPARACION COMPLETADA")
    print("="*70)
    
    print("\nReparaciones aplicadas:")
    for i, fix in enumerate(fixes_applied, 1):
        print(f"  {i}. {fix}")
    
except json.JSONDecodeError as e:
    print(f"\nError persistente:")
    print(f"  Linea: {e.lineno}")
    print(f"  Columna: {e.colno}")
    print(f"  Mensaje: {e.msg}")
    
    # Guardar parcial
    with open('result_partial.json', 'w') as f:
        f.write(content)
    
    print(f"\nGuardado parcial en: result_partial.json")
    print(f"\nInspeccionar error:")
    print(f"  sed -n '{max(1, e.lineno-5)},{e.lineno+5}p' result_partial.json")
    
    # Mostrar contexto
    print(f"\nContexto del error:")
    lines = content.split('\n')
    start = max(0, e.lineno - 6)
    end = min(len(lines), e.lineno + 5)
    
    for i in range(start, end):
        marker = " >>> " if i == e.lineno - 1 else "     "
        line_num = f"{i+1:6d}"
        print(f"{marker}{line_num}: {lines[i]}")
