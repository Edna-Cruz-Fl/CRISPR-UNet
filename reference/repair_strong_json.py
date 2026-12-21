#!/usr/bin/env python3
"""Reparacion agresiva - version corregida para lineas separadas"""

import json

input_file = 'result_partial.json'
output_file = 'result_fixed.json'

print("Reparacion agresiva v2...")

with open(input_file, 'r') as f:
    lines = f.readlines()

print(f"Lineas totales: {len(lines):,}")

fixed_lines = []
i = 0
changes = 0

while i < len(lines):
    line = lines[i]
    
    # Patron: }]\n,\n"Cas":[],\n{
    # Necesitamos agregar } despues de "Cas":[]
    if (i + 2 < len(lines) and
        line.strip() == ',' and
        '"Cas":[],' in lines[i+1] and
        lines[i+2].strip() == '{'):
        
        # Agregar la linea de coma
        fixed_lines.append(line)
        
        # Modificar la linea "Cas":[], para agregar } antes de la coma
        cas_line = lines[i+1].rstrip()
        if cas_line.endswith(','):
            # Cambiar "Cas":[], por "Cas":[]}
            cas_line = cas_line[:-1] + '}\n'
            fixed_lines.append(cas_line)
            
            # Agregar una coma antes del siguiente objeto
            fixed_lines.append(',\n')
            
            changes += 1
            i += 2  # Saltar la linea que ya procesamos
            continue
    
    # Agregar linea sin cambios
    fixed_lines.append(line)
    i += 1

content = ''.join(fixed_lines)

print(f"Cambios realizados: {changes}")
print(f"Lineas finales: {len(fixed_lines):,}")

# Validar
print("\nValidando JSON...")
try:
    data = json.loads(content)
    print("JSON VALIDO")
    print(f"  Secuencias: {len(data['Sequences'])}")
    
    # Contar CRISPRs
    total_crisprs = 0
    for seq in data.get('Sequences', []):
        total_crisprs += len(seq.get('Crisprs', []))
    print(f"  Arreglos CRISPR: {total_crisprs}")
    
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"\nGuardado en: {output_file}")
    print("REPARACION COMPLETADA")
    
except json.JSONDecodeError as e:
    print(f"Error en linea {e.lineno}: {e.msg}")
    
    with open('result_partial.json', 'w') as f:
        f.write(content)
    
    print(f"\nGuardado parcial. Inspeccionar:")
    print(f"  sed -n '{e.lineno-5},{e.lineno+5}p' result_partial.json")
    
    # Mostrar contexto
    lines_list = content.split('\n')
    start = max(0, e.lineno - 6)
    end = min(len(lines_list), e.lineno + 5)
    
    print(f"\nContexto:")
    for idx in range(start, end):
        marker = " >>> " if idx == e.lineno - 1 else "     "
        print(f"{marker}{idx+1:6d}: {lines_list[idx]}")
