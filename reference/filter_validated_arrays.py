#!/usr/bin/env python3
"""
Script para filtrar arreglos CRISPR validados por Makarova et al. 2025

Criterio: Solo conservar arreglos detectados por CRISPRCasFinder que
se superpongan con arreglos reportados en el paper (overlap >= 1 bp).

Input:  - crispr_arrays_extracted.csv (coordenadas de Makarova)
        - crispr_repeats_annotated.csv (DRs detectados)
        - crispr_spacers_annotated.csv (espaciadores detectados)
Output: - crispr_repeats_validated.csv
        - crispr_spacers_validated.csv
        - rejected_with_subtype.csv (rechazados CON subtipo anotado)
        - rejected_without_subtype.csv (rechazados SIN subtipo)
        - validation_summary.txt

Autor: Edna Cruz
Fecha: 2026-03-25
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Set, Tuple
from collections import defaultdict
import pandas as pd


class ArrayValidator:
    """Valida arreglos CRISPR contra coordenadas de Makarova et al."""
    
    def __init__(self, makarova_csv: str, repeats_csv: str, spacers_csv: str,
                 output_dir: str, log_dir: str, min_overlap: int = 1):
        """
        Inicializa el validador
        
        Args:
            makarova_csv: CSV con coordenadas de Makarova
            repeats_csv: CSV con repetidores anotados
            spacers_csv: CSV con espaciadores anotados
            output_dir: Directorio para salidas
            log_dir: Directorio para logs
            min_overlap: Minimo overlap en bp para considerar valido
        """
        self.makarova_csv = Path(makarova_csv)
        self.repeats_csv = Path(repeats_csv)
        self.spacers_csv = Path(spacers_csv)
        self.output_dir = Path(output_dir)
        self.log_dir = Path(log_dir)
        self.min_overlap = min_overlap
        
        # Crear directorios
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Configurar logging
        self._setup_logging()
        
        # Estadisticas
        self.stats = {
            'makarova_arrays': 0,
            'detected_arrays': 0,
            'validated_arrays': 0,
            'rejected_arrays': 0,
            'rejected_with_subtype': 0,
            'rejected_without_subtype': 0,
            'total_repeats': 0,
            'validated_repeats': 0,
            'total_spacers': 0,
            'validated_spacers': 0,
            'parsing_warnings': 0,
            'arrays_by_overlap': {
                'perfect': 0,
                'high': 0,
                'partial': 0
            }
        }
    
    def _setup_logging(self):
        """Configura logging"""
        log_file = self.log_dir / 'array_validation.log'
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info("="*70)
        self.logger.info("VALIDACION DE ARREGLOS CRISPR vs MAKAROVA ET AL. 2025")
        self.logger.info("="*70)
    
    def load_makarova_arrays(self) -> Dict[Tuple[str, str], List[Tuple[int, int]]]:
        """
        Carga coordenadas de arreglos CRISPR reportados por Makarova
        
        Returns:
            Dict {(assembly_id, contig_id): [(start, end), ...]}
        """
        self.logger.info("\nCargando arreglos de Makarova et al. 2025...")
        
        df = pd.read_csv(self.makarova_csv)
        self.logger.info(f"  Total de arreglos en paper: {len(df):,}")
        
        # Agrupar por contig
        arrays_by_contig = defaultdict(list)
        
        for _, row in df.iterrows():
            key = (row['assembly_id'], row['contig_id'])
            arrays_by_contig[key].append((row['start'], row['end']))
        
        self.logger.info(f"  Arreglos distribuidos en {len(arrays_by_contig):,} contigs")
        self.stats['makarova_arrays'] = len(df)
        
        return dict(arrays_by_contig)
    
    def parse_array_id(self, array_id: str) -> Tuple[str, str]:
        """
        Parsea array_id para extraer assembly_id y contig_id
        
        Formatos soportados:
          - GCF_XXX_NZ_YYY_array_NNNN
          - GCA_XXX_NC_YYY_array_NNNN
          - GCA_XXX_OWXXX.1_array_NNNN
          - GCA_XXX_CAJMUY020000001.1_array_NNNN
        
        Args:
            array_id: ID del arreglo
            
        Returns:
            Tupla (assembly_id, contig_id) o (None, None) si falla
        """
        parts = array_id.split('_array_')
        if len(parts) != 2:
            return None, None
        
        prefix = parts[0]
        
        # Lista de prefijos de contig conocidos
        # Formato general: dos letras mayusculas seguidas de underscore o numero
        contig_prefixes = [
            '_NZ_', '_NC_', '_AP_', '_CP_', '_CU_',  # RefSeq/GenBank estandar
            '_OW', '_OX', '_OY', '_OZ',              # Nuevos formatos GenBank
            '_CAJMUY', '_CAJO', '_CAJ'               # Accessions de proyecto
        ]
        
        # Buscar el primer prefijo que coincida
        for sep in contig_prefixes:
            if sep in prefix:
                parts_split = prefix.split(sep, 1)
                assembly_id = parts_split[0]
                
                # Reconstruir contig_id
                if sep.startswith('_') and len(sep) > 2:
                    # Para _NZ_, _NC_, etc. - conservar el prefijo
                    contig_id = sep[1:] + parts_split[1]
                else:
                    # Para _OW, _CAJMUY, etc. - conservar todo
                    contig_id = sep.lstrip('_') + parts_split[1]
                
                return assembly_id, contig_id
        
        # Si no se encuentra ningun separador conocido
        # Intentar heuristica: buscar patron GCA_XXX.X_RESTO
        # donde RESTO empieza con letra mayuscula
        import re
        match = re.match(r'(GC[AF]_\d+\.\d+)_([A-Z].+)', prefix)
        if match:
            return match.group(1), match.group(2)
        
        return None, None
    
    def calculate_overlap(self, start1: int, end1: int, 
                         start2: int, end2: int) -> int:
        """
        Calcula overlap entre dos intervalos
        
        Args:
            start1, end1: Intervalo 1
            start2, end2: Intervalo 2
            
        Returns:
            Numero de bp de overlap
        """
        overlap_start = max(start1, start2)
        overlap_end = min(end1, end2)
        overlap = max(0, overlap_end - overlap_start + 1)
        return overlap
    
    def validate_array(self, assembly_id: str, contig_id: str,
                      array_start: int, array_end: int,
                      makarova_arrays: Dict) -> Tuple[bool, float]:
        """
        Valida si un arreglo se superpone con coordenadas de Makarova
        
        Args:
            assembly_id: ID del ensamblaje
            contig_id: ID del contig
            array_start: Inicio del arreglo detectado
            array_end: Fin del arreglo detectado
            makarova_arrays: Dict con arreglos de Makarova
            
        Returns:
            Tupla (es_valido, porcentaje_overlap_maximo)
        """
        key = (assembly_id, contig_id)
        
        if key not in makarova_arrays:
            return False, 0.0
        
        max_overlap_pct = 0.0
        
        for mak_start, mak_end in makarova_arrays[key]:
            overlap_bp = self.calculate_overlap(
                array_start, array_end,
                mak_start, mak_end
            )
            
            if overlap_bp >= self.min_overlap:
                detected_length = array_end - array_start + 1
                overlap_pct = (overlap_bp / detected_length) * 100
                max_overlap_pct = max(max_overlap_pct, overlap_pct)
        
        is_valid = max_overlap_pct > 0
        return is_valid, max_overlap_pct
    
    def get_array_coordinates(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Extrae coordenadas y metadata de cada arreglo unico
        
        Args:
            df: DataFrame con repetidores
            
        Returns:
            Dict {array_id: {start, end, assembly_id, contig_id, ...}}
        """
        array_info = {}
        
        for array_id in df['array_id'].unique():
            array_data = df[df['array_id'] == array_id]
            
            # Coordenadas del arreglo completo
            array_start = array_data['start'].min()
            array_end = array_data['end'].max()
            
            # Metadata
            first_row = array_data.iloc[0]
            
            array_info[array_id] = {
                'start': array_start,
                'end': array_end,
                'assembly_id': first_row['assembly_id'],
                'contig_id': first_row['contig_id'],
                'organism': first_row['organism'],
                'system_subtype': first_row['system_subtype'],
                'num_drs': len(array_data)
            }
        
        return array_info
    
    def has_complete_subtype(self, system_subtype: str) -> bool:
        """
        Verifica si un subtipo es completo (no parcial ni Unknown)
        
        Args:
            system_subtype: Subtipo del sistema
            
        Returns:
            True si es completo, False si es parcial/Unknown/unk
        """
        if pd.isna(system_subtype):
            return False
        
        subtype_lower = str(system_subtype).lower()
        
        # Es incompleto si empieza con 'part', es 'unknown' o 'unk'
        if (subtype_lower.startswith('part') or 
            subtype_lower == 'unknown' or 
            subtype_lower == 'unk'):
            return False
        
        return True
    
    def filter_arrays(self, makarova_arrays: Dict) -> Tuple[Set[str], Dict, List[Dict], List[Dict]]:
        """
        Filtra arreglos por validacion contra Makarova
        
        Args:
            makarova_arrays: Dict con arreglos de Makarova
            
        Returns:
            Tupla (validated_arrays, overlap_stats, 
                   rejected_with_subtype, rejected_without_subtype)
        """
        self.logger.info("\nValidando arreglos detectados...")
        
        # Cargar datos
        repeats_df = pd.read_csv(self.repeats_csv)
        self.stats['total_repeats'] = len(repeats_df)
        
        # Extraer coordenadas de arreglos unicos
        array_info = self.get_array_coordinates(repeats_df)
        self.stats['detected_arrays'] = len(array_info)
        
        self.logger.info(f"  Arreglos detectados por CRISPRCasFinder: {len(array_info):,}")
        
        # Validar cada arreglo
        validated_arrays = set()
        overlap_stats = {}
        rejected_with_subtype = []
        rejected_without_subtype = []
        
        for array_id, info in array_info.items():
            # Parsear assembly_id y contig_id del array_id
            # (como verificacion adicional)
            parsed_assembly, parsed_contig = self.parse_array_id(array_id)
            
            if parsed_assembly is None or parsed_contig is None:
                # Usar los del DataFrame si el parsing falla
                self.stats['parsing_warnings'] += 1
                assembly_id = info['assembly_id']
                contig_id = info['contig_id']
            else:
                # Verificar consistencia
                if (parsed_assembly != info['assembly_id'] or 
                    parsed_contig != info['contig_id']):
                    # Usar los del DataFrame (mas confiables)
                    assembly_id = info['assembly_id']
                    contig_id = info['contig_id']
                else:
                    assembly_id = parsed_assembly
                    contig_id = parsed_contig
            
            # Validar
            is_valid, overlap_pct = self.validate_array(
                assembly_id, contig_id,
                info['start'], info['end'],
                makarova_arrays
            )
            
            if is_valid:
                validated_arrays.add(array_id)
                self.stats['validated_arrays'] += 1
                overlap_stats[array_id] = overlap_pct
                
                # Clasificar por overlap
                if overlap_pct >= 99.9:
                    self.stats['arrays_by_overlap']['perfect'] += 1
                elif overlap_pct >= 50:
                    self.stats['arrays_by_overlap']['high'] += 1
                else:
                    self.stats['arrays_by_overlap']['partial'] += 1
            else:
                # Arreglo rechazado
                self.stats['rejected_arrays'] += 1
                
                rejected_info = {
                    'array_id': array_id,
                    'assembly_id': assembly_id,
                    'contig_id': contig_id,
                    'start': info['start'],
                    'end': info['end'],
                    'length_bp': info['end'] - info['start'] + 1,
                    'num_drs': info['num_drs'],
                    'num_spacers': max(0, info['num_drs'] - 1),
                    'organism': info['organism'],
                    'system_subtype': info['system_subtype']
                }
                
                # Clasificar por presencia de subtipo completo
                if self.has_complete_subtype(info['system_subtype']):
                    rejected_with_subtype.append(rejected_info)
                    self.stats['rejected_with_subtype'] += 1
                else:
                    rejected_without_subtype.append(rejected_info)
                    self.stats['rejected_without_subtype'] += 1
        
        self.logger.info(f"  Arreglos validados: {len(validated_arrays):,} ({len(validated_arrays)/len(array_info)*100:.2f}%)")
        self.logger.info(f"  Arreglos rechazados: {self.stats['rejected_arrays']:,} ({self.stats['rejected_arrays']/len(array_info)*100:.2f}%)")
        self.logger.info(f"    - Con subtipo completo: {self.stats['rejected_with_subtype']:,}")
        self.logger.info(f"    - Sin subtipo o parcial: {self.stats['rejected_without_subtype']:,}")
        
        if self.stats['parsing_warnings'] > 0:
            self.logger.info(f"  Advertencias de parsing (ignoradas): {self.stats['parsing_warnings']:,}")
        
        return validated_arrays, overlap_stats, rejected_with_subtype, rejected_without_subtype
    
    def save_validated_data(self, validated_arrays: Set[str]):
        """
        Guarda repetidores y espaciadores de arreglos validados
        
        Args:
            validated_arrays: Set con array_ids validados
        """
        self.logger.info("\nFiltrando y guardando datos validados...")
        
        # Cargar datos completos
        repeats_df = pd.read_csv(self.repeats_csv)
        spacers_df = pd.read_csv(self.spacers_csv)
        
        self.stats['total_spacers'] = len(spacers_df)
        
        # Filtrar por array_id validado
        validated_repeats = repeats_df[repeats_df['array_id'].isin(validated_arrays)]
        validated_spacers = spacers_df[spacers_df['array_id'].isin(validated_arrays)]
        
        self.stats['validated_repeats'] = len(validated_repeats)
        self.stats['validated_spacers'] = len(validated_spacers)
        
        # Guardar CSVs
        repeats_out = self.output_dir / 'crispr_repeats_validated.csv'
        spacers_out = self.output_dir / 'crispr_spacers_validated.csv'
        
        validated_repeats.to_csv(repeats_out, index=False)
        self.logger.info(f"  Repetidores validados: {repeats_out}")
        self.logger.info(f"    Total: {len(validated_repeats):,} DRs ({len(validated_repeats)/len(repeats_df)*100:.2f}%)")
        
        validated_spacers.to_csv(spacers_out, index=False)
        self.logger.info(f"  Espaciadores validados: {spacers_out}")
        self.logger.info(f"    Total: {len(validated_spacers):,} espaciadores ({len(validated_spacers)/len(spacers_df)*100:.2f}%)")
    
    def save_rejected_data(self, rejected_with_subtype: List[Dict],
                          rejected_without_subtype: List[Dict]):
        """
        Guarda informacion de arreglos rechazados
        
        Args:
            rejected_with_subtype: Lista de arreglos rechazados CON subtipo
            rejected_without_subtype: Lista de arreglos rechazados SIN subtipo
        """
        self.logger.info("\nGuardando arreglos rechazados...")
        
        # Convertir a DataFrames
        with_subtype_df = pd.DataFrame(rejected_with_subtype)
        without_subtype_df = pd.DataFrame(rejected_without_subtype)
        
        # Guardar arreglos rechazados
        if not with_subtype_df.empty:
            out_file = self.output_dir / 'rejected_arrays_with_subtype.csv'
            with_subtype_df.to_csv(out_file, index=False)
            self.logger.info(f"  Rechazados CON subtipo: {out_file}")
            self.logger.info(f"    Total: {len(with_subtype_df):,} arreglos")
        
        if not without_subtype_df.empty:
            out_file = self.output_dir / 'rejected_arrays_without_subtype.csv'
            without_subtype_df.to_csv(out_file, index=False)
            self.logger.info(f"  Rechazados SIN subtipo: {out_file}")
            self.logger.info(f"    Total: {len(without_subtype_df):,} arreglos")
        
        # Guardar DRs y espaciadores completos de rechazados
        self._save_rejected_details(rejected_with_subtype, rejected_without_subtype)
    
    def _save_rejected_details(self, rejected_with: List[Dict], 
                              rejected_without: List[Dict]):
        """
        Guarda DRs y espaciadores completos de arreglos rechazados
        """
        self.logger.info("\nGuardando detalles de DRs y espaciadores rechazados...")
        
        repeats_df = pd.read_csv(self.repeats_csv)
        spacers_df = pd.read_csv(self.spacers_csv)
        
        # Rechazados CON subtipo
        if rejected_with:
            array_ids_with = set([r['array_id'] for r in rejected_with])
            
            repeats_with = repeats_df[repeats_df['array_id'].isin(array_ids_with)]
            spacers_with = spacers_df[spacers_df['array_id'].isin(array_ids_with)]
            
            repeats_with.to_csv(
                self.output_dir / 'rejected_repeats_with_subtype.csv',
                index=False
            )
            spacers_with.to_csv(
                self.output_dir / 'rejected_spacers_with_subtype.csv',
                index=False
            )
            
            self.logger.info(f"    DRs rechazados CON subtipo: {len(repeats_with):,}")
            self.logger.info(f"    Espaciadores rechazados CON subtipo: {len(spacers_with):,}")
        
        # Rechazados SIN subtipo
        if rejected_without:
            array_ids_without = set([r['array_id'] for r in rejected_without])
            
            repeats_without = repeats_df[repeats_df['array_id'].isin(array_ids_without)]
            spacers_without = spacers_df[spacers_df['array_id'].isin(array_ids_without)]
            
            repeats_without.to_csv(
                self.output_dir / 'rejected_repeats_without_subtype.csv',
                index=False
            )
            spacers_without.to_csv(
                self.output_dir / 'rejected_spacers_without_subtype.csv',
                index=False
            )
            
            self.logger.info(f"    DRs rechazados SIN subtipo: {len(repeats_without):,}")
            self.logger.info(f"    Espaciadores rechazados SIN subtipo: {len(spacers_without):,}")
    
    def save_summary(self, overlap_stats: Dict):
        """Guarda resumen de validacion"""
        summary_file = self.output_dir / 'validation_summary.txt'
        
        self.logger.info(f"\nGuardando resumen en: {summary_file}")
        
        with open(summary_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("VALIDACION DE ARREGLOS CRISPR vs MAKAROVA ET AL. 2025\n")
            f.write("="*70 + "\n\n")
            
            f.write("CRITERIO DE VALIDACION:\n")
            f.write(f"  Un arreglo es valido si se superpone (>= {self.min_overlap} bp)\n")
            f.write(f"  con al menos un arreglo reportado por Makarova et al.\n\n")
            
            f.write("ARREGLOS:\n")
            f.write(f"  Reportados por Makarova: {self.stats['makarova_arrays']:,}\n")
            f.write(f"  Detectados por CRISPRCasFinder: {self.stats['detected_arrays']:,}\n")
            f.write(f"  Validados: {self.stats['validated_arrays']:,} ({self.stats['validated_arrays']/self.stats['detected_arrays']*100:.2f}%)\n")
            f.write(f"  Rechazados: {self.stats['rejected_arrays']:,} ({self.stats['rejected_arrays']/self.stats['detected_arrays']*100:.2f}%)\n\n")
            
            f.write("ARREGLOS RECHAZADOS (CLASIFICACION):\n")
            f.write(f"  Con subtipo completo anotado: {self.stats['rejected_with_subtype']:,}\n")
            f.write(f"  Sin subtipo o parcial: {self.stats['rejected_without_subtype']:,}\n\n")
            
            f.write("CLASIFICACION POR OVERLAP (validados):\n")
            f.write(f"  Overlap perfecto (>=99.9%): {self.stats['arrays_by_overlap']['perfect']:,}\n")
            f.write(f"  Overlap alto (50-99%): {self.stats['arrays_by_overlap']['high']:,}\n")
            f.write(f"  Overlap parcial (1-49%): {self.stats['arrays_by_overlap']['partial']:,}\n\n")
            
            f.write("REPETIDORES:\n")
            f.write(f"  Total detectados: {self.stats['total_repeats']:,}\n")
            f.write(f"  Validados: {self.stats['validated_repeats']:,} ({self.stats['validated_repeats']/self.stats['total_repeats']*100:.2f}%)\n")
            f.write(f"  Rechazados: {self.stats['total_repeats']-self.stats['validated_repeats']:,} ({(self.stats['total_repeats']-self.stats['validated_repeats'])/self.stats['total_repeats']*100:.2f}%)\n\n")
            
            f.write("ESPACIADORES:\n")
            f.write(f"  Total detectados: {self.stats['total_spacers']:,}\n")
            f.write(f"  Validados: {self.stats['validated_spacers']:,} ({self.stats['validated_spacers']/self.stats['total_spacers']*100:.2f}%)\n")
            f.write(f"  Rechazados: {self.stats['total_spacers']-self.stats['validated_spacers']:,} ({(self.stats['total_spacers']-self.stats['validated_spacers'])/self.stats['total_spacers']*100:.2f}%)\n\n")
            
            # Ejemplos de overlap
            if overlap_stats:
                f.write("EJEMPLOS DE ARREGLOS VALIDADOS (Top 10 por overlap):\n")
                sorted_overlaps = sorted(overlap_stats.items(), 
                                       key=lambda x: x[1], 
                                       reverse=True)
                for array_id, overlap_pct in sorted_overlaps[:10]:
                    f.write(f"  {array_id}: {overlap_pct:.1f}% overlap\n")
            
            f.write("\nARCHIVOS GENERADOS:\n")
            f.write("  Validados:\n")
            f.write("    - crispr_repeats_validated.csv\n")
            f.write("    - crispr_spacers_validated.csv\n")
            f.write("  Rechazados con subtipo completo:\n")
            f.write("    - rejected_arrays_with_subtype.csv\n")
            f.write("    - rejected_repeats_with_subtype.csv\n")
            f.write("    - rejected_spacers_with_subtype.csv\n")
            f.write("  Rechazados sin subtipo o parcial:\n")
            f.write("    - rejected_arrays_without_subtype.csv\n")
            f.write("    - rejected_repeats_without_subtype.csv\n")
            f.write("    - rejected_spacers_without_subtype.csv\n")
        
        self.logger.info("  Resumen guardado")
    
    def run(self):
        """Ejecuta el pipeline de validacion"""
        try:
            # Paso 1: Cargar arreglos de Makarova
            makarova_arrays = self.load_makarova_arrays()
            
            # Paso 2: Validar arreglos detectados
            validated_arrays, overlap_stats, rejected_with, rejected_without = \
                self.filter_arrays(makarova_arrays)
            
            # Paso 3: Guardar datos validados
            self.save_validated_data(validated_arrays)
            
            # Paso 4: Guardar arreglos rechazados
            self.save_rejected_data(rejected_with, rejected_without)
            
            # Paso 5: Guardar resumen
            self.save_summary(overlap_stats)
            
            self.logger.info(f"\n{'='*70}")
            self.logger.info("VALIDACION COMPLETADA EXITOSAMENTE")
            self.logger.info(f"{'='*70}\n")
            
            return True
            
        except Exception as e:
            self.logger.error(f"\nERROR CRITICO: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Funcion principal"""
    parser = argparse.ArgumentParser(
        description='Validar arreglos CRISPR contra coordenadas de Makarova et al. 2025'
    )
    
    parser.add_argument(
        '--makarova-csv',
        required=True,
        help='CSV con coordenadas de Makarova (crispr_arrays_extracted.csv)'
    )
    
    parser.add_argument(
        '--repeats-csv',
        required=True,
        help='CSV con repetidores anotados'
    )
    
    parser.add_argument(
        '--spacers-csv',
        required=True,
        help='CSV con espaciadores anotados'
    )
    
    parser.add_argument(
        '--output-dir',
        required=True,
        help='Directorio para archivos validados'
    )
    
    parser.add_argument(
        '--log-dir',
        required=True,
        help='Directorio para logs'
    )
    
    parser.add_argument(
        '--min-overlap',
        type=int,
        default=1,
        help='Minimo overlap en bp para validar (default: 1)'
    )
    
    args = parser.parse_args()
    
    # Crear y ejecutar validador
    validator = ArrayValidator(
        makarova_csv=args.makarova_csv,
        repeats_csv=args.repeats_csv,
        spacers_csv=args.spacers_csv,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        min_overlap=args.min_overlap
    )
    
    success = validator.run()
    return 0 if success else 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
