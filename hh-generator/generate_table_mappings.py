#!/usr/bin/env python3
"""Generate visual mapping files linking raw->GWH->HH column mappings."""
import json
import os
from pathlib import Path
from typing import Dict, List, Any


def load_json_file(file_path: str) -> Dict:
    """Load JSON file."""
    with open(file_path, "r") as f:
        return json.load(f)


def flatten_etl_columns(etl_column: List[Dict]) -> Dict[str, str]:
    """Flatten ETLColumn array into a simple dict mapping."""
    result = {}
    if isinstance(etl_column, list) and len(etl_column) > 0:
        # ETLColumn is a list with one dict containing all mappings
        if isinstance(etl_column[0], dict):
            result = etl_column[0]
    return result


def find_hh_tables_for_gwh_table(gwh_table: str, gwh_to_hh_mapping: Dict) -> List[Dict]:
    """Find all HH tables that use a given GWH table."""
    matching_hh_tables = []
    
    for hh_table_name, hh_table_info in gwh_to_hh_mapping.items():
        gwh_source_tables = hh_table_info.get("GWHSourceTables", [])
        if gwh_table in gwh_source_tables:
            matching_hh_tables.append({
                "hh_table": hh_table_name,
                "hh_target_table": hh_table_info.get("HHTargetTable", hh_table_name),
                "description": hh_table_info.get("description", ""),
                "gwh_source_tables": gwh_source_tables,
                "etl_columns": flatten_etl_columns(hh_table_info.get("ETLColumn", [])),
                "join_conditions": hh_table_info.get("_join_conditions", []),
                "column_dependencies": hh_table_info.get("_column_dependencies", {})
            })
    
    return matching_hh_tables


def generate_table_mapping(
    raw_table_name: str,
    raw_table_info: Dict,
    gwh_to_hh_mapping: Dict,
    output_dir: str
) -> None:
    """Generate mapping file for a single table."""
    gwh_table = raw_table_info.get("GWSourceTable", "")
    raw_to_gwh_columns = flatten_etl_columns(raw_table_info.get("ETLColumn", []))
    raw_column_dependencies = raw_table_info.get("_column_dependencies", {})
    
    # Get all GWH column names from raw_to_gwh mapping
    gwh_column_names = set(raw_to_gwh_columns.values())
    
    # Find all HH tables that use this GWH table
    hh_tables = find_hh_tables_for_gwh_table(gwh_table, gwh_to_hh_mapping)
    
    # Build output structure
    output_data = {
        "table_name": raw_table_name,
        "gwh_source_table": gwh_table,
        "pc_raw_to_gw": {
            "gwh_table": gwh_table,
            "columns": raw_to_gwh_columns,
            "column_dependencies": raw_column_dependencies,
            "total_columns": len(raw_to_gwh_columns)
        },
        "gwh_to_hh": {
            "hh_tables": []
        },
        "diff_hh_gwh": {
            "hh_tables": []
        }
    }
    
    # Add HH table mappings and diff analysis
    for hh_table_info in hh_tables:
        # Filter ETL columns that reference this GWH table
        # In gwh_to_hh mapping, keys are like "pc_job.jobnumber" and values are HH column names
        relevant_columns = {}
        for gwh_col_expr, hh_col in hh_table_info["etl_columns"].items():
            # Check if the key (GWH column expression) references our GWH table
            if isinstance(gwh_col_expr, str):
                if f"{gwh_table}." in gwh_col_expr or gwh_col_expr.startswith(gwh_table):
                    relevant_columns[gwh_col_expr] = hh_col
        
        # If no direct column matches but table is in source tables, include all columns
        # This handles cases where the table is used in joins but columns aren't explicitly referenced
        if not relevant_columns and gwh_table in hh_table_info.get("gwh_source_tables", []):
            # Include all columns that might be derived from this table
            relevant_columns = hh_table_info["etl_columns"]
        
        hh_table_data = {
            "hh_table_name": hh_table_info["hh_table"],
            "hh_target_table": hh_table_info["hh_target_table"],
            "description": hh_table_info["description"],
            "columns": relevant_columns,
            "total_columns": len(relevant_columns),
            "join_conditions": hh_table_info["join_conditions"],
            "column_dependencies": hh_table_info["column_dependencies"]
        }
        output_data["gwh_to_hh"]["hh_tables"].append(hh_table_data)
        
        # Build diff_hh_gwh section
        all_hh_columns = hh_table_info["etl_columns"]
        columns_from_this_gwh = {}
        columns_from_other_sources = {}
        computed_columns = {}
        
        for gwh_col_expr, hh_col in all_hh_columns.items():
            # Check if column comes from this GWH table
            if isinstance(gwh_col_expr, str):
                if f"{gwh_table}." in gwh_col_expr or gwh_col_expr.startswith(gwh_table):
                    columns_from_this_gwh[hh_col] = gwh_col_expr
                # Check if it's a computed/derived column (contains functions, expressions)
                elif any(func in gwh_col_expr.lower() for func in ["concat", "count", "sum", "avg", "max", "min", "case", "when"]):
                    computed_columns[hh_col] = gwh_col_expr
                # Otherwise it's from another GWH table
                else:
                    columns_from_other_sources[hh_col] = gwh_col_expr
        
        # Find GWH columns that don't have corresponding HH columns
        hh_column_names = set(all_hh_columns.values())
        gwh_columns_not_in_hh = gwh_column_names - hh_column_names
        
        # Find HH columns that don't come from this GWH table
        hh_columns_not_from_this_gwh = set(all_hh_columns.values()) - set(columns_from_this_gwh.keys())
        
        diff_data = {
            "hh_table_name": hh_table_info["hh_table"],
            "hh_target_table": hh_table_info["hh_target_table"],
            "all_hh_columns": dict(all_hh_columns),
            "total_hh_columns": len(all_hh_columns),
            "columns_from_this_gwh_table": columns_from_this_gwh,
            "columns_from_other_gwh_tables": columns_from_other_sources,
            "computed_derived_columns": computed_columns,
            "gwh_columns_not_mapped_to_hh": list(gwh_columns_not_in_hh),
            "hh_columns_not_from_this_gwh": list(hh_columns_not_from_this_gwh),
            "summary": {
                "total_hh_columns": len(all_hh_columns),
                "from_this_gwh_table": len(columns_from_this_gwh),
                "from_other_sources": len(columns_from_other_sources),
                "computed_derived": len(computed_columns),
                "gwh_columns_unmapped": len(gwh_columns_not_in_hh),
                "hh_columns_from_other_tables": len(hh_columns_not_from_this_gwh)
            }
        }
        output_data["diff_hh_gwh"]["hh_tables"].append(diff_data)
    
    output_data["gwh_to_hh"]["total_hh_tables"] = len(hh_tables)
    output_data["diff_hh_gwh"]["total_hh_tables"] = len(hh_tables)
    
    # Save to file
    output_filename = f"{raw_table_name}.json"
    output_path = os.path.join(output_dir, output_filename)
    
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)
    
    print(f"✓ Generated: {output_filename} ({len(raw_to_gwh_columns)} raw->GWH columns, {len(hh_tables)} HH tables)")


def main():
    """Main function to generate all table mappings."""
    # Paths
    base_dir = Path(__file__).parent
    raw_to_gwh_path = base_dir / "training-docs" / "pc_raw_to_gwh_column_mapping 1.json"
    gwh_to_hh_path = base_dir / "training-docs" / "gwh_to_hh_column_mapping.json"
    output_dir = base_dir / "output1"
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(exist_ok=True)
    
    # Load JSON files
    print("Loading mapping files...")
    raw_to_gwh_mapping = load_json_file(str(raw_to_gwh_path))
    gwh_to_hh_mapping = load_json_file(str(gwh_to_hh_path))
    
    print(f"✓ Loaded {len(raw_to_gwh_mapping)} raw tables")
    print(f"✓ Loaded {len(gwh_to_hh_mapping)} HH tables\n")
    
    # Generate mapping for each raw table
    print("Generating table mappings...")
    print("=" * 60)
    
    for raw_table_name, raw_table_info in raw_to_gwh_mapping.items():
        generate_table_mapping(
            raw_table_name,
            raw_table_info,
            gwh_to_hh_mapping,
            str(output_dir)
        )
    
    print("=" * 60)
    print(f"\n✓ Completed! Generated {len(raw_to_gwh_mapping)} mapping files in {output_dir}")


if __name__ == "__main__":
    main()

