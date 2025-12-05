"""CSV processing model for extracting fields from input files."""
import pandas as pd
from typing import List, Dict


class CSVProcessor:
    """Processes CSV files to extract field information."""
    
    @staticmethod
    def extract_fields(csv_path: str) -> List[Dict[str, str]]:
        """Extract fields from vertical table format with descriptions."""
        df = pd.read_csv(csv_path)
        df = df.dropna(axis=1, how="all")
        df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
        
        cols = [c.lower().strip() for c in df.columns]
        
        if "field name" in cols:
            field_col = df.columns[cols.index("field name")]
            desc_col = None
            if "field description" in cols:
                desc_col = df.columns[cols.index("field description")]
            
            fields_with_desc = []
            for idx, row in df.iterrows():
                field_name = str(row[field_col]).strip()
                if field_name and field_name.lower() != "nan":
                    field_desc = ""
                    if desc_col:
                        field_desc = str(row[desc_col]).strip() if pd.notna(row[desc_col]) else ""
                    
                    fields_with_desc.append({
                        "name": field_name,
                        "description": field_desc
                    })
            
            print(f"  ✓ Detected vertical table — {len(fields_with_desc)} fields found")
            if desc_col:
                desc_count = sum(1 for f in fields_with_desc if f["description"])
                print(f"  ✓ {desc_count} fields have descriptions")
            return fields_with_desc
        
        print("  ⚠ No vertical table detected → Using column names instead")
        return [{"name": col, "description": ""} for col in df.columns]

