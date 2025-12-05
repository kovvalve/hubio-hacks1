"""Mapping controller - orchestrates the field mapping pipeline."""
import os
import json
import csv
import glob
import time
import traceback
import sys
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import AppConfig
from models.faiss_store import FAISSStore
from models.llm_client import LLMClient
from models.csv_processor import CSVProcessor
from models.mapping_generator import MappingGenerator
from utils.helpers import parse_llm_json_response


class MappingController:
    """Controller for field mapping operations."""
    
    def __init__(self, config: AppConfig):
        """Initialize mapping controller with configuration."""
        self.config = config
        self.faiss_store = FAISSStore(config.embedding_model, config.ref_chunk_size_words)
        self.llm_client = LLMClient(config.groq_api_key, config.chat_model)
        self.csv_processor = CSVProcessor()
        self.mapping_generator = MappingGenerator(
            self.llm_client, 
            config.sleep_seconds_between_batches
        )
        
        # Ensure output directory exists
        os.makedirs(config.output_dir, exist_ok=True)
    
    def initialize(self) -> None:
        """Initialize FAISS index with reference documents."""
        print("\n[1/3] Loading reference documents and building FAISS index...")
        self.faiss_store.load_reference_docs(self.config.reference_docs)
    
    def process_all_files(self) -> List[str]:
        """Process all CSV files in input directory."""
        print(f"\n[2/3] Scanning {self.config.input_dir} for CSV files...")
        csv_files = glob.glob(os.path.join(self.config.input_dir, "*.csv"))
        
        if not csv_files:
            print(f"  ❌ No CSV files found in {self.config.input_dir}")
            return []
        
        print(f"  ✓ Found {len(csv_files)} CSV file(s)")
        
        print(f"\n[3/3] Processing {len(csv_files)} CSV file(s)...")
        print(f"  ⏱ Delay between files: {self.config.delay_between_files} seconds (to avoid rate limits)")
        
        results = []
        for idx, csv_path in enumerate(csv_files, 1):
            print(f"\n📄 File {idx}/{len(csv_files)}")
            result = self.process_single_file(csv_path)
            if result:
                results.append(csv_path)
            
            # Add delay between files (except after the last one)
            if idx < len(csv_files) and self.config.delay_between_files > 0:
                print(f"  ⏳ Waiting {self.config.delay_between_files} seconds before next file...")
                time.sleep(self.config.delay_between_files)
        
        return results
    
    def process_single_file(self, csv_path: str) -> Optional[str]:
        """Process a single CSV file and generate mappings."""
        filename = os.path.basename(csv_path)
        print(f"\n{'='*60}")
        print(f"Processing: {filename}")
        print(f"{'='*60}")
        
        try:
            # Extract fields from CSV
            print(f"  [LOG] Starting field extraction from CSV...")
            fields = self.csv_processor.extract_fields(csv_path)
            print(f"  [LOG] Field extraction complete: {len(fields)} fields extracted")
            
            if not fields:
                print(f"  ⚠ No fields found in {filename}, skipping...")
                return None
            
            # STEP 1: Client → GWH Mapping
            print(f"\n  [STEP 1] Mapping Client Fields → Guidewire (GWH)...")
            print(f"  [LOG] Starting FAISS search for {len(fields)} fields...")
            field_matches_step1 = {}
            field_info_map = {}
            
            unique_fields = set()
            duplicate_count = 0
            processed_count = 0
            for field_info in tqdm(fields, desc="  Searching", leave=False):
                field_name = field_info["name"]
                
                # Track duplicates
                if field_name in field_info_map:
                    duplicate_count += 1
                else:
                    unique_fields.add(field_name)
                
                field_info_map[field_name] = field_info
                
                # Combine field name and description for better search
                search_query = field_name
                if field_info["description"]:
                    search_query = f"{field_name}: {field_info['description']}"
                
                field_matches_step1[field_name] = self.faiss_store.search(
                    search_query, 
                    self.config.faiss_top_k
                )
                processed_count += 1
            
            print(f"  [LOG] FAISS search complete: {processed_count} fields searched")
            if duplicate_count > 0:
                print(f"  ⚠ Found {duplicate_count} duplicate field names (using last occurrence)")
            print(f"  → Unique fields: {len(unique_fields)}, Total fields processed: {len(field_matches_step1)}")
            print(f"  [LOG] field_matches_step1 dictionary has {len(field_matches_step1)} entries")
            
            # Generate Step 1 mappings (Client → GWH)
            batch_size = self.config.csv_batch_size_fields
            num_batches = (len(field_matches_step1) + batch_size - 1) // batch_size
            print(f"  [LOG] Starting Step 1 LLM mapping generation...")
            print(f"  → Processing {len(field_matches_step1)} unique fields in {num_batches} batch(es) of ~{batch_size} fields each")
            print(f"  → Total field_matches_step1 items: {len(field_matches_step1)}")
            
            step1_result_json = self.mapping_generator.generate_step1_mappings(
                field_matches_step1, 
                field_info_map, 
                batch_size
            )
            print(f"  [LOG] Step 1 LLM generation complete. Response length: {len(step1_result_json)} chars")
            
            # Determine expected fields (all unique fields except _PROP/_DYNPROP)
            expected_fields = set()
            for field_name in field_matches_step1.keys():
                if not (field_name.endswith("_PROP") or field_name.endswith("_DYNPROP")):
                    expected_fields.add(field_name)
            
            # Parse Step 1 results and cache them
            print(f"  [LOG] Starting Step 1 result parsing...")
            step1_mappings = self._parse_step1_results(step1_result_json, expected_fields, field_info_map)
            print(f"  [LOG] Step 1 parsing complete: {len(step1_mappings)} mappings created")
            cache_path = self._save_step1_cache(filename, step1_mappings)
            print(f"  ✓ Step 1 completed. Cached {len(step1_mappings)} Client→GWH mappings to {cache_path}")
            
            # STEP 2: GWH → HH Mapping
            print(f"\n  [STEP 2] Mapping Guidewire (GWH) → Hubio Hub (HH)...")
            print(f"  [LOG] Starting Step 2 FAISS search for {len(step1_mappings)} GWH fields...")
            
            # Create GWH field matches for step 2
            gwh_matches_step2 = {}
            gwh_fields_with_mappings = 0
            for client_field, gwh_data in step1_mappings.items():
                gwh_field = gwh_data.get("gwh_column_name", "")
                if gwh_field:
                    # Search for GWH → HH mappings
                    gwh_matches_step2[client_field] = self.faiss_store.search(
                        gwh_field,
                        self.config.faiss_top_k
                    )
                    gwh_fields_with_mappings += 1
                else:
                    gwh_matches_step2[client_field] = []
            
            print(f"  [LOG] Step 2 FAISS search complete: {gwh_fields_with_mappings} fields with GWH mappings, {len(gwh_matches_step2)} total entries")
            print(f"  [LOG] Starting Step 2 LLM mapping generation...")
            
            # Generate Step 2 mappings (GWH → HH)
            step2_result_json = self.mapping_generator.generate_step2_mappings(
                step1_mappings,
                gwh_matches_step2,
                batch_size
            )
            print(f"  [LOG] Step 2 LLM generation complete. Response length: {len(step2_result_json)} chars")
            
            # Parse and save final results
            print(f"  [LOG] Starting final result parsing and saving...")
            output_path = self._save_final_mappings(filename, step1_mappings, step2_result_json)
            print(f"  [LOG] Final results saved to: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"  ❌ Error processing {filename}: {e}")
            traceback.print_exc()
            return None
    
    def _parse_step1_results(self, result_json: str, expected_fields: set, field_info_map: dict) -> dict:
        """Parse Step 1 (Client → GWH) results and ensure all expected fields are included."""
        print(f"    [LOG] Parsing Step 1 results (input length: {len(result_json)} chars)...")
        parsed = parse_llm_json_response(result_json)
        print(f"    [LOG] Parsed {len(parsed)} items from Step 1 results")
        step1_mappings = {}
        valid_items = 0
        invalid_items = 0
        
        for idx, item in enumerate(parsed):
            if isinstance(item, dict):
                client_field = item.get("client_field_name", "")
                if not client_field:
                    invalid_items += 1
                    if idx < 5:  # Log first few invalid items
                        print(f"    [LOG] Item {idx}: Missing client_field_name: {item}")
                    continue
                
                gwh_field = item.get("gwh_column_name", "")
                confidence = item.get("confidence", 0.0)
                reason = item.get("reason", "")
                
                step1_mappings[client_field] = {
                    "gwh_column_name": gwh_field,
                    "confidence": confidence,
                    "reason": reason
                }
                valid_items += 1
            else:
                invalid_items += 1
                if idx < 5:
                    print(f"    [LOG] Item {idx}: Not a dict, type: {type(item)}")
        
        # Ensure all expected fields are included (fill in missing ones)
        missing_fields = expected_fields - set(step1_mappings.keys())
        if missing_fields:
            print(f"    [LOG] Adding {len(missing_fields)} missing fields with empty mappings...")
            for field_name in missing_fields:
                step1_mappings[field_name] = {
                    "gwh_column_name": "",
                    "confidence": 0.0,
                    "reason": "Field not returned by model - added with empty mapping"
                }
        
        print(f"    [LOG] Created {len(step1_mappings)} Step 1 mappings (valid: {valid_items}, invalid: {invalid_items}, added: {len(missing_fields)})")
        return step1_mappings
    
    def _save_step1_cache(self, filename: str, step1_mappings: dict) -> str:
        """Save Step 1 (Client → GWH) results to cache file."""
        base_name = filename.replace(".csv", "").replace("_normalized", "").replace("_mapping", "")
        table_name = base_name.split("_")[0] if "_" in base_name else base_name
        
        cache_filename = f"{table_name}_step1_cache.json"
        cache_path = os.path.join(self.config.output_dir, cache_filename)
        
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(step1_mappings, f, indent=2, ensure_ascii=False)
        
        return cache_path
    
    def _save_final_mappings(self, filename: str, step1_mappings: dict, step2_result_json: str) -> str:
        """Combine Step 1 and Step 2 results and save final mappings to CSV and JSON files."""
        # Extract table name from input filename
        base_name = filename.replace(".csv", "").replace("_normalized", "").replace("_mapping", "")
        table_name = base_name.split("_")[0] if "_" in base_name else base_name
        
        # CSV output path
        csv_output_filename = filename.replace(".csv", "_mapping.csv")
        csv_output_path = os.path.join(self.config.output_dir, csv_output_filename)
        
        # JSON output path (simplified format)
        json_output_filename = f"{table_name}.json"
        json_output_path = os.path.join(self.config.output_dir, json_output_filename)
        
        try:
            # Parse Step 2 (GWH → HH) results
            print(f"  [LOG] Parsing Step 2 results (input length: {len(step2_result_json)} chars)...")
            parsed_step2 = parse_llm_json_response(step2_result_json)
            print(f"  [LOG] Parsed {len(parsed_step2)} items from Step 2 results")
            step2_mappings = {}
            valid_step2 = 0
            invalid_step2 = 0
            
            for idx, item in enumerate(parsed_step2):
                if isinstance(item, dict):
                    client_field = item.get("client_field_name", "")
                    if not client_field:
                        invalid_step2 += 1
                        if idx < 5:
                            print(f"  [LOG] Step 2 item {idx}: Missing client_field_name: {item}")
                        continue
                    
                    hh_field = item.get("hh_column_name", "")
                    confidence = item.get("confidence", 0.0)
                    step2_mappings[client_field] = {
                        "hh_column_name": hh_field,
                        "confidence": confidence
                    }
                    valid_step2 += 1
                else:
                    invalid_step2 += 1
                    if idx < 5:
                        print(f"  [LOG] Step 2 item {idx}: Not a dict, type: {type(item)}")
            
            # Ensure all Step 1 fields are included in Step 2 (fill in missing ones)
            missing_step2_fields = set(step1_mappings.keys()) - set(step2_mappings.keys())
            if missing_step2_fields:
                print(f"  [LOG] Adding {len(missing_step2_fields)} missing Step 2 fields with empty mappings...")
                for field_name in missing_step2_fields:
                    step2_mappings[field_name] = {
                        "hh_column_name": "",
                        "confidence": 0.0
                    }
            
            print(f"  [LOG] Step 2 mappings: {len(step2_mappings)} created (valid: {valid_step2}, invalid: {invalid_step2}, added: {len(missing_step2_fields)})")
            
            # Combine Step 1 and Step 2 results
            print(f"  [LOG] Combining Step 1 ({len(step1_mappings)} items) and Step 2 ({len(step2_mappings)} items) results...")
            rows = []
            json_data = []
            combined_count = 0
            
            for client_field, step1_data in step1_mappings.items():
                gwh_field = step1_data.get("gwh_column_name", "")
                step1_confidence = step1_data.get("confidence", 0.0)
                step1_reason = step1_data.get("reason", "")
                
                # Get Step 2 results
                step2_data = step2_mappings.get(client_field, {})
                hh_field = step2_data.get("hh_column_name", "")
                step2_confidence = step2_data.get("confidence", 0.0)
                
                # Use Step 2 confidence if available, otherwise Step 1
                final_confidence = step2_confidence if step2_confidence > 0 else step1_confidence
                
                # CSV row with all columns
                rows.append({
                    "client_field_name": client_field,
                    "gwh_column_name": gwh_field,
                    "hh_column_name": hh_field,
                    "confidence": final_confidence,
                    "reason": step1_reason
                })
                
                # JSON row with simplified structure
                json_data.append({
                    "client_field": client_field,
                    "gwh": gwh_field,
                    "hubio_mapped_field": hh_field,
                    "confidence_level": final_confidence
                })
                combined_count += 1
            
            print(f"  [LOG] Combined {combined_count} final mappings from {len(step1_mappings)} Step 1 items")
            if not rows:
                raise ValueError("No valid mappings found")
            
            # Save as CSV
            fieldnames = ["client_field_name", "gwh_column_name", "hh_column_name", "confidence", "reason"]
            with open(csv_output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            
            print(f"  ✓ Saved CSV output to: {csv_output_path} ({len(rows)} mappings)")
            
            # Save as JSON
            with open(json_output_path, "w", encoding="utf-8") as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            
            print(f"  ✓ Saved JSON output to: {json_output_path} ({len(json_data)} mappings)")
            
            return csv_output_path
            
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            print(f"  ⚠ Error parsing Step 2 response: {e}")
            print(f"  → Saving raw response to {csv_output_path.replace('.csv', '_step2_raw.json')}")
            with open(csv_output_path.replace(".csv", "_step2_raw.json"), "w") as f:
                f.write(step2_result_json)
            return None

