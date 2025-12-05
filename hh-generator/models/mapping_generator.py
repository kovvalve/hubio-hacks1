"""Mapping generator model for creating field mappings using LLM."""
import json
import time
from typing import List, Dict
from .llm_client import LLMClient


class MappingGenerator:
    """Generates field mappings using LLM."""
    
    def __init__(self, llm_client: LLMClient, delay_between_batches: float = 2.0):
        """Initialize mapping generator."""
        self.llm_client = llm_client
        self.delay_between_batches = delay_between_batches
    
    def generate_step1_mappings(
        self, 
        field_matches: Dict[str, List[Dict]], 
        field_info_map: Dict[str, Dict],
        batch_size: int = 10
    ) -> str:
        """Generate Step 1 mappings: Client Field → Guidewire (GWH) field.
        
        Uses master_mapping_guide.txt + pc_raw_to_gwh_column_mapping.json
        """
        all_results = []
        items_list = list(field_matches.items())
        total_batches = (len(items_list) + batch_size - 1) // batch_size
        print(f"    [LOG] Step 1: Total items to process: {len(items_list)}, batch size: {batch_size}, total batches: {total_batches}")
        
        for batch_num, i in enumerate(range(0, len(items_list), batch_size), 1):
            try:
                batch = items_list[i:i + batch_size]
                print(f"    [LOG] Step 1 batch {batch_num}/{total_batches}: Starting (processing {len(batch)} fields)...")
                batch_data = []
                
                for field_name, matches in batch:
                    field_info = field_info_map.get(field_name, {"name": field_name, "description": ""})
                    
                    # Collect top 2 matches as context
                    retrieved_chunks = []
                    for match in matches[:2]:
                        chunk_text = match.get("match_text", "")
                        words = chunk_text.split()[:200]
                        truncated = " ".join(words)
                        if len(chunk_text) > len(truncated):
                            truncated += "..."
                        retrieved_chunks.append(truncated)
                    
                    batch_data.append({
                        "client_field_name": field_name,
                        "field_description": field_info.get("description", "")[:200],
                        "retrieved_reference_chunks": retrieved_chunks
                    })
                
                prompt = self._create_step1_prompt(batch_data)
                print(f"    [LOG] Step 1 batch {batch_num}/{total_batches}: Prompt created ({len(prompt)} chars, {len(batch_data)} items)")
            
                estimated_tokens = len(batch_data) * 100
                print(f"    [LOG] Step 1 batch {batch_num}/{total_batches}: Calling LLM...")
                resp = self.llm_client.chat_completion(
                    [{"role": "user", "content": prompt}],
                    temperature=0.15,
                    max_tokens=min(max(estimated_tokens, 2000), 16000)
                )
                
                response_content = resp.choices[0].message.content
                all_results.append(response_content)
                print(f"    [LOG] Step 1 batch {batch_num}/{total_batches}: LLM response received ({len(response_content)} chars)")
                print(f"    ✓ Step 1 batch {batch_num}/{total_batches} completed")
                
                if i + batch_size < len(items_list) and self.delay_between_batches > 0:
                    time.sleep(self.delay_between_batches)
            except Exception as e:
                print(f"    ❌ Error in Step 1 batch {batch_num}/{total_batches}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print(f"    [LOG] Step 1: Collected {len(all_results)} batch responses")
        combined_result = "\n".join(all_results)
        print(f"    [LOG] Step 1: Combined result length: {len(combined_result)} chars")
        print(f"    [LOG] Step 1: Expected {len(items_list)} items, got {len(all_results)} batch responses")
        return combined_result
    
    def generate_step2_mappings(
        self,
        step1_mappings: Dict[str, Dict],
        gwh_matches: Dict[str, List[Dict]],
        batch_size: int = 10
    ) -> str:
        """Generate Step 2 mappings: Guidewire (GWH) field → Hubio Hub (HH) field.
        
        Uses master_mapping_guide.txt + gwh_to_hh_column_mapping.json
        """
        all_results = []
        items_list = [(field, data) for field, data in step1_mappings.items()]
        total_batches = (len(items_list) + batch_size - 1) // batch_size
        
        for batch_num, i in enumerate(range(0, len(items_list), batch_size), 1):
            try:
                batch = items_list[i:i + batch_size]
                print(f"    [LOG] Step 2 batch {batch_num}/{total_batches}: Starting (processing {len(batch)} fields)...")
                batch_data = []
                
                for client_field, step1_data in batch:
                    gwh_field = step1_data.get("gwh_column_name", "")
                    matches = gwh_matches.get(client_field, [])
                    
                    # Collect top 2 matches as context
                    retrieved_chunks = []
                    for match in matches[:2]:
                        chunk_text = match.get("match_text", "")
                        words = chunk_text.split()[:200]
                        truncated = " ".join(words)
                        if len(chunk_text) > len(truncated):
                            truncated += "..."
                        retrieved_chunks.append(truncated)
                    
                    batch_data.append({
                        "client_field_name": client_field,
                        "gwh_column_name": gwh_field,
                        "retrieved_reference_chunks": retrieved_chunks
                    })
                
                prompt = self._create_step2_prompt(batch_data)
                print(f"    [LOG] Step 2 batch {batch_num}/{total_batches}: Prompt created ({len(prompt)} chars, {len(batch_data)} items)")
                estimated_tokens = len(batch_data) * 100
                
                print(f"    [LOG] Step 2 batch {batch_num}/{total_batches}: Calling LLM...")
                resp = self.llm_client.chat_completion(
                    [{"role": "user", "content": prompt}],
                    temperature=0.15,
                    max_tokens=min(max(estimated_tokens, 2000), 16000)
                )
                
                response_content = resp.choices[0].message.content
                all_results.append(response_content)
                print(f"    [LOG] Step 2 batch {batch_num}/{total_batches}: LLM response received ({len(response_content)} chars)")
                print(f"    ✓ Step 2 batch {batch_num}/{total_batches} completed")
                
                if i + batch_size < len(items_list) and self.delay_between_batches > 0:
                    time.sleep(self.delay_between_batches)
            except Exception as e:
                print(f"    ❌ Error in Step 2 batch {batch_num}/{total_batches}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print(f"    [LOG] Step 2: Collected {len(all_results)} batch responses")
        combined_result = "\n".join(all_results)
        print(f"    [LOG] Step 2: Combined result length: {len(combined_result)} chars")
        print(f"    [LOG] Step 2: Expected {len(items_list)} items, got {len(all_results)} batch responses")
        return combined_result
    
    def _create_step1_prompt(self, batch_data: List[Dict]) -> str:
        """Create LLM prompt for Step 1: Client → GWH mapping."""
        # Count non-_PROP fields in this batch and list them explicitly
        non_prop_fields = []
        prop_fields = []
        for f in batch_data:
            field_name = f.get("client_field_name", "")
            if field_name.endswith("_PROP") or field_name.endswith("_DYNPROP"):
                prop_fields.append(field_name)
            else:
                non_prop_fields.append(field_name)
        
        expected_count = len(non_prop_fields)
        non_prop_list = ", ".join(non_prop_fields[:10])
        if len(non_prop_fields) > 10:
            non_prop_list += f", ... and {len(non_prop_fields) - 10} more"
        
        return f"""Map client fields to Guidewire (GWH) `pc_* table.field` columns.

STEP 1: Client Field → Guidewire Field
- Use format: `pc_table.columnname` (e.g., pc_job.jobnumber, pc_pacost.standardamountbilling)
- Common tables: pc_job, pc_policyperiod, pc_pacost, pc_patransaction, pc_personalvehiclecov, pc_personalautocov
- If no match, set gwh_column_name to empty string and confidence to 0.0

IMPORTANT: Use the retrieved_reference_chunks provided for each field - these contain relevant mapping examples and context from the training documents. Use them to inform your mapping decisions.

CRITICAL REQUIREMENT - YOU MUST RETURN ALL FIELDS:
1. EXCLUDE fields ending with _PROP or _DYNPROP completely (do not include them in output).
2. INCLUDE ALL OTHER FIELDS from the input below, even if:
   - They have no description
   - You cannot find a mapping
   - They seem like system fields
   - You are not confident about them

YOU MUST RETURN EXACTLY {expected_count} JSON ENTRIES - one for each of these fields:
{non_prop_list}

REQUIRED OUTPUT FORMAT:
Return ONLY a JSON array with exactly {expected_count} entries. Each entry must have:
- client_field_name (exact field name from input)
- gwh_column_name (pc_table.field or empty string "")
- confidence (0.0 to 1.0)
- reason (explanation)

Example output format:
[
  {{"client_field_name": "JobNumber", "gwh_column_name": "pc_job.jobnumber", "confidence": 0.95, "reason": "Direct match"}},
  {{"client_field_name": "CreateTime", "gwh_column_name": "pc_job.createtime", "confidence": 0.95, "reason": "Direct match"}},
  {{"client_field_name": "UnknownField", "gwh_column_name": "", "confidence": 0.0, "reason": "No match found"}}
]

VERIFICATION: After creating your response, count the entries. You must have exactly {expected_count} entries (excluding any _PROP/_DYNPROP fields).

Input fields ({len(batch_data)} total, {expected_count} non-_PROP to return):
{json.dumps(batch_data, indent=1)}
"""
    
    def _create_step2_prompt(self, batch_data: List[Dict]) -> str:
        """Create LLM prompt for Step 2: GWH → HH mapping."""
        # Count non-_PROP fields
        non_prop_count = sum(1 for f in batch_data if not (f.get("client_field_name", "").endswith("_PROP") or f.get("client_field_name", "").endswith("_DYNPROP")))
        
        return f"""Map Guidewire (GWH) fields to Hubio Hub (HH) `table.field` columns.

STEP 2: Guidewire Field → Hubio Hub Field
- Use format: `table.field` (e.g., pc_fin_transactions_information.stdamount_billing)
- IMPORTANT: Use the retrieved_reference_chunks provided for each field - these contain GWH→HH mapping rules and examples from the training documents.
- If no match or GWH is empty, set hh_column_name to empty string and confidence to 0.0

CRITICAL REQUIREMENT - YOU MUST RETURN ALL FIELDS:
1. EXCLUDE fields ending with _PROP or _DYNPROP completely (do not include them in output).
2. INCLUDE ALL OTHER FIELDS from the input below, even if GWH is empty or you cannot find a match.

YOU MUST RETURN EXACTLY {non_prop_count} JSON ENTRIES - one for each non-_PROP field in the input.

REQUIRED OUTPUT FORMAT:
Return ONLY a JSON array with exactly {non_prop_count} entries. Each entry must have:
- client_field_name (exact field name from input)
- hh_column_name (table.field or empty string "")
- confidence (0.0 to 1.0)

Example output format:
[
  {{"client_field_name": "JobNumber", "hh_column_name": "get_transactions.jobnumber", "confidence": 0.95}},
  {{"client_field_name": "CreateTime", "hh_column_name": "pc_job.createtime", "confidence": 0.95}},
  {{"client_field_name": "UnmappedField", "hh_column_name": "", "confidence": 0.0}}
]
Note: If the input contains "ID_PROP" or "CREATETIME_PROP", do NOT include them in the output array.

GWH fields to map ({len(batch_data)} total, {non_prop_count} non-_PROP to return):
{json.dumps(batch_data, indent=1)}
"""

