"""Helper utility functions."""
import json
import re
from typing import List, Dict, Any


def parse_llm_json_response(response_text: str) -> List[Dict[str, Any]]:
    """Parse LLM JSON response, handling markdown code blocks and multiple arrays.
    
    Handles cases where multiple JSON arrays are separated by newlines (from batched processing).
    """
    json_str = response_text.strip()
    
    # Extract JSON from markdown code blocks
    if "```json" in json_str:
        parts = json_str.split("```json")
        json_str = ""
        for part in parts[1:]:
            json_str += part.split("```")[0].strip() + "\n"
    elif "```" in json_str:
        parts = json_str.split("```")
        if len(parts) >= 3:
            json_str = parts[1].strip()
    
    # Try to parse as single JSON array first
    try:
        parsed = json.loads(json_str)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass
    
    # If that failed, we likely have multiple JSON arrays (from batched processing)
    # Strategy: Find all JSON arrays by looking for balanced brackets
    all_parsed = []
    
    # Method 1: Split by looking for array boundaries and parse each separately
    # Look for patterns like "]\n[" or standalone arrays
    parts = re.split(r'\]\s*\n\s*\[', json_str)
    
    for i, part in enumerate(parts):
        # Add brackets back
        if i == 0:
            # First part: add closing bracket
            part = part.rstrip() + ']'
        elif i == len(parts) - 1:
            # Last part: add opening bracket
            part = '[' + part.lstrip()
        else:
            # Middle parts: add both brackets
            part = '[' + part.strip() + ']'
        
        try:
            parsed_part = json.loads(part)
            if isinstance(parsed_part, list):
                all_parsed.extend(parsed_part)
        except:
            pass
    
    # Method 2: If splitting didn't work, try to find all JSON arrays using bracket matching
    if not all_parsed:
        i = 0
        while i < len(json_str):
            if json_str[i] == '[':
                # Find matching closing bracket
                bracket_count = 0
                start = i
                for j in range(i, len(json_str)):
                    if json_str[j] == '[':
                        bracket_count += 1
                    elif json_str[j] == ']':
                        bracket_count -= 1
                        if bracket_count == 0:
                            # Found complete array
                            array_str = json_str[start:j+1]
                            try:
                                parsed_part = json.loads(array_str)
                                if isinstance(parsed_part, list):
                                    all_parsed.extend(parsed_part)
                            except:
                                pass
                            i = j + 1
                            break
                else:
                    i += 1
            else:
                i += 1
    
    # Method 3: Try line-by-line parsing (for single-line arrays)
    if not all_parsed:
        for line in json_str.split("\n"):
            line = line.strip()
            if not line or not line.startswith('['):
                continue
            try:
                parsed_part = json.loads(line)
                if isinstance(parsed_part, list):
                    all_parsed.extend(parsed_part)
            except:
                pass
    
    if all_parsed:
        return all_parsed
    else:
        # Last resort: try to find any valid JSON array
        json_array_pattern = r'\[[\s\S]*?\]'
        matches = re.findall(json_array_pattern, json_str)
        for match in matches:
            try:
                parsed = json.loads(match)
                if isinstance(parsed, list):
                    return parsed
            except:
                pass
        
        raise ValueError(f"Could not parse JSON from LLM response. Response length: {len(response_text)} chars, found {len(all_parsed)} items so far")

