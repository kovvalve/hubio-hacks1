"""LLM client model for Groq API interactions."""
import time
import re
import traceback
import json
import os
from typing import List, Dict, Optional

# Always try to import Groq (needed for normal runs)
try:
    from groq import Groq
    from groq._exceptions import RateLimitError
    GROQ_AVAILABLE = True
except ImportError:
    # Groq not installed - only allow this in test mode
    GROQ_AVAILABLE = False
    Groq = None
    RateLimitError = None

# Check for test mode
TEST_MODE = os.environ.get("TEST_MODE", "false").lower() == "true"


class MockResponse:
    """Mock response object that mimics Groq API response."""
    class Choice:
        class Message:
            def __init__(self, content):
                self.content = content
        def __init__(self, content):
            self.message = self.Message(content)
    
    def __init__(self, content):
        self.choices = [self.Choice(content)]


class LLMClient:
    """Manages Groq LLM API calls with rate limit handling."""
    
    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile"):
        """Initialize LLM client."""
        self.test_mode = TEST_MODE
        if not self.test_mode:
            # Normal mode: Groq must be available
            if not GROQ_AVAILABLE:
                raise ImportError("Groq library not available. Install with: pip install groq")
            self.client = Groq(api_key=api_key)
        else:
            # Test mode: Groq not needed
            self.client = None
        self.model = model
    
    def chat_completion(
        self, 
        messages: List[Dict[str, str]], 
        temperature: float = 0, 
        max_tokens: Optional[int] = None,
        max_retries: int = 3
    ) -> any:
        """Safely call Groq API with error handling and rate limit retry logic."""
        # Test mode: return mock responses
        if self.test_mode:
            return self._mock_response(messages)
        
        for attempt in range(max_retries):
            try:
                params = {
                    "model": self.model, 
                    "messages": messages, 
                    "temperature": temperature
                }
                if max_tokens:
                    params["max_tokens"] = max_tokens
                return self.client.chat.completions.create(**params)
            except Exception as e:
                # Check if it's a RateLimitError (only available when Groq is imported)
                if not self.test_mode and GROQ_AVAILABLE and RateLimitError and isinstance(e, RateLimitError):
                    error_msg = str(e)
                    wait_time = 60  # Default to 60 seconds
                    
                    # Extract wait time from error message
                    time_match = re.search(r'try again in ([\d.]+)s', error_msg, re.IGNORECASE)
                    if time_match:
                        wait_time = int(float(time_match.group(1))) + 5  # Add 5 second buffer
                    
                    if attempt < max_retries - 1:
                        print(f"  ⏳ Rate limit hit. Waiting {wait_time} seconds before retry ({attempt + 1}/{max_retries})...")
                        time.sleep(wait_time)
                        continue
                    else:
                        print(f"  ❌ Rate limit exceeded. Please wait {wait_time} seconds and try again.")
                        print(f"  💡 Consider upgrading to Dev Tier for higher limits: https://console.groq.com/settings/billing")
                        raise
                
                # Handle other errors
                print("🔥 Groq Error:", e)
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff
                    print(f"  ⏳ Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
                traceback.print_exc()
                raise
    
    def _mock_response(self, messages: List[Dict[str, str]]) -> MockResponse:
        """Generate mock LLM response for testing."""
        # Extract the prompt to understand what we're mapping
        prompt = messages[0]["content"] if messages else ""
        
        # Check if this is Step 1 (Client → GWH) or Step 2 (GWH → HH)
        is_step1 = "STEP 1" in prompt or "Client Field → Guidewire" in prompt or "Map client fields to Guidewire" in prompt
        is_step2 = "STEP 2" in prompt or "Guidewire Field → Hubio Hub" in prompt or "Map Guidewire" in prompt
        
        # Extract batch data from prompt - look for "Fields to map" or "GWH fields to map" section
        batch_data = []
        try:
            # Look for the JSON array after "Fields to map" or "GWH fields to map" or similar
            search_phrase = None
            if "Fields to map" in prompt:
                search_phrase = "Fields to map"
            elif "GWH fields to map" in prompt:
                search_phrase = "GWH fields to map"
            elif "fields to map" in prompt.lower():
                # Case-insensitive search
                idx_lower = prompt.lower().find("fields to map")
                search_phrase = prompt[idx_lower:idx_lower+13]  # "fields to map"
            
            if search_phrase:
                # Find the JSON array after this text
                idx = prompt.find(search_phrase)
                remaining = prompt[idx:]
                
                # Find the first '[' that starts the data array (after "Fields to map (X total):")
                lines = remaining.split('\n')
                json_start_in_prompt = -1
                for line_idx, line in enumerate(lines):
                    stripped = line.strip()
                    if stripped.startswith('['):
                        # Found the start of JSON array
                        chars_before = len('\n'.join(lines[:line_idx]))
                        json_start_in_line = line.find('[')
                        json_start_in_prompt = idx + chars_before + json_start_in_line
                        break
                
                if json_start_in_prompt >= 0:
                    # Use a more robust method: try to parse incrementally
                    # Start from the opening bracket and try to find the matching closing bracket
                    # while handling escaped characters properly
                    remaining_from_start = prompt[json_start_in_prompt:]
                    
                    # Use a state machine to find the matching bracket
                    bracket_count = 0
                    in_string = False
                    escape_next = False
                    json_end = -1
                    
                    for i, char in enumerate(remaining_from_start):
                        if escape_next:
                            escape_next = False
                            continue
                        if char == '\\':
                            escape_next = True
                            continue
                        if char == '"' and not escape_next:
                            in_string = not in_string
                            continue
                        if not in_string:
                            if char == '[':
                                bracket_count += 1
                            elif char == ']':
                                bracket_count -= 1
                                if bracket_count == 0:
                                    json_end = i + 1
                                    break
                    
                    if json_end > 0:
                        batch_data_str = remaining_from_start[:json_end]
                        try:
                            batch_data = json.loads(batch_data_str)
                        except json.JSONDecodeError as e:
                            if self.test_mode:
                                # Try to extract just the client_field_name from each item as fallback
                                import re
                                # Find all client_field_name values
                                matches = re.findall(r'"client_field_name"\s*:\s*"([^"]+)"', batch_data_str)
                                if matches:
                                    # Create minimal batch_data from field names only
                                    batch_data = [{"client_field_name": name} for name in matches]
                                    if self.test_mode:
                                        print(f"      ⚠ Mock: JSON parse failed, extracted {len(batch_data)} field names as fallback")
                                else:
                                    raise
                            else:
                                raise
        except Exception as e:
            # Fallback: try to find any JSON array in the prompt
            try:
                # Find all potential JSON arrays
                json_start = prompt.find('[')
                if json_start >= 0:
                    remaining = prompt[json_start:]
                    bracket_count = 0
                    json_end = -1
                    for i, char in enumerate(remaining):
                        if char == '[':
                            bracket_count += 1
                        elif char == ']':
                            bracket_count -= 1
                            if bracket_count == 0:
                                json_end = i + 1
                                break
                    if json_end > 0:
                        batch_data_str = remaining[:json_end]
                        batch_data = json.loads(batch_data_str)
            except Exception as parse_error:
                # Last resort: try to extract using regex-like approach
                import re
                # Look for JSON array pattern
                matches = re.findall(r'\[[\s\S]*?\]', prompt)
                for match in matches:
                    try:
                        batch_data = json.loads(match)
                        if isinstance(batch_data, list) and len(batch_data) > 0:
                            break
                    except:
                        continue
        
        # Generate mock responses
        results = []
        if not batch_data:
            # If we couldn't parse batch data, return empty array
            if self.test_mode:
                print(f"      ⚠ Mock: Could not extract batch_data from prompt (prompt length: {len(prompt)})")
            return MockResponse("[]")
        
        if self.test_mode:
            print(f"      → Mock: Extracted {len(batch_data)} items from batch_data")
        
        for item in batch_data:
            if is_step1:
                # Step 1: Client → GWH
                client_field = item.get("client_field_name", "")
                # Mock some GWH mappings
                if "job" in client_field.lower() or "id" in client_field.lower():
                    gwh = "pc_job.jobnumber" if "job" in client_field.lower() else "pc_job.id"
                elif "premium" in client_field.lower() or "amount" in client_field.lower():
                    gwh = "pc_pacost.standardamountbilling"
                elif "transaction" in client_field.lower():
                    gwh = "pc_patransaction.transactionnumber"
                else:
                    gwh = ""
                
                results.append({
                    "client_field_name": client_field,
                    "gwh_column_name": gwh,
                    "confidence": 0.85 if gwh else 0.2,
                    "reason": f"Mock mapping for {client_field}"
                })
            elif is_step2:
                # Step 2: GWH → HH
                client_field = item.get("client_field_name", "")
                gwh_field = item.get("gwh_column_name", "")
                # Mock HH mapping (same as GWH for simplicity in test)
                hh_field = gwh_field if gwh_field else ""
                
                results.append({
                    "client_field_name": client_field,
                    "hh_column_name": hh_field,
                    "confidence": 0.9 if hh_field else 0.1
                })
        
        response_json = json.dumps(results)
        # Debug: in test mode, log what we're returning
        if self.test_mode and len(results) == 0:
            print(f"      ⚠ Mock: No results generated for batch (batch_data had {len(batch_data)} items)")
        return MockResponse(response_json)

