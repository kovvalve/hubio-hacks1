"""Configuration management for HH Generator."""
import os
from dataclasses import dataclass
from typing import List


@dataclass
class AppConfig: 
    """Application configuration matching master prompt requirements."""
    groq_api_key: str
    embedding_model: str
    chat_model: str
    input_dir: str
    output_dir: str
    reference_docs: List[str]
    faiss_top_k: int
    ref_chunk_size_words: int
    csv_batch_size_fields: int
    max_fields_per_minute: int
    sleep_seconds_between_batches: int
    min_confidence_default: float
    delay_between_files: float  # Keep for backward compatibility


def load_config() -> AppConfig:
    """Load configuration from environment variables with defaults matching master prompt."""
    # Check for test mode (no API key needed)
    test_mode = os.environ.get("TEST_MODE", "false").lower() == "true"
    
    if test_mode:
        groq_api_key = "test-key-not-used"
        print("🧪 TEST MODE: Using mock LLM responses (no API calls)")
    else:
        groq_api_key = os.environ.get("GROQ_API_KEY")
        if not groq_api_key:
            raise RuntimeError("❌ Please set environment variable GROQ_API_KEY before running!")
    
    # Reference docs for two-step mapping:
    # Step 1 (Client → GWH): master_mapping_guide.txt + pc_raw_to_gwh_column_mapping.json
    # Step 2 (GWH → HH): master_mapping_guide.txt + gwh_to_hh_column_mapping.json
    # Also includes master_prompt.txt for additional context
    default_ref_docs = [
        "training-docs/master_mapping_guide.txt",
        "training-docs/master_prompt.txt",
        "training-docs/pc_raw_to_gwh_column_mapping.json",
        "training-docs/gwh_to_hh_column_mapping.json"
    ]
    
    # Allow override via REFERENCE_DOCS env var (comma-separated)
    ref_docs_env = os.environ.get("REFERENCE_DOCS")
    if ref_docs_env:
        reference_docs = [doc.strip() for doc in ref_docs_env.split(",")]
    else:
        reference_docs = default_ref_docs
    
    return AppConfig(
        groq_api_key=groq_api_key,
        embedding_model=os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en"),
        chat_model=os.environ.get("CHAT_MODEL", "llama-3.3-70b-versatile"),
        input_dir=os.environ.get("INPUT_DIR", "./input"),
        output_dir=os.environ.get("OUTPUT_DIR", "./output"),
        reference_docs=reference_docs,
        faiss_top_k=int(os.environ.get("FAISS_INDEX_TOP_K", "5")),
        ref_chunk_size_words=int(os.environ.get("REF_CHUNK_SIZE_WORDS", "300")),
        csv_batch_size_fields=int(os.environ.get("CSV_BATCH_SIZE_FIELDS", "10")),
        max_fields_per_minute=int(os.environ.get("MAX_FIELDS_PER_MINUTE", "50")),
        sleep_seconds_between_batches=int(os.environ.get("SLEEP_SECONDS_BETWEEN_BATCHES", "5")),
        min_confidence_default=float(os.environ.get("MIN_CONFIDENCE_DEFAULT", "0.6")),
        delay_between_files=float(os.environ.get("DELAY_BETWEEN_FILES", "5.0"))
    )

