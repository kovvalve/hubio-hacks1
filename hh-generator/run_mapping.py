#!/usr/bin/env python3
"""
RAG-based field mapping utility using Groq + FAISS + sentence-transformers.
Main entry point - uses MVC architecture.

Implements two-step mapping: Client → Guidewire (GWH) → Hubio Hub (HH)
"""
import sys
import glob
import os
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from config.config import load_config
from controllers.mapping_controller import MappingController


def main():
    """Main entry point - process all CSVs in input directory."""
    print("="*60)
    print("HH Field Mapping Pipeline")
    print("Two-Step Mapping: Client → Guidewire (GWH) → Hubio Hub (HH)")
    print("="*60)
    
    # Load configuration
    config = load_config()
    
    # Initialize controller
    controller = MappingController(config)
    
    # Initialize FAISS index
    controller.initialize()
    
    # Process all files
    results = controller.process_all_files()
    
    # Summary
    csv_files = glob.glob(os.path.join(config.input_dir, "*.csv"))
    print(f"\n{'='*60}")
    print(f"✓ Completed! Processed {len(results)}/{len(csv_files)} files successfully")
    print(f"✓ Outputs saved to: {config.output_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
