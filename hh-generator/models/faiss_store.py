"""FAISS vector store model for reference document indexing and search."""
import os
import json
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Tuple, Dict


class FAISSStore:
    """Manages FAISS index for reference documents."""
    
    def __init__(self, embedding_model: str, ref_chunk_size_words: int = 300):
        """Initialize FAISS store with embedding model."""
        self.embedder = SentenceTransformer(embedding_model)
        self.chunk_size = ref_chunk_size_words  # Keep for backward compatibility
        self.ref_chunk_size_words = ref_chunk_size_words
        self.index = None
        self.index_chunks = []
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into word-based chunks."""
        words = text.split()
        return [" ".join(words[i:i + self.ref_chunk_size_words]) for i in range(0, len(words), self.ref_chunk_size_words)]
    
    def load_reference_docs(self, reference_docs: List[str]) -> None:
        """Load reference documents and build FAISS index."""
        all_chunks = []
        
        for doc_path in reference_docs:
            if os.path.exists(doc_path):
                print(f"✓ Loaded reference: {doc_path}")
                content = self._load_document(doc_path)
                all_chunks.extend(self.chunk_text(content))
            else:
                print(f"⚠ Missing reference doc: {doc_path}")
        
        if not all_chunks:
            raise RuntimeError("No reference docs found!")
        
        self._build_index(all_chunks)
        print(f"✓ FAISS index built with {len(all_chunks)} chunks\n")
    
    def _load_document(self, doc_path: str) -> str:
        """Load document content, handling JSON files specially."""
        if doc_path.lower().endswith('.json'):
            try:
                with open(doc_path, "r") as f:
                    data = json.load(f)
                    # Convert JSON to readable text format
                    json_text = json.dumps(data, indent=2)
                    # Create readable format with table/column descriptions
                    readable_text = ""
                    if "table_names" in data:
                        for table_name, table_info in data["table_names"].items():
                            readable_text += f"\n=== Table: {table_name} ===\n"
                            if "table_description" in table_info:
                                readable_text += f"Description: {table_info['table_description']}\n"
                            if "columns" in table_info:
                                readable_text += "Columns:\n"
                                for col_name, col_desc in table_info["columns"].items():
                                    readable_text += f"  - {col_name}: {col_desc}\n"
                    # Combine both formats
                    return f"{readable_text}\n\n=== Full JSON Structure ===\n{json_text}"
            except json.JSONDecodeError:
                # Fallback to reading as text
                with open(doc_path, "r") as f:
                    return f.read()
        else:
            with open(doc_path, "r") as f:
                return f.read()
    
    def _build_index(self, chunks: List[str]) -> None:
        """Build FAISS index from text chunks."""
        embeddings = self.embedder.encode(chunks, convert_to_numpy=True)
        dim = embeddings.shape[1]
        
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)
        self.index_chunks = chunks
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, any]]:
        """Search FAISS index for top-K matches."""
        if self.index is None:
            raise RuntimeError("FAISS index not built. Call load_reference_docs() first.")
        
        q_emb = self.embedder.encode([query], convert_to_numpy=True)
        dist, idxs = self.index.search(q_emb, top_k)
        
        results = []
        for d, i in zip(dist[0], idxs[0]):
            results.append({
                "match_text": self.index_chunks[i],
                "confidence_percent": float((1 / (1 + d)) * 100)
            })
        return results

