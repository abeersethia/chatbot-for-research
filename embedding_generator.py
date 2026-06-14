import os
from typing import List, Dict, Tuple
from huggingface_hub import InferenceClient
import paths  # noqa: F401 - loads environment variables from project root
from paths import EMBEDDINGS_DIR

class EmbeddingGenerator:
    """Generate embeddings for text chunks using HuggingFace models."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize the embedding generator.
        
        Args:
            model_name: HuggingFace model to use for embeddings
        """
        self.model_name = model_name
        self.hf_token = os.getenv("HF_TOKEN")
        
        if not self.hf_token:
            raise ValueError("HF_TOKEN not found in environment variables. Please add it to .env file")
        
        self.client = InferenceClient(
            provider="hf-inference",
            token=self.hf_token,
        )
        
        print(f"✓ Initialized EmbeddingGenerator with model: {model_name}")
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text
            
        Returns:
            List of floats representing the embedding
        """
        embeddings = self.client.feature_extraction(
            [text],
            model=self.model_name
        )
        # Convert to list if it's a numpy array
        embedding = embeddings[0]
        if hasattr(embedding, 'tolist'):
            return embedding.tolist()
        return list(embedding)
    
    def generate_embeddings_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batches.
        
        Args:
            texts: List of input texts
            batch_size: Number of texts to process at once
            
        Returns:
            List of embeddings (one per text)
        """
        all_embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_num = i//batch_size + 1
            total_batches = (len(texts)-1)//batch_size + 1
            print(f"  Processing batch {batch_num}/{total_batches} ({len(batch)} texts)...")
            
            try:
                embeddings = self.client.feature_extraction(
                    batch,
                    model=self.model_name
                )
                
                # Convert numpy arrays to lists
                for emb in embeddings:
                    if hasattr(emb, 'tolist'):
                        all_embeddings.append(emb.tolist())
                    else:
                        all_embeddings.append(list(emb))
                        
            except Exception as e:
                print(f"Error processing batch: {e}")
                # Add zero embeddings as fallback
                all_embeddings.extend([[0.0] * 384 for _ in batch])
        
        return all_embeddings
    
    def embed_chunked_sections(
        self, 
        chunked_sections: Dict[str, List[str]],
        batch_size: int = 32
    ) -> Dict[str, List[Tuple[str, List[float]]]]:
        """
        Generate embeddings for all chunks in all sections.
        
        Args:
            chunked_sections: Dictionary mapping section names to lists of chunks
            batch_size: Batch size for processing
            
        Returns:
            Dictionary mapping section names to lists of (chunk_text, embedding) tuples
        """
        embedded_sections = {}
        
        print(f"\n{'='*70}")
        print("GENERATING EMBEDDINGS")
        print(f"{'='*70}\n")
        
        for section_name, chunks in chunked_sections.items():
            display_name = section_name[:50] + "..." if len(section_name) > 50 else section_name
            print(f"{display_name}")
            print(f"   Generating embeddings for {len(chunks)} chunks...")
            
            try:
                embeddings = self.generate_embeddings_batch(chunks, batch_size=batch_size)
                
                # Pair each chunk with its embedding
                chunk_embedding_pairs = list(zip(chunks, embeddings))
                embedded_sections[section_name] = chunk_embedding_pairs
                
                # Verify embedding dimensions
                if embeddings:
                    print(f"   ✓ Generated {len(embeddings)} embeddings (dimension: {len(embeddings[0])})\n")
                else:
                    print(f"   ⚠️  No embeddings generated\n")
                    
            except Exception as e:
                print(f"   ❌ Error: {e}\n")
                embedded_sections[section_name] = [(chunk, []) for chunk in chunks]
        
        return embedded_sections
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by the model."""
        test_embedding = self.generate_embedding("test")
        return len(test_embedding)


def embed_all_sections(
    chunked_sections: Dict[str, List[str]],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 32
) -> Dict[str, List[Tuple[str, List[float]]]]:
    """
    Convenience function to generate embeddings for chunked sections.
    
    Args:
        chunked_sections: Dictionary of section_name -> list of chunks
        model_name: HuggingFace model to use
        batch_size: Batch size for processing
        
    Returns:
        Dictionary of section_name -> list of (chunk, embedding) tuples
    """
    generator = EmbeddingGenerator(model_name=model_name)
    return generator.embed_chunked_sections(chunked_sections, batch_size=batch_size)


def print_embedding_statistics(embedded_sections: Dict[str, List[Tuple[str, List[float]]]]):
    """Print statistics about generated embeddings."""
    print(f"\n{'='*70}")
    print("EMBEDDING STATISTICS")
    print(f"{'='*70}\n")
    
    total_embeddings = 0
    embedding_dim = None
    
    for section_name, chunk_embedding_pairs in embedded_sections.items():
        num_embeddings = len(chunk_embedding_pairs)
        total_embeddings += num_embeddings
        
        # Get embedding dimension from first embedding
        if chunk_embedding_pairs and embedding_dim is None:
            _, first_embedding = chunk_embedding_pairs[0]
            # Handle both list and numpy array
            if first_embedding is not None and len(first_embedding) > 0:
                embedding_dim = len(first_embedding)
        
        display_name = section_name[:50] + "..." if len(section_name) > 50 else section_name
        
        print(f"{display_name}")
        print(f"   Embeddings: {num_embeddings}")
        print(f"   Total chunk chars: {sum(len(chunk) for chunk, _ in chunk_embedding_pairs)}\n")
    
    print(f"{'='*70}")
    print(f"TOTAL EMBEDDINGS: {total_embeddings}")
    if embedding_dim:
        print(f"EMBEDDING DIMENSION: {embedding_dim}")
    print(f"{'='*70}\n")


def save_embeddings_to_file(
    embedded_sections: Dict[str, List[Tuple[str, List[float]]]],
    output_dir: str = str(EMBEDDINGS_DIR)
):
    """
    Save embeddings to JSON files (one per section).
    
    Args:
        embedded_sections: Dictionary of section_name -> list of (chunk, embedding) tuples
        output_dir: Directory to save files
    """
    import json
    import os
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print("SAVING EMBEDDINGS")
    print(f"{'='*70}\n")
    
    for section_name, chunk_embedding_pairs in embedded_sections.items():
        # Create safe filename
        safe_name = section_name.lower().replace(' ', '_')[:50]
        safe_name = ''.join(c for c in safe_name if c.isalnum() or c == '_')
        filename = f"{safe_name}_embeddings.json"
        filepath = os.path.join(output_dir, filename)
        
        # Prepare data
        chunks_data = []
        for chunk, embedding in chunk_embedding_pairs:
            # Convert embedding to list if it's numpy array
            if hasattr(embedding, 'tolist'):
                embedding_list = embedding.tolist()
            else:
                embedding_list = list(embedding) if embedding else []
            
            chunks_data.append({
                "text": chunk,
                "embedding": embedding_list,
                "text_length": len(chunk)
            })
        
        data = {
            "section_name": section_name,
            "num_chunks": len(chunk_embedding_pairs),
            "embedding_dimension": len(chunks_data[0]["embedding"]) if chunks_data and chunks_data[0]["embedding"] else 0,
            "chunks": chunks_data
        }
        
        # Save to file
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Saved: {filepath} ({len(chunk_embedding_pairs)} embeddings)")
    
    print(f"\n✓ All embeddings saved to '{output_dir}/' directory\n")