import os
import time
import re
import unicodedata
from typing import List, Dict, Tuple, Optional
from pinecone import Pinecone, ServerlessSpec
import paths  # noqa: F401 - loads environment variables from project root
from embedding_generator import is_valid_embedding


def sanitize_id(text: str) -> str:
    """Convert text to ASCII-safe ID for Pinecone."""
    # Normalize unicode (converts ﬁ to fi, etc.)
    normalized = unicodedata.normalize('NFKD', text)
    
    # Remove non-ASCII
    ascii_text = normalized.encode('ascii', 'ignore').decode('ascii')
    
    # Keep only alphanumeric and underscores
    safe_text = re.sub(r'[^a-zA-Z0-9_]', '_', ascii_text)
    
    # Remove consecutive underscores
    safe_text = re.sub(r'_+', '_', safe_text)
    
    # Remove leading/trailing underscores
    safe_text = safe_text.strip('_')
    
    # Ensure not empty
    if not safe_text:
        safe_text = "vector"
    
    # Limit length (Pinecone max is 512)
    return safe_text[:512]


class PineconeVectorStore:
    """Manage embeddings in Pinecone vector database."""
    
    def __init__(
        self,
        index_name: str = "research-paper-embeddings",
        dimension: int = 384,
        metric: str = "cosine",
        cloud: str = "aws",
        region: str = "us-east-1"
    ):
        """
        Initialize Pinecone vector store.
        
        Args:
            index_name: Name of the Pinecone index
            dimension: Dimension of embeddings
            metric: Distance metric (cosine, euclidean, dotproduct)
            cloud: Cloud provider (aws, gcp, azure)
            region: Cloud region
        """
        self.index_name = index_name
        self.dimension = dimension
        self.metric = metric
        
        # Get API key
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise ValueError("PINECONE_API_KEY not found in environment variables")
        
        # Initialize Pinecone
        self.pc = Pinecone(api_key=api_key)
        
        # Create or connect to index
        self.index = self._get_or_create_index(cloud, region)
        
        print(f"✓ Connected to Pinecone index: {index_name}")
        print(f"  Dimension: {dimension}, Metric: {metric}")
    
    def _get_or_create_index(self, cloud: str, region: str):
        """Get existing index or create new one."""
        
        # Check if index exists
        existing_indexes = [index.name for index in self.pc.list_indexes()]
        
        if self.index_name not in existing_indexes:
            print(f"Creating new Pinecone index: {self.index_name}...")
            
            # Create index with serverless spec
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric=self.metric,
                spec=ServerlessSpec(
                    cloud=cloud,
                    region=region
                )
            )
            
            # Wait for index to be ready
            print("Waiting for index to be ready...")
            while not self.pc.describe_index(self.index_name).status['ready']:
                time.sleep(1)
            
            print(f"✓ Index created successfully")
        else:
            print(f"✓ Using existing index: {self.index_name}")
        
        return self.pc.Index(self.index_name)
    
    def upsert_embeddings(
        self,
        embedded_sections: Dict[str, List[Tuple[str, List[float]]]],
        pdf_name: str = "research_paper",
        batch_size: int = 100
    ):
        """
        Upload embeddings to Pinecone.
        
        Args:
            embedded_sections: Dict of section_name -> list of (chunk, embedding) tuples
            pdf_name: Name of the PDF (used as namespace/metadata)
            batch_size: Number of vectors to upsert at once
        """
        print(f"\n{'='*70}")
        print("UPLOADING TO PINECONE")
        print(f"{'='*70}\n")
        
        total_vectors = 0
        all_vectors = []
        
        # Prepare vectors from all sections
        for section_name, chunk_embedding_pairs in embedded_sections.items():
            display_name = section_name[:50] + "..." if len(section_name) > 50 else section_name
            print(f"📄 Preparing vectors for: {display_name}")
            
            # Sanitize section name for use in IDs
            safe_section_name = sanitize_id(section_name)
            safe_pdf_name = sanitize_id(pdf_name)
            
            for chunk_idx, (chunk_text, embedding) in enumerate(chunk_embedding_pairs):
                # Create unique ASCII-safe ID
                vector_id = f"{safe_pdf_name}_{safe_section_name}_{chunk_idx}"
                vector_id = sanitize_id(vector_id)
                
                # Ensure ID is not empty
                if not vector_id or len(vector_id) < 3:
                    vector_id = f"doc_{safe_pdf_name}_chunk_{chunk_idx}"
                
                # Convert embedding to list if needed
                if hasattr(embedding, 'tolist'):
                    embedding_list = embedding.tolist()
                else:
                    embedding_list = list(embedding)

                if not is_valid_embedding(embedding_list):
                    raise ValueError(
                        f"Invalid embedding for vector '{vector_id}'. "
                        "Embeddings must contain at least one non-zero value."
                    )
                
                # Prepare metadata (keep original names)
                metadata = {
                    "pdf_name": pdf_name,
                    "section": section_name,  # Original section name
                    "chunk_index": chunk_idx,
                    "text": chunk_text[:1000],  # Pinecone metadata size limit
                    "text_length": len(chunk_text)
                }
                
                # Create vector tuple (id, embedding, metadata)
                vector = (vector_id, embedding_list, metadata)
                all_vectors.append(vector)
            
            print(f"   ✓ Prepared {len(chunk_embedding_pairs)} vectors")
        
        # Upsert vectors in batches
        print(f"\nUploading {len(all_vectors)} vectors to Pinecone...")
        
        batch_num = 0
        total_batches = (len(all_vectors) - 1) // batch_size + 1
        
        for i in range(0, len(all_vectors), batch_size):
            batch = all_vectors[i:i + batch_size]
            batch_num = i // batch_size + 1
            
            try:
                self.index.upsert(vectors=batch)
                total_vectors += len(batch)
                print(f"  ✓ Uploaded batch {batch_num}/{total_batches} ({len(batch)} vectors)")
                
            except Exception as e:
                print(f"  ❌ Error uploading batch {batch_num}/{total_batches}")
                print(f"     Error: {str(e)[:200]}")
                if batch:
                    print(f"     First vector ID: {batch[0][0]}")
                    print(f"     Batch starts at index {i}")
        
        print(f"\n✅ Successfully uploaded {total_vectors} vectors to Pinecone")
        
        # Get index stats
        try:
            stats = self.index.describe_index_stats()
            print(f"\n📊 Index Statistics:")
            print(f"   Total vectors: {stats['total_vector_count']}")
            print(f"   Dimension: {stats['dimension']}")
        except Exception as e:
            print(f"\n⚠️  Could not retrieve index stats: {e}")
        
        return total_vectors
    
    def query_similar(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_dict: Optional[Dict] = None,
        include_metadata: bool = True
    ) -> List[Dict]:
        """
        Query for similar vectors.
        
        Args:
            query_embedding: Embedding vector to search for
            top_k: Number of results to return
            filter_dict: Optional metadata filter
            include_metadata: Whether to include metadata in results
            
        Returns:
            List of matches with scores and metadata
        """
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            filter=filter_dict,
            include_metadata=include_metadata
        )
        
        return results['matches']
    
    def query_by_text(
        self,
        query_text: str,
        embedding_generator,
        top_k: int = 5,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Query using text (generates embedding first).
        
        Args:
            query_text: Text query
            embedding_generator: EmbeddingGenerator instance
            top_k: Number of results to return
            filter_dict: Optional metadata filter
            
        Returns:
            List of matches with scores and metadata
        """
        # Generate embedding for query
        query_embedding = embedding_generator.generate_embedding(query_text)
        
        # Query Pinecone
        return self.query_similar(query_embedding, top_k, filter_dict)
    
    def delete_all(self):
        """Delete all vectors from the index."""
        self.index.delete(delete_all=True)
        print(f"✓ Deleted all vectors from index: {self.index_name}")
    
    def delete_by_filter(self, filter_dict: Dict):
        """Delete vectors matching a filter."""
        self.index.delete(filter=filter_dict)
        print(f"✓ Deleted vectors matching filter: {filter_dict}")
    
    def get_index_stats(self) -> Dict:
        """Get statistics about the index."""
        return self.index.describe_index_stats()


def upload_to_pinecone(
    embedded_sections: Dict[str, List[Tuple[str, List[float]]]],
    pdf_name: str = "research_paper",
    index_name: str = "research-paper-embeddings",
    dimension: int = 384
) -> PineconeVectorStore:
    """
    Convenience function to upload embeddings to Pinecone.
    
    Args:
        embedded_sections: Dict of section_name -> list of (chunk, embedding) tuples
        pdf_name: Name of the PDF
        index_name: Pinecone index name
        dimension: Embedding dimension
        
    Returns:
        PineconeVectorStore instance
    """
    vector_store = PineconeVectorStore(
        index_name=index_name,
        dimension=dimension
    )
    
    vector_store.upsert_embeddings(embedded_sections, pdf_name=pdf_name)
    
    return vector_store


def search_similar_chunks(
    query_text: str,
    embedding_generator,
    vector_store: PineconeVectorStore,
    top_k: int = 5,
    section_filter: Optional[str] = None
) -> List[Dict]:
    """
    Search for similar chunks using text query.
    
    Args:
        query_text: Text to search for
        embedding_generator: EmbeddingGenerator instance
        vector_store: PineconeVectorStore instance
        top_k: Number of results
        section_filter: Optional section name to filter by
        
    Returns:
        List of similar chunks with scores
    """
    # Build filter if section specified
    filter_dict = {"section": section_filter} if section_filter else None
    
    # Search
    results = vector_store.query_by_text(
        query_text,
        embedding_generator,
        top_k=top_k,
        filter_dict=filter_dict
    )
    
    return results