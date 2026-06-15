import os
from typing import List, Dict, Tuple

from sentence_transformers import SentenceTransformer

import paths  # noqa: F401 - loads environment variables from project root
from paths import EMBEDDINGS_DIR


def is_valid_embedding(embedding) -> bool:
    """Return True if embedding exists and is not all zeros."""
    if embedding is None:
        return False

    if hasattr(embedding, "tolist"):
        values = embedding.tolist()
    else:
        values = list(embedding)

    if not values:
        return False

    return any(value != 0 for value in values)


class EmbeddingGenerator:
    """Generate embeddings for text chunks using a local SentenceTransformer model."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        print(f"✓ Initialized EmbeddingGenerator with model: {model_name}")

    def generate_embedding(self, text: str) -> List[float]:
        embedding = self.model.encode(text, convert_to_numpy=True)
        result = embedding.tolist()

        if not is_valid_embedding(result):
            raise ValueError("Generated embedding is empty or all zeros")

        return result

    def generate_embeddings_batch(
        self, texts: List[str], batch_size: int = 32
    ) -> List[List[float]]:
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (len(texts) - 1) // batch_size + 1
            print(
                f"  Processing batch {batch_num}/{total_batches} "
                f"({len(batch)} texts)..."
            )

            embeddings = self.model.encode(
                batch,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

            for emb in embeddings:
                result = emb.tolist()
                if not is_valid_embedding(result):
                    raise ValueError(
                        "Generated embedding is empty or all zeros. "
                        "Check the input text and model configuration."
                    )
                all_embeddings.append(result)

        return all_embeddings

    def embed_chunked_sections(
        self,
        chunked_sections: Dict[str, List[str]],
        batch_size: int = 32,
    ) -> Dict[str, List[Tuple[str, List[float]]]]:
        embedded_sections = {}

        print(f"\n{'=' * 70}")
        print("GENERATING EMBEDDINGS")
        print(f"{'=' * 70}\n")

        for section_name, chunks in chunked_sections.items():
            display_name = (
                section_name[:50] + "..." if len(section_name) > 50 else section_name
            )
            print(f"{display_name}")
            print(f"   Generating embeddings for {len(chunks)} chunks...")

            embeddings = self.generate_embeddings_batch(chunks, batch_size=batch_size)
            chunk_embedding_pairs = list(zip(chunks, embeddings))
            embedded_sections[section_name] = chunk_embedding_pairs

            print(
                f"   ✓ Generated {len(embeddings)} embeddings "
                f"(dimension: {len(embeddings[0])})\n"
            )

        return embedded_sections

    def get_embedding_dimension(self) -> int:
        test_embedding = self.generate_embedding("test")
        return len(test_embedding)


def embed_all_sections(
    chunked_sections: Dict[str, List[str]],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 32,
) -> Dict[str, List[Tuple[str, List[float]]]]:
    generator = EmbeddingGenerator(model_name=model_name)
    return generator.embed_chunked_sections(chunked_sections, batch_size=batch_size)


def print_embedding_statistics(
    embedded_sections: Dict[str, List[Tuple[str, List[float]]]],
):
    print(f"\n{'=' * 70}")
    print("EMBEDDING STATISTICS")
    print(f"{'=' * 70}\n")

    total_embeddings = 0
    embedding_dim = None
    
    for section_name, chunk_embedding_pairs in embedded_sections.items():
        num_embeddings = len(chunk_embedding_pairs)
        total_embeddings += num_embeddings

        if chunk_embedding_pairs and embedding_dim is None:
            _, first_embedding = chunk_embedding_pairs[0]
            if first_embedding:
                embedding_dim = len(first_embedding)

        display_name = (
            section_name[:50] + "..." if len(section_name) > 50 else section_name
        )

        print(f"{display_name}")
        print(f"   Embeddings: {num_embeddings}")
        print(
            f"   Total chunk chars: "
            f"{sum(len(chunk) for chunk, _ in chunk_embedding_pairs)}\n"
        )

    print(f"{'=' * 70}")
    print(f"TOTAL EMBEDDINGS: {total_embeddings}")
    if embedding_dim:
        print(f"EMBEDDING DIMENSION: {embedding_dim}")
    print(f"{'=' * 70}\n")


def save_embeddings_to_file(
    embedded_sections: Dict[str, List[Tuple[str, List[float]]]],
    output_dir: str = str(EMBEDDINGS_DIR),
):
    import json

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'=' * 70}")
    print("SAVING EMBEDDINGS")
    print(f"{'=' * 70}\n")

    for section_name, chunk_embedding_pairs in embedded_sections.items():
        safe_name = section_name.lower().replace(" ", "_")[:50]
        safe_name = "".join(c for c in safe_name if c.isalnum() or c == "_")
        filename = f"{safe_name}_embeddings.json"
        filepath = os.path.join(output_dir, filename)

        chunks_data = []
        for chunk, embedding in chunk_embedding_pairs:
            if hasattr(embedding, "tolist"):
                embedding_list = embedding.tolist()
            else:
                embedding_list = list(embedding) if embedding else []

            chunks_data.append(
                {
                    "text": chunk,
                    "embedding": embedding_list,
                    "text_length": len(chunk),
                }
            )

        data = {
            "section_name": section_name,
            "num_chunks": len(chunk_embedding_pairs),
            "embedding_dimension": (
                len(chunks_data[0]["embedding"]) if chunks_data else 0
            ),
            "chunks": chunks_data,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"💾 Saved: {filepath} ({len(chunk_embedding_pairs)} embeddings)")

    print(f"\n✓ All embeddings saved to '{output_dir}/' directory\n")
