import argparse
from pathlib import Path

from pdf_extractor import process_pdf
from text_chunker import chunk_sections, print_chunk_statistics
from embedding_generator import (
    embed_all_sections,
    print_embedding_statistics,
)
from vector_store import upload_to_pinecone
from paths import DEFAULT_PDF_NAME, DEFAULT_PDF_PATH

# Configuration
MIN_SECTION_WORDS = 75
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 32
PINECONE_INDEX_NAME = "research-paper-embeddings"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Process a research paper PDF and upload embeddings to Pinecone."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=DEFAULT_PDF_PATH,
        help=f"Path to the PDF file (default: {DEFAULT_PDF_PATH})",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_PDF_NAME,
        help=f"Short name for the paper in Pinecone metadata (default: {DEFAULT_PDF_NAME})",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    pdf_path = args.pdf.resolve()
    pdf_name = args.name

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found at '{pdf_path}'. "
            f"Place a PDF in '{DEFAULT_PDF_PATH.parent}' or pass --pdf <path>."
        )

    print("=" * 70)
    print("CHATBOT FOR RESEARCH - PDF PROCESSING PIPELINE")
    print("=" * 70)
    print(f"PDF: {pdf_path}")
    print(f"Paper name: {pdf_name}")

    # Step 1: Extract PDF and divide into sections
    print("\nStep 1: Extracting PDF and dividing into sections...")
    sections = process_pdf(str(pdf_path), min_words=MIN_SECTION_WORDS)

    print(f"\nFound {len(sections)} sections:")
    for section_name, content in sections.items():
        word_count = len(content.split())
        display_name = section_name[:50] + "..." if len(section_name) > 50 else section_name
        print(f"   • {display_name}: {word_count} words")

    # Step 2: Chunk each section
    print(f"\nStep 2: Chunking sections (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    chunked_sections = chunk_sections(
        sections,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    # Display chunking statistics
    print_chunk_statistics(chunked_sections)

    # Step 3: Generate embeddings
    print("\nStep 3: Generating embeddings...")
    embedded_sections = embed_all_sections(
        chunked_sections,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=BATCH_SIZE
    )

    # Display embedding statistics
    print_embedding_statistics(embedded_sections)

    # Step 4: Upload to Pinecone
    print("\nStep 4: Uploading to Pinecone...")
    vector_store = upload_to_pinecone(
        embedded_sections,
        pdf_name=pdf_name,
        index_name=PINECONE_INDEX_NAME,
        dimension=384
    )

    # Display index statistics
    print("=" * 70)
    print("FINAL INDEX STATISTICS")
    print("=" * 70)
    stats = vector_store.get_index_stats()
    print(f"Total vectors in index: {stats['total_vector_count']}")
    print(f"Index dimension: {stats['dimension']}")

    print("\n" + "=" * 70)
    print("✓ PIPELINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
