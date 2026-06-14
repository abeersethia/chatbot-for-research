from typing import List, Dict

class RecursiveCharacterTextSplitter:
    """
    Recursively split text into chunks based on character count.
    Progressively tries different separators.
    """
    
    def __init__(
        self, 
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: List[str] = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.separators = separators or [
            "\n\n",  # Paragraph breaks
            "\n",    # Line breaks
            ". ",    # Sentences
            "? ",
            "! ",
            "; ",
            ", ",    # Clauses
            " ",     # Words
        ]
    
    def split_text(self, text: str) -> List[str]:
        """Split text into chunks."""
        if not text or not text.strip():
            return []
        
        if len(text) <= self.chunk_size:
            return [text.strip()]
        
        # Start with first separator (index 0)
        return self._split_with_separator(text, 0)
    
    def _split_with_separator(self, text: str, sep_index: int) -> List[str]:
        """
        Split text using separator at sep_index.
        If text is still too large, try next separator.
        """
        
        # Base case: text is small enough
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []
        
        # Base case: no more separators to try - force split
        if sep_index >= len(self.separators):
            print(f"⚠️  No separators left. Force splitting {len(text)} chars")
            chunks = []
            for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
                chunk = text[i:i + self.chunk_size].strip()
                if chunk:
                    chunks.append(chunk)
            return chunks
        
        separator = self.separators[sep_index]
        
        # If separator not in text, try next one
        if separator not in text:
            return self._split_with_separator(text, sep_index + 1)
        
        # Split by current separator
        splits = text.split(separator)
        
        # If split didn't help (only 1 piece), try next separator
        if len(splits) <= 1:
            return self._split_with_separator(text, sep_index + 1)
        
        # Build chunks from splits
        chunks = []
        current_chunk = ""
        
        for i, split in enumerate(splits):
            # Add separator back (except for last split)
            if i < len(splits) - 1:
                piece = split + separator
            else:
                piece = split
            
            # If this piece alone is too large, split it with NEXT separator
            if len(piece) > self.chunk_size:
                # Save current chunk first
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                
                # Split large piece with NEXT separator (not same one)
                sub_chunks = self._split_with_separator(piece, sep_index + 1)
                chunks.extend(sub_chunks)
                continue
            
            # Try adding piece to current chunk
            if len(current_chunk) + len(piece) <= self.chunk_size:
                current_chunk += piece
            else:
                # Current chunk is full, save it
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                
                # Start new chunk with overlap
                if chunks and self.chunk_overlap > 0:
                    overlap = chunks[-1][-self.chunk_overlap:]
                    current_chunk = overlap + piece
                    
                    # If even with overlap it's too large, start fresh
                    if len(current_chunk) > self.chunk_size:
                        current_chunk = piece
                else:
                    current_chunk = piece
        
        # Save last chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks


def chunk_sections(
    sections: Dict[str, str],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> Dict[str, List[str]]:
    """Chunk each section separately."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    chunked_sections = {}
    
    for section_name, section_text in sections.items():
        try:
            display_name = section_name[:50] + "..." if len(section_name) > 50 else section_name
            print(f"Chunking: {display_name}")
            
            chunks = splitter.split_text(section_text)
            chunked_sections[section_name] = chunks
            
            print(f"  ✓ Created {len(chunks)} chunks\n")
            
        except Exception as e:
            print(f"Error: {e}")
            # Fallback: simple split by characters
            chunks = []
            for i in range(0, len(section_text), chunk_size):
                chunk = section_text[i:i + chunk_size].strip()
                if chunk:
                    chunks.append(chunk)
            chunked_sections[section_name] = chunks
            print(f"  ⚠️  Used fallback: {len(chunks)} chunks\n")
    
    return chunked_sections


def print_chunk_statistics(chunked_sections: Dict[str, List[str]]):
    """Print statistics about chunked sections."""
    print(f"\n{'='*70}")
    print("CHUNKING STATISTICS")
    print(f"{'='*70}\n")
    
    total_chunks = 0
    total_chars = 0
    
    for section_name, chunks in chunked_sections.items():
        num_chunks = len(chunks)
        total_chunks += num_chunks
        
        if num_chunks > 0:
            chunk_sizes = [len(chunk) for chunk in chunks]
            avg_size = sum(chunk_sizes) / num_chunks
            min_size = min(chunk_sizes)
            max_size = max(chunk_sizes)
            section_total = sum(chunk_sizes)
            total_chars += section_total
        else:
            avg_size = min_size = max_size = section_total = 0
        
        display_name = section_name[:50] + "..." if len(section_name) > 50 else section_name
        
        print(f"   {display_name}")
        print(f"   Chunks: {num_chunks}")
        print(f"   Avg: {avg_size:.0f} chars | Min: {min_size} | Max: {max_size}")
        print(f"   Total: {section_total} chars\n")
    
    print(f"{'='*70}")
    print(f"TOTAL CHUNKS: {total_chunks}")
    print(f"TOTAL CHARACTERS: {total_chars}")
    print(f"{'='*70}\n")