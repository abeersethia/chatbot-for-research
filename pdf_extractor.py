import pymupdf
import re

def extract_text_from_pdf(pdf_path):
    """Extract text from PDF file."""
    doc = pymupdf.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    
    # Clean up text
    text = re.sub(r'\n+', '\n', text)
    return text

def is_section_header(line):
    """Determine if a line is likely a section header with stricter rules."""
    line = line.strip()
    
    if not line:
        return False
    
    # Stricter length constraints
    if len(line) < 2 or len(line) > 80:  # Changed from 100 to 80
        return False
    
    # Reject lines with too many special characters (likely data/references)
    special_chars = sum(1 for c in line if c in '()[]{}.,;:')
    if special_chars > len(line) * 0.3:  # More than 30% special chars
        return False
    
    # Reject lines with numbers that look like references or data
    if re.search(r'\d+\.\d+', line):  # Decimal numbers (likely data)
        return False
    if re.search(r'\(\d+\)', line):  # Numbers in parentheses (likely citations)
        return False
    
    try:
        first_char = line[0]
        if not (first_char.isdigit() or first_char.isupper()):
            return False
    except IndexError:
        return False
    
    words = [w for w in line.split() if w]
    if not words:
        return False
    
    # Reject if too many short words (likely not a proper header)
    short_words = sum(1 for w in words if len(w) <= 2)
    if short_words > len(words) * 0.5:
        return False
    
    capitalized_words = 0
    for word in words:
        if word and (word[0].isupper() or word[0].isdigit()):
            capitalized_words += 1
    
    return capitalized_words / len(words) >= 0.6

def count_words(text):
    """Count the number of words in text."""
    return len(text.split())

def merge_small_sections(sections, min_words=75, max_name_length=100):
    """
    Merge sections with fewer than min_words with adjacent sections.
    
    Args:
        sections: Dictionary of section_name -> content
        min_words: Minimum number of words required for a section
        max_name_length: Maximum length for merged section names
    
    Returns:
        Dictionary with merged sections
    """
    if not sections:
        return sections
    
    section_list = list(sections.items())
    merged_sections = []
    
    i = 0
    while i < len(section_list):
        section_name, content = section_list[i]
        word_count = count_words(content)
        
        # Truncate section name if too long (indicates malformed section)
        if len(section_name) > max_name_length:
            section_name = section_name[:max_name_length] + "..."
            print(f"⚠️  Truncated long section name")
        
        if word_count < min_words:
            if merged_sections:
                prev_name, prev_content = merged_sections[-1]
                merged_content = prev_content + "\n\n" + content
                
                # Create shorter merged name
                if len(prev_name) > 50:
                    merged_name = prev_name  # Keep previous name if it's already long
                else:
                    # Truncate current section name if needed
                    short_current = section_name[:30] + "..." if len(section_name) > 30 else section_name
                    merged_name = f"{prev_name} + {short_current}"
                    
                    # Final check on merged name length
                    if len(merged_name) > max_name_length:
                        merged_name = merged_name[:max_name_length] + "..."
                
                merged_sections[-1] = (merged_name, merged_content)
                print(f"⚠️  Merged '{section_name[:50]}...' ({word_count} words) into previous section")
            
            elif i + 1 < len(section_list):
                next_name, next_content = section_list[i + 1]
                merged_content = content + "\n\n" + next_content
                
                # Create shorter merged name
                short_current = section_name[:30] + "..." if len(section_name) > 30 else section_name
                short_next = next_name[:30] + "..." if len(next_name) > 30 else next_name
                merged_name = f"{short_current} + {short_next}"
                
                if len(merged_name) > max_name_length:
                    merged_name = merged_name[:max_name_length] + "..."
                
                merged_sections.append((merged_name, merged_content))
                print(f"⚠️  Merged '{section_name[:50]}...' ({word_count} words) with next section")
                i += 1
            else:
                merged_sections.append((section_name, content))
                print(f"⚠️  Section '{section_name[:50]}...' has only {word_count} words but kept as is")
        else:
            merged_sections.append((section_name, content))
        
        i += 1
    
    return dict(merged_sections)

def extract_sections(text, min_words=75):
    """
    Extract sections from research paper text and merge small sections.
    
    Args:
        text: Full text of the paper
        min_words: Minimum number of words required for a section
    """
    lines = text.split('\n')
    
    sections = {}
    current_section = "Preamble"
    current_content = []
    
    for line in lines:
        if line.strip() and is_section_header(line):
            if current_content:
                content = '\n'.join(current_content).strip()
                if content:
                    sections[current_section] = content
            
            current_section = line.strip().title()
            current_content = [line]
        else:
            current_content.append(line)
    
    if current_content:
        content = '\n'.join(current_content).strip()
        if content:
            sections[current_section] = content
    
    # Merge small sections
    print(f"\n{'='*70}")
    print("MERGING SMALL SECTIONS")
    print(f"{'='*70}\n")
    merged_sections = merge_small_sections(sections, min_words=min_words)
    
    return merged_sections

def process_pdf(pdf_path, min_words=75):
    """
    Main function to process PDF and extract sections.
    
    Args:
        pdf_path: Path to PDF file
        min_words: Minimum number of words required for a section
    
    Returns:
        Dictionary of sections (with small sections merged)
    """
    text = extract_text_from_pdf(pdf_path)
    sections = extract_sections(text, min_words=min_words)
    return sections