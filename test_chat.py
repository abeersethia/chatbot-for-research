from chatbot import create_chatbot


def test_chatbot():
    """Test the chatbot with sample queries."""
    
    print("Creating chatbot...")
    chatbot = create_chatbot(
        index_name="research-paper-embeddings",
        llm_model="Qwen/Qwen2.5-7B-Instruct",
        top_k=5
    )
    
    # Test queries
    queries = [
        "What is the main contribution of this paper?",
        "How does YOLO work?",
        "What are the experimental results?",
        "What datasets were used?",
        "What are the limitations?"
    ]
    
    print("\n" + "="*70)
    print("TESTING CHATBOT")
    print("="*70)
    
    for query in queries:
        print(f"\n{'='*70}")
        print(f"Q: {query}")
        print("="*70)
        
        result = chatbot.chat(query, show_context=False)
        
        print(f"\nA: {result['answer']}")
        
        print(f"\nSources:")
        for i, source in enumerate(result['sources'], 1):
            print(f"  {i}. {source['section']} (score: {source['score']:.3f})")
        
        print()


if __name__ == "__main__":
    test_chatbot()