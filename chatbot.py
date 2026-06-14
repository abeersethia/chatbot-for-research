import os
from typing import List, Dict, Optional
from huggingface_hub import InferenceClient
import paths  # noqa: F401 - loads environment variables from project root
from embedding_generator import EmbeddingGenerator
from vector_store import PineconeVectorStore


class RAGChatbot:
    """
    Retrieval-Augmented Generation chatbot for research papers.
    Uses Pinecone for retrieval and HuggingFace for generation.
    """
    
    def __init__(
        self,
        vector_store: PineconeVectorStore,
        embedding_generator: EmbeddingGenerator,
        llm_model: str = "Qwen/Qwen2.5-7B-Instruct",
        top_k: int = 5,
        temperature: float = 0.7,
        max_tokens: int = 1000
    ):
        """
        Initialize RAG chatbot.
        
        Args:
            vector_store: PineconeVectorStore instance
            embedding_generator: EmbeddingGenerator instance
            llm_model: HuggingFace model for text generation
            top_k: Number of chunks to retrieve
            temperature: Generation temperature (0-1)
            max_tokens: Maximum tokens to generate
        """
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.llm_model = llm_model
        self.top_k = top_k
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Initialize HuggingFace client for LLM
        hf_token = os.getenv("HF_TOKEN")
        if not hf_token:
            raise ValueError("HF_TOKEN not found in environment variables")
        
        self.llm_client = InferenceClient(
            model=self.llm_model,
            token=hf_token
        )

        
        # Store conversation history
        self.conversation_history = []
        
        print(f"✓ RAG Chatbot initialized")
        print(f"  Vector Store: {vector_store.index_name}")
        print(f"  LLM Model: {llm_model}")
        print(f"  Retrieval: Top-{top_k} chunks")
    
    def retrieve_context(
        self, 
        query: str, 
        section_filter: Optional[str] = None
    ) -> List[Dict]:
        """
        Retrieve relevant chunks from vector store.
        
        Args:
            query: User query
            section_filter: Optional section to filter by
            
        Returns:
            List of relevant chunks with metadata
        """
        # Generate embedding for query
        query_embedding = self.embedding_generator.generate_embedding(query)
        
        # Build filter if specified
        filter_dict = {"section": section_filter} if section_filter else None
        
        # Query Pinecone
        results = self.vector_store.query_similar(
            query_embedding,
            top_k=self.top_k,
            filter_dict=filter_dict,
            include_metadata=True
        )
        
        return results
    
    def format_context(self, retrieved_chunks: List[Dict]) -> str:
        """
        Format retrieved chunks into context string.
        
        Args:
            retrieved_chunks: List of chunks from Pinecone
            
        Returns:
            Formatted context string
        """
        if not retrieved_chunks:
            return "No relevant information found in the document."
        
        context_parts = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            metadata = chunk.get('metadata', {})
            section = metadata.get('section', 'Unknown')
            text = metadata.get('text', metadata.get('full_text', ''))
            score = chunk.get('score', 0)
            
            context_parts.append(
                f"[Source {i} - {section} (Relevance: {score:.2f})]\n{text}\n"
            )
        
        return "\n".join(context_parts)
    
    def create_prompt(self, query: str, context: str) -> str:
        """
        Create prompt for LLM with context and query.
        
        Args:
            query: User query
            context: Retrieved context
            
        Returns:
            Formatted prompt
        """
        prompt = f"""You are a helpful AI assistant that answers questions about research papers. Use the provided context to answer the question accurately and concisely.

Context from the research paper:
{context}

Question: {query}

Instructions:
- Answer based on the context provided above
- If the context doesn't contain enough information, say so
- Be specific and cite which part of the paper you're referring to
- Keep your answer clear and concise

Answer:"""
        
        return prompt
    
    def generate_response(self, prompt: str) -> str:
        try:
            messages = [
                {
                    "role": "system",
                    "content": "You are an expert assistant for answering questions about research papers using only the provided context."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]

            response = self.llm_client.chat_completion(
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )

            msg = response.choices[0].message
            return (msg["content"] if isinstance(msg, dict) else msg.content).strip()

        except Exception as e:
            print(f"Error generating response: {e}")
            return f"I encountered an error while generating the response: {str(e)}"


    def chat(
        self, 
        query: str, 
        section_filter: Optional[str] = None,
        show_context: bool = False
    ) -> Dict[str, any]:
        """
        Main chat function - retrieves context and generates response.
        
        Args:
            query: User question
            section_filter: Optional section to search in
            show_context: Whether to return retrieved context
            
        Returns:
            Dictionary with answer, sources, and optionally context
        """
        print(f"\n🔍 Processing query: '{query}'")
        
        # Step 1: Retrieve relevant chunks
        print(f"   Retrieving top-{self.top_k} relevant chunks...")
        retrieved_chunks = self.retrieve_context(query, section_filter)
        
        if not retrieved_chunks:
            return {
                "answer": "I couldn't find any relevant information in the document to answer your question.",
                "sources": [],
                "context": ""
            }
        
        print(f"   ✓ Found {len(retrieved_chunks)} relevant chunks")
        
        # Step 2: Format context
        context = self.format_context(retrieved_chunks)
        
        # Step 3: Create prompt
        prompt = self.create_prompt(query, context)
        
        # Step 4: Generate response
        print(f"   Generating response using {self.llm_model}...")
        answer = self.generate_response(prompt)
        print(f"   ✓ Response generated")
        
        # Step 5: Extract sources
        sources = [
            {
                "section": chunk.get('metadata', {}).get('section', 'Unknown'),
                "text": chunk.get('metadata', {}).get('text', '')[:200] + "...",
                "score": chunk.get('score', 0)
            }
            for chunk in retrieved_chunks
        ]
        
        # Store in conversation history
        self.conversation_history.append({
            "query": query,
            "answer": answer,
            "sources": sources
        })
        
        result = {
            "answer": answer,
            "sources": sources
        }
        
        if show_context:
            result["context"] = context
        
        return result
    
    def get_conversation_history(self) -> List[Dict]:
        """Get full conversation history."""
        return self.conversation_history
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
        print("✓ Conversation history cleared")


def create_chatbot(
    index_name: str = "research-paper-embeddings",
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct",
    top_k: int = 5
) -> RAGChatbot:
    """
    Convenience function to create a chatbot.
    
    Args:
        index_name: Pinecone index name
        llm_model: HuggingFace model for generation
        top_k: Number of chunks to retrieve
        
    Returns:
        RAGChatbot instance
    """
    # Initialize components
    vector_store = PineconeVectorStore(index_name=index_name)
    embedding_generator = EmbeddingGenerator()
    
    # Create chatbot
    chatbot = RAGChatbot(
        vector_store=vector_store,
        embedding_generator=embedding_generator,
        llm_model=llm_model,
        top_k=top_k
    )
    
    return chatbot