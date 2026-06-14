from chatbot import create_chatbot
from typing import Optional


class ChatInterface:
    """Interactive command-line chat interface."""
    
    def __init__(
        self,
        index_name: str = "research-paper-embeddings",
        llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    ):
        """Initialize chat interface."""
        print("="*70)
        print("CHATBOT FOR RESEARCH")
        print("="*70)
        print("\nInitializing chatbot...")
        
        self.chatbot = create_chatbot(
            index_name=index_name,
            llm_model=llm_model,
            top_k=5
        )
        
        print("\n" + "="*70)
        print("Ready to chat! Type your questions below.")
        print("Commands: 'exit' to quit, 'history' to view chat history")
        print("          'clear' to clear history, 'sources' to show sources")
        print("="*70 + "\n")
        
        self.show_sources = True
    
    def display_response(self, result: dict):
        """Display chatbot response nicely."""
        print("\n" + "-"*70)
        print("📝 Answer:")
        print("-"*70)
        print(result['answer'])
        
        if self.show_sources and result.get('sources'):
            print("\n" + "-"*70)
            print("📚 Sources:")
            print("-"*70)
            for i, source in enumerate(result['sources'], 1):
                section = source['section']
                score = source['score']
                text_preview = source['text']
                print(f"\n{i}. Section: {section} (Relevance: {score:.3f})")
                print(f"   {text_preview}")
        
        print("\n" + "="*70 + "\n")
    
    def display_history(self):
        """Display conversation history."""
        history = self.chatbot.get_conversation_history()
        
        if not history:
            print("\nNo conversation history yet.\n")
            return
        
        print("\n" + "="*70)
        print("CONVERSATION HISTORY")
        print("="*70 + "\n")
        
        for i, conv in enumerate(history, 1):
            print(f"{i}. Q: {conv['query']}")
            print(f"   A: {conv['answer'][:150]}...")
            print()
        
        print("="*70 + "\n")
    
    def run(self):
        """Run the interactive chat loop."""
        while True:
            try:
                # Get user input
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.lower() == 'exit':
                    print("\n👋 Goodbye!\n")
                    break
                
                elif user_input.lower() == 'history':
                    self.display_history()
                    continue
                
                elif user_input.lower() == 'clear':
                    self.chatbot.clear_history()
                    print("\n✓ History cleared\n")
                    continue
                
                elif user_input.lower() == 'sources':
                    self.show_sources = not self.show_sources
                    status = "enabled" if self.show_sources else "disabled"
                    print(f"\n✓ Source display {status}\n")
                    continue
                
                elif user_input.lower().startswith('help'):
                    print("\nAvailable commands:")
                    print("  exit     - Exit the chatbot")
                    print("  history  - View conversation history")
                    print("  clear    - Clear conversation history")
                    print("  sources  - Toggle source display")
                    print("  help     - Show this help message\n")
                    continue
                
                # Process query
                result = self.chatbot.chat(user_input, show_context=False)
                self.display_response(result)
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!\n")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}\n")


def main():
    """Main function to run the chat interface."""
    interface = ChatInterface(
        index_name="research-paper-embeddings",
        llm_model="Qwen/Qwen2.5-7B-Instruct"
    )
    interface.run()


if __name__ == "__main__":
    main()