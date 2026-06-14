import streamlit as st
from chatbot import create_chatbot

# -------------------------------
# Streamlit Page Config
# -------------------------------
st.set_page_config(
    page_title="Chatbot for Research",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Chatbot for Research")
st.caption("Ask questions about your indexed research papers")

# -------------------------------
# Session State Initialization
# -------------------------------
if "chatbot" not in st.session_state:
    with st.spinner("Initializing chatbot..."):
        st.session_state.chatbot = create_chatbot(
            index_name="research-paper-embeddings",
            llm_model="Qwen/Qwen2.5-7B-Instruct",
            top_k=5
        )

if "messages" not in st.session_state:
    st.session_state.messages = []

if "show_sources" not in st.session_state:
    st.session_state.show_sources = True

# -------------------------------
# Sidebar Controls
# -------------------------------
with st.sidebar:
    st.header("⚙️ Controls")

    if st.button("🧹 Clear Chat History"):
        st.session_state.messages = []
        st.session_state.chatbot.clear_history()
        st.success("Chat history cleared")

    st.session_state.show_sources = st.checkbox(
        "Show sources",
        value=st.session_state.show_sources
    )

# -------------------------------
# Display Chat History
# -------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant" and msg.get("sources") and st.session_state.show_sources:
            with st.expander("📚 Sources"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(
                        f"**{i}. Section:** {src['section']}  \n"
                        f"**Relevance:** {src['score']:.3f}\n\n"
                        f"{src['text']}"
                    )

# -------------------------------
# Chat Input
# -------------------------------
user_query = st.chat_input("Ask a question about the paper...")

if user_query:
    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })

    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = st.session_state.chatbot.chat(
                user_query,
                show_context=False
            )

            st.markdown(result["answer"])

            if st.session_state.show_sources and result.get("sources"):
                with st.expander("📚 Sources"):
                    for i, src in enumerate(result["sources"], 1):
                        st.markdown(
                            f"**{i}. Section:** {src['section']}  \n"
                            f"**Relevance:** {src['score']:.3f}\n\n"
                            f"{src['text']}"
                        )

    # Save assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result.get("sources", [])
    })
