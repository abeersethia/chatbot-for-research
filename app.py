import streamlit as st
from chatbot import create_chatbot
from paths import DEFAULT_PDF_NAME

SUGGESTED_QUESTIONS = [
    "What is the main contribution of this paper?",
    "How does the proposed method work?",
    "What datasets were used?",
    "What are the key results?",
    "What are the limitations?",
]

CSS = """
<style>
    .block-container {
        max-width: 48rem;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }
    h1 {
        font-weight: 500;
        letter-spacing: -0.02em;
        font-size: 1.5rem;
        margin-bottom: 0.25rem;
    }
    .subtitle {
        color: #6b7280;
        font-size: 0.9rem;
        margin-bottom: 1.5rem;
    }
    .source-item {
        color: #4b5563;
        font-size: 0.85rem;
        line-height: 1.5;
        padding: 0.75rem 0;
        border-bottom: 1px solid #f3f4f6;
    }
    .source-item:last-child {
        border-bottom: none;
    }
    div[data-testid="stSidebar"] {
        background: #fafafa;
        border-right: 1px solid #f3f4f6;
    }
    div[data-testid="stSidebar"] .block-container {
        max-width: 100%;
        padding-top: 1.5rem;
    }
</style>
"""


def init_session_state():
    for key, value in {
        "chatbot": None,
        "messages": [],
        "show_sources": True,
        "pending_query": None,
        "init_error": None,
    }.items():
        if key not in st.session_state:
            st.session_state[key] = value


def init_chatbot():
    if st.session_state.chatbot is not None:
        return

    try:
        with st.spinner("Loading..."):
            st.session_state.chatbot = create_chatbot(
                index_name="research-paper-embeddings",
                llm_model="Qwen/Qwen2.5-7B-Instruct",
                top_k=5,
            )
        st.session_state.init_error = None
    except Exception as exc:
        st.session_state.init_error = str(exc)


def render_sources(sources):
    for i, src in enumerate(sources, 1):
        section = src.get("section", "Unknown")
        score = src.get("score", 0)
        text = src.get("text", "")
        st.markdown(
            f'<div class="source-item">'
            f"<strong>{i}. {section}</strong> · {score:.2f}<br>{text}"
            f"</div>",
            unsafe_allow_html=True,
        )


def process_query(query: str):
    query = query.strip()
    if not query or st.session_state.chatbot is None:
        return

    st.session_state.messages.append({"role": "user", "content": query})

    try:
        result = st.session_state.chatbot.chat(query, show_context=False)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
            }
        )
    except Exception as exc:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": f"Something went wrong: {exc}",
                "sources": [],
            }
        )


def render_sidebar():
    with st.sidebar:
        st.markdown("**Settings**")

        top_k = st.slider("Retrieval depth", 1, 10, 5)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1)

        if st.session_state.chatbot:
            st.session_state.chatbot.top_k = top_k
            st.session_state.chatbot.temperature = temperature

        st.session_state.show_sources = st.checkbox(
            "Show sources",
            value=st.session_state.show_sources,
        )

        st.markdown("---")

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            if st.session_state.chatbot:
                st.session_state.chatbot.clear_history()
            st.rerun()

        st.markdown("---")
        st.caption(f"Paper: {DEFAULT_PDF_NAME}")

        if st.session_state.chatbot:
            try:
                stats = st.session_state.chatbot.vector_store.get_index_stats()
                st.caption(
                    f"{stats.get('total_vector_count', 0)} vectors indexed"
                )
            except Exception:
                pass


def render_suggestions():
    st.caption("Ask a question about the indexed paper.")

    for i, question in enumerate(SUGGESTED_QUESTIONS):
        if st.button(question, key=f"q_{i}"):
            st.session_state.pending_query = question
            st.rerun()


def render_chat_history():
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            if (
                msg["role"] == "assistant"
                and msg.get("sources")
                and st.session_state.show_sources
            ):
                with st.expander(f"Sources ({len(msg['sources'])})"):
                    render_sources(msg["sources"])


def main():
    st.set_page_config(
        page_title="Chatbot for Research",
        page_icon="·",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    st.markdown(CSS, unsafe_allow_html=True)
    init_session_state()
    init_chatbot()

    st.markdown("# Chatbot for Research")

    if st.session_state.init_error:
        st.error(st.session_state.init_error)
        st.caption(
            "Set HF_TOKEN and PINECONE_API_KEY in .env, then run python main.py."
        )
        return

    render_sidebar()

    if not st.session_state.messages:
        render_suggestions()

    render_chat_history()

    user_query = st.session_state.pending_query or st.chat_input("Message")
    st.session_state.pending_query = None

    if user_query:
        with st.spinner("Thinking..."):
            process_query(user_query)
        st.rerun()


if __name__ == "__main__":
    main()
