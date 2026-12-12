import streamlit as st

from src.config import FIXED_INDEX_DIR, PROVIDER, SEMANTIC_INDEX_DIR
from src.embeddings import get_embedding_model, load_index
from src.retriever import retrieve
from src.inference import model_name
from src.generator import generate_answer

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="RefBot — Football Rules Q&A",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Caching embedding model load
@st.cache_resource
def load_embedding_model():
    return get_embedding_model()

# Caching FAISS index loads
@st.cache_resource
def load_faiss_index(index_dir):
    return load_index(index_dir)

# Sidebar Configuration
with st.sidebar:
    st.title("⚙️ Configuration")
    
    # Chunking Strategy Toggle
    strategy_label = st.radio(
        "Select Chunking Strategy:",
        ("Fixed-size (Strategy A)", "Structure-aware (Strategy B)"),
        help="Strategy A uses sliding window of 500 tokens. Strategy B splits strictly by Law and section boundaries."
    )
    
    st.markdown("---")
    
    # Display descriptions based on strategy selection
    if "Fixed-size" in strategy_label:
        st.subheader("Strategy A: Fixed-size Chunks")
        st.markdown(
            "- **Size:** 500 tokens, 50 overlap\n"
            "- **Pros:** Surrounding context of sentences is preserved; avoids losing context headers.\n"
            "- **Cons:** Chunks may merge content across unrelated rules or end in the middle of a sentence."
        )
        selected_index_dir = FIXED_INDEX_DIR
    else:
        st.subheader("Strategy B: Structure-aware Chunks")
        st.markdown(
            "Groups passages by Law and section and carries governing headings and lead-ins into split lists."
        )
        selected_index_dir = SEMANTIC_INDEX_DIR
        
    st.markdown("---")
    st.markdown(f"**LLM Engine:** `{model_name()}` ({PROVIDER})")
    st.markdown("**Embeddings:** all-MiniLM-L6-v2")
    st.markdown("---")
    st.info("Ensure laws_of_the_game.pdf is in the `data/` folder and indexing is run before querying.")

# Main Page Layout
st.title("⚽ RefBot — Football Rules Q&A")
st.write(
    "Ask RefBot any question about football rules! Answers are generated using ONLY the official "
    "**IFAB Laws of the Game 2024/25** with citations to physical PDF pages."
)

# Verify if indexes exist
if not FIXED_INDEX_DIR.exists() or not SEMANTIC_INDEX_DIR.exists():
    st.error(
        "FAISS indexes not found on disk. Please run the index builder first:\n"
        "```bash\npython build_index.py\n```"
    )
    st.stop()

# Load the selected index
try:
    index, metadata = load_faiss_index(selected_index_dir)
except Exception as e:
    st.error(f"Error loading index: {e}")
    st.stop()

model = load_embedding_model()

# Session state initialization for stateless single-turn Q&A
if "current_question" not in st.session_state:
    st.session_state.current_question = ""
if "current_answer" not in st.session_state:
    st.session_state.current_answer = ""
if "current_sources" not in st.session_state:
    st.session_state.current_sources = []
if "last_strategy" not in st.session_state:
    st.session_state.last_strategy = strategy_label

def answer_question(question):
    hits = retrieve(question, index, metadata, model)
    answer = generate_answer(question, hits)
    st.session_state.current_answer = answer.text
    st.session_state.current_sources = answer.sources


# If strategy was toggled, invalidate current answer to force rerun or clear sources
if st.session_state.last_strategy != strategy_label:
    st.session_state.last_strategy = strategy_label
    # If there is a question, rerun search with the new index
    if st.session_state.current_question:
        with st.spinner("Rerunning query with new chunking strategy..."):
            answer_question(st.session_state.current_question)

# Chat Input box
user_query = st.chat_input("Ask a rules question (e.g., 'Is a handball in the build-up to a goal always disallowed?')")

if user_query:
    st.session_state.current_question = user_query
    
    with st.spinner("RefBot is searching the Laws of the Game..."):
        answer_question(user_query)

# Render Q&A blocks
if st.session_state.current_question:
    # User message
    with st.chat_message("user"):
        st.markdown(f"**{st.session_state.current_question}**")
        
    # RefBot response
    with st.chat_message("assistant", avatar="⚽"):
        st.markdown(st.session_state.current_answer)
        
        # If successfully answered, display expandable sources
        if st.session_state.current_sources:
            st.markdown("---")
            with st.expander("📚 View Cited Sources", expanded=True):
                for idx, hit in enumerate(st.session_state.current_sources):
                    st.markdown(f"##### Source {idx + 1}")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.markdown(f"**Location:** `{hit['law']}`")
                    with col2:
                        st.markdown(f"**Section:** `{hit['section']}`")
                    with col3:
                        pages = ", ".join(map(str, dict.fromkeys(span["page_number"] for span in hit["spans"])))
                        st.markdown(f"**Physical PDF page(s):** `{pages}` | **Similarity:** `{hit['score']*100:.1f}%`")
                    
                    for span in hit["spans"]:
                        st.caption(f"Physical PDF page {span['page_number']}")
                        st.info(span["text"])
