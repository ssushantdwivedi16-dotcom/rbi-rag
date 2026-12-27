"""Web interface for the RBI Regulations Assistant."""

import streamlit as st

from rbi_rag.answer_generator import answer_stream
from rbi_rag.chunker import DOC_TITLES
from rbi_rag.embedder import get_model
from rbi_rag.retriever import get_reranker


@st.cache_resource(show_spinner="Loading search models (first start only)...")
def warm_up():
    get_model()
    get_reranker()
    return True


warm_up()

st.set_page_config(page_title="RBI Regulations Assistant", page_icon="🏦", layout="centered")

st.title("RBI Regulations Assistant")
st.caption("Answers from RBI Directions for Commercial Banks, with citations to the exact page.")

with st.sidebar:
    st.header("Search settings")
    options = {"All documents": None} | {title: doc_id for doc_id, title in DOC_TITLES.items()}
    choice = st.selectbox("Search in", list(options.keys()))
    k = st.slider("Sources to use", min_value=3, max_value=8, value=5)
    st.divider()
    st.caption(
        "For reference only. Always verify with the official RBI Direction "
        "before acting on an answer."
    )

examples = [
    "How often must a bank update KYC for a high-risk customer?",
    "Will I be charged a penalty if I break my fixed deposit early?",
    "How quickly must a bank close my credit card after I ask?",
]
st.write("**Try an example:**")
cols = st.columns(len(examples))
for col, example in zip(cols, examples):
    if col.button(example, use_container_width=True):
        st.session_state["question"] = example

question = st.text_input("Your question", key="question", placeholder="Ask about any RBI Direction...")

if st.button("Get answer", type="primary") and question.strip():
    with st.spinner("Searching the Directions..."):
        sources, pieces = answer_stream(question, k=k, doc_id=options[choice])

    if not sources:
        st.warning("No matching passages found.")
        st.stop()

    st.subheader("Answer")
    try:
        st.write_stream(pieces)
    except Exception as error:
        st.error(f"Something went wrong: {error}")
        st.stop()

    st.subheader("Sources")
    for s in sources:
        label = f"[{s['n']}] {s['doc_title']} — page {s['page']}"
        if s["heading"]:
            label += f" — {s['heading']}"
        with st.expander(label):
            st.write(s["text"])