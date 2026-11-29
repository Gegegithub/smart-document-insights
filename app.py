import os
import streamlit as st
from rag_core import answer
from ingest import ingest_single_pdf
from db import get_conn

st.set_page_config(page_title="Smart Document Insights", layout="wide")

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #4285F4, #EA4335, #FBBC05, #34A853);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .response-box {
        background-color: #f0f7ff;
        color: #1a1a1a;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #4285F4;
        min-height: 200px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">Smart Document Insights</p>', unsafe_allow_html=True)

# --- Section 1: Upload ---
st.markdown("### Import a document")

uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"], label_visibility="collapsed")

if uploaded_file:
    filename = uploaded_file.name
    ingested = st.session_state.get("ingested_files", [])

    if filename not in ingested:
        save_path = os.path.join("data", filename)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner(f"Ingesting {filename}..."):
            conn = get_conn()
            n = ingest_single_pdf(save_path, conn)
            conn.close()

        st.session_state.setdefault("ingested_files", []).append(filename)
        if n == 0:
            st.info(f"{filename} is already in the database.")
        else:
            st.success(f"{filename} ingested — {n} chunks indexed")
    else:
        st.info(f"{filename} is already in the database (current session).")

if st.session_state.get("ingested_files"):
    st.caption("Indexed this session: " + ", ".join(st.session_state["ingested_files"]))

st.markdown("---")

# --- Section 2: Query ---
st.markdown("### Ask a question")

col1, col2, col3 = st.columns([1, 3, 1])
with col2:
    query = st.text_input("", placeholder="Ask your question here...", label_visibility="collapsed")
    search_button = st.button("Search", use_container_width=True, type="primary")

if search_button and query:
    with st.spinner("Searching..."):
        resp, rows = answer(query, k=5)

    st.markdown("---")
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("### Answer")
        st.markdown(f'<div class="response-box">{resp}</div>', unsafe_allow_html=True)

    with col_right:
        st.markdown("### Sources & Scores")
        if rows:
            st.caption("Sources ordered by the cross-encoder. Bars show cosine similarity.")
        for i, (src, chunk, modality, score) in enumerate(rows):
            icon = "📄" if modality == "text" else "🖼️"
            filename = src.split("/")[-1].split("\\")[-1]
            st.markdown(f"**{icon} Source {i+1}:** {filename}")
            st.progress(max(0.0, min(1.0, float(score))), text=f"Cosine similarity: {score:.3f}")
            with st.expander("View excerpt"):
                st.caption(f"Type: {modality.upper()}")
                st.info(chunk[:300] + "..." if len(chunk) > 300 else chunk)
            st.markdown("")

st.markdown("---")
st.markdown('<p style="text-align:center;color:#888;font-size:0.8rem;">Powered by Gemini + pgvector</p>', unsafe_allow_html=True)
