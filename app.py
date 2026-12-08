import streamlit as st
from rag_pipeline import answer_question, TOP_K, MIN_SCORE, llm_name

st.set_page_config(page_title="Assistant documentaire RAG", layout="wide")
st.title("📚 Assistant documentaire RAG")

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    k = st.slider("Top-k", 1, 10, TOP_K)
    diag = st.checkbox("Mode diagnostic (chunks + prompt)", value=True)
    st.caption(f"LLM : {llm_name()} · seuil de similarité : {MIN_SCORE}")
    if st.button("🗑️ Effacer l'historique"):
        st.session_state.history = []
        st.rerun()

question = st.chat_input("Posez votre question...")
if question:
    try:
        with st.spinner("Recherche et génération..."):
            res = answer_question(question, k)
        st.session_state.history.append({"q": question, **res})
    except Exception as e:  # index absent, clé API manquante, erreur réseau/Groq...
        st.error(f"Erreur : {e}")

for h in st.session_state.history:
    with st.chat_message("user"):
        st.write(h["q"])
    with st.chat_message("assistant"):
        if h["refused"]:
            st.warning(h["answer"])
        else:
            st.write(h["answer"])
            st.caption("Sources : " + " ; ".join(f"{s} p.{p}" for s, p in h["sources"]))
        if diag:
            with st.expander("Chunks récupérés"):
                for c in h["chunks"]:
                    st.markdown(f"**{c['metadata']['source']} p.{c['metadata']['page']}** — score {c['score']:.3f}")
                    st.text(c["text"])
            if h["prompt"]:
                with st.expander("Prompt envoyé au LLM"):
                    st.text(h["prompt"])
