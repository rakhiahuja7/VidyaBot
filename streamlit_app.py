import os
import streamlit as st

from config import DATA_PATH, VECTOR_DB_PATH

from utils.loader import load_documents
from utils.splitter import split_documents
from utils.vectorstore import create_vector_store
from utils.retriever import get_retriever
from utils.llm import load_llm

from prompts.prompt import PROMPT

from guardrails.query_guardrail import is_query_allowed
from guardrails.response_guardrail import is_response_safe

# =====================================================
# Page Config
# =====================================================

st.set_page_config(
    page_title="VidyaBot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 VidyaBot")
st.markdown("##AI Learning Companion")
st.markdown("---")

# =====================================================
# Load Vector Database (Only First Time)
# =====================================================

if not os.path.exists(VECTOR_DB_PATH):

    with st.spinner("Creating Vector Database..."):

        documents = load_documents(DATA_PATH)

        chunks = split_documents(documents)

        create_vector_store(chunks)

# =====================================================
# Load Retriever & LLM
# =====================================================

@st.cache_resource
def load_resources():

    retriever = get_retriever()

    llm = load_llm()

    return retriever, llm

retriever, llm = load_resources()

# =====================================================
# User Input
# =====================================================

question = st.text_input(
    "Ask your question..."
)

# =====================================================
# Ask Button
# =====================================================

if st.button("Ask"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner("Searching study material..."):

            try:

                # -----------------------------------------
                # Query Guardrail
                # -----------------------------------------

                allowed, score = is_query_allowed(question)

                if not allowed:

                    st.error(
                        "Sorry! This question is outside the uploaded study material."
                    )

                else:

                    # -----------------------------------------
                    # Retrieval
                    # -----------------------------------------

                    docs = retriever.invoke(question)

                    if not docs:

                        st.warning(
                            "No relevant information found in the uploaded documents."
                        )

                    else:

                        context = "\n\n".join(
                            doc.page_content
                            for doc in docs
                        )

                        # -----------------------------------------
                        # Prompt
                        # -----------------------------------------

                        prompt = PROMPT.format(
                            context=context,
                            question=question
                        )

                        # -----------------------------------------
                        # LLM
                        # -----------------------------------------

                        response = llm.invoke(prompt)

                        answer = response.content

                        # -----------------------------------------
                        # Response Guardrail
                        # -----------------------------------------

                        if not is_response_safe(
                            question,
                            context,
                            answer
                        ):

                            st.warning(
                                "⚠️ I couldn't generate a reliable answer from the uploaded documents."
                            )

                        else:

                            st.divider()

                            st.markdown("## 📖 Answer")

                            st.markdown(answer)

                            st.divider()

                            with st.expander("📊 Retrieval Details"):

                                st.write(f"Retrieved Chunks : {len(docs)}")
                                st.write(f"Similarity Score : {round(score,3)}")

            except Exception as e:

                st.error(f"Error : {e}")

with st.sidebar:

    st.title("📚 VidyaBot")

    st.markdown("---")

    st.markdown("""
        ### 🤖 AI Learning Companion

        Ask questions from your uploaded study material using Retrieval-Augmented Generation (RAG).

        **Tech Stack**
        - Gemini
        - LangChain
        - ChromaDB
        - Sentence Transformers
        - Streamlit
        """)

    st.markdown("---")

    st.info(
        """
        This application answers questions from the study material already loaded into the knowledge base.
        """
    )

    st.markdown("---")

    st.caption(
        "VidyaBot • Built using LangChain, ChromaDB, Gemini & Streamlit"
    )