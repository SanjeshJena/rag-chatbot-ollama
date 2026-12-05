
import streamlit as st
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
import tempfile
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")
st.title("🤖 RAG Chatbot - Ollama 14b")

st.sidebar.success("Model: qwen2.5:14b (CPU)")
st.sidebar.info("Embeddings: nomic-embed-text (CPU)")

pdf = st.file_uploader("PDF upload kar bro", type="pdf")

if pdf:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf.read())
        path = tmp.name

    try:
        with st.spinner("PDF padh raha hu..."):
            docs = PyPDFLoader(path).load()

            chunks = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            ).split_documents(docs)

            embeddings = OllamaEmbeddings(
                model="nomic-embed-text",
                num_gpu=0
            )

            vectordb = Chroma.from_documents(chunks, embeddings)
            retriever = vectordb.as_retriever(
                search_kwargs={"k": 4}
            )

        st.success(f"Ho gaya! {len(chunks)} chunks ban gaye.")

        q = st.text_input("Apna question likh:")

        if q:
            with st.spinner("Soch raha hu..."):
                context = "\n\n".join(
                    [d.page_content for d in retriever.invoke(q)]
                )

                llm = OllamaLLM(
                    model="qwen2.5:14b",
                    num_gpu=0
                )

                prompt = f"""
Context:
{context}

Question: {q}

IMPORTANT INSTRUCTIONS:
- Answer only in English.
- Use simple, clear English.
- Do not use Hindi or Hinglish.
- Do not write in Devanagari script.
- Use only the provided context.
- If the answer is not available in the context, clearly say so.
"""

                ans = llm.invoke(prompt)

                st.write("### Answer:")
                st.write(ans)

    except Exception as e:
        st.error(f"Error: {e}")

    finally:
        if os.path.exists(path):
            os.remove(path)
