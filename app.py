import os
import uuid
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Chat With Your PDF")

# ----------------------------
# Session State
# ----------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "db_ready" not in st.session_state:
    st.session_state.db_ready = False

if "db_path" not in st.session_state:
    st.session_state.db_path = None

# ----------------------------
# Embedding Model
# ----------------------------

@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

embedding_model = load_embedding_model()

# ----------------------------
# LLM
# ----------------------------

@st.cache_resource
def load_llm():
    return ChatMistralAI(
        model="mistral-small-2506"
    )

llm = load_llm()

# ----------------------------
# Prompt
# ----------------------------

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a helpful AI assistant.

Answer ONLY from the provided context.

If the answer is not available in the context, reply:

"I could not find the answer in the document."
"""
        ),
        (
            "human",
            """
Context:
{context}

Question:
{question}
"""
        ),
    ]
)

# ----------------------------
# Sidebar
# ----------------------------

with st.sidebar:

    st.header("Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"]
    )

    if uploaded_file:

        if st.button("Create Knowledge Base"):

            with st.spinner("Processing PDF..."):

                os.makedirs(
                    "uploaded_books",
                    exist_ok=True
                )

                pdf_path = os.path.join(
                    "uploaded_books",
                    uploaded_file.name
                )

                with open(pdf_path, "wb") as f:
                    f.write(
                        uploaded_file.getbuffer()
                    )

                loader = PyPDFLoader(pdf_path)

                docs = loader.load()

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                chunks = splitter.split_documents(
                    docs
                )

                unique_db = os.path.join(
                    "vectorstores",
                    str(uuid.uuid4())
                )

                os.makedirs(
                    "vectorstores",
                    exist_ok=True
                )

                Chroma.from_documents(
                    documents=chunks,
                    embedding=embedding_model,
                    persist_directory=unique_db
                )

                st.session_state.db_path = (
                    unique_db
                )

                st.session_state.db_ready = True

                st.session_state.messages = []

            st.success(
                "Knowledge Base Created Successfully!"
            )

# ----------------------------
# Chat Section
# ----------------------------

if st.session_state.db_ready:

    vectorstore = Chroma(
        persist_directory=st.session_state.db_path,
        embedding_function=embedding_model
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )

    for msg in st.session_state.messages:

        with st.chat_message(
            msg["role"]
        ):
            st.markdown(
                msg["content"]
            )

    question = st.chat_input(
        "Ask a question about the PDF..."
    )

    if question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.spinner(
            "Searching document..."
        ):

            retrieved_docs = retriever.invoke(
                question
            )

            context = "\n\n".join(
                [
                    doc.page_content
                    for doc in retrieved_docs
                ]
            )

            final_prompt = prompt.invoke(
                {
                    "context": context,
                    "question": question
                }
            )

            response = llm.invoke(
                final_prompt
            )

            answer = response.content

        with st.chat_message(
            "assistant"
        ):
            st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        with st.sidebar:

            st.divider()

            st.subheader(
                "Retrieved Chunks"
            )

            for i, doc in enumerate(
                retrieved_docs,
                start=1
            ):

                with st.expander(
                    f"Chunk {i}"
                ):
                    st.write(
                        doc.page_content
                    )

else:

    st.info(
        "Upload a PDF and click 'Create Knowledge Base' to start."
    )