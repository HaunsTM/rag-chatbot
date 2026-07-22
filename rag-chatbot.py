import pdfplumber
import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.header("My first Chatbot")


with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader("Upload a PDF file and start asking questions", type=["pdf"], accept_multiple_files=True)

# New part: read text out of the uploaded PDF(s)
if file is not None:
    all_text = ""
    for uploaded_file in file:
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    all_text += text + "\n"

    st.write(all_text)  # temporary — just to see it worked
    # New part: split the text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )
#     Quick explanation of the settings:

# chunk_size=1000 — each chunk is roughly 1000 characters (~150-200 words)
# chunk_overlap=150 — each chunk shares its last 150 characters with the next chunk's start. This prevents an idea from getting awkwardly cut in half right at a chunk boundary and losing meaning
# separators — tells it to prefer splitting at paragraph breaks first, then line breaks, then spaces, only splitting mid-word as an absolute last resort
    chunks = text_splitter.split_text(all_text) 
    k=7
    st.write(f"Number of chunks: {len(chunks)}")
    st.write(chunks)  # temporary — just to see the result