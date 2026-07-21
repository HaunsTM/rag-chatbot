import pdfplumber
import streamlit as st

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