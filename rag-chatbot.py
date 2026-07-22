import pdfplumber
import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
import ollama
import numpy as np
import faiss


def get_text_from_pdfs(files) -> str:
    """Extract raw text from one or more uploaded PDF files."""
    all_text = ""
    for uploaded_file in files:
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    all_text += text + "\n"
    return all_text

def get_chunks(text: str) -> list[str]:
    """Split a block of text into overlapping chunks."""

    #Quick explanation of the settings:
    # chunk_size=1000 — each chunk is roughly 1000 characters (~150-200 words)
    # chunk_overlap=150 — each chunk shares its last 150 characters with the next chunk's start. This prevents an idea from getting awkwardly cut in half right at a chunk boundary and losing meaning
    # separators — tells it to prefer splitting at paragraph breaks first, then line breaks, then spaces, only splitting mid-word as an absolute last resort
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.split_text(text)


def get_embeddings(chunks: list[str]) -> list[list[float]]:
    """Generate an embedding vector for each chunk."""
    response = ollama.embed(
        model='nomic-embed-text',
        input=chunks
    )
    return response['embeddings']

def get_faiss_index(embeddings: list[list[float]]) -> faiss.IndexFlatL2:
    """Build a searchable FAISS index from a list of embedding vectors."""
    # This just says: "this function takes in a list of vectors (each vector is a list of numbers), and gives back a FAISS index object."
    
    # FAISS needs a numpy array of float32 numbers, not a plain Python list
    vectors = np.array(embeddings, dtype='float32')
    # Right now, embeddings is a plain Python list of lists — e.g. [[0.1, 0.2, ...], [0.3, 0.1, ...], ...]. 
    # format (called an "array"). FAISS doesn't understand plain Python lists; it's built on top of a library called NumPy, which stores numbers in a special, highly efficient grid
    # So this line just converts your list into that format. dtype='float32' means 
    # "store each number using 32 bits of precision" — this is simply the specific number format FAISS requires; it won't work with anything else.
    # Think of it like: you wrote your shopping list on paper, but the filing cabinet (FAISS) only accepts index cards. This line copies your list onto index cards.

    # The vector length (e.g. 768 for nomic-embed-text)
    dimension = vectors.shape[1]
    # Every vector needs to be the same length (e.g. all 768 numbers long, since that's what nomic-embed-text produces).
    # vectors.shape tells you the size of your data as (number_of_chunks, length_of_each_vector) — like (12, 768) if you had 12 chunks.
    # [1] just grabs the second number — the length of each vector (768). 
    # We need to tell FAISS this length upfront so it knows what size of "boxes" to expect.

    # IndexFlatL2 = simplest kind of index: measures straight-line ("Euclidean") distance
    index = faiss.IndexFlatL2(dimension)
    # This creates an empty filing cabinet, telling it: "every card you'll ever hold will have exactly dimension numbers on it."
    # IndexFlatL2 specifically means: "when I ask you to search later, measure similarity using straight-line distance"
    # (like the distance between two dots on a map) — this is just the simplest, most literal way to measure "how close are two vectors."

    index.add(vectors)
    # This actually files all your vectors into the cabinet — loading every chunk's numbers into the index, ready to be searched later.
    return index

def search_chunks(question: str, index: faiss.IndexFlatL2, chunks: list[str], top_k: int = 3) -> list[str]:
    """Find the chunks most similar in meaning to the user's question."""
    # This function takes the user's typed question, the FAISS index we built earlier,
    # the original list of text chunks, and how many matches we want back (top_k).
    # It returns a list of the actual chunk texts that best match the question.

    # Turn the question into a vector, the exact same way we did for the chunks
    question_embedding = ollama.embed(
        model='nomic-embed-text',
        input=[question]
    )['embeddings'][0]
    # A question is just text, same as a chunk — so to compare it against our stored
    # chunk vectors, it has to go through the exact same conversion: text -> numbers.
    # We wrap `question` in a list ([question]) because ollama.embed() always expects
    # a list of texts, even if there's only one. ['embeddings'][0] then pulls out
    # the single vector we got back (the [0]th, and only, result).

    question_vector = np.array([question_embedding], dtype='float32')
    # Same reasoning as in get_faiss_index: FAISS only understands numpy arrays of
    # float32 numbers, not plain Python lists. We also wrap it in an extra [ ] here
    # because FAISS's search function expects a *batch* of questions (even if it's
    # a batch of just one) — so the shape needs to be (1, dimension), not just (dimension,).

    distances, indices = index.search(question_vector, top_k)
    # This is the actual search step: "FAISS, look at everything in your cabinet,
    # and give me the top_k closest matches to this new vector."
    # It returns two things side by side:
    #   - distances: how far away each match is (smaller number = more similar meaning)
    #   - indices: which position each matching chunk lives at in our original list
    # Both come back as a batch too (since we searched with a batch of one question),
    # so the real results are at position [0] of each — distances[0] and indices[0].

    matched_chunks = [chunks[i] for i in indices[0]]
    # indices[0] is just a list of numbers, like [7, 2, 9] — meaning "chunk #7, chunk #2,
    # and chunk #9 were the best matches." This line uses those numbers to go back into
    # our original `chunks` list and pull out the actual readable text for each match.

    return matched_chunks
    # Hand back the list of matching chunk texts, ready to be shown to the user
    # or passed along to the chat model to help it answer the question.

def generate_answer(question: str, matched_chunks: list[str]) -> str:
    """Ask the chat model to answer the question, using only the matched chunks as context."""
    # This function takes the user's question and the chunks of text we found to be
    # most relevant (from search_chunks), and asks llama3.1:8b to write an actual
    # answer using only that information. It returns the model's written response as a string.

    context = "\n\n".join(matched_chunks)
    # matched_chunks is a list of separate text pieces, like ["chunk A text", "chunk B text", "chunk C text"].
    # The model needs one single block of text to read, not a list — so this stitches
    # them all together into one string, with a blank line ("\n\n") between each chunk
    # so they stay visually separated and easy for the model to tell apart.

    prompt = f"""You are given context extracted from a document. Answer the question using ONLY the information in the context below.

Context:
{context}

Question: {question}

Answer:"""
    # This builds the actual message we send to the model — called a "prompt."
    # It's an f-string (the f before the quotes lets us drop in variables using {curly braces}),
    # so {context} and {question} get swapped in with their real values.
    #
    # Note the lines here start at column 0 (no indentation) even though we're inside
    # an indented function — that's intentional. If we let Python's normal indentation
    # bleed into the string, every line of context would start with extra spaces/tabs,
    # which can confuse smaller models about where the context actually begins and ends.
    #
    # The instruction is kept short and simple ("use ONLY the info in the context") —
    # smaller local models like this 8B one tend to overreact to long, strict-sounding
    # instructions (e.g. "if you don't know, tell them to look elsewhere!") by refusing
    # to answer even when the correct information is right there. Keeping it plain and
    # ending with "Answer:" nudges the model to just continue naturally with a response
    # instead of hedging.

    response = ollama.chat(
        model='llama3.1:8b',
        messages=[
            {'role': 'user', 'content': prompt}
        ]
    )
    # This sends the prompt to the actual chat model (llama3.1:8b) and waits for it
    # to generate a reply. Unlike ollama.embed() (which only turns text into numbers),
    # ollama.chat() is for real conversation — it reads the prompt and writes a response.
    # messages=[...] mimics a chat conversation format: each message has a 'role'
    # (here, 'user', meaning "this came from the person asking") and 'content' (the actual text).

    return response['message']['content']
    # The full response object contains extra metadata (timing, model info, etc.) —
    # this line reaches in and pulls out just the actual written reply text,
    # which is what we want to show to the user.

# --- Main app ---

st.header("My first Chatbot")

with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader("Upload a PDF file and start asking questions", type=["pdf"], accept_multiple_files=True)

if file:
    all_text = get_text_from_pdfs(file)
    chunks = get_chunks(all_text)
    embeddings = get_embeddings(chunks)
    index = get_faiss_index(embeddings)

    st.write(f"Number of chunks: {len(chunks)}")

    #get the question from the user
    question = st.text_input("Ask a question about your document:")
    if question:
        matched_chunks = search_chunks(question, index, chunks)

        answer = generate_answer(question, matched_chunks)

        st.write("### Answer")
        st.write(answer)

        with st.expander("See matched chunks used for this answer"):
            for i, chunk in enumerate(matched_chunks):
                st.write(f"--- Match {i+1} ---")
                st.write(chunk)