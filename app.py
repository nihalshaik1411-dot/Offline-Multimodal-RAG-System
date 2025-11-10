import streamlit as st
from PIL import Image
import os
import tempfile
import faiss
from sentence_transformers import SentenceTransformer
import pytesseract
import fitz  # PyMuPDF
import speech_recognition as sr
import pyttsx3

# Initialize Embedding Model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# UI Setup
st.set_page_config(page_title="Offline Multimodal RAG System", page_icon="🤖", layout="wide")
st.title("🧠 Offline Multimodal RAG System")
st.markdown("### Designed by **KnowlEdge Hunters** for Smart India Hackathon 2025")

st.info("Upload your documents, images, or audio — Ask questions, get smart offline answers!")

# Upload Section
uploaded_file = st.file_uploader("📤 Upload a file (PDF / DOC / Image / Audio)", type=["pdf", "jpg", "png", "jpeg", "wav", "mp3"])
query = st.text_input("💬 Enter your question:")

if uploaded_file:
    file_type = uploaded_file.name.split('.')[-1].lower()
    text_content = ""

    if file_type == "pdf":
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            doc = fitz.open(tmp.name)
            for page in doc:
                text_content += page.get_text()
        st.success("✅ PDF content extracted successfully!")

    elif file_type in ["jpg", "jpeg", "png"]:
        image = Image.open(uploaded_file)
        text_content = pytesseract.image_to_string(image)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        st.success("✅ Text extracted from image!")

    elif file_type in ["wav", "mp3"]:
        recognizer = sr.Recognizer()
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_type}") as tmp:
            tmp.write(uploaded_file.read())
            with sr.AudioFile(tmp.name) as source:
                audio_data = recognizer.record(source)
                text_content = recognizer.recognize_google(audio_data)
        st.success("✅ Audio transcribed successfully!")

    else:
        st.warning("Unsupported file type")

    # Embedding and FAISS Indexing
    if text_content.strip():
        corpus_embeddings = embedder.encode([text_content])
        dimension = corpus_embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(corpus_embeddings)

        if query:
            query_embedding = embedder.encode([query])
            D, I = index.search(query_embedding, k=1)
            answer_context = text_content[:1000]
            
            st.subheader("🧩 Retrieved Context")
            st.write(answer_context)

            st.subheader("🗣️ Generated Answer (Local LLM Simulation)")
            response = f"Based on the context, here's a summary:\n\n{answer_context[:400]}..."
            st.write(response)

            # Optional Text-to-Speech
            if st.button("🔊 Speak the Answer"):
                engine = pyttsx3.init()
                engine.say(response)
                engine.runAndWait()
