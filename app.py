# app.py
import streamlit as st
from PIL import Image, UnidentifiedImageError
import os
import tempfile
import faiss
from sentence_transformers import SentenceTransformer
import pytesseract
import fitz  # PyMuPDF
import speech_recognition as sr
import pyttsx3
import numpy as np

# ---- Initialize embedding model (ensure model is available offline) ----
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# ---- Streamlit UI ----
st.set_page_config(page_title="Offline Multimodal RAG System", page_icon="🤖", layout="wide")
st.title("🧠 Offline Multimodal RAG System (Demo)")
st.markdown("Designed by **KnowlEdge Hunters** for SIH 2025")

st.info("Upload a PDF, Image, or Audio file. This demo extracts text, indexes it, and returns a context snippet.")

uploaded_file = st.file_uploader("📤 Upload (pdf / jpg / png / jpeg / wav / mp3)", type=["pdf", "jpg", "png", "jpeg", "wav", "mp3"])
query = st.text_input("💬 Enter your question:")

# Utility: show helpful note if tesseract binary missing
def check_tesseract():
    try:
        _ = pytesseract.get_tesseract_version()
        return True, None
    except Exception as e:
        return False, str(e)

tess_ok, tess_err = check_tesseract()
if not tess_ok:
    st.warning(
        "Tesseract OCR binary not found. Image OCR will fail until tesseract is installed on the machine. "
        "Install: `sudo apt-get install tesseract-ocr` (Linux) or use the proper installer for your OS."
    )

if uploaded_file:
    file_ext = uploaded_file.name.split(".")[-1].lower()
    text_content = ""
    try:
        if file_ext == "pdf":
            # Save temp file and extract text with PyMuPDF
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp_path = tmp.name
            doc = fitz.open(tmp_path)
            for page in doc:
                text_content += page.get_text("text")
            os.remove(tmp_path)
            st.success("✅ PDF content extracted!")

        elif file_ext in ("jpg", "jpeg", "png"):
            try:
                # Ensure PIL image is opened and converted to RGB (common source of pytesseract errors)
                image = Image.open(uploaded_file).convert("RGB")
            except UnidentifiedImageError:
                st.error("Could not identify image file. Please upload a valid JPG/PNG.")
                image = None

            if image is not None:
                st.image(image, caption="Uploaded image", use_column_width=True)
                if tess_ok:
                    try:
                        text_content = pytesseract.image_to_string(image)
                        st.success("✅ Text extracted from image!")
                    except Exception as e:
                        st.error("OCR failed: " + str(e))
                        text_content = ""
                else:
                    st.error("Tesseract binary missing — OCR skipped.")
                    text_content = ""

        elif file_ext in ("wav", "mp3"):
            # Save temp audio and use SpeechRecognition (note: recognize_google requires internet)
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}") as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp_path = tmp.name
            recognizer = sr.Recognizer()
            with sr.AudioFile(tmp_path) as source:
                audio_data = recognizer.record(source)
            try:
                # NOTE: recognizer.recognize_google uses online Google API; if truly offline, replace with Vosk/whisper.cpp
                text_content = recognizer.recognize_google(audio_data)
                st.success("✅ Audio transcribed (via Google API).")
            except sr.RequestError:
                st.error("Speech recognition service unavailable (this demo used Google STT which is online). Use Vosk/whisper for offline.")
                text_content = ""
            except sr.UnknownValueError:
                st.error("Could not understand audio.")
                text_content = ""
            finally:
                os.remove(tmp_path)

        else:
            st.warning("Unsupported file type.")

    except Exception as e:
        st.error("Error while processing file: " + str(e))
        text_content = ""

    # If we have extracted text, create embedding and simple FAISS index
    if text_content and text_content.strip():
        st.subheader("🔎 Extracted text (preview)")
        st.write(text_content[:2000])  # show only a preview

        # Create embeddings and FAISS index
        corpus_embeddings = embedder.encode([text_content], convert_to_numpy=True)
        if corpus_embeddings is None or len(corpus_embeddings.shape) == 1:
            corpus_embeddings = np.array([corpus_embeddings])
        dimension = corpus_embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(corpus_embeddings)

        if query:
            query_embedding = embedder.encode([query], convert_to_numpy=True)
            # ensure numpy dims
            if len(query_embedding.shape) == 1:
                query_embedding = np.array([query_embedding])
            D, I = index.search(query_embedding, k=1)
            idx = int(I[0][0])
            retrieved = text_content  # here only one chunk; in real system chunk and retrieve specific chunk
            st.subheader("🧩 Retrieved Context")
            st.write(retrieved[:1000])

            st.subheader("🗣️ Generated Answer (simulated)")
            # In production, pass `retrieved`+`query` to a local LLM (llama.cpp / GPT4All)
            answer = f"(Simulated) Based on the document, here's a short summary:\n\n{retrieved[:400]}..."
            st.write(answer)

            if st.button("🔊 Speak Answer"):
                try:
                    engine = pyttsx3.init()
                    engine.say(answer)
                    engine.runAndWait()
                except Exception as e:
                    st.error("TTS failed: " + str(e))
    else:
        st.info("No text was extracted from the uploaded file yet. Try a different file or check the Tesseract installation for images.")
