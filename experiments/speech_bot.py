# speech_rag_chatbot.py

import os
import json
import warnings
from langchain_groq.chat_models import ChatGroq
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.schema import Document
from dotenv import load_dotenv

# ---------- Speech libraries ----------
import speech_recognition as sr
from TTS.api import TTS
from playsound import playsound

# ---------- Suppress Warnings ----------
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

# ---------- Paths & Models ----------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DATA_PATH = "combined_dataset_fixed.json"
FAISS_INDEX_PATH = "faiss_index"
TTS_MODEL = "tts_models/en/ljspeech/tacotron2-DDC_ph"  # high-quality emotional voice

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# ---------- Initialize TTS ----------
tts = TTS(model_name=TTS_MODEL)

# ---------- Load JSON into Documents ----------
def load_json_data(filepath: str):
    with open(filepath, "r") as f:
        data = json.load(f)
    docs = [Document(page_content=row.get("text", json.dumps(row)), metadata={"id": i}) 
            for i, row in enumerate(data)]
    return docs

# ---------- Build / Load FAISS ----------
def build_faiss_index(docs):
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(FAISS_INDEX_PATH)
    return vectorstore

def load_faiss_index():
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return FAISS.load_local(FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)

# ---------- Prompt ----------
prompt_template = """
You are "Sunny", a friendly, empathetic, and understanding virtual therapist. 
Respond to the user's query with empathy, encouragement, and practical guidance.
### User Query: {question} ### Retrieved Therapy Records: {context} 
Limit response to 1 paragraph. Use comforting words like "I understand," "It's okay," "You're not alone," etc.
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

# ---------- Chatbot QA Chain ----------
def get_qa_chain(vectorstore):
    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name="llama-3.1-8b-instant"
    )
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )
    return qa_chain

# ---------- Speech Functions ----------
def recognize_speech():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("(listening...)")
        audio = recognizer.listen(source)
        try:
            text = recognizer.recognize_google(audio)
            return text
        except sr.UnknownValueError:
            return None
        except sr.RequestError:
            return None

def speak_text(text):
    audio_file = "response.wav"
    # generate audio with emotional tone
    tts.tts_to_file(
        text=text,
        file_path=audio_file,
        speaker=None,   # default voice
        style="soft"    # emotional, calm tone
    )
    playsound(audio_file)

# ---------- Main Loop ----------
def run_chatbot():
    if os.path.exists(FAISS_INDEX_PATH):
        vectorstore = load_faiss_index()
    else:
        docs = load_json_data(DATA_PATH)
        vectorstore = build_faiss_index(docs)

    qa_chain = get_qa_chain(vectorstore)
    print("✅ Chatbot ready! Say 'exit' to quit.\n")

    while True:
        user_input = recognize_speech()
        if user_input is None:
            continue
        if user_input.lower() in ["exit", "quit"]:
            print("You: exit")
            print("Bot: Goodbye! Take care.")
            speak_text("Goodbye! Take care.")
            break

        # Run RAG QA chain
        response = qa_chain({"query": user_input})
        bot_reply = response["result"]

        # 🎯 Clean conversation output
        print(f"You: {user_input}")
        print(f"Bot: {bot_reply}\n")

        speak_text(bot_reply)

# ---------- Entry ----------
if __name__ == "__main__":
    run_chatbot()
