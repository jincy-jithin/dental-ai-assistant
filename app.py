import streamlit as st

from rag.retriever import search_docs
from rag.prompts import get_prompt
from ai.llm import generate_answer
from ai.whisper_stt import transcribe
from ai.tts import speak

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


st.set_page_config(page_title="Dental AI Assistant")
st.title("Tooth & Root AI Assistant")

# -------------------------
# Chat memory
# -------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_audio" not in st.session_state:
    st.session_state.last_audio = None

if "audio_key" not in st.session_state:
    st.session_state.audio_key = 0

# Display history
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# -------------------------
# Inputs
# -------------------------
text_input = st.chat_input("Hi, How can I help you today?")
audio_input = st.audio_input("Or speak",key=f"audio_{st.session_state.audio_key}")

prompt = None

# -------------------------
# AUDIO INPUT (only if NEW)
# -------------------------
if audio_input is not None:

    audio_bytes = audio_input.getvalue()

    if audio_bytes != st.session_state.last_audio:

        st.session_state.last_audio = audio_bytes

        with open("input.wav", "wb") as f:
            f.write(audio_bytes)

        prompt = transcribe("input.wav")

        # Reset audio widget (IMPORTANT)
        st.session_state.audio_key += 1
        
# -------------------------
# TEXT INPUT (always override)
# -------------------------
if text_input:
    prompt = text_input

# -------------------------
# Main pipeline
# -------------------------
if prompt:

    # Save user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )
    st.chat_message("user").write(prompt)

    with st.spinner("Thinking..."):
        # Retrieve RAG context
        context = search_docs(prompt)

        # Convert history → LangChain messages
        chat_history = []

        for m in st.session_state.messages:
            if m["role"] == "user":
                chat_history.append(HumanMessage(content=m["content"]))
            else:
                chat_history.append(AIMessage(content=m["content"]))

       # Add RAG context as system message
        system_prompt = f""" 
You are a helpful dental assistant for Tooth & Root Clinic.
Use the context below to answer:
{context}"""
        
        chat_history.insert(0, SystemMessage(content=system_prompt))
        # response = llm.invoke(chat_history).content
        response = generate_answer(chat_history)
       
   # Save response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
})

    st.chat_message("assistant").write(response)
    # Voice output
    audio_file = speak(response)
    st.audio(audio_file)
        
