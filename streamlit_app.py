import streamlit as st
from google import genai
import time

# Show title and description.
st.set_page_config(page_title="Gemini Chatbot App", page_icon="💬", layout="centered")
st.title("💬 Gemini Conversational App")
st.write(
    "This is a simple chatbot that uses Google's latest Gemini 3.5 Flash model. "
    "To use this app, you need to provide a Gemini API key, which you can get "
    "[here](https://aistudio.google.com/app/u/1/api-keys)."
)

# Ask user for their Gemini API key
gemini_api_key = st.text_input("Gemini API Key", type="password")

if not gemini_api_key:
    st.info("Please add your Gemini API key to continue.", icon="🗝️")
else:
    # 1. Initialize the official Google GenAI Client
    if "gemini_client" not in st.session_state:
        st.session_state.gemini_client = genai.Client(api_key=gemini_api_key)

    # 2. Initialize or retrieve the Gemini Chat Session
    # Using chats.create handles conversational memory automatically for you.
    if "chat_session" not in st.session_state:
        st.session_state.chat_session = st.session_state.gemini_client.chats.create(
            model="gemini-3.5-flash"
        )

    # 3. Create a session state variable to store display history for UI rendering
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display existing chat messages in the UI
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 4. Handle Chat Input
    if prompt := st.chat_input("What would you like to ask?"):
        
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate streamed response using send_message_stream on the chat session
        with st.chat_message("assistant"):
            try:
                # Initiate stream
                response_stream = st.session_state.chat_session.send_message_stream(prompt)
                
                # Define a generator helper to feed chunks directly into st.write_stream
                def stream_generator():
                    for chunk in response_stream:
                        yield chunk.text

                # Render stream live in UI
                full_response = st.write_stream(stream_generator())
                
            except Exception as e:
                full_response = f"An error occurred while connecting to the Gemini API: {e}"
                st.error(full_response)

            # Store final assistant response in history
            st.session_state.messages.append({"role": "assistant", "content": full_response})
