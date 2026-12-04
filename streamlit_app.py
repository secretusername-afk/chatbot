import streamlit as st
from google import genai

# 1. Page Configuration & Header UI
st.set_page_config(page_title="Gemini Multimodal App",
                   page_icon="🎨", layout="centered")
st.title("🎨 Gemini Text & Image Generator")
st.write(
    "This app can chat normally OR generate real images! "
    "If your prompt starts with words like **'draw'**, **'generate'**, **'create a picture'**, or **'photo of'**, "
    "the app will route your request to Google's **Gemini Nano Banana 2.1** model."
)

# 2. API Key Authentication UI
gemini_api_key = st.text_input("Gemini API Key", type="password")

if not gemini_api_key:
    st.info("Please add your Gemini API key to continue.", icon="🗝️")
else:
    # Initialize the official Google GenAI Client
    if "gemini_client" not in st.session_state:
        st.session_state.gemini_client = genai.Client(api_key=gemini_api_key)

    # Initialize or retrieve the Gemini Chat Session for normal text conversations
    if "chat_session" not in st.session_state:
        st.session_state.chat_session = st.session_state.gemini_client.chats.create(
            model="gemini-3.5-flash"
        )

    # Initialize visual message history for rendering inside the UI
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 3. Render Message History (Supports both text and generated images)
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["type"] == "text":
                st.markdown(message["content"])
            elif message["type"] == "image":
                st.image(message["content"], caption=message["caption"])

    # 4. Handle Live User Chat Input
    if prompt := st.chat_input("Ask a question, or say: 'draw a futuristic city'..."):

        # Display user prompt in chat
        st.session_state.messages.append(
            {"role": "user", "type": "text", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 5. Routing Logic: Determine if the user wants text or an image
        image_keywords = ["draw", "generate an image",
                          "create a picture", "image of", "photo of", "create an image"]
        is_image_request = any(keyword in prompt.lower()
                               for keyword in image_keywords)

        with st.chat_message("assistant"):
            if is_image_request:
                # ROUTE TO GEMINI NANO BANANA (Simplified Interactions API)
                with st.spinner("Laying down brushstrokes..."):
                    try:
                        # Call the interactions client for a simplified multimodal return
                        interaction = st.session_state.gemini_client.interactions.create(
                            model="gemini-nano-banana-2.1",
                            input=prompt
                        )

                        # Directly extract the PIL Image from the convenience property
                        pil_image = interaction.output_image

                        if pil_image:
                            # Display the image in Streamlit
                            st.image(
                                pil_image, caption=f"Generated: '{prompt}'")

                            # Save to chat history state
                            st.session_state.messages.append({
                                "role": "assistant",
                                "type": "image",
                                "content": pil_image,
                                "caption": prompt
                            })
                        else:
                            st.warning(
                                "The model did not return an image. The prompt may have triggered a safety filter.")

                    except Exception as e:
                        error_msg = f"Failed to generate image: {e}"
                        st.error(error_msg)
                        st.session_state.messages.append(
                            {"role": "assistant", "type": "text", "content": error_msg})
            else:
                # ROUTE TO GEMINI 3.5 FLASH (Standard Streaming Text Chat)
                try:
                    response_stream = st.session_state.chat_session.send_message_stream(
                        prompt)

                    def stream_generator():
                        for chunk in response_stream:
                            yield chunk.text

                    full_response = st.write_stream(stream_generator())

                except Exception as e:
                    full_response = f"An error occurred: {e}"
                    st.error(full_response)

                st.session_state.messages.append(
                    {"role": "assistant", "type": "text", "content": full_response})
