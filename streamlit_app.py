import streamlit as st
from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO

# Show title and description.
st.set_page_config(page_title="Gemini Multimodal App", page_icon="🎨", layout="centered")
st.title("🎨 Gemini Text & Image Generator")
st.write(
    "This app can chat normally OR generate real images! "
    "If your prompt starts with **'draw'**, **'generate an image'**, or **'create a picture'**, "
    "the app will route your request to Google's **Imagen 3** model."
)

# Ask user for their Gemini API key
gemini_api_key = st.text_input("Gemini API Key", type="password")

if not gemini_api_key:
    st.info("Please add your Gemini API key to continue.", icon="🗝️")
else:
    # 1. Initialize the official Google GenAI Client
    if "gemini_client" not in st.session_state:
        st.session_state.gemini_client = genai.Client(api_key=gemini_api_key)

    # 2. Initialize or retrieve the Gemini Chat Session for normal text conversations
    if "chat_session" not in st.session_state:
        st.session_state.chat_session = st.session_state.gemini_client.chats.create(
            model="gemini-3.5-flash"
        )

    # 3. Initialize visual message history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display existing messages (supporting both text and generated images)
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["type"] == "text":
                st.markdown(message["content"])
            elif message["type"] == "image":
                st.image(message["content"], caption=message["caption"])

    # 4. Handle User Input
    if prompt := st.chat_input("Ask a question, or say: 'draw a futuristic city'..."):
        
        # Display user prompt in chat
        st.session_state.messages.append({"role": "user", "type": "text", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 5. Routing Logic: Is the user asking for an image?
        is_image_request = any(keyword in prompt.lower() for keyword in ["draw", "generate an image", "create a picture", "image of", "photo of"])

        with st.chat_message("assistant"):
            if is_image_request:
                # ROUTE TO IMAGEN 3
                with st.spinner("Brush in hand... Imagen 3 is generating your image..."):
                    try:
                        # Call the dedicated image generation endpoint
                        response = st.session_state.gemini_client.models.generate_images(
                            model='imagen-3.0-generate-002',
                            prompt=prompt,
                            config=types.GenerateImagesConfig(
                                number_of_images=1,
                                aspect_ratio="1:1"  # Options: "1:1", "3:4", "4:3", "16:9"
                            )
                        )

                        # Extract the image bytes and convert to a viewable PIL Image
                        generated_image_data = response.generated_images[0]
                        image_bytes = BytesIO(generated_image_data.image.image_bytes)
                        pil_image = Image.open(image_bytes)

                        # Display the image in the Streamlit UI
                        st.image(pil_image, caption=f"Generated: '{prompt}'")
                        
                        # Save the image to the chat history state
                        st.session_state.messages.append({
                            "role": "assistant",
                            "type": "image",
                            "content": pil_image,
                            "caption": prompt
                        })

                    except Exception as e:
                        error_msg = f"Failed to generate image: {e}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "type": "text", "content": error_msg})
            else:
                # ROUTE TO GEMINI 3.5 FLASH FOR TEXT CHAT
                try:
                    response_stream = st.session_state.chat_session.send_message_stream(prompt)
                    
                    def stream_generator():
                        for chunk in response_stream:
                            yield chunk.text

                    full_response = st.write_stream(stream_generator())
                    
                except Exception as e:
                    full_response = f"An error occurred: {e}"
                    st.error(full_response)

                st.session_state.messages.append({"role": "assistant", "type": "text", "content": full_response})
