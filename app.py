
import os
import base64
import io

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

load_dotenv()

ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip().rstrip("/")
API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
DESCRIPTION_MODEL = os.getenv(
    "AZURE_OPENAI_DEPLOYMENT", "gpt-4o"
).strip()
IMAGE_MODEL = os.getenv(
    "AZURE_OPENAI_IMAGE_DEPLOYMENT", ""
).strip()

st.set_page_config(
    page_title="AI Image Studio",
    page_icon="🖼️",
    layout="centered"
)

st.title("🖼️ AI Image Studio")
st.write("Describe existing images or generate new ones.")

# Keep the OpenAI-compatible endpoint format
BASE_URL = ENDPOINT
if BASE_URL and not BASE_URL.endswith("/openai/v1"):
    BASE_URL = BASE_URL + "/openai/v1"

def get_client():
    if not BASE_URL or not API_KEY:
        raise ValueError(
            "Check AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY in .env."
        )

    return OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL + "/"
    )


describe_tab, generate_tab = st.tabs(
    ["🔍 Describe Image", "🎨 Generate Image"]
)


# --------------------------------------------------
# TAB 1: IMAGE DESCRIPTION — existing functionality
# --------------------------------------------------
with describe_tab:
    st.subheader("Describe an Image")
    st.write("Upload an image to get a description from GPT-4o.")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg", "webp"],
        key="description_upload"
    )

    if uploaded_file:
        image_bytes = uploaded_file.getvalue()
        mime_type = uploaded_file.type or "image/jpeg"

        st.image(
            image_bytes,
            caption="Uploaded image",
            use_container_width=True
        )

        if st.button(
            "Describe Image",
            type="primary",
            key="describe_button"
        ):
            try:
                client = get_client()

                encoded_image = base64.b64encode(
                    image_bytes
                ).decode("utf-8")

                image_data_url = (
                    f"data:{mime_type};base64,{encoded_image}"
                )

                with st.spinner("Analyzing image..."):
                    response = client.chat.completions.create(
                        model=DESCRIPTION_MODEL,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "Describe images accurately and clearly. "
                                    "Mention visible objects, people, setting, "
                                    "colors, and important details. "
                                    "Do not invent details that cannot be seen."
                                )
                            },
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": "Describe this image."
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": image_data_url
                                        }
                                    }
                                ]
                            }
                        ],
                        max_tokens=500
                    )

                description = (
                    response.choices[0].message.content or
                    "No description was returned."
                )

                st.subheader("Image Description")
                st.write(description)

                st.download_button(
                    "Download Description",
                    data=description,
                    file_name="image_description.txt",
                    mime="text/plain",
                    key="download_description"
                )

            except Exception as error:
                st.error("Could not describe the image.")
                st.code(str(error))


# --------------------------------------------------
# TAB 2: IMAGE GENERATION — new functionality
# --------------------------------------------------
with generate_tab:
    st.subheader("Generate a New Image")
    st.write("Describe the image you want the model to create.")

    prompt = st.text_area(
        "Image prompt",
        placeholder="A beautiful futuristic city at sunset...",
        height=120,
        key="generation_prompt"
    )

    if st.button(
        "Generate Image",
        type="primary",
        key="generate_button"
    ):
        if not prompt.strip():
            st.warning("Please enter a description for the image.")
        elif not IMAGE_MODEL:
            st.error(
                "Image generation deployment is not configured. "
                "Add AZURE_OPENAI_IMAGE_DEPLOYMENT to your .env file."
            )
        else:
            try:
                client = get_client()

                with st.spinner("Generating image..."):
                    result = client.images.generate(
                        model=IMAGE_MODEL,
                        prompt=prompt.strip(),
                        size="1024x1024",
                        n=1
                    )

                item = result.data[0]

                if getattr(item, "b64_json", None):
                    image_bytes = base64.b64decode(item.b64_json)
                    generated_image = Image.open(
                        io.BytesIO(image_bytes)
                    )

                    st.success("Image generated successfully!")
                    st.image(
                        generated_image,
                        caption="Generated Image",
                        use_container_width=True
                    )

                    st.download_button(
                        "Download Image",
                        data=image_bytes,
                        file_name="generated_image.png",
                        mime="image/png",
                        key="download_generated_image"
                    )

                elif getattr(item, "url", None):
                    st.success("Image generated successfully!")
                    st.image(
                        item.url,
                        caption="Generated Image",
                        use_container_width=True
                    )

                else:
                    st.error(
                        "The model responded, but no image data or URL "
                        "was returned."
                    )

            except Exception as error:
                st.error("Image generation failed.")
                st.code(str(error))

                st.info(
                    "Check that the image-generation deployment exists "
                    "and supports the Images API. The GPT-4o deployment "
                    "used for image description may not support image generation."
                )
