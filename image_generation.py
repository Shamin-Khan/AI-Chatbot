
import os
import base64
import requests
from dotenv import load_dotenv

# Load Azure credentials
load_dotenv()

endpoint = os.getenv("AZURE_AI_ENDPOINT", "").rstrip("/")
api_key = os.getenv("AZURE_AI_API_KEY")
deployment = os.getenv("QWEN_IMAGE_DEPLOYMENT")

if not endpoint or not api_key or not deployment:
    raise ValueError(
        "Please configure AZURE_AI_ENDPOINT, "
        "AZURE_AI_API_KEY, and QWEN_IMAGE_DEPLOYMENT in .env"
    )

# Handle an endpoint copied with an API path already included
endpoint = endpoint.removesuffix("/openai/v1/responses")
endpoint = endpoint.removesuffix("/openai/v1")

url = f"{endpoint}/openai/v1/images/generations"

def generate_image(prompt):
    payload = {
        "model": deployment,
        "prompt": prompt,
        "size": "1024x1024",
        "n": 1
    }

    headers = {
    "api-key": api_key,
    "Content-Type": "application/json",
    "azure-resource-enc": os.getenv("AZURE_RESOURCE_ENC", "")
}

    print("Generating image... Please wait!")

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=300
        )

        response.raise_for_status()
        result = response.json()

        # Extract generated image
        image_data = result["data"][0]

        if "b64_json" in image_data:
            image_bytes = base64.b64decode(
                image_data["b64_json"]
            )
        elif "url" in image_data:
            image_response = requests.get(
                image_data["url"], timeout=120
            )
            image_response.raise_for_status()
            image_bytes = image_response.content
        else:
            raise ValueError(
                "No image data found in the response."
            )

        output_file = "generated_image.png"

        with open(output_file, "wb") as file:
            file.write(image_bytes)

        print(f"Image saved successfully: {output_file}")

    except requests.exceptions.HTTPError as error:
        print("Azure API error:", error)
        print(response.text)

    except requests.exceptions.RequestException as error:
        print("Connection error:", error)

    except (KeyError, IndexError, ValueError) as error:
        print("Image generation error:", error)


if __name__ == "__main__":
    prompt = input("Enter your image prompt: ").strip()

    if prompt:
        generate_image(prompt)
    else:
        print("Please enter a prompt.")
