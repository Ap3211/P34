from config import HF_API_KEY
import requests
from PIL import Image
import io
import os
from colorama import init, Fore, Style
import json

init(autoreset=True)

def query_hf_api(api_url, payload=None, files=None, method="post"):
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    try:
        if method.lower() == "post":
            response = requests.post(api_url, headers=headers, json=payload, files=files)
        else:
            response = requests.get(api_url, headers=headers, params=payload)
        if response.status_code != 200:
            raise Exception(f"Status {response.status_code}: {response.text}")
        return response.content
    except Exception as e:
        print(f"{Fore.RED}Error while calling API: {e}")
        raise

def expand_prompt(prompt, model="gpt2", max_new_tokens=50):
    print(f"{Fore.CYAN}🧠 Expanding prompt using GPT-2...")
    api_url = f"https://api-inference.huggingface.co/models/{model}"
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": max_new_tokens}}
    response_bytes = query_hf_api(api_url, payload=payload)
    result = json.loads(response_bytes.decode("utf-8"))
    if isinstance(result, dict) and "error" in result:
        raise Exception(result["error"])
    return result[0].get("generated_text", "")

def generate_image_from_text(prompt, model="runwayml/stable-diffusion-v1-5"):
    print(f"{Fore.MAGENTA}🎨 Generating image using Stable Diffusion...")
    api_url = f"https://api-inference.huggingface.co/models/{model}"
    payload = {"inputs": prompt}
    image_bytes = query_hf_api(api_url, payload=payload)
    image = Image.open(io.BytesIO(image_bytes))
    return image

def caption_generated_image(image, model="nlpconnect/vit-gpt2-image-captioning"):
    print(f"{Fore.YELLOW}📝 Captioning image using ViT-GPT2...")
    api_url = f"https://api-inference.huggingface.co/models/{model}"
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG")
    buffered.seek(0)
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    response = requests.post(api_url, headers=headers, data=buffered.read())
    result = response.json()
    if isinstance(result, dict) and "error" in result:
        return f"[Error] {result['error']}"
    return result[0].get("generated_text", "No caption generated.")

def truncate_text(text, word_limit):
    words = text.strip().split()
    return " ".join(words[:word_limit])

def print_menu():
    print(f"""{Style.BRIGHT}
{Fore.GREEN}================= Text-to-Image Conversion =================
Choose output format:
1. Caption (5 words)
2. Description (30 words)
3. Summary (50 words)
4. Exit
==============================================================
""")

def main():
    user_prompt = input(f"{Fore.BLUE}Enter a short prompt to generate an image:{Style.RESET_ALL} ")
    try:
        expanded_text = expand_prompt(user_prompt)
        print(f"{Fore.CYAN}🧠 Expanded Text: {Style.BRIGHT}{expanded_text}\n")
        image = generate_image_from_text(expanded_text)
        image_path = "generated_image.jpg"
        image.save(image_path)
        print(f"{Fore.MAGENTA}🎨 Image saved as {image_path}")
    except Exception as e:
        print(f"{Fore.RED}Failed during text or image generation: {e}")
        return

    try:
        caption = caption_generated_image(image)
        print(f"{Fore.YELLOW}📝 Basic Caption: {Style.BRIGHT}{caption}\n")
    except Exception as e:
        print(f"{Fore.RED}Failed to caption image: {e}")
        return

    while True:
        print_menu()
        choice = input(f"{Fore.CYAN}Enter your choice (1-4): {Style.RESET_ALL}")
        if choice == "1":
            print(f"{Fore.GREEN}Caption (5 words): {Style.BRIGHT}{truncate_text(caption, 5)}\n")
        elif choice == "2":
            try:
                prompt = f"Expand this caption into a 30-word description: {caption}"
                description = expand_prompt(prompt, max_new_tokens=40)
                print(f"{Fore.GREEN}Description (30 words): {Style.BRIGHT}{truncate_text(description, 30)}\n")
            except Exception as e:
                print(f"{Fore.RED}Failed to generate description: {e}")
        elif choice == "3":
            try:
                prompt = f"Summarize the image described by this caption in 50 words: {caption}"
                summary = expand_prompt(prompt, max_new_tokens=60)
                print(f"{Fore.GREEN}Summary (50 words): {Style.BRIGHT}{truncate_text(summary, 50)}\n")
            except Exception as e:
                print(f"{Fore.RED}Failed to generate summary: {e}")
        elif choice == "4":
            print(f"{Fore.GREEN}👋 Goodbye!")
            break
        else:
            print(f"{Fore.RED}Invalid choice. Please enter a number between 1 and 4.")

if __name__ == "__main__":
    main()
