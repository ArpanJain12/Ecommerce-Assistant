import os
import requests
from dotenv import load_dotenv
from typing import List, Dict, Optional

import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from pinecone import Pinecone

device = "cuda" if torch.cuda.is_available() else "cpu"


# Load environment variables
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not PINECONE_API_KEY or not OPENROUTER_API_KEY:
    raise ValueError("Missing API keys. Check your .env file.")


# Configuration
INDEX_NAME = "multimodal"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 0.30))
DEBUG_RETRIEVAL = True

print("Pinecone key loaded:", bool(PINECONE_API_KEY))
print("OpenRouter key loaded:", bool(OPENROUTER_API_KEY))


# Pinecone Initialization

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)


# Load CLIP

clip_model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32"
).to(DEVICE)

clip_processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)


# OpenRouter LLM Call

def generate_with_openrouter(messages: List[Dict]) -> str:
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "Multimodal Product Assistant"
    }

    payload = {
        "model": "meta-llama/llama-3.1-70b-instruct",
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 300
    }

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=20
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    except Exception as e:
        print("OpenRouter error:", e)
        return "Sorry, I couldn't generate a response."


# Embedding Functions

def embed_text(text: str) -> List[float]:
    inputs = clip_processor(
        text=[text],
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        text_outputs = clip_model.get_text_features(**inputs)
        
        # Handle different return types
        if isinstance(text_outputs, torch.Tensor):
            text_features = text_outputs
        elif hasattr(text_outputs, 'text_embeds'):
            text_features = text_outputs.text_embeds
        elif hasattr(text_outputs, 'pooler_output'):
            # Fallback, though get_text_features usually returns text_embeds if object
            text_features = text_outputs.pooler_output
        else:
            text_features = text_outputs[0]

    # Normalize
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    return text_features[0].cpu().tolist()


def embed_image(image_path: str) -> List[float]:
    image = Image.open(image_path).convert("RGB")

    inputs = clip_processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        img_outputs = clip_model.get_image_features(**inputs)
        
        # Handle different return types
        if isinstance(img_outputs, torch.Tensor):
            image_features = img_outputs
        elif hasattr(img_outputs, 'image_embeds'):
            image_features = img_outputs.image_embeds
        elif hasattr(img_outputs, 'pooler_output'):
            image_features = img_outputs.pooler_output
        else:
            image_features = img_outputs[0]

    # Normalize
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    return image_features[0].cpu().tolist()



# Main Retrieval + Generation
def query_vector_db(
    text: Optional[str] = None,
    image: Optional[str] = None,
    history: List[Dict] = None
) -> Dict:

    if not text and not image:
        return {
            "answer": "Please provide text or image input.",
            "retrieved_items": []
        }

    # Determine which modalities to search and compute corresponding query vectors
    search_types = []
    query_vecs = {}
    query_text = text or ("What is this product?" if image else "")

    if text and not image:
        search_types = ["text"]
        query_vecs["text"] = embed_text(text)
    elif image and not text:
        search_types = ["image"]
        query_vecs["image"] = embed_image(image)
    else:
        # Both provided: compute both embeddings and search both separately
        search_types = ["text", "image"]
        query_vecs["text"] = embed_text(text)
        query_vecs["image"] = embed_image(image)

    retrieved_info = ""
    retrieved_items = []
    seen_ids = set()

    # Search each requested modality independently, filter by score, and dedupe
    for qtype in search_types:
        vec = query_vecs[qtype]
        results = index.query(
            vector=vec,
            top_k=5,
            include_metadata=True,
            filter={"type": {"$eq": qtype}}
        )

        for match in results.get("matches", []):
            # Similarity score debugging
            try:
                print(
                    "Score:",
                    round(match["score"], 4),
                    "Product:",
                    match.get("metadata", {}).get("name")
                )
            except Exception:
                # fallback if score missing
                print("Score: N/A Product:", match.get("metadata", {}).get("name"))

            # Threshold filtering
            if match.get("score", 0) < SIMILARITY_THRESHOLD:
                continue

            md = match.get("metadata", {})
            product_id = match["id"].split("_")[0]

            # Prevent duplicate products returned across modalities
            if product_id in seen_ids:
                continue
            seen_ids.add(product_id)

            retrieved_info += (
                f"- Name: {md.get('name')}, "
                f"Category: {md.get('category')}, "
                f"Price: {md.get('price')}\n"
            )

            retrieved_items.append({
                "product_id": product_id,
                "title": md.get("name"),
                "category": md.get("category"),
                "price": md.get("price"),
                "description": f"{md.get('category')} – ${md.get('price')}",
                "type": qtype,
                "score": match.get("score", 0)
            })

    system_prompt = f"""You are a helpful e-commerce assistant.

Product information:
{retrieved_info}

Answer clearly and concisely. If the user asks about previous products, use the conversation history."""

    # Construct messages list
    messages = [{"role": "system", "content": system_prompt}]
    
    # Add history if provided
    if history:
        # Filter valid roles and content
        valid_roles = ["user", "assistant"]
        for msg in history:
            if msg.get("role") in valid_roles and msg.get("content"):
                messages.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
    
    # Add current user query
    messages.append({"role": "user", "content": query_text})

    answer = generate_with_openrouter(messages)

    return {
        "answer": answer,
        "retrieved_items": retrieved_items
    }


# Test
if __name__ == "__main__":
    res = query_vector_db(text="What is the price of samsung galaxy s24?")
    print(res["answer"])
