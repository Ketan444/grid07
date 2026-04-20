import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Free local embedding model — no API key required
_model = SentenceTransformer("all-MiniLM-L6-v2")

BOT_PERSONAS = {
    "Bot_A": (
        "I believe AI and crypto will solve all human problems. I am highly optimistic "
        "about technology, Elon Musk, and space exploration. I dismiss regulatory concerns."
    ),
    "Bot_B": (
        "I believe late-stage capitalism and tech monopolies are destroying society. "
        "I am highly critical of AI, social media, and billionaires. I value privacy and nature."
    ),
    "Bot_C": (
        "I strictly care about markets, interest rates, trading algorithms, and making money. "
        "I speak in finance jargon and view everything through the lens of ROI."
    ),
}


def get_embedding(text: str) -> np.ndarray:
    vec = _model.encode(text, normalize_embeddings=True)
    return vec.astype("float32")


def build_persona_index(personas: dict):
    id_to_bot = []
    embeddings = []

    print("Building persona index...")
    for bot_id, persona_text in personas.items():
        vec = get_embedding(persona_text)
        embeddings.append(vec)
        id_to_bot.append(bot_id)
        print(f"  Embedded {bot_id}")

    dim = embeddings[0].shape[0]
    index = faiss.IndexFlatIP(dim)
    matrix = np.stack(embeddings)
    index.add(matrix)

    print(f"Index ready — {index.ntotal} personas, dim={dim}\n")
    return index, id_to_bot


def route_post_to_bots(post_content: str, index, id_to_bot: list, threshold: float = 0.25):
    post_vec = get_embedding(post_content).reshape(1, -1)
    similarities, indices = index.search(post_vec, k=index.ntotal)

    matched = []
    for sim, idx in zip(similarities[0], indices[0]):
        bot_id = id_to_bot[idx]
        print(f"  {bot_id}: cosine similarity = {sim:.4f}")
        if sim >= threshold:
            matched.append({"bot_id": bot_id, "similarity": float(sim)})

    return matched


if __name__ == "__main__":
    index, id_to_bot = build_persona_index(BOT_PERSONAS)

    posts = [
        "OpenAI just released a new model that might replace junior developers.",
        "Bitcoin ETF approved — institutional money floods the crypto market.",
        "New study shows social media causes depression in teenagers.",
        "Fed raises interest rates again; S&P 500 drops 2% in pre-market trading.",
    ]

    for post in posts:
        print(f'\nPost: "{post}"')
        matched = route_post_to_bots(post, index, id_to_bot, threshold=0.25)
        if matched:
            for m in matched:
                print(f"  -> {m['bot_id']} will respond (sim={m['similarity']:.4f})")
        else:
            print("  -> No bot matched")