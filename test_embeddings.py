from llama_index.embeddings.huggingface import HuggingFaceEmbedding

embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

embedding = embed_model.get_text_embedding(
    "The Ford Focus is available for leasing."
)

print("Embedding dimensions:", len(embedding))
print("First 10 values:", embedding[:10])