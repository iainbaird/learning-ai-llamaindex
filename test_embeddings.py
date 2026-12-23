# Tests the Hugging Face embedding model using a sample sentence.
# Converts the sentence into a 384-dimensional numerical vector.
# Demonstrates text embedding independently of document loading
# and chunking.

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

embedding = embed_model.get_text_embedding(
    "The Ford Focus is available for leasing."
)

print("Embedding dimensions:", len(embedding))
print("First 10 values:", embedding[:10])