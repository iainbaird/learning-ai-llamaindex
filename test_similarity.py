# Tests semantic similarity between three sample sentences.
# Converts each sentence into an embedding and calculates
# cosine similarity to compare their semantic meaning.
# Demonstrates the principle behind vector-based retrieval.

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

sentence_a = "The Ford Focus is available for leasing."
sentence_b = "Customers can lease a Ford Focus."
sentence_c = "The weather in Edinburgh is cold."

embedding_a = embed_model.get_text_embedding(sentence_a)
embedding_b = embed_model.get_text_embedding(sentence_b)
embedding_c = embed_model.get_text_embedding(sentence_c)

print("Similarity A-B:", embed_model.similarity(
    embedding_a, embedding_b
))

print("Similarity A-C:", embed_model.similarity(
    embedding_a, embedding_c
))