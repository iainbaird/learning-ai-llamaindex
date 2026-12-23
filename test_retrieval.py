# Reloads the previously stored vector index.
# Converts a user question into an embedding and compares
# it against the stored document embeddings.
# Retrieves the three most similar nodes and their scores.
# Demonstrates semantic retrieval without using an LLM.

from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Initialise embedding model
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# Load existing index
storage_context = StorageContext.from_defaults(
    persist_dir="storage"
)

index = load_index_from_storage(
    storage_context,
    embed_model=embed_model
)

# Create retriever
retriever = index.as_retriever(
    similarity_top_k=3
)

# Retrieve relevant nodes
query = "How much does early termination cost and how much notice must I provide?"

results = retriever.retrieve(query)

print("Query:", query)

for i, result in enumerate(results):
    print("\nResult:", i + 1)
    print("Similarity score:", result.score)
    print("Source:", result.node.metadata["file_name"])
    print("Content:", result.node.text)