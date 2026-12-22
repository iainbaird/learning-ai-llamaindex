from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Initialise the same embedding model
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# Load the existing storage components
storage_context = StorageContext.from_defaults(
    persist_dir="storage"
)

# Reconstruct the index from storage
index = load_index_from_storage(
    storage_context,
    embed_model=embed_model
)

print("Existing vector index loaded successfully.")