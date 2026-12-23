# Tests reloading a previously saved vector index from storage.
# Uses the same embedding model to ensure compatibility
# between future query vectors and stored document vectors.
# Avoids repeating document loading, chunking and embedding.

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