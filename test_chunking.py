from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

documents = SimpleDirectoryReader("data").load_data()

splitter = SentenceSplitter(
    chunk_size=64,
    chunk_overlap=10
)

nodes = splitter.get_nodes_from_documents(documents)

print("Number of documents:", len(documents))
print("Number of nodes:", len(nodes))

for i, node in enumerate(nodes):
    print("\nNode:", i + 1)
    print("Source:", node.metadata["file_name"])
    print("Content:", node.text)