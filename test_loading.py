from llama_index.core import SimpleDirectoryReader

documents = SimpleDirectoryReader("data").load_data()

print("Number of documents:", len(documents))

for document in documents:
    print("\nFilename:", document.metadata["file_name"])
    print("Content:", document.text)