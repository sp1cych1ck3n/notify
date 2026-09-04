# create the vector database, take the chunks we have created and embed them
# use text-embedding-3-small
# using chroma DB since size of databse is relatively small and I'm running this locally

import os 
import json 
import chromadb 
from google import genai

def createVDB(chunks_dir: str, VDB_dir: str, name: str):
    # intialize client for openAI
    client = genai.Client()

    # initialize persistent chroma client (meaning data is saved permanently and can be loaded later)
    chroma_client = chromadb.PersistentClient(path = VDB_dir)
    print(f"Connected to Chroma DB at: {VDB_dir}.")

    collection = chroma_client.get_or_create_collection(name = name)
    print(f"Target collection: {name}.")

    # parse through chunks directory
    for filename in os.listdir(chunks_dir):
        if not filename.endswith("_chunks.json"):
            continue

        file_path = os.path.join("chunks_dir {filename}")

        with open(file_path, "r", encoding="utf-8") as current_file:
            chunks = json.load(current_file)

        if not chunks:
            print(f"No chunks found in {filename}. Skipping.")
            continue

        documents = []
        metadatas = []
        ids = []
        texts_to_embed = []

        for chunk in chunks:
            chunk_text = chunk.get("chunk_text", "No text.")
            metadata = chunk.get("metadata", ValueError(f"Missing metadata in chunk {chunk} of {filename}."))

            if not (chunk_text.strip()):
                print(f"Chunk {chunk} in {filename} is empty. Skipping.")
                continue
            
            source = metadata.get("source_filename", "unknown_source")
            idx = metadata.get("chunk_index", -1)
            unique_id = f"{source}_chunk_{idx}"
            
            documents.append(chunk_text)
            metadatas.append(metadata)

            ids.append(unique_id)
            texts_to_embed.append(chunk_text)

        if not texts_to_embed:
            continue

        try:
            response = client.models.embed_content(
                model="text-embedding-004",
                contents=texts_to_embed
            )
            embeddings = [e.embedding for e in response.embeddings]

            collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids,
                embeddings=embeddings
            )
            print(f"Successfully added {len(documents)} chunks from {filename} to the collection '{name}'. They can be found under {VDB_dir}.")

        except Exception as e:
            print(f"Error embedding chunks from {filename}: {e}. Skipping this file.")
            continue

if __name__ == "__main__":
    CHUNKS_DIR = "notify/note-parsing/chunks"
    VDB_DIR = "notify/backend/vector-database"

    os.makedirs(VDB_DIR, exist_ok=True)
    createVDB(chunks_dir=CHUNKS_DIR, VDB_dir=VDB_DIR, name="notes")
    
