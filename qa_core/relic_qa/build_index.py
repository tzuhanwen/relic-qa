from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from .ingest import load_relic_code


def build_index(relic_path: str, persist_dir: str = "relic_index"):
    print(f"Loading code from: {relic_path}")
    chunks = load_relic_code(relic_path)

    print(f"Total chunks: {len(chunks)}")

    embed = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )

    print("Building Chroma index...")
    db = Chroma.from_documents(chunks, embedding=embed, persist_directory=persist_dir)

    print(f"Index saved to: {persist_dir}")
    return db


if __name__ == "__main__":
    build_index("../relic/relic")
