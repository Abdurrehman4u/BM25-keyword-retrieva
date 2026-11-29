from app.config import settings
from app.rag import BM25Index


if __name__ == "__main__":
    index = BM25Index.load_or_build(settings.pdf_path, settings.index_path)
    print(f"Indexed {len(index.chunks)} chunks with BM25 from {settings.pdf_path.name}")
