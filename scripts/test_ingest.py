from pathlib import Path
from app.config import settings
from app.retrieval.vector_store import ChromaVectorStore
from app.ingestion.indexer import Indexer

store = ChromaVectorStore()
indexer = Indexer(vector_store=store)

print("=== First sync ===")
result1 = indexer.sync(Path(settings.POLICIES_DIR))
print(result1)

print("=== Second sync (should be all unchanged) ===")
result2 = indexer.sync(Path(settings.POLICIES_DIR))
print(result2)
