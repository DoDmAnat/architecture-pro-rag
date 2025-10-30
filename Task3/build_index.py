#!/usr/bin/env python3
import json
import time
from pathlib import Path
from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document


class VectorIndexCreator:
    """Создаёт векторное представление корпоративной базы знаний."""

    def __init__(self, source_dir: str = "../Task2/knowledge_base", db_dir: str = "./chroma_db"):
        self.source_dir = Path(source_dir)
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)

        self.model_name = "sentence-transformers/all-mpnet-base-v2"
        self.embedding_dim = 768
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1800,
            chunk_overlap=250,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", " "]
        )

        self.documents: List[Document] = []
        self.chunks: List[Document] = []

    # --------------------------- ЭТАП 1: загрузка ---------------------------

    def collect_source_files(self) -> List[Document]:
        """Загружает документы из каталога knowledge_base и формирует список объектов Document."""
        files = list(self.source_dir.rglob("*.txt"))
        for path in files:
            try:
                text = path.read_text(encoding="utf-8").strip()
                if not text:
                    continue

                meta = {
                    "file_name": path.name,
                    "source": str(path.relative_to(self.source_dir)),
                    "file_size": len(text),
                    "category": path.parent.name if path.parent != self.source_dir else "root",
                }

                self.documents.append(Document(page_content=text, metadata=meta))
            except Exception as err:
                print(f"⚠️ Ошибка при чтении {path.name}: {err}")

        print(f"📄 Загружено документов: {len(self.documents)}")
        return self.documents

    # --------------------------- ЭТАП 2: нарезка ---------------------------

    def split_into_chunks(self) -> List[Document]:
        """Разбивает документы на осмысленные сегменты (чанки)."""
        for doc in self.documents:
            fragments = self.splitter.split_documents([doc])
            for idx, frag in enumerate(fragments):
                if len(frag.page_content.strip()) < 100:
                    continue
                frag.metadata.update({
                    "chunk_index": idx,
                    "chunk_id": f"{doc.metadata['file_name']}_chunk_{idx}",
                    "total_chunks": len(fragments),
                })
                self.chunks.append(frag)
        print(f"🧩 Получено чанков: {len(self.chunks)}")
        return self.chunks

    # --------------------------- ЭТАП 3: индекс ---------------------------

    def build_index(self) -> Chroma:
        """Создаёт ChromaDB индекс на основе полученных чанков."""
        print(f"⚙️ Построение индекса в {self.db_dir}")
        db = Chroma.from_documents(
            documents=self.chunks,
            embedding=self.embeddings,
            persist_directory=str(self.db_dir)
        )
        print("✅ Индекс успешно создан и сохранён")
        return db

    # --------------------------- ЭТАП 4: проверка ---------------------------

    def test_queries(self, db: Chroma, queries: List[str] = None):
        """Выполняет тестовые запросы для проверки качества поиска."""
        test_set = queries or [
            "Who commands the Void Core fleet?",
            "Describe the Lumen Order's role.",
            "What is known about Xarn Velgor?",
        ]

        for q in test_set:
            print(f"\n🔍 Query: {q}")
            results = db.similarity_search(q, k=3)
            for rank, res in enumerate(results, 1):
                print(f"  {rank}. {res.metadata['source']}")
                print(f"     {res.page_content[:160]}...\n")

    # --------------------------- ЭТАП 5: отчёт ---------------------------

    def save_report(self, duration: float) -> Dict:
        """Сохраняет метрики построения индекса."""
        stats = {
            "embedding_model": {
                "name": self.model_name,
                "repo": "https://huggingface.co/sentence-transformers/all-mpnet-base-v2",
                "vector_size": self.embedding_dim,
            },
            "knowledge_base": {
                "documents": len(self.documents),
                "chunks": len(self.chunks),
                "source": str(self.source_dir)
            },
            "processing": {
                "duration_sec": round(duration, 2),
                "duration_min": round(duration / 60, 2),
                "chunks_per_sec": round(len(self.chunks) / duration, 2)
            },
            "vectorstore": {
                "engine": "ChromaDB",
                "path": str(self.db_dir)
            }
        }

        Path("indexing_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        return stats



def main():
    print("🚀 Запуск процесса индексирования\n")
    start = time.time()

    indexer = VectorIndexCreator()
    indexer.collect_source_files()
    indexer.split_into_chunks()

    db = indexer.build_index()
    indexer.test_queries(db)

    elapsed = time.time() - start
    report = indexer.save_report(elapsed)

    print(f"📊 Модель: {report['embedding_model']['name']}")
    print(f"📚 Документов: {report['knowledge_base']['documents']}")
    print(f"🧩 Чанков: {report['knowledge_base']['chunks']}")
    print(f"⏱️ Время: {report['processing']['duration_min']} мин")
    print(f"⚡ Скорость: {report['processing']['chunks_per_sec']} чанков/сек")

    # 📊 Модель: sentence-transformers/all-mpnet-base-v2
    # 📚 Документов: 31
    # 🧩 Чанков: 3028
    # ⏱️ Время: 3.29 мин
    # ⚡ Скорость: 15.36 чанков/сек

if __name__ == "__main__":
    main()
