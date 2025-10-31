import json
import os
import time
import logging
from pathlib import Path
from typing import List, Dict, Set

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("VectorUpdater")


class VectorIndexRefresher:
    """Обновляет Chroma-векторную базу знаний при изменении исходных файлов."""

    def __init__(self, kb_path: str = "./knowledge_base", db_path: str = "./chroma_db"):
        self.kb_path = Path(kb_path)
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)

        self.model_name = "sentence-transformers/all-mpnet-base-v2"
        self.embedding_dim = 768
        self.embedder = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", " "]
        )

        self.documents: List[Document] = []
        self.metadata_file = self.db_path / "file_meta.json"


    def load_documents(self) -> List[Document]:
        """Сканирует директорию и загружает все .txt документы."""
        log.info("Сканирование базы знаний...")
        docs = []

        for file in self.kb_path.rglob("*.txt"):
            try:
                content = file.read_text(encoding="utf-8").strip()
                if not content:
                    continue

                relative = file.relative_to(self.kb_path)
                category = relative.parts[0] if len(relative.parts) > 1 else "root"

                meta = {
                    "source": str(relative),
                    "category": category,
                    "filename": file.name,
                    "path": str(file),
                    "size": len(content),
                    "last_modified": file.stat().st_mtime,
                }
                docs.append(Document(page_content=content, metadata=meta))
            except Exception as e:
                log.warning(f"Ошибка чтения {file.name}: {e}")

        self.documents = docs
        log.info(f"Найдено документов: {len(docs)}")
        return docs


    def load_meta(self) -> Dict[str, Dict]:
        """Загружает сохранённую информацию о времени изменения файлов."""
        if self.metadata_file.exists():
            try:
                return json.loads(self.metadata_file.read_text(encoding="utf-8"))
            except Exception as e:
                log.warning(f"Ошибка чтения метаданных: {e}")
        return {}

    def save_meta(self, data: Dict[str, Dict]):
        """Сохраняет обновлённые метаданные о документах."""
        self.metadata_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def detect_updates(self) -> tuple[List[Document], Set[str]]:
        """Определяет, какие документы были изменены или новые."""
        prev_meta = self.load_meta()
        changed_docs, updated_sources = [], set()

        for doc in self.documents:
            src = doc.metadata["source"]
            mod_time = doc.metadata["last_modified"]

            if src not in prev_meta or prev_meta[src]["last_modified"] != mod_time:
                changed_docs.append(doc)
                updated_sources.add(src)

        if changed_docs:
            log.info(f"Изменено документов: {len(changed_docs)}")
        else:
            log.info("Нет изменений в документах.")

        return changed_docs, updated_sources


    def chunk_documents(self, docs: List[Document]) -> List[Document]:
        """Разбивает документы на чанки."""
        chunks = []
        for doc in docs:
            splits = self.splitter.split_documents([doc])
            for idx, chunk in enumerate(splits):
                if len(chunk.page_content.strip()) < 10:
                    continue
                chunk.metadata.update({
                    "chunk_id": f"{doc.metadata['filename']}_{idx}",
                    "chunk_index": idx,
                    "total_chunks": len(splits),
                })
                chunks.append(chunk)
        log.info(f"Разделено на чанков: {len(chunks)}")
        return chunks


    def refresh_index(self):
        """Обновляет ChromaDB индекс: удаляет устаревшие документы и добавляет новые чанки."""
        try:
            db = Chroma(persist_directory=str(self.db_path), embedding_function=self.embedder)
        except Exception:
            db = Chroma.from_documents([], embedding=self.embedder, persist_directory=str(self.db_path))

        self.load_documents()
        changed_docs, changed_sources = self.detect_updates()

        if not changed_docs:
            return db, 0

        new_chunks = self.chunk_documents(changed_docs)

        # Удаляем старые версии
        to_delete = []
        for src in changed_sources:
            try:
                old = db.get(where={"source": src})
                to_delete.extend(old["ids"])
            except Exception:
                pass

        if to_delete:
            db.delete(to_delete)
            log.info(f"Удалено старых чанков: {len(to_delete)}")

        # Добавляем новые версии
        if new_chunks:
            db.add_documents(new_chunks)
            log.info(f"Добавлено новых чанков: {len(new_chunks)}")

        # Сохраняем актуальные метаданные
        new_meta = {
            doc.metadata["source"]: {"last_modified": doc.metadata["last_modified"]}
            for doc in self.documents
        }
        self.save_meta(new_meta)

        return db, len(new_chunks)


    def demo_queries(self, db: Chroma):
        """Выполняет несколько тестовых поисков."""
        samples = [
            "Who commands the Void Core fleet?",
            "Describe the Lumen Order's role.",
            "What is known about Xarn Velgor?",
        ]

        for query in samples:
            log.info(f"\n Запрос: {query}")
            results = db.similarity_search(query, k=3)
            for i, res in enumerate(results, 1):
                snippet = res.page_content[:140].replace("\n", " ")
                log.info(f"  {i}. {res.metadata['source']} → {snippet}...")


    def log_stats(self, db: Chroma, elapsed: float, added: int):
        """Сохраняет статистику обновления."""
        try:
            total = db._collection.count()
        except Exception:
            total = len(db.get()["ids"])

        report = {
            "embedding_model": {
                "name": self.model_name,
                "repo": "https://huggingface.co/sentence-transformers/all-mpnet-base-v2",
                "vector_size": self.embedding_dim,
            },
            "knowledge_base": {
                "documents": len(self.documents),
                "added_chunks": added,
                "total_chunks": total,
                "source_path": str(self.kb_path),
            },
            "processing": {
                "duration_sec": round(elapsed, 2),
                "duration_min": round(elapsed / 60, 2),
                "speed_chunks_sec": round(added / elapsed, 2) if elapsed > 0 else 0,
            },
            "vector_store": {
                "engine": "ChromaDB",
                "path": str(self.db_path)
            }
        }

        Path("update_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        log.info("Обновление завершено:")
        log.info(f"Документов: {report['knowledge_base']['documents']}")
        log.info(f"Добавлено чанков: {report['knowledge_base']['added_chunks']}")
        log.info(f"Всего чанков в БД: {report['knowledge_base']['total_chunks']}")
        log.info(f"Время: {report['processing']['duration_min']} мин")
        log.info(f"Скорость: {report['processing']['speed_chunks_sec']} чанков/сек")
        return report



def main():
    log.info("Запуск обновления векторной базы знаний")
    start = time.time()

    updater = VectorIndexRefresher()
    db, added_chunks = updater.refresh_index()

    updater.demo_queries(db)

    duration = time.time() - start
    updater.log_stats(db, duration, added_chunks)


if __name__ == "__main__":
    main()
