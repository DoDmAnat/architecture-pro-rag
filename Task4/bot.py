import logging
import os
from dataclasses import dataclass
from typing import List

from aiogram import Bot, Dispatcher
from aiogram.enums import ParseMode
from aiogram.filters import CommandStart
from aiogram.types import Message

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_aiogram_bot")


@dataclass
class RAGConfig:
    vector_db_path: str = "chroma_db"
    embedding_model: str = "all-mpnet-base-v2"
    temperature: float = 0.7
    max_results: int = 5


class RAGEngine:
    """RAG-пайплайн: поиск + генерация ответа."""

    def __init__(self, cfg: RAGConfig):
        self.cfg = cfg
        self.embeddings = HuggingFaceEmbeddings(
            model_name=cfg.embedding_model,
            model_kwargs={'device': 'cpu'}
        )

        if not os.path.exists(cfg.vector_db_path):
            raise FileNotFoundError(
                f"Vector DB not found at {cfg.vector_db_path}. "
            )

        self.vector_db = Chroma(
            persist_directory=cfg.vector_db_path,
            embedding_function=self.embeddings
        )
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("Missing OPENROUTER_API_KEY")
        self.llm = ChatOpenAI(
            model="openai/gpt-3.5-turbo",
            temperature=cfg.temperature,
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1"
        )
        self.prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=(
                'Ответь на вопрос {question} пользователя строго на основе {context}. '
                'Если имена и события в вопросе не сходятся с контекстом или вопрос не связан с ним, отвечай "Я не знаю" '
            )
        )

        logger.info("RAG engine initialized")

    def _find_documents(self, query: str) -> List[Document]:
        """Поиск релевантных текстов в базе знаний."""
        try:
            docs = self.vector_db.similarity_search(query, k=self.cfg.max_results)
            return docs
        except Exception as e:
            logger.error(f"Search error: {e}")
            return []

    def _compose_context(self, docs: List[Document]) -> str:
        """Собирает текст контекста для промпта."""
        if not docs:
            return "No relevant data found."
        parts = []
        for i, doc in enumerate(docs, 1):
            src = doc.metadata.get("source", "unknown")
            snippet = doc.page_content.strip()
            parts.append(f"[{i}] {src}\n{snippet}\n")
        return "\n".join(parts)

    def ask(self, question: str) -> str:
        docs = self._find_documents(question)
        context = self._compose_context(docs)

        chain = (
            {"context": lambda x: x["context"], "question": lambda x: x["question"]}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

        answer = chain.invoke({"context": context, "question": question})
        return answer


async def handle_start(message: Message):
    await message.answer(
        "Привет! Я бот, который поможет разобраться во вселенной Звездных войн",
        parse_mode=ParseMode.MARKDOWN
    )

async def handle_question(message: Message, rag: RAGEngine):
    question = message.text.strip()
    logger.info(f"User asked: {question}")

    try:
        response = rag.ask(question)
        await message.answer(response)
    except Exception as e:
        logger.error(f"Error answering: {e}")
        await message.answer("⚠️ Something went wrong while processing your question.")


async def main():
    """Точка входа в бота."""
    from dotenv import load_dotenv
    load_dotenv()

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise ValueError("TELEGRAM_BOT_TOKEN not set")
    bot = Bot(token=token)
    dp = Dispatcher()

    rag_engine = RAGEngine(RAGConfig())

    dp.message.register(handle_start, CommandStart())
    async def wrapped_handle_question(message: Message):
        await handle_question(message, rag_engine)

    dp.message.register(wrapped_handle_question)
    logger.info("🤖 Bot is up and running...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    import asyncio
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logger.error("Bot topped!")
