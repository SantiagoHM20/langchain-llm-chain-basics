from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Optional

import bs4
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

from src.prompts.prompt_templates import RAG_AGENT_SYSTEM_PROMPT, RAG_CHAIN_SYSTEM_PREFIX


DEFAULT_BLOG_URL = "https://lilianweng.github.io/posts/2023-06-23-agent/"
DEFAULT_INDEX_NAME = "langchain-test-index"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_CHAT_MODEL = "gpt-4.1"


@dataclass(frozen=True)
class PineconeSettings:
    api_key: str
    index_name: str = DEFAULT_INDEX_NAME
    cloud: str = "aws"
    region: str = "us-east-1"
    dimension: Optional[int] = None
    metric: str = "cosine"


def get_required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Missing environment variable: {name}. "
            "Set it in your shell or copy .env.example to .env."
        )
    return value


def init_pinecone(settings: PineconeSettings) -> Pinecone:
    return Pinecone(api_key=settings.api_key)


def get_or_create_index(pc: Pinecone, settings: PineconeSettings, *, dimension: int):
    if not pc.has_index(settings.index_name):
        pc.create_index(
            name=settings.index_name,
            dimension=dimension,
            metric=settings.metric,
            spec=ServerlessSpec(cloud=settings.cloud, region=settings.region),
        )
    return pc.Index(settings.index_name)


def build_embeddings(model: str = DEFAULT_EMBEDDING_MODEL) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=model)


def build_vector_store(index, embeddings: OpenAIEmbeddings) -> PineconeVectorStore:
    return PineconeVectorStore(index=index, embedding=embeddings)


def load_blog_documents(url: str = DEFAULT_BLOG_URL) -> list[Document]:
    bs4_strainer = bs4.SoupStrainer(class_=("post-title", "post-header", "post-content"))
    loader = WebBaseLoader(
        web_paths=(url,),
        bs_kwargs={"parse_only": bs4_strainer},
    )
    return loader.load()


def split_documents(
    docs: list[Document],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    add_start_index: bool = True,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=add_start_index,
    )
    return splitter.split_documents(docs)


def index_documents(vector_store: PineconeVectorStore, documents: Iterable[Document]):
    return vector_store.add_documents(documents=list(documents))


def build_retrieve_context_tool(vector_store: PineconeVectorStore):
    @tool(response_format="content_and_artifact")
    def retrieve_context(query: str):
        """Retrieve information to help answer a query."""
        retrieved_docs = vector_store.similarity_search(query, k=2)
        serialized = "\n\n".join(
            f"Source: {doc.metadata}\nContent: {doc.page_content}" for doc in retrieved_docs
        )
        return serialized, retrieved_docs

    return retrieve_context


def build_chat_model(model: str = DEFAULT_CHAT_MODEL, temperature: float = 0):
    return init_chat_model(model, temperature=temperature)


def build_rag_agent(model, vector_store: PineconeVectorStore, system_prompt: str = RAG_AGENT_SYSTEM_PROMPT):
    retrieve_context = build_retrieve_context_tool(vector_store)
    tools = [retrieve_context]
    return create_agent(model, tools, system_prompt=system_prompt)


def build_rag_chain_agent(model, vector_store: PineconeVectorStore):
    @dynamic_prompt
    def prompt_with_context(request: ModelRequest) -> str:
        last_query = request.state["messages"][-1].text
        retrieved_docs = vector_store.similarity_search(last_query)
        docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)
        return f"{RAG_CHAIN_SYSTEM_PREFIX}{docs_content}"

    return create_agent(model, tools=[], middleware=[prompt_with_context])


def build_pinecone_vector_store_from_env() -> PineconeVectorStore:
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY. Set it in your shell or in a .env file."
        )


    settings = PineconeSettings(
        api_key=get_required_env("PINECONE_API_KEY"),
        index_name=os.getenv("PINECONE_INDEX_NAME", DEFAULT_INDEX_NAME),
        cloud=os.getenv("PINECONE_CLOUD", "aws"),
        region=os.getenv("PINECONE_REGION", "us-east-1"),
        dimension=(int(os.getenv("PINECONE_DIMENSION")) if os.getenv("PINECONE_DIMENSION") else None),
        metric=os.getenv("PINECONE_METRIC", "cosine"),
    )

    embedding_model = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    embeddings = build_embeddings(embedding_model)

    dimension = settings.dimension
    if dimension is None:
        dimension = len(embeddings.embed_query("hello world"))

    pc = init_pinecone(settings)
    index = get_or_create_index(pc, settings, dimension=dimension)
    return build_vector_store(index, embeddings)


def enable_langsmith_from_env():
    """Optional tracing, matches the docs approach via env vars."""
    if os.getenv("LANGSMITH_API_KEY"):
        os.environ.setdefault("LANGSMITH_TRACING", "true")


def pretty_print_stream(agent, query: str):
    for event in agent.stream(
        {"messages": [{"role": "user", "content": query}]},
        stream_mode="values",
    ):
        event["messages"][-1].pretty_print()
