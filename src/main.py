from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv

from src.chains.simple_chain import (
    DEFAULT_BLOG_URL,
    build_chat_model,
    build_pinecone_vector_store_from_env,
    build_rag_agent,
    build_rag_chain_agent,
    enable_langsmith_from_env,
    index_documents,
    load_blog_documents,
    pretty_print_stream,
    split_documents,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LangChain RAG quick scaffold (Pinecone + OpenAI)")

    parser.add_argument(
        "--mode",
        choices=["agent", "chain"],
        default="agent",
        help="RAG implementation: agent (tool-calling) or chain (single-pass middleware).",
    )
    parser.add_argument(
        "--query",
        default="What is task decomposition?",
        help="User question to ask the RAG app.",
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_BLOG_URL,
        help="Web page to index (defaults to the tutorial blog post).",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Skip indexing step (assumes the Pinecone index already has data).",
    )
    parser.add_argument(
        "--chat-model",
        default=os.getenv("CHAT_MODEL", "gpt-4.1"),
        help="Chat model name (OpenAI).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0,
        help="Model temperature.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    enable_langsmith_from_env()

    args = parse_args()

    vector_store = build_pinecone_vector_store_from_env()

    if not args.skip_index:
        docs = load_blog_documents(args.url)
        splits = split_documents(docs)
        index_documents(vector_store, splits)

    model = build_chat_model(model=args.chat_model, temperature=args.temperature)

    if args.mode == "agent":
        app = build_rag_agent(model, vector_store)
    else:
        app = build_rag_chain_agent(model, vector_store)

    pretty_print_stream(app, args.query)


if __name__ == "__main__":
    main()
