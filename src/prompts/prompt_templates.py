"""Prompt templates used by the example RAG app.

These prompts are intentionally short and action-oriented, matching the style used
throughout the LangChain docs.
"""

RAG_AGENT_SYSTEM_PROMPT = (
    "You have access to a tool that retrieves context from a blog post. "
    "Use the tool to help answer user queries."
)

RAG_CHAIN_SYSTEM_PREFIX = (
    "You are a helpful assistant. Use the following context in your response:\n\n"
)
