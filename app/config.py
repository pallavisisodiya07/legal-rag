from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Every field can be overridden by an environment
    variable of the same name (case-insensitive), or via a .env file."""
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Which generator to use for answers.
    #   offline  -> extractive answer, no API key needed (default; used in tests)
    #   anthropic-> call the Anthropic Messages API (requires ANTHROPIC_API_KEY)
    #   openai   -> call the OpenAI Chat API (requires OPENAI_API_KEY)
    llm_provider: str = "offline"

    # Which embedder to use for retrieval.
    #   tfidf                 -> offline, no downloads (default)
    #   sentence-transformers -> local neural embeddings (downloads a model)
    #   openai                -> OpenAI embedding API
    embedding_provider: str = "tfidf"

    # When using an API LLM, set MODEL to a current model string from the
    # provider's docs (e.g. https://docs.claude.com). Left blank by default.
    model: str = ""
    embedding_model: str = "all-MiniLM-L6-v2"

    anthropic_api_key: str = ""
    openai_api_key: str = ""

    # Retrieval / safety knobs.
    top_k: int = 4
    abstain_threshold: float = 0.06   # below this top similarity -> abstain
    chunk_size: int = 800
    chunk_overlap: int = 150


settings = Settings()
