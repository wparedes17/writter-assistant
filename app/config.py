from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    llm_model: str = "gpt-4o"
    llm_provider: str = "openai"  # "openai" or "anthropic"
    llm_temperature: float = 0.7
    llm_max_tokens: int | None = None
    max_audit_iterations: int = 3

    # API keys forwarded to LiteLLM via environment
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
