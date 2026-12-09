"""Central settings, loaded from environment variables and an optional .env file.

Every other module imports get_settings() instead of reading os.environ directly,
so configuration lives in exactly one place and is validated at startup.
"""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed application settings. Field names map to env vars (case-insensitive)."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        extra="ignore",  # ignore LANGSMITH_* etc. that other libraries read themselves
    )

    openai_api_key: SecretStr | None = None
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Comma-separated list of website origins allowed to call the API from a browser.
    allowed_origins: str = "http://localhost:3000"
    max_question_chars: int = 500
    rate_limit_per_minute: int = 10

    contact_email: str = "harshainukollu3@gmail.com"
    knowledge_dir: Path = PROJECT_ROOT / "knowledge"
    index_dir: Path = PROJECT_ROOT / ".index"  # cached embeddings (git-ignored)

    @property
    def origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    def require_openai_key(self) -> str:
        """Return the API key, or fail with a clear message if it is missing."""
        if self.openai_api_key is None or not self.openai_api_key.get_secret_value():
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return self.openai_api_key.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    """Build the settings once and reuse them everywhere."""
    # Libraries such as LangSmith read os.environ directly, so export .env values too.
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings()
