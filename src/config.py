import os
from typing import Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()


class Neo4jConfig(BaseModel):
    uri: str = Field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    user: str = Field(default_factory=lambda: os.getenv("NEO4J_USER", "neo4j"))
    password: str = Field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", ""))


class PineconeConfig(BaseModel):
    api_key: str = Field(default_factory=lambda: os.getenv("PINECONE_API_KEY", ""))
    environment: str = Field(default_factory=lambda: os.getenv("PINECONE_ENVIRONMENT", ""))
    index_name: str = Field(default_factory=lambda: os.getenv("PINECONE_INDEX_NAME", "memory-agent-index"))


class OpenAIConfig(BaseModel):
    api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    embedding_model: str = Field(default="text-embedding-ada-002")


class MemoryAgentConfig(BaseModel):
    retention_days: int = Field(default_factory=lambda: int(os.getenv("MEMORY_RETENTION_DAYS", "30")))
    relevance_threshold: float = Field(default_factory=lambda: float(os.getenv("MEMORY_RELEVANCE_THRESHOLD", "0.7")))
    max_memories_per_user: int = Field(default_factory=lambda: int(os.getenv("MAX_MEMORIES_PER_USER", "1000")))
    
    # LLM Provider Configurations
    default_llm_provider: str = Field(default="openai")
    llm_providers: dict = Field(default_factory=lambda: {
        "openai": {
            "api_key": os.getenv("OPENAI_API_KEY", ""),
            "model": "gpt-4"
        },
        "anthropic": {
            "api_key": os.getenv("ANTHROPIC_API_KEY", ""),
            "model": "claude-3-opus-20240229"
        },
        "google": {
            "api_key": os.getenv("GOOGLE_API_KEY", ""),
            "model": "gemini-pro"
        }
    })


class Config(BaseModel):
    neo4j: Neo4jConfig = Field(default_factory=Neo4jConfig)
    pinecone: PineconeConfig = Field(default_factory=PineconeConfig)
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    memory_agent: MemoryAgentConfig = Field(default_factory=MemoryAgentConfig)


def get_config() -> Config:
    return Config()