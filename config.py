from dataclasses import dataclass


@dataclass
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    model: str = "llava:13b"


@dataclass
class BedrockConfig:
    """Placeholder for Phase 1 → Bedrock migration. Fill in when ready."""

    region: str = "us-east-1"
    model_id: str = "anthropic.claude-sonnet-4-20250514-v1:0"


# The active provider — swap this one line to change backends
PROVIDER = "ollama"

OLLAMA = OllamaConfig()
BEDROCK = BedrockConfig()
