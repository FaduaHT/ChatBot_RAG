from groq import Groq

from services.groq_config import get_active_api_key

_GROQ_CLIENT = None
_GROQ_CLIENT_KEY = None


def get_groq_client() -> Groq:
    """Crea (o recrea, si la clave activa cambió) el cliente de Groq."""
    global _GROQ_CLIENT, _GROQ_CLIENT_KEY
    api_key = get_active_api_key()
    if not api_key:
        raise RuntimeError("Falta GROQ_API_KEY en el entorno")
    if _GROQ_CLIENT is None or _GROQ_CLIENT_KEY != api_key:
        _GROQ_CLIENT = Groq(api_key=api_key)
        _GROQ_CLIENT_KEY = api_key
    return _GROQ_CLIENT


def chat_complete(
    messages,
    model: str = "openai/gpt-oss-20b",
    temperature: float = 0.2,
    max_tokens: int = 512,
) -> str:
    client = get_groq_client()
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()
