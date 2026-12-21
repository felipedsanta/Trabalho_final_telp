"""Fábrica de modelos Google Gemini (LLM e Embeddings) e tratamento de erros."""

from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings


def criar_chat_model(
    api_key: str,
    model_name: str,
    temperature: float = 0.0,
) -> ChatGoogleGenerativeAI:
    """Instancia um modelo de chat do Google Gemini via LangChain."""
    chave = api_key.strip()
    if not chave:
        raise ValueError("Informe uma GOOGLE_API_KEY válida na barra lateral ou no arquivo .env.")
    return ChatGoogleGenerativeAI(
        model=model_name.strip(),
        google_api_key=chave,
        temperature=temperature,
    )


def criar_embeddings(
    api_key: str,
    model_name: str,
) -> GoogleGenerativeAIEmbeddings:
    """Instancia o gerador de embeddings do Google Gemini via LangChain."""
    chave = api_key.strip()
    if not chave:
        raise ValueError("Informe uma GOOGLE_API_KEY válida na barra lateral ou no arquivo .env.")
    modelo = model_name.strip()
    if not modelo.startswith("models/"):
        modelo = f"models/{modelo}"
    return GoogleGenerativeAIEmbeddings(
        model=modelo,
        google_api_key=chave,
    )


def listar_modelos_disponiveis(api_key: str) -> dict[str, list[str]]:
    """Lista os modelos Gemini disponíveis na chave informada (chat e embedding)."""
    chave = api_key.strip()
    if not chave:
        raise ValueError("Informe a GOOGLE_API_KEY antes de consultar os modelos disponíveis.")

    from google import genai

    client = genai.Client(api_key=chave)
    chat_models: list[str] = []
    embedding_models: list[str] = []

    for model in client.models.list():
        nome_bruto = getattr(model, "name", "") or ""
        nome = nome_bruto.removeprefix("models/")
        metodos = [
            str(m).lower() for m in (getattr(model, "supported_actions", None) or getattr(model, "supported_generation_methods", None) or [])
        ]
        if "embed" in nome.lower() or any("embed" in m for m in metodos):
            embedding_models.append(nome)
        elif "gemini" in nome.lower():
            chat_models.append(nome)

    return {
        "chat": sorted(set(chat_models)),
        "embedding": sorted(set(embedding_models)),
    }


def formatar_erro_api(exc: Exception) -> str:
    """Traduz erros comuns da Gemini API em mensagens claras em português."""
    msg = str(exc)
    lower = msg.lower()

    if "api_key" in lower or "api key" in lower or "permission_denied" in lower or "unauthenticated" in lower:
        return (
            "Chave da API inválida ou sem permissão. Verifique sua GOOGLE_API_KEY no Google AI Studio "
            "e tente novamente."
        )
    if "429" in lower or "resource_exhausted" in lower or "quota" in lower or "rate limit" in lower:
        return (
            "Limite de cota/requisições (429) atingido na Gemini API. Aguarde alguns segundos, "
            "reduza o número de chamadas ou troque para um modelo mais leve (ex.: flash-lite)."
        )
    if "404" in lower or "not_found" in lower or "is not found" in lower:
        return (
            "O modelo selecionado não está disponível para esta chave ou foi descontinuado (404). "
            "Use o botão 'Listar modelos da minha chave' na barra lateral para escolher um modelo ativo."
        )
    if "connect" in lower or "timeout" in lower or "network" in lower:
        return "Falha de conexão com a Gemini API. Verifique sua internet e tente novamente."
    return f"Erro ao chamar a API: {msg}"
