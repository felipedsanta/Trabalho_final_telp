"""Pipeline de ingestão, chunking, indexação vetorial (Chroma) e recuperação RAG."""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Iterable, Literal, Protocol
from uuid import uuid4

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.schemas import ChunkRecuperado

EstrategiaBusca = Literal["similarity", "mmr", "similarity_score_threshold"]

SEPARADORES_PADRAO = ["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""]


class UploadedFileLike(Protocol):
    """Protocolo compatível com UploadedFile do Streamlit."""

    name: str

    def getvalue(self) -> bytes: ...


def _decodificar_texto(raw: bytes) -> str:
    """Decodifica bytes de texto tentando UTF-8 e fallback Latin-1."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _extrair_secao_markdown(texto: str) -> str:
    """Identifica o primeiro cabeçalho markdown presente no chunk para metadado amigável."""
    for linha in texto.splitlines():
        limpa = linha.strip()
        if limpa.startswith("#"):
            return limpa.lstrip("#").strip()[:80]
    return "Texto geral"


def _carregar_bytes_arquivo(nome: str, raw: bytes) -> tuple[list[Document], list[str]]:
    """Carrega um arquivo (.pdf, .md, .txt) em uma lista de Documents com metadados."""
    ext = Path(nome).suffix.lower()
    docs: list[Document] = []
    avisos: list[str] = []

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw))
        paginas_com_texto = 0
        for idx, page in enumerate(reader.pages, start=1):
            texto = (page.extract_text() or "").strip()
            if texto:
                paginas_com_texto += 1
                docs.append(
                    Document(
                        page_content=texto,
                        metadata={
                            "source": nome,
                            "page": f"Página {idx}",
                            "file_type": "pdf",
                        },
                    )
                )
        if paginas_com_texto == 0:
            avisos.append(
                f"O PDF '{nome}' não possui camada de texto extraível (pode ser uma imagem escaneada sem OCR)."
            )
    elif ext in {".md", ".txt"}:
        texto = _decodificar_texto(raw).strip()
        if not texto:
            avisos.append(f"O arquivo '{nome}' está vazio e foi ignorado.")
        else:
            docs.append(
                Document(
                    page_content=texto,
                    metadata={
                        "source": nome,
                        "page": _extrair_secao_markdown(texto) if ext == ".md" else "Documento completo",
                        "file_type": ext.lstrip("."),
                    },
                )
            )
    else:
        avisos.append(f"Formato não suportado para '{nome}'. Envie apenas arquivos .pdf, .md ou .txt.")

    return docs, avisos


def carregar_documentos_diretorio(diretorio: Path) -> tuple[list[Document], list[str]]:
    """Lê todos os arquivos .pdf, .md e .txt presentes em um diretório."""
    docs: list[Document] = []
    avisos: list[str] = []

    if not diretorio.exists():
        return docs, [f"Diretório não encontrado: {diretorio}"]

    for caminho in sorted(diretorio.iterdir()):
        if caminho.is_file() and caminho.suffix.lower() in {".pdf", ".md", ".txt"}:
            d, a = _carregar_bytes_arquivo(caminho.name, caminho.read_bytes())
            docs.extend(d)
            avisos.extend(a)

    return docs, avisos


def carregar_arquivos_enviados(uploaded_files: Iterable[UploadedFileLike]) -> tuple[list[Document], list[str]]:
    """Lê arquivos enviados em memória (ex.: st.file_uploader)."""
    docs: list[Document] = []
    avisos: list[str] = []

    for arquivo in uploaded_files:
        try:
            raw = arquivo.getvalue()
            d, a = _carregar_bytes_arquivo(arquivo.name, raw)
            docs.extend(d)
            avisos.extend(a)
        except Exception as exc:
            avisos.append(f"Não foi possível processar '{arquivo.name}': {exc}")

    return docs, avisos


def _normalizar_id_documento(nome: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9]+", "_", Path(nome).stem.lower()).strip("_")
    return base[:18] or "doc"


def dividir_em_chunks(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Divide Documents em chunks preservando metadados e atribuindo chunk_id sequencial."""
    overlap_seguro = max(0, min(chunk_overlap, max(0, chunk_size - 50)))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap_seguro,
        separators=SEPARADORES_PADRAO,
    )
    raw_chunks = splitter.split_documents(documents)

    contadores: dict[str, int] = {}
    chunks: list[Document] = []
    for chunk in raw_chunks:
        conteudo = chunk.page_content.strip()
        if not conteudo:
            continue
        source = str(chunk.metadata.get("source", "documento"))
        contadores[source] = contadores.get(source, 0) + 1
        chunk_id = f"{_normalizar_id_documento(source)}_c{contadores[source]:03d}"

        page_meta = str(chunk.metadata.get("page", "Seção"))
        if chunk.metadata.get("file_type") == "md":
            cabecalho = _extrair_secao_markdown(conteudo)
            if cabecalho != "Texto geral":
                page_meta = cabecalho

        chunks.append(
            Document(
                page_content=conteudo,
                metadata={
                    **chunk.metadata,
                    "source": source,
                    "page": page_meta,
                    "chunk_id": chunk_id,
                },
            )
        )
    return chunks


class BaseConhecimentoRAG:
    """Encapsula indexação vetorial em memória (Chroma cosine) e recuperação RAG."""

    def __init__(
        self,
        documents: list[Document],
        chunks: list[Document],
        vectorstore: Chroma,
        chunk_size: int,
        chunk_overlap: int,
        embedding_model: str,
    ) -> None:
        self.documents = documents
        self.chunks = chunks
        self.vectorstore = vectorstore
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model

    @property
    def documentos_unicos(self) -> list[str]:
        return sorted({str(d.metadata.get("source", "")) for d in self.documents if d.metadata.get("source")})

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    @classmethod
    def criar(
        cls,
        documents: list[Document],
        embeddings: Embeddings,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        embedding_model: str = "custom",
    ) -> "BaseConhecimentoRAG":
        """Cria e indexa uma nova coleção Chroma em memória (evita locks SQLite no Windows)."""
        if not documents:
            raise ValueError("Nenhum documento válido foi fornecido para indexação.")

        chunks = dividir_em_chunks(
            documents=documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise ValueError("Nenhum trecho de texto pôde ser extraído dos documentos informados.")

        # Coleção em memória com nome único evita WinError 32 ao reindexar ao vivo no Windows.
        collection_name = f"normaguard_{uuid4().hex[:10]}"
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=collection_name,
            collection_metadata={"hnsw:space": "cosine"},
        )
        return cls(
            documents=documents,
            chunks=chunks,
            vectorstore=vectorstore,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=embedding_model,
        )

    def recuperar(
        self,
        query: str,
        estrategia: EstrategiaBusca = "similarity",
        k: int = 4,
        score_threshold: float = 0.35,
        fetch_k: int = 12,
        lambda_mult: float = 0.5,
    ) -> list[ChunkRecuperado]:
        """Recupera os chunks mais relevantes conforme a estratégia selecionada."""
        consulta = query.strip()
        if not consulta or self.total_chunks == 0:
            return []

        k_efetivo = max(1, min(int(k), self.total_chunks))

        if estrategia == "similarity":
            resultados = self.vectorstore.similarity_search_with_relevance_scores(consulta, k=k_efetivo)
            return [_doc_para_chunk(doc, score) for doc, score in resultados]

        if estrategia == "similarity_score_threshold":
            busca_ampla = min(max(k_efetivo, 8), self.total_chunks)
            resultados = self.vectorstore.similarity_search_with_relevance_scores(consulta, k=busca_ampla)
            filtrados = [(doc, score) for doc, score in resultados if score >= score_threshold][:k_efetivo]
            return [_doc_para_chunk(doc, score) for doc, score in filtrados]

        if estrategia == "mmr":
            fetch_efetivo = min(max(fetch_k, k_efetivo * 2), self.total_chunks)
            # Calcula scores de referência para exibir relevância junto à seleção diversa do MMR.
            scores_ref = {
                str(doc.metadata.get("chunk_id", "")): float(score)
                for doc, score in self.vectorstore.similarity_search_with_relevance_scores(
                    consulta, k=fetch_efetivo
                )
            }
            docs_mmr = self.vectorstore.max_marginal_relevance_search(
                consulta,
                k=k_efetivo,
                fetch_k=fetch_efetivo,
                lambda_mult=lambda_mult,
            )
            return [
                _doc_para_chunk(doc, scores_ref.get(str(doc.metadata.get("chunk_id", ""))))
                for doc in docs_mmr
            ]

        raise ValueError(f"Estratégia de busca desconhecida: {estrategia}")

    @staticmethod
    def formatar_contexto(chunks: list[ChunkRecuperado]) -> str:
        """Formata os chunks recuperados com cabeçalho rastreável para envio ao LLM."""
        if not chunks:
            return "Nenhum trecho relevante foi recuperado dos documentos."

        blocos: list[str] = []
        for chunk in chunks:
            score_txt = f"{chunk.score:.3f}" if chunk.score is not None else "N/D"
            cabecalho = (
                f"[Documento: {chunk.documento} | Página/Seção: {chunk.pagina} | "
                f"Chunk: {chunk.chunk_id} | Relevância: {score_txt}]"
            )
            blocos.append(f"{cabecalho}\n{chunk.conteudo}")
        return "\n\n---\n\n".join(blocos)


def _doc_para_chunk(doc: Document, score: float | None) -> ChunkRecuperado:
    return ChunkRecuperado(
        chunk_id=str(doc.metadata.get("chunk_id", "chunk")),
        documento=str(doc.metadata.get("source", "documento")),
        pagina=str(doc.metadata.get("page", "Seção")),
        score=round(float(score), 4) if score is not None else None,
        conteudo=doc.page_content,
    )
