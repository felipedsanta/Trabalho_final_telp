"""Testes automatizados offline para RAG, Saída Estruturada e Avaliação do NormaGuard RAG."""

from __future__ import annotations

import hashlib
import json
import math
import py_compile
import re
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda
from pypdf import PdfWriter

from src.config import BASE_DIR, EVAL_DATASET_PATH, SAMPLE_DOCS_DIR
from src.evaluator import (
    avaliar_resposta,
    executar_avaliacao_lote,
    executar_pipeline_completo,
    verificar_citacoes_deterministicamente,
)
from src.rag import (
    BaseConhecimentoRAG,
    carregar_arquivos_enviados,
    carregar_documentos_diretorio,
)
from src.schemas import (
    EvidenciaNormativa,
    ParecerAuditoria,
    RelatorioAvaliacao,
)
from src.structured_chain import executar_auditoria_sem_avaliacao


class _DeterministicEmbeddings(Embeddings):
    """Embeddings locais por bag-of-words hashed + normalização L2 para testes offline."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-zA-ZÀ-ÿ0-9]+", text.lower())
        if not tokens:
            return vec
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class _FakeStructuredLLM:
    """Stub compatível com llm.with_structured_output(Schema) em chains LCEL."""

    def __init__(self, parecer: ParecerAuditoria | None = None, avaliacao: RelatorioAvaliacao | None = None) -> None:
        self._parecer = parecer
        self._avaliacao = avaliacao

    def with_structured_output(self, schema: type[Any]) -> RunnableLambda:
        if schema is ParecerAuditoria:
            def _ret_parecer(_prompt_value: Any) -> ParecerAuditoria:
                assert self._parecer is not None
                return self._parecer
            return RunnableLambda(_ret_parecer)

        if schema is RelatorioAvaliacao:
            def _ret_av(_prompt_value: Any) -> RelatorioAvaliacao:
                assert self._avaliacao is not None
                return self._avaliacao
            return RunnableLambda(_ret_av)

        raise ValueError(f"Schema não suportado no stub: {schema}")


def _criar_parecer_valido() -> ParecerAuditoria:
    return ParecerAuditoria(
        status_parecer="CONFLITO_ENTRE_NORMAS",
        resposta_executiva="A Política 1.0 prevê 15 dias corridos e o Aditivo 02/2026 altera para 30 dias corridos.",
        evidencias=[
            EvidenciaNormativa(
                documento="politica_trabalho_remoto_reembolso.md",
                pagina_ou_secao="Art. 4º",
                trecho_literal="prazo máximo de 15 (quinze) dias corridos após o retorno da viagem corporativa.",
                como_fundamenta="Define o prazo original de 15 dias.",
            ),
            EvidenciaNormativa(
                documento="aditivo_politica_2026.md",
                pagina_ou_secao="Cláusula 1ª",
                trecho_literal="passa de 15 (quinze) dias corridos para 30 (trinta) dias corridos após o retorno da viagem.",
                como_fundamenta="Altera o prazo para 30 dias corridos.",
            ),
        ],
        conflitos_detectados=[],
        riscos_e_ressalvas=["Necessário confirmar vigência aplicável."],
        lacunas_informacao=[],
        confianca_modelo=0.92,
        requer_revisao_humana=True,
    )


def _criar_avaliacao_padrao() -> RelatorioAvaliacao:
    return RelatorioAvaliacao(
        fidelidade=5,
        relevancia=5,
        qualidade_contexto=5,
        rigor_citacoes=5,
        alucinacao_detectada=False,
        afirmacoes_sem_suporte=[],
        justificativa_fidelidade="Todas as afirmações estão apoiadas no contexto.",
        justificativa_relevancia="Responde diretamente à consulta.",
        justificativa_geral="Excelente parecer estruturado.",
        recomendacao_melhoria="Nenhuma ação corretiva necessária.",
    )


def test_carregamento_sample_docs_e_pdf_real() -> None:
    docs, avisos = carregar_documentos_diretorio(SAMPLE_DOCS_DIR)
    assert len(docs) == 3
    assert not avisos

    pdf_path = BASE_DIR / "TELP_Trabalho_Final_Revisado.pdf"
    assert pdf_path.exists()
    upload = _FakeUpload(pdf_path.name, pdf_path.read_bytes())
    pdf_docs, pdf_avisos = carregar_arquivos_enviados([upload])
    assert len(pdf_docs) == 2
    assert not pdf_avisos
    assert "TELP" in pdf_docs[0].page_content


def test_deteccao_amigavel_pdf_sem_texto(tmp_path: Path) -> None:
    pdf_vazio = tmp_path / "escaneado.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with pdf_vazio.open("wb") as fp:
        writer.write(fp)

    docs, avisos = carregar_arquivos_enviados([_FakeUpload(pdf_vazio.name, pdf_vazio.read_bytes())])
    assert docs == []
    assert len(avisos) == 1
    assert "não possui camada de texto extraível" in avisos[0]


def test_indexacao_e_estrategias_rag() -> None:
    docs, _ = carregar_documentos_diretorio(SAMPLE_DOCS_DIR)
    rag = BaseConhecimentoRAG.criar(
        documents=docs,
        embeddings=_DeterministicEmbeddings(),
        chunk_size=600,
        chunk_overlap=100,
        embedding_model="fake-local",
    )
    assert len(rag.documentos_unicos) == 3
    assert rag.total_chunks >= 3

    sim = rag.recuperar("prazo prestação de contas viagens", estrategia="similarity", k=3)
    assert len(sim) == 3
    assert sim[0].score is not None

    mmr = rag.recuperar("prazo prestação de contas viagens", estrategia="mmr", k=3, lambda_mult=0.5)
    assert len(mmr) == 3

    vazio = rag.recuperar("assunto totalmente alienígena xyz", estrategia="similarity_score_threshold", k=3, score_threshold=0.99)
    assert vazio == []


def test_chain_estruturada_e_threshold_sem_evidencia() -> None:
    docs, _ = carregar_documentos_diretorio(SAMPLE_DOCS_DIR)
    rag = BaseConhecimentoRAG.criar(docs, _DeterministicEmbeddings(), chunk_size=600, chunk_overlap=100)
    llm = _FakeStructuredLLM(parecer=_criar_parecer_valido())

    parecer, chunks, lat_rag, lat_ger = executar_auditoria_sem_avaliacao(
        pergunta="Qual o prazo de prestação de contas de viagens?",
        rag_base=rag,
        llm=llm,
        estrategia="similarity",
        k=4,
    )
    assert parecer.status_parecer == "CONFLITO_ENTRE_NORMAS"
    assert len(chunks) > 0
    assert lat_rag >= 0.0
    assert lat_ger >= 0.0

    parecer_vazio, chunks_vazio, _, lat_ger_vazio = executar_auditoria_sem_avaliacao(
        pergunta="férias coletivas",
        rag_base=rag,
        llm=llm,
        estrategia="similarity_score_threshold",
        score_threshold=0.99,
    )
    assert chunks_vazio == []
    assert lat_ger_vazio == 0.0
    assert parecer_vazio.status_parecer == "NAO_CONSTA_NOS_DOCUMENTOS"
    assert parecer_vazio.requer_revisao_humana is True


def test_clamping_schemas_pydantic() -> None:
    parecer = ParecerAuditoria(
        status_parecer="ATENDIDO",
        resposta_executiva="Ok",
        confianca_modelo=2.5,
        requer_revisao_humana=False,
    )
    assert parecer.confianca_modelo == 1.0

    av = RelatorioAvaliacao(
        fidelidade=9,
        relevancia=-2,
        qualidade_contexto=4,
        rigor_citacoes=3,
        alucinacao_detectada=False,
        justificativa_fidelidade="x",
        justificativa_relevancia="y",
        justificativa_geral="z",
        recomendacao_melhoria="w",
    )
    assert av.fidelidade == 5
    assert av.relevancia == 0


def test_verificacao_deterministica_valida_e_alucinada() -> None:
    docs, _ = carregar_documentos_diretorio(SAMPLE_DOCS_DIR)
    rag = BaseConhecimentoRAG.criar(docs, _DeterministicEmbeddings(), chunk_size=1200, chunk_overlap=100)
    chunks = rag.recuperar("prazo prestação de contas viagens", estrategia="similarity", k=6)

    metricas_ok = verificar_citacoes_deterministicamente(_criar_parecer_valido(), chunks)
    assert metricas_ok.total_citacoes == 2
    assert metricas_ok.taxa_citacoes_validas == 1.0
    assert metricas_ok.alerta_citacao_inventada is False

    parecer_fake = ParecerAuditoria(
        status_parecer="ATENDIDO",
        resposta_executiva="Reembolso de bebida alcoólica autorizado em até 90 dias.",
        evidencias=[
            EvidenciaNormativa(
                documento="portaria_inexistente_2099.pdf",
                pagina_ou_secao="Art. 99",
                trecho_literal="Autorizado reembolso irrestrito de uísque importado.",
                como_fundamenta="Invenção.",
            )
        ],
        confianca_modelo=0.99,
        requer_revisao_humana=False,
    )
    metricas_bad = verificar_citacoes_deterministicamente(parecer_fake, chunks)
    assert metricas_bad.taxa_citacoes_validas == 0.0
    assert metricas_bad.alerta_citacao_inventada is True


def test_avaliador_e_benchmark_lote() -> None:
    docs, _ = carregar_documentos_diretorio(SAMPLE_DOCS_DIR)
    rag = BaseConhecimentoRAG.criar(docs, _DeterministicEmbeddings(), chunk_size=700, chunk_overlap=120)
    llm = _FakeStructuredLLM(parecer=_criar_parecer_valido())
    judge = _FakeStructuredLLM(avaliacao=_criar_avaliacao_padrao())

    resultado = executar_pipeline_completo(
        pergunta="Qual o prazo de prestação de contas?",
        rag_base=rag,
        llm=llm,
        judge_llm=judge,
        executar_avaliacao=True,
    )
    assert resultado.avaliacao is not None
    assert resultado.avaliacao.fidelidade == 5

    av_direta, lat = avaliar_resposta(
        pergunta="Teste",
        parecer=resultado.parecer,
        chunks=resultado.chunks_recuperados,
        judge_llm=judge,
    )
    assert av_direta.alucinacao_detectada is False
    assert lat >= 0.0

    dataset = json.loads(EVAL_DATASET_PATH.read_text(encoding="utf-8"))
    assert len(dataset) == 8
    lote = executar_avaliacao_lote(
        casos=dataset[:2],
        rag_base=rag,
        llm=llm,
        judge_llm=judge,
    )
    assert lote["resumo"]["total_casos"] == 2
    assert len(lote["registros"]) == 2


def test_compilacao_sintaxe_arquivos_python() -> None:
    arquivos = [
        BASE_DIR / "app.py",
        BASE_DIR / "src" / "__init__.py",
        BASE_DIR / "src" / "config.py",
        BASE_DIR / "src" / "schemas.py",
        BASE_DIR / "src" / "llm_factory.py",
        BASE_DIR / "src" / "rag.py",
        BASE_DIR / "src" / "structured_chain.py",
        BASE_DIR / "src" / "evaluator.py",
    ]
    for arq in arquivos:
        py_compile.compile(str(arq), doraise=True)
