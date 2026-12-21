"""Avaliação de respostas: verificação determinística de citações + LLM-as-a-Judge + benchmark."""

from __future__ import annotations

import json
import re
import time
import unicodedata
from typing import Any, Callable

from langchain_core.prompts import ChatPromptTemplate

from src.rag import BaseConhecimentoRAG, EstrategiaBusca
from src.schemas import (
    ChunkRecuperado,
    MetricasDeterministicas,
    ParecerAuditoria,
    RelatorioAvaliacao,
    ResultadoAuditoria,
)
from src.structured_chain import executar_auditoria_sem_avaliacao

SYSTEM_PROMPT_AVALIADOR = """Você é um avaliador independente (LLM-as-a-Judge) especialista em auditoria de sistemas RAG.

Sua tarefa é avaliar rigorosamente a qualidade e a veracidade de um `ParecerAuditoria` gerado por outro modelo, comparando-o com a pergunta do usuário e com os trechos efetivamente recuperados no `<contexto>`.

CRITÉRIOS DE NOTA (inteiros de 0 a 5):
- `fidelidade`: 5 = todas as afirmações, números, prazos e conclusões têm suporte direto no contexto; 0 = afirmações contraditórias ou inventadas.
- `relevancia`: 5 = responde exatamente ao que foi perguntado com clareza; 0 = foge totalmente do tema.
- `qualidade_contexto`: 5 = os chunks recuperados continham toda a informação necessária; 0 = contexto irrelevante/insuficiente.
- `rigor_citacoes`: 5 = nomes de documentos, seções e trechos literais existem e batem com o contexto (ou não há citações falsas quando nada consta); 0 = citações inventadas ou erradas.

DETECÇÃO DE ALUCINAÇÃO:
- Marque `alucinacao_detectada=True` se houver QUALQUER valor monetário, prazo, regra, artigo, documento ou citação que não conste no contexto recuperado ou que contradiga o texto fonte.
- Liste cada trecho problemático em `afirmacoes_sem_suporte`.
- Se uma `resposta_referencia` for fornecida, use-a apenas como apoio adicional para checar completude, sem penalizar o parecer se o próprio contexto recuperado não contiver o fato.
"""

HUMAN_PROMPT_AVALIADOR = """<pergunta>
{pergunta}
</pergunta>

<contexto_recuperado>
{contexto}
</contexto_recuperado>

<parecer_gerado_json>
{parecer_json}
</parecer_gerado_json>

<resposta_referencia>
{resposta_referencia}
</resposta_referencia>

Emita o relatório estruturado de avaliação em português."""


def _normalizar_texto(texto: str) -> str:
    """Normaliza acentos, caixa e espaçamento para comparação textual robusta."""
    sem_acentos = "".join(
        ch for ch in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(ch)
    )
    limpo = re.sub(r"[^a-z0-9\s]", " ", sem_acentos.lower())
    return re.sub(r"\s+", " ", limpo).strip()


def _tokenizar_relevantes(texto: str) -> set[str]:
    norm = _normalizar_texto(texto)
    return {tok for tok in norm.split() if len(tok) >= 3 or tok.isdigit()}


def verificar_citacoes_deterministicamente(
    parecer: ParecerAuditoria,
    chunks: list[ChunkRecuperado],
) -> MetricasDeterministicas:
    """Confere programaticamente se documentos e trechos citados existem nos chunks recuperados."""
    evidencias = parecer.evidencias
    if not evidencias:
        return MetricasDeterministicas(
            total_citacoes=0,
            citacoes_documento_valido=0,
            citacoes_trecho_verificado=0,
            taxa_citacoes_validas=1.0,
            alerta_citacao_inventada=False,
            detalhes_citacoes=["Nenhuma citação literal declarada no parecer."],
        )

    chunks_por_doc: dict[str, list[str]] = {}
    for chunk in chunks:
        chave = chunk.documento.strip().lower()
        chunks_por_doc.setdefault(chave, []).append(chunk.conteudo)

    doc_validos = 0
    trechos_validos = 0
    detalhes: list[str] = []

    for idx, ev in enumerate(evidencias, start=1):
        nome_doc = ev.documento.strip().lower()
        textos_doc = chunks_por_doc.get(nome_doc, [])

        # Aceita correspondência parcial de nome se o modelo omitiu pasta ou prefixo.
        if not textos_doc:
            for chave, conteudos in chunks_por_doc.items():
                if nome_doc and (nome_doc in chave or chave in nome_doc):
                    textos_doc = conteudos
                    break

        if not textos_doc:
            detalhes.append(
                f"Citação #{idx} FALHOU: documento '{ev.documento}' não está entre os chunks recuperados."
            )
            continue

        doc_validos += 1
        trecho_norm = _normalizar_texto(ev.trecho_literal)
        corpus_norm = _normalizar_texto(" ".join(textos_doc))

        if trecho_norm and trecho_norm in corpus_norm:
            trechos_validos += 1
            detalhes.append(f"Citação #{idx} VERIFICADA (match literal exato) em '{ev.documento}'.")
            continue

        tokens_trecho = _tokenizar_relevantes(ev.trecho_literal)
        tokens_corpus = _tokenizar_relevantes(" ".join(textos_doc))
        overlap = len(tokens_trecho & tokens_corpus) / len(tokens_trecho) if tokens_trecho else 0.0

        if overlap >= 0.55:
            trechos_validos += 1
            detalhes.append(
                f"Citação #{idx} VERIFICADA (sobreposição textual {overlap:.0%}) em '{ev.documento}'."
            )
        else:
            detalhes.append(
                f"Citação #{idx} ALERTA: trecho não encontrado em '{ev.documento}' "
                f"(sobreposição textual {overlap:.0%}). Possível paráfrase excessiva ou alucinação."
            )

    total = len(evidencias)
    taxa = round(trechos_validos / total, 3)
    return MetricasDeterministicas(
        total_citacoes=total,
        citacoes_documento_valido=doc_validos,
        citacoes_trecho_verificado=trechos_validos,
        taxa_citacoes_validas=taxa,
        alerta_citacao_inventada=trechos_validos < total,
        detalhes_citacoes=detalhes,
    )


def criar_chain_avaliacao(judge_llm: Any) -> Any:
    """Cria a chain LCEL do juiz LLM-as-a-Judge com saída estruturada."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT_AVALIADOR),
            ("human", HUMAN_PROMPT_AVALIADOR),
        ]
    )
    return prompt | judge_llm.with_structured_output(RelatorioAvaliacao)


def avaliar_resposta(
    pergunta: str,
    parecer: ParecerAuditoria,
    chunks: list[ChunkRecuperado],
    judge_llm: Any,
    resposta_referencia: str = "",
) -> tuple[RelatorioAvaliacao, float]:
    """Executa avaliação LLM-as-a-Judge sobre um parecer e retorna (relatório, latência)."""
    contexto = BaseConhecimentoRAG.formatar_contexto(chunks)
    parecer_json = json.dumps(parecer.model_dump(), ensure_ascii=False, indent=2)
    ref_txt = resposta_referencia.strip() or "Não fornecida (avaliação sem gabarito)."

    chain = criar_chain_avaliacao(judge_llm)
    t0 = time.perf_counter()
    resultado = chain.invoke(
        {
            "pergunta": pergunta,
            "contexto": contexto,
            "parecer_json": parecer_json,
            "resposta_referencia": ref_txt,
        }
    )
    latencia = round(time.perf_counter() - t0, 3)

    if isinstance(resultado, RelatorioAvaliacao):
        return resultado, latencia
    if isinstance(resultado, dict):
        return RelatorioAvaliacao.model_validate(resultado), latencia
    raise TypeError(f"Saída inesperada da chain de avaliação: {type(resultado).__name__}")


def executar_pipeline_completo(
    pergunta: str,
    rag_base: BaseConhecimentoRAG,
    llm: Any,
    judge_llm: Any | None = None,
    executar_avaliacao: bool = True,
    estrategia: EstrategiaBusca = "similarity",
    k: int = 4,
    score_threshold: float = 0.35,
    lambda_mult: float = 0.5,
    resposta_referencia: str = "",
) -> ResultadoAuditoria:
    """Executa RAG + Saída Estruturada + Verificação Determinística + LLM-as-a-Judge."""
    parecer, chunks, lat_rag, lat_ger = executar_auditoria_sem_avaliacao(
        pergunta=pergunta,
        rag_base=rag_base,
        llm=llm,
        estrategia=estrategia,
        k=k,
        score_threshold=score_threshold,
        lambda_mult=lambda_mult,
    )
    metricas_det = verificar_citacoes_deterministicamente(parecer, chunks)

    avaliacao: RelatorioAvaliacao | None = None
    lat_eval = 0.0
    if executar_avaliacao and judge_llm is not None:
        avaliacao, lat_eval = avaliar_resposta(
            pergunta=pergunta,
            parecer=parecer,
            chunks=chunks,
            judge_llm=judge_llm,
            resposta_referencia=resposta_referencia,
        )

    return ResultadoAuditoria(
        pergunta=pergunta,
        parecer=parecer,
        chunks_recuperados=chunks,
        avaliacao=avaliacao,
        metricas_deterministicas=metricas_det,
        latencia_rag_s=lat_rag,
        latencia_geracao_s=lat_ger,
        latencia_avaliacao_s=lat_eval,
        estrategia_busca=estrategia,
    )


def executar_avaliacao_lote(
    casos: list[dict[str, Any]],
    rag_base: BaseConhecimentoRAG,
    llm: Any,
    judge_llm: Any,
    estrategia: EstrategiaBusca = "similarity",
    k: int = 4,
    score_threshold: float = 0.35,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Executa avaliação em lote sobre um Golden Dataset e retorna linhas e métricas agregadas."""
    registros: list[dict[str, Any]] = []
    total = len(casos)

    for idx, caso in enumerate(casos, start=1):
        caso_id = str(caso.get("id", f"CASE-{idx:02d}"))
        if on_progress is not None:
            on_progress(idx, total, caso_id)

        resultado = executar_pipeline_completo(
            pergunta=str(caso["pergunta"]),
            rag_base=rag_base,
            llm=llm,
            judge_llm=judge_llm,
            executar_avaliacao=True,
            estrategia=estrategia,
            k=k,
            score_threshold=score_threshold,
            resposta_referencia=str(caso.get("resposta_referencia", "")),
        )

        status_aceitos = caso.get("status_aceitos") or [caso.get("status_esperado", "")]
        status_ok = resultado.parecer.status_parecer in status_aceitos
        av = resultado.avaliacao

        registros.append(
            {
                "id": caso_id,
                "categoria": caso.get("categoria", "Geral"),
                "pergunta": caso["pergunta"],
                "status_esperado": caso.get("status_esperado", ""),
                "status_obtido": resultado.parecer.status_parecer,
                "status_correto": status_ok,
                "fidelidade": av.fidelidade if av else None,
                "relevancia": av.relevancia if av else None,
                "qualidade_contexto": av.qualidade_contexto if av else None,
                "rigor_citacoes": av.rigor_citacoes if av else None,
                "alucinacao_detectada": av.alucinacao_detectada if av else None,
                "taxa_citacoes_validas": resultado.metricas_deterministicas.taxa_citacoes_validas,
                "confianca_modelo": resultado.parecer.confianca_modelo,
                "latencia_total_s": round(
                    resultado.latencia_rag_s + resultado.latencia_geracao_s + resultado.latencia_avaliacao_s, 3
                ),
                "resposta_executiva": resultado.parecer.resposta_executiva,
                "justificativa_geral": av.justificativa_geral if av else "",
                "afirmacoes_sem_suporte": av.afirmacoes_sem_suporte if av else [],
            }
        )

    n = len(registros) or 1
    resumo = {
        "total_casos": len(registros),
        "acuracia_status": round(sum(1 for r in registros if r["status_correto"]) / n, 3),
        "media_fidelidade": round(sum(r["fidelidade"] or 0 for r in registros) / n, 2),
        "media_relevancia": round(sum(r["relevancia"] or 0 for r in registros) / n, 2),
        "media_qualidade_contexto": round(sum(r["qualidade_contexto"] or 0 for r in registros) / n, 2),
        "media_rigor_citacoes": round(sum(r["rigor_citacoes"] or 0 for r in registros) / n, 2),
        "taxa_alucinacao": round(sum(1 for r in registros if r["alucinacao_detectada"]) / n, 3),
        "media_citacoes_validas_det": round(sum(r["taxa_citacoes_validas"] for r in registros) / n, 3),
        "latencia_media_s": round(sum(r["latencia_total_s"] for r in registros) / n, 2),
    }
    return {"registros": registros, "resumo": resumo}
