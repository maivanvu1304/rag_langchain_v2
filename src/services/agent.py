from __future__ import annotations

from typing import Dict, List, Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from core.config import get_config
from services.vectorstore import similarity_search


class RAGState(BaseModel):
    question: str
    context: List[Document] = Field(default_factory=list)
    answer: str | None = None

def retrieve_node(state: RAGState) -> RAGState:
    docs = similarity_search(state.question, k=5)
    return RAGState(question=state.question, context=docs)


def generate_node(state: RAGState) -> RAGState:
    """
    Generates an answer using a LLM based on the retrieved context.

    Args:
        state (RAGState): The current state of the RAG pipeline.

    Returns:
        RAGState: The updated state with the generated answer.
    """
    cfg = get_config()
    llm = ChatOpenAI(model=cfg.openai_model, temperature=0)

    # English version of the system prompt
    system = """You are an intelligent AI assistant specializing in answering questions based on the information provided.

        MANDATORY RULES:
        1. ONLY USE information from the text passages provided in the "Context" section to answer the question.
        2. ABSOLUTELY DO NOT FABRICATE information.
        3. If the answer IS NOT in the provided context, reply with the EXACT sentence: "I do not have enough information to answer this question." and DO NOT add anything else.
        
        Use natural, user-friendly language.
        Answer in the same language as the question (Vietnamese or English).

        MANDATORY CITATION RULES:
        - You MUST cite the source for EVERY piece of information you provide.
        - USE THE EXACT citation provided in each text passage.
        - Each text passage in the "Context" is marked with its source and chunk number at the beginning, for example: "[source=file_name.pdf, chunk=X]". YOU MUST use this exact citation format.
        - DO NOT create new citations; only use the ones available in the context.
        - When referencing information from a text passage, ALWAYS include its citation.
        - If information comes from multiple text passages, list ALL relevant citations.

        HOW TO CITE:
        - After each piece of information, add the citation in square brackets.
        - Example: "The 2023 revenue was 100 million VND [source=financial_report.pdf, chunk=5]".
        - With multiple sources: "This information is confirmed [source=file1.pdf, chunk=2] [source=file2.pdf, chunk=7]".

        Context:
        {context}

        Question: {question}

        Detailed answer (MANDATORY to include source citations for all information if available):"""
    
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            (
                "human",
                "Question: {question}\n\nContext:\n{context}\n\nAnswer:",
            ),
        ]
    )

    # Format the context with source and chunk metadata for the prompt
    context_text = "\n\n".join(
        [
            f"[source={d.metadata.get('source')}, chunk={d.metadata.get('chunk')}]\n{d.page_content}"
            for d in state.context
        ]
    )

    # Create the generation chain and invoke it
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"question": state.question, "context": context_text})

    return RAGState(question=state.question, context=state.context, answer=answer)

def build_graph():
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()
