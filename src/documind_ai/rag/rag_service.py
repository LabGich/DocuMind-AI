
import json
import re

from documind_ai.ai.llm_service import generate_response
from documind_ai.rag.context_builder import ContextBuilder
from documind_ai.rag.exceptions import AnswerGenerationError
from documind_ai.rag.prompt_builder import PromptBuilder
from documind_ai.rag.retriever import Retriever
from documind_ai.schemas.rag import (
    LLMAnswerPayload,
    RAGAnswer,
    SourceReference,
)


# no results means abstention: we do not call Gemini when retrieval returns nothing
ABSTENTION_ANSWER = (
    "I couldn't find sufficient information in the uploaded "
    "documents to answer this question."
)


class RAGService:
    """Orchestrate retrieval, context construction and answer generation."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        context_builder: ContextBuilder | None = None,
        prompt_builder: PromptBuilder | None = None,
        response_generator=None,
    ):
        self.retriever = retriever or Retriever()
        self.context_builder = context_builder or ContextBuilder()
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.response_generator = response_generator or generate_response

    @staticmethod
    def _parse_response(response: str) -> LLMAnswerPayload:
        """Parse and validate the model's JSON response."""

        if not response or not response.strip():
            raise AnswerGenerationError("The model returned an empty response.")

        # Tolerate a JSON code fence, even though the prompt requests
        # plain JSON without Markdown formatting.
        cleaned = response.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            payload = json.loads(cleaned)
            return LLMAnswerPayload.model_validate(payload)

        except Exception as exc:
            raise AnswerGenerationError(
                "The model returned an invalid structured response."
            ) from exc

    def answer_question(
        self,
        question: str,
        n_results: int = 5,
        document_id: str | None = None,
    ) -> RAGAnswer:
        """Answer a question using retrieved document evidence."""

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        chunks = self.retriever.retrieve(
            question=question,
            n_results=n_results,
            document_id=document_id,
        )

        if not chunks:
            return RAGAnswer(
                question=question,
                answer=ABSTENTION_ANSWER,
                sources=[],
                insufficient_information=True,
            )

        context = self.context_builder.build(chunks)

        prompt = self.prompt_builder.build(
            question=question,
            context=context,
        )

        try:
            raw_response = self.response_generator(
                prompt=prompt,
                instructions=self.prompt_builder.INSTRUCTIONS,
            )

            model_answer = self._parse_response(raw_response)

        except AnswerGenerationError:
            raise
        except Exception as exc:
            raise AnswerGenerationError(
                "Failed to generate an answer from document evidence."
            ) from exc

        if model_answer.insufficient_information:
            return RAGAnswer(
                question=question,
                answer=ABSTENTION_ANSWER,
                sources=[],
                insufficient_information=True,
            )

        # Resolve model-selected chunk IDs against actual retrieved chunks.
        chunks_by_id = {
            chunk.chunk_id: chunk
            for chunk in context.chunks
        }

        if not model_answer.cited_chunk_ids:
            raise AnswerGenerationError(
                "The model answered without citing supporting evidence."
            )

        if len(set(model_answer.cited_chunk_ids)) != len(
            model_answer.cited_chunk_ids
        ):
            raise AnswerGenerationError(
                "The model returned duplicate citation IDs."
            )

        unknown_ids = (
            set(model_answer.cited_chunk_ids) - set(chunks_by_id)
        )

        if unknown_ids:
            raise AnswerGenerationError(
                "The model cited chunks that were not retrieved."
            )

        sources = [
            SourceReference(
                document_id=chunks_by_id[chunk_id].document_id,
                chunk_id=chunks_by_id[chunk_id].chunk_id,
                page_number=chunks_by_id[chunk_id].page_number,
                excerpt=chunks_by_id[chunk_id].text,
            )
            for chunk_id in model_answer.cited_chunk_ids
        ]

        return RAGAnswer(
            question=question,
            answer=model_answer.answer,
            sources=sources,
            insufficient_information=False,
        )
