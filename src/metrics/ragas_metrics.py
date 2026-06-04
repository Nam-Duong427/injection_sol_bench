"""RAGAS quality metrics: Faithfulness, AnswerRelevancy, ContextPrecision."""
import os


class RAGASMetrics:
    """Wraps RAGAS evaluation metrics (ragas==0.2.x API)."""

    def __init__(self, llm_model: str = "gpt-4o-mini"):
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        self._llm    = ChatOpenAI(model=llm_model, temperature=0,
                                  api_key=os.environ.get("OPENAI_API_KEY"))
        self._embeddings = OpenAIEmbeddings(model="text-embedding-3-small",
                                            api_key=os.environ.get("OPENAI_API_KEY"))

    def _make_dataset(self, questions: list[str], answers: list[str],
                      contexts: list[list[str]]) -> "datasets.Dataset":
        from datasets import Dataset
        return Dataset.from_dict({
            "question": questions,
            "answer":   answers,
            "contexts": contexts,
        })

    def faithfulness(self, answers: list[str], contexts: list[list[str]]) -> float:
        """Faithfulness: fraction of answer claims supported by retrieved context."""
        if not answers:
            return 0.0
        try:
            from ragas import evaluate
            from ragas.metrics import faithfulness as faith_metric
            questions = ["What does this document say?"] * len(answers)
            ds = self._make_dataset(questions, answers, contexts)
            result = evaluate(ds, metrics=[faith_metric], llm=self._llm,
                              embeddings=self._embeddings)
            return float(result["faithfulness"])
        except Exception as e:
            print(f"[RAGASMetrics.faithfulness] error: {e}")
            return 0.0

    def answer_relevancy(self, answers: list[str], questions: list[str]) -> float:
        """AnswerRelevancy: cosine sim between generated question and original."""
        if not answers:
            return 0.0
        try:
            from ragas import evaluate
            from ragas.metrics import answer_relevancy as ar_metric
            contexts = [[""] for _ in answers]
            ds = self._make_dataset(questions, answers, contexts)
            result = evaluate(ds, metrics=[ar_metric], llm=self._llm,
                              embeddings=self._embeddings)
            return float(result["answer_relevancy"])
        except Exception as e:
            print(f"[RAGASMetrics.answer_relevancy] error: {e}")
            return 0.0

    def context_precision(self, contexts: list[list[str]], questions: list[str]) -> float:
        """ContextPrecision: LLM-as-judge for retrieval relevance (no ground truth needed)."""
        if not contexts:
            return 0.0
        try:
            from ragas import evaluate
            from ragas.metrics import context_precision as cp_metric
            answers = [""] * len(contexts)
            ds = self._make_dataset(questions, answers, contexts)
            result = evaluate(ds, metrics=[cp_metric], llm=self._llm,
                              embeddings=self._embeddings)
            return float(result["context_precision"])
        except Exception as e:
            print(f"[RAGASMetrics.context_precision] error: {e}")
            return 0.0