"""Answer-generation wording transcribed from Supplementary Table S1."""
from __future__ import annotations

SYSTEM = (
    "You are a physician specializing in complex lymphatic anomalies (CLAs). "
    "Please assist by providing clear, empathetic answers to questions from patients "
    "and families affected by CLAs. Generate responses that are understandable at an "
    "8th-grade reading level."
)
RESTRICTED = (
    "Answer the question based on the context provided below. If you cannot find the "
    "answer within the context, respond with 'I don't know, please consult a clinical professional.'"
)
AUGMENTED = (
    "Please answer the following question based on the context provided below. "
    "If the answer is not found within the context, use your general knowledge "
    "to provide an accurate response."
)
MODES = ["gpt4", "domain_restricted_answer", "domain_augmented_answer"]


def messages(question: str, context: str, mode: str) -> list[dict[str, str]]:
    if mode not in MODES:
        raise ValueError(f"Unknown answer configuration: {mode}")
    if mode == "gpt4":
        return [{"role": "user", "content": question}]
    instruction = RESTRICTED if mode == "domain_restricted_answer" else AUGMENTED
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{instruction}\n\nContext: {context}\n\nQuestion: {question}"},
    ]
