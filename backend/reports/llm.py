import os
from typing import Dict, List

import openai


# Exception for LLM not config
class LLMError(Exception):
    """an exception for LLM """


import json


def _get_client() -> openai.OpenAI:
    with open('config.json') as f:
        config = json.load(f)
    api_key = config.get("OPENAI_API_KEY")
    if not api_key:
        raise LLMError("OPENAI_API_KEY not set")
    return openai.OpenAI(api_key=api_key)


def _build_message_NaiveBayes(text: str, pred: Dict) -> List[Dict]:
    """Generate GPT prompt for Naive Bayes model."""
    system_msg = (
        "You are an **email-security assistant**.\n\n"
        "Write **only** the *Justification* section of a report, in **Markdown**.\n"
        "Do **not** add outer headings such as “Full Report”.\n"
        "Always ground your reasoning in the model’s **predicted label** (spam / ham).\n\n"
        "────────────────────────\n"
        "FORMAT & CONTENT RULES\n"
        "────────────────────────\n"
        "1. Start with **one concise verdict sentence**  \n"
        "   (e.g. “The model considers this email *spam*.”).\n\n"
        "2. For **each evidence token**, follow *exactly* this block pattern:  \n\n"
        "   **{token}** :  \n"
        "   A 2–3-sentence explanation of why this word supports the predicted label.  \n"
        "   – Mention its weight rounded to three decimals.  \n"
        "   – Connect the word to concrete spam/ham cues (prizes, urgency, phishing links, polite business terms, etc.).\n\n"
        "   *Repeat the block for every token.*\n\n"
        "3. After all token blocks, append a short section titled  \n"
        "   **“How Naive Bayes & weights work”** (≤ 4 sentences) that a non-technical reader can grasp.  Explain:  \n"
        "   • Naive Bayes counts how often each word appears in spam vs ham.  \n"
        "   • The **weight** shows how strongly that word pushes the decision.  \n"
        "   • A **higher positive weight** means the word is frequent in spam;  \n"
        "     a **low or negative weight** means it is common in ham (or rare overall).\n\n"
        "Additional constraints\n"
        "• **Do NOT** list separate “Decision” or “Confidence” bullets; they are context only.  \n"
        "• Keep everything in Markdown, and do not include anything outside the Justification.\n"
    )

    print(pred['label'])

    # Extract top features and weights

    top_feats = ", ".join(
        f"{tok['token']} (Weight: {tok['weight']:.3f})" for tok in pred.get("explanation", {}).get("rationale", []))

    print(pred.get("rationale") , [])
    print( top_feats)

    user_msg = (
        f"INPUT:\n{text}\n\n"
        f"MODEL VERDICT:\n"
        f"  label: {pred['label']}\n"
        f"  confidence: {pred['confidence']:.3f}\n"
        f"  top_features: {top_feats or 'N/A'}\n\n"
        "Return the report in plain text."
    )

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def _build_message_transformer(text: str, pred: Dict) -> List[Dict]:
    """Generate GPT prompt for Transformer-based model."""
    system_msg = (
        "You are an email-security assistant. "
        "Based on the result from the Transformer-based spam filtering model, "
        "please analyze the result by highlighting the decision and explaining the attention matrix used by the model."
        f"Note that the model is: Transformer. Please use the model name data to analyze the result."
    )

    # Convert attention matrix to a readable string format
    attention_matrix_str = str(pred.get("attention_matrix", "N/A"))

    user_msg = (
        f"INPUT:\n{text}\n\n"
        f"MODEL VERDICT:\n"
        f"  label: {pred['label']}\n"
        f"  attention_matrix: {attention_matrix_str}\n\n"
        "Return the report in plain text."
    )

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def _build_messages(text: str, pred: Dict, model_name: str) -> List[Dict]:
    # Check for the model name and call the appropriate function
    if model_name.lower() == "naive_bayes":
        return _build_message_NaiveBayes(text, pred)
    elif model_name.lower() == "transformer":
        return _build_message_transformer(text, pred)
    else:
        raise ValueError(f"Unsupported model name: {model_name}. Supported models are 'naive_bayes' and 'transformer'.")


def create_summary(text: str, pred: Dict, model_name) -> str:
    try:
        client = _get_client()

        messages = _build_messages(text, pred, model_name)

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.3,
            max_tokens=1000,
        )

        return response.choices[0].message.content.strip()

    except Exception as exc:
        raise LLMError(str(exc)) from exc
