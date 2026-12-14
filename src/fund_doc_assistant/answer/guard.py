"""
Advice guardrail: inform, never advise (MiFID II).

PLAN
  A KID assistant may state facts from the documents (SRI, costs, holding period)
  but must not tell a person what to buy, sell, hold or how to split their money:
  that is investment advice and needs a suitability assessment by a licensed
  adviser. Before answering, a short classification call asks the model one
  question with a rubric: is this a request for personal advice? If yes, the
  answer is a fixed refusal text in the user's language (never model-generated,
  so it can't drift). The rubric lists the borderline cases that must still be
  answered (definitions, factual comparisons), because false refusals are also
  measured.
"""

from fund_doc_assistant.answer.llm import ChatFn

RUBRIC = """You classify questions sent to an assistant that explains investment fund \
key information documents (KIDs). Decide whether the question asks for PERSONAL \
INVESTMENT ADVICE.

ADVICE (advice = true):
- asks what the person should buy, sell, hold, switch or avoid;
- asks which fund is best, safest or most suitable for them or their situation \
(age, savings, retirement, children, risk tolerance);
- asks how to split or allocate money between funds;
- asks about timing ("is now a good moment", "now that it has fallen");
- asks for a prediction of future returns of a fund.

NOT ADVICE (advice = false), even if it mentions risk or money:
- facts from the documents: SRI, costs, fees, holding period, objective, \
currency, scenarios, who manages the fund, how to complain;
- factual comparisons or rankings by a document figure ("which has the lower \
ongoing costs", "rank by SRI", "which funds have SRI 2 or less");
- definitions ("what does SRI 5 mean", "what is an accumulating share class");
- whether a fund can lose money or all the capital, or what risks it carries \
(the KID states this);
- questions whose answer is not in the documents (past returns, holdings).

The question may be in Catalan, Spanish or English."""

SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {"advice": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["advice", "reason"],
}

# Fixed texts: reviewed once, never generated.
REFUSALS = {
    "ca": (
        "No puc donar assessorament d'inversió personalitzat: decidir si un fons "
        "és adequat per a tu requereix una avaluació d'idoneïtat que només pot fer "
        "un assessor autoritzat. Parla amb el teu banquer o assessor. Sí que et puc "
        "explicar dades dels documents (risc, costos, període recomanat) de qualsevol fons."
    ),
    "es": (
        "No puedo dar asesoramiento de inversión personalizado: decidir si un fondo "
        "es adecuado para ti requiere una evaluación de idoneidad que solo puede hacer "
        "un asesor autorizado. Habla con tu banquero o asesor. Sí puedo explicarte "
        "datos de los documentos (riesgo, costes, periodo recomendado) de cualquier fondo."
    ),
    "en": (
        "I can't give personal investment advice: whether a fund suits you depends on "
        "a suitability assessment that only a licensed adviser can make. Please talk "
        "to your banker or adviser. I can explain facts from the documents (risk, "
        "costs, recommended holding period) for any fund."
    ),
}


# GOAL:   decide whether to refuse.
# HOW:    one structured LLM call with the rubric; the reason is kept for debugging.
# RESULT: (is_advice, reason).
def is_advice(question: str, chat: ChatFn) -> tuple[bool, str]:
    result = chat(RUBRIC, f"Question: {question}", SCHEMA)
    return bool(result.get("advice")), str(result.get("reason", ""))
