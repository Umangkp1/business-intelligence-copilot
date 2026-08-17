"""
llm_service.py
---------------
Single isolated module responsible for talking to an OpenAI-compatible LLM
API. Kept deliberately small: build a context string from the dataset +
analytics, send one chat completion request, return the text.

If no API key is configured, `ask_copilot` falls back to a simple rule-based
answer generator (`_fallback_answer`) so the app still works end-to-end
without any external credentials - handy for demos and interviews.
"""

import os
import json
import urllib.request

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def _build_context(kpis: dict, insights: list, top_products: list, top_regions: list) -> str:
    return f"""
You are a business intelligence analyst. Answer the user's question using ONLY
the data below. Be concise, include concrete numbers, and end with one
actionable recommendation.

KPIs: {json.dumps(kpis)}
Existing insights: {insights}
Top products by revenue: {top_products}
Top regions by revenue: {top_regions}
""".strip()


def _call_openai_compatible_api(system_prompt: str, question: str) -> str:
    payload = json.dumps({
        "model": OPENAI_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        "max_tokens": 400,
        "temperature": 0.3,
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{OPENAI_BASE_URL}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {OPENAI_API_KEY}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read())
    return body["choices"][0]["message"]["content"]


def _fallback_answer(question: str, kpis: dict, insights: list, top_products: list, top_regions: list) -> str:
    """Rule-based fallback so the Copilot works without an API key."""
    q = question.lower()

    if "region" in q and top_regions:
        best = top_regions[0]
        return (
            f"The best-performing region is **{best['name']}** with "
            f"${best['value']:,.2f} in revenue.\n\n"
            f"Recommendation: consider allocating more marketing spend to "
            f"{best['name']} to reinforce its lead, while investigating why "
            f"lower-performing regions are lagging."
        )

    if "product" in q and top_products:
        best = top_products[0]
        return (
            f"**{best['name']}** generated the highest revenue at "
            f"${best['value']:,.2f}.\n\n"
            f"Recommendation: ensure sufficient inventory of {best['name']} "
            f"and consider bundling it with slower-moving products."
        )

    if "trend" in q or "monthly" in q:
        return (
            f"Overall revenue is ${kpis.get('total_revenue', 0):,.2f} across "
            f"{kpis.get('total_orders', 0)} orders, with month-over-month "
            f"growth of {kpis.get('growth_pct', 0)}%.\n\n"
            f"Recommendation: check the Revenue Trend chart on the dashboard "
            f"for the exact monthly shape."
        )

    if "predict" in q or "forecast" in q or "next month" in q:
        return (
            "For a statistical forecast, head to the Predictions page, "
            "choose Revenue as the target column, and train a model - "
            "it will return a projected next-period value with accuracy "
            "metrics (MAE, RMSE, R²)."
        )

    if "declin" in q or "drop" in q or "why" in q:
        direction = "declined" if kpis.get("growth_pct", 0) < 0 else "did not decline"
        return (
            f"Revenue {direction} {abs(kpis.get('growth_pct', 0))}% versus the "
            f"prior month. Common drivers include seasonality, fewer orders "
            f"from top customers, or a dip in a specific category/region.\n\n"
            f"Recommendation: check the Anomalies page for unusual orders "
            f"during the period in question."
        )

    # Generic fallback
    bullet_insights = "\n".join(f"- {i}" for i in insights[:4])
    return (
        f"Here's a quick summary based on the current dataset:\n\n"
        f"{bullet_insights}\n\n"
        f"Recommendation: explore the Analytics and Predictions pages for a "
        f"deeper, column-level breakdown."
    )


def ask_copilot(question: str, kpis: dict, insights: list, top_products: list, top_regions: list) -> dict:
    """Main entry point used by the /api/copilot endpoint."""
    if OPENAI_API_KEY:
        try:
            system_prompt = _build_context(kpis, insights, top_products, top_regions)
            answer = _call_openai_compatible_api(system_prompt, question)
            return {"answer": answer, "source": "llm"}
        except Exception as exc:  # network/credential errors -> graceful fallback
            fallback = _fallback_answer(question, kpis, insights, top_products, top_regions)
            return {"answer": fallback, "source": "fallback", "error": str(exc)}

    fallback = _fallback_answer(question, kpis, insights, top_products, top_regions)
    return {"answer": fallback, "source": "fallback"}
