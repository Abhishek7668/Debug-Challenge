from typing import Dict, Any, Optional
import os
import json
import uuid
import logging
import re

from dotenv import load_dotenv

from agents import build_llm, build_financial_extraction_agent
from tools import clean_pdf_text


load_dotenv()
logger = logging.getLogger(__name__)


def _save_output(path: str, result: Dict[str, Any]) -> None:
    """Persist analysis JSON under outputs/ (useful for debugging/submission)."""
    os.makedirs("outputs", exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    filename = f"{base}_{uuid.uuid4().hex[:8]}.json"
    full_path = os.path.join("outputs", filename)
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


_NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _extract_number_fragment(text: str) -> Optional[float]:
    m = _NUMBER_RE.search(text)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def parse_amount(text: Optional[str]) -> Optional[float]:
    """Parse amounts like '$24.9B', '24.9 billion', '1,234.5M' into base units."""
    if text is None:
        return None
    t = str(text).lower().replace("usd", "").replace("$", "").strip()
    m = _NUMBER_RE.search(t)
    if not m:
        return None
    base = float(m.group(0).replace(",", ""))
    if any(s in t for s in ["billion", "bn", " b "]):
        return base * 1e9
    if any(s in t for s in ["million", "mn", " m "]):
        return base * 1e6
    return base


def parse_percent(text: Optional[str]) -> Optional[float]:
    if text is None:
        return None
    return _extract_number_fragment(str(text))


def parse_number(text: Optional[str]) -> Optional[float]:
    if text is None:
        return None
    return _extract_number_fragment(str(text))


def _compute_profit_margin(revenue: Optional[float], net_income: Optional[float]) -> Optional[float]:
    if not revenue or revenue == 0 or net_income is None:
        return None
    return (net_income / revenue) * 100.0


def _classify_growth(revenue_yoy: Optional[float]) -> str:
    if revenue_yoy is None:
        return "neutral"
    if revenue_yoy > 10:
        return "positive"
    if revenue_yoy < 0:
        return "negative"
    return "neutral"


def _classify_financial_health(revenue_yoy: Optional[float],
                               profit_margin: Optional[float],
                               debt: Optional[float],
                               cash: Optional[float]) -> str:
    score = 0.0
    if revenue_yoy is not None:
        score += revenue_yoy / 10.0
    if profit_margin is not None:
        score += profit_margin / 10.0
    if debt is not None and cash is not None:
        if cash > debt:
            score += 2.0
        else:
            score -= 2.0
    if score >= 4:
        return "strong"
    if score <= 0:
        return "weak"
    return "moderate"


def _classify_risk(fin_health: str, revenue_yoy: Optional[float]) -> str:
    if fin_health == "strong" and (revenue_yoy or 0) > 5:
        return "low"
    if fin_health == "weak" or (revenue_yoy is not None and revenue_yoy < 0):
        return "high"
    return "medium"


def _derive_investment_decision(fin_health: str,
                                growth_trend: str,
                                risk_level: str) -> Dict[str, Any]:
    if fin_health == "strong" and growth_trend == "positive" and risk_level in ("low", "medium"):
        recommendation = "Buy"
        confidence = 80.0 if risk_level == "medium" else 90.0
    elif fin_health == "weak" or risk_level == "high":
        recommendation = "Sell"
        confidence = 75.0
    else:
        recommendation = "Hold"
        confidence = 65.0

    rationale = (
        f"Financial health={fin_health}, growth_trend={growth_trend}, risk_level={risk_level}."
    )

    return {
        "recommendation": recommendation,
        "confidence_score": confidence,
        "rationale": rationale,
    }


def _build_extraction_task(cleaned_text: str):
    from crewai import Task
    llm = build_llm()
    agent = build_financial_extraction_agent(llm)

    description = f"""
You are given cleaned text from a financial PDF (e.g., 'TSLA-Q2-2025-Update.pdf'):

<document>
{cleaned_text}
</document>

Your job is to extract ONLY the following information and return STRICT JSON ONLY:

REQUIRED JSON SCHEMA (exact keys):

{{
  "company": "string",
  "reporting_period": "string",
  "metrics": {{
    "revenue": number | null,
    "revenue_yoy_percent": number | null,
    "net_income": number | null,
    "eps": number | null,
    "free_cash_flow": number | null,
    "gross_margin_percent": number | null,
    "debt": number | null,
    "cash": number | null,
    "deliveries": number | null
  }},
  "derived_metrics": {{
    "profit_margin_percent": null
  }},
  "analysis": {{
    "growth_trend": "neutral",
    "financial_health": "moderate",
    "risk_level": "medium"
  }},
  "investment_decision": {{
    "recommendation": "Hold",
    "confidence_score": 50,
    "rationale": ""
  }}
}}

RULES:

1. Parsing numbers
   - Convert currency to base units:
     - "$24.9B" or "24.9 billion" -> 24900000000
     - "$1.5M" or "1.5 million"   -> 1500000
   - Remove commas and symbols before turning into a number.
   - Percentages:
     - "18.2%" -> 18.2
   - Deliveries:
     - Use plain number of units (e.g., "466,000" -> 466000).

2. Missing data
   - If you cannot confidently find a value in the text, set that field to null.
   - Do NOT invent values.
   - Do NOT use placeholders like 0 or 1 unless the document explicitly says so.

3. Text fields
   - "company": e.g., "Tesla"
   - "reporting_period": e.g., "Q2 2025" or "FY 2024"

4. No reasoning here
   - For "derived_metrics", "analysis", and "investment_decision":
     - Use the NEUTRAL defaults shown in the schema above.
     - They will be overwritten later by a deterministic backend layer.

5. Output format
   - Respond with a SINGLE JSON object only.
   - No markdown, no backticks, no comments, no explanation.
   - Ensure it is valid JSON that Python's json.loads() can parse.
"""

    return Task(
        description=description,
        expected_output="A SINGLE valid JSON object matching the schema above.",
        agent=agent,
        async_execution=False,
    )


def _run_extraction_crew(pdf_path: str) -> Dict[str, Any]:
    """Run CrewAI extraction with JSON validation and a single retry on invalid JSON."""
    from crewai import Crew, Process
    cleaned = clean_pdf_text(pdf_path)
    extraction_task = _build_extraction_task(cleaned)

    crew = Crew(
        agents=[extraction_task.agent],
        tasks=[extraction_task],
        process=Process.sequential,
        verbose=False,
    )

    raw = crew.kickoff()
    text = raw if isinstance(raw, str) else getattr(raw, "raw", str(raw))

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        logger.error("ExtractionAgent returned invalid JSON. Retrying once...")
        extraction_task.description += (
            "\n\nREMINDER: The previous response was invalid JSON. "
            "Now you MUST return a SINGLE valid JSON object only, matching the schema."
        )
        raw2 = crew.kickoff()
        text2 = raw2 if isinstance(raw2, str) else getattr(raw2, "raw", str(raw2))
        return json.loads(text2)


def analyze_financial_document(path: str, query: str) -> Dict[str, Any]:
    """Main entry used by FastAPI. Returns STRICT JSON in the required schema."""
    extracted = _run_extraction_crew(path)

    company = extracted.get("company")
    reporting_period = extracted.get("reporting_period")
    m = extracted.get("metrics", {}) or {}

    revenue = parse_amount(m.get("revenue")) if m.get("revenue") is not None else None
    revenue_yoy = parse_percent(m.get("revenue_yoy_percent")) if m.get("revenue_yoy_percent") is not None else None
    net_income = parse_amount(m.get("net_income")) if m.get("net_income") is not None else None
    eps = parse_number(m.get("eps")) if m.get("eps") is not None else None
    fcf = parse_amount(m.get("free_cash_flow")) if m.get("free_cash_flow") is not None else None
    gross_margin = parse_percent(m.get("gross_margin_percent")) if m.get("gross_margin_percent") is not None else None
    debt = parse_amount(m.get("debt")) if m.get("debt") is not None else None
    cash = parse_amount(m.get("cash")) if m.get("cash") is not None else None
    deliveries = parse_number(m.get("deliveries")) if m.get("deliveries") is not None else None

    # Simple backend company fallback (e.g., detect TSLA in header)
    if not company:
        try:
            head_text = clean_pdf_text(path, max_chars=2000).lower()
            if "tesla" in head_text:
                company = "Tesla"
        except Exception:
            pass

    profit_margin = _compute_profit_margin(revenue, net_income)
    growth_trend = _classify_growth(revenue_yoy)
    fin_health = _classify_financial_health(revenue_yoy, profit_margin, debt, cash)
    risk_level = _classify_risk(fin_health, revenue_yoy)
    decision = _derive_investment_decision(fin_health, growth_trend, risk_level)

    result: Dict[str, Any] = {
        "company": company,
        "reporting_period": reporting_period,
        "metrics": {
            "revenue": revenue,
            "revenue_yoy_percent": revenue_yoy,
            "net_income": net_income,
            "eps": eps,
            "free_cash_flow": fcf,
            "gross_margin_percent": gross_margin,
            "debt": debt,
            "cash": cash,
            "deliveries": deliveries,
        },
        "derived_metrics": {
            "profit_margin_percent": profit_margin,
        },
        "analysis": {
            "growth_trend": growth_trend,
            "financial_health": fin_health,
            "risk_level": risk_level,
        },
        "investment_decision": decision,
    }

    _save_output(path, result)
    return result