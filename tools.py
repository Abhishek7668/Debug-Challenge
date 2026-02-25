from pathlib import Path
from typing import List, Dict, Optional
import re

from pypdf import PdfReader


def clean_pdf_text(path: str, max_chars: int = 30000) -> str:
    """Load PDF and clean text for LLM consumption."""
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found at path: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages: List[str] = []

    for page in reader.pages:
        raw = page.extract_text() or ""

        # Fix hyphenated line breaks: "rev-\n enue" -> "revenue"
        text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", raw)

        # Normalize newlines
        text = text.replace("\r", "\n")
        text = re.sub(r"\n+", "\n", text)

        cleaned_lines: List[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            # Skip numeric-only or mostly-numeric lines (table artifacts)
            if re.fullmatch(r"[\d\.,%\(\)\-\s]+", stripped):
                continue
            cleaned_lines.append(stripped)

        text = " ".join(cleaned_lines)

        # Remove dotted leaders and bullet chars
        text = re.sub(r"[·•●∙]", " ", text)
        text = re.sub(r"\.{3,}", " ", text)

        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            pages.append(text)

    full = " ".join(pages).strip()
    return full[:max_chars]


def basic_investment_highlights(document_text: str) -> str:
    """Extract high-level investment-relevant hints from plain text."""
    text = document_text.lower()
    hints: List[str] = []

    if "revenue" in text:
        hints.append(
            "- The document reports on revenue; compare growth versus prior periods."
        )
    if "net income" in text or "profit" in text:
        hints.append(
            "- Profitability metrics are discussed (net income / profit); review margins and trends."
        )
    if "cash flow" in text:
        hints.append(
            "- Cash flow information is present; check operating cash flow and free cash flow sustainability."
        )
    if "debt" in text or "leverage" in text:
        hints.append(
            "- Capital structure and debt levels are mentioned; evaluate leverage and interest coverage."
        )
    if "guidance" in text or "outlook" in text:
        hints.append(
            "- Management guidance / outlook is provided; consider assumptions and macro risks."
        )

    if not hints:
        hints.append(
            "- No standard financial keywords were detected; treat this document as primarily qualitative context."
        )

    return "\n".join(hints)


def basic_risk_highlights(document_text: str) -> str:
    """Extract qualitative risk-related hints from plain text."""
    text = document_text.lower()
    risks: List[str] = []

    if "risk" in text or "uncertain" in text or "volatility" in text:
        risks.append(
            "- The document explicitly discusses risks or uncertainty; review the risk factors section in detail."
        )
    if "regulation" in text or "regulatory" in text:
        risks.append(
            "- Regulatory or legal topics are mentioned; assess exposure to regulatory changes."
        )
    if "competition" in text or "competitive" in text:
        risks.append(
            "- Competitive dynamics are described; consider market share and pricing pressure."
        )
    if "liquidity" in text:
        risks.append(
            "- Liquidity is discussed; verify short-term obligations and available credit lines."
        )

    if not risks:
        risks.append(
            "- No explicit risk keywords were found; still perform an independent risk review before acting."
        )

    return "\n".join(risks)


def _first_number_fragment(text: str) -> Optional[str]:
    """Return the first numeric or percentage-like fragment from a line."""
    match = re.search(r"([\$€]?\s?\d[\d,\.]*\s*(million|billion|bn|m|b)?)", text, re.IGNORECASE)
    if match:
        return match.group(0).strip()
    pct = re.search(r"(-?\d+(\.\d+)?)\s*%", text)
    if pct:
        return pct.group(0).strip()
    return None


def _find_line_with_keywords(lines: List[str], *keywords: str) -> Optional[str]:
    for line in lines:
        lower = line.lower()
        if all(k.lower() in lower for k in keywords):
            return line.strip()
    return None


def extract_financial_metrics(document_text: str) -> Dict[str, Optional[str]]:
    """Heuristically extract key metrics like revenue, YoY, EPS, etc. from plain text."""
    lines = [ln.strip() for ln in document_text.splitlines() if ln.strip()]

    # Company & period (very simple heuristics)
    company = None
    period = None
    for line in lines[:10]:
        lower = line.lower()
        if "tesla" in lower and company is None:
            company = "Tesla"
        m_period = re.search(r"(q[1-4]\s+20\d{2})", lower)
        if m_period and period is None:
            period = m_period.group(1).upper()

    revenue_line = _find_line_with_keywords(lines, "total revenue") or _find_line_with_keywords(
        lines, "revenue"
    )
    revenue = _first_number_fragment(revenue_line) if revenue_line else None

    yoy_line = _find_line_with_keywords(lines, "year-over-year") or _find_line_with_keywords(
        lines, "y/y"
    )
    revenue_yoy = _first_number_fragment(yoy_line) if yoy_line else None

    net_income_line = _find_line_with_keywords(lines, "net income") or _find_line_with_keywords(
        lines, "net profit"
    )
    net_income = _first_number_fragment(net_income_line) if net_income_line else None

    eps_line = _find_line_with_keywords(lines, "earnings per share") or _find_line_with_keywords(
        lines, "eps"
    )
    eps_match = None
    if eps_line:
        m = re.search(r"(-?\$?\s?\d+(\.\d+)?)", eps_line)
        if m:
            eps_match = m.group(0).strip()
    eps = eps_match

    fcf_line = _find_line_with_keywords(lines, "free cash flow") or _find_line_with_keywords(
        lines, "f.cf"
    )
    free_cash_flow = _first_number_fragment(fcf_line) if fcf_line else None

    auto_margin_line = _find_line_with_keywords(lines, "automotive gross margin") or _find_line_with_keywords(
        lines, "automotive margin"
    )
    auto_margin = None
    if auto_margin_line:
        m = re.search(r"(-?\d+(\.\d+)?)\s*%", auto_margin_line)
        if m:
            auto_margin = m.group(0).strip()

    debt_line = _find_line_with_keywords(lines, "total debt") or _find_line_with_keywords(
        lines, "debt"
    )
    debt = _first_number_fragment(debt_line) if debt_line else None

    deliveries_line = _find_line_with_keywords(lines, "vehicle deliveries") or _find_line_with_keywords(
        lines, "deliveries"
    )
    deliveries = None
    if deliveries_line:
        m = re.search(r"\d[\d,]*", deliveries_line)
        if m:
            deliveries = m.group(0).strip()

    guidance_lines: List[str] = []
    for line in lines:
        lower = line.lower()
        if any(k in lower for k in ["guidance", "outlook", "we expect", "we anticipate"]):
            guidance_lines.append(line.strip())
    guidance_outlook = " ".join(guidance_lines) if guidance_lines else None

    # Cash (rough)
    cash_line = _find_line_with_keywords(lines, "cash and cash equivalents") or _find_line_with_keywords(
        lines, "total cash"
    )
    if not cash_line:
        cash_line = _find_line_with_keywords(lines, "cash")
    cash = _first_number_fragment(cash_line) if cash_line else None

    return {
        "company": company,
        "period": period,
        "revenue": revenue_line if revenue_line else None,
        "revenue_value": revenue,
        "revenue_yoy_percent": revenue_yoy,
        "net_income": net_income_line if net_income_line else None,
        "net_income_value": net_income,
        "eps": eps,
        "free_cash_flow": free_cash_flow,
        "automotive_margin_percent": auto_margin,
        "debt_levels": debt_line if debt_line else None,
        "debt_value": debt,
        "cash_line": cash_line if cash_line else None,
        "cash_value": cash,
        "deliveries": deliveries,
        "guidance_outlook": guidance_outlook,
    }