import os


def build_llm():
    from crewai import LLM
    """Create the LLM used by CrewAI agents, driven by environment variables."""
    model = os.getenv("MODEL", "openai/gpt-4o-mini")
    temperature = float(os.getenv("TEMPERATURE", "0.1"))
    return LLM(model=model, temperature=temperature, timeout=120)


def build_financial_extraction_agent(llm):
    from crewai import Agent
    """CrewAI agent that extracts ONLY numeric metrics and basic identifiers."""
    return Agent(
        role="FinancialExtractionAgent",
        goal=(
            "Extract clean numeric financial metrics from a noisy financial PDF text and return a SINGLE "
            "STRICT JSON object in the required schema. Never add commentary or extra text."
        ),
        backstory=(
            "You are a precise equity analyst focused exclusively on numbers. "
            "You never guess. If a metric is not present in the text, you set it to null. "
            "You never output anything except the requested JSON object."
        ),
        llm=llm,
        verbose=False,
        memory=False,
        allow_delegation=False,
        max_iter=1,
    )
