from __future__ import annotations

import json
import os


def explain_with_crew(provider: str, context: dict[str, object]) -> str:
    """Use a CrewAI agent for a cautious explanation of one illustrative model result."""
    try:
        from crewai import Agent, Crew, LLM, Process, Task
    except ImportError as exc:
        raise RuntimeError(
            "CrewAI is not installed. Install the project requirements and try again."
        ) from exc

    if provider == "Gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY in your environment to use Gemini.")
        llm = LLM(
            model=os.getenv("GEMINI_MODEL", "gemini/gemini-2.5-flash"),
            api_key=api_key,
        )
    elif provider == "Ollama":
        model_name = os.getenv("OLLAMA_MODEL", "llama3.2")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        llm = LLM(model=f"ollama/{model_name}", base_url=base_url)
    else:
        raise ValueError("Choose Gemini or Ollama as the explanation provider.")

    analyst = Agent(
        role="Transparent model-result explainer",
        goal="Explain the provided synthetic or user-supplied model output without making a lending decision.",
        backstory=(
            "You explain model behavior for an educational dashboard. You do not approve, "
            "deny, rank, or recommend real loan applicants, and you never infer facts not provided."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    task = Task(
        description=(
            "In 3-5 concise sentences, explain this illustrative result in plain language. "
            "Mention that model confidence is not certainty. Do not make or recommend a real "
            "credit decision, speculate about the person, or claim legal compliance. "
            "Use only these provided values:\n{context}"
        ).format(context=json.dumps(context, ensure_ascii=True, default=str)),
        expected_output="A short, cautious explanation grounded only in the supplied values.",
        agent=analyst,
    )
    crew = Crew(agents=[analyst], tasks=[task], process=Process.sequential, verbose=False)
    return str(crew.kickoff())
