"""
crewai/crew.py — weather + data analysis rebuilt as a CrewAI multi-agent crew.

CrewAI is designed for *multi-agent* workflows rather than single-agent
tool use. So this example shows the pattern it excels at: multiple specialist
agents collaborating on a task, each with their own role and tools.

What CrewAI provides vs rolling your own in 04_multi_agent/:
  - Agent: declarative role definition (role, goal, backstory, tools, llm)
  - Task: a unit of work assigned to a specific agent with an expected output
  - Crew: orchestrates agent execution order; handles context passing between
    tasks automatically — the output of task N becomes context for task N+1
  - @tool decorator: same idea as LangChain, but in CrewAI's namespace

What it hides:
  - The message loop for each agent
  - Passing results between agents manually
  - Coordinating parallel vs sequential execution

Architecture here:
  researcher (weather tool) → analyst (calculator tool) → final report

Run: python 05_frameworks/crewai/crew.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from dotenv import load_dotenv
load_dotenv()

from crewai import Agent, Task, Crew, Process
from crewai.tools import tool

from shared.client import DEFAULT_MODEL


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool("Weather Lookup")
def get_weather(city: str) -> str:
    """Get the current weather for a city. Returns temperature in Celsius."""
    fake_data = {"london": 12, "new york": 22, "tokyo": 18}
    temp = fake_data.get(city.lower(), 20)
    return f"{city}: {temp}°C, partly cloudy"


@tool("Calculator")
def calculator(expression: str) -> str:
    """Evaluate a simple arithmetic expression. Supports +, -, *, /, **, ()."""
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return "Error: only basic arithmetic allowed"
    try:
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error: {e}"


# ---------------------------------------------------------------------------
# Agents — each agent has a role, a goal, and a backstory.
# The backstory shapes the system prompt CrewAI sends to the LLM.
# ---------------------------------------------------------------------------
researcher = Agent(
    role="Weather Researcher",
    goal="Gather accurate weather data for the requested cities",
    backstory=(
        "You are a meticulous data gatherer who always fetches weather "
        "information before drawing any conclusions."
    ),
    tools=[get_weather],
    llm=f"anthropic/{DEFAULT_MODEL}",
    verbose=True,
)

analyst = Agent(
    role="Data Analyst",
    goal="Perform calculations and produce a clear summary from weather data",
    backstory=(
        "You are an analytical thinker who uses precise arithmetic to "
        "derive insights from raw data."
    ),
    tools=[calculator],
    llm=f"anthropic/{DEFAULT_MODEL}",
    verbose=True,
)


# ---------------------------------------------------------------------------
# Tasks — each task specifies what to do, who does it, and what output to
# expect.  CrewAI automatically feeds the output of earlier tasks as context
# into later ones when process=Process.sequential.
# ---------------------------------------------------------------------------
def build_crew(cities: list[str]) -> Crew:
    city_list = ", ".join(cities)

    gather_weather = Task(
        description=f"Fetch the current weather for these cities: {city_list}. Report each city's temperature.",
        expected_output=f"A list of temperatures in Celsius for: {city_list}",
        agent=researcher,
    )

    analyse_weather = Task(
        description=(
            "Using the weather data from the previous task, calculate: "
            "(1) the average temperature across all cities, "
            "(2) the difference between the hottest and coldest city. "
            "Show your arithmetic."
        ),
        expected_output="Average temperature, temperature range, and a one-sentence recommendation.",
        agent=analyst,
        context=[gather_weather],
    )

    return Crew(
        agents=[researcher, analyst],
        tasks=[gather_weather, analyse_weather],
        process=Process.sequential,
        verbose=True,
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cities = ["London", "New York", "Tokyo"]
    print(f"Analysing weather for: {', '.join(cities)}\n")

    crew = build_crew(cities)
    result = crew.kickoff()

    print("\n" + "=" * 60)
    print("CREW RESULT:")
    print(result)
