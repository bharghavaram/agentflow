"""
Example 2 — Dynamic Agent Router
==================================
Shows how the AgentRouter automatically selects the best agent
for each task based on keyword matching.

Run:
    python examples/02_agent_router.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agentflow.agents.planner import PlannerAgent
from agentflow.agents.executor import ExecutorAgent
from agentflow.agents.critic import CriticAgent
from agentflow.orchestrator.router import AgentRouter


def main():
    print("=" * 60)
    print("AgentFlow — Example 2: Dynamic Agent Router")
    print("=" * 60)

    # Build agents
    planner  = PlannerAgent(name="Planner")
    executor = ExecutorAgent(name="Executor")
    critic   = CriticAgent(name="Critic")

    # Build router with keyword hints
    router = (
        AgentRouter(strategy="keyword", fallback_agent=executor)
        .register(planner,  keywords=["plan", "goal", "break down", "decompose", "design"])
        .register(executor, keywords=["execute", "run", "build", "implement", "create", "write"])
        .register(critic,   keywords=["review", "evaluate", "check", "critique", "score", "assess"])
    )

    tasks = [
        "Please plan how to build a REST API",
        "Execute the data processing task",
        "Review and evaluate the latest output for quality",
        "Decompose this goal into sub-tasks: launch a blog",
        "Write a Python function to sort a list",
        "Assess the accuracy of the generated content",
    ]

    print()
    for task in tasks:
        selected = router.select(task)
        scores   = router.score_all(task)
        result   = router.dispatch(task)

        print(f"Task    : {task}")
        print(f"Routed  : {selected.name if selected else 'None'}")
        print(f"Scores  : {scores}")
        print(f"Success : {result.success}")
        print()


if __name__ == "__main__":
    main()
