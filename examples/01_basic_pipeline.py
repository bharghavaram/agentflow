"""
Example 1 — Basic Sequential Pipeline
======================================
Demonstrates a three-agent Planner → Executor → Critic pipeline.
No external LLM is required; the executor uses a stub response.

Run:
    python examples/01_basic_pipeline.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agentflow.agents.planner import PlannerAgent
from agentflow.agents.executor import ExecutorAgent
from agentflow.agents.critic import CriticAgent
from agentflow.orchestrator.pipeline import AgentPipeline
from agentflow.memory.short_term import ShortTermMemory


def main():
    print("=" * 60)
    print("AgentFlow — Example 1: Basic Sequential Pipeline")
    print("=" * 60)

    # 1. Shared memory
    memory = ShortTermMemory(capacity=20)

    # 2. Build agents
    planner = PlannerAgent(
        name="Planner",
        strategy="sequential",
        verbose=True,
    )

    executor = ExecutorAgent(
        name="Executor",
        mode="tool",   # falls back to stub when no tools attached
        memory=memory,
        verbose=True,
    )

    critic = CriticAgent(
        name="Critic",
        mode="heuristic",
        pass_threshold=0.5,
        verbose=True,
    )

    # 3. Assemble pipeline
    pipeline = AgentPipeline(
        name="ResearchPipeline",
        agents=[planner, executor, critic],
        mode="plan_execute",
        stop_on_failure=False,
    )

    # 4. Run
    goal = "Research and summarise the latest advances in multi-agent AI systems"
    print(f"\nGoal: {goal}\n")

    run = pipeline.run(goal)

    # 5. Report
    print("\n── Pipeline Run Summary ──")
    print(f"  Success     : {run.success}")
    print(f"  Total time  : {run.total_time:.3f}s")
    print(f"  Steps taken : {len(run.steps)}")

    for i, step in enumerate(run.steps, 1):
        status = "✓" if step["success"] else "✗"
        print(f"  [{status}] Step {i} ({step['agent']}): {step['output_preview'][:80]}")

    if run.error:
        print(f"\n  Error: {run.error}")

    print("\n── Memory Snapshot ──")
    print(memory.summary())
    print()


if __name__ == "__main__":
    main()
