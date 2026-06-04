"""
Example 4 — Parallel Agent Pipeline
=====================================
Runs multiple specialist agents concurrently on the same task,
then aggregates their outputs.

Run:
    python examples/04_parallel_pipeline.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agentflow.agents.base import BaseAgent, AgentResult
from agentflow.orchestrator.pipeline import AgentPipeline
from typing import Any, Dict, Optional
import time


# ── Specialist agents (lightweight stubs) ───────────────────────────

class SummaryAgent(BaseAgent):
    def run(self, task: Any, context: Optional[Dict] = None) -> AgentResult:
        time.sleep(0.05)  # simulate work
        output = f"[Summary] Key points extracted from: '{str(task)[:50]}'"
        return AgentResult(success=True, output=output, agent_id=self.id, agent_name=self.name)

class SentimentAgent(BaseAgent):
    def run(self, task: Any, context: Optional[Dict] = None) -> AgentResult:
        time.sleep(0.03)
        output = f"[Sentiment] Positive tone detected in: '{str(task)[:40]}'"
        return AgentResult(success=True, output=output, agent_id=self.id, agent_name=self.name)

class KeywordAgent(BaseAgent):
    def run(self, task: Any, context: Optional[Dict] = None) -> AgentResult:
        time.sleep(0.04)
        words = str(task).split()[:5]
        output = f"[Keywords] Top terms: {', '.join(words)}"
        return AgentResult(success=True, output=output, agent_id=self.id, agent_name=self.name)

class FactCheckAgent(BaseAgent):
    def run(self, task: Any, context: Optional[Dict] = None) -> AgentResult:
        time.sleep(0.06)
        output = f"[FactCheck] No factual issues found in: '{str(task)[:40]}'"
        return AgentResult(success=True, output=output, agent_id=self.id, agent_name=self.name)


def main():
    print("=" * 60)
    print("AgentFlow — Example 4: Parallel Agent Pipeline")
    print("=" * 60)

    pipeline = AgentPipeline(
        name="AnalysisPipeline",
        agents=[
            SummaryAgent(name="Summariser"),
            SentimentAgent(name="SentimentAnalyser"),
            KeywordAgent(name="KeywordExtractor"),
            FactCheckAgent(name="FactChecker"),
        ],
        mode="parallel",
        max_workers=4,
    )

    document = (
        "Agentic AI systems are transforming industries by enabling autonomous "
        "decision-making, multi-step task execution, and intelligent tool use. "
        "Recent advances in LLMs have accelerated deployment of these systems."
    )

    print(f"\nDocument (excerpt): {document[:80]}...\n")
    run = pipeline.run(document)

    print("── Parallel Results ──")
    for step in run.steps:
        status = "✓" if step["success"] else "✗"
        print(f"  [{status}] {step['agent']:25s} → {step['output_preview']}")

    print(f"\nTotal wall time  : {run.total_time:.3f}s")
    print(f"All passed       : {run.success}")
    print()


if __name__ == "__main__":
    main()
