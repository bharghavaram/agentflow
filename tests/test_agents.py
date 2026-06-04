"""Tests for AgentFlow agents."""

import pytest
from agentflow.agents.base import BaseAgent, AgentMessage, AgentResult
from agentflow.agents.planner import PlannerAgent, Plan
from agentflow.agents.executor import ExecutorAgent
from agentflow.agents.critic import CriticAgent, CriticReport


# ── Fixtures ──────────────────────────────────────────────────────────

class EchoAgent(BaseAgent):
    """Minimal concrete agent that echoes its task."""
    def run(self, task, context=None):
        return AgentResult(
            success=True, output=f"echo:{task}",
            agent_id=self.id, agent_name=self.name,
        )


class FailAgent(BaseAgent):
    """Agent that always raises."""
    def run(self, task, context=None):
        raise RuntimeError("intentional failure")


# ── BaseAgent ─────────────────────────────────────────────────────────

class TestBaseAgent:
    def test_init(self):
        agent = EchoAgent(name="Test")
        assert agent.name == "Test"
        assert len(agent.id) == 36  # UUID format

    def test_execute_success(self):
        agent = EchoAgent(name="Echo")
        result = agent.execute("hello")
        assert result.success
        assert result.output == "echo:hello"

    def test_execute_retries_on_failure(self):
        agent = FailAgent(name="Fail", max_retries=3)
        result = agent.execute("task")
        assert not result.success
        assert "intentional failure" in result.error

    def test_messaging(self):
        agent = EchoAgent(name="A")
        msg = agent.send_message("B", "hello")
        assert msg.sender == "A"
        assert msg.receiver == "B"
        agent.receive_message(msg)
        assert len(agent.get_inbox()) == 1
        agent.clear_inbox()
        assert len(agent.get_inbox()) == 0

    def test_state(self):
        agent = EchoAgent(name="S")
        agent.set_state("key", 42)
        assert agent.get_state("key") == 42
        assert agent.get_state("missing", "default") == "default"
        agent.reset_state()
        assert agent.get_state("key") is None


# ── PlannerAgent ──────────────────────────────────────────────────────

class TestPlannerAgent:
    def test_sequential_plan(self):
        planner = PlannerAgent(name="P", strategy="sequential")
        result = planner.execute("Build a web app")
        assert result.success
        plan: Plan = result.output
        assert isinstance(plan, Plan)
        assert len(plan.steps) > 0

    def test_dependency_plan(self):
        planner = PlannerAgent(name="P", strategy="dependency")
        result = planner.execute("Research machine learning")
        assert result.success

    def test_plan_navigation(self):
        planner = PlannerAgent(name="P")
        result = planner.execute("Create a report")
        plan: Plan = result.output
        first = plan.next_step()
        assert first is not None
        assert "id" in first
        assert not plan.is_complete() or len(plan.steps) == 1


# ── ExecutorAgent ─────────────────────────────────────────────────────

class TestExecutorAgent:
    def test_stub_execution(self):
        executor = ExecutorAgent(name="E", mode="tool")
        result = executor.execute("Do something")
        assert result.success
        assert result.output is not None

    def test_custom_handler(self):
        def handler(task, ctx):
            return f"handled:{task}"

        executor = ExecutorAgent(name="E", custom_handler=handler)
        result = executor.execute("my_task")
        assert result.success
        assert result.output == "handled:my_task"

    def test_failure_returns_error_result(self):
        def bad_handler(task, ctx):
            raise ValueError("boom")

        executor = ExecutorAgent(name="E", custom_handler=bad_handler, max_retries=1)
        result = executor.execute("task")
        assert not result.success
        assert "boom" in result.error


# ── CriticAgent ───────────────────────────────────────────────────────

class TestCriticAgent:
    def test_empty_output_fails(self):
        critic = CriticAgent(name="C")
        result = critic.execute({"task": "summarise", "output": ""})
        assert result.success  # critic itself succeeded
        report: CriticReport = result.output
        assert not report.passed
        assert report.score == 0.0
        assert report.should_retry

    def test_good_output_passes(self):
        critic = CriticAgent(name="C", pass_threshold=0.5)
        good_output = "This is a detailed and relevant summary of the research topic."
        result = critic.execute({"task": "summarise research", "output": good_output})
        assert result.success
        report: CriticReport = result.output
        assert report.passed
        assert report.score >= 0.5

    def test_error_output_flagged(self):
        critic = CriticAgent(name="C")
        result = critic.execute({"task": "run script", "output": "Error: Traceback (most recent call last)"})
        report: CriticReport = result.output
        assert report.score < 0.7

    def test_custom_scorer(self):
        def always_one(task, output, ctx):
            return 1.0

        critic = CriticAgent(name="C", mode="custom", scoring_fn=always_one, pass_threshold=0.9)
        result = critic.execute({"task": "anything", "output": "x"})
        report: CriticReport = result.output
        assert report.passed
        assert report.score == 1.0
