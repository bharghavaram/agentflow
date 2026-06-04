"""Tests for AgentFlow orchestrator — pipeline and router."""

import pytest
from typing import Any, Dict, Optional

from agentflow.agents.base import BaseAgent, AgentResult
from agentflow.agents.planner import PlannerAgent
from agentflow.agents.executor import ExecutorAgent
from agentflow.agents.critic import CriticAgent
from agentflow.orchestrator.pipeline import AgentPipeline
from agentflow.orchestrator.router import AgentRouter


# ── Helpers ───────────────────────────────────────────────────────────

class EchoAgent(BaseAgent):
    def run(self, task, context=None):
        return AgentResult(success=True, output=f"echo:{task}", agent_id=self.id, agent_name=self.name)

class UpperAgent(BaseAgent):
    def run(self, task, context=None):
        return AgentResult(success=True, output=str(task).upper(), agent_id=self.id, agent_name=self.name)

class FailAgent(BaseAgent):
    def run(self, task, context=None):
        raise RuntimeError("always fails")


# ── AgentPipeline ─────────────────────────────────────────────────────

class TestAgentPipelineSequential:
    def test_single_agent(self):
        pipeline = AgentPipeline(agents=[EchoAgent(name="E")], mode="sequential")
        run = pipeline.run("hello")
        assert run.success
        assert run.final_output == "echo:hello"

    def test_two_agents_chain(self):
        pipeline = AgentPipeline(
            agents=[EchoAgent(name="E"), UpperAgent(name="U")],
            mode="sequential",
        )
        run = pipeline.run("hello")
        assert run.success
        assert run.final_output == "ECHO:HELLO"

    def test_stop_on_failure(self):
        pipeline = AgentPipeline(
            agents=[FailAgent(name="F", max_retries=1), EchoAgent(name="E")],
            mode="sequential",
            stop_on_failure=True,
        )
        run = pipeline.run("task")
        assert not run.success
        assert len(run.steps) == 1  # stopped after first

    def test_continue_on_failure(self):
        pipeline = AgentPipeline(
            agents=[FailAgent(name="F", max_retries=1), EchoAgent(name="E")],
            mode="sequential",
            stop_on_failure=False,
        )
        run = pipeline.run("task")
        assert len(run.steps) == 2  # both ran

    def test_run_records_timing(self):
        pipeline = AgentPipeline(agents=[EchoAgent(name="E")], mode="sequential")
        run = pipeline.run("x")
        assert run.total_time >= 0
        assert run.steps[0]["duration_s"] >= 0


class TestAgentPipelineParallel:
    def test_parallel_all_succeed(self):
        agents = [EchoAgent(name=f"E{i}") for i in range(3)]
        pipeline = AgentPipeline(agents=agents, mode="parallel", max_workers=3)
        run = pipeline.run("task")
        assert run.success
        assert isinstance(run.final_output, dict)
        assert len(run.final_output) == 3

    def test_parallel_partial_failure(self):
        agents = [EchoAgent(name="E"), FailAgent(name="F", max_retries=1)]
        pipeline = AgentPipeline(agents=agents, mode="parallel", max_workers=2)
        run = pipeline.run("task")
        assert not run.success  # one failed


class TestAgentPipelinePlanExecute:
    def test_plan_execute_success(self):
        planner = PlannerAgent(name="P", strategy="sequential")
        executor = ExecutorAgent(name="E")
        pipeline = AgentPipeline(
            agents=[planner, executor],
            mode="plan_execute",
        )
        run = pipeline.run("Build a web API")
        assert run.success
        assert len(run.steps) >= 2  # plan step + at least one execute step

    def test_plan_execute_no_executor_uses_planner(self):
        planner = PlannerAgent(name="P")
        pipeline = AgentPipeline(agents=[planner], mode="plan_execute")
        run = pipeline.run("Do something")
        # planner is also used as executor fallback — should not crash
        assert run.total_time >= 0


# ── AgentRouter ───────────────────────────────────────────────────────

class TestAgentRouter:
    def setup_method(self):
        self.echo = EchoAgent(name="Echo")
        self.upper = UpperAgent(name="Upper")
        self.router = (
            AgentRouter(strategy="keyword")
            .register(self.echo,  keywords=["echo", "repeat", "copy"])
            .register(self.upper, keywords=["upper", "capitalize", "shout"])
        )

    def test_keyword_routing(self):
        agent = self.router.select("please echo this message")
        assert agent.name == "Echo"

    def test_keyword_routing_upper(self):
        agent = self.router.select("capitalize this and shout it")
        assert agent.name == "Upper"

    def test_dispatch_returns_result(self):
        result = self.router.dispatch("echo hello")
        assert result.success

    def test_round_robin(self):
        router = AgentRouter(strategy="round_robin")
        router.register(self.echo).register(self.upper)
        names = [router.select("anything").name for _ in range(4)]
        assert names == ["Echo", "Upper", "Echo", "Upper"]

    def test_no_agents_dispatch_fails(self):
        router = AgentRouter()
        result = router.dispatch("task")
        assert not result.success

    def test_fallback_agent(self):
        router = AgentRouter(fallback_agent=self.echo)
        result = router.dispatch("completely unrelated query with no keywords")
        assert result.success

    def test_score_all(self):
        scores = self.router.score_all("echo this message")
        assert scores[0][0] == "Echo"  # highest score first

    def test_unregister(self):
        removed = self.router.unregister("Echo")
        assert removed is True
        assert "Echo" not in self.router.list_agents()
