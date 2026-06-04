"""Tests for AgentFlow memory and tools."""

import os
import tempfile
import pytest

from agentflow.memory.short_term import ShortTermMemory
from agentflow.memory.long_term import LongTermMemory
from agentflow.tools.registry import ToolRegistry, FunctionTool, BaseTool
from agentflow.tools.builtins import CalculatorTool, FileTool, WebSearchTool, TimerTool


# ── ShortTermMemory ───────────────────────────────────────────────────

class TestShortTermMemory:
    def test_store_and_recall(self):
        mem = ShortTermMemory(capacity=10)
        mem.store({"key": "value"})
        assert len(mem) == 1
        recent = mem.recall_recent(1)
        assert recent[0]["data"] == {"key": "value"}

    def test_capacity_eviction(self):
        mem = ShortTermMemory(capacity=3)
        for i in range(5):
            mem.store(i)
        assert len(mem) == 3
        assert mem.recall_recent(3)[0]["data"] == 2  # oldest kept

    def test_search(self):
        mem = ShortTermMemory()
        mem.store("the quick brown fox")
        mem.store("lazy dog")
        hits = mem.search("quick")
        assert len(hits) == 1

    def test_clear(self):
        mem = ShortTermMemory()
        mem.store("x")
        mem.clear()
        assert len(mem) == 0

    def test_summary_not_empty(self):
        mem = ShortTermMemory()
        mem.store("hello")
        assert "hello" in mem.summary()


# ── LongTermMemory ────────────────────────────────────────────────────

class TestLongTermMemory:
    def setup_method(self):
        self._tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False)
        self._tmp.close()
        self.mem = LongTermMemory(path=self._tmp.name)

    def teardown_method(self):
        os.unlink(self._tmp.name)

    def test_store_and_recall(self):
        eid = self.mem.store({"msg": "hello"})
        assert len(eid) == 36  # UUID
        assert len(self.mem) == 1

    def test_search(self):
        self.mem.store("Python is great", tags=["coding"])
        self.mem.store("I love pizza")
        hits = self.mem.search("Python")
        assert len(hits) == 1
        assert "Python" in str(hits[0]["data"])

    def test_tag_filter(self):
        self.mem.store("entry A", tags=["coding"])
        self.mem.store("entry B", tags=["food"])
        hits = self.mem.search("entry", tags=["coding"])
        assert len(hits) == 1

    def test_delete(self):
        eid = self.mem.store("to be deleted")
        assert self.mem.delete(eid) is True
        assert len(self.mem) == 0

    def test_clear(self):
        for i in range(5):
            self.mem.store(i)
        self.mem.clear()
        assert len(self.mem) == 0

    def test_persistence(self):
        self.mem.store("persistent value")
        mem2 = LongTermMemory(path=self._tmp.name)
        assert len(mem2) == 1


# ── ToolRegistry ──────────────────────────────────────────────────────

class TestToolRegistry:
    def test_register_and_get(self):
        registry = ToolRegistry()
        tool = FunctionTool("greet", lambda **kw: "hello", keywords=["greet"])
        registry.register(tool)
        assert registry.get("greet") is tool

    def test_execute(self):
        registry = ToolRegistry()
        registry.register_function("add", lambda x, y, **_: x + y)
        result = registry.execute("add", x=2, y=3)
        assert result == 5

    def test_search(self):
        registry = ToolRegistry()
        registry.register_function("search_web", lambda **_: "results", keywords=["search", "web"])
        hits = registry.search("web")
        assert len(hits) == 1

    def test_decorator(self):
        registry = ToolRegistry()

        @registry.tool("mul", keywords=["multiply"])
        def mul(a, b, **_):
            return a * b

        assert registry.get("mul") is not None
        assert registry.execute("mul", a=3, b=4) == 12

    def test_unregister(self):
        registry = ToolRegistry()
        registry.register_function("tmp", lambda **_: None)
        assert registry.unregister("tmp") is True
        assert registry.get("tmp") is None


# ── Built-in Tools ────────────────────────────────────────────────────

class TestCalculatorTool:
    def setup_method(self):
        self.tool = CalculatorTool()

    def test_basic_arithmetic(self):
        assert self.tool.execute(expression="2 + 2") == 4.0
        assert self.tool.execute(expression="10 / 4") == 2.5

    def test_math_functions(self):
        import math
        assert self.tool.execute(expression="sqrt(16)") == 4.0
        assert abs(self.tool.execute(expression="pi") - math.pi) < 1e-9

    def test_power(self):
        assert self.tool.execute(expression="2 ** 10") == 1024.0

    def test_invalid_expression_raises(self):
        with pytest.raises(ValueError):
            self.tool.execute(expression="import os")


class TestFileTool:
    def setup_method(self):
        self._dir = tempfile.mkdtemp()
        self.tool = FileTool(base_dir=self._dir)

    def test_write_and_read(self):
        self.tool.execute(action="write", path="test.txt", content="hello world")
        content = self.tool.execute(action="read", path="test.txt")
        assert content == "hello world"

    def test_list(self):
        self.tool.execute(action="write", path="a.txt", content="a")
        self.tool.execute(action="write", path="b.txt", content="b")
        files = self.tool.execute(action="list")
        assert "a.txt" in files
        assert "b.txt" in files

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            self.tool.execute(action="read", path="nonexistent.txt")

    def test_unknown_action_raises(self):
        with pytest.raises(ValueError):
            self.tool.execute(action="explode")


class TestTimerTool:
    def test_start_stop(self):
        import time
        timer = TimerTool()
        timer.execute(action="start", label="t1")
        time.sleep(0.05)
        elapsed = timer.execute(action="stop", label="t1")
        assert elapsed >= 0.04

    def test_stop_without_start_raises(self):
        timer = TimerTool()
        with pytest.raises(KeyError):
            timer.execute(action="stop", label="ghost")
