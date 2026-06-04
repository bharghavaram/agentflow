"""
Example 3 — Tools & Persistent Memory
=======================================
Demonstrates using built-in tools (calculator, file) with an
ExecutorAgent, plus persisting results to LongTermMemory.

Run:
    python examples/03_tools_and_memory.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agentflow.agents.executor import ExecutorAgent
from agentflow.tools.builtins import CalculatorTool, FileTool
from agentflow.memory.long_term import LongTermMemory


def main():
    print("=" * 60)
    print("AgentFlow — Example 3: Tools & Persistent Memory")
    print("=" * 60)

    # Persistent memory stored in /tmp
    memory = LongTermMemory(path="/tmp/agentflow_demo.jsonl")

    # Tools
    calc = CalculatorTool()
    files = FileTool(base_dir="/tmp/agentflow_files")

    # Executor with tools
    executor = ExecutorAgent(
        name="ToolExecutor",
        mode="tool",
        tools=[calc, files],
        memory=memory,
    )

    # --- Calculator ---
    print("\n1. Calculator tool")
    for expr in ["2 ** 10", "sqrt(256)", "pi * 5 ** 2"]:
        result = calc.execute(expression=expr)
        print(f"   {expr:20s} = {result}")
        memory.store({"tool": "calculator", "expr": expr, "result": result})

    # --- File tool ---
    print("\n2. File tool")
    files.execute(action="write", path="hello.txt", content="AgentFlow is running!\nLine 2.")
    content = files.execute(action="read", path="hello.txt")
    print(f"   Written and read back:\n   {content}")

    listing = files.execute(action="list")
    print(f"   Files: {listing}")
    memory.store({"tool": "file", "action": "write", "path": "hello.txt"})

    # --- Memory recall ---
    print("\n3. Long-term memory")
    print(f"   Total records: {len(memory)}")
    recent = memory.recall_recent(3)
    for r in recent:
        print(f"   [{r['timestamp']}] {r['data']}")

    hits = memory.search("calculator")
    print(f"\n   Search 'calculator' → {len(hits)} hit(s)")

    print()


if __name__ == "__main__":
    main()
