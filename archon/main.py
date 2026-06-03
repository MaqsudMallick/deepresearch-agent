"""Main entry point for Archon agent."""

import asyncio
import sys
from pathlib import Path

# Add parent to path for development
sys.path.insert(0, str(Path(__file__).parent.parent))

from archon.core.agent import create_agent
from archon.infrastructure.config import get_settings
from archon.infrastructure.observability import configure_logging


async def main(objective: str | None = None) -> None:
    """Run the Archon agent."""
    settings = get_settings()
    configure_logging(settings.log_level.value, settings.log_json)

    if objective is None:
        objective = input("Enter research objective: ")

    print(f"\n=== Archon Research Agent ===")
    print(f"Objective: {objective}\n")

    agent = create_agent()
    print(agent.describe())
    print("\nStarting research...\n")

    result = await agent.run(objective)

    print("\n=== Research Complete ===")
    print(f"Tool calls: {result.get('tool_calls', 0)}")
    print(f"Iterations: {result.get('iteration', 0)}")
    print(f"Findings: {len(result.get('findings', []))}")

    findings = result.get("findings", [])
    if findings:
        print("\n--- Key Findings ---")
        for i, finding in enumerate(findings[:5], 1):
            content = finding.content if hasattr(finding, "content") else str(finding)
            print(f"{i}. {content[:200]}...")


if __name__ == "__main__":
    objective = sys.argv[1] if len(sys.argv) > 1 else None
    asyncio.run(main(objective))
