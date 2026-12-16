"""
Example: Mistral Vibe as A2A Agent

Expose the Mistral Vibe CLI as an A2A-compatible agent.

Prerequisites:
- Vibe CLI installed: pip install mistral-vibe (or uv tool install mistral-vibe)
- Signed in or MISTRAL_API_KEY set in environment

Security:
    By default auto_approve is disabled; tool calls that would ask for
    approval are denied in a headless run. To approve every tool call in a
    trusted, sandboxed environment only:

        # Option 1: constructor argument
        adapter = VibeAdapter(working_dir=..., auto_approve=True)

        # Option 2: environment variable
        A2A_VIBE_AUTO_APPROVE=1 python examples/vibe_agent.py

Usage:
    python examples/vibe_agent.py
    python examples/vibe_agent.py /path/to/project
    # Agent card at http://localhost:9016/.well-known/agent-card.json
"""

import os
import sys

from a2a_adapter import VibeAdapter, serve_agent

working_dir = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()

adapter = VibeAdapter(
    working_dir=working_dir,
    timeout=600,
    name="Mistral Vibe Agent",
    description="Mistral Vibe CLI coding agent",
    # Uncomment for trusted, sandboxed environments only:
    # auto_approve=True,
)

print("Starting Mistral Vibe A2A agent...")
print(f"  Working directory: {working_dir}")
print(f"  Auto approve: {adapter.auto_approve}")
print("  Agent card: http://localhost:9016/.well-known/agent-card.json")

serve_agent(adapter, port=9016)
