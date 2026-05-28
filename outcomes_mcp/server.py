"""Outcomes MCP Server - Financial scenario analysis for AI agents."""

import os
import sys
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from outcomes_mcp.client import OutcomesClient, OutcomesAPIError
from outcomes_mcp.schemas import (
    MonteCarloInput,
    ProbabilityDistributionInput,
    DevilAdvocateInput,
    SaveScenarioInput,
    ListScenariosInput,
)
from outcomes_mcp.tools import (
    run_monte_carlo,
    get_probability_distribution,
    devil_advocate_thesis,
    save_scenario,
    list_my_scenarios,
)

APP_NAME = "outcomes-mcp"
APP_VERSION = "1.0.0"

server = Server(APP_NAME)


def get_client() -> OutcomesClient:
    """Initialize the Outcomes API client from environment variables."""
    api_base = os.environ.get("OUTCOMES_API_BASE")
    api_key = os.environ.get("OUTCOMES_API_KEY")

    if not api_base or not api_key:
        raise ValueError(
            "Missing required environment variables: OUTCOMES_API_BASE and OUTCOMES_API_KEY"
        )

    return OutcomesClient(api_base=api_base, api_key=api_key)


@server.list_tools()
async def list_tools() -> list[Tool]:
    """List all available MCP tools."""
    return [
        Tool(
            name="run_monte_carlo",
            description="Run a Monte Carlo backtest on a portfolio. Returns the distribution of possible end values, percentile bands, and risk metrics. Uses peer-reviewed math, no proprietary black box. Output is computational scenario analysis, not investment advice.",
            inputSchema=MonteCarloInput.model_json_schema(),
        ),
        Tool(
            name="get_probability_distribution",
            description="Get volatility-aware probability distribution for a single asset or portfolio. Uses fat-tail distributions, not naive Gaussian. Output is computational scenario analysis, not investment advice.",
            inputSchema=ProbabilityDistributionInput.model_json_schema(),
        ),
        Tool(
            name="devil_advocate_thesis",
            description="Submit an investment thesis and get a structured counter-argument. Highlights blind spots, hidden risks, opposing data, base rate violations. Output is computational scenario analysis, not investment advice.",
            inputSchema=DevilAdvocateInput.model_json_schema(),
        ),
        Tool(
            name="save_scenario",
            description="Persist a scenario (Monte Carlo result, distribution, or thesis with counter-args) for later review. Tagged for searchability.",
            inputSchema=SaveScenarioInput.model_json_schema(),
        ),
        Tool(
            name="list_my_scenarios",
            description="List the user's saved scenarios with optional filters by type or tag.",
            inputSchema=ListScenariosInput.model_json_schema(),
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    """Handle tool calls from the MCP client."""
    try:
        client = get_client()

        if name == "run_monte_carlo":
            input_data = MonteCarloInput(**arguments)
            result = await run_monte_carlo(client, input_data)
            return [TextContent(type="text", text=str(result))]

        elif name == "get_probability_distribution":
            input_data = ProbabilityDistributionInput(**arguments)
            result = await get_probability_distribution(client, input_data)
            return [TextContent(type="text", text=str(result))]

        elif name == "devil_advocate_thesis":
            input_data = DevilAdvocateInput(**arguments)
            result = await devil_advocate_thesis(client, input_data)
            return [TextContent(type="text", text=str(result))]

        elif name == "save_scenario":
            input_data = SaveScenarioInput(**arguments)
            result = await save_scenario(client, input_data)
            return [TextContent(type="text", text=str(result))]

        elif name == "list_my_scenarios":
            input_data = ListScenariosInput(**arguments)
            result = await list_my_scenarios(client, input_data)
            return [TextContent(type="text", text=str(result))]

        else:
            raise ValueError(f"Unknown tool: {name}")

    except OutcomesAPIError as e:
        return [TextContent(type="text", text=f"Outcomes API Error: {e.message} (status: {e.status_code})")]
    except Exception as e:
        return [TextContent(type="text", text=f"Error: {str(e)}")]


async def main_async():
    """Main entry point for the MCP server."""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


def main_sync():
    """Synchronous entry point for console script."""
    import asyncio
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception as e:
        print(f"Fatal error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main_sync()
