"""List saved scenarios tool for Outcomes MCP."""

from typing import Literal, Optional

from mcp.server.fastmcp import Context

from outcomes_mcp.client import OutcomesClient, OutcomesAPIError
from outcomes_mcp.schemas import ListMyScenariosInput


async def list_my_scenarios(
    ctx: Context,
    scenario_type: Optional[Literal["monte_carlo", "distribution", "devil_advocate", "all"]] = "all",
    tag: Optional[str] = None,
    limit: Optional[int] = 30,
) -> dict:
    """
    List the user's saved scenarios with optional filters by type or tag.
    
    Output is computational scenario analysis, not investment advice.
    """
    client: OutcomesClient = ctx.request_context.client_state.client
    
    try:
        result = await client.list_scenarios(
            scenario_type=scenario_type,
            tag=tag,
            limit=limit,
        )
        return result
    except OutcomesAPIError as e:
        return {
            "error": str(e),
            "scenarios": [],
        }
    except Exception as e:
        return {
            "error": f"Unexpected error: {str(e)}",
            "scenarios": [],
        }


def get_input_schema() -> dict:
    """Return the input schema for this tool."""
    return {
        "type": "object",
        "properties": {
            "scenario_type": {
                "type": "string",
                "enum": ["monte_carlo", "distribution", "devil_advocate", "all"],
                "default": "all",
                "description": "Filter by scenario type",
            },
            "tag": {
                "type": "string",
                "description": "Optional tag filter",
            },
            "limit": {
                "type": "integer",
                "default": 30,
                "minimum": 1,
                "maximum": 200,
                "description": "Maximum number of scenarios to return",
            },
        },
        "required": [],
    }
