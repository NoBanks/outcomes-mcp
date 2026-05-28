"""Save scenario tool for the Outcomes MCP server."""

from typing import Any

from mcp.server.fastmcp import FastMCP

from outcomes_mcp.client import OutcomesClient
from outcomes_mcp.schemas import SaveScenarioInput, SaveScenarioResponse


def register_save_scenario_tool(mcp: FastMCP, client: OutcomesClient) -> None:
    """Register the save_scenario tool with the MCP server.

    Args:
        mcp: The FastMCP server instance.
        client: The Outcomes API client.
    """

    @mcp.tool(
        name="save_scenario",
        description="Persist a scenario (Monte Carlo result, distribution, or thesis with counter-args) for later review. Tagged for searchability.",
        input_schema=SaveScenarioInput.model_json_schema(),
    )
    async def save_scenario(
        scenario_type: str,
        source_id: str,
        title: str,
        notes: str | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Save a scenario for later review.

        Args:
            scenario_type: Type of scenario (monte_carlo, distribution, devil_advocate).
            source_id: ID from the originating tool call.
            title: Title for the saved scenario.
            notes: Optional notes about the scenario.
            tags: Optional tags for categorization.

        Returns:
            dict: Saved scenario details including scenario_id, title, saved_at, and url.

        Note:
            Output is computational scenario analysis, not investment advice.
        """
        payload = {
            "scenario_type": scenario_type,
            "source_id": source_id,
            "title": title,
        }

        if notes is not None:
            payload["notes"] = notes

        if tags is not None:
            payload["tags"] = tags

        response = await client.post(
            endpoint="/v1/scenarios",
            json_data=payload,
        )

        return SaveScenarioResponse(**response).model_dump()
