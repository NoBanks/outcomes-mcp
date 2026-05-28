"""Devil's Advocate Thesis tool for Outcomes MCP."""

from typing import Literal

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from outcomes_mcp.client import OutcomesClient, get_client
from outcomes_mcp.schemas import DevilAdvocateInput


def register_tool(mcp: FastMCP, client: OutcomesClient) -> None:
    """Register the devil_advocate_thesis tool with the MCP server."""

    @mcp.tool(
        name="devil_advocate_thesis",
        description=(
            "Submit an investment thesis and get a structured counter-argument. "
            "Highlights blind spots, hidden risks, opposing data, base rate violations. "
            "Output is computational scenario analysis, not investment advice."
        ),
        input_schema=DevilAdvocateInput.model_json_schema(),
    )
    def devil_advocate_thesis(
        thesis_text: str = Field(
            description="The user's investment thesis in plain prose",
            min_length=50,
            max_length=8000,
        ),
        aggressiveness: Literal["gentle", "balanced", "hostile"] = Field(
            default="balanced",
            description="Level of counter-argument aggressiveness",
        ),
    ) -> dict:
        """
        Submit an investment thesis and receive structured counter-arguments.

        Args:
            thesis_text: The investment thesis in plain prose (50-8000 chars).
            aggressiveness: How aggressively to challenge the thesis.

        Returns:
            Structured counter-argument response with blind spots and verdict.
        """
        payload = {
            "thesis_text": thesis_text,
            "aggressiveness": aggressiveness,
        }

        response = client.post("/v1/devils-advocate", json=payload)

        return {
            "thesis_summary": response.get("thesis_summary", ""),
            "counter_arguments": response.get("counter_arguments", []),
            "blind_spots": response.get("blind_spots", []),
            "base_rate_violations": response.get("base_rate_violations", []),
            "verdict": response.get(
                "verdict", "thesis_weak"
            ),  # thesis_holds, thesis_weak, or thesis_fragile
            "disclaimer": (
                "Output is computational scenario analysis, not investment advice. "
                "This tool provides counter-arguments for educational purposes only."
            ),
        }
