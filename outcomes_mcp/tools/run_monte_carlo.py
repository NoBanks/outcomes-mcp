"""Tool: Run Monte Carlo simulation on a portfolio."""

from typing import Any

from mcp.server.fastmcp import FastMCP

from outcomes_mcp.client import OutcomesClient
from outcomes_mcp.schemas import MonteCarloInput

__all__ = ["register_run_monte_carlo"]


def register_run_monte_carlo(mcp: FastMCP, client: OutcomesClient) -> None:
    """Register the run_monte_carlo tool with the MCP server."""

    @mcp.tool(
        name="run_monte_carlo",
        description=(
            "Run a Monte Carlo backtest on a portfolio. Returns the distribution of possible "
            "end values, percentile bands, and risk metrics. Uses peer-reviewed math, no "
            "proprietary black box. "
            "Output is computational scenario analysis, not investment advice."
        ),
        input_schema=MonteCarloInput.model_json_schema(),
    )
    async def run_monte_carlo(
        portfolio: list[dict[str, Any]],
        horizon_years: int,
        initial_value_usd: float,
        n_simulations: int = 10000,
        annual_contribution_usd: float = 0,
    ) -> dict[str, Any]:
        """
        Run a Monte Carlo backtest on a portfolio.

        Args:
            portfolio: List of holdings with normalized weights summing to 1.0.
            horizon_years: Investment horizon in years (1-50).
            initial_value_usd: Starting portfolio value in USD (minimum 1000).
            n_simulations: Number of Monte Carlo simulations (default 10000, range 1000-100000).
            annual_contribution_usd: Annual contribution amount in USD (default 0).

        Returns:
            Simulation results including percentile bands, risk metrics, and chart URL.
        """
        payload = {
            "portfolio": portfolio,
            "horizon_years": horizon_years,
            "initial_value_usd": initial_value_usd,
            "n_simulations": n_simulations,
            "annual_contribution_usd": annual_contribution_usd,
        }

        result = await client.post("/v1/monte-carlo", json=payload)

        # Add disclaimer to the response
        result["disclaimer"] = (
            "Output is computational scenario analysis, not investment advice. "
            "Past performance and simulations do not guarantee future results. "
            "Consult a qualified financial advisor before making investment decisions."
        )

        return result
