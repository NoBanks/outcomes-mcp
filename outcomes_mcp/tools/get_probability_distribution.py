"""Get probability distribution tool for Outcomes MCP server."""

from typing import Literal

from mcp.server.fastmcp import Context

from outcomes_mcp.client import OutcomesClient
from outcomes_mcp.schemas import (
    DistributionModel,
    GetProbabilityDistributionInput,
    ProbabilityBucket,
    ProbabilityDistributionResponse,
)


async def get_probability_distribution(
    ctx: Context,
    ticker_or_portfolio: str,
    horizon_days: int,
    distribution_model: Literal["student_t", "skew_t", "ghyp", "empirical"] = "student_t",
) -> ProbabilityDistributionResponse:
    """
    Get volatility-aware probability distribution for a single asset or portfolio.

    Uses fat-tail distributions, not naive Gaussian.

    Args:
        ctx: MCP context
        ticker_or_portfolio: Single ticker (e.g. SPY) or saved portfolio_id
        horizon_days: Time horizon in days (1-3650)
        distribution_model: Distribution model to use

    Returns:
        Probability distribution with risk metrics and return buckets

    Note:
        Output is computational scenario analysis, not investment advice.
    """
    client: OutcomesClient = ctx.request_context.client.state.client

    input_data = GetProbabilityDistributionInput(
        ticker_or_portfolio=ticker_or_portfolio,
        horizon_days=horizon_days,
        distribution_model=DistributionModel(distribution_model),
    )

    response = await client.post(
        endpoint="/v1/distribution",
        json_data=input_data.model_dump(),
    )

    buckets = [
        ProbabilityBucket(
            return_pct=bucket["return_pct"],
            probability=bucket["probability"],
        )
        for bucket in response.get("buckets", [])
    ]

    return ProbabilityDistributionResponse(
        model=response.get("model", distribution_model),
        expected_return_pct=response.get("expected_return_pct", 0.0),
        stdev_pct=response.get("stdev_pct", 0.0),
        skew=response.get("skew", 0.0),
        kurtosis=response.get("kurtosis", 0.0),
        value_at_risk_95=response.get("value_at_risk_95", 0.0),
        expected_shortfall_95=response.get("expected_shortfall_95", 0.0),
        buckets=buckets,
        disclaimer="Output is computational scenario analysis, not investment advice.",
    )
