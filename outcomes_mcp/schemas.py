"""Pydantic v2 input schemas for Outcomes MCP tools."""

from typing import Annotated

from pydantic import BaseModel, Field


class PortfolioHolding(BaseModel):
    """A single holding in a portfolio."""

    ticker: str = Field(description="Ticker symbol (e.g., 'AAPL', 'SPY')")
    weight: Annotated[float, Field(ge=0, le=1, description="Normalized weight, must sum to 1.0 with other holdings")]


class RunMonteCarloInput(BaseModel):
    """Input schema for the run_monte_carlo tool."""

    portfolio: list[PortfolioHolding] = Field(
        description="List of holdings with normalized weights summing to 1.0"
    )
    horizon_years: Annotated[int, Field(ge=1, le=50, description="Investment horizon in years")]
    n_simulations: Annotated[int, Field(default=10000, ge=1000, le=100000, description="Number of Monte Carlo simulations")]
    initial_value_usd: Annotated[float, Field(ge=1000, description="Initial portfolio value in USD")]
    annual_contribution_usd: Annotated[float, Field(default=0, description="Annual contribution amount in USD")] = 0


class GetProbabilityDistributionInput(BaseModel):
    """Input schema for the get_probability_distribution tool."""

    ticker_or_portfolio: str = Field(
        description="Single ticker (e.g. 'SPY') or saved portfolio_id"
    )
    horizon_days: Annotated[int, Field(ge=1, le=3650, description="Time horizon in days")]
    distribution_model: Annotated[
        str,
        Field(
            default="student_t",
            description="Distribution model: 'student_t', 'skew_t', 'ghyp', or 'empirical'"
        )
    ] = "student_t"


class DevilAdvocateThesisInput(BaseModel):
    """Input schema for the devil_advocate_thesis tool."""

    thesis_text: Annotated[
        str,
        Field(
            min_length=50,
            max_length=8000,
            description="The user's investment thesis in plain prose"
        )
    ]
    aggressiveness: Annotated[
        str,
        Field(
            default="balanced",
            description="Aggressiveness level: 'gentle', 'balanced', or 'hostile'"
        )
    ] = "balanced"


class SaveScenarioInput(BaseModel):
    """Input schema for the save_scenario tool."""

    scenario_type: str = Field(
        description="Type of scenario: 'monte_carlo', 'distribution', or 'devil_advocate'"
    )
    source_id: str = Field(
        description="simulation_id, distribution_id, or thesis_id from the originating tool call"
    )
    title: Annotated[str, Field(max_length=120, description="Human-readable title for the scenario")]
    notes: Annotated[str, Field(default="", max_length=2000, description="Optional notes about the scenario")] = ""
    tags: Annotated[list[str], Field(default_factory=list, description="Tags for searchability")] = []


class ListMyScenariosInput(BaseModel):
    """Input schema for the list_my_scenarios tool."""

    scenario_type: Annotated[
        str,
        Field(
            default="all",
            description="Filter by type: 'monte_carlo', 'distribution', 'devil_advocate', or 'all'"
        )
    ] = "all"
    tag: Annotated[str | None, Field(default=None, description="Optional tag filter")] = None
    limit: Annotated[int, Field(default=30, ge=1, le=200, description="Maximum number of scenarios to return")] = 30
