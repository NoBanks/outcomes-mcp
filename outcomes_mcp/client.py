"""Outcomes MCP Client - Async HTTP client for Outcomes backend."""

from __future__ import annotations

import os
from typing import Any

import httpx


class OutcomesAPIError(Exception):
    """Custom exception for Outcomes API errors."""

    def __init__(self, message: str, status_code: int | None = None, response_body: str | None = None):
        self.message = message
        self.status_code = status_code
        self.response_body = response_body
        super().__init__(self.message)

    def __repr__(self) -> str:
        return f"OutcomesAPIError(message={self.message!r}, status_code={self.status_code})"


class OutcomesClient:
    """Async client for the Outcomes backend API."""

    def __init__(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
    ):
        """Initialize the Outcomes client.

        Args:
            api_base: Base URL for the Outcomes API. Defaults to OUTCOMES_API_BASE env var.
            api_key: API key for authentication. Defaults to OUTCOMES_API_KEY env var.
            timeout: Request timeout in seconds. Defaults to 60.0.

        Raises:
            ValueError: If required environment variables are not set.
        """
        self.api_base = (api_base or os.environ.get("OUTCOMES_API_BASE", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("OUTCOMES_API_KEY", "")

        if not self.api_base:
            raise ValueError("OUTCOMES_API_BASE is required. Set it via argument or environment variable.")
        if not self.api_key:
            raise ValueError("OUTCOMES_API_KEY is required. Set it via argument or environment variable.")

        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    def _get_headers(self) -> dict[str, str]:
        """Get default headers for API requests."""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the async HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.api_base,
                headers=self._get_headers(),
                timeout=httpx.Timeout(self.timeout),
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> "OutcomesClient":
        """Async context manager entry."""
        await self._get_client()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit."""
        await self.close()

    def _handle_response(self, response: httpx.Response) -> dict[str, Any]:
        """Handle API response and raise appropriate errors."""
        if response.status_code >= 400:
            try:
                error_body = response.json()
                error_message = error_body.get("error", error_body.get("message", response.text))
            except Exception:
                error_message = response.text or "Unknown error"

            raise OutcomesAPIError(
                message=error_message,
                status_code=response.status_code,
                response_body=response.text,
            )

        return response.json()

    async def post(self, path: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        """Make a POST request to the API.

        Args:
            path: API endpoint path (e.g., "/v1/monte-carlo").
            data: JSON body data for the request.

        Returns:
            Parsed JSON response as a dictionary.

        Raises:
            OutcomesAPIError: If the API returns an error status code.
        """
        client = await self._get_client()
        response = await client.post(path, json=data)
        return self._handle_response(response)

    async def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Make a GET request to the API.

        Args:
            path: API endpoint path (e.g., "/v1/scenarios").
            params: Optional query parameters.

        Returns:
            Parsed JSON response as a dictionary.

        Raises:
            OutcomesAPIError: If the API returns an error status code.
        """
        client = await self._get_client()
        response = await client.get(path, params=params)
        return self._handle_response(response)

    # Tool-specific API methods

    async def run_monte_carlo(
        self,
        portfolio: list[dict[str, Any]],
        horizon_years: int,
        initial_value_usd: float,
        n_simulations: int = 10000,
        annual_contribution_usd: float = 0,
    ) -> dict[str, Any]:
        """Run a Monte Carlo backtest on a portfolio.

        Args:
            portfolio: List of holdings with ticker and weight.
            horizon_years: Investment horizon in years.
            initial_value_usd: Starting portfolio value in USD.
            n_simulations: Number of Monte Carlo simulations.
            annual_contribution_usd: Annual contribution amount.

        Returns:
            Monte Carlo simulation results.
        """
        return await self.post(
            "/v1/monte-carlo",
            data={
                "portfolio": portfolio,
                "horizon_years": horizon_years,
                "n_simulations": n_simulations,
                "initial_value_usd": initial_value_usd,
                "annual_contribution_usd": annual_contribution_usd,
            },
        )

    async def get_probability_distribution(
        self,
        ticker_or_portfolio: str,
        horizon_days: int,
        distribution_model: str = "student_t",
    ) -> dict[str, Any]:
        """Get volatility-aware probability distribution.

        Args:
            ticker_or_portfolio: Single ticker or portfolio_id.
            horizon_days: Time horizon in days.
            distribution_model: Distribution model (student_t, skew_t, ghip, empirical).

        Returns:
            Probability distribution data.
        """
        return await self.post(
            "/v1/distribution",
            data={
                "ticker_or_portfolio": ticker_or_portfolio,
                "horizon_days": horizon_days,
                "distribution_model": distribution_model,
            },
        )

    async def devil_advocate_thesis(
        self,
        thesis_text: str,
        aggressiveness: str = "balanced",
    ) -> dict[str, Any]:
        """Submit an investment thesis for Devil's Advocate analysis.

        Args:
            thesis_text: The investment thesis in plain prose.
            aggressiveness: Analysis aggressiveness level.

        Returns:
            Devil's Advocate counter-arguments and analysis.
        """
        return await self.post(
            "/v1/devils-advocate",
            data={
                "thesis_text": thesis_text,
                "aggressiveness": aggressiveness,
            },
        )

    async def save_scenario(
        self,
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
            tags: Optional list of tags for categorization.

        Returns:
            Saved scenario details.
        """
        return await self.post(
            "/v1/scenarios",
            data={
                "scenario_type": scenario_type,
                "source_id": source_id,
                "title": title,
                "notes": notes,
                "tags": tags,
            },
        )

    async def list_my_scenarios(
        self,
        scenario_type: str = "all",
        tag: str | None = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        """List the user's saved scenarios.

        Args:
            scenario_type: Filter by scenario type.
            tag: Optional tag filter.
            limit: Maximum number of scenarios to return.

        Returns:
            List of saved scenarios.
        """
        params: dict[str, Any] = {"type": scenario_type, "limit": limit}
        if tag:
            params["tag"] = tag

        return await self.get("/v1/scenarios", params=params)
