"""Tests for outcomes-mcp tools."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
import httpx

from outcomes_mcp.tools.run_monte_carlo import run_monte_carlo
from outcomes_mcp.tools.get_probability_distribution import get_probability_distribution
from outcomes_mcp.tools.devil_advocate_thesis import devil_advocate_thesis
from outcomes_mcp.tools.save_scenario import save_scenario
from outcomes_mcp.tools.list_my_scenarios import list_my_scenarios
from outcomes_mcp.client import OutcomesAPIError


@pytest.fixture
def mock_env_vars():
    """Set up mock environment variables."""
    with patch.dict("os.environ", {
        "OUTCOMES_API_BASE": "https://outcomes.nohumannearby.com",
        "OUTCOMES_API_KEY": "test-api-key"
    }):
        yield


@pytest.fixture
def mock_httpx_response():
    """Create a mock httpx response."""
    response = MagicMock(spec=httpx.Response)
    response.status_code = 200
    return response


class TestRunMonteCarlo:
    """Tests for run_monte_carlo tool."""

    @pytest.fixture
    def valid_portfolio(self):
        return [
            {"ticker": "SPY", "weight": 0.6},
            {"ticker": "QQQ", "weight": 0.4}
        ]

    @pytest.fixture
    def mock_success_response(self):
        return {
            "simulation_id": "sim_123abc",
            "n_simulations": 10000,
            "median_end_value": 250000.50,
            "percentile_10": 150000.00,
            "percentile_90": 400000.00,
            "max_drawdown_pct": 35.5,
            "probability_of_loss": 0.12,
            "summary_chart_url": "https://outcomes.nohumannearby.com/charts/sim_123abc"
        }

    @pytest.mark.asyncio
    async def test_run_monte_carlo_success(self, mock_env_vars, valid_portfolio, mock_success_response):
        """Test successful Monte Carlo simulation."""
        with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
            mock_post.return_value = mock_success_response

            result = await run_monte_carlo(
                portfolio=valid_portfolio,
                horizon_years=10,
                initial_value_usd=100000,
                n_simulations=10000,
                annual_contribution_usd=12000
            )

            assert result["simulation_id"] == "sim_123abc"
            assert result["n_simulations"] == 10000
            assert result["median_end_value"] == 250000.50
            assert result["percentile_10"] == 150000.00
            assert result["percentile_90"] == 400000.00
            assert result["probability_of_loss"] == 0.12
            mock_post.assert_called_once()

    @pytest.mark.asyncio
    async def test_run_monte_carlo_minimal_params(self, mock_env_vars, mock_success_response):
        """Test Monte Carlo with only required parameters."""
        with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
            mock_post.return_value = mock_success_response

            result = await run_monte_carlo(
                portfolio=[{"ticker": "SPY", "weight": 1.0}],
                horizon_years=5,
                initial_value_usd=50000
            )

            assert result["simulation_id"] == "sim_123abc"
            call_args = mock_post.call_args
            assert call_args[1]["body"]["n_simulations"] == 10000  # default
            assert call_args[1]["body"]["annual_contribution_usd"] == 0  # default

    @pytest.mark.asyncio
    async def test_run_monte_carlo_invalid_weight(self, mock_env_vars):
        """Test that weights must be between 0 and 1."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError) as exc_info:
            await run_monte_carlo(
                portfolio=[{"ticker": "SPY", "weight": 1.5}],  # invalid weight
                horizon_years=5,
                initial_value_usd=50000
            )
        assert "weight" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_run_monte_carlo_invalid_horizon(self, mock_env_vars):
        """Test that horizon_years must be between 1 and 50."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            await run_monte_carlo(
                portfolio=[{"ticker": "SPY", "weight": 1.0}],
                horizon_years=100,  # exceeds max
                initial_value_usd=50000
            )

    @pytest.mark.asyncio
    async def test_run_monte_carlo_api_error(self, mock_env_vars):
        """Test handling of API errors."""
        with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
            mock_post.side_effect = OutcomesAPIError("API Error", status_code=500)

            with pytest.raises(OutcomesAPIError):
                await run_monte_carlo(
                    portfolio=[{"ticker": "SPY", "weight": 1.0}],
                    horizon_years=5,
                    initial_value_usd=50000
                )


class TestGetProbabilityDistribution:
    """Tests for get_probability_distribution tool."""

    @pytest.fixture
    def mock_success_response(self):
        return {
            "model": "student_t",
            "expected_return_pct": 8.5,
            "stdev_pct": 15.2,
            "skew": -0.3,
            "kurtosis": 4.5,
            "value_at_risk_95": -12.5,
            "expected_shortfall_95": -18.3,
            "buckets": [
                {"return_pct": -20, "probability": 0.05},
                {"return_pct": -10, "probability": 0.15},
                {"return_pct": 0, "probability": 0.25},
                {"return_pct": 10, "probability": 0.35},
                {"return_pct": 20, "probability": 0.20}
            ]
        }

    @pytest.mark.asyncio
    async def test_get_distribution_single_ticker(self, mock_env_vars, mock_success_response):
        """Test getting distribution for a single ticker."""
        with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
            mock_post.return_value = mock_success_response

            result = await get_probability_distribution(
                ticker_or_portfolio="SPY",
                horizon_days=252
            )

            assert result["model"] == "student_t"
            assert result["expected_return_pct"] == 8.5
            assert result["stdev_pct"] == 15.2
            assert len(result["buckets"]) == 5
            mock_post.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_distribution_all_models(self, mock_env_vars, mock_success_response):
        """Test getting distribution with different models."""
        models = ["student_t", "skew_t", "ghyp", "empirical"]

        for model in models:
            mock_success_response["model"] = model
            with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
                mock_post.return_value = mock_success_response

                result = await get_probability_distribution(
                    ticker_or_portfolio="SPY",
                    horizon_days=30,
                    distribution_model=model
                )

                assert result["model"] == model

    @pytest.mark.asyncio
    async def test_get_distribution_invalid_model(self, mock_env_vars):
        """Test that invalid distribution model raises error."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            await get_probability_distribution(
                ticker_or_portfolio="SPY",
                horizon_days=30,
                distribution_model="invalid_model"
            )

    @pytest.mark.asyncio
    async def test_get_distribution_invalid_horizon(self, mock_env_vars):
        """Test that horizon_days must be between 1 and 3650."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            await get_probability_distribution(
                ticker_or_portfolio="SPY",
                horizon_days=5000  # exceeds max
            )


class TestDevilAdvocateThesis:
    """Tests for devil_advocate_thesis tool."""

    @pytest.fixture
    def mock_success_response(self):
        return {
            "thesis_summary": "SPY will outperform due to tech concentration",
            "counter_arguments": [
                {
                    "category": "concentration_risk",
                    "point": "Tech concentration increases tail risk",
                    "supporting_data": "Top 5 holdings = 30% of SPY",
                    "severity": "high"
                },
                {
                    "category": "valuation",
                    "point": "Current P/E ratio is elevated",
                    "supporting_data": "P/E at 22x vs 10-year avg of 18x",
                    "severity": "medium"
                }
            ],
            "blind_spots": [
                "Interest rate sensitivity not considered",
                "Sector rotation patterns ignored"
            ],
            "base_rate_violations": [
                "Past 10-year returns may not predict future",
                "Bull market historical frequency is misleading"
            ],
            "verdict": "thesis_weak"
        }

    @pytest.mark.asyncio
    async def test_devil_advocate_success(self, mock_env_vars, mock_success_response):
        """Test successful thesis analysis."""
        with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
            mock_post.return_value = mock_success_response

            result = await devil_advocate_thesis(
                thesis_text="SPY will outperform because it has always done well. The tech stocks are great and will continue to grow."
            )

            assert result["verdict"] == "thesis_weak"
            assert len(result["counter_arguments"]) == 2
            assert len(result["blind_spots"]) == 2
            assert len(result["base_rate_violations"]) == 2
            mock_post.assert_called_once()

    @pytest.mark.asyncio
    async def test_devil_advocate_all_aggressiveness(self, mock_env_vars, mock_success_response):
        """Test with different aggressiveness levels."""
        levels = ["gentle", "balanced", "hostile"]

        for level in levels:
            with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
                mock_post.return_value = mock_success_response

                result = await devil_advocate_thesis(
                    thesis_text="This is a test thesis that should be analyzed properly.",
                    aggressiveness=level
                )

                call_args = mock_post.call_args
                assert call_args[1]["body"]["aggressiveness"] == level

    @pytest.mark.asyncio
    async def test_devil_advocate_thesis_too_short(self, mock_env_vars):
        """Test that thesis must be at least 50 characters."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            await devil_advocate_thesis(
                thesis_text="Too short"  # less than 50 chars
            )

    @pytest.mark.asyncio
    async def test_devil_advocate_thesis_too_long(self, mock_env_vars):
        """Test that thesis must be at most 8000 characters."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            await devil_advocate_thesis(
                thesis_text="x" * 9000  # exceeds max
            )

    @pytest.mark.asyncio
    async def test_devil_advocate_invalid_verdict(self, mock_env_vars):
        """Test handling of invalid verdict in response."""
        with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
            mock_post.return_value = {
                "thesis_summary": "Test",
                "counter_arguments": [],
                "blind_spots": [],
                "base_rate_violations": [],
                "verdict": "invalid_verdict"
            }

            result = await devil_advocate_thesis(
                thesis_text="This is a valid length thesis text that should pass validation."
            )
            # Should still return the response even if verdict is unexpected
            assert "verdict" in result


class TestSaveScenario:
    """Tests for save_scenario tool."""

    @pytest.fixture
    def mock_success_response(self):
        return {
            "scenario_id": "scen_456def",
            "title": "My SPY Monte Carlo",
            "saved_at": "2024-01-15T10:30:00Z",
            "url": "https://outcomes.nohumannearby.com/scenarios/scen_456def"
        }

    @pytest.mark.asyncio
    async def test_save_scenario_monte_carlo(self, mock_env_vars, mock_success_response):
        """Test saving a Monte Carlo scenario."""
        with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
            mock_post.return_value = mock_success_response

            result = await save_scenario(
                scenario_type="monte_carlo",
                source_id="sim_123abc",
                title="My SPY Monte Carlo"
            )

            assert result["scenario_id"] == "scen_456def"
            assert result["title"] == "My SPY Monte Carlo"
            assert "url" in result
            mock_post.assert_called_once()

    @pytest.mark.asyncio
    async def test_save_scenario_with_optional_fields(self, mock_env_vars, mock_success_response):
        """Test saving a scenario with notes and tags."""
        with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
            mock_post.return_value = mock_success_response

            result = await save_scenario(
                scenario_type="distribution",
                source_id="dist_789ghi",
                title="SPY Distribution Analysis",
                notes="Conservative estimate for retirement planning.",
                tags=["retirement", "conservative", "spy"]
            )

            call_args = mock_post.call_args
            body = call_args[1]["body"]
            assert body["notes"] == "Conservative estimate for retirement planning."
            assert body["tags"] == ["retirement", "conservative", "spy"]

    @pytest.mark.asyncio
    async def test_save_scenario_all_types(self, mock_env_vars, mock_success_response):
        """Test saving scenarios of all types."""
        types = ["monte_carlo", "distribution", "devil_advocate"]

        for scenario_type in types:
            with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
                mock_post.return_value = mock_success_response

                result = await save_scenario(
                    scenario_type=scenario_type,
                    source_id=f"source_{scenario_type}",
                    title=f"Test {scenario_type}"
                )

                call_args = mock_post.call_args
                assert call_args[1]["body"]["scenario_type"] == scenario_type

    @pytest.mark.asyncio
    async def test_save_scenario_invalid_type(self, mock_env_vars):
        """Test that invalid scenario type raises error."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            await save_scenario(
                scenario_type="invalid_type",
                source_id="sim_123",
                title="Test"
            )

    @pytest.mark.asyncio
    async def test_save_scenario_title_too_long(self, mock_env_vars):
        """Test that title must be at most 120 characters."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            await save_scenario(
                scenario_type="monte_carlo",
                source_id="sim_123",
                title="x" * 150  # exceeds max
            )


class TestListMyScenarios:
    """Tests for list_my_scenarios tool."""

    @pytest.fixture
    def mock_success_response(self):
        return {
            "scenarios": [
                {
                    "scenario_id": "scen_001",
                    "scenario_type": "monte_carlo",
                    "title": "Aggressive Portfolio",
                    "saved_at": "2024-01-10T08:00:00Z",
                    "tags": ["aggressive", "growth"],
                    "url": "https://outcomes.nohumannearby.com/scenarios/scen_001"
                },
                {
                    "scenario_id": "scen_002",
                    "scenario_type": "distribution",
                    "title": "SPY Volatility Analysis",
                    "saved_at": "2024-01-12T14:30:00Z",
                    "tags": ["spy", "volatility"],
                    "url": "https://outcomes.nohumannearby.com/scenarios/scen_002"
                }
            ]
        }

    @pytest.mark.asyncio
    async def test_list_scenarios_default(self, mock_env_vars, mock_success_response):
        """Test listing scenarios with default parameters."""
        with patch("outcomes_mcp.client.OutcomesClient._get") as mock_get:
            mock_get.return_value = mock_success_response

            result = await list_my_scenarios()

            assert len(result["scenarios"]) == 2
            mock_get.assert_called_once()
            call_args = mock_get.call_args
            assert call_args[1]["params"]["limit"] == 30  # default
            assert call_args[1]["params"]["type"] == "all"  # default

    @pytest.mark.asyncio
    async def test_list_scenarios_filter_by_type(self, mock_env_vars, mock_success_response):
        """Test filtering scenarios by type."""
        with patch("outcomes_mcp.client.OutcomesClient._get") as mock_get:
            mock_get.return_value = {"scenarios": [mock_success_response["scenarios"][0]]}

            result = await list_my_scenarios(scenario_type="monte_carlo")

            call_args = mock_get.call_args
            assert call_args[1]["params"]["type"] == "monte_carlo"

    @pytest.mark.asyncio
    async def test_list_scenarios_filter_by_tag(self, mock_env_vars, mock_success_response):
        """Test filtering scenarios by tag."""
        with patch("outcomes_mcp.client.OutcomesClient._get") as mock_get:
            mock_get.return_value = {"scenarios": [mock_success_response["scenarios"][1]]}

            result = await list_my_scenarios(tag="volatility")

            call_args = mock_get.call_args
            assert call_args[1]["params"]["tag"] == "volatility"

    @pytest.mark.asyncio
    async def test_list_scenarios_custom_limit(self, mock_env_vars, mock_success_response):
        """Test with custom limit."""
        with patch("outcomes_mcp.client.OutcomesClient._get") as mock_get:
            mock_get.return_value = mock_success_response

            result = await list_my_scenarios(limit=50)

            call_args = mock_get.call_args
            assert call_args[1]["params"]["limit"] == 50

    @pytest.mark.asyncio
    async def test_list_scenarios_limit_too_high(self, mock_env_vars):
        """Test that limit must be at most 200."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            await list_my_scenarios(limit=500)

    @pytest.mark.asyncio
    async def test_list_scenarios_empty(self, mock_env_vars):
        """Test handling of empty scenario list."""
        with patch("outcomes_mcp.client.OutcomesClient._get") as mock_get:
            mock_get.return_value = {"scenarios": []}

            result = await list_my_scenarios()

            assert result["scenarios"] == []


class TestDisclaimer:
    """Tests to verify disclaimer is included in responses."""

    @pytest.mark.asyncio
    async def test_run_monte_carlo_includes_disclaimer(self, mock_env_vars):
        """Verify Monte Carlo response includes disclaimer."""
        mock_response = {
            "simulation_id": "sim_test",
            "n_simulations": 1000,
            "median_end_value": 100000,
            "percentile_10": 80000,
            "percentile_90": 150000,
            "max_drawdown_pct": 20,
            "probability_of_loss": 0.1,
            "summary_chart_url": "https://example.com/chart"
        }
        with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
            mock_post.return_value = mock_response

            result = await run_monte_carlo(
                portfolio=[{"ticker": "SPY", "weight": 1.0}],
                horizon_years=5,
                initial_value_usd=50000
            )

            assert "disclaimer" in result
            assert "not investment advice" in result["disclaimer"].lower()

    @pytest.mark.asyncio
    async def test_get_probability_distribution_includes_disclaimer(self, mock_env_vars):
        """Verify distribution response includes disclaimer."""
        mock_response = {
            "model": "student_t",
            "expected_return_pct": 8.0,
            "stdev_pct": 15.0,
            "skew": 0,
            "kurtosis": 3,
            "value_at_risk_95": -10,
            "expected_shortfall_95": -15,
            "buckets": []
        }
        with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
            mock_post.return_value = mock_response

            result = await get_probability_distribution(
                ticker_or_portfolio="SPY",
                horizon_days=30
            )

            assert "disclaimer" in result
            assert "not investment advice" in result["disclaimer"].lower()

    @pytest.mark.asyncio
    async def test_devil_advocate_includes_disclaimer(self, mock_env_vars):
        """Verify devil advocate response includes disclaimer."""
        mock_response = {
            "thesis_summary": "Test thesis",
            "counter_arguments": [],
            "blind_spots": [],
            "base_rate_violations": [],
            "verdict": "thesis_holds"
        }
        with patch("outcomes_mcp.client.OutcomesClient._post") as mock_post:
            mock_post.return_value = mock_response

            result = await devil_advocate_thesis(
                thesis_text="This is a test thesis that is definitely long enough to pass validation."
            )

            assert "disclaimer" in result
            assert "not investment advice" in result["disclaimer"].lower()
