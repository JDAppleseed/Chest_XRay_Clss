"""Allow-listed, read-only tools exposed to the clinical draft agent."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cxr_poc.llm.schemas import (
    RECORD_ID_PATTERN,
    CaseContext,
    ClinicianReviewContext,
    ModelPredictionContext,
    ToolExecution,
)
from cxr_poc.workflow.service import WorkflowService


class ToolError(RuntimeError):
    """Raised when an agent requests an unknown or invalid tool operation."""


class StudyToolInput(BaseModel):
    """Strict input shared by every approved read-only tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    study_id: str = Field(pattern=RECORD_ID_PATTERN)


ToolResult = CaseContext | ModelPredictionContext | ClinicianReviewContext
ToolHandler = Callable[[str], ToolResult]


@dataclass(frozen=True)
class RegisteredTool:
    """One fixed tool contract and its internal service handler."""

    name: str
    description: str
    handler: ToolHandler

    def definition(self) -> dict[str, Any]:
        """Return an OpenAI-compatible strict function definition."""

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": StudyToolInput.model_json_schema(),
                "strict": True,
            },
        }


class ToolRegistry:
    """Per-run registry with only three bounded, validated read operations."""

    def __init__(self, service: WorkflowService, *, max_calls: int = 3) -> None:
        if max_calls < 1:
            raise ValueError("max_calls must be positive.")
        self._tools = {
            "get_case_context": RegisteredTool(
                name="get_case_context",
                description="Get explicitly synthetic patient context for one imaging study.",
                handler=service.get_case_context,
            ),
            "get_model_predictions": RegisteredTool(
                name="get_model_predictions",
                description="Get unconfirmed image-model outputs for one imaging study.",
                handler=service.get_model_predictions,
            ),
            "get_clinician_review": RegisteredTool(
                name="get_clinician_review",
                description="Get the latest simulated-clinician review for one imaging study.",
                handler=service.get_clinician_review,
            ),
        }
        self._max_calls = max_calls
        self._executions: list[ToolExecution] = []
        self._results: dict[str, ToolResult] = {}

    @property
    def definitions(self) -> tuple[dict[str, Any], ...]:
        """Return immutable OpenAI-compatible definitions for the provider adapter."""

        return tuple(tool.definition() for tool in self._tools.values())

    @property
    def executions(self) -> tuple[ToolExecution, ...]:
        """Return sanitized execution metadata for persistence."""

        return tuple(self._executions)

    @property
    def results(self) -> dict[str, ToolResult]:
        """Return a shallow copy of successful results for final source validation."""

        return dict(self._results)

    def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Validate and execute one allow-listed tool call."""

        if len(self._executions) >= self._max_calls:
            raise ToolError(f"Tool call limit exceeded ({self._max_calls}).")
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"Unknown tool: {name}")

        executed_at = datetime.now(UTC)
        try:
            validated = StudyToolInput.model_validate(arguments)
            result = tool.handler(validated.study_id)
        except (ValidationError, TypeError, ValueError) as error:
            self._executions.append(
                ToolExecution(
                    tool_name=name,
                    arguments={},
                    result_status="error",
                    executed_at_utc=executed_at,
                )
            )
            raise ToolError(f"Invalid arguments for {name}.") from error

        if len(result.model_dump_json()) > 32_000:
            self._executions.append(
                ToolExecution(
                    tool_name=name,
                    arguments={"study_id": validated.study_id},
                    result_status="error",
                    executed_at_utc=executed_at,
                )
            )
            raise ToolError(f"Result from {name} exceeds the bounded context size.")

        self._executions.append(
            ToolExecution(
                tool_name=name,
                arguments={"study_id": validated.study_id},
                result_status="success",
                executed_at_utc=executed_at,
            )
        )
        self._results[name] = result
        return result
