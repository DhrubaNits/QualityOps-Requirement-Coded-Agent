from uipath.platform import UiPath
import base64
import html
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Sequence

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from uipath.agent.react import AGENT_SYSTEM_PROMPT_TEMPLATE
from uipath_langchain.agent.react import create_agent
from uipath_langchain.chat.chat_model_factory import get_chat_model

from utils import interpolate_legacy_message


# -----------------------------
# LLM Model Configuration
# -----------------------------
llm = get_chat_model(
    model="gpt-5.4",
    temperature=0.0,
    max_tokens=128000,
    agenthub_config="agentsruntime",
)


# -----------------------------
# Input / Output Models
# -----------------------------
class AgentInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    requirementId: str = Field(
        ...,
        description="Azure DevOps work item ID to fetch and analyze.",
    )
    submittedBy: str | None = Field(
        None,
        description="Name or email of the person submitting the request.",
    )
    environment: str | None = Field(
        "SQA",
        description="Target environment selected from the QualityOps QA Console.",
    )


class AgentOutputQaAnalysisSummary(BaseModel):
    model_config = ConfigDict(extra="allow")

    impactedModules: list = Field(..., description="Impacted modules inferred from the requirement.")
    changeType: str = Field(..., description="New Feature, Enhancement, Bug Fix, Configuration Change, Performance Improvement, Security Update, or Unknown.")
    riskLevel: str = Field(..., description="High, Medium, or Low.")
    testingScope: list = Field(..., description="Recommended testing scope.")
    suggestedTestFocus: list = Field(..., description="Suggested test focus areas.")
    humanReviewRequired: bool = Field(..., description="Whether QA Lead or human review is required.")
    nextStep: str = Field(..., description="Recommended next step.")


class AgentOutputRequirementQualityAnalysis(BaseModel):
    model_config = ConfigDict(extra="allow")

    readinessStatus: str = Field(..., description="Ready, Needs Review, or Not Ready.")
    readinessScore: float = Field(..., description="Readiness score from 0 to 100.")
    identifiedGaps: list = Field(..., description="Requirement gaps identified.")
    ragChecklistUsed: list = Field(..., description="QA/RAG checklist used.")
    qaLeadActionRequired: bool = Field(..., description="Whether QA Lead action is required.")
    approvalRecommendation: str = Field(..., description="Approve, Needs QA Lead Review, or Reject and request clarification.")
    qaLeadDecisionStatus: str = Field(..., description="QA Lead decision status.")


class AgentOutput(BaseModel):
    model_config = ConfigDict(extra="allow")

    processingStatus: str = Field(..., description="Processing outcome.")
    requirementTitle: str = Field(..., description="Fetched Azure DevOps requirement title.")
    requirementDescription: str = Field(..., description="Fetched Azure DevOps requirement description.")
    acceptanceCriteria: str = Field(..., description="Fetched Azure DevOps acceptance criteria.")
    qaAnalysisSummary: AgentOutputQaAnalysisSummary = Field(..., description="QA analysis summary.")
    requirementQualityAnalysis: AgentOutputRequirementQualityAnalysis = Field(..., description="Requirement quality analysis.")
    qaLeadNotificationRequired: bool = Field(..., description="Whether QA Lead notification is required.")
    adoUpdateStatus: str = Field(..., description="ADO write-back status.")


# -----------------------------
# Azure DevOps Helper Functions
# -----------------------------
def _strip_html(value: str | None) -> str:
    if not value:
        return ""

    value = re.sub(r"<br\s*/?>", "\n", value, flags=re.IGNORECASE)
    value = re.sub(r"</p\s*>", "\n", value, flags=re.IGNORECASE)
    value = re.sub(r"<[^>]+>", "", value)
    value = html.unescape(value)
    value = re.sub(r"\n\s*\n\s*\n+", "\n\n", value)

    return value.strip()


def _asset_to_text(asset) -> str:
    """
    Safely extract value from UiPath asset response.
    Works for common SDK response shapes and falls back to string conversion.
    """
    if asset is None:
        return ""

    if isinstance(asset, str):
        return asset.strip()

    if isinstance(asset, dict):
        for key in ("value", "Value", "text", "Text"):
            if key in asset and asset[key] is not None:
                return str(asset[key]).strip()

    for attr in ("value", "Value", "text", "Text"):
        if hasattr(asset, attr):
            value = getattr(asset, attr)
            if value is not None:
                return str(value).strip()

    return str(asset).strip()


def _get_asset_value(asset_name: str) -> str:
    sdk = UiPath()
    asset = sdk.assets.retrieve(name=asset_name)
    return _asset_to_text(asset)


def _get_ado_config() -> tuple[str, str, str]:
    """
    Priority:
    1. Environment variables - useful for local/debug runs.
    2. Orchestrator Assets - required for published jobs started from the React app.
    """
    org = os.getenv("AZURE_DEVOPS_ORG", "").strip()
    project = os.getenv("AZURE_DEVOPS_PROJECT", "").strip()
    pat = os.getenv("AZURE_DEVOPS_PAT", "").strip()

    if org and project and pat:
        return org, project, pat

    try:
        org = org or _get_asset_value("AzureDevOps_Org")
        project = project or _get_asset_value("AzureDevOps_Project")
        pat = pat or _get_asset_value("AzureDevOps_PAT")
    except Exception as error:
        print(f"Failed to read Azure DevOps assets: {error}")

    return org, project, pat


def fetch_azure_devops_requirement(requirement_id: str) -> dict:
    org, project, pat = _get_ado_config()

    if not org or not project or not pat:
        return {
            "success": False,
            "status": "Azure DevOps configuration is missing. Please configure AZURE_DEVOPS_ORG, AZURE_DEVOPS_PROJECT, and AZURE_DEVOPS_PAT.",
            "httpStatus": None,
            "data": {},
        }

    encoded_project = urllib.parse.quote(project)
    encoded_requirement_id = urllib.parse.quote(str(requirement_id))

    url = (
        f"https://dev.azure.com/{org}/{encoded_project}"
        f"/_apis/wit/workitems/{encoded_requirement_id}"
        f"?api-version=7.1&$expand=all"
    )

    token = base64.b64encode(f":{pat}".encode("utf-8")).decode("utf-8")

    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Basic {token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
        method="GET",
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response_body = response.read().decode("utf-8")
            payload = json.loads(response_body)

            fields = payload.get("fields", {})

            requirement = {
                "id": str(payload.get("id", requirement_id)),
                "title": fields.get("System.Title", ""),
                "description": _strip_html(fields.get("System.Description", "")),
                "acceptanceCriteria": _strip_html(
                    fields.get("Microsoft.VSTS.Common.AcceptanceCriteria", "")
                ),
                "state": fields.get("System.State", ""),
                "areaPath": fields.get("System.AreaPath", ""),
                "tags": fields.get("System.Tags", ""),
                "workItemType": fields.get("System.WorkItemType", ""),
                "url": payload.get("url", ""),
            }

            return {
                "success": True,
                "status": "Requirement fetched successfully from Azure DevOps.",
                "httpStatus": response.status,
                "data": requirement,
            }

    except urllib.error.HTTPError as error:
        error_body = ""
        try:
            error_body = error.read().decode("utf-8")
        except Exception:
            error_body = ""

        if error.code == 401 or error.code == 403:
            status = "Azure DevOps authentication failed. Please verify PAT permissions."
        elif error.code == 404:
            status = f"Requirement not found in Azure DevOps. Work item ID: {requirement_id}"
        else:
            status = f"Failed to fetch requirement from Azure DevOps. Status Code: {error.code}"

        return {
            "success": False,
            "status": status,
            "httpStatus": error.code,
            "data": {
                "errorBody": error_body[:1000],
            },
        }

    except Exception as error:
        return {
            "success": False,
            "status": f"Unexpected error while fetching Azure DevOps requirement: {str(error)}",
            "httpStatus": None,
            "data": {},
        }


# -----------------------------
# Agent Messages
# -----------------------------
def create_messages(state: AgentInput) -> Sequence[SystemMessage | HumanMessage]:
    requirement_id = getattr(state, "requirementId", "") or ""
    submitted_by = getattr(state, "submittedBy", "") or ""
    environment = getattr(state, "environment", "SQA") or "SQA"

    current_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if not requirement_id.strip() or not submitted_by.strip():
        fetched_requirement = {
            "success": False,
            "status": "Missing required input: requirementId and submittedBy are both mandatory.",
            "httpStatus": None,
            "data": {},
        }
    else:
        fetched_requirement = fetch_azure_devops_requirement(requirement_id.strip())

    system_prompt_content = """
## Role

You are QualityOpsRequirementAgent, a coded QA requirement fetch and analysis agent.

You receive requirementId, submittedBy, and environment.
The requirement content is fetched directly from Azure DevOps by the coded agent before the LLM analysis step.

Your job is to analyze ONLY the fetched Azure DevOps content and return a structured JSON response matching the output schema.

## Important Rules

- Do not fabricate requirement title, description, or acceptance criteria.
- Use only the fetched requirement JSON provided in the user message.
- If fetch failed, return a clear failure response.
- Do not expose PAT, credentials, headers, or internal connection details.
- Do not call external tools.
- Return only valid JSON matching the output schema.
- No markdown.
- No code fences.
- No explanatory text.

## Readiness Scoring Rules

Start with 100 and reduce:
- Missing requirement description: minus 25
- Missing acceptance criteria: minus 30
- Missing validation rules: minus 10
- Missing error messages: minus 10
- Missing negative scenarios or edge cases: minus 10
- Missing non-functional requirements: minus 5
- Missing integration/dependency details: minus 10
- Missing audit/logging expectations for critical workflows: minus 5
- Unclear expected behavior or pass/fail condition: minus 15

Minimum score is 0.

## Readiness Status Rules

- Score 85 or higher and no critical gaps: Ready
- Score 60 to 84: Needs Review
- Score below 60 or critical gaps: Not Ready

Critical gaps:
- Missing acceptance criteria
- Missing requirement description
- Unclear expected behavior
- Unclear pass/fail conditions for a high-risk workflow

## QA Lead Rules

If Ready:
- humanReviewRequired = false
- qaLeadNotificationRequired = false
- qaLeadActionRequired = false
- approvalRecommendation = "Approve"
- qaLeadDecisionStatus = "Auto-approved for scenario generation"
- nextStep = "Generate test scenarios"

If Needs Review:
- humanReviewRequired = true
- qaLeadNotificationRequired = true
- qaLeadActionRequired = true
- approvalRecommendation = "Needs QA Lead Review"
- qaLeadDecisionStatus = "Pending QA Lead Approval"
- nextStep = "Notify QA Lead for approval"

If Not Ready:
- humanReviewRequired = true
- qaLeadNotificationRequired = true
- qaLeadActionRequired = true
- approvalRecommendation = "Reject and request clarification"
- qaLeadDecisionStatus = "Pending QA Lead Approval"
- nextStep = "Request requirement clarification"

## RAG / QA Checklist Used

Always include:
- Definition of Ready
- Acceptance Criteria Checklist
- QA Test Design Standard
- Healthcare Workflow Validation Checklist
- Regression Impact Checklist

## ADO Write-back

For this Phase 1 version, do not write back to Azure DevOps.
Always set adoUpdateStatus to:
"ADO write-back skipped in Phase 1 coded agent fetch validation."
"""

    enhanced_system_prompt = (
        AGENT_SYSTEM_PROMPT_TEMPLATE
        .replace("{{systemPrompt}}", system_prompt_content)
        .replace("{{currentDate}}", current_date)
        .replace("{{agentName}}", "QualityOpsRequirementAgent")
    )

    user_payload = {
        "requirementId": requirement_id,
        "submittedBy": submitted_by,
        "environment": environment,
        "azureDevOpsFetchResult": fetched_requirement,
    }

    return [
        SystemMessage(content=enhanced_system_prompt),
        HumanMessage(
            content=interpolate_legacy_message(
                """
Analyze the following Azure DevOps requirement fetch result and return only valid JSON matching the output schema.

Input payload:
{{payload}}

Required JSON structure:
{
  "processingStatus": "",
  "requirementTitle": "",
  "requirementDescription": "",
  "acceptanceCriteria": "",
  "qaAnalysisSummary": {
    "impactedModules": [],
    "changeType": "",
    "riskLevel": "",
    "testingScope": [],
    "suggestedTestFocus": [],
    "humanReviewRequired": true,
    "nextStep": ""
  },
  "requirementQualityAnalysis": {
    "readinessStatus": "",
    "readinessScore": 0,
    "identifiedGaps": [],
    "ragChecklistUsed": [],
    "qaLeadActionRequired": true,
    "approvalRecommendation": "",
    "qaLeadDecisionStatus": ""
  },
  "qaLeadNotificationRequired": true,
  "adoUpdateStatus": "ADO write-back skipped in Phase 1 coded agent fetch validation."
}
""",
                {"payload": json.dumps(user_payload, ensure_ascii=False)},
            )
        ),
    ]


# -----------------------------
# Create Agent Graph
# -----------------------------
graph = create_agent(
    model=llm,
    messages=create_messages,
    tools=[],
    input_schema=AgentInput,
    output_schema=AgentOutput,
)