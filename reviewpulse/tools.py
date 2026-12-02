"""Tools the agent can call, with JSON schemas and argument validation.

Each tool is a plain Python function over a ReviewContext. The schema is
what the LLM sees; `validate_args` checks the model's arguments before the
function runs, so a bad call becomes an error message the model can
recover from instead of a crash.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from . import analytics as A


@dataclass
class ReviewContext:
    """Everything the tools need, computed once per app."""

    df: pd.DataFrame
    app_name: str = "the app"
    topics: list[dict] = field(default_factory=list)
    assigned: pd.DataFrame = field(default_factory=pd.DataFrame)
    search_index: A.ReviewSearch | None = None

    @classmethod
    def build(cls, df: pd.DataFrame, app_name: str = "the app", n_topics: int = 6,
              encoder=None, client=None):
        """Precompute topics and the search index.

        encoder: optional embedding function -> hybrid search (see semantic.py)
        client:  optional LLM client -> human-readable topic names (llm_labels.py)
        """
        topics, assigned = A.extract_topics(df, n_topics=n_topics)
        if client is not None:
            from .llm_labels import label_topics
            topics = label_topics(topics, df, client)
        if encoder is not None:
            from .semantic import HybridSearch
            index = HybridSearch(df, encoder)
        else:
            index = A.ReviewSearch(df)
        return cls(df=df, app_name=app_name, topics=topics, assigned=assigned,
                   search_index=index)

    @property
    def versions(self) -> list[str]:
        return A.order_versions(self.df["version"])


# ----------------------------------------------------------------------------- #
# Tool implementations
# ----------------------------------------------------------------------------- #
def get_release_health(ctx: ReviewContext, last_n: int = 6) -> dict:
    summ = A.version_summary(ctx.df).tail(last_n)
    return {"app": ctx.app_name, "total_reviews": int(len(ctx.df)),
            "versions": summ.to_dict(orient="records")}


def find_regressions(ctx: ReviewContext, min_reviews: int = 15) -> dict:
    flags = A.detect_regressions(ctx.df, min_reviews=min_reviews)
    return {"regressions": flags,
            "method": "mean-rating drop >= 0.3 stars vs previous release, "
                      "95% bootstrap CI entirely below zero"}


def get_top_issues(ctx: ReviewContext, version: str | None = None, top: int = 5) -> dict:
    topics = ctx.topics
    if version:
        if version not in ctx.versions:
            return {"error": f"unknown version {version!r}", "known_versions": ctx.versions}
        share = A.topic_share_by_version(ctx.df, ctx.assigned)
        if version not in share.index:
            return {"version": version, "issues": []}
        row = share.loc[version]
        topics = sorted(
            [dict(t, share_in_version_pct=float(row.get(t["topic_id"], 0.0))) for t in topics],
            key=lambda t: t["share_in_version_pct"], reverse=True,
        )
        topics = [t for t in topics if t["share_in_version_pct"] > 0]
    return {"version": version or "all", "issues": topics[:top],
            "note": "topics are learned from 1-2 star reviews"}


def explain_release(ctx: ReviewContext, version: str) -> dict:
    return A.release_diff(ctx.df, ctx.topics, ctx.assigned, version)


def search_reviews(ctx: ReviewContext, query: str, version: str | None = None,
                   max_rating: int | None = None, k: int = 5) -> dict:
    if version and version not in ctx.versions:
        return {"error": f"unknown version {version!r}", "known_versions": ctx.versions}
    hits = ctx.search_index.search(query, k=k, version=version, max_rating=max_rating)
    return {"query": query, "results": hits}


# ----------------------------------------------------------------------------- #
# Registry
# ----------------------------------------------------------------------------- #
@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., dict]

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description,
                             "parameters": self.parameters}}


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or [],
            "additionalProperties": False}


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("get_release_health",
         "Review count, average star rating and % negative (1-2 star) reviews for each "
         "recent app version, oldest to newest.",
         _obj({"last_n": {"type": "integer", "minimum": 1, "maximum": 20,
                          "description": "How many most recent versions to return"}}),
         get_release_health),
    Tool("find_regressions",
         "Detect releases whose rating dropped significantly versus the previous release.",
         _obj({"min_reviews": {"type": "integer", "minimum": 5, "maximum": 200}}),
         find_regressions),
    Tool("get_top_issues",
         "Recurring complaint themes learned from 1-2 star reviews, overall or for one version. "
         "Each issue includes example_review_ids.",
         _obj({"version": {"type": "string"},
               "top": {"type": "integer", "minimum": 1, "maximum": 10}}),
         get_top_issues),
    Tool("explain_release",
         "Compare one version with the release before it: rating change and which complaint "
         "themes grew the most. Use this to explain why a release did badly.",
         _obj({"version": {"type": "string"}}, ["version"]),
         explain_release),
    Tool("search_reviews",
         "Keyword search over review text. Returns matching reviews with review_id, version, "
         "rating and text. Use it to find evidence and quotes.",
         _obj({"query": {"type": "string", "minLength": 2},
               "version": {"type": "string"},
               "max_rating": {"type": "integer", "minimum": 1, "maximum": 5},
               "k": {"type": "integer", "minimum": 1, "maximum": 10}}, ["query"]),
         search_reviews),
]}

_TYPES = {"integer": int, "string": str, "number": (int, float), "boolean": bool}


def validate_args(tool: Tool, args: Any) -> tuple[dict, str | None]:
    """Check arguments against the tool's schema. Returns (clean_args, error)."""
    if not isinstance(args, dict):
        return {}, "arguments must be a JSON object"
    props = tool.parameters["properties"]
    for req in tool.parameters.get("required", []):
        if args.get(req) in (None, ""):
            return {}, f"missing required argument {req!r}"
    clean = {}
    for key, value in args.items():
        if key not in props:
            return {}, f"unknown argument {key!r}; allowed: {sorted(props)}"
        if value is None:
            continue
        spec = props[key]
        expected = _TYPES[spec["type"]]
        if spec["type"] == "integer" and isinstance(value, str) and value.isdigit():
            value = int(value)  # models sometimes send numbers as strings
        if spec["type"] == "string" and isinstance(value, (int, float)):
            value = str(value)  # e.g. version 9.3 sent as a number
        if not isinstance(value, expected) or isinstance(value, bool) and expected is int:
            return {}, f"argument {key!r} must be {spec['type']}"
        if "minimum" in spec and value < spec["minimum"]:
            return {}, f"argument {key!r} must be >= {spec['minimum']}"
        if "maximum" in spec and value > spec["maximum"]:
            return {}, f"argument {key!r} must be <= {spec['maximum']}"
        if "minLength" in spec and len(value.strip()) < spec["minLength"]:
            return {}, f"argument {key!r} is too short"
        clean[key] = value
    return clean, None


def call_tool(ctx: ReviewContext, name: str, args: Any) -> dict:
    """Validate and run a tool. Never raises: errors come back as {'error': ...}."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"unknown tool {name!r}", "available_tools": sorted(TOOLS)}
    clean, err = validate_args(tool, args)
    if err:
        return {"error": err}
    try:
        return tool.fn(ctx, **clean)
    except Exception as exc:  # a tool bug should not kill the conversation
        return {"error": f"{type(exc).__name__}: {exc}"}
