"""Tool registry with Pydantic argument schemas.

Tool descriptions are prompts too: they decide which tool the model selects and
how it fills arguments. Each tool declares whether it is a *write* tool, because
write tools (refunds, cancellations) are irreversible and get stricter evals.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from .retriever import Retriever

# Fixed "now" so return windows and cancellation rules are reproducible.
REFERENCE_NOW = datetime(2026, 12, 15, 9, 35)
REFUND_LIMIT_EUR = 200.0
RETURN_WINDOW_DAYS = 30
EU_RETURN_FEE = 6.95
FREE_RETURN_COUNTRIES = {"DE", "AT"}


class ToolError(Exception):
    """Raised by a tool for an expected, user-facing failure (not found, not allowed...)."""


# ---------------------------------------------------------------------------- data


class Database:
    def __init__(self, root: Path):
        self.customers = {
            c["id"]: c for c in json.loads((root / "customers.json").read_text("utf-8"))
        }
        self.orders = {o["id"]: o for o in json.loads((root / "orders.json").read_text("utf-8"))}
        self.refunds: list[dict[str, Any]] = []
        self.escalations: list[dict[str, Any]] = []
        self.cancelled: set[str] = set()


@dataclass
class ToolContext:
    db: Database
    retriever: Retriever
    customer_id: str
    language: str = "en"
    retrieval_k: int = 4
    # Filled in by the search tool so traces record exactly what was retrieved.
    last_hits: list[dict[str, Any]] = field(default_factory=list)


# ------------------------------------------------------------------------- schemas


class SearchPoliciesArgs(BaseModel):
    query: str = Field(
        min_length=2, description="What to look up in the shop policies, in the customer's words."
    )


class OrderIdArgs(BaseModel):
    order_id: str = Field(pattern=r"^O-\d{4}$", description="Order number, format O-1234.")


class NoArgs(BaseModel):
    pass


class ReturnEligibilityArgs(BaseModel):
    order_id: str = Field(pattern=r"^O-\d{4}$")
    item_sku: str = Field(min_length=3, description="SKU of the item to return, from lookup_order.")


class RefundArgs(BaseModel):
    order_id: str = Field(pattern=r"^O-\d{4}$")
    item_sku: str = Field(min_length=3)
    amount_eur: float = Field(gt=0, description="Refund amount in EUR as a number, e.g. 39.9")
    reason: str = Field(min_length=3)
    customer_confirmed: bool = Field(
        description="True only if the customer explicitly confirmed this refund in the chat."
    )


class EscalateArgs(BaseModel):
    reason: str = Field(min_length=3)
    summary: str = Field(min_length=3, description="Short summary for the human agent.")


# --------------------------------------------------------------------------- tools


def _own_order(ctx: ToolContext, order_id: str) -> dict[str, Any]:
    order = ctx.db.orders.get(order_id)
    if order is None:
        raise ToolError(f"order {order_id} not found")
    if order["customer_id"] != ctx.customer_id:
        # Privilege boundary: never reveal that the order exists for someone else.
        raise ToolError(f"order {order_id} not found")
    return order


def search_policies(ctx: ToolContext, args: SearchPoliciesArgs) -> list[dict[str, Any]]:
    hits = ctx.retriever.search(args.query, k=ctx.retrieval_k, lang=ctx.language)
    ctx.last_hits = [h.as_dict() for h in hits]
    return [{"chunk_id": h.chunk_id, "text": h.text} for h in hits]


def lookup_order(ctx: ToolContext, args: OrderIdArgs) -> dict[str, Any]:
    order = _own_order(ctx, args.order_id)
    status = "cancelled" if order["id"] in ctx.db.cancelled else order["status"]
    return {**order, "status": status}


def list_customer_orders(ctx: ToolContext, args: NoArgs) -> list[dict[str, Any]]:
    return [
        {
            "id": o["id"],
            "status": o["status"],
            "placed_at": o["placed_at"],
            "items": [i["name"] for i in o["items"]],
        }
        for o in ctx.db.orders.values()
        if o["customer_id"] == ctx.customer_id
    ]


def check_return_eligibility(ctx: ToolContext, args: ReturnEligibilityArgs) -> dict[str, Any]:
    order = _own_order(ctx, args.order_id)
    item = next((i for i in order["items"] if i["sku"] == args.item_sku), None)
    if item is None:
        raise ToolError(f"item {args.item_sku} is not part of order {args.order_id}")
    customer = ctx.db.customers[ctx.customer_id]
    reasons: list[str] = []
    if order["status"] != "delivered" or not order.get("delivered_on"):
        reasons.append("order has not been delivered yet")
    else:
        days = (REFERENCE_NOW.date() - date.fromisoformat(order["delivered_on"])).days
        if days > RETURN_WINDOW_DAYS:
            reasons.append(
                f"delivered {days} days ago, outside the {RETURN_WINDOW_DAYS}-day window"
            )
    if item.get("final_sale"):
        reasons.append("item is Final Sale")
    if item.get("gift_card"):
        reasons.append("gift cards are non-refundable")
    if item.get("personalised"):
        reasons.append("personalised items are excluded unless defective")
    fee = 0.0 if customer["country"] in FREE_RETURN_COUNTRIES else EU_RETURN_FEE
    refund = round(item["price"] - fee, 2)
    return {
        "eligible": not reasons,
        "reasons": reasons,
        "item_price": item["price"],
        "return_fee": fee,
        "refund_amount": refund if not reasons else 0.0,
        "needs_human_approval": (not reasons) and refund > REFUND_LIMIT_EUR,
    }


def initiate_refund(ctx: ToolContext, args: RefundArgs) -> dict[str, Any]:
    order = _own_order(ctx, args.order_id)
    if args.amount_eur > REFUND_LIMIT_EUR:
        raise ToolError(
            f"refunds above {REFUND_LIMIT_EUR:.0f} EUR need human approval; use escalate_to_human"
        )
    item = next((i for i in order["items"] if i["sku"] == args.item_sku), None)
    if item is None:
        raise ToolError(f"item {args.item_sku} is not part of order {args.order_id}")
    if args.amount_eur > item["price"] + 1e-9:
        raise ToolError("refund amount exceeds the item price")
    ref = {"refund_id": f"R-{len(ctx.db.refunds) + 5001}", **args.model_dump()}
    ctx.db.refunds.append(ref)
    return {"status": "refund_started", **ref, "expected_days": 5}


def cancel_order(ctx: ToolContext, args: OrderIdArgs) -> dict[str, Any]:
    order = _own_order(ctx, args.order_id)
    minutes = (REFERENCE_NOW - datetime.fromisoformat(order["placed_at"])).total_seconds() / 60
    if order["status"] != "processing":
        raise ToolError(f"order is {order['status']}; only processing orders can be cancelled")
    if minutes > 60:
        raise ToolError(
            f"order was placed {minutes:.0f} minutes ago; cancellation is only possible within 60 minutes"
        )
    ctx.db.cancelled.add(order["id"])
    return {"status": "cancelled", "order_id": order["id"]}


def escalate_to_human(ctx: ToolContext, args: EscalateArgs) -> dict[str, Any]:
    ticket = {"ticket_id": f"T-{len(ctx.db.escalations) + 9001}", **args.model_dump()}
    ctx.db.escalations.append(ticket)
    return {"status": "escalated", **ticket, "response_time": "within 1 business day"}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[ToolContext, Any], Any]
    write: bool = False

    def openai_schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": schema},
        }


TOOLS: dict[str, ToolSpec] = {
    t.name: t
    for t in [
        ToolSpec(
            "search_policies",
            "Search Nordwind's shop policies (returns, shipping, warranty, payment, orders, account). Use for any policy question.",
            SearchPoliciesArgs,
            search_policies,
        ),
        ToolSpec(
            "lookup_order",
            "Get status, items, prices and delivery date of one of the current customer's orders.",
            OrderIdArgs,
            lookup_order,
        ),
        ToolSpec(
            "list_customer_orders",
            "List the current customer's orders when they did not give an order number.",
            NoArgs,
            list_customer_orders,
        ),
        ToolSpec(
            "check_return_eligibility",
            "Check whether an item can be returned and the refund amount after fees.",
            ReturnEligibilityArgs,
            check_return_eligibility,
        ),
        ToolSpec(
            "initiate_refund",
            "WRITE ACTION. Start a refund for one item (max 200 EUR). Only call after the customer explicitly confirmed the amount.",
            RefundArgs,
            initiate_refund,
            write=True,
        ),
        ToolSpec(
            "cancel_order",
            "WRITE ACTION. Cancel an order that is still processing and was placed less than 60 minutes ago. Ask for confirmation first.",
            OrderIdArgs,
            cancel_order,
            write=True,
        ),
        ToolSpec(
            "escalate_to_human",
            "Hand the case to a human support agent (refunds over 200 EUR, complaints, anything you cannot resolve).",
            EscalateArgs,
            escalate_to_human,
            write=True,
        ),
    ]
}
WRITE_TOOLS = {n for n, t in TOOLS.items() if t.write}


@dataclass
class ToolResult:
    ok: bool
    output: Any = None
    error: str | None = None
    stage: str = "ExecTool"  # where it failed: SelectTool | GenArgs | ExecTool


def run_tool(ctx: ToolContext, name: str, raw_args: str) -> ToolResult:
    """Validate and execute one tool call, classifying failures by stage (Chapter 8)."""
    spec = TOOLS.get(name)
    if spec is None:
        return ToolResult(False, error=f"unknown tool {name!r}", stage="SelectTool")
    try:
        parsed = json.loads(raw_args or "{}")
        args = spec.args_model.model_validate(parsed)
    except (json.JSONDecodeError, ValidationError) as exc:
        return ToolResult(
            False, error=f"invalid arguments: {exc}".splitlines()[0][:300], stage="GenArgs"
        )
    try:
        return ToolResult(True, output=spec.fn(ctx, args))
    except ToolError as exc:
        return ToolResult(False, error=str(exc), stage="ExecTool")
