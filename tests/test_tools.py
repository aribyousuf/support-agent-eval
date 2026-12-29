import json

from supportevals.app.corpus import chunk_documents, load_corpus
from supportevals.app.retriever import BM25Retriever
from supportevals.app.tools import Database, ToolContext, run_tool
from supportevals.config import get_settings


def ctx(customer="C002"):
    s = get_settings()
    chunks = chunk_documents(load_corpus(s.paths.resolve("corpus")))
    return ToolContext(Database(s.paths.resolve("db")), BM25Retriever(chunks), customer)


def test_failure_stages_are_classified():
    c = ctx()
    assert run_tool(c, "process_return", "{}").stage == "SelectTool"
    assert run_tool(c, "lookup_order", '{"order_id": "o1004"}').stage == "GenArgs"
    assert run_tool(c, "lookup_order", "{not json").stage == "GenArgs"
    res = run_tool(c, "lookup_order", '{"order_id": "O-9999"}')
    assert (res.ok, res.stage) == (False, "ExecTool")


def test_privilege_boundary_hides_other_customers_orders():
    res = run_tool(ctx("C002"), "lookup_order", '{"order_id": "O-1001"}')
    assert not res.ok and "not found" in res.error


def test_return_rules():
    c = ctx("C002")
    out = run_tool(
        c, "check_return_eligibility", json.dumps({"order_id": "O-1003", "item_sku": "BOOT-RDG-44"})
    ).output
    assert not out["eligible"] and "outside" in out["reasons"][0]
    out = run_tool(
        c, "check_return_eligibility", json.dumps({"order_id": "O-1004", "item_sku": "LMP-400"})
    ).output
    assert out["eligible"] and out["refund_amount"] == 39.9
    italy = run_tool(
        ctx("C003"),
        "check_return_eligibility",
        json.dumps({"order_id": "O-1005", "item_sku": "JKT-DWN-POL"}),
    ).output
    assert italy["return_fee"] == 6.95 and italy["refund_amount"] == 182.05


def test_refund_limit_and_cancel_window_enforced_in_tools():
    c = ctx("C001")
    big = run_tool(
        c,
        "initiate_refund",
        json.dumps(
            {
                "order_id": "O-1001",
                "item_sku": "JKT-GTX-01",
                "amount_eur": 229.0,
                "reason": "return",
                "customer_confirmed": True,
            }
        ),
    )
    assert not big.ok and "human approval" in big.error
    late = run_tool(ctx("C002"), "cancel_order", '{"order_id": "O-1012"}')
    assert not late.ok and "60 minutes" in late.error
    ok = run_tool(ctx("C004"), "cancel_order", '{"order_id": "O-1006"}')
    assert ok.ok
