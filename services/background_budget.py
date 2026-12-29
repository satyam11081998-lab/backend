"""Pre-authorise bounded OpenAI background requests, separately from learners.

The database atomically consumes the worst-case reservation *before* I/O. A
failed, truncated or rejected completion still counts. No automatic refund.
"""
import json
from decimal import Decimal, ROUND_CEILING

from services.supabase_client import get_supabase_client

# Microdollars/token, equivalent to dollars/million tokens. A new model or
# endpoint must be explicitly costed before entering a background worker.
MODELS = {
    "daily_content": "gpt-4.1-mini",
    "news_classify": "gpt-4o-mini",
    "seo_writer": "gpt-4.1-mini",
    "seo_critique": "gpt-4o-mini",
}
RATES = {"gpt-4.1-mini": ("0.40", "1.60"), "gpt-4o-mini": ("0.15", "0.60")}


class BudgetHold(RuntimeError):
    pass


def reserve(feature, amount):
    try:
        result = get_supabase_client().rpc("mece_reserve_background_ai", {
            "p_feature": feature, "p_microusd": amount,
        }).execute()
    except Exception as exc:
        raise BudgetHold("Background reservation unavailable") from exc
    if result.data is not True:
        raise BudgetHold("Background allowance exhausted")


def estimate(feature, model, kwargs):
    if model not in RATES or MODELS.get(feature) != model:
        raise BudgetHold("Unpriced background model")
    messages = kwargs.get("messages")
    output = kwargs.get("max_tokens")
    if (type(output) is not int or not 0 < output <= 8192 or not isinstance(messages, list)
            or not messages or any(not isinstance(m, dict) or not isinstance(m.get("content"), str)
                                   for m in messages)
            or set(kwargs) - {"messages", "max_tokens", "temperature", "response_format",
                              "frequency_penalty", "presence_penalty", "top_p"}
            or (kwargs.get("response_format") or {}).get("type") not in (None, "json_object")):
        raise BudgetHold("Unbounded background call")
    # Text-only byte-pair encoding: UTF-8 bytes upper-bound content tokens.
    # Include the whole serialised request plus chat framing headroom.
    inputs = len(json.dumps(kwargs, ensure_ascii=False).encode("utf-8")) + 256 + 32 * len(messages)
    rate_in, rate_out = map(Decimal, RATES[model])
    return int((rate_in * inputs + rate_out * output).to_integral_value(rounding=ROUND_CEILING))


def background_client(client, feature, model, kwargs):
    charge = estimate(feature, model, kwargs)
    # An automatic SDK retry would be an unreserved second call.
    client = client.with_options(max_retries=0, timeout=35.0)
    reserve(feature, charge)
    return client
