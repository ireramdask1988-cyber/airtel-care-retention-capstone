"""Part E1, Task 1: one extraction contract, used both to write the prompt and to check the reply."""
import json

# The single definition. The prompt and the checker are both built from this dictionary.
CONTRACT = {
    "reasoning": {"type": "string", "rule": "one sentence"},
    "customer_name": {"type": "string_or_null"},
    "product": {"type": "string_or_null"},
    "issue_type": {"type": "enum", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "enum", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number_or_null", "rule": "a boolean is not a number"},
}

INSTRUCTION = "Write only valid JSON following this contract"


def clean_for_prompt(text):
    """Drop exclamation marks and collapse all runs of whitespace to one space."""
    return " ".join(text.replace("!", "").split())


def contract_text(contract=CONTRACT):
    return json.dumps(contract, separators=(",", ":"))


def build_prompt(text, feedback=""):
    """Instruction, contract, optional feedback, and last the MESSAGE: line."""
    lines = [INSTRUCTION, contract_text()]
    if feedback:
        lines.append(feedback)                    # always before MESSAGE: so MESSAGE: stays the last line
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Strict parse: a JSON object or ValueError. Nothing is repaired (a code fence is a failure)."""
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("not valid JSON: %s" % exc) from None
    if not isinstance(obj, dict):
        raise ValueError("not a JSON object")
    return obj


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check(result, contract=CONTRACT):
    """Return the list of problems: missing keys, wrong types, values outside the allowed lists."""
    problems = []
    for key, spec in contract.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        v, kind = result[key], spec["type"]
        if kind == "string" and not isinstance(v, str):
            problems.append("%s must be a string" % key)
        elif kind == "string_or_null" and not (v is None or isinstance(v, str)):
            problems.append("%s must be a string or null" % key)
        elif kind == "boolean" and not isinstance(v, bool):
            problems.append("%s must be true or false" % key)
        elif kind == "number_or_null" and not (v is None or _is_number(v)):
            problems.append("%s must be a number or null" % key)
        elif kind == "enum" and v not in spec["allowed"]:
            problems.append("%s must be one of %s" % (key, ", ".join(spec["allowed"])))
    return problems
