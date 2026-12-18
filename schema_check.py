"""Part A, Task 4: validate subscriber records against a fixed schema. The validator never normalises."""

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04",
                                                            "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = {"", "NA", "null", "None"}


def safe_int(value):
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def safe_float(value):
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def is_missing(value):
    return value is None or str(value).strip() in MISSING


def validate_record(record, schema):
    """Return a list of (field, rule) pairs for every rule the record breaks.

    Order per field: required (stops further checks), type (stops further checks), min, max, allowed.
    """
    errors = []
    for field, rules in schema.items():
        value = record.get(field)
        if is_missing(value):
            if rules.get("required"):
                errors.append((field, "required"))
            continue
        kind = rules.get("type", "str")
        if kind == "int":
            converted = safe_int(value)
        elif kind == "float":
            converted = safe_float(value)
        else:
            converted = value
        if converted is None:
            errors.append((field, "type"))
            continue
        if "min" in rules and converted < rules["min"]:
            errors.append((field, "min"))
        if "max" in rules and converted > rules["max"]:
            errors.append((field, "max"))
        if "allowed" in rules and converted not in rules["allowed"]:
            errors.append((field, "allowed"))
    return errors
