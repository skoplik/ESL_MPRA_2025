
def read_bool(s):
    if isinstance(s, bool):
        return s
    elif isinstance(s, str):
        if s.lower() == "false":
            return False
        elif s.lower() == "true":
            return True
        else:
            raise ValueError(
                f"expected bool input to be 'true' or 'false', got '{s}'"
            )
    t = type(s)
    raise TypeError(
        f"read_bool only accepts inputs of type 'bool' or 'str', got '{t}'"
    )


def read_int(s, default=None):
    if s is None:
        return default
    elif isinstance(s, int):
        return s
    elif isinstance(s, float):
        return int(s)
    elif isinstance(s, str):
        if not s and default is not None:
            return default
        elif not s:
            raise ValueError(
                f"read_int: empty string argument with no default"
            )
        return int(s)
    else:
        t = type(s)
        raise TypeError(
            f"read_int: expected int to be int, float or str, got {t}"
        )


def read_float(s, default=None):
    if s is None:
        return default
    elif isinstance(s, bool):
        raise TypeError(f"read_float: bool '{s}' is not a valid float")
    elif isinstance(s, int):
        return s
    elif isinstance(s, float):
        return s
    elif isinstance(s, str):
        if not s and default is not None:
            return default
        elif not s:
            raise ValueError(
                f"read_float: empty string argument with no default"
            )
        return float(s)
    else:
        t = type(s)
        raise TypeError(
            f"read_float: expected int, float, or None; got {t}"
        )


def get_id_col(df):
    if "Reference" in df:
        return "Reference"
    elif "var_id" in df:
        return "var_id"
    elif "Variant_ID" in df:
        return "Variant_ID"
    elif "Variant ID" in df:
        return "Variant ID"
    raise ValueError("ID column not found for df")
