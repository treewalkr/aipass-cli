import json


def parse(text):
    return json.loads(text)


def legacy_parse(text):
    # Old format: key=value;key=value
    out = {}
    for pair in text.split(";"):
        key, _, value = pair.partition("=")
        out[key] = value
    return out


def dump(obj):
    return json.dumps(obj, sort_keys=True)
