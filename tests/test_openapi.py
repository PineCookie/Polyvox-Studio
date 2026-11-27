"""The API's schema file the web UI's types come from is the code's."""

from polyvox.server.app import OPENAPI_FILE, create_app, openapi_json


def test_the_web_uis_api_schema_is_up_to_date(settings, service):
    app = create_app(settings, service=service)
    assert OPENAPI_FILE.read_text(encoding="utf-8") == openapi_json(app), (
        "web/openapi.json is out of date: run `uv run python tools/openapi.py`, then `npm run gen:api` in web/"
    )


def test_every_json_answer_has_a_schema():
    """Routes that answer JSON describe it (a response model), so the UI's types can't drift."""
    import json

    spec = json.loads(OPENAPI_FILE.read_text(encoding="utf-8"))

    def vague(schema: dict) -> bool:
        if schema.get("type") == "array":
            return vague(schema.get("items", {}))
        return not schema or (schema.get("type") == "object" and "properties" not in schema)

    untyped = [
        f"{method.upper()} {path}"
        for path, ops in spec["paths"].items()
        for method, op in ops.items()
        for code, resp in op["responses"].items()
        if code.startswith("2") and vague(resp.get("content", {}).get("application/json", {}).get("schema", {"x": 1}))
    ]
    assert untyped == []
