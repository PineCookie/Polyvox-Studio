"""Write the API's OpenAPI schema to web/openapi.json, which the web UI's types are generated from.

    uv run python tools/openapi.py
    cd web; npm run gen:api

tests/test_openapi.py fails while the file is out of date. The app is built over empty
temporary folders: the schema depends only on the code.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="polyvox_openapi_") as tmp:
        for name in ("MODELS", "LORA", "DATA"):
            (Path(tmp) / name).mkdir()
            os.environ[f"POLYVOX_{name}_DIR"] = str(Path(tmp) / name)
        os.environ["POLYVOX_UPDATE_CHECK"] = "0"
        from polyvox.server.app import OPENAPI_FILE, create_app, openapi_json

        OPENAPI_FILE.write_text(openapi_json(create_app()), encoding="utf-8", newline="\n")
        print(f"Wrote {OPENAPI_FILE}")


if __name__ == "__main__":
    main()
