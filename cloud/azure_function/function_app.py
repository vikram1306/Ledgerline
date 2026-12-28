"""Azure Functions v2 Python HTTP Trigger for Robo-Advisor."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cloud.gcp_cloud_function.main import handle_payload

try:
    import azure.functions as func  # type: ignore

    app = func.FunctionApp(http_auth_level=func.AuthLevel.FUNCTION)

    @app.route(route="robo_advisor", methods=["POST", "GET"])
    def robo_advisor(req: func.HttpRequest) -> func.HttpResponse:
        try:
            body = req.get_json()
        except ValueError:
            body = {"action": "optimize"}
        result = handle_payload(body)
        return func.HttpResponse(json.dumps(result), mimetype="application/json", status_code=200)
except ImportError:
    # Allows importing/testing locally without azure-functions SDK installed
    app = None
