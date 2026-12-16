"""FastAPI inference service. The model is loaded ONCE at startup (lifespan), never per request.

  GET  /health   liveness and model information
  POST /predict  body {"image": [[...28 floats...] x 28]}  ->  10 class probabilities
Invalid input always gives a 400 response with a clear message (never a 500)."""
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, List, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .model import DEFAULT_CARD, DEFAULT_MODEL, OnnxModel
from .monitoring import DEFAULT_LOG_DIR, RequestLogger, input_features, input_hash
from .preprocessing import CLASS_NAMES, MAX_VALUE, MIN_VALUE, InputError, validate_image


class PredictRequest(BaseModel):
    image: List[List[Any]] = Field(..., description="28 rows of 28 normalised float32 pixels: (pixel/255 - 0.2860) / 0.3530")


class PredictResponse(BaseModel):
    prediction: int
    label: str
    confidence: float
    probabilities: List[float] = Field(..., description="10 class probabilities, sum to 1")
    latency_ms: float
    request_id: str


def create_app(model_path=None, card_path=None, log_dir=None, clock=time.time):
    """Application factory. `clock` can be replaced (the drift simulation uses a simulated clock)."""
    model_path = Path(model_path or os.environ.get("LAB10_MODEL", DEFAULT_MODEL))
    card_path = Path(card_path or os.environ.get("LAB10_CARD", DEFAULT_CARD))
    log_dir = Path(log_dir or os.environ.get("LAB10_LOG_DIR", DEFAULT_LOG_DIR))

    @asynccontextmanager
    async def lifespan(app):
        app.state.model = OnnxModel(model_path, card_path)     # loaded once, shared by all requests
        app.state.logger = RequestLogger(log_dir)
        app.state.started = time.time()
        yield

    app = FastAPI(title="Fashion-MNIST inference service", version="1.0", lifespan=lifespan)

    def _log(request, status, **fields):
        rid = fields.pop("request_id", uuid.uuid4().hex[:12])
        request.app.state.logger.log(clock(), request_id=rid, status=status, **fields)

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError):
        # the body is not valid JSON or does not have the form {"image": [[...], ...]}
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", []) if x != "body") or "body"
        msg = (f"invalid request body at '{loc}': {first.get('msg', 'cannot be parsed')}. "
               f"Expected JSON {{\"image\": [[...28 numbers...] x 28 rows]}}")
        _log(request, 400, error=msg)
        return JSONResponse(status_code=400, content={"error": "invalid_input", "message": msg})

    @app.exception_handler(InputError)
    async def input_error(request: Request, exc: InputError):
        _log(request, 400, error=str(exc))
        return JSONResponse(status_code=400, content={"error": "invalid_input", "message": str(exc)})

    @app.get("/health")
    async def health(request: Request):
        m: Optional[OnnxModel] = getattr(request.app.state, "model", None)
        if m is None:
            return JSONResponse(status_code=503, content={"status": "unavailable", "model_loaded": False})
        return {"status": "ok", "model_loaded": True, "model_sha256": m.sha256,
                "model_accuracy": m.card.get("test_accuracy_full"),
                "uptime_s": round(clock() - request.app.state.started, 1),
                "input": {"shape": [28, 28], "dtype": "float32", "range": [round(MIN_VALUE, 4), round(MAX_VALUE, 4)]},
                "output": {"classes": CLASS_NAMES}}

    @app.post("/predict", response_model=PredictResponse)
    async def predict(body: PredictRequest, request: Request):
        t0 = time.perf_counter()
        batch = validate_image(body.image)                      # raises InputError -> 400
        probs = request.app.state.model.predict_proba(batch)[0]
        k = int(probs.argmax())
        latency = (time.perf_counter() - t0) * 1e3
        rid = uuid.uuid4().hex[:12]
        _log(request, 200, request_id=rid, input_hash=input_hash(batch), prediction=k,
             confidence=round(float(probs[k]), 6), latency_ms=round(latency, 3), **input_features(batch))
        return PredictResponse(prediction=k, label=CLASS_NAMES[k], confidence=float(probs[k]),
                               probabilities=[float(p) for p in probs], latency_ms=latency, request_id=rid)

    return app


app = create_app()
