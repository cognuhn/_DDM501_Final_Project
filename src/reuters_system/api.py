"""Local routing/feedback API; intentionally exposes no retraining execution."""
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, field_validator
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from .feedback import Store, validate_feedback
from .model import load_bundle, classify, explain_linear
from .reviews import initialize_reviews, register_reviews


class Document(BaseModel):
    text: str = Field(min_length=1,max_length=100000)
    document_id: str | None = Field(default=None,max_length=256)

    @field_validator('text')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('Text must not be blank')
        return value


class Feedback(Document):
    decision: Literal['confirmed','rejected_ood']
    labels: list[str] = Field(max_length=90)
    reviewer: str = Field(min_length=1,max_length=256)


class Explanation(Document):
    label: str = Field(max_length=64)
    method: Literal['linear','lime'] = 'linear'


def create_app(artifact=None, db_path=None):
    artifact = artifact or os.environ.get('REUTERS_ARTIFACT','artifacts/active.json')
    db_path = db_path or os.environ.get('REUTERS_DB','data/events.sqlite3')
    registry=CollectorRegistry()
    predictions=Counter('reuters_predictions_total','Routing decisions',['status'],registry=registry)
    latency=Histogram('reuters_inference_seconds','Complete in-process classification duration',registry=registry)
    feedback_count=Counter('reuters_feedback_total','Human reviewed feedback',['decision'],registry=registry)

    @asynccontextmanager
    async def lifespan(app):
        app.state.store=Store(db_path)
        initialize_reviews(app.state.store)
        app.state.bundle=None
        try:
            app.state.bundle=load_bundle(artifact)
        except (FileNotFoundError,ValueError,OSError):
            pass
        yield

    app=FastAPI(title='Document Classification System',version='1.0.0',lifespan=lifespan)

    @app.get('/',include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).parent/'static'/'index.html')

    def ready_bundle():
        bundle=getattr(app.state,'bundle',None)
        if bundle is None:
            raise HTTPException(503,'A trained local model artifact is required')
        return bundle

    @app.get('/health')
    def health():
        return {'status':'alive'}

    @app.get('/ready')
    def ready():
        return {'status':'ready','model_version':ready_bundle()['version']}

    @app.get('/metrics')
    def metrics():
        return Response(generate_latest(registry),media_type=CONTENT_TYPE_LATEST)

    @app.post('/v1/classify')
    def route(doc: Document):
        bundle=ready_bundle()
        start=time.perf_counter()
        result=classify(bundle,doc.text)
        latency.observe(time.perf_counter()-start)
        predictions.labels(status=result['status']).inc()
        app.state.store.event(doc.document_id,result)
        return result

    @app.post('/v1/feedback',status_code=201)
    def feedback(doc: Feedback):
        bundle=ready_bundle()
        row=doc.model_dump()
        try:
            validate_feedback(row,bundle['metadata'])
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
        event_id=app.state.store.feedback(row,bundle['version'])
        feedback_count.labels(decision=doc.decision).inc()
        return {'feedback_id':event_id,'status':'awaiting_offline_review_and_evaluation','model_version':bundle['version']}

    @app.post('/v1/explain')
    def explain(doc: Explanation):
        bundle=ready_bundle()
        try:
            if doc.method=='lime':
                from .model import explain_lime
                return explain_lime(bundle,doc.text,doc.label)
            return explain_linear(bundle,doc.text,doc.label)
        except (ValueError,ImportError) as exc:
            raise HTTPException(422,str(exc)) from exc

    register_reviews(app, ready_bundle)
    return app


app=create_app()
