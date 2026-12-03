import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .feedback import validate_feedback


class Review(BaseModel):
    action: Literal['agree', 'correct']
    reviewer: str = Field(min_length=1, max_length=256)
    revision: int = Field(ge=0)
    decision: Literal['confirmed', 'rejected_ood'] | None = None
    labels: list[str] = Field(default_factory=list, max_length=90)


def initialize_reviews(store):
    with store.connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS feedback_reviews (
            feedback_id INTEGER NOT NULL, revision INTEGER NOT NULL,
            entry TEXT NOT NULL, PRIMARY KEY(feedback_id, revision))""")


def register_reviews(app, ready_bundle):
    @app.get('/feedback', include_in_schema=False)
    def page():
        return FileResponse(Path(__file__).parent / 'static' / 'feedback.html')

    @app.get('/v1/feedback')
    def records(ood: bool = False):
        with app.state.store.connect() as db:
            db.execute('BEGIN')
            rows = db.execute('SELECT id,payload,model_version FROM feedback ORDER BY id DESC')
            result = []
            for fid, raw, version in rows:
                current = json.loads(raw)
                if ood and current['decision'] != 'rejected_ood':
                    continue
                entries = db.execute('SELECT entry FROM feedback_reviews WHERE feedback_id=? ORDER BY revision', (fid,))
                history = [json.loads(e[0]) for e in entries]
                result.append(dict(id=fid, current=current, version=version, history=history, revision=len(history)))
            return result

    @app.post('/v1/feedback/{fid}/reviews', status_code=201)
    def save(fid: int, review: Review):
        reviewer = review.reviewer.strip()
        if not reviewer:
            raise HTTPException(422, 'Hãy nhập tên người đánh giá.')
        with app.state.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT payload FROM feedback WHERE id=?', (fid,)).fetchone()
            if row is None:
                raise HTTPException(404, 'Không tìm thấy phản hồi.')
            rev = db.execute('SELECT COUNT(*) FROM feedback_reviews WHERE feedback_id=?', (fid,)).fetchone()[0]
            if review.revision != rev:
                raise HTTPException(409, 'Phản hồi đã thay đổi. Hãy tải lại trang.')
            current = json.loads(row[0])
            before = {k: current[k] for k in ('decision','labels','reviewer')}
            if review.action == 'correct':
                current.update(decision=review.decision, labels=review.labels, reviewer=reviewer)
                try:
                    validate_feedback(current, ready_bundle()['metadata'])
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                if before['decision'] == current['decision'] and set(before['labels']) == set(current['labels']):
                    raise HTTPException(422, 'Hãy thay đổi quyết định hoặc nhãn, hoặc chọn Đồng ý.')
                db.execute('UPDATE feedback SET payload=? WHERE id=?', (json.dumps(current), fid))
            after = {k: current[k] for k in before}
            entry = dict(action=review.action, reviewer=reviewer, before=before, after=after,
                         time=datetime.now(timezone.utc).isoformat())
            db.execute('INSERT INTO feedback_reviews VALUES (?,?,?)', (fid, rev+1, json.dumps(entry)))
            return {'revision':rev+1}


    @app.delete('/v1/feedback/{fid}')
    def remove(fid: int, revision: int):
        with app.state.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('SELECT 1 FROM feedback WHERE id=?',(fid,)).fetchone():
                raise HTTPException(404,'Phản hồi đã bị xóa.')
            count=db.execute('SELECT COUNT(*) FROM feedback_reviews WHERE feedback_id=?',(fid,)).fetchone()[0]
            if count != revision:
                raise HTTPException(409,'Phản hồi đã thay đổi. Hãy tải lại trang.')
            db.execute('DELETE FROM feedback_reviews WHERE feedback_id=?',(fid,))
            db.execute('DELETE FROM feedback WHERE id=?',(fid,))
        return {'deleted':fid}
