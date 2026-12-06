"""答题：题库、判题、错题本、学习数据、AI 求助。"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import date, datetime, time, timedelta

from fastapi import APIRouter, Depends, HTTPException
from PIL import Image
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..config import DEFAULT_CLASS_NAMES, UPLOAD_DIR
from ..database import get_db
from ..deps import get_current_user, get_optional_user
from ..models import OreCard, QuizAttempt, QuizQuestion, QuizSession, User
from ..schemas import (
    DayCount,
    OreCardOut,
    QuizAnswerIn,
    QuizAnswerOut,
    QuizClassStat,
    QuizHintIn,
    QuizHintOut,
    QuizQuestionOut,
    QuizSessionIn,
    QuizSessionOut,
    QuizStatsOut,
    QuizWrongOut,
    TopItem,
)
from ..services.model_service import model_service

router = APIRouter(prefix="/api/quiz", tags=["答题"])


def _public_question(question: QuizQuestion) -> QuizQuestionOut:
    return QuizQuestionOut(
        id=question.id,
        image_url=question.image_path,
        options=json.loads(question.options_json),
        difficulty=question.difficulty,
    )


def _get_question(db: Session, question_id: int) -> QuizQuestion:
    question = db.get(QuizQuestion, question_id)
    if question is None or not question.enabled:
        raise HTTPException(status_code=404, detail="题目不存在或已停用")
    return question


def _latest_attempts(db: Session, user_id: int) -> dict[int, QuizAttempt]:
    rows = (
        db.query(QuizAttempt)
        .filter(QuizAttempt.user_id == user_id)
        .order_by(QuizAttempt.created_at.asc(), QuizAttempt.id.asc())
        .all()
    )
    latest: dict[int, QuizAttempt] = {}
    for row in rows:
        latest[row.question_id] = row
    return latest


def _session_stats(db: Session, session_id: int) -> tuple[int, int, float]:
    total = (
        db.query(func.count(QuizAttempt.id))
        .filter(QuizAttempt.session_id == session_id)
        .scalar()
        or 0
    )
    correct = (
        db.query(func.count(QuizAttempt.id))
        .filter(QuizAttempt.session_id == session_id,
                QuizAttempt.is_correct.is_(True))
        .scalar()
        or 0
    )
    return total, correct, (correct / total if total else 0.0)


@router.get("/questions", response_model=list[QuizQuestionOut])
def get_questions(
    mode: str = "random",
    ore_key: str = "",
    limit: int = 10,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
):
    limit = min(max(1, limit), 50)
    query = db.query(QuizQuestion).filter(QuizQuestion.enabled.is_(True))
    if ore_key:
        query = query.filter(QuizQuestion.ore_key == ore_key)
    questions = query.all()

    if mode == "wrong":
        if user is None:
            raise HTTPException(status_code=401, detail="登录后才能练习错题")
        latest = _latest_attempts(db, user.id)
        wrong_ids = [qid for qid, attempt in latest.items()
                     if not attempt.is_correct]
        by_id = {q.id: q for q in questions}
        questions = [by_id[qid] for qid in wrong_ids if qid in by_id]
    elif mode == "daily":
        questions.sort(key=lambda q: q.id)
        if questions:
            index = date.today().toordinal() % len(questions)
            return [_public_question(questions[index])]
        return []
    elif ore_key:
        questions = [q for q in questions if q.ore_key == ore_key]

    random.shuffle(questions)
    return [_public_question(q) for q in questions[:limit]]


@router.post("/sessions", response_model=QuizSessionOut)
def start_session(
    payload: QuizSessionIn,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
):
    session = QuizSession(
        user_id=user.id if user else None,
        mode=payload.mode,
        total=max(0, min(payload.total, 50)),
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return QuizSessionOut(id=session.id, mode=session.mode,
                          total=session.total)


@router.post("/answer", response_model=QuizAnswerOut)
def answer(
    payload: QuizAnswerIn,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
):
    question = _get_question(db, payload.question_id)
    options = json.loads(question.options_json)
    if payload.selected_label not in options:
        raise HTTPException(status_code=400, detail="选项不合法")

    session = None
    if payload.session_id is not None:
        session = db.get(QuizSession, payload.session_id)
        if session is not None and session.user_id not in (None,
                                                           user.id if user else None):
            raise HTTPException(status_code=403, detail="不能提交到别人的答题场次")
    if session is None:
        session = QuizSession(user_id=user.id if user else None,
                              mode="random", total=0)
        db.add(session)
        db.flush()

    is_correct = payload.selected_label == question.correct_label
    db.add(QuizAttempt(
        session_id=session.id,
        user_id=user.id if user else None,
        question_id=question.id,
        selected_label=payload.selected_label,
        correct_label=question.correct_label,
        is_correct=is_correct,
        time_spent_ms=max(0, payload.time_spent_ms),
        used_hint=payload.used_hint,
        hint_model_id=payload.hint_model_id,
    ))
    session.finished_at = datetime.now()
    db.commit()

    card = db.query(OreCard).filter(
        OreCard.key == question.correct_label).first()
    answered, correct, accuracy = _session_stats(db, session.id)
    explanation = question.explanation
    if card is not None and card.identification:
        explanation = f"{explanation}\n辨别方法：{card.identification}"
        if card.confusable:
            explanation += f"\n易混：{card.confusable}"

    return QuizAnswerOut(
        is_correct=is_correct,
        correct_label=question.correct_label,
        explanation=explanation,
        card=OreCardOut.model_validate(card) if card else None,
        session_id=session.id,
        answered=answered,
        correct=correct,
        accuracy=round(accuracy, 4),
    )


@router.post("/hint", response_model=QuizHintOut)
def hint(
    payload: QuizHintIn,
    db: Session = Depends(get_db),
):
    question = _get_question(db, payload.question_id)
    relative = question.image_path.replace("/media/", "", 1)
    path = UPLOAD_DIR.parent / relative
    if not path.exists():
        raise HTTPException(status_code=404, detail="题目图片不存在")
    try:
        result = model_service.predict(Image.open(path),
                                       model_id=payload.model_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return QuizHintOut(
        model_id=result["model_id"],
        model_name=result["model_name"],
        top3=[TopItem(**item) for item in result["top3"]],
    )


@router.get("/wrong-book", response_model=list[QuizWrongOut])
def wrong_book(
    limit: int = 50,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    limit = min(max(1, limit), 100)
    latest = _latest_attempts(db, user.id)
    wrong = [(qid, attempt) for qid, attempt in latest.items()
             if not attempt.is_correct]
    wrong.sort(key=lambda item: item[1].created_at, reverse=True)
    result: list[QuizWrongOut] = []
    for qid, attempt in wrong[:limit]:
        question = db.get(QuizQuestion, qid)
        if question is None:
            continue
        count = (
            db.query(func.count(QuizAttempt.id))
            .filter(QuizAttempt.user_id == user.id,
                    QuizAttempt.question_id == qid,
                    QuizAttempt.is_correct.is_(False))
            .scalar()
            or 1
        )
        result.append(QuizWrongOut(
            question=_public_question(question),
            selected_label=attempt.selected_label,
            correct_label=question.correct_label,
            explanation=question.explanation,
            wrong_count=int(count),
            last_at=attempt.created_at,
        ))
    return result


@router.get("/stats", response_model=QuizStatsOut)
def stats(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    attempts = (
        db.query(QuizAttempt)
        .filter(QuizAttempt.user_id == user.id)
        .order_by(QuizAttempt.created_at.asc())
        .all()
    )
    total = len(attempts)
    correct = sum(1 for row in attempts if row.is_correct)
    per_class: dict[str, list[int]] = {
        key: [0, 0] for key in DEFAULT_CLASS_NAMES}
    for row in attempts:
        bucket = per_class.setdefault(row.correct_label, [0, 0])
        bucket[0] += 1
        bucket[1] += 1 if row.is_correct else 0
    per_class_out = [
        QuizClassStat(
            label=key,
            total=val[0],
            correct=val[1],
            accuracy=round(val[1] / val[0], 4) if val[0] else 0.0,
        )
        for key, val in per_class.items()
    ]

    today = date.today()
    start = today - timedelta(days=6)
    buckets = {start + timedelta(days=i): 0 for i in range(7)}
    day_set: set[date] = set()
    for row in attempts:
        day = row.created_at.date()
        if day in buckets:
            buckets[day] += 1
        day_set.add(day)

    cursor = today if today in day_set else today - timedelta(days=1)
    streak = 0
    while cursor in day_set:
        streak += 1
        cursor -= timedelta(days=1)

    latest = _latest_attempts(db, user.id)
    wrong_count = sum(1 for row in latest.values() if not row.is_correct)

    return QuizStatsOut(
        total=total,
        correct=correct,
        accuracy=round(correct / total, 4) if total else 0.0,
        per_class=per_class_out,
        days=[DayCount(date=day.strftime("%m-%d"), count=count)
              for day, count in buckets.items()],
        streak=streak,
        wrong_count=wrong_count,
    )
