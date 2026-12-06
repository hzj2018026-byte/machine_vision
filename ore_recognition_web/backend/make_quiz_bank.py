# -*- coding: utf-8 -*-
"""从 ore_data_clean/train 生成答题题库（MySQL/SQLite 通用）。

用法（在 ore_recognition_web/backend 下）：
    python make_quiz_bank.py
    python make_quiz_bank.py --per-class 80 --force

规则：
    - 只用 train 图片（不用 test，避免泄题）；
    - 每张图片一道题，4 个选项（正确 + 3 个随机干扰类）；
    - 解析来自知识卡的鉴别要点和易混矿物；
    - 图片复制到 backend/media/quiz/<类别>/。
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from datetime import datetime
from pathlib import Path

from PIL import Image
from sqlalchemy import func

from app.config import DEFAULT_CLASS_NAMES, PROJECT_ROOT, UPLOAD_DIR
from app.database import Base, SessionLocal, engine
from app.models import QuizAttempt, QuizQuestion, QuizSession, OreCard
from app.seed_data import ORE_CARDS

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SOURCE_ROOT = PROJECT_ROOT / "resnet50_cifar100" / "ore_data_clean" / "train"
QUIZ_MEDIA = UPLOAD_DIR.parent / "quiz"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--force", action="store_true",
                        help="清空已有题目后重新生成（会同时清空答题记录）")
    return parser.parse_args()


def js_explanation(card: dict) -> str:
    parts = [f"正确答案：{card['name']}。"]
    if card.get("identification"):
        parts.append(f"辨别方法：{card['identification']}")
    else:
        parts.append(
            f"硬度 {card.get('hardness', '—')}，{card.get('luster', '—')}，"
            f"条痕 {card.get('streak', '—')}。")
    if card.get("confusable"):
        parts.append(f"易混：{card['confusable']}")
    return "\n".join(parts)


def main():
    args = parse_args()
    Base.metadata.create_all(bind=engine)
    if not SOURCE_ROOT.is_dir():
        raise SystemExit(f"训练图片目录不存在：{SOURCE_ROOT}")

    cards = {item["key"]: item for item in ORE_CARDS}
    class_names = [c for c in DEFAULT_CLASS_NAMES
                   if (SOURCE_ROOT / c).is_dir()]
    if not class_names:
        raise SystemExit(f"{SOURCE_ROOT} 下没有类别目录")

    with SessionLocal() as db:
        existing = db.query(func.count(QuizQuestion.id)).scalar() or 0
        if existing and not args.force:
            print(f"已有 {existing} 道题，跳过。加 --force 重新生成。")
            return
        if args.force:
            db.query(QuizAttempt).delete()
            db.query(QuizSession).delete()
            db.query(QuizQuestion).delete()
            db.commit()
            print("已清空旧题目/答题记录")

        QUIZ_MEDIA.mkdir(parents=True, exist_ok=True)
        rng = random.Random(42)
        total = 0
        for class_name in class_names:
            source_dir = SOURCE_ROOT / class_name
            images = sorted(p for p in source_dir.iterdir()
                            if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
            rng.shuffle(images)
            images = images[:args.per_class]
            dest_dir = QUIZ_MEDIA / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            others = [c for c in class_names if c != class_name]
            for image_path in images:
                try:
                    with Image.open(image_path) as img:
                        img.verify()
                except Exception:  # noqa: BLE001
                    continue
                dest = dest_dir / image_path.name
                if not dest.exists():
                    shutil.copy2(image_path, dest)
                options = [class_name] + rng.sample(
                    others, k=min(3, len(others)))
                rng.shuffle(options)
                difficulty = "中" if class_name in {"方解石", "石英", "长石"} else "易"
                card = cards.get(class_name, {})
                db.add(QuizQuestion(
                    ore_key=class_name,
                    image_path=f"/media/quiz/{class_name}/{image_path.name}",
                    options_json=json.dumps(options, ensure_ascii=False),
                    correct_label=class_name,
                    difficulty=difficulty,
                    explanation=js_explanation(card),
                    source="train",
                    enabled=True,
                ))
                total += 1
            db.commit()
            print(f"{class_name}: +{len(images)} 题")
        print(f"完成：{total} 道题，图片目录：{QUIZ_MEDIA}")
        print(f"生成时间：{datetime.now():%Y-%m-%d %H:%M:%S}")


if __name__ == "__main__":
    main()
