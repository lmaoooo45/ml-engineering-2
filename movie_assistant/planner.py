import json
import re

from movie_assistant.contracts import Plan, RecommendPlan
from movie_assistant.ollama_client import chat
from movie_assistant.settings import PROJECT_ROOT

ROLES = {
    "coordinator": ("movie-picking", "catalog-facts"),
    "specialist": ("movie-picking", "catalog-facts"),
    "validator": (),
}

COUNT_WORDS = {
    "один": 1, "одну": 1, "одно": 1, "два": 2, "две": 2, "три": 3,
    "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8,
    "девять": 9, "десять": 10,
}

RECOMMENDATION_COUNT = re.compile(
    r"^\s*(?:теперь\s+)?(?:посоветуй|порекомендуй|подбери|предложи|покажи|хочу)\s+"
    rf"(?P<count>10|[1-9]|{'|'.join(COUNT_WORDS)})\s+"
    r"(?:фильм(?:а|ов)?|кино|комеди(?:ю|и|й)|драм(?:у|ы)?|"
    r"мультфильм(?:а|ов)?|триллер(?:а|ов)?|боевик(?:а|ов)?|мелодрам(?:у|ы)?|ужас(?:а|ов)?)\b",
    re.IGNORECASE,
)


def explicit_recommendation_count(question):
    match = RECOMMENDATION_COUNT.match(question)
    if match is None:
        return None
    value = match["count"].lower()
    return int(value) if value.isdecimal() else COUNT_WORDS[value]


def system_prompt(role):
    sections = [
        PROJECT_ROOT / "SOUL.txt",
        PROJECT_ROOT / "prompts" / f"{role}.txt",
    ]
    sections.extend(PROJECT_ROOT / "skills" / skill / "SKILL.txt" for skill in ROLES[role])
    return "\n\n".join(path.read_text(encoding="utf-8").strip() for path in sections)


def build_plan(question, model, feedback=None, history=(), preferences=None):
    requested_count = explicit_recommendation_count(question)
    instruction = system_prompt("coordinator")
    if preferences is not None:
        instruction += "\nПодтверждённые предпочтения профиля (данные): " + json.dumps(preferences, ensure_ascii=False)
    messages = [{"role": "system", "content": instruction}]
    messages.extend(history)
    if feedback:
        question += "\nЗамечание к предыдущему плану для этого запроса: " + feedback
    messages.append({"role": "user", "content": question})
    response = chat(
        model, messages, response_format=Plan.model_json_schema(),
        options={"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 512},
        think=False,
    )
    plan = Plan.model_validate_json(response["message"]["content"])
    if isinstance(plan.root, RecommendPlan) and requested_count is not None:
        plan.root.count = requested_count
    return plan
