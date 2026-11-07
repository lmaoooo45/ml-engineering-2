import json
from pathlib import Path
import unittest
from unittest.mock import patch

from movie_assistant.contracts import Plan
from movie_assistant.planner import explicit_recommendation_count
from movie_assistant.validation import Verdict
from movie_assistant.workflow import build_graph


class WorkflowTests(unittest.TestCase):
    def test_explicit_count_ignores_years_titles_and_ranges(self):
        examples = {
            "Посоветуй одну комедию": 1,
            "Теперь подбери две драмы": 2,
            "Посоветуй 5 фильмов 1995 года": 5,
            "Посоветуй фильм 1995 года": None,
            "Какого года 12 обезьян?": None,
            "Посоветуй один или два фильма": None,
        }
        for question, expected in examples.items():
            with self.subTest(question=question):
                self.assertEqual(explicit_recommendation_count(question), expected)

    @patch("movie_assistant.workflow.check_catalog_result")
    @patch("movie_assistant.workflow.check_meaning")
    @patch("movie_assistant.workflow.run_tool")
    @patch("movie_assistant.workflow.chat")
    @patch("movie_assistant.planner.chat")
    def test_one_comedy_reaches_recommender_when_coordinator_returns_three(
        self, coordinator, specialist, run_tool, check_meaning, check_catalog,
    ):
        coordinator.return_value = {"message": {"content": json.dumps({
            "action": "recommend", "genres": ["Comedy"], "genre_mode": "and",
            "count": 3, "exclude_titles": [],
        })}}

        def copy_plan(model, messages, **kwargs):
            arguments = json.loads(messages[-1]["content"])
            del arguments["action"]
            return {"message": {"tool_calls": [
                {"function": {"name": "recommend_movies", "arguments": arguments}},
            ]}}

        specialist.side_effect = copy_plan
        run_tool.return_value = {"status": "ok", "text": "Liar Liar", "movies": [{"title": "Liar Liar"}]}
        check_meaning.return_value = Verdict(accepted=True, reason="Количество совпадает")

        state = build_graph(Path(".")).invoke({"question": "Посоветуй одну комедию", "user_id": 1})

        self.assertEqual(state["plan"]["count"], 1)
        self.assertEqual(run_tool.call_args.args[2].count, 1)
        self.assertEqual(len(state["result"]["movies"]), 1)

    @patch("movie_assistant.workflow.run_tool")
    @patch("movie_assistant.workflow.chat")
    @patch("movie_assistant.workflow.build_plan")
    def test_specialist_cannot_change_lookup_title(self, plan, chat, run_tool):
        plan.return_value = Plan.model_validate({"action": "lookup", "title": "Toy Story"})
        chat.return_value = {"message": {"tool_calls": [
            {"function": {"name": "search_movies", "arguments": {"title": "Alien"}}},
        ]}}
        graph = build_graph(Path("."))
        state = graph.invoke({"question": "Какого года Toy Story?", "user_id": 1})
        self.assertEqual(state["attempts"], 2)
        self.assertEqual(state["result"]["status"], "error")
        self.assertIn("недопустимый вызов", state["result"]["text"])
        run_tool.assert_not_called()

    @patch("movie_assistant.workflow.check_meaning")
    @patch("movie_assistant.workflow.chat")
    @patch("movie_assistant.workflow.build_plan")
    def test_unsupported_question_skips_tool_selection(self, plan, chat, check):
        plan.return_value = Plan.model_validate({"action": "unsupported", "message": "Нет данных об актёрах."})
        check.return_value = Verdict(accepted=True, reason="Каталог не содержит актёров")
        state = build_graph(Path(".")).invoke({"question": "Кто снялся в Toy Story?", "user_id": 1})
        self.assertEqual(state["result"]["status"], "unsupported")
        chat.assert_not_called()

    @patch("movie_assistant.workflow.check_meaning")
    @patch("movie_assistant.workflow.build_plan")
    def test_rejection_feedback_reaches_coordinator_once(self, plan, check):
        plan.side_effect = [
            Plan.model_validate({"action": "unsupported", "message": "Нет года"}),
            Plan.model_validate({"action": "clarify", "message": "Какой фильм?"}),
        ]
        check.side_effect = [
            Verdict(accepted=False, reason="Уточни название"),
            Verdict(accepted=True, reason="Нужно уточнение"),
        ]
        state = build_graph(Path(".")).invoke({"question": "Какого года фильм?", "user_id": 1})
        self.assertEqual(state["attempts"], 2)
        self.assertEqual(state["result"]["status"], "clarify")
        self.assertEqual(plan.call_args.kwargs["feedback"], "Уточни название")
        self.assertTrue(state["validation"]["accepted"])
