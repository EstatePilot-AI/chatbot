import unittest

from prompt_templates import STRUCTURED_SEARCH_PROMPT
from search_chain import parse_structured_search_response


class ParseStructuredSearchResponseTests(unittest.TestCase):
    def test_accepts_fenced_json_and_normalizes_string_ids(self):
        parsed = parse_structured_search_response(
            """```json
            {
              "reply_in_egyptian_arabic": "Structured reply.",
              "displayed_property_ids": ["22", 13]
            }
            ```"""
        )

        self.assertEqual(
            parsed,
            {
                "reply_in_egyptian_arabic": "Structured reply.",
                "displayed_property_ids": [22, 13],
            },
        )

    def test_rejects_malformed_output(self):
        with self.assertRaises(ValueError):
            parse_structured_search_response("This is not JSON")

    def test_requires_arabic_reply_string(self):
        with self.assertRaises(ValueError):
            parse_structured_search_response(
                '{"reply_in_egyptian_arabic": null, "displayed_property_ids": [22]}'
            )

    def test_structured_prompt_asks_for_user_friendly_reply(self):
        prompt_text = STRUCTURED_SEARCH_PROMPT.format(
            properties="[]",
            history="No previous history.",
            query="عايز شقة في زايد",
        )

        self.assertIn("warm acknowledgement", prompt_text)
        self.assertIn("أهلاً وسهلاً", prompt_text)
        self.assertIn("أهلاً بحضرتك", prompt_text)
        self.assertIn("clean separated blocks", prompt_text)
        self.assertIn("Avoid dense paragraph", prompt_text)
        self.assertIn("2 to 3", prompt_text)
        self.assertIn("next step", prompt_text)


if __name__ == "__main__":
    unittest.main()
