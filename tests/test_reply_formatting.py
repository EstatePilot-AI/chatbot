import unittest

from reply_formatting import ensure_friendly_greeting, format_fallback_reply


class FormatFallbackReplyTests(unittest.TestCase):
    def test_ensure_friendly_greeting_adds_default_greeting(self):
        reply = "دي أفضل الاختيارات المتاحة ليك."

        formatted = ensure_friendly_greeting(reply)

        self.assertEqual(formatted, "أهلاً وسهلاً!\n\nدي أفضل الاختيارات المتاحة ليك.")

    def test_ensure_friendly_greeting_keeps_existing_greeting(self):
        reply = "أهلاً بحضرتك! دي أفضل الاختيارات المتاحة ليك."

        self.assertEqual(ensure_friendly_greeting(reply), reply)

    def test_normal_reply_without_fallback_is_unchanged(self):
        reply = "أهلاً وسهلاً! دي أفضل الاختيارات المتاحة ليك."

        self.assertEqual(format_fallback_reply(reply, used_fallback=False), reply)

    def test_fallback_reply_starts_with_greeting(self):
        reply = "دي أفضل الاختيارات المتاحة ليك."

        formatted = format_fallback_reply(
            reply,
            used_fallback=True,
            fallback_note="مفيش عقار مطابق بالظبط.",
        )

        self.assertTrue(formatted.startswith("أهلاً وسهلاً!"))
        self.assertIn("مفيش عقار مطابق بالظبط.", formatted)

    def test_fallback_reply_does_not_duplicate_existing_greeting(self):
        reply = "أهلاً بحضرتك! دي أفضل الاختيارات المتاحة ليك."

        formatted = format_fallback_reply(
            reply,
            used_fallback=True,
            fallback_note="مفيش عقار مطابق بالظبط.",
        )

        self.assertEqual(formatted.count("أهلاً بحضرتك!"), 1)
        self.assertTrue(formatted.startswith("أهلاً بحضرتك!"))
        self.assertIn("مفيش عقار مطابق بالظبط.", formatted)


if __name__ == "__main__":
    unittest.main()
