import unittest

from reply_formatting import format_fallback_reply


class FormatFallbackReplyTests(unittest.TestCase):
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
