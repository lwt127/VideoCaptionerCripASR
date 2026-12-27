import unittest

from app.core.bk_asr.asr_data import ASRData


class ASRDataSrtTest(unittest.TestCase):
    def test_preserves_multiline_text_in_mixed_srt(self):
        srt = """1
00:00:10,800 --> 00:00:12,080
Any dirty doggers around?

2
00:00:12,400 --> 00:00:14,960
No, but it looks like a little
dogging area.

3
00:00:17,680 --> 00:00:19,520
Another single line.
"""

        data = ASRData.from_srt(srt)

        self.assertEqual(len(data.segments), 3)
        self.assertEqual(
            data.segments[1].text,
            "No, but it looks like a little\ndogging area.",
        )
        self.assertEqual(
            data.to_json()["2"]["original_subtitle"],
            "No, but it looks like a little\ndogging area.",
        )


if __name__ == "__main__":
    unittest.main()