# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 RustEDA contributors
"""Constrain exactly which KiCad save-time differences the replay accepts."""
import unittest
from check_fixture_origins import ROOT, PROPERTY, board_content


class BoardReplay(unittest.TestCase):
    board = (ROOT / "fixtures/pcb/ro4350b_4l_via_transition.kicad_pcb").read_bytes()
    uid = PROPERTY.search(board).group(2)

    def test_only_empty_property_ids_vary(self):
        new = b"12345678-2222-4abc-8afe-0123456789ab"
        content, n = board_content(self.board)
        self.assertEqual(n, 4)
        self.assertEqual(board_content(self.board.replace(self.uid, new)), (content, n))
        for before, after in ((b"(at 0 0 0)", b"(at 1 0 0)"),
                              (b'"Datasheet" ""', b'"Datasheet" "url"'),
                              (b"(width ", b"(width 1")):
            with self.subTest(key=before):
                changed = self.board.replace(before, after, 1)
                self.assertNotEqual(board_content(changed), (content, n))

    def test_reject_references_duplicates_and_absent_ids(self):
        second = PROPERTY.findall(self.board)[1][1]
        for data in (self.board + self.uid, self.board.replace(second, self.uid), b""):
            with self.assertRaises(ValueError):
                board_content(data)


if __name__ == "__main__":
    unittest.main()
