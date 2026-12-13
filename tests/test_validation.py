import tempfile
import unittest
from pathlib import Path

import polars as pl

from validate import validate


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        pl.DataFrame({'item_id': [-1, -2, -3, -4], 'microcat_id': [1, 1, 1, 2],
                      'region_id': [5, 5, 5, 5]}).write_parquet(self.root/'catalog.parquet')
        pl.DataFrame({'user_id': [7], 'item_id': [-3], 'event_type': ['first_text_message'],
                      'event_time_offset_us': [-1000000]}).write_parquet(self.root/'history.parquet')
        self.requests = self.root/'requests.parquet'
        pl.DataFrame({'request_id': ['r1'], 'user_id': [7], 'anchor_item_id': [-1]}).write_parquet(self.requests)
        self.answer = self.root/'answer.csv'

    def tearDown(self):
        self.tmp.cleanup()

    def check(self, items, request_id='r1'):
        self.answer.write_text(f'request_id,item_ids\n{request_id},{items}\n')
        return validate(self.root, self.answer, self.requests)

    def test_signed_ids_and_empty_answers_are_valid(self):
        self.assertTrue(self.check('-2')['ok'])
        self.assertTrue(self.check('')['ok'])

    def test_anchor_contacts_and_wrong_group_are_invalid(self):
        for item in ['-1', '-3', '-4']:
            with self.subTest(item=item):
                self.assertFalse(self.check(item)['ok'])

    def test_unknown_request_is_invalid(self):
        self.assertFalse(self.check('-2', 'other')['ok'])

    def test_duplicate_items_are_rejected(self):
        with self.assertRaises(ValueError):
            self.check('-2 -2')
