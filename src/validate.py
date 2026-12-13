"""Проверка формата ответа и ограничений выдачи."""
import runtime
import argparse
import csv
import json
from pathlib import Path

import duckdb

from common import ROOT, write_json


def validate(data, answer, requests, max_bytes=None):
    lengths = []
    with answer.open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ['request_id', 'item_ids']:
            raise ValueError('Нужен заголовок request_id,item_ids')
        for row in reader:
            if len(row) != 2 or not row[0]:
                raise ValueError('Некорректная строка CSV')
            tokens = row[1].split()
            if len(tokens) > 10 or len(tokens) != len(set(tokens)):
                raise ValueError('Больше десяти объявлений или повтор внутри строки')
            for value in tokens:
                int(value)
            lengths.append(len(tokens))
    if max_bytes is not None and answer.stat().st_size > max_bytes:
        raise ValueError('Файл превышает ограничение размера')
    with duckdb.connect(config={'threads': 2, 'memory_limit': '2GB'}) as db:
        db.read_csv(str(answer), header=True, all_varchar=True).create_view('A')
        db.read_parquet(str(requests)).create_view('R')
        db.read_parquet(str(data / 'catalog.parquet')).create_view('C')
        db.read_parquet(str(data / 'history.parquet')).create_view('H')
        n_req, n_answer, duplicates, missing, unknown = db.execute('''
            SELECT (SELECT count(*) FROM R), (SELECT count(*) FROM A),
            (SELECT count(*)-count(DISTINCT request_id) FROM A),
            (SELECT count(*) FROM R ANTI JOIN A USING(request_id)),
            (SELECT count(*) FROM A ANTI JOIN R USING(request_id))''').fetchone()
        db.execute(r'''CREATE TEMP TABLE P AS SELECT A.request_id, R.user_id, R.anchor_item_id,
            try_cast(unnest(regexp_split_to_array(trim(A.item_ids), '\s+')) AS BIGINT) item_id
            FROM A JOIN R USING(request_id) WHERE coalesce(A.item_ids,'')<>'' ''')
        bad = db.execute('''SELECT count(*) FILTER(WHERE c.item_id IS NULL),
            count(*) FILTER(WHERE ca.item_id IS NULL OR c.microcat_id IS DISTINCT FROM ca.microcat_id
                  OR c.region_id IS DISTINCT FROM ca.region_id OR c.region_id IS NULL),
            count(*) FILTER(WHERE P.item_id=P.anchor_item_id)
            FROM P LEFT JOIN C c ON c.item_id=P.item_id LEFT JOIN C ca ON ca.item_id=P.anchor_item_id''').fetchone()
        contacted = db.execute('''SELECT count(*) FROM P SEMI JOIN (
            SELECT DISTINCT user_id,item_id FROM H WHERE event_type='first_text_message' AND event_time_offset_us<0
            ) M ON M.user_id=P.user_id AND M.item_id=P.item_id''').fetchone()[0]
    ok = n_req == n_answer and duplicates == missing == unknown == contacted == 0 and sum(bad) == 0
    report = {'ok': ok, 'rows': n_answer, 'requests': n_req, 'duplicate_requests': duplicates,
              'missing_requests': missing, 'unknown_requests': unknown,
              'not_in_catalogue': bad[0], 'wrong_group': bad[1], 'anchor_in_answer': bad[2],
              'previously_contacted': contacted, 'min_items': min(lengths, default=0),
              'max_items': max(lengths, default=0), 'short_rows': sum(n < 10 for n in lengths)}
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('answer', type=Path)
    parser.add_argument('--data', type=Path, default=ROOT / 'public_dataset')
    parser.add_argument('--requests', type=Path, default=ROOT / 'public_dataset/requests.parquet')
    parser.add_argument('--max-bytes', type=int)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    result = validate(args.data, args.answer, args.requests, args.max_bytes)
    if args.report:
        write_json(args.report, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['ok'] else 1)
