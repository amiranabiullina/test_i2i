"""Соседи по прошлым сессиям."""
from __future__ import annotations
import runtime


import duckdb
import numpy as np
import polars as pl

from recsys import Store, DAY, HOUR, log, user_items

FEATURES = [
    'sk_score',
    'sk_contact',
    'sk_favorite',
    'sk_support',
    'sk_max',
    'sk_multi',
    'sk_rank',
    'sk_relative']


def prefix(S, T, req):
    ui, _ = user_items(S, T, req['uu'].unique().to_numpy())
    return (ui.filter(pl.col('u_last') >= T - 6 * HOUR).join(req.select('rid',
                                                                        'uu',
                                                                        'grp'),
                                                             on=['uu',
                                                                 'grp']) .sort(['rid',
                                                                                'u_last',
                                                                                'b'],
                                                                               descending=[False,
                                                                                           True,
                                                                                           False]).group_by('rid',
                                                                                                            maintain_order=True).head(12) .select('rid',
                                                                                                                                                  'uu',
                                                                                                                                                  'grp',
                                                                                                                                                  pl.col('b').alias('a'),
                                                                                                                                                  'u_last').with_columns(weight=np.exp(-(T - pl.col('u_last')).cast(pl.Float32) / (6 * HOUR))))


def prefix_from_files(work, T, req):
    db = duckdb.connect()
    db.execute("SET threads=1; SET memory_limit='1GB'; SET preserve_insertion_order=true")
    db.register('requests', req.select('rid', 'uu', 'grp').to_arrow())
    result = pl.from_arrow(db.execute(f"""WITH E AS (
        SELECT h.uu,h.ii,max(h.ts) u_last FROM read_parquet('{work}/hist.parquet') h
        SEMI JOIN requests r USING(uu) WHERE h.ts>={T - 6 * HOUR} AND h.ts<{T}
        GROUP BY h.uu,h.ii), P AS (
        SELECT r.rid,r.uu,r.grp,e.ii a,e.u_last FROM E e
        JOIN read_parquet('{work}/items.parquet') i USING(ii)
        JOIN requests r ON r.uu=e.uu AND r.grp=i.grp WHERE i.in_cat)
        SELECT * FROM P QUALIFY row_number() OVER(PARTITION BY rid ORDER BY u_last DESC,a)<=12
        """).to_arrow_table())
    db.close()
    return result.with_columns(weight=np.exp(-(T - pl.col('u_last')).cast(pl.Float32) / (6 * HOUR)))


def compute(work, T, seeds):
    if seeds.is_empty():
        return pl.DataFrame(schema={'rid': pl.Int32, 'b': pl.Int32,
                            **{f: pl.Float32 for f in FEATURES}})
    db = duckdb.connect()
    db.execute("SET threads=1; SET memory_limit='2GB'; SET preserve_insertion_order=true")
    db.execute(f"SET temp_directory='{work}/session_tmp'")
    db.register('seeds', seeds.to_arrow())
    db.execute(f"""CREATE VIEW H AS SELECT uu,ii,g,ts,et,floor(ts/{6 * HOUR}.0)::INT bucket
        FROM read_parquet('{work}/hist.parquet') WHERE ts>={T - 14 * DAY} AND ts<{T}""")

    db.execute("""CREATE TEMP TABLE posting AS
        SELECT h.uu,h.ii,h.g,h.bucket,max(h.ts) last_t FROM H h
        SEMI JOIN (SELECT DISTINCT a FROM seeds) s ON s.a=h.ii
        GROUP BY h.uu,h.ii,h.g,h.bucket""")
    db.execute("CREATE TEMP TABLE frequency AS SELECT ii,count(*) df FROM posting GROUP BY ii")
    db.execute("""CREATE TEMP TABLE matches AS
        SELECT s.rid,p.uu,p.g,p.bucket,sum(s.weight/ln(2+f.df) ORDER BY s.a) overlap,
               count(*) common
        FROM seeds s JOIN posting p ON s.a=p.ii AND s.grp=p.g AND s.uu<>p.uu
        JOIN frequency f ON f.ii=p.ii GROUP BY s.rid,p.uu,p.g,p.bucket""")
    db.execute("""CREATE TEMP TABLE session_size AS
        SELECT h.uu,h.g,h.bucket,count(DISTINCT h.ii) n FROM H h
        SEMI JOIN (SELECT DISTINCT uu,g,bucket FROM matches) m USING(uu,g,bucket)
        GROUP BY h.uu,h.g,h.bucket""")
    db.execute("""CREATE TEMP TABLE neighbors AS
        SELECT m.*,m.overlap*sqrt(m.common)/sqrt(s.n) sim FROM matches m
        JOIN session_size s USING(uu,g,bucket) WHERE s.n BETWEEN 2 AND 80
        QUALIFY row_number() OVER(PARTITION BY rid ORDER BY sim DESC,uu,bucket)<=100""")
    db.execute("""CREATE TEMP TABLE sessions AS
        SELECT h.uu,h.g,h.bucket,h.ii b,max(et=2)::INT contacted,max(et=1)::INT favorite
        FROM H h SEMI JOIN (SELECT DISTINCT uu,g,bucket FROM neighbors) n USING(uu,g,bucket)
        GROUP BY h.uu,h.g,h.bucket,h.ii""")
    result = pl.from_arrow(db.execute(
        """SELECT n.rid,s.b,sum(n.sim ORDER BY n.uu,n.g,n.bucket)::FLOAT sk_score,
        sum(n.sim*s.contacted ORDER BY n.uu,n.g,n.bucket)::FLOAT sk_contact,sum(n.sim*s.favorite ORDER BY n.uu,n.g,n.bucket)::FLOAT sk_favorite,
        count(*)::FLOAT sk_support,max(n.sim)::FLOAT sk_max,
        sum(CASE WHEN n.common>=2 THEN n.sim ELSE 0 END ORDER BY n.uu,n.g,n.bucket)::FLOAT sk_multi
        FROM neighbors n JOIN sessions s USING(uu,g,bucket)
        GROUP BY n.rid,s.b""").to_arrow_table())
    db.close()
    result = result.sort(['rid', 'b']).with_columns(
        sk_rank=pl.col('sk_score').rank('ordinal', descending=True).over('rid').cast(pl.Float32),
        sk_relative=pl.col('sk_score') / pl.col('sk_score').max().over('rid'))

    return result
