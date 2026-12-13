"""Подготовка компактного снимка с фиксированным порядком событий."""
import runtime
from pathlib import Path
from common import digest, write_json
import os
import sys
import time

import duckdb


def main(data_dir: str, work_dir: str, mem: str = "3GB") -> None:
    work = Path(work_dir)
    if any(
        (work /
         name).exists() for name in [
            "items.parquet",
            "groups.parquet",
            "users.parquet",
            "hist.parquet"]):
        raise FileExistsError("Для повторной подготовки укажите новую пустую папку")
    os.makedirs(work_dir, exist_ok=True)
    data_dir = str(Path(data_dir).resolve()).replace("'", "''")
    work_dir = str(work.resolve()).replace("'", "''")
    tmp = os.path.join(work_dir, "duck_tmp")
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{mem}'; SET threads=1; SET temp_directory='{tmp}'")

    na = -2147483648
    con.execute(f"""create view H as select * replace (coalesce(region_id, {na}) as region_id,
                    coalesce(microcat_id, {na}) as microcat_id) from read_parquet('{data_dir}/history.parquet')""")
    con.execute(f"""create view C as select * replace (coalesce(region_id, {na}) as region_id,
                    coalesce(microcat_id, {na}) as microcat_id) from read_parquet('{data_dir}/catalog.parquet')""")
    con.execute(
        f"create view RX as select * from read_parquet('{data_dir}/requests_extra.parquet')")
    invalid = con.execute(
        "SELECT count(*) FROM H WHERE event_type IS NULL OR event_type NOT IN ('view','favorite','first_text_message')").fetchone()[0]
    if invalid:
        raise ValueError("В истории найден неизвестный тип события")
    if con.execute("SELECT count(*)-count(DISTINCT item_id) FROM C").fetchone()[0]:
        raise ValueError("item_id каталога должен быть уникальным")
    t0 = time.time()

    con.execute("""
        create table G as
        select (row_number() over (order by mc, rg) - 1)::SMALLINT grp, mc microcat_id, rg region_id from (
          select distinct microcat_id mc, region_id rg from C
          union select distinct microcat_id, region_id from H)""")
    n_cat = con.execute("select count(*) from C").fetchone()[0]

    con.execute("""
        create table IT as
        select (row_number() over (order by c.item_id) - 1)::INT ii, c.item_id, true in_cat,
               G.grp, c.location_id loc
        from C c join G on G.microcat_id=c.microcat_id and G.region_id=c.region_id""")
    con.execute(f"""
        insert into IT
        select ({n_cat} + row_number() over (order by item_id) - 1)::INT, item_id, false, -1::SMALLINT, 0
        from (select distinct item_id from H where item_id not in (select item_id from C))""")
    con.execute("""
        create table US as
        select (row_number() over (order by user_id) - 1)::INT uu, user_id
        from (select distinct user_id from H union select distinct user_id from RX)""")
    con.execute(f"copy (select * from G order by grp) to '{work_dir}/groups.parquet'")
    con.execute(f"copy (select * from IT order by ii) to '{work_dir}/items.parquet'")
    con.execute(f"copy (select * from US order by uu) to '{work_dir}/users.parquet'")
    print(f"dicts done {time.time() - t0:.0f}s", flush=True)

    con.execute(f"""
        copy (
          with E as (
            select US.uu, IT.ii, floor(h.event_time_offset_us::DOUBLE / 1000000)::INT ts,
                   (case h.event_type when 'view' then 0 when 'favorite' then 1 else 2 end)::TINYINT et,
                   G.grp g
            from H h
            join US on US.user_id=h.user_id
            join IT on IT.item_id=h.item_id
            join G on G.microcat_id=h.microcat_id and G.region_id=h.region_id
          )
          -- без схлопывания дублей: оно смотрит на соседнее событие, которое может быть уже после отсечки фолда
          select uu, ii, ts, et, g from E
          order by uu, g, ts, et, ii
        ) to '{work_dir}/hist.parquet' (format parquet, row_group_size 1000000)""")
    n = con.execute(f"select count(*) from read_parquet('{work_dir}/hist.parquet')").fetchone()[0]
    print(f"hist rows: {n:,}  total {time.time() - t0:.0f}s", flush=True)
    con.close()
    write_json(work / "snapshot.json",
               {"schema_version": "stable_order_v1",
                "events": n,
                "sources": {name: digest(Path(data_dir) / (name + ".parquet")) for name in ["catalog",
                                                                                            "history",
                                                                                            "requests_extra"]},
                "prepared_files": {name: digest(work / name) for name in ["items.parquet",
                                                                          "groups.parquet",
                                                                          "users.parquet",
                                                                          "hist.parquet"]}})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
