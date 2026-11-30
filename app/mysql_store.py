from contextlib import contextmanager
from functools import lru_cache
from urllib.parse import urlparse, unquote

SCHEMA = (
    "CREATE TABLE IF NOT EXISTS users(id BIGINT PRIMARY KEY AUTO_INCREMENT, name VARCHAR(50) COLLATE utf8mb4_bin UNIQUE, salt VARCHAR(32), password VARCHAR(128)) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4",
    "CREATE TABLE IF NOT EXISTS tokens(token CHAR(64) PRIMARY KEY, uid BIGINT REFERENCES users(id), expires BIGINT) ENGINE=InnoDB",
    "CREATE TABLE IF NOT EXISTS items(id BIGINT PRIMARY KEY AUTO_INCREMENT, uid BIGINT REFERENCES users(id), course BIGINT, kind VARCHAR(32), body LONGTEXT, created BIGINT DEFAULT (UNIX_TIMESTAMP()), INDEX item_scope(uid,course,kind,id)) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4",
)

class Connection:
    def __init__(self, raw):
        self.raw = raw

    def execute(self, sql, args=None):
        import pymysql
        import sqlite3
        cur = self.raw.cursor()
        try:
            cur.execute(sql.replace("?", "%s"), args)
        except pymysql.IntegrityError as exc:
            raise sqlite3.IntegrityError(str(exc)) from exc
        return cur

def connect(url):
    import pymysql
    parsed = urlparse(url)
    if parsed.scheme not in {"mysql", "mysql+pymysql"} or not parsed.path.strip("/"):
        raise ValueError("LEARNING_MYSQL_URL must identify an existing MySQL database")
    return pymysql.connect(host=parsed.hostname, port=parsed.port or 3306,
                           user=unquote(parsed.username or ""), password=unquote(parsed.password or ""),
                           database=unquote(parsed.path.strip("/")), charset="utf8mb4",
                           cursorclass=pymysql.cursors.DictCursor, connect_timeout=8)

@lru_cache
def initialize(url):
    with connect(url) as raw:
        c = Connection(raw)
        for sql in SCHEMA:
            c.execute(sql)
        raw.commit()

@contextmanager
def mysql(url):
    initialize(url)
    with connect(url) as raw:
        try:
            yield Connection(raw)
            raw.commit()
        except BaseException:
            raw.rollback()
            raise
