-- 变更与版本在同一事务提交，旧采样点补录、修改和删除都使续读令牌失效。
CREATE TABLE its_version (id INTEGER PRIMARY KEY CHECK (id = 1), token BLOB NOT NULL);
INSERT INTO its_version VALUES (1, randomblob(16));
CREATE TRIGGER its_insert AFTER INSERT ON its_history BEGIN
    UPDATE its_version SET token = randomblob(16);
END;
CREATE TRIGGER its_update AFTER UPDATE ON its_history BEGIN
    UPDATE its_version SET token = randomblob(16);
END;
CREATE TRIGGER its_delete AFTER DELETE ON its_history BEGIN
    UPDATE its_version SET token = randomblob(16);
END;
CREATE TABLE its_results (
    idempotency_key TEXT NOT NULL PRIMARY KEY,
    run_id TEXT NOT NULL,
    snapshot BLOB NOT NULL,
    digest BLOB NOT NULL,
    payload BLOB NOT NULL
);
