CREATE TABLE its_version (id INTEGER PRIMARY KEY CHECK (id = 1), token BYTEA NOT NULL);
INSERT INTO its_version VALUES (1, uuid_send(gen_random_uuid()));
-- 捕获建表时的模式，防止写入方的 search_path 把版本更新指向其他表。
CREATE FUNCTION its_changed() RETURNS trigger LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
BEGIN
    UPDATE its_version SET token = uuid_send(gen_random_uuid());
    RETURN NULL;
END;
$$;
CREATE TRIGGER its_change AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE ON its_history
    FOR EACH STATEMENT EXECUTE FUNCTION its_changed();
CREATE TABLE its_results (
    idempotency_key TEXT NOT NULL PRIMARY KEY,
    run_id TEXT NOT NULL,
    snapshot BYTEA NOT NULL,
    digest BYTEA NOT NULL,
    payload BYTEA NOT NULL
);
