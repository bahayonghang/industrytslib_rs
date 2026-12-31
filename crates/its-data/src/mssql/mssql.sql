-- 启用快照隔离需在事务外对目标库执行（见 MSSQL_ENABLE_SNAPSHOT）。
-- 文本标识列使用 Latin1_General_100_BIN2，确保大小写与码位精确匹配；查询另核验 DATALENGTH。
-- 时间列使用 DATETIME2(3)，与 UTC 毫秒整数无损往返。
CREATE TABLE its_history (
    entity NVARCHAR(128) COLLATE Latin1_General_100_BIN2 NOT NULL,
    segment NVARCHAR(128) COLLATE Latin1_General_100_BIN2 NOT NULL,
    signal NVARCHAR(128) COLLATE Latin1_General_100_BIN2 NOT NULL,
    unit NVARCHAR(64) COLLATE Latin1_General_100_BIN2 NOT NULL,
    sample_at DATETIME2(3) NOT NULL,
    sample_id BIGINT NOT NULL CHECK (sample_id >= 0),
    revision_id BIGINT NOT NULL CHECK (revision_id >= 0),
    source_row BIGINT NOT NULL PRIMARY KEY CHECK (source_row >= 0),
    available_at DATETIME2(3) NOT NULL,
    revised_at DATETIME2(3) NULL,
    quality BIT NOT NULL,
    value FLOAT NULL
);
CREATE INDEX its_history_seek ON its_history
    (entity, segment, signal, unit, sample_at, sample_id, revision_id, source_row);
CREATE TABLE its_version (
    id INT NOT NULL PRIMARY KEY CHECK (id = 1),
    token VARBINARY(16) NOT NULL
);
INSERT INTO its_version (id, token) VALUES (1, CRYPT_GEN_RANDOM(16));
CREATE TABLE its_results (
    idempotency_key NVARCHAR(256) COLLATE Latin1_General_100_BIN2 NOT NULL PRIMARY KEY,
    run_id NVARCHAR(256) COLLATE Latin1_General_100_BIN2 NOT NULL,
    snapshot VARBINARY(32) NOT NULL,
    digest VARBINARY(32) NOT NULL,
    payload VARBINARY(MAX) NOT NULL
);
GO
-- 变更与版本令牌在同一事务提交；SQL Server 无 AFTER TRUNCATE 触发器，
-- 只读和结果写入账户均不授予 ALTER/TRUNCATE 权限。
CREATE TRIGGER its_change ON its_history
AFTER INSERT, UPDATE, DELETE
AS
BEGIN
    SET NOCOUNT ON;
    UPDATE its_version SET token = CRYPT_GEN_RANDOM(16) WHERE id = 1;
END;
