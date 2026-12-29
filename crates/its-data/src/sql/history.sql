CREATE TABLE its_history (
    entity TEXT NOT NULL,
    segment TEXT NOT NULL,
    signal TEXT NOT NULL,
    unit TEXT NOT NULL,
    sample_at BIGINT NOT NULL,
    sample_id BIGINT NOT NULL CHECK (sample_id >= 0),
    revision_id BIGINT NOT NULL CHECK (revision_id >= 0),
    source_row BIGINT NOT NULL PRIMARY KEY CHECK (source_row >= 0),
    available_at BIGINT NOT NULL,
    revised_at BIGINT,
    quality BOOLEAN NOT NULL,
    value DOUBLE PRECISION
);
CREATE INDEX its_history_seek ON its_history
    (entity, segment, signal, unit, sample_at, sample_id, revision_id, source_row);
