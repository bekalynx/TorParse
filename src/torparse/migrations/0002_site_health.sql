ALTER TABLE sites
    ADD COLUMN status      text NOT NULL DEFAULT 'new'
        CHECK (status IN ('new', 'up', 'down', 'quarantined')),
    ADD COLUMN fail_streak integer NOT NULL DEFAULT 0,   -- connection failures in a row
    ADD COLUMN last_up     timestamptz,
    ADD COLUMN up_origin   text,                         -- scheme://host:port that last answered
    ADD COLUMN pace_s      real NOT NULL DEFAULT 0;      -- learned delay between requests
