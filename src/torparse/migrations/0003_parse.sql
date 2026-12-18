-- Work for the parsers: one row per distinct version (url, content) of a page.
CREATE TABLE parse_queue (
    url_id       bigint NOT NULL REFERENCES urls (id),
    blob_sha     bytea NOT NULL REFERENCES blobs (sha256),
    base_url     text NOT NULL,
    content_type text,
    status       smallint,
    first_seen   timestamptz NOT NULL,
    last_seen    timestamptz NOT NULL,
    attempts     smallint NOT NULL DEFAULT 0,
    ready_at     timestamptz NOT NULL DEFAULT '-infinity',  -- lease expiry while being parsed
    error        text,
    PRIMARY KEY (url_id, blob_sha)
);
CREATE INDEX parse_queue_ready ON parse_queue (ready_at);

-- A version of a page. Everything below is derived from blobs and can be rebuilt.
CREATE TABLE pages (
    id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    url_id         bigint NOT NULL REFERENCES urls (id),
    blob_sha       bytea NOT NULL REFERENCES blobs (sha256),
    base_url       text NOT NULL,
    content_type   text,
    status         smallint,
    first_seen     timestamptz NOT NULL,
    last_seen      timestamptz NOT NULL,
    parser_version smallint NOT NULL,
    title          text,
    description    text,
    generator      text,
    lang           text,
    text_len       integer NOT NULL,
    text_simhash   bigint,          -- similar text: few differing bits
    layout_simhash bigint,          -- similar HTML structure
    links_internal integer NOT NULL,
    flags          text[] NOT NULL, -- needs_js, challenge, login
    UNIQUE (url_id, blob_sha)
);

-- Links leaving the site. Internal links feed the frontier instead.
CREATE TABLE page_links (
    page_id  bigint NOT NULL REFERENCES pages (id) ON DELETE CASCADE,
    url      text NOT NULL,
    host     text NOT NULL,
    PRIMARY KEY (page_id, url)
);
CREATE INDEX page_links_host ON page_links (host);

CREATE TABLE entities (
    id    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind  text NOT NULL,
    value text NOT NULL,
    UNIQUE (kind, value)
);
CREATE TABLE page_entities (
    page_id   bigint NOT NULL REFERENCES pages (id) ON DELETE CASCADE,
    entity_id bigint NOT NULL REFERENCES entities (id),
    PRIMARY KEY (page_id, entity_id)
);
CREATE INDEX page_entities_entity ON page_entities (entity_id);

-- Pages fetched before this migration.
INSERT INTO parse_queue (url_id, blob_sha, base_url, content_type, status, first_seen, last_seen)
SELECT DISTINCT ON (url_id, blob_sha) url_id, blob_sha, final_url, content_type, status,
       min(fetched_at) OVER w, max(fetched_at) OVER w
FROM fetches WHERE blob_sha IS NOT NULL AND final_url IS NOT NULL
WINDOW w AS (PARTITION BY url_id, blob_sha)
ORDER BY url_id, blob_sha, fetched_at DESC;
