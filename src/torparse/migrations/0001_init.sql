-- One row per onion service. Subdomains and ports share the row, so they share
-- one politeness budget.
CREATE TABLE sites (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    host        text NOT NULL UNIQUE,
    first_seen  timestamptz NOT NULL DEFAULT now(),
    -- Scheduling. ready_at: when the site may next be claimed (NULL = no work).
    -- While leased, ready_at is the lease expiry, so a dead worker's site simply
    -- becomes claimable again.
    ready_at    timestamptz,
    allowed_at  timestamptz NOT NULL DEFAULT '-infinity',  -- politeness floor
    lease_token uuid                                       -- NULL = not leased
);
CREATE INDEX sites_ready ON sites (ready_at) WHERE ready_at IS NOT NULL;

-- The frontier. There is no "in progress" state: the site's lease says that.
CREATE TABLE urls (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    site_id         bigint NOT NULL REFERENCES sites (id),
    url             text NOT NULL UNIQUE,
    depth           smallint NOT NULL DEFAULT 0,
    priority        smallint NOT NULL DEFAULT 0,
    state           text NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'done', 'failed')),
    attempts        smallint NOT NULL DEFAULT 0,
    next_attempt_at timestamptz NOT NULL DEFAULT '-infinity',
    last_error      text,
    source          text,
    parent_id       bigint,
    discovered_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX urls_pick ON urls (site_id, priority DESC, depth, id) WHERE state = 'pending';

CREATE TABLE blobs (
    sha256      bytea PRIMARY KEY,
    size_raw    bigint NOT NULL,
    size_stored bigint NOT NULL,
    first_seen  timestamptz NOT NULL DEFAULT now()
);

-- Append-only log of every request, partitioned by month (see db.ensure_partitions).
CREATE TABLE fetches (
    id           bigint GENERATED ALWAYS AS IDENTITY,
    url_id       bigint NOT NULL REFERENCES urls (id),
    fetched_at   timestamptz NOT NULL DEFAULT now(),
    status       smallint,
    final_url    text,
    content_type text,
    blob_sha     bytea REFERENCES blobs (sha256),
    truncated    boolean NOT NULL DEFAULT false,
    elapsed_ms   integer,
    proxy        text,
    error        text,
    headers      jsonb,
    PRIMARY KEY (id, fetched_at)
) PARTITION BY RANGE (fetched_at);
CREATE INDEX fetches_url ON fetches (url_id, fetched_at);
