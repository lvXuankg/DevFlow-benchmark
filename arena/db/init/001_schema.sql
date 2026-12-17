-- =============================================================================
-- DevFlow Agent Benchmark Arena — PostgreSQL 17 + pgvector Schema
-- Executed automatically by PostgreSQL docker-entrypoint-initdb.d on first boot.
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- -----------------------------------------------------------------------------
-- 1. Immutable Agent Submissions (evolutionary DAG via parent_id)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS submissions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    slug TEXT UNIQUE NOT NULL,
    agent_name TEXT NOT NULL,
    version_tag TEXT NOT NULL,
    category TEXT NOT NULL CHECK (
        category IN (
            'ci_summary',
            'project_qa',
            'task_breakdown',
            'ci_clustering',
            'prompt_injection_safety'
        )
    ),
    parent_id UUID NULL REFERENCES submissions(id) ON DELETE RESTRICT,
    is_baseline BOOLEAN NOT NULL DEFAULT FALSE,
    is_mock_seed BOOLEAN NOT NULL DEFAULT FALSE,
    description TEXT NOT NULL DEFAULT '',
    changelog TEXT NOT NULL DEFAULT '',
    git_commit TEXT,
    code_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_config JSONB NOT NULL,
    prompts JSONB NOT NULL DEFAULT '{}'::jsonb,
    output_schema JSONB,
    architecture_graph JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (agent_name, category, version_tag)
);

-- Enforce strict immutability: past submissions may NEVER be updated or deleted.
CREATE OR REPLACE FUNCTION prevent_submission_mutation()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION
        'submissions table is immutable: % on submission id=% (slug=%) is forbidden; insert a new version referencing parent_id instead.',
        TG_OP, OLD.id, OLD.slug
        USING ERRCODE = 'restrict_violation';
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_submissions_immutable ON submissions;
CREATE TRIGGER trg_submissions_immutable
    BEFORE UPDATE OR DELETE ON submissions
    FOR EACH ROW
    EXECUTE FUNCTION prevent_submission_mutation();

-- -----------------------------------------------------------------------------
-- 2. Benchmark Runs (Aggregate metrics for dev & sealed eval splits)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS benchmark_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    submission_id UUID NOT NULL REFERENCES submissions(id) ON DELETE RESTRICT,
    split TEXT NOT NULL CHECK (split IN ('dev', 'eval')),
    category TEXT NOT NULL CHECK (
        category IN (
            'ci_summary',
            'project_qa',
            'task_breakdown',
            'ci_clustering',
            'prompt_injection_safety'
        )
    ),
    status TEXT NOT NULL DEFAULT 'completed' CHECK (
        status IN ('queued', 'running', 'completed', 'failed')
    ),
    execution_mode TEXT NOT NULL DEFAULT 'mock' CHECK (
        execution_mode IN ('mock', 'gateway', 'pgvector')
    ),
    trials INTEGER NOT NULL DEFAULT 3,
    seed INTEGER NOT NULL DEFAULT 42,
    sample_count INTEGER NOT NULL DEFAULT 50,
    ranking_score_mean DOUBLE PRECISION NOT NULL,
    ranking_score_std DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    p95_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    cost_per_1k_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
    total_completion_tokens INTEGER NOT NULL DEFAULT 0,
    wasted_token_rate DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    error_message TEXT,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- -----------------------------------------------------------------------------
-- 3. Dev Error Samples (STRICT SEALED EVAL GUARD: split MUST equal 'dev')
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dev_error_samples (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id UUID NOT NULL REFERENCES benchmark_runs(id) ON DELETE CASCADE,
    submission_id UUID NOT NULL REFERENCES submissions(id) ON DELETE CASCADE,
    split TEXT NOT NULL DEFAULT 'dev' CHECK (split = 'dev'),
    category TEXT NOT NULL CHECK (
        category IN (
            'ci_summary',
            'project_qa',
            'task_breakdown',
            'ci_clustering',
            'prompt_injection_safety'
        )
    ),
    sample_id TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    error_type TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'medium' CHECK (
        severity IN ('low', 'medium', 'high', 'critical')
    ),
    input_preview TEXT NOT NULL,
    expected_output TEXT,
    actual_output TEXT,
    validator_errors JSONB NOT NULL DEFAULT '[]'::jsonb,
    metrics_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    diagnosis_note TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Belt-and-suspenders Sealed Eval Vault guard: prevent attaching error samples
-- to any benchmark_runs row whose split is not 'dev'.
CREATE OR REPLACE FUNCTION enforce_dev_only_error_samples()
RETURNS TRIGGER AS $$
DECLARE
    run_split TEXT;
BEGIN
    SELECT split INTO run_split FROM benchmark_runs WHERE id = NEW.run_id;
    IF run_split IS DISTINCT FROM 'dev' THEN
        RAISE EXCEPTION
            'Sealed Eval Vault violation: dev_error_samples cannot reference run_id=% with split=%',
            NEW.run_id, COALESCE(run_split, 'NULL')
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_dev_error_samples_dev_only ON dev_error_samples;
CREATE TRIGGER trg_dev_error_samples_dev_only
    BEFORE INSERT OR UPDATE ON dev_error_samples
    FOR EACH ROW
    EXECUTE FUNCTION enforce_dev_only_error_samples();

-- -----------------------------------------------------------------------------
-- 4. pgvector CI Failure Clustering Tables
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ci_clusters (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id UUID REFERENCES benchmark_runs(id) ON DELETE CASCADE,
    submission_id UUID REFERENCES submissions(id) ON DELETE CASCADE,
    cluster_key TEXT NOT NULL,
    representative_signature TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL DEFAULT 64,
    centroid vector(1536),
    centroid_64 vector(64),
    member_count INTEGER NOT NULL DEFAULT 1,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ci_failure_embeddings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id UUID REFERENCES benchmark_runs(id) ON DELETE CASCADE,
    submission_id UUID REFERENCES submissions(id) ON DELETE CASCADE,
    cluster_id UUID REFERENCES ci_clusters(id) ON DELETE SET NULL,
    sample_id TEXT NOT NULL,
    true_bug_id TEXT NOT NULL,
    signature_hash TEXT NOT NULL,
    export_signature TEXT,
    used_vector BOOLEAN NOT NULL DEFAULT TRUE,
    embedding vector(1536),
    embedding_64 vector(64),
    cosine_similarity DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- -----------------------------------------------------------------------------
-- 5. Indexes (HNSW Cosine Vector Indexes + Relational B-Tree Indexes)
-- -----------------------------------------------------------------------------

-- HNSW cosine distance indexes for pgvector clustering search
CREATE INDEX IF NOT EXISTS idx_ci_clusters_centroid_64_hnsw
    ON ci_clusters USING hnsw (centroid_64 vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_ci_clusters_centroid_hnsw
    ON ci_clusters USING hnsw (centroid vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_ci_failure_embeddings_embedding_64_hnsw
    ON ci_failure_embeddings USING hnsw (embedding_64 vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_ci_failure_embeddings_embedding_hnsw
    ON ci_failure_embeddings USING hnsw (embedding vector_cosine_ops);

-- B-tree indexes for submissions
CREATE INDEX IF NOT EXISTS idx_submissions_parent_id
    ON submissions (parent_id);

CREATE INDEX IF NOT EXISTS idx_submissions_category_created
    ON submissions (category, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_submissions_agent_version
    ON submissions (agent_name, version_tag);

-- B-tree indexes for benchmark_runs
CREATE INDEX IF NOT EXISTS idx_benchmark_runs_submission_id
    ON benchmark_runs (submission_id);

CREATE INDEX IF NOT EXISTS idx_benchmark_runs_submission_split_created
    ON benchmark_runs (submission_id, split, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_benchmark_runs_category_split_created
    ON benchmark_runs (category, split, created_at DESC);

-- B-tree indexes for dev_error_samples
CREATE INDEX IF NOT EXISTS idx_dev_error_samples_run_id
    ON dev_error_samples (run_id);

CREATE INDEX IF NOT EXISTS idx_dev_error_samples_submission_id
    ON dev_error_samples (submission_id);

CREATE INDEX IF NOT EXISTS idx_dev_error_samples_category_split_created
    ON dev_error_samples (category, split, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_dev_error_samples_filter
    ON dev_error_samples (submission_id, error_type, severity);

-- B-tree indexes for ci_clusters & ci_failure_embeddings
CREATE INDEX IF NOT EXISTS idx_ci_clusters_run_id
    ON ci_clusters (run_id);

CREATE INDEX IF NOT EXISTS idx_ci_clusters_submission_id
    ON ci_clusters (submission_id);

CREATE INDEX IF NOT EXISTS idx_ci_failure_embeddings_run_id
    ON ci_failure_embeddings (run_id);

CREATE INDEX IF NOT EXISTS idx_ci_failure_embeddings_submission_id
    ON ci_failure_embeddings (submission_id);

CREATE INDEX IF NOT EXISTS idx_ci_failure_embeddings_cluster_id
    ON ci_failure_embeddings (cluster_id);
