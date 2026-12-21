"""
Database operations for OCR processing client.

Handles connection pooling, document fetching, and result storage.
Adapted from rapid_paddle/docker/ocr_db_pool.py
"""

import asyncio
import asyncpg
import logging
import time
import re
from datetime import date, datetime, timedelta
from typing import List, Dict, Optional, Any, Tuple
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)


class CircuitBreakerError(Exception):
    """Raised when circuit breaker is open."""
    pass


class CircuitBreaker:
    """Circuit breaker pattern to prevent cascading failures."""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: int = 60,
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.last_failure_time: Optional[datetime] = None
        self.state = "closed"

    async def call(self, func, *args, **kwargs):
        """Execute async function with circuit breaker protection."""
        if self.state == "open":
            if self._should_attempt_reset():
                self.state = "half-open"
                logger.info("Circuit breaker entering half-open state")
            else:
                raise CircuitBreakerError(
                    f"Circuit breaker is open (failures: {self.failure_count})"
                )

        try:
            result = await func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise

    def _should_attempt_reset(self) -> bool:
        return (
            self.last_failure_time
            and datetime.now() - self.last_failure_time > timedelta(seconds=self.recovery_timeout)
        )

    def _on_success(self):
        self.failure_count = 0
        self.last_failure_time = None
        if self.state != "closed":
            self.state = "closed"
            logger.info("Circuit breaker closed - system recovered")

    def _on_failure(self):
        self.failure_count += 1
        self.last_failure_time = datetime.now()
        if self.failure_count >= self.failure_threshold:
            self.state = "open"
            logger.error(f"Circuit breaker opened - failures: {self.failure_count}")


class OCRDatabasePool:
    """Database connection pool for OCR processing."""

    def __init__(
        self,
        max_connections: int = 6,
        database_url: Optional[str] = None,
        supabase_url: str = "",
        database_password: str = "",
    ):
        self.database_url = database_url
        self.supabase_url = supabase_url
        self.database_password = database_password
        self.max_connections = max_connections
        self._pool: Optional[asyncpg.Pool] = None
        self.circuit_breaker = CircuitBreaker()
        self.stats = {
            "total_queries": 0,
            "query_errors": 0,
        }
        self._candidate_table_checked = False
        self._candidate_table_available = False
        self._candidate_source_cache = {}

    async def initialize(self):
        """Initialize the connection pool."""
        if self.database_url:
            # Direct connection via DATABASE_URL
            from urllib.parse import urlparse
            parsed = urlparse(self.database_url)
            logger.info(f"Connecting to {parsed.hostname}:{parsed.port or 5432}/{parsed.path.lstrip('/')}")

            use_ssl = parsed.hostname not in ("localhost", "127.0.0.1", "::1")
            self._pool = await asyncpg.create_pool(
                dsn=self.database_url,
                min_size=2,
                max_size=self.max_connections,
                max_queries=1000,
                max_inactive_connection_lifetime=300,
                command_timeout=300.0,
                ssl="require" if use_ssl else None,
            )
        else:
            raise ValueError("DATABASE_URL must be set in environment")

        logger.info(f"Database pool initialized (max {self.max_connections} connections)")

    async def _document_source_table(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        county: Optional[str] = None,
    ) -> str:
        """Use a staged OCR candidate table only when it matches this run."""
        if not self._candidate_table_checked:
            row = await self.fetchrow(
                "SELECT to_regclass('public._ocr_candidate_documents') IS NOT NULL AS exists"
            )
            self._candidate_table_available = bool(row and row["exists"])
            self._candidate_table_checked = True
        if not self._candidate_table_available:
            return "documents"

        key = (start_date, end_date, county)
        if key in self._candidate_source_cache:
            return self._candidate_source_cache[key]

        if start_date or end_date or county:
            row = await self.fetchrow(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM _ocr_candidate_documents d
                    WHERE ($1::text IS NULL OR d.recorded_at >= ($1::text)::timestamptz)
                      AND ($2::text IS NULL OR d.recorded_at < (($2::text)::timestamptz + interval '1 day'))
                      AND (
                          $3::text IS NULL
                          OR d.county_id = (
                              SELECT id
                              FROM counties
                              WHERE lower(slug) = lower($3::text)
                                 OR lower(code) = lower($3::text)
                                 OR lower(replace(code, 'NC-', '')) = lower($3::text)
                                 OR lower(name) = lower($3::text)
                              LIMIT 1
                          )
                      )
                    LIMIT 1
                ) AS has_matching_candidates
                """,
                start_date,
                end_date,
                county,
            )
            if not row or not row["has_matching_candidates"]:
                logger.info(
                    "Ignoring local _ocr_candidate_documents table: no rows match current filters"
                )
                self._candidate_source_cache[key] = "documents"
                return "documents"

        logger.info("Using local _ocr_candidate_documents table for document selection")
        self._candidate_source_cache[key] = "_ocr_candidate_documents"
        return "_ocr_candidate_documents"

    async def close(self):
        """Close the connection pool."""
        if self._pool:
            await self._pool.close()
            logger.info("Database pool closed")

    @asynccontextmanager
    async def acquire(self):
        """Acquire a connection from the pool."""
        if not self._pool:
            raise RuntimeError("Pool not initialized")

        async with self._pool.acquire() as conn:
            yield conn

    async def execute(self, query: str, *args) -> str:
        """Execute a query."""
        async with self.acquire() as conn:
            self.stats["total_queries"] += 1
            try:
                return await self.circuit_breaker.call(conn.execute, query, *args)
            except Exception:
                self.stats["query_errors"] += 1
                raise

    async def fetch(self, query: str, *args) -> List[asyncpg.Record]:
        """Fetch rows from a query."""
        async with self.acquire() as conn:
            self.stats["total_queries"] += 1
            try:
                return await self.circuit_breaker.call(conn.fetch, query, *args)
            except Exception:
                self.stats["query_errors"] += 1
                raise

    async def fetchrow(self, query: str, *args) -> Optional[asyncpg.Record]:
        """Fetch a single row."""
        async with self.acquire() as conn:
            self.stats["total_queries"] += 1
            try:
                return await self.circuit_breaker.call(conn.fetchrow, query, *args)
            except Exception:
                self.stats["query_errors"] += 1
                raise


class DocumentOperations:
    """High-level document operations for OCR processing."""

    def __init__(self, pool: OCRDatabasePool):
        self.pool = pool

    async def _document_source_table(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        county: Optional[str] = None,
    ) -> str:
        return await self.pool._document_source_table(start_date, end_date, county)

    async def fetch_unprocessed_documents(
        self,
        limit: int = 100,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        county: Optional[str] = None,
        excluded_types: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Fetch documents WITHOUT ocr_results records.
        For "new" mode - processing fresh documents.
        """
        excluded = excluded_types or ["UNUSED FILE NUMBER", "BLANK"]

        params: List[Any] = []
        param_idx = 1

        # Excluded types as parameterized array
        params.append(excluded)
        excluded_param = f"${param_idx}::text[]"
        param_idx += 1

        date_filter = ""
        if start_date:
            date_filter += f" AND d.recorded_at >= ${param_idx}::timestamptz"
            params.append(start_date)
            param_idx += 1

        if end_date:
            date_filter += f" AND d.recorded_at < (${param_idx}::timestamptz + interval '1 day')"
            params.append(end_date)
            param_idx += 1

        if county:
            date_filter += (
                f" AND d.county_id = ("
                f"SELECT id FROM counties "
                f"WHERE lower(slug) = lower(${param_idx}::text) "
                f"OR lower(code) = lower(${param_idx}::text) "
                f"OR lower(replace(code, 'NC-', '')) = lower(${param_idx}::text) "
                f"OR lower(name) = lower(${param_idx}::text) "
                f"LIMIT 1)"
            )
            params.append(county)
            param_idx += 1

        params.append(limit)

        source_table = await self._document_source_table(start_date, end_date, county)
        query = f"""
            SELECT
                d.id,
                d.source_document_id,
                d.document_type,
                d.book_page_number,
                d.recorded_at,
                d.pdf_url,
                d.pdf_storage_key,
                d.pdf_rel_path,
                d.legal_description
            FROM {source_table} d
            LEFT JOIN ocr_results o ON o.document_id = d.id
            WHERE o.id IS NULL
            AND d.pdf_url IS NOT NULL
            AND d.document_type != ALL({excluded_param})
            AND COALESCE(d.extra_data->>'ocr_skip', 'false') <> 'true'
            {date_filter}
            ORDER BY d.recorded_at DESC
            LIMIT ${param_idx}
        """

        rows = await self.pool.fetch(query, *params)
        return [dict(r) for r in rows]

    async def fetch_documents_for_reprocessing(
        self,
        limit: int = 100,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        county: Optional[str] = None,
        excluded_types: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Fetch documents that HAVE ocr_results but need reprocessing.
        For "reprocess" mode - improving existing OCR.
        """
        excluded = excluded_types or ["UNUSED FILE NUMBER", "BLANK"]

        params: List[Any] = []
        param_idx = 1

        # Excluded types as parameterized array
        params.append(excluded)
        excluded_param = f"${param_idx}::text[]"
        param_idx += 1

        date_filter = ""
        if start_date:
            date_filter += f" AND d.recorded_at >= ${param_idx}::timestamptz"
            params.append(start_date)
            param_idx += 1

        if end_date:
            date_filter += f" AND d.recorded_at < (${param_idx}::timestamptz + interval '1 day')"
            params.append(end_date)
            param_idx += 1

        if county:
            date_filter += (
                f" AND d.county_id = ("
                f"SELECT id FROM counties "
                f"WHERE lower(slug) = lower(${param_idx}::text) "
                f"OR lower(code) = lower(${param_idx}::text) "
                f"OR lower(replace(code, 'NC-', '')) = lower(${param_idx}::text) "
                f"OR lower(name) = lower(${param_idx}::text) "
                f"LIMIT 1)"
            )
            params.append(county)
            param_idx += 1

        params.append(limit)

        query = f"""
            SELECT
                d.id,
                d.source_document_id,
                d.document_type,
                d.book_page_number,
                d.recorded_at,
                d.pdf_url,
                d.pdf_storage_key,
                d.pdf_rel_path,
                d.legal_description,
                o.id as ocr_result_id
            FROM documents d
            INNER JOIN ocr_results o ON o.document_id = d.id
            WHERE d.pdf_url IS NOT NULL
            AND d.document_type != ALL({excluded_param})
            {date_filter}
            ORDER BY d.recorded_at DESC
            LIMIT ${param_idx}
        """

        rows = await self.pool.fetch(query, *params)
        return [dict(r) for r in rows]

    async def save_ocr_results(self, results: List[Dict]) -> int:
        """
        Save OCR results to database using bulk COPY + INSERT ON CONFLICT.

        Uses a temp table and COPY protocol for much faster batch inserts
        compared to individual INSERT statements.

        Args:
            results: List of dicts with document_id, full_text, pages, confidence, processing_time

        Returns:
            Number of rows saved
        """
        if not results:
            return 0

        import json as json_mod
        import uuid as uuid_mod

        # Prepare records
        records = []
        for r in results:
            doc_id = r['document_id']
            if isinstance(doc_id, str):
                doc_id = uuid_mod.UUID(doc_id)

            # Ensure ocr_metadata is a JSON string
            metadata = r.get('ocr_metadata', '{}')
            if isinstance(metadata, dict):
                metadata = json_mod.dumps(metadata)

            records.append((
                doc_id,
                r.get('full_text', ''),
                r.get('pages', 0),
                float(r.get('confidence', 95.0)),
                float(r.get('processing_time', 0)),
                metadata,
            ))

        temp_table = f"ocr_temp_{int(time.time() * 1000)}"

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(f"""
                    CREATE TEMP TABLE {temp_table} (
                        document_id UUID,
                        full_text TEXT,
                        pages INTEGER,
                        confidence NUMERIC,
                        processing_time NUMERIC,
                        ocr_metadata TEXT
                    ) ON COMMIT DROP
                """)

                await conn.copy_records_to_table(
                    temp_table,
                    records=records,
                    columns=['document_id', 'full_text', 'pages',
                             'confidence', 'processing_time', 'ocr_metadata'],
                )

                await conn.execute(f"""
                    INSERT INTO ocr_results (
                        document_id, full_text, pages, confidence,
                        processing_time, ocr_metadata, created_at, updated_at
                    )
                    SELECT document_id, full_text, pages, confidence,
                           processing_time, ocr_metadata::jsonb, NOW(), NOW()
                    FROM {temp_table}
                    ON CONFLICT (document_id) DO UPDATE SET
                        full_text = EXCLUDED.full_text,
                        pages = EXCLUDED.pages,
                        confidence = EXCLUDED.confidence,
                        processing_time = EXCLUDED.processing_time,
                        ocr_metadata = COALESCE(ocr_results.ocr_metadata, '{{}}'::jsonb) || EXCLUDED.ocr_metadata,
                        updated_at = NOW()
                """)

        return len(records)

    async def get_document_count(
        self,
        mode: str = "new",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        county: Optional[str] = None,
        excluded_types: Optional[List[str]] = None,
        included_types: Optional[List[str]] = None,
        uploaded_after: Optional[str] = None,
        uploaded_before: Optional[str] = None,
        reprocess_before: Optional[str] = None,
        source_ids: Optional[List[str]] = None,
    ) -> int:
        """Get count of documents matching criteria.

        Uses fast approximate count (pg_class stats) when no filters are
        applied in 'new' mode, since the exact COUNT query scans millions
        of rows. Falls back to exact count when filters are present.
        """
        has_filters = any([start_date, end_date, county, included_types,
                          uploaded_after, uploaded_before, reprocess_before,
                          source_ids])

        # Fast path: approximate count from pg_class stats (~0.1s vs ~25s)
        if mode == "new" and not has_filters:
            row = await self.pool.fetchrow("""
                SELECT
                    (SELECT reltuples::bigint FROM pg_class WHERE relname = 'documents') -
                    (SELECT reltuples::bigint FROM pg_class WHERE relname = 'ocr_results')
                    AS approx_missing
            """)
            return max(row["approx_missing"], 0) if row else 0

        # Exact count when filters are applied
        source_table = (
            "documents" if (uploaded_after or uploaded_before or source_ids)
            else await self._document_source_table(start_date, end_date, county)
        )
        excluded = excluded_types or ["UNUSED FILE NUMBER", "BLANK"]

        f = QueryFilter()

        f.add("d.document_type != ALL(${idx}::text[])", excluded)

        if included_types:
            f.add("d.document_type = ANY(${idx}::text[])", included_types)
        if start_date:
            f.add("d.recorded_at >= ${idx}::timestamptz", start_date)
        if end_date:
            f.add("d.recorded_at < (${idx}::timestamptz + interval '1 day')", end_date)
        if county:
            f.add(
                "d.county_id = ("
                "SELECT id FROM counties "
                "WHERE lower(slug) = lower(${idx}::text) "
                "OR lower(code) = lower(${idx}::text) "
                "OR lower(replace(code, 'NC-', '')) = lower(${idx}::text) "
                "OR lower(name) = lower(${idx}::text) "
                "LIMIT 1)",
                county,
            )
        if source_ids:
            f.add("d.source_document_id = ANY(${idx}::text[])", source_ids)
        if uploaded_after:
            f.add("d.created_at >= ${idx}::timestamptz", uploaded_after)
        if uploaded_before:
            f.add("d.created_at < (${idx}::timestamptz + interval '1 day')", uploaded_before)

        if mode == "new":
            f.add_raw("NOT EXISTS (SELECT 1 FROM ocr_results o WHERE o.document_id = d.id)")
            if not source_ids:
                f.add_raw("COALESCE(d.extra_data->>'ocr_skip', 'false') <> 'true'")

            query = f"""
                SELECT COUNT(*) FROM {source_table} d
                WHERE d.pdf_url IS NOT NULL
                {f.where_clause}
            """
            row = await self.pool.fetchrow(query, *f.params)
            return row[0] if row else 0
        else:
            # Reprocess mode: count from local ocr_results to avoid slow
            # cross-server JOIN with foreign documents table.
            local_f = QueryFilter()
            if reprocess_before:
                local_f.add("o.updated_at < ${idx}::timestamp", reprocess_before)

            # Use materialized type table if available
            type_join = ""
            if included_types:
                row = await self.pool.fetchrow(
                    "SELECT EXISTS (SELECT 1 FROM pg_tables WHERE tablename = '_dot_ids')"
                )
                if row and row[0]:
                    type_join = "JOIN _dot_ids t ON t.id = o.document_id"

            query = f"""
                SELECT COUNT(*) FROM ocr_results o
                {type_join}
                WHERE 1=1
                {local_f.where_clause}
            """
            row = await self.pool.fetchrow(query, *local_f.params)
            return row[0] if row else 0

    async def fetch_documents_chunked(
        self,
        mode: str = "new",
        chunk_size: int = 500,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        county: Optional[str] = None,
        excluded_types: Optional[List[str]] = None,
        included_types: Optional[List[str]] = None,
        uploaded_after: Optional[str] = None,
        uploaded_before: Optional[str] = None,
        reprocess_before: Optional[str] = None,
        source_ids: Optional[List[str]] = None,
        cursor_recorded_at: Optional[Any] = None,
        cursor_id: Optional[Any] = None,
    ) -> Tuple[List[Dict], Optional[Any], Optional[Any]]:
        """
        Fetch a chunk of documents using keyset pagination.

        Uses (recorded_at, id) as the cursor for stable ordering
        even when multiple documents share the same recorded_at.

        Args:
            mode: "new" for unprocessed, "reprocess" for existing
            chunk_size: Number of documents per chunk
            start_date: Filter recorded_at >= date
            end_date: Filter recorded_at through the full date
            excluded_types: Document types to exclude
            included_types: Document types to include (overrides exclusion)
            uploaded_after: Filter created_at >= date
            uploaded_before: Filter created_at <= date
            cursor_recorded_at: Keyset cursor - recorded_at from last row
            cursor_id: Keyset cursor - id from last row

        Returns:
            (documents, next_cursor_recorded_at, next_cursor_id)
            Cursors are None when no more documents available.
        """
        # Reprocess mode uses two-step query to avoid slow FDW join
        if mode == "reprocess":
            return await self._fetch_reprocess_chunked(
                chunk_size=chunk_size,
                start_date=start_date,
                end_date=end_date,
                county=county,
                excluded_types=excluded_types,
                included_types=included_types,
                uploaded_after=uploaded_after,
                uploaded_before=uploaded_before,
                reprocess_before=reprocess_before,
                source_ids=source_ids,
                cursor_recorded_at=cursor_recorded_at,
                cursor_id=cursor_id,
            )

        # "new" mode: single query with NOT EXISTS
        source_table = (
            "documents" if (uploaded_after or uploaded_before or source_ids)
            else await self._document_source_table(start_date, end_date, county)
        )
        excluded = excluded_types or ["UNUSED FILE NUMBER", "BLANK"]
        f = QueryFilter()

        f.add("d.document_type != ALL(${idx}::text[])", excluded)

        if included_types:
            f.add("d.document_type = ANY(${idx}::text[])", included_types)
        if start_date:
            f.add("d.recorded_at >= ${idx}::timestamptz", start_date)
        if end_date:
            f.add("d.recorded_at < (${idx}::timestamptz + interval '1 day')", end_date)
        if county:
            f.add(
                "d.county_id = ("
                "SELECT id FROM counties "
                "WHERE lower(slug) = lower(${idx}::text) "
                "OR lower(code) = lower(${idx}::text) "
                "OR lower(replace(code, 'NC-', '')) = lower(${idx}::text) "
                "OR lower(name) = lower(${idx}::text) "
                "LIMIT 1)",
                county,
            )
        if source_ids:
            f.add("d.source_document_id = ANY(${idx}::text[])", source_ids)
        if uploaded_after:
            f.add("d.created_at >= ${idx}::timestamptz", uploaded_after)
        if uploaded_before:
            f.add("d.created_at < (${idx}::timestamptz + interval '1 day')", uploaded_before)

        if cursor_recorded_at is not None and cursor_id is not None:
            f.add_double(
                "(d.recorded_at, d.id) < (${idx1}::timestamptz, ${idx2}::uuid)",
                cursor_recorded_at, cursor_id
            )

        f.add_raw("NOT EXISTS (SELECT 1 FROM ocr_results o WHERE o.document_id = d.id)")
        if not source_ids:
            f.add_raw("COALESCE(d.extra_data->>'ocr_skip', 'false') <> 'true'")

        limit_idx = f.next_idx
        all_params = f.params + [chunk_size]

        query = f"""
            SELECT
                d.id,
                d.source_document_id,
                d.document_type,
                d.book_page_number,
                d.recorded_at,
                d.pdf_url,
                d.pdf_storage_key,
                d.pdf_rel_path,
                d.legal_description
            FROM {source_table} d
            WHERE d.pdf_url IS NOT NULL
            {f.where_clause}
            ORDER BY d.recorded_at DESC, d.id DESC
            LIMIT ${limit_idx}
        """

        rows = await self.pool.fetch(query, *all_params)
        documents = [dict(r) for r in rows]

        if len(documents) < chunk_size:
            return documents, None, None

        last = documents[-1]
        return documents, last['recorded_at'], last['id']

    async def _fetch_reprocess_chunked(
        self,
        chunk_size: int = 500,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        county: Optional[str] = None,
        excluded_types: Optional[List[str]] = None,
        included_types: Optional[List[str]] = None,
        uploaded_after: Optional[str] = None,
        uploaded_before: Optional[str] = None,
        reprocess_before: Optional[str] = None,
        source_ids: Optional[List[str]] = None,
        cursor_recorded_at: Optional[Any] = None,
        cursor_id: Optional[Any] = None,
    ) -> Tuple[List[Dict], Optional[Any], Optional[Any]]:
        """
        Two-step fetch for reprocess mode.

        Step 1: Query local ocr_results for candidate document_ids (fast).
        Step 2: Fetch document details from foreign documents table
                using WHERE id = ANY(...) to push PK filter to remote.

        This avoids the slow cross-server JOIN between local ocr_results
        and the foreign documents table (Supabase via postgres_fdw).

        Cursors use (updated_at, document_id) from ocr_results for
        keyset pagination on the local table.
        """
        excluded = excluded_types or ["UNUSED FILE NUMBER", "BLANK"]

        # Step 1: Get candidate document_ids from local ocr_results
        # When included_types is set, JOIN with _dot_ids (or similar
        # materialized type table) to pre-filter locally.
        local_f = QueryFilter()
        if source_ids:
            # Resolve the small explicit allowlist before paginating local OCR
            # rows. Applying source_ids only in Step 2 can repeatedly select an
            # unrelated oldest chunk in Step 1, yielding zero target documents.
            source_rows = await self.pool.fetch(
                """
                SELECT id
                FROM documents
                WHERE source_document_id = ANY($1::text[])
                """,
                source_ids,
            )
            source_document_ids = [row["id"] for row in source_rows]
            if not source_document_ids:
                return [], None, None
            local_f.add(
                "o.document_id = ANY(${idx}::uuid[])",
                source_document_ids,
            )
        if reprocess_before:
            local_f.add("o.updated_at < ${idx}::timestamp", reprocess_before)

        if cursor_recorded_at is not None and cursor_id is not None:
            local_f.add_double(
                "(o.updated_at, o.document_id) > (${idx1}::timestamptz, ${idx2}::uuid)",
                cursor_recorded_at, cursor_id
            )

        # Check for materialized type filter table (_dot_ids etc.)
        type_join = ""
        if included_types and not hasattr(self, '_type_table_checked'):
            self._type_table_checked = True
            row = await self.pool.fetchrow(
                "SELECT EXISTS (SELECT 1 FROM pg_tables WHERE tablename = '_dot_ids')"
            )
            self._has_type_table = row[0] if row else False
            if self._has_type_table:
                logger.info("Using materialized _dot_ids table for type filtering")

        # An explicit source allowlist is already resolved to exact document
        # UUIDs above. Do not intersect it with _dot_ids: that helper table can
        # lag newly fetched/reclassified documents and silently drop requested
        # reprocess targets. Step 2 still enforces included_types.
        if included_types and not source_ids and getattr(self, '_has_type_table', False):
            type_join = "JOIN _dot_ids t ON t.id = o.document_id"

        limit_idx = local_f.next_idx
        local_params = local_f.params + [chunk_size]

        local_query = f"""
            SELECT o.document_id, o.id as ocr_result_id, o.updated_at
            FROM ocr_results o
            {type_join}
            WHERE 1=1
            {local_f.where_clause}
            ORDER BY o.updated_at ASC, o.document_id ASC
            LIMIT ${limit_idx}
        """
        local_rows = await self.pool.fetch(local_query, *local_params)

        if not local_rows:
            return [], None, None

        doc_ids = [r['document_id'] for r in local_rows]
        ocr_map = {r['document_id']: r['ocr_result_id'] for r in local_rows}

        # Step 2: Fetch document details from foreign table
        doc_f = QueryFilter()
        doc_f.add("d.id = ANY(${idx}::uuid[])", doc_ids)
        doc_f.add("d.document_type != ALL(${idx}::text[])", excluded)

        if included_types:
            doc_f.add("d.document_type = ANY(${idx}::text[])", included_types)
        if start_date:
            doc_f.add("d.recorded_at >= ${idx}::timestamptz", start_date)
        if end_date:
            doc_f.add("d.recorded_at < (${idx}::timestamptz + interval '1 day')", end_date)
        if county:
            doc_f.add(
                "d.county_id = ("
                "SELECT id FROM counties "
                "WHERE lower(slug) = lower(${idx}::text) "
                "OR lower(code) = lower(${idx}::text) "
                "OR lower(replace(code, 'NC-', '')) = lower(${idx}::text) "
                "OR lower(name) = lower(${idx}::text) "
                "LIMIT 1)",
                county,
            )
        if source_ids:
            doc_f.add("d.source_document_id = ANY(${idx}::text[])", source_ids)
        if uploaded_after:
            doc_f.add("d.created_at >= ${idx}::timestamptz", uploaded_after)
        if uploaded_before:
            doc_f.add("d.created_at < (${idx}::timestamptz + interval '1 day')", uploaded_before)

        doc_query = f"""
            SELECT
                d.id,
                d.source_document_id,
                d.document_type,
                d.book_page_number,
                d.recorded_at,
                d.pdf_url,
                d.pdf_storage_key,
                d.pdf_rel_path,
                d.legal_description
            FROM documents d
            WHERE d.pdf_url IS NOT NULL
            {doc_f.where_clause}
        """
        doc_rows = await self.pool.fetch(doc_query, *doc_f.params)
        documents = [dict(r) for r in doc_rows]

        # Attach ocr_result_id from local lookup
        for doc in documents:
            doc['ocr_result_id'] = ocr_map[doc['id']]

        # Cursor from last local row for keyset pagination
        last_local = local_rows[-1]
        if len(local_rows) < chunk_size:
            return documents, None, None

        return documents, last_local['updated_at'], last_local['document_id']


class QueryFilter:
    """Builds parameterized WHERE clauses incrementally.

    Tracks parameter indices for asyncpg $N placeholders and
    accumulates conditions and parameter values.
    """

    def __init__(self, param_start: int = 1):
        self._conditions: List[str] = []
        self._params: List[Any] = []
        self._idx = param_start

    def add(self, sql_template: str, value: Any):
        """Add a condition with one parameter. Template uses {idx} placeholder."""
        self._conditions.append(sql_template.replace("{idx}", str(self._idx)))
        # asyncpg requires actual date/datetime objects, not strings
        if "::timestamp" in sql_template and isinstance(value, str):
            value = date.fromisoformat(value)
        self._params.append(value)
        self._idx += 1

    def add_double(self, sql_template: str, value1: Any, value2: Any):
        """Add a condition with two parameters. Template uses {idx1} and {idx2}."""
        rendered = sql_template.replace("{idx1}", str(self._idx)).replace("{idx2}", str(self._idx + 1))
        self._conditions.append(rendered)
        self._params.extend([value1, value2])
        self._idx += 2

    def add_raw(self, condition: str):
        """Add a condition with no parameters."""
        self._conditions.append(condition)

    @property
    def where_clause(self) -> str:
        """Return conditions as 'AND cond1 AND cond2 ...' string."""
        if not self._conditions:
            return ""
        return "AND " + " AND ".join(self._conditions)

    @property
    def params(self) -> list:
        return list(self._params)

    @property
    def next_idx(self) -> int:
        return self._idx
