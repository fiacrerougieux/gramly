import { Database } from "bun:sqlite";
import fs from "node:fs";
import path from "node:path";

function boundedLimit(value: number, max: number) {
  return Number.isSafeInteger(value) ? Math.max(0, Math.min(value, max)) : 0;
}

export interface SessionRow {
  id: string;
  agent: string;
  project: string;
  title: string;
  started: string | null;
  ended: string | null;
  messages: number;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  reasoning_tokens: number;
  cost_usd: number;
  co2e_g_low: number;
  co2e_g_mid: number;
  co2e_g_high: number;
  embodied_g: number;
  energy_wh: number;
  size_kind: string;
  explain_json: string | null;
  file_path: string | null;
}

export interface MessageRow {
  id?: number;
  session_id: string;
  ts: string | null;
  role: string;
  text: string;
  model?: string | null;
  input_tokens?: number;
  output_tokens?: number;
}

export interface SpanRow {
  trace_id: string;
  span_id: string;
  parent_id: string | null;
  service: string;
  name: string;
  kind: string; // llm | tool | agent | security | chain | other
  start_ns: number;
  end_ns: number;
  status: string;
  model: string | null;
  provider: string | null;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  reasoning_tokens: number;
  cost_usd: number;
  co2e_g_low: number;
  co2e_g_mid: number;
  co2e_g_high: number;
  embodied_g: number;
  energy_wh: number;
  size_kind: string | null;
  location_confidence: string | null;
  notes: string | null; // JSON
  input: string | null;
  output: string | null;
  attrs: string | null; // JSON
  chat_id: string | null;
}

export interface RefinementRow {
  id?: number;
  created: string;
  trace_id: string;
  workspace_dir: string;
  target: string;
  kind: string; // memory | skill
  summary: string;
  rationale: string;
  before: string;
  after: string;
  status: "proposed" | "applied" | "rejected" | "rolled_back";
  baseline_tokens: number;
  baseline_co2e_mid: number;
  after_trace_id: string | null;
}

export class AppDatabase {
  readonly db: Database;

  constructor(dbPath: string) {
    if (dbPath !== ":memory:") {
      fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    }
    this.db = new Database(dbPath, { create: true });
    if (dbPath !== ":memory:") fs.chmodSync(dbPath, 0o600);
    this.db.exec("PRAGMA busy_timeout = 5000;");
    this.db.exec("PRAGMA journal_mode = WAL;");
    this.db.exec("PRAGMA foreign_keys = ON;");
    this.migrate();
  }

  close(): void {
    this.db.close();
  }

  private migrate(): void {
    const { user_version } = this.db.query("PRAGMA user_version").get() as { user_version: number };
    if (user_version > 1) throw new Error("This database requires a newer version of Gramly");
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS imported_files (
        path TEXT PRIMARY KEY,
        agent TEXT NOT NULL,
        mtime_ms INTEGER NOT NULL,
        size INTEGER NOT NULL,
        session_id TEXT NOT NULL,
        imported_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        agent TEXT NOT NULL,
        project TEXT NOT NULL,
        title TEXT NOT NULL DEFAULT '',
        started TEXT,
        ended TEXT,
        messages INTEGER NOT NULL DEFAULT 0,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        cache_read_tokens INTEGER NOT NULL DEFAULT 0,
        cache_write_tokens INTEGER NOT NULL DEFAULT 0,
        reasoning_tokens INTEGER NOT NULL DEFAULT 0,
        cost_usd REAL NOT NULL DEFAULT 0,
        co2e_g_low REAL NOT NULL DEFAULT 0,
        co2e_g_mid REAL NOT NULL DEFAULT 0,
        co2e_g_high REAL NOT NULL DEFAULT 0,
        embodied_g REAL NOT NULL DEFAULT 0,
        energy_wh REAL NOT NULL DEFAULT 0,
        size_kind TEXT NOT NULL DEFAULT 'none',
        explain_json TEXT,
        file_path TEXT
      );
      CREATE INDEX IF NOT EXISTS sessions_agent_idx ON sessions(agent);
      CREATE INDEX IF NOT EXISTS sessions_project_idx ON sessions(project);
      CREATE INDEX IF NOT EXISTS sessions_started_idx ON sessions(started DESC);

      CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        ts TEXT,
        role TEXT NOT NULL,
        text TEXT NOT NULL,
        model TEXT,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0
      );
      CREATE INDEX IF NOT EXISTS messages_session_idx ON messages(session_id);

      CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
        text,
        content='messages',
        content_rowid='id'
      );

      CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
        INSERT INTO messages_fts(rowid, text) VALUES (new.id, new.text);
      END;
      CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
        INSERT INTO messages_fts(messages_fts, rowid, text) VALUES ('delete', old.id, old.text);
      END;
      CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
        INSERT INTO messages_fts(messages_fts, rowid, text) VALUES ('delete', old.id, old.text);
        INSERT INTO messages_fts(rowid, text) VALUES (new.id, new.text);
      END;

      CREATE TABLE IF NOT EXISTS spans (
        trace_id TEXT NOT NULL,
        span_id TEXT PRIMARY KEY,
        parent_id TEXT,
        service TEXT NOT NULL DEFAULT 'pi',
        name TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT 'other',
        start_ns INTEGER NOT NULL,
        end_ns INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'ok',
        model TEXT,
        provider TEXT,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        cache_read_tokens INTEGER NOT NULL DEFAULT 0,
        cache_write_tokens INTEGER NOT NULL DEFAULT 0,
        reasoning_tokens INTEGER NOT NULL DEFAULT 0,
        cost_usd REAL NOT NULL DEFAULT 0,
        co2e_g_low REAL NOT NULL DEFAULT 0,
        co2e_g_mid REAL NOT NULL DEFAULT 0,
        co2e_g_high REAL NOT NULL DEFAULT 0,
        embodied_g REAL NOT NULL DEFAULT 0,
        energy_wh REAL NOT NULL DEFAULT 0,
        size_kind TEXT,
        location_confidence TEXT,
        notes TEXT,
        input TEXT,
        output TEXT,
        attrs TEXT,
        chat_id TEXT
      );
      CREATE INDEX IF NOT EXISTS spans_trace_idx ON spans(trace_id);
      CREATE INDEX IF NOT EXISTS spans_start_idx ON spans(start_ns DESC);

      CREATE TABLE IF NOT EXISTS refinements (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created TEXT NOT NULL,
        trace_id TEXT NOT NULL,
        workspace_dir TEXT NOT NULL,
        target TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT 'memory',
        summary TEXT NOT NULL,
        rationale TEXT NOT NULL DEFAULT '',
        before TEXT NOT NULL DEFAULT '',
        after TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'proposed',
        baseline_tokens INTEGER NOT NULL DEFAULT 0,
        baseline_co2e_mid REAL NOT NULL DEFAULT 0,
        after_trace_id TEXT
      );
      CREATE INDEX IF NOT EXISTS refinements_trace_idx ON refinements(trace_id);
    `);
    if (user_version === 0) {
      // Older imports may have skipped calls or cached a failed estimate.
      // Invalidate only file fingerprints. Keep the archive until a successful re-import.
      this.db.exec("BEGIN IMMEDIATE; DELETE FROM imported_files; PRAGMA user_version = 1; COMMIT;");
    }
  }

  // ---- Imported files & Sessions ----

  getImportedFile(filePath: string): { mtime_ms: number; size: number; session_id: string; started: string | null } | null {
    return (
      (this.db
        .query("SELECT f.mtime_ms, f.size, f.session_id, s.started FROM imported_files f JOIN sessions s ON f.session_id = s.id WHERE f.path = ?")
        .get(filePath) as { mtime_ms: number; size: number; session_id: string; started: string | null } | null) ?? null
    );
  }

  upsertSessionWithMessages(
    session: SessionRow,
    messages: MessageRow[],
    fileMeta?: { path: string; agent: string; mtime_ms: number; size: number },
  ): void {
    const tx = this.db.transaction(() => {
      // Remove existing messages so FTS5 triggers stay completely clean
      this.db.query("DELETE FROM messages WHERE session_id = ?").run(session.id);

      this.db
        .query(`
          INSERT INTO sessions (
            id, agent, project, title, started, ended, messages,
            input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens,
            cost_usd, co2e_g_low, co2e_g_mid, co2e_g_high, embodied_g, energy_wh,
            size_kind, explain_json, file_path
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
          ON CONFLICT(id) DO UPDATE SET
            agent=excluded.agent, project=excluded.project, title=excluded.title,
            started=excluded.started, ended=excluded.ended, messages=excluded.messages,
            input_tokens=excluded.input_tokens, output_tokens=excluded.output_tokens,
            cache_read_tokens=excluded.cache_read_tokens, cache_write_tokens=excluded.cache_write_tokens,
            reasoning_tokens=excluded.reasoning_tokens, cost_usd=excluded.cost_usd,
            co2e_g_low=excluded.co2e_g_low, co2e_g_mid=excluded.co2e_g_mid, co2e_g_high=excluded.co2e_g_high,
            embodied_g=excluded.embodied_g, energy_wh=excluded.energy_wh,
            size_kind=excluded.size_kind, explain_json=excluded.explain_json, file_path=excluded.file_path
        `)
        .run(
          session.id,
          session.agent,
          session.project,
          session.title,
          session.started,
          session.ended,
          session.messages,
          session.input_tokens,
          session.output_tokens,
          session.cache_read_tokens,
          session.cache_write_tokens,
          session.reasoning_tokens,
          session.cost_usd,
          session.co2e_g_low,
          session.co2e_g_mid,
          session.co2e_g_high,
          session.embodied_g,
          session.energy_wh,
          session.size_kind,
          session.explain_json,
          session.file_path,
        );

      const insMsg = this.db.query(
        "INSERT INTO messages (session_id, ts, role, text, model, input_tokens, output_tokens) VALUES (?, ?, ?, ?, ?, ?, ?)",
      );
      for (const m of messages) {
        insMsg.run(
          session.id,
          m.ts ?? null,
          m.role,
          m.text,
          m.model ?? null,
          m.input_tokens ?? 0,
          m.output_tokens ?? 0,
        );
      }

      if (fileMeta) {
        this.db
          .query(`
            INSERT INTO imported_files (path, agent, mtime_ms, size, session_id, imported_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
              mtime_ms=excluded.mtime_ms, size=excluded.size,
              session_id=excluded.session_id, imported_at=excluded.imported_at
          `)
          .run(fileMeta.path, fileMeta.agent, fileMeta.mtime_ms, fileMeta.size, session.id, new Date().toISOString());
      }
    });
    tx();
  }

  analyticsSessions() {
    return this.db.query(`
      SELECT id, agent, title, project, started, input_tokens + output_tokens AS tokens,
             cost_usd AS cost, co2e_g_mid AS carbon, co2e_g_low AS low, co2e_g_high AS high,
             size_kind, json_extract(explain_json, '$.models') AS models
      FROM sessions ORDER BY started DESC, id
    `).all();
  }

  listSessions(filters?: { agent?: string; project?: string; limit?: number }): SessionRow[] {
    const clauses: string[] = [];
    const params: (string | number)[] = [];
    if (filters?.agent) {
      clauses.push("agent = ?");
      params.push(filters.agent);
    }
    if (filters?.project) {
      clauses.push("project = ?");
      params.push(filters.project);
    }
    const where = clauses.length ? `WHERE ${clauses.join(" AND ")}` : "";
    const limit = boundedLimit(filters?.limit ?? 200, 1000);
    return this.db
      .query(`SELECT * FROM sessions ${where} ORDER BY COALESCE(started, '') DESC LIMIT ?`)
      .all(...params, limit) as SessionRow[];
  }

  getSession(id: string): { session: SessionRow | null; messages: MessageRow[] } {
    const session = (this.db.query("SELECT * FROM sessions WHERE id = ?").get(id) as SessionRow | null) ?? null;
    if (!session) return { session: null, messages: [] };
    const messages = this.db
      .query("SELECT id, session_id, ts, role, text, model, input_tokens, output_tokens FROM messages WHERE session_id = ? ORDER BY id ASC")
      .all(id) as MessageRow[];
    return { session, messages };
  }

  private messageQuery(trimmed: string) {
    return trimmed.split(/\s+/).map(term => `"${term.replaceAll('"', '""')}"`).join(" ");
  }

  matchingSessions(query: string) {
    if (!query.trim()) return [];
    return this.db.query(`SELECT DISTINCT m.session_id FROM messages_fts
      JOIN messages m ON m.id = messages_fts.rowid WHERE messages_fts MATCH ?`)
      .all(this.messageQuery(query.trim())).map(row => (row as {session_id:string}).session_id);
  }

  searchMessages(query: string, limit = 50): Array<{
    session_id: string;
    agent: string;
    project: string;
    title: string;
    started: string | null;
    role: string;
    ts: string | null;
    snippet: string;
  }> {
    const trimmed = query.trim();
    if (!trimmed) return [];
    // Escape FTS5 special operators by quoting terms cleanly
    const safeQuery = this.messageQuery(trimmed);
    return this.db
      .query(`
        SELECT
          m.session_id,
          s.agent,
          s.project,
          s.title,
          s.started,
          m.role,
          m.ts,
          snippet(messages_fts, 0, '<mark>', '</mark>', ' … ', 24) AS snippet
        FROM messages_fts
        JOIN messages m ON m.id = messages_fts.rowid
        JOIN sessions s ON s.id = m.session_id
        WHERE messages_fts MATCH ?
        ORDER BY rank
        LIMIT ?
      `)
      .all(safeQuery, boundedLimit(limit, 200)) as Array<{
      session_id: string;
      agent: string;
      project: string;
      title: string;
      started: string | null;
      role: string;
      ts: string | null;
      snippet: string;
    }>;
  }

  getSessionsSummary(): {
    totals: {
      sessions: number;
      messages: number;
      input_tokens: number;
      output_tokens: number;
      cost_usd: number;
      co2e_g_low: number;
      co2e_g_mid: number;
      co2e_g_high: number;
      energy_wh: number;
    };
    byDay: Array<{
      day: string;
      sessions: number;
      input_tokens: number;
      output_tokens: number;
      cost_usd: number;
      co2e_g_low: number;
      co2e_g_mid: number;
      co2e_g_high: number;
    }>;
    byProject: Array<{
      project: string;
      agent: string;
      sessions: number;
      input_tokens: number;
      output_tokens: number;
      cost_usd: number;
      co2e_g_low: number;
      co2e_g_mid: number;
      co2e_g_high: number;
    }>;
    byAgent: Array<{
      agent: string;
      sessions: number;
      input_tokens: number;
      output_tokens: number;
      cost_usd: number;
      co2e_g_mid: number;
    }>;
  } {
    const totals = this.db
      .query(`
        SELECT
          COUNT(*) AS sessions,
          COALESCE(SUM(messages), 0) AS messages,
          COALESCE(SUM(input_tokens), 0) AS input_tokens,
          COALESCE(SUM(output_tokens), 0) AS output_tokens,
          COALESCE(SUM(cost_usd), 0) AS cost_usd,
          COALESCE(SUM(co2e_g_low), 0) AS co2e_g_low,
          COALESCE(SUM(co2e_g_mid), 0) AS co2e_g_mid,
          COALESCE(SUM(co2e_g_high), 0) AS co2e_g_high,
          COALESCE(SUM(energy_wh), 0) AS energy_wh
        FROM sessions
      `)
      .get() as {
      sessions: number;
      messages: number;
      input_tokens: number;
      output_tokens: number;
      cost_usd: number;
      co2e_g_low: number;
      co2e_g_mid: number;
      co2e_g_high: number;
      energy_wh: number;
    };

    const byDay = this.db
      .query(`
        SELECT
          substr(COALESCE(started, 'unknown'), 1, 10) AS day,
          COUNT(*) AS sessions,
          COALESCE(SUM(input_tokens), 0) AS input_tokens,
          COALESCE(SUM(output_tokens), 0) AS output_tokens,
          COALESCE(SUM(cost_usd), 0) AS cost_usd,
          COALESCE(SUM(co2e_g_low), 0) AS co2e_g_low,
          COALESCE(SUM(co2e_g_mid), 0) AS co2e_g_mid,
          COALESCE(SUM(co2e_g_high), 0) AS co2e_g_high
        FROM sessions
        GROUP BY day
        ORDER BY day DESC
        LIMIT 60
      `)
      .all() as Array<{
      day: string;
      sessions: number;
      input_tokens: number;
      output_tokens: number;
      cost_usd: number;
      co2e_g_low: number;
      co2e_g_mid: number;
      co2e_g_high: number;
    }>;

    const byProject = this.db
      .query(`
        SELECT
          project,
          agent,
          COUNT(*) AS sessions,
          COALESCE(SUM(input_tokens), 0) AS input_tokens,
          COALESCE(SUM(output_tokens), 0) AS output_tokens,
          COALESCE(SUM(cost_usd), 0) AS cost_usd,
          COALESCE(SUM(co2e_g_low), 0) AS co2e_g_low,
          COALESCE(SUM(co2e_g_mid), 0) AS co2e_g_mid,
          COALESCE(SUM(co2e_g_high), 0) AS co2e_g_high
        FROM sessions
        GROUP BY project, agent
        ORDER BY (input_tokens + output_tokens) DESC
        LIMIT 50
      `)
      .all() as Array<{
      project: string;
      agent: string;
      sessions: number;
      input_tokens: number;
      output_tokens: number;
      cost_usd: number;
      co2e_g_low: number;
      co2e_g_mid: number;
      co2e_g_high: number;
    }>;

    const byAgent = this.db
      .query(`
        SELECT
          agent,
          COUNT(*) AS sessions,
          COALESCE(SUM(input_tokens), 0) AS input_tokens,
          COALESCE(SUM(output_tokens), 0) AS output_tokens,
          COALESCE(SUM(cost_usd), 0) AS cost_usd,
          COALESCE(SUM(co2e_g_mid), 0) AS co2e_g_mid
        FROM sessions
        GROUP BY agent
        ORDER BY sessions DESC
      `)
      .all() as Array<{
      agent: string;
      sessions: number;
      input_tokens: number;
      output_tokens: number;
      cost_usd: number;
      co2e_g_mid: number;
    }>;

    return { totals, byDay, byProject, byAgent };
  }

  // ---- Spans & Traces ----

  insertSpan(span: SpanRow): void {
    this.db
      .query(`
        INSERT OR REPLACE INTO spans (
          trace_id, span_id, parent_id, service, name, kind, start_ns, end_ns, status,
          model, provider, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
          reasoning_tokens, cost_usd, co2e_g_low, co2e_g_mid, co2e_g_high, embodied_g, energy_wh,
          size_kind, location_confidence, notes, input, output, attrs, chat_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `)
      .run(
        span.trace_id,
        span.span_id,
        span.parent_id,
        span.service,
        span.name,
        span.kind,
        span.start_ns,
        span.end_ns,
        span.status,
        span.model,
        span.provider,
        span.input_tokens,
        span.output_tokens,
        span.cache_read_tokens,
        span.cache_write_tokens,
        span.reasoning_tokens,
        span.cost_usd,
        span.co2e_g_low,
        span.co2e_g_mid,
        span.co2e_g_high,
        span.embodied_g,
        span.energy_wh,
        span.size_kind,
        span.location_confidence,
        span.notes,
        span.input,
        span.output,
        span.attrs,
        span.chat_id,
      );
  }

  listTraces(limit = 100): Array<{
    trace_id: string;
    service: string;
    root_name: string;
    start_ns: number;
    end_ns: number;
    duration_ms: number;
    span_count: number;
    input_tokens: number;
    output_tokens: number;
    cost_usd: number;
    co2e_g_low: number;
    co2e_g_mid: number;
    co2e_g_high: number;
    has_error: number;
    has_blocked: number;
    models: string;
    chat_id: string | null;
  }> {
    return this.db
      .query(`
        SELECT
          trace_id,
          MIN(service) AS service,
          COALESCE(
            (SELECT s2.name FROM spans s2 WHERE s2.trace_id = spans.trace_id AND (s2.parent_id IS NULL OR s2.parent_id = '') ORDER BY s2.start_ns ASC LIMIT 1),
            MIN(name)
          ) AS root_name,
          MIN(start_ns) AS start_ns,
          MAX(end_ns) AS end_ns,
          ROUND((MAX(end_ns) - MIN(start_ns)) / 1000000.0, 2) AS duration_ms,
          COUNT(*) AS span_count,
          COALESCE(SUM(input_tokens), 0) AS input_tokens,
          COALESCE(SUM(output_tokens), 0) AS output_tokens,
          COALESCE(SUM(cost_usd), 0) AS cost_usd,
          COALESCE(SUM(co2e_g_low), 0) AS co2e_g_low,
          COALESCE(SUM(co2e_g_mid), 0) AS co2e_g_mid,
          COALESCE(SUM(co2e_g_high), 0) AS co2e_g_high,
          MAX(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS has_error,
          MAX(CASE WHEN kind = 'security' OR status = 'blocked' THEN 1 ELSE 0 END) AS has_blocked,
          GROUP_CONCAT(DISTINCT model) AS models,
          MAX(chat_id) AS chat_id
        FROM spans
        GROUP BY trace_id
        ORDER BY MIN(start_ns) DESC
        LIMIT ?
      `)
      .all(boundedLimit(limit, 500)) as Array<{
      trace_id: string;
      service: string;
      root_name: string;
      start_ns: number;
      end_ns: number;
      duration_ms: number;
      span_count: number;
      input_tokens: number;
      output_tokens: number;
      cost_usd: number;
      co2e_g_low: number;
      co2e_g_mid: number;
      co2e_g_high: number;
      has_error: number;
      has_blocked: number;
      models: string;
      chat_id: string | null;
    }>;
  }

  getTraceSpans(traceId: string): SpanRow[] {
    return this.db
      .query("SELECT * FROM spans WHERE trace_id = ? ORDER BY start_ns ASC")
      .all(traceId) as SpanRow[];
  }

  // ---- Refinements ----

  createRefinement(r: Omit<RefinementRow, "id">): RefinementRow {
    const info = this.db
      .query(`
        INSERT INTO refinements (
          created, trace_id, workspace_dir, target, kind, summary, rationale,
          before, after, status, baseline_tokens, baseline_co2e_mid, after_trace_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `)
      .run(
        r.created,
        r.trace_id,
        r.workspace_dir,
        r.target,
        r.kind,
        r.summary,
        r.rationale,
        r.before,
        r.after,
        r.status,
        r.baseline_tokens,
        r.baseline_co2e_mid,
        r.after_trace_id,
      );
    return { ...r, id: Number(info.lastInsertRowid) };
  }

  getRefinement(id: number): RefinementRow | null {
    return (this.db.query("SELECT * FROM refinements WHERE id = ?").get(id) as RefinementRow | null) ?? null;
  }

  listRefinements(limit = 50): RefinementRow[] {
    return this.db
      .query("SELECT * FROM refinements ORDER BY id DESC LIMIT ?")
      .all(boundedLimit(limit, 500)) as RefinementRow[];
  }

  updateRefinementStatus(id: number, status: RefinementRow["status"], afterTraceId?: string | null): void {
    if (afterTraceId !== undefined) {
      this.db
        .query("UPDATE refinements SET status = ?, after_trace_id = ? WHERE id = ?")
        .run(status, afterTraceId, id);
    } else {
      this.db.query("UPDATE refinements SET status = ? WHERE id = ?").run(status, id);
    }
  }
}
