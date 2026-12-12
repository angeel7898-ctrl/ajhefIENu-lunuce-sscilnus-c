"""Durable, single-consumer FIFO for Telegram game posts (standard library only)."""
import json
import sqlite3
import time
from pathlib import Path


class JobQueue:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('''CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, source_key TEXT UNIQUE NOT NULL,
            chat_id INTEGER NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
            ready_at REAL NOT NULL, payload TEXT NOT NULL,
            sent TEXT NOT NULL DEFAULT '[]', error TEXT NOT NULL DEFAULT '')''')
        self.db.execute("CREATE INDEX IF NOT EXISTS jobs_state_id ON jobs(state, id)")
        self.db.execute("CREATE INDEX IF NOT EXISTS jobs_chat_state ON jobs(chat_id, state)")
        self.db.execute("""CREATE TABLE IF NOT EXISTS game_inputs (
            chat_id INTEGER NOT NULL, sender INTEGER NOT NULL, message_id INTEGER NOT NULL,
            job_id INTEGER NOT NULL, created REAL NOT NULL,
            PRIMARY KEY(chat_id, sender, message_id))""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS game_files (
            chat_id INTEGER NOT NULL, message_id INTEGER NOT NULL, job_id INTEGER NOT NULL,
            file_id TEXT NOT NULL, delivered INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(chat_id, message_id))""")
        self.db.execute("CREATE INDEX IF NOT EXISTS game_files_pending ON game_files(job_id, delivered, message_id)")
        self.db.commit()

    def close(self):
        self.db.close()

    def recover(self):
        with self.db:
            self.db.execute("UPDATE jobs SET state='pending' WHERE state='running'")

    def enqueue(self, source_key, chat_id, message_id, photo_id, caption='', delay=0):
        """Reserve the FIFO position on the album's FIRST photo, not its last."""
        now = time.time()
        with self.db:
            row = self.db.execute('SELECT * FROM jobs WHERE source_key=?', (source_key,)).fetchone()
            payload = json.loads(row['payload']) if row else {'items': []}
            if row and any(item['message_id'] == message_id for item in payload['items']):
                return row['id'], False
            if row and row['state'] != 'pending':
                # A very late album update must not silently disappear. It gets
                # a separate queued job rather than changing an active draft.
                return self.enqueue(f'{source_key}:late:{message_id}', chat_id,
                                    message_id, photo_id, caption, delay)
            payload['items'].append({'message_id': message_id, 'photo_id': photo_id, 'caption': caption})
            payload['items'].sort(key=lambda item: item['message_id'])
            if row:
                self.db.execute('UPDATE jobs SET payload=?, ready_at=? WHERE id=?',
                                (json.dumps(payload, ensure_ascii=False), now + delay, row['id']))
                return row['id'], False
            cursor = self.db.execute('INSERT INTO jobs(source_key,chat_id,ready_at,payload) VALUES(?,?,?,?)',
                                     (source_key, chat_id, now + delay, json.dumps(payload, ensure_ascii=False)))
            return cursor.lastrowid, True

    def enqueue_draft(self, source_key, chat_id, draft, search_round=0):
        payload = {'items': [], 'input_draft': draft, 'search_round': search_round}
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO jobs(source_key,chat_id,ready_at,payload) VALUES(?,?,?,?)',
                            (source_key, chat_id, time.time(), json.dumps(payload, ensure_ascii=False)))
            return self.db.execute('SELECT id FROM jobs WHERE source_key=?', (source_key,)).fetchone()['id']

    def register_game(self, chat_id, sender, message_id, job_id):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO game_inputs VALUES (?,?,?,?,?)",
                            (chat_id, sender, message_id, job_id, time.time()))

    def attach_file(self, chat_id, sender, message_id, file_id, *, adjacent_only=False):
        """Bind to the nearest preceding input, even if another game is running."""
        with self.db:
            existing = self.db.execute(
                "SELECT job_id FROM game_files WHERE chat_id=? AND message_id=?",
                (chat_id, message_id)).fetchone()
            if existing:
                return existing['job_id']
            row = self.db.execute("""SELECT i.job_id, i.message_id, i.created, j.state FROM game_inputs i
                JOIN jobs j ON j.id=i.job_id AND j.chat_id=i.chat_id
                WHERE i.chat_id=? AND i.sender=? AND i.message_id<?
                ORDER BY i.message_id DESC LIMIT 1""", (chat_id, sender, message_id)).fetchone()
            if not row or (adjacent_only and row['message_id'] != message_id - 1):
                return None
            job_id = row['job_id']
            # A file may arrive just after a fast post finished. Never rerender it.
            if row['state'] == 'done':
                if time.time() - row['created'] > 600:
                    return None
                self.db.execute("UPDATE jobs SET state='pending',ready_at=0 WHERE id=?", (job_id,))
            self.db.execute("INSERT INTO game_files(chat_id,message_id,job_id,file_id) VALUES(?,?,?,?)",
                            (chat_id, message_id, job_id, file_id))
            return job_id

    def next_file(self, job_id):
        return self.db.execute("""SELECT message_id,file_id FROM game_files
            WHERE job_id=? AND delivered=0 ORDER BY message_id LIMIT 1""", (job_id,)).fetchone()

    def file_sent(self, job_id, message_id):
        with self.db:
            self.db.execute("UPDATE game_files SET delivered=1 WHERE job_id=? AND message_id=?",
                            (job_id, message_id))

    def claim(self):
        with self.db:
            while True:
                row = self.db.execute("SELECT * FROM jobs WHERE state='pending' ORDER BY id LIMIT 1").fetchone()
                if not row or row['ready_at'] > time.time():
                    return None
                try:
                    payload, sent = json.loads(row['payload']), json.loads(row['sent'])
                    if not isinstance(payload, dict) or not isinstance(sent, list):
                        raise ValueError
                except (ValueError, TypeError):
                    # One unreadable record must not block every later album.
                    self.db.execute("UPDATE jobs SET state='failed',error='Invalid queue data' WHERE id=?",
                                    (row['id'],))
                    continue
                self.db.execute("UPDATE jobs SET state='running',error='' WHERE id=?", (row['id'],))
                return dict(row, state='running', payload=payload, sent=sent)

    def wait_for_telegram(self, job_id, delay):
        # Keep the original FIFO position and all confirmed sends across restarts.
        with self.db:
            self.db.execute("""UPDATE jobs SET state='pending',ready_at=?,error='retry_after'
                               WHERE id=? AND state='running'""", (time.time() + delay, job_id))

    def next_job(self):
        return self.db.execute("""SELECT id,chat_id,ready_at,error FROM jobs
                                  WHERE state='pending' ORDER BY id LIMIT 1""").fetchone()

    def checkpoint(self, job_id, draft):
        self.save_part(job_id, 'draft', draft)

    def payload(self, job_id):
        row = self.db.execute('SELECT payload FROM jobs WHERE id=?', (job_id,)).fetchone()
        return json.loads(row['payload']) if row else {}

    def save_part(self, job_id, key, value):
        with self.db:
            payload = self.payload(job_id)
            payload[key] = value
            self.db.execute('UPDATE jobs SET payload=? WHERE id=?',
                            (json.dumps(payload, ensure_ascii=False), job_id))

    def sent_slots(self, job_id):
        row = self.db.execute('SELECT sent FROM jobs WHERE id=?', (job_id,)).fetchone()
        return set(json.loads(row['sent']))

    def mark_sent(self, job_id, slot):
        with self.db:
            sent = self.sent_slots(job_id) | {slot}
            self.db.execute('UPDATE jobs SET sent=? WHERE id=?', (json.dumps(sorted(sent)), job_id))

    def finish(self, job_id, error=''):
        with self.db:
            # A document can arrive between worker completion and this commit.
            if not error and self.next_file(job_id):
                self.db.execute("UPDATE jobs SET state='pending',ready_at=0 WHERE id=?", (job_id,))
                return
            self.db.execute('UPDATE jobs SET state=?,error=? WHERE id=?',
                            ('failed' if error else 'done', error[:500], job_id))

    def release(self, job_id):
        with self.db:
            self.db.execute("UPDATE jobs SET state='pending' WHERE id=? AND state='running'", (job_id,))

    def retry_failed(self, chat_id):
        with self.db:
            result = self.db.execute("UPDATE jobs SET state='pending',error='',ready_at=0 WHERE chat_id=? AND state='failed'", (chat_id,))
            return result.rowcount

    def stats(self, chat_id):
        counts = {row['state']: row['n'] for row in self.db.execute(
            'SELECT state,COUNT(*) n FROM jobs WHERE chat_id=? GROUP BY state', (chat_id,))}
        active = self.db.execute("SELECT id FROM jobs WHERE chat_id=? AND state='running' ORDER BY id LIMIT 1", (chat_id,)).fetchone()
        return counts, active['id'] if active else None
