"""Application-owned per-unit media journal, distinct from complete receipts.

Successful entries point at canonical chunks. Pending/failed external operations
are never replayed; only operations without an attempt may be dispatched.
"""
import hashlib
import json
import time
from pathlib import Path

from filemem.agent.observations.identity import ObservationIdentity
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat


class MediaProgress:
    def __init__(self, run, source_id, path, producer, mode, *, query_hash=None, context=None):
        self.run, self.app = run, run.app
        self.source_id, self.path = source_id, Path(path)
        self.producer, self.mode = producer, mode
        self.query_hash, self.context = query_hash, context
        if not self.path.is_absolute():
            self.path = Path(self.app._source(source_id)['root']) / self.path
        if not self.run.filesystem.allowed(self.path, self.app._source(source_id)):
            raise FileMemError('Media source is not permitted.', 'permission_denied', 1)
        self.fingerprint = run.observation_identity.run_fingerprint(producer, mode)
        self.signature = identity(safe_stat(self.path))
        self.version = self.app._content_hash(self.path)
        if identity(safe_stat(self.path)) != self.signature:
            raise FileMemError('Media source changed during setup.', 'stale_evidence', 1)

    def check(self):
        # The initial digest plus no-follow inode/size/mtime/ctime identity
        # avoids rehashing a long file once per cached unit. Normal send/final
        # publication checks still validate the run's complete lineage.
        with self.app.lock:
            self.run.check_control()
            source = self.app._source(self.source_id)
            if not self.run.filesystem.allowed(self.path, source):
                raise FileMemError('Media source is no longer permitted.', 'permission_denied', 1)
            if identity(safe_stat(self.path)) != self.signature:
                raise FileMemError('Media source changed during processing.', 'stale_evidence', 1)

    def _identity(self, selection):
        raw = json.dumps([self.producer, self.fingerprint, self.query_hash, selection], sort_keys=True)
        key = hashlib.sha256(raw.encode()).hexdigest()
        identifier = 'media-progress:' + hashlib.sha256(
            f'{self.source_id}\0{self.path}\0{self.version}\0{self.mode}\0{key}'.encode()).hexdigest()
        return identifier, key

    def _row(self, selection):
        identifier, _ = self._identity(selection)
        with self.app.lock:
            row = self.app.store.db.execute(
                'SELECT status,coverage FROM observation_manifests WHERE id=?', (identifier,)).fetchone()
        return row

    def _write(self, selection, status, payload, *, exclusive=False):
        self.check()
        identifier, key = self._identity(selection)
        encoded = json.dumps(payload, sort_keys=True)
        if len(encoded.encode()) > 1024 * 1024:
            raise FileMemError('Media progress record exceeded its bound.', 'media_progress_limit', 1)
        with self.app.lock, self.app.store.db:
            self.check()
            cursor = self.app.store.db.execute(
                ('INSERT OR IGNORE' if exclusive else 'INSERT OR REPLACE') +
                ' INTO observation_manifests '
                '(id,source_id,path,source_version,representation,query_hash,status,coverage,warnings,created_at) '
                'VALUES(?,?,?,?,?,?,?,?,?,?)',
                (identifier, self.source_id, str(self.path), self.version,
                 'progress:' + self.mode, key, status, encoded, '[]', time.time()))
        return cursor.rowcount == 1

    def lookup(self, selection):
        self.check()
        row = self._row(selection)
        if row is None:
            return None
        if row['status'] == 'pending':
            adopted = self._adopt(selection, json.loads(row['coverage'] or '{}'))
            if adopted is not None:
                return adopted
        if row['status'] != 'ok':
            return {'status': 'error', 'error': {'code': 'media_unit_replay_blocked',
                    'type': 'UnknownOrFailedMediaUnit',
                    'message': 'A prior failed or interrupted media operation was not replayed.'}}
        payload = json.loads(row['coverage'])
        unit = dict(payload['unit'])
        with self.app.lock:
            chunk = self.app.store.db.execute(
                'SELECT c.text,c.locator,d.version,d.source_id,d.path FROM chunks c '
                'JOIN documents d ON d.id=c.document_id WHERE c.id=?', (payload['evidence_id'],)).fetchone()
        if (chunk is None or chunk['version'] != self.version or chunk['source_id'] != self.source_id
                or chunk['path'] != str(self.path)
                or payload.get('selection') != selection
                or payload.get('fingerprint') != self.fingerprint
                or payload.get('query_hash') != self.query_hash
                or chunk['locator'] != f"time:{unit['start']:.3f}-{unit['end']:.3f}s"
                or hashlib.sha256(chunk['text'].encode()).hexdigest() != payload['text_sha256']):
            raise FileMemError('Media progress has missing or stale canonical evidence.', 'stale_evidence', 1)
        unit.update(text=chunk['text'], status='ok', reused=True,
                    evidence_id=payload['evidence_id'], text_sha256=payload['text_sha256'])
        return unit

    def _expected(self, selection, unit_selection=None):
        """Predict the canonical unit identity before any external dispatch."""
        located = dict(unit_selection or selection)
        locator = f"time:{located['start']:.3f}-{located['end']:.3f}s"
        context = (self.context or self.mode) + ':processing:' + self.fingerprint
        if self.query_hash is not None:
            context += ':query:' + self.query_hash
        return located, ObservationIdentity.evidence_id(
            self.source_id, self.path, self.version, self.producer, context,
            self.fingerprint, locator)

    def _adopt(self, selection, intent):
        """Recover a unit committed before its receipt; never re-dispatch.

        Only a pending intent that predicted this exact identity is eligible,
        and only when the canonical unit exists for the current bytes with the
        same producer and locus. Anything else stays blocked as unknown.
        """
        if not isinstance(intent, dict) or not isinstance(intent.get('unit'), dict):
            return None
        try:
            located, expected = self._expected(selection, intent['unit'])
        except (KeyError, TypeError, ValueError):
            return None
        if (intent.get('evidence_id') != expected or intent.get('selection') != selection
                or intent.get('fingerprint') != self.fingerprint
                or intent.get('query_hash') != self.query_hash):
            return None
        with self.app.lock:
            chunk = self.app.store.db.execute(
                'SELECT c.text,c.locator,d.version,d.source_id,d.path,u.extractor FROM chunks c '
                'JOIN documents d ON d.id=c.document_id JOIN evidence_units u ON u.id=c.id '
                'WHERE c.id=?', (expected,)).fetchone()
        if (chunk is None or chunk['version'] != self.version or chunk['source_id'] != self.source_id
                or chunk['path'] != str(self.path) or chunk['extractor'] != self.producer
                or chunk['locator'] != f"time:{located['start']:.3f}-{located['end']:.3f}s"
                or not chunk['text']):
            return None
        text_sha256 = hashlib.sha256(chunk['text'].encode()).hexdigest()
        self._write(selection, 'ok', {'unit': located, 'evidence_id': expected,
                    'fingerprint': self.fingerprint, 'query_hash': self.query_hash,
                    'selection': selection, 'text_sha256': text_sha256, 'adopted': True})
        unit = dict(located)
        unit.update(text=chunk['text'], status='ok', reused=True, adopted=True,
                    evidence_id=expected, text_sha256=text_sha256)
        return unit

    def execute(self, selection, function, *, unit_selection=None):
        previous = self.lookup(selection)
        if previous is not None:
            if previous['status'] != 'ok':
                raise FileMemError(previous['error']['message'], 'media_unit_replay_blocked', 1)
            return {k: previous[k] for k in ('text', 'reused')}
        located, expected = self._expected(selection, unit_selection)
        intent = {'unit': located, 'evidence_id': expected, 'selection': selection,
                  'fingerprint': self.fingerprint, 'query_hash': self.query_hash}
        if not self._write(selection, 'pending', intent, exclusive=True):
            raise FileMemError('Media operation is already attempted.', 'media_unit_replay_blocked', 1)
        try:
            result = function()
            self.check()
            text = result.get('text')
            if not isinstance(text, str) or not text or len(text) > 200000 or result.get('partial'):
                raise FileMemError('Media unit was empty or incomplete.', 'media_unit_incomplete', 1)
            located = dict(unit_selection or selection)
            start, end = located['start'], located['end']
            locator = f'time:{start:.3f}-{end:.3f}s'
            child_context = self.context or self.mode
            child_context += ':processing:' + self.fingerprint
            with self.app.lock:
                registered = self.run.observation_store.register(
                    self.source_id, self.path, {'locator': locator, 'observation': text,
                        'start': start, 'end': end}, self.producer, child_context,
                    processing_fingerprint=self.fingerprint, query_hash_override=self.query_hash,
                    representation_override=self.mode)
            evidence_id = registered['evidence'][0]['evidence_id']
            if evidence_id != expected:
                raise FileMemError('Media unit identity diverged from its intent.', 'stale_evidence', 1)
            # Reuse the canonical chunk, never a second cached copy of its text.
            with self.app.lock:
                canonical = self.app.store.db.execute('SELECT text FROM chunks WHERE id=?', (evidence_id,)).fetchone()
            if canonical is None or canonical['text'] != text:
                raise FileMemError('Media evidence publication failed.', 'stale_evidence', 1)
            self._write(selection, 'ok', {'unit': located, 'evidence_id': evidence_id,
                        'fingerprint': self.fingerprint,
                        'query_hash': self.query_hash,
                        'selection': selection,
                        'text_sha256': hashlib.sha256(canonical['text'].encode()).hexdigest()})
            return result
        except Exception:
            self._write(selection, 'error', {})
            raise

    def load_plan(self):
        self.check()
        row = self._row({'audio_plan': 1})
        return json.loads(row['coverage']) if row is not None and row['status'] == 'plan' else None

    def save_plan(self, coverage):
        self._write({'audio_plan': 1}, 'plan', coverage)

    def covers(self, start, end):
        """A sampled sparse unit permits local refinement, not exhaustive claims."""
        intervals = [(unit['start'], unit['end']) for unit in self.completed_units()]
        covered = start
        for left, right in sorted(intervals):
            if left <= covered:
                covered = max(covered, right)
        return covered >= end and bool(intervals)

    def completed_units(self):
        """Return only canonical units from successful compatible attempts."""
        self.check()
        with self.app.lock:
            rows = self.app.store.db.execute(
                'SELECT coverage FROM observation_manifests WHERE source_id=? AND path=? '
                "AND source_version=? AND representation=? AND status IN ('ok','pending')",
                (self.source_id, str(self.path), self.version, 'progress:' + self.mode)).fetchall()
        units = []
        for row in rows:
            value = json.loads(row['coverage'] or '{}')
            if 'selection' in value and value.get('fingerprint') == self.fingerprint and value.get('query_hash') == self.query_hash:
                cached = self.lookup(value['selection'])
                if cached is not None and cached['status'] == 'ok':
                    units.append(cached)
        return units
