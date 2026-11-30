"""Per-request latency records. Never log prompts, replies, URLs or credentials."""
from contextvars import ContextVar
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
import json
from pathlib import Path
import threading
import time
import uuid
import warnings

_current = ContextVar('reply_timing', default=None)
_purpose = ContextVar('generation_purpose', default='dialogue')
_write_lock = threading.Lock()
MAX_LOG_BYTES = 5_000_000


def append_record(path, record):
    path = Path(path)
    with _write_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size >= MAX_LOG_BYTES:
            previous = path.with_name(path.name + '.1')
            if previous.exists():
                previous.replace(path.with_name(path.name + '.2'))
            path.replace(previous)
        with path.open('a', encoding='utf-8', newline='\n') as file:
            file.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')


@contextmanager
def capture(path, route):
    if _current.get() is not None:
        yield _current.get()
        return
    record = {'schema': 1, 'id': uuid.uuid4().hex,
              'started_at': datetime.now(timezone.utc).isoformat(), 'route': route,
              'status': 'ok', 'events': [], 'validation_failures': []}
    token = _current.set(record)
    start = time.perf_counter()
    try:
        yield record
    except Exception as exc:
        record['status'] = 'error'
        record['error_type'] = type(exc).__name__  # Never include exception text.
        raise
    finally:
        elapsed = time.perf_counter() - start
        _current.reset(token)
        for kind in ('generation', 'network'):
            events = [e for e in record['events'] if e['kind'] == kind]
            record[kind + '_count'] = len(events)
            record[kind + '_seconds'] = round(sum(e['seconds'] for e in events), 6)
        record['total_seconds'] = round(elapsed, 6)
        record['repair_count'] = sum(e.get('purpose') == 'repair' for e in record['events'] if e['kind'] == 'generation')
        record['other_seconds'] = round(max(0, elapsed - record['generation_seconds'] - record['network_seconds']), 6)
        record['slowest_component'] = max(('generation', 'network', 'other'), key=lambda k: record[k + '_seconds'])
        record['generation_measurement'] = 'local_model_http_roundtrip_including_queue'
        try:
            append_record(path, record)
        except OSError:
            # Observability must not replace a completed operation with failure.
            try:
                warnings.warn('Reply timing log unavailable', RuntimeWarning, stacklevel=2)
            except Warning:
                pass


def trace_chat(function):
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        with capture(self.store.path.parent / 'reply-timings.jsonl', 'chat') as record:
            result = function(self, *args, **kwargs)
            source = result.get('source', 'unknown')
            record['source'] = source if source in ('qwen', 'local', 'local_model', 'demo', 'weather', 'web_search') else 'unknown'
            result['timing_id'] = record['id']
            return result
    return wrapped


def trace_action(function):
    @wraps(function)
    def wrapped(self, route, *args, **kwargs):
        if route != '/api/weather':
            return function(self, route, *args, **kwargs)
        with capture(self.server.pet.store.path.parent / 'reply-timings.jsonl', 'weather') as record:
            result = function(self, route, *args, **kwargs)
            result['timing_id'] = record['id']
            return result
    return wrapped


def timed(kind, purpose=None):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            record = _current.get()
            if record is None:
                return function(*args, **kwargs)
            event = {'kind': kind, 'purpose': purpose or _purpose.get(), 'status': 'ok'}
            start = time.perf_counter()
            try:
                result = function(*args, **kwargs)
                if kind == 'generation':
                    answer, finish = result
                    event['status'] = 'ok' if isinstance(answer, str) and answer else 'unavailable'
                    event['finish'] = finish if finish in ('stop', 'length') else 'unknown'
                    event['output_characters'] = len(answer) if isinstance(answer, str) else 0
                return result
            except Exception as exc:
                event['status'] = 'error'
                event['error_type'] = type(exc).__name__
                raise
            finally:
                event['seconds'] = round(time.perf_counter() - start, 6)
                record['events'].append(event)
        return wrapped
    return decorate


def generate_for(purpose, generate, messages):
    token = _purpose.set(purpose)
    try:
        return generate(messages)
    finally:
        _purpose.reset(token)


def current_purpose():
    """The generation purpose of the running call, for output sizing."""
    return _purpose.get()


def retry_reason(reason, attempt):
    if (record := _current.get()) is not None:
        record['validation_failures'].append({'reason': reason, 'attempt': attempt + 1})
