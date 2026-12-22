"""What a server with many users and customers relies on: who, where, and nothing crossing over."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from hpu import HPU, ConflictError, Order, SQLiteStorage, StoreError, ingest, ingest_text
from hpu.cli import main
from hpu.heuristics import LLMClient, LLMError
from hpu.rules import data_file
from hpu.storage import Batch, Snapshot
from hpu.storage_check import check

MEMO = data_file("strategy_memo.md")


class Memory:
    """The smallest correct backend, to show the interface needs nothing from SQLite."""

    def __init__(self):
        self.saved, self.lock = None, threading.Lock()

    def read(self):
        return self.saved and Snapshot(list(self.saved.chunks), list(self.saved.log), dict(self.saved.kv))

    def write(self, b: Batch):
        with self.lock:
            old = self.saved or Snapshot([], [], {})
            if b.new and self.saved:
                raise StoreError("exists")
            if len(old.log) != b.expected_head:
                raise ConflictError("moved on", b.expected_head, len(old.log), [json.loads(e) for e in old.log[b.expected_head:]])
            if [seq for seq, _ in b.log] != list(range(len(old.log) + 1, len(old.log) + len(b.log) + 1)):
                raise StoreError("bad sequence")
            chunks = {c[0]: c for c in old.chunks} | {k: v and (k, *v) for k, v in b.chunks.items()}
            self.saved = Snapshot(sorted(c for c in chunks.values() if c), old.log + [e for _, e in b.log], old.kv | b.kv)


def test_backends_pass_the_storage_check(tmp_path):
    names = iter(range(9))
    check(lambda: SQLiteStorage(tmp_path / f"{next(names)}.db"))
    check(Memory)


def test_the_storage_check_catches_a_careless_backend():
    class LastWriterWins(Memory):
        def write(self, b):
            b.expected_head = len(self.saved.log) if self.saved else 0
            b.log = [(b.expected_head + k, e) for k, (_, e) in enumerate(b.log, 1)]
            super().write(b)
    with pytest.raises(AssertionError, match="stale writer"):
        check(LastWriterWins)


def test_every_kind_of_change_names_its_actor(hpu):
    hpu.actor = "ann"
    first = hpu.edit_objective("O1", priority=2).change_id
    hpu.actor = "bob"
    hpu.rollback(first)
    hpu.load_heuristics({"id": "A-OVERDUE", "enabled": False})
    assert [e["actor"] for e in hpu.history()] == ["ann", "bob", "bob"]


def test_plans_saved_before_actors_still_load(hpu, tmp_path, capsys):
    hpu.edit_objective("O1", priority=2)
    del hpu.store.log[0]["actor"]
    hpu.save(tmp_path / "p.db")
    assert main(["history", "--db", str(tmp_path / "p.db")]) == 0 and "CH0001" in capsys.readouterr().out


def test_expect_reports_what_happened_since(hpu):
    seen = hpu.head
    hpu.expect(seen)
    hpu.edit_objective("O1", priority=2)
    with pytest.raises(ConflictError) as err:
        hpu.expect(seen)
    assert [e["id"] for e in err.value.since] == ["CH0001"]


def test_text_from_outside_never_opens_a_file(tmp_path):
    (tmp_path / "secret.md").write_text(MEMO.read_text())
    assert ingest(str(tmp_path / "secret.md")).report.sentences > 100  # a path, as the command line needs
    with pytest.raises(ValueError, match="no objective found"):
        ingest_text(str(tmp_path / "secret.md"))
    assert ingest_text(MEMO.read_text()).document == ingest(MEMO).document


def test_dismissing_uses_the_stored_result(tmp_path):
    result = ingest(MEMO)
    done = result.dismiss([29], "ann", "an anecdote")
    assert [d.sentence for d in result.report.review] == [29, 87] and [d.sentence for d in done.report.review] == [87]
    d = done.report.decisions[0]
    assert (d["sentence"], d["actor"], d["note"]) == (29, "ann", "an anecdote") and "October" in d["was"][0]
    with pytest.raises(ValueError, match="cannot dismiss"):
        done.dismiss([29])
    done.hpu().save(tmp_path / "p.db")

    hpu = HPU.load(tmp_path / "p.db", actor="bob")
    entry = hpu.dismiss([87], "a guess")
    hpu.save()
    again = HPU.load(tmp_path / "p.db")
    assert not again.unresolved and again.ingestion["retained"] and again.history()[-1] == entry and entry["actor"] == "bob"
    rec = again.ingestion
    assert len(rec["discards"]) + len(rec["review"]) + rec["compiled"] == rec["sentences"]
    assert rec["by_category"]["low_value"] == sum(d["category"] == "low_value" for d in rec["discards"])
    with pytest.raises(StoreError, match="changed no part"):
        again.rollback(entry["id"])


def test_two_people_dismissing_at_once_conflict(tmp_path):
    ingest(MEMO).hpu().save(tmp_path / "p.db")
    a, b = HPU.load(tmp_path / "p.db"), HPU.load(tmp_path / "p.db")
    a.dismiss([29])
    a.save()
    b.dismiss([87])
    with pytest.raises(ConflictError):
        b.save()


def test_a_missing_figure_can_be_settled():
    text = MEMO.read_text().replace("must not exceed $1.2M", "must not exceed $1.2M, or $7,777 a day", 1)
    r = ingest_text(text).report
    assert r.missing and r.missing_from == [22]
    done = ingest_text(text).dismiss(set(r.missing_from) | {d.sentence for d in r.review}, "ann").report
    assert done.retained and not done.missing_from and any(w.startswith("missing") for d in done.decisions for w in d["was"])
    assert len(done.discards) + done.compiled == done.sentences  # the sentence itself was compiled, so it is no discard


def test_a_model_client_uses_only_what_it_is_given(monkeypatch):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(500)
            self.end_headers()

        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for k, v in {"API_KEY": "ours", "MODEL": "ours", "BASE_URL": "http://ours.invalid"}.items():
        monkeypatch.setenv(f"HPU_LLM_{k}", v)
        monkeypatch.setenv(f"HPU_SMALL_LLM_{k}", v)
    with pytest.raises(LLMError):
        LLMClient(f"http://127.0.0.1:{server.server_port}/v1", "theirs").complete("s", "u")
    server.shutdown()
    assert seen == [None]
    for missing in (("", "m"), ("http://x", "")):
        with pytest.raises(LLMError, match="needs a base URL"):
            LLMClient(*missing)


def test_the_router_never_reads_the_environment(hpu, monkeypatch):
    monkeypatch.setenv("HPU_LLM_MODEL", "ours")
    monkeypatch.setenv("HPU_LLM_BASE_URL", "http://127.0.0.1:9")
    hpu.edit_objective("O3", target_value="4.4M", deadline="2027-08-31")
    assert "no model is configured" in hpu.repair(order="L5").telemetry["unresolved"]

    class Mine:
        def complete(self, system, user):
            raise LLMError("asked mine")
    hpu.clients = {Order.L5_LLM: Mine()}
    assert "asked mine" in hpu.repair(order="L5").telemetry["unresolved"]


def test_the_command_line_names_actors_and_settles_sentences(tmp_path, capsys, monkeypatch):
    db = ["--db", str(tmp_path / "p.db")]
    main(["ingest", str(MEMO), "--accept-loss", "--save", *db])
    assert main(["dismiss", "29,87", "--note", "chatter", "--actor", "ann", *db]) == 0 and "nothing is left open" in capsys.readouterr().out
    main(["history", *db])
    got = capsys.readouterr()
    assert "by ann" in got.out and "chatter" in got.out
    main(["status", *db])
    assert "WARNING" not in capsys.readouterr().err
    monkeypatch.setenv("HPU_LLM_MODEL", "m")
    monkeypatch.setenv("HPU_LLM_TIMEOUT", "soon")
    assert main(["status", *db]) == 0  # bad model settings only matter to commands that may call a model
    assert main(["status", "--max-order", "L5", *db]) == 2 and "bad HPU_LLM settings" in capsys.readouterr().err
