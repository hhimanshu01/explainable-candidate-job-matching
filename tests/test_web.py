import json
import threading
import urllib.request
from pathlib import Path

from talent_matcher.api import match_payload
from talent_matcher.data_gen import generate_population
from talent_matcher.embedder import LSAEmbedder
from talent_matcher.retrieval import Candidate, HybridIndex
from talent_matcher.web import make_server

JOB = "Search Engineer\nRequired: python, embeddings, ranking\nMinimum years: 2\n"


def _index(n=300, seed=3):
    pop = generate_population(n, seed)
    cands = [Candidate.from_text(p.id, p.name, p.text, p.group) for p in pop]
    return HybridIndex(cands, LSAEmbedder(seed=0))


def test_match_payload_is_json_serialisable_and_ranked():
    payload = match_payload(_index(), JOB, top_k=5)
    json.dumps(payload)
    scores = [m["score"] for m in payload["matches"]]
    assert len(scores) == 5 and scores == sorted(scores, reverse=True)
    assert payload["job"]["required"] == ["embeddings", "python", "ranking"]


def test_empty_job_is_rejected():
    try:
        match_payload(_index(), "   ")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_http_endpoints_end_to_end(tmp_path: Path):
    path = tmp_path / "candidates.jsonl"
    rows = [p.to_record() for p in generate_population(200, 5)]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    server = make_server(path, "127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(base + "/").read().decode()
        assert "Explainable Candidate-Job Matching" in html

        health = json.loads(urllib.request.urlopen(base + "/api/health").read())
        assert health["candidates"] == 200

        req = urllib.request.Request(base + "/api/match", method="POST",
                                     data=json.dumps({"job": JOB, "top_k": 3}).encode(),
                                     headers={"Content-Type": "application/json"})
        body = json.loads(urllib.request.urlopen(req).read())
        assert len(body["matches"]) == 3

        bad = urllib.request.Request(base + "/api/match", method="POST",
                                     data=json.dumps({"job": " "}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad)
            raise AssertionError("expected HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        server.shutdown()
        server.server_close()
