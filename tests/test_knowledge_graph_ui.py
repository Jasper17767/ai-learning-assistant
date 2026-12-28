import hashlib
from fastapi.testclient import TestClient
from app import main


def test_graph_assets_are_served_and_versioned():
    client = TestClient(main.app)
    response = client.get('/')
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-cache'
    for filename in ('knowledge-graph.js', 'knowledge-graph.css'):
        asset = client.get('/assets/' + filename)
        assert asset.status_code == 200
        version = hashlib.sha256(asset.content).hexdigest()[:16]
        assert '/assets/' + filename + '?v=' + version in response.text
    assert '<knowledge-graph ' in response.text
    assert ':focus-concept="learningConcept"' in response.text
