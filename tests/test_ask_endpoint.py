def test_ask_happy_path(client):
    response = client.post(
        "/ask",
        json={
            "query": "how many days of leave do interns get",
            "user_clearance": "public",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert "CANNED" in body["answer"]
    assert "intern_leave__public.md" in body["sources"]


def test_ask_blocks_cross_clearance(client):
    response = client.post(
        "/ask",
        json={
            "query": "executive compensation IDR equity",
            "user_clearance": "public",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is False
    assert body["answer"] == "Data not found in authorized policy documents."
    assert body["sources"] == []


def test_ask_invalid_clearance(client):
    response = client.post(
        "/ask",
        json={"query": "anything", "user_clearance": "hacker"},
    )
    assert response.status_code == 422


def test_ask_empty_query(client):
    response = client.post(
        "/ask",
        json={"query": "", "user_clearance": "public"},
    )
    assert response.status_code == 422


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["indexed_files"] >= 1
