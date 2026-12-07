"""Zero-dependency HTTP acceptance test for the running MDS5020 Docker container.

Usage:
  python deploy/verify_container.py --base-url http://127.0.0.1:9000 --bench-n 100
"""
import argparse
import json
import time
import urllib.request

VALID_TOPICS = {str(i) for i in range(1, 19)}


def get_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), json.loads(resp.read().decode("utf-8"))


def post_json(url, payload, timeout=10):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        ct = resp.headers.get("Content-Type", "")
        return resp.status, ct, body, (time.perf_counter() - t0) * 1000.0


def assert_sentiment(status, ct, body):
    assert status == 200, f"unexpected status: {status}"
    assert "application/json" in ct.lower(), f"unexpected content-type: {ct}"
    assert set(body.keys()) == {"sentiment", "probability"}, f"unexpected keys: {body}"
    assert type(body["sentiment"]) is int and body["sentiment"] in (-1, 1), f"bad sentiment: {body}"
    assert isinstance(body["probability"], (int, float)) and 0.0 <= float(body["probability"]) <= 1.0, f"bad prob: {body}"


def assert_topic(status, ct, body):
    assert status == 200, f"unexpected status: {status}"
    assert "application/json" in ct.lower(), f"unexpected content-type: {ct}"
    assert set(body.keys()) == {"topic", "probability"}, f"unexpected keys: {body}"
    assert isinstance(body["topic"], str) and body["topic"] in VALID_TOPICS, f"bad topic: {body}"
    assert isinstance(body["probability"], (int, float)) and 0.0 <= float(body["probability"]) <= 1.0, f"bad prob: {body}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:9000")
    ap.add_argument("--bench-n", type=int, default=100)
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    st, ct, body = get_json(f"{base}/health")
    assert st == 200 and body.get("status") == "ok", (st, body)
    print(f"[PASS] GET /health -> {body}")

    sent_cases = [
        ("pos_1", {"news_text": "METALS-Zinc surges 12 pct after Glencore cuts output, fuelling metals rally"}, 1),
        ("pos_2", {"news_text": "Profit surged 50% and revenue hit a record high."}, 1),
        ("neg_1", {"news_text": "The company reported massive losses, bankruptcy risk and falling sales."}, -1),
        ("neg_2", {"news_text": "Shares plunged 30% after severe profit warning and layoffs."}, -1),
        ("empty", {"news_text": ""}, None),
        ("spaces", {"news_text": "   "}, None),
        ("null", {"news_text": None}, None),
    ]
    for name, payload, expected in sent_cases:
        st, ct, body, ms = post_json(f"{base}/predict_sentiment", payload)
        assert_sentiment(st, ct, body)
        if expected is not None:
            assert body["sentiment"] == expected, f"{name}: expected {expected}, got {body}"
        print(f"[PASS] /predict_sentiment [{name:6s}] {ms:5.2f} ms -> {body}")

    topic_cases = [
        ("id11_annual", {"news_text": "华脉科技:华脉科技2022年年度报告"}, "11"),
        ("id13_cand", {"news_text": "奇德新材:独立董事候选人声明-谢泓"}, "13"),
        ("id15_duty", {"news_text": "太极实业:2022年度独立董事述职报告"}, "15"),
        ("id3_charter", {"news_text": "百济神州:百济神州有限公司章程"}, "3"),
        ("id7_dist", {"news_text": "莱宝高科:2022年年度权益分派实施公告"}, "7"),
        ("empty", {"news_text": ""}, None),
        ("null", {"news_text": None}, None),
    ]
    for name, payload, expected in topic_cases:
        st, ct, body, ms = post_json(f"{base}/predict_topic", payload)
        assert_topic(st, ct, body)
        if expected is not None:
            assert body["topic"] == expected, f"{name}: expected {expected}, got {body}"
        print(f"[PASS] /predict_topic     [{name:11s}] {ms:5.2f} ms -> {body}")

    if args.bench_n > 0:
        for name, path, payload in [
            ("sentiment", "/predict_sentiment", sent_cases[0][1]),
            ("topic", "/predict_topic", topic_cases[1][1]),
        ]:
            t0 = time.perf_counter()
            for _ in range(args.bench_n):
                st, ct, body, _ = post_json(f"{base}{path}", payload)
                if name == "sentiment":
                    assert_sentiment(st, ct, body)
                else:
                    assert_topic(st, ct, body)
            dt = time.perf_counter() - t0
            print(f"[BENCH] {name:9s}: {args.bench_n} sequential POSTs in {dt:.3f}s ({dt / args.bench_n * 1000:.2f} ms/req)")

    print("[ALL PASSED]")


if __name__ == "__main__":
    main()
