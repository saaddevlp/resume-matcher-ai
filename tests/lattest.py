import json
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8000/api/v1/match"
WARMUP_REQUESTS = 10
MEASURED_REQUESTS = 100

payload = {
    "candidate_resume": (
        "Software engineer experienced in Python, SQL, Docker, "
        "FastAPI, Git, and building REST APIs."
    ),
    "candidate_years_exp": 3,
    "job_title": "Backend Software Engineer",
    "required_skills": ["Python", "SQL", "Docker"],
    "preferred_skills": ["FastAPI", "Git"],
}

body = json.dumps(payload).encode("utf-8")
request = urllib.request.Request(
    URL,
    data=body,
    headers={"Content-Type": "application/json"},
    method="POST",
)


def send_request():
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
            elapsed_ms = (time.perf_counter() - start) * 1000
            return elapsed_ms, result
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"API returned HTTP {error.code}: {details}"
        ) from error
    except Exception as error:
        raise RuntimeError(f"Request failed: {error}") from error


def percentile(values, p):
    ordered = sorted(values)
    # Nearest-rank percentile
    index = max(0, int((p / 100) * len(ordered) + 0.999999) - 1)
    return ordered[min(index, len(ordered) - 1)]


print(f"Warming up with {WARMUP_REQUESTS} requests...")
for _ in range(WARMUP_REQUESTS):
    send_request()

print(f"Measuring {MEASURED_REQUESTS} requests...")
latencies = []
for i in range(MEASURED_REQUESTS):
    elapsed_ms, result = send_request()
    latencies.append(elapsed_ms)

    if not isinstance(result, dict) or "score" not in result:
        raise RuntimeError(f"Unexpected API response: {result}")

print("\n=== LOCAL API LATENCY RESULTS ===")
print(f"Successful measured requests: {len(latencies)}")
print(f"p50: {percentile(latencies, 50):.2f} ms")
print(f"p95: {percentile(latencies, 95):.2f} ms")
print(f"p99: {percentile(latencies, 99):.2f} ms")
print(f"Minimum: {min(latencies):.2f} ms")
print(f"Maximum: {max(latencies):.2f} ms")
print(f"Mean: {sum(latencies) / len(latencies):.2f} ms")
print("\nBenchmark complete.")