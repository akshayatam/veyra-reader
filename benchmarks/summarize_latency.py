import json
from pathlib import Path
from statistics import mean, median

records = []

for path in sorted(
    Path("reports/phase06/repeated").glob("run_*.json")
):
    data = json.loads(path.read_text())
    records.extend(data["records"])

latencies = sorted(
    record["qa_ms"] for record in records
)

def percentile(values, p):
    index = (len(values) - 1) * p
    low = int(index)
    high = min(low + 1, len(values) - 1)
    fraction = index - low

    return (
        values[low] * (1 - fraction)
        + values[high] * fraction
    )

print(f"Requests: {len(latencies)}")
print(f"Mean: {mean(latencies):.2f} ms")
print(f"Median: {median(latencies):.2f} ms")
print(f"P95: {percentile(latencies, 0.95):.2f} ms")
print(f"Minimum: {min(latencies):.2f} ms")
print(f"Maximum: {max(latencies):.2f} ms")
