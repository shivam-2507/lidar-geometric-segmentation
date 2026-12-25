from pathlib import Path
import csv
import re
import statistics

root = Path("benchmarks/jetson/results")
rows = []

def number(pattern, text):
    match = re.search(pattern, text)
    return float(match.group(1)) if match else None

for folder in sorted(root.iterdir()):
    if not folder.is_dir() or not (folder / "COMPLETE").exists():
        continue

    for precision in ("fp32", "fp16"):
        for test in ("compute", "transfers"):
            name = f"{precision}_{test}"

            log = (folder / f"{name}.txt").read_text()
            telemetry = (
                folder / f"{name}_telemetry.log"
            ).read_text()

            metric = (
                "GPU Compute Time"
                if test == "compute"
                else "Latency"
            )

            line = next(
                (s for s in log.splitlines()
                 if re.search(r"\[I\]\s+" + metric + r":", s)),
                ""
            )

            power = [
                float(x) / 1000
                for x in re.findall(
                    r"VDD_IN\s+([\d.]+)mW", telemetry
                )
            ]

            ram = [
                float(x)
                for x in re.findall(
                    r"RAM\s+(\d+)/", telemetry
                )
            ]

            gpu_temp = [
                float(x)
                for x in re.findall(
                    r"GPU@([\d.]+)C", telemetry, re.I
                )
            ]

            cpu_temp = [
                float(x)
                for x in re.findall(
                    r"CPU@([\d.]+)C", telemetry, re.I
                )
            ]

            throughput = number(
                r"Throughput:\s+([\d.]+)", log
            )

            avg_power = (
                statistics.mean(power) if power else None
            )

            rows.append({
                "run": folder.name,
                "precision": precision,
                "test": test,
                "median_ms": number(
                    r"median\s*=\s*([\d.]+)", line
                ),
                "mean_ms": number(
                    r"mean\s*=\s*([\d.]+)", line
                ),
                "p95_ms": number(
                    r"percentile\(95%\)\s*=\s*([\d.]+)", line
                ),
                "p99_ms": number(
                    r"percentile\(99%\)\s*=\s*([\d.]+)", line
                ),
                "throughput_inferences_s": throughput,
                "peak_system_ram_mb": max(ram) if ram else None,
                "avg_input_power_w": (
                    round(avg_power, 3) if avg_power else None
                ),
                "peak_input_power_w": max(power) if power else None,
                "peak_gpu_temp_c": max(gpu_temp) if gpu_temp else None,
                "peak_cpu_temp_c": max(cpu_temp) if cpu_temp else None,
                "estimated_mj_per_inference": (
                    round(1000 * avg_power / throughput, 3)
                    if avg_power and throughput else None
                ),
            })

if not rows:
    raise SystemExit("No completed benchmark runs found.")

with open(root / "summary.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

for row in rows:
    print(
        row["run"],
        row["precision"],
        row["test"],
        "p95:", row["p95_ms"], "ms",
        "throughput:", row["throughput_inferences_s"],
        "power:", row["avg_input_power_w"], "W",
    )

print("\nSaved benchmarks/jetson/results/summary.csv")
