import csv
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from oil_production_forecast.data import COLUMNS


def main():
    timings = []
    with tempfile.TemporaryDirectory() as directory:
        source, output, errors = [
            Path(directory) / name
            for name in ["input.csv", "forecast.csv", "errors.csv"]
        ]
        with source.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            for well in range(10000):
                for month in range(1, 13):
                    writer.writerow(
                        [
                            f"2020-{month:02d}",
                            f"field{well % 100}",
                            well,
                            "Santos",
                            "Sea",
                            well + month,
                            10,
                            1,
                            0,
                        ]
                    )
        for _ in range(5):
            start = time.perf_counter()
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "oil_production_forecast.commands",
                    "infer",
                    source,
                    "2020-12",
                    output,
                    errors,
                ],
                check=True,
            )
            timings.append(time.perf_counter() - start)
            with output.open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 10000 and all(
                row["forecast_month"] == "2021-01" for row in rows
            )
            assert len(errors.read_text().splitlines()) == 1
    median = statistics.median(timings)
    print(
        timings,
        median,
        max(timings),
        10000 / median,
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024,
        "MiB",
    )


if __name__ == "__main__":
    main()
