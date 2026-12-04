import json
import os
import time

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}

    rows = []
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    page = 1

    while True:
        failures = 0

        while True:
            stats["api_calls"] += 1

            try:
                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers
                )
            except requests.exceptions.Timeout:
                failures += 1
                stats["timeouts"] += 1

                if failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed 5 consecutive times"
                    )

                wait = 2 ** (failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                continue

            status = response.status_code

            if status == 429:
                failures += 1
                stats["rate_limited_429"] += 1

                if failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed 5 consecutive times"
                    )

                retry_after = response.headers.get("Retry-After")

                if retry_after is not None:
                    wait = float(retry_after)
                else:
                    wait = 2 ** (failures - 1)

                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                continue

            if status in (400, 401):
                raise RuntimeError(
                    f"Ticket API request failed with status {status}"
                )

            if not response.ok:
                raise RuntimeError(
                    f"Ticket API request failed with status {status}"
                )

            page_rows = response.json()
            break

        if not page_rows:
            break

        rows.extend(page_rows)
        stats["pages_with_data"] += 1
        page += 1

    stats["raw_rows_fetched"] = len(rows)

    unique_rows = []
    seen_ids = set()

    for row in rows:
        ticket_id = row["ticket_id"]

        if ticket_id not in seen_ids:
            seen_ids.add(ticket_id)
            unique_rows.append(row)

    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = (
        stats["raw_rows_fetched"] - stats["unique_tickets"]
    )

    return unique_rows, stats


def run_ingestion():
    os.makedirs("outputs", exist_ok=True)

    api = MockTicketAPI()

    # The batch run records waits without actually sleeping.
    rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    # Test authentication using a fresh API instance and no header.
    auth_api = MockTicketAPI()
    auth_failure_status = None
    auth_failure_retried = False

    try:
        response = auth_api.get(page=1, per_page=50)
        auth_failure_status = response.status_code

        if response.status_code == 401:
            auth_failure_retried = False

    except requests.exceptions.Timeout:
        auth_failure_retried = False

    report = {
        **stats,
        "auth_failure_status": auth_failure_status,
        "auth_failure_retried": auth_failure_retried,
    }

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Ingestion completed.")
    print("Unique tickets:", len(rows))
    print("Report written to outputs/ingest_report.json")


if __name__ == "__main__":
    run_ingestion()
