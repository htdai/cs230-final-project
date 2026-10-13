"""Build a five-minute Bitcoin outcome dataset from Polymarket's public APIs.

Gamma supplies market identifiers and outcome names; the Data API supplies
final settlement payouts. No API key or existing input dataset is required.

Attributes
----------
START : datetime.datetime
    First cycle's opening time in UTC, included in the dataset.
END : datetime.datetime
    Exclusive upper bound on cycle opening times, in UTC.
OUTPUT : pathlib.Path
    Destination Parquet file, located beside this script.
MARKETS_URL : str
    Gamma endpoint used to find markets by slug.
RESOLUTIONS_URL : str
    Data API endpoint used to obtain settlement payouts by condition ID.

Notes
-----
The configured range covers February 12 through April 8, 2026: 16,128
consecutive five-minute cycles. Cycles with no returned market or with a
nonfinal resolution retain a null outcome. Request and decoding errors
propagate rather than being converted into missing labels.

Requires Python 3.12 or later (for ``itertools.batched``), ``requests``, and
``pyarrow``. Running the script replaces ``OUTPUT`` after a successful fetch
and temporary-file write; importing it performs no download.

Examples
--------
From the repository root, using the project virtual environment::

    ../.venv/bin/python data/fetch_outcomes.py

References
----------
.. [1] Polymarket, "List markets."
   https://docs.polymarket.com/api-reference/markets/list-markets
.. [2] Polymarket, "Get resolution state."
   https://docs.polymarket.com/api-reference/markets/get-resolution-state
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from itertools import batched
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

# UTC boundaries define the sampling window independently of API coverage.
START = datetime(2026, 2, 12, tzinfo=timezone.utc)
END = datetime(2026, 4, 9, tzinfo=timezone.utc)  # Exclusive.
OUTPUT = Path(__file__).resolve().with_name("cycles.parquet")
MARKETS_URL = "https://gamma-api.polymarket.com/markets"
RESOLUTIONS_URL = "https://data-api.polymarket.com/v2/resolutions"


def get_json(session, url, params):
    """Send an HTTP GET request and decode its JSON response.

    Parameters
    ----------
    session : requests.Session
        Open session whose headers and pooled connections the request uses.
    url : str
        API endpoint URL.
    params : dict of str to object
        Query parameters. Sequence values are sent as repeated parameters,
        as required for a batch of Gamma market slugs.

    Returns
    -------
    dict or list
        Decoded JSON response from the requested endpoint.

    Raises
    ------
    requests.exceptions.HTTPError
        If the response has an unsuccessful HTTP status.
    requests.exceptions.Timeout
        If a connection or read exceeds the 30-second timeout.
    requests.exceptions.ConnectionError
        If the connection cannot be established or is interrupted.
    requests.exceptions.JSONDecodeError
        If the response body is not valid JSON.

    Notes
    -----
    Requests are not retried or cached. The timeout applies to connection
    and read waits, not to the total runtime of the download.
    """
    response = session.get(url, params=params, timeout=30)
    # Reject HTTP errors before attempting to interpret the response body.
    response.raise_for_status()
    return response.json()


def fetch_outcomes(slugs):
    """Fetch final Up/Down outcomes for one batch of market slugs.

    Parameters
    ----------
    slugs : sequence of str
        At most 100 five-minute Bitcoin market slugs, each formatted as
        ``btc-updown-5m-<opening Unix timestamp>``. This function makes one
        Gamma request and does not paginate larger inputs.

    Returns
    -------
    dict of str to str
        Market slug mapped to its winning outcome, ``"Up"`` or ``"Down"``.
        Markets absent from Gamma and markets whose resolution status is
        not ``"resolved"`` are omitted. The caller represents these as nulls.

    Raises
    ------
    requests.exceptions.RequestException
        If an HTTP request or response JSON decoding fails.
    ValueError
        If a resolved market does not have exactly one full winning payout
        and one zero payout, or its encoded outcome names are invalid JSON.
    KeyError
        If a returned market has no corresponding resolution record, or a
        required response field is missing.

    Notes
    -----
    A condition ID identifies the market's settlement condition. Resolutions
    are requested in groups of at most 20 condition IDs and matched by ID,
    so response ordering does not affect the labels.

    Payouts are expressed in millionths of a dollar per share. A payout of
    1,000,000 identifies the winning entry in Gamma's ordered outcome list;
    the winner is not inferred from a quoted or last-traded market price.
    Each call owns its session, allowing concurrent calls without sharing
    mutable session state.
    """
    labels = {}
    with requests.Session() as session:
        # Include expired markets and reuse this connection for payout lookups.
        markets = get_json(
            session,
            MARKETS_URL,
            {
                "slug": slugs,
                "closed": "true",
                "limit": 100,
            },
        )
        # The resolution endpoint accepts at most 20 conditions per request.
        for group in batched(markets, 20):
            conditions = ",".join(market["conditionId"] for market in group)
            resolutions = get_json(session, RESOLUTIONS_URL, {"condition": conditions})
            # Join by condition ID rather than assuming matching response order.
            by_condition = {r["condition_id"]: r for r in resolutions["data"]}
            for market in group:
                resolution = by_condition[market["conditionId"]]
                if resolution["status"] != "resolved":
                    continue
                payouts = resolution["payouts"]
                # Split or nonbinary payouts cannot supply an Up/Down target.
                if sorted(payouts) != [0, 1_000_000]:
                    raise ValueError(f"Expected a binary payout for {market['slug']}")
                # Payouts are micro-dollars per share, in Gamma's outcome order.
                outcomes = json.loads(market["outcomes"])
                labels[market["slug"]] = outcomes[payouts.index(1_000_000)]
    return labels


def main():
    """Fetch the configured cycle outcomes and write the Parquet dataset.

    Returns
    -------
    None
        Writes ``OUTPUT`` and prints batch progress and the final row count.

    Raises
    ------
    requests.exceptions.RequestException
        If an API request or response JSON decoding fails.
    ValueError
        If a fetched payout or encoded outcome list is invalid.
    KeyError
        If a required API field or a market's resolution record is missing.
    OSError
        If creating the output directory, writing, or replacing the file fails.

    Notes
    -----
    Rows are ordered by cycle start over ``[START, END)``. The output has
    three columns: ``cycle_id`` (a string such as ``cycle_00000``),
    ``cycle_start_utc`` (a nonnullable UTC timestamp with microsecond
    precision), and ``settled_outcome`` (``"Up"``, ``"Down"``, or null).
    IDs are assigned from the full schedule, so absent markets do not shift
    the identifiers used to join the Binance data.

    Four workers fetch batches of 100 cycles. All results are collected
    before writing a temporary Parquet file beside the destination, using
    Zstandard's maximum compression level (22). The destination is then
    replaced, leaving an existing file intact if fetching or the
    temporary-file write fails.
    """
    step = timedelta(minutes=5)
    # Build the full schedule first so missing markets still have their own row.
    starts = [START + i * step for i in range((END - START) // step)]
    # Polymarket identifies each cycle by its opening Unix timestamp.
    slugs = [f"btc-updown-5m-{int(start.timestamp())}" for start in starts]
    groups = list(batched(slugs, 100))
    labels = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for done, result in enumerate(pool.map(fetch_outcomes, groups), 1):
            labels.update(result)
            if done % 20 == 0 or done == len(groups):
                print(f"Fetched {done}/{len(groups)} batches", flush=True)

    # Explicit types keep the Parquet schema stable across repeated downloads.
    schema = pa.schema(
        [
            pa.field("cycle_id", pa.large_string()),
            pa.field("cycle_start_utc", pa.timestamp("us", tz="UTC"), nullable=False),
            pa.field("settled_outcome", pa.large_string()),
        ]
    )
    cycles = pa.table(
        {
            # Chronological IDs remain aligned with binance_cycle_bins.parquet.
            "cycle_id": [f"cycle_{i:05d}" for i in range(len(starts))],
            "cycle_start_utc": starts,
            # Omitted outcomes become Arrow nulls without dropping cycle rows.
            "settled_outcome": [labels.get(slug) for slug in slugs],
        },
        schema=schema,
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a fully written file; never overwrite the destination in place.
    temporary = OUTPUT.with_suffix(".tmp")
    pq.write_table(cycles, temporary, compression="zstd", compression_level=22)
    temporary.replace(OUTPUT)
    missing = cycles["settled_outcome"].null_count
    print(f"Saved {len(starts):,} cycles to {OUTPUT} ({missing} null outcomes)")


if __name__ == "__main__":
    main()
