"""Optional real Parallel API smoke test. May incur provider usage charges."""
import sys
from pathlib import Path

# Support the documented `python scripts/test_parallel_connection.py` invocation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aitel.providers.parallel_provider import ProviderError, connection_test


if __name__ == "__main__":
    try:
        result = connection_test()
    except ProviderError as exc:
        raise SystemExit(f"Parallel connection test failed ({exc.kind}): {exc}")
    print(f"Connected. request_id={result['request_id']} model={result['model']} citations={len(result['citations'])}")
