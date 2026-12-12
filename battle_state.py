"""Done yet? The status of specific battles (all their games), read-only."""
import io
import sys

from ladder import call
from newmap_fetch import polite


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    pending = 0
    for bid in sys.argv[1:]:
        info = polite(call, f"/battles/{bid}")
        st = [g.get("status") for g in info.get("games", [])]
        p = sum(1 for s in st if s != "completed")
        pending += p
        print(bid, info.get("teamBName"), f"{len(st) - p}/{len(st)} completed")
    print("PENDING", pending)


if __name__ == "__main__":
    main()
