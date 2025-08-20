
import argparse
import pandas as pd
from database import init_db, fetch_events

def main():
    p = argparse.ArgumentParser(description="Export proctoring events to CSV")
    p.add_argument("--session", required=True, help="Session name used during monitoring")
    args = p.parse_args()

    init_db()
    rows = fetch_events(args.session)
    if not rows:
        print("No events found for session:", args.session)
        return
    df = pd.DataFrame(rows, columns=["EventID","Timestamp","Type","Detail","SnapshotPath"])
    out = f"exports/{args.session}_events.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    print("Saved:", out)

if __name__ == "__main__":
    main()
