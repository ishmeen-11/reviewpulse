"""Generate a SYNTHETIC review dataset for demos and tests.

These reviews are made up. They mimic the shape of the App Store RSS feed
and contain one planted bad release (9.3: offline downloads disappear and
the app crashes on launch) so the regression detector and topic model have
something real to find. Use live data from `fetch_reviews` for analysis.
"""

import json
import random
from pathlib import Path

random.seed(42)

GOOD = [
    ("Love the new playlists", "The curated playlists are spot on and discovery keeps getting better."),
    ("Great sound quality", "Lossless audio sounds amazing on my headphones, worth the subscription."),
    ("Best music app", "Clean interface, lyrics view is great and the library syncs across devices."),
    ("Smooth experience", "Fast, reliable and the widgets look great on my home screen."),
    ("Lyrics are fantastic", "Time-synced lyrics make singing along so much fun."),
]
MEH = [
    ("Search could be better", "Search results are hit or miss, I have to scroll a lot to find albums."),
    ("Wish there was a sleep timer", "Decent app but I want a built-in sleep timer and better queue control."),
    ("Too many recommendations", "Home tab pushes recommendations instead of my recently played music."),
]
BAD_BASELINE = [
    ("Search is frustrating", "Search never finds the album I type, results are irrelevant and slow."),
    ("Queue keeps resetting", "My up next queue resets when I switch songs, very annoying."),
    ("Subscription price", "Price went up again and the family plan is too expensive now."),
]
BAD_REGRESSION = [
    ("Downloads disappeared", "After the update all my offline downloads disappeared and I had to download every song again."),
    ("Crashes on launch", "The app crashes on launch since the latest update, cannot open it at all."),
    ("Offline mode broken", "Offline downloads vanish when I lose signal on the subway, useless for my commute."),
    ("Keeps crashing", "Crashes on launch every morning, have to reinstall and my downloads disappeared again."),
    ("Lost my library", "Downloaded songs disappeared after updating, offline playback broken."),
]

# version -> (n_reviews, P(good), P(meh), P(bad baseline), P(regression))
PLAN = {
    "9.0": (110, 0.62, 0.20, 0.18, 0.00),
    "9.1": (120, 0.64, 0.19, 0.17, 0.00),
    "9.2": (115, 0.60, 0.22, 0.18, 0.00),
    "9.3": (140, 0.30, 0.12, 0.13, 0.45),  # planted regression
    "9.4": (110, 0.50, 0.18, 0.17, 0.15),  # partial fix
}


def pick(pool, low, high):
    title, body = random.choice(pool)
    return title, body, random.randint(low, high)


def main(out: Path):
    rows, i = [], 0
    for version, (n, pg, pm, pb, pr) in PLAN.items():
        for _ in range(n):
            r = random.random()
            if r < pg:
                t, c, rating = pick(GOOD, 4, 5)
            elif r < pg + pm:
                t, c, rating = pick(MEH, 3, 4)
            elif r < pg + pm + pb:
                t, c, rating = pick(BAD_BASELINE, 1, 2)
            else:
                t, c, rating = pick(BAD_REGRESSION, 1, 2)
            i += 1
            rows.append(
                {
                    "review_id": f"syn-{i:05d}",
                    "app_id": "demo",
                    "country": "us",
                    "author": f"user{i}",
                    "version": version,
                    "rating": rating,
                    "title": t,
                    "content": c,
                    "updated": "",
                    "vote_sum": 0,
                    "vote_count": 0,
                }
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"synthetic": True, "reviews": rows}, indent=1))
    print(f"wrote {len(rows)} synthetic reviews to {out}")


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1] / "data" / "sample_reviews.json")
