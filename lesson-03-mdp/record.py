"""Save every step of the 1,000 Episodes, for the animation. Nothing is chosen by hand."""
import json

from mdp import DROP, P, SLIDE, WET
from policy import ONE_CHANGE, POLICY
from simulate import many, total


def slid(state, action, next_state):
    """True when the less likely outcome happened on a wet cell."""
    return any(s == next_state and p == SLIDE for p, s, *_ in P[state][action])


def log(policy):
    episodes = []
    for number, run in enumerate(many(policy), start=1):
        episodes.append({
            "episode": number, "delivered": run[-1][3] == DROP,
            "moves": len(run), "return": total(run),
            "steps": [{"state": s, "action": a, "reward": r, "next_state": n,
                       "wet": s in WET, "slid": slid(s, a, n)} for s, a, r, n in run]})
    return episodes


if __name__ == "__main__":
    data = {"POLICY": log(POLICY), "ONE_CHANGE": log(ONE_CHANGE)}
    with open("live_run.json", "w", encoding="utf-8") as f:
        json.dump(data, f)
    print("Episode  Moves  Return  End   Slides at")
    for e in data["POLICY"][:12]:
        where = [s["state"] for s in e["steps"] if s["slid"]]
        print(f"{e['episode']:7}  {e['moves']:5}  {e['return']:+6.1f}  "
              f"{'DROP' if e['delivered'] else 'OIL '}  {where}")
