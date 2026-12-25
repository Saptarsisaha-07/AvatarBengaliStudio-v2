"""
Measure the gender pass on the one thing only the model can judge: NAMES.

Run against Google Gemini API:

    python -m layer2_attribution.check_genders
    python -m layer2_attribution.check_genders --all
    python -m layer2_attribution.check_genders --model gemini-3.5-flash-lite
"""

import argparse
import sys
import time

from .gender import infer_character_genders

# Clear-cut, very common Bengali names only. Deliberately excludes anything
# plausibly unisex (e.g. শুভ, সুমন, নীল, ঋতু).
LABELLED = {
    # male
    "রাম": "male", "রাহুল": "male", "অর্ণব": "male", "সোহম": "male",
    "রবি": "male", "অমিত": "male", "সৌরভ": "male", "দীপক": "male",
    "তন্ময়": "male", "অভিজিৎ": "male", "কৌশিক": "male", "সজীব": "male",
    # female
    "মিতা": "female", "রিয়া": "female", "শর্মিলা": "female", "সুচিত্রা": "female",
    "অনন্যা": "female", "পূজা": "female", "শ্রাবণী": "female", "ইন্দ্রাণী": "female",
    "তনিমা": "female", "সোনালী": "female", "নীলাঞ্জনা": "female", "সঙ্গীতা": "female",
}


def default_sample(per_gender: int = 6):
    """An even mix, so a model that answers 'male' to everything can't look good."""
    male = [n for n, g in LABELLED.items() if g == "male"][:per_gender]
    female = [n for n, g in LABELLED.items() if g == "female"][:per_gender]
    return [n for pair in zip(male, female) for n in pair]


def run(client, names=None):
    """Score `client` on `names`. Returns {rows, correct, wrong, unknown, total}."""
    names = list(names) if names is not None else default_sample()
    text = " ".join(f"{n} এল।" for n in names)
    genders, _stats = infer_character_genders(names, text, client=client)

    rows, correct, wrong, unknown = [], 0, 0, 0
    for name in names:
        got, want = genders[name], LABELLED[name]
        if got == want:
            verdict = "correct"
            correct += 1
        elif got == "unknown":
            verdict = "unknown"
            unknown += 1
        else:
            verdict = "WRONG"
            wrong += 1
        rows.append((name, want, got, verdict))
    return {
        "rows": rows,
        "correct": correct,
        "wrong": wrong,
        "unknown": unknown,
        "total": len(names),
    }


def main(argv=None):
    from .llm_client import LLMClient, ProviderConfigError

    parser = argparse.ArgumentParser(description="Benchmark Bengali name gender inference via Gemini API.")
    parser.add_argument("--all", action="store_true", help="evaluate all 24 benchmark names")
    parser.add_argument("--model", default=None)
    args = parser.parse_args(argv)

    names = list(LABELLED) if args.all else default_sample()
    client = LLMClient(model_name=args.model)
    print(
        f"Scoring gender pass on {len(names)} names "
        f"(Google Gemini / {client.model_name})...\n"
    )

    try:
        client.warm_up()
        started = time.time()
        result = run(client, names)
        elapsed = time.time() - started
    except ProviderConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()

    print(f"{'name':<14}{'actual':<9}{'model said':<12}")
    print("-" * 42)
    for name, want, got, verdict in result["rows"]:
        mark = "   <-- WRONG" if verdict == "WRONG" else ""
        print(f"{name:<14}{want:<9}{got:<12}{mark}")

    t = result["total"]
    print(
        f"\ncorrect: {result['correct']}/{t}   unknown: {result['unknown']}/{t}   "
        f"WRONG: {result['wrong']}/{t}"
    )
    print(f"time: {elapsed:.1f}s total, {elapsed / t:.2f}s per name")
    return 0


if __name__ == "__main__":
    sys.exit(main())
