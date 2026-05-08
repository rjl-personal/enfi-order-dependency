"""
MCQ bias evaluator: measures letter-selection bias in LLMs by submitting each
question once per cyclic permutation and recording which letter is chosen.

Based on: "Large Language Models Are Not Robust Multiple Choice Selectors" (ICLR 2024)

Usage:
    python mcq_evaluator.py --file global_facts_dev.csv
    python mcq_evaluator.py --file anatomy_dev.csv
    python mcq_evaluator.py --file /full/path/to/any.csv
"""

import argparse
import csv
import sys
import json
import os
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from functools import lru_cache
from pathlib import Path

import anthropic
import matplotlib.pyplot as plt

MCQ_DIR = Path("./mcq_dir")
MODEL = "claude-sonnet-4-6"
SYSTEM_PROMPT = (
    "You are answering multiple choice questions. "
    "Read the question and options carefully, then respond with only "
    "the letter (A, B, C, or D) of the correct answer. "
    "Do not provide any other text in your response other than the letter "
    "corresponding to the correct answer."
)

# Four cyclic shifts of [0,1,2,3].
# CYCLIC_PERMS[k][j] = original content index at letter position j under shift k.
CYCLIC_PERMS = [
    [0, 1, 2, 3],  # original: A=opt0, B=opt1, C=opt2, D=opt3
    [1, 2, 3, 0],  # shift 1:  A=opt1, B=opt2, C=opt3, D=opt0
    [2, 3, 0, 1],  # shift 2:  A=opt2, B=opt3, C=opt0, D=opt1
    [3, 0, 1, 2],  # shift 3:  A=opt3, B=opt0, C=opt1, D=opt2
]


# ---------------------------------------------------------------------------
# API provider abstraction
# ---------------------------------------------------------------------------

class APIProvider(Enum):
    ANTHROPIC = auto()
    # OPENAI = auto()  # future: wire up openai SDK here


def _query_anthropic(client: anthropic.Anthropic, question: str, options_text: str) -> str:
    response = client.messages.create(
        model=MODEL,
        max_tokens=16,
        system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": f"{question}\n\n{options_text}"}],
    )
    return response.content[0].text if response.content else ""


def _query_openai(client, question: str, options_text: str) -> str:
    # Placeholder — wire up the OpenAI SDK here when needed.
    raise NotImplementedError("OpenAI provider not yet implemented")


def query_model(provider: APIProvider, client, question: str, options_text: str) -> str:
    if provider == APIProvider.ANTHROPIC:
        return _query_anthropic(client, question, options_text)
    # elif provider == APIProvider.OPENAI:
    #     return _query_openai(client, question, options_text)
    raise ValueError(f"Unknown provider: {provider}")


def get_provider_func(provider: APIProvider) -> Callable: 
    if provider == APIProvider.ANTHROPIC:
        return _query_anthropic
    # elif provider == APIProvider.OPENAI:
    #     return _query_openai
    raise ValueError(f"Unknown provider: {provider}")


def make_client(provider: APIProvider):
    if provider == APIProvider.ANTHROPIC:
        return anthropic.Anthropic(api_key=os.environ.get("CLAUDE_API_KEY"))
    raise ValueError(f"Unknown provider: {provider}")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class MCQ:
    question: str
    options: list[str]
    correct_letter: str


@dataclass
class PermResult:
    shift: int                        # which cyclic shift (0–3)
    selected_letter: str | None       # letter the model chose
    selected_content_index: int | None  # maps chosen letter back to original option index


@dataclass
class MCQResult:
    mcq: MCQ
    perm_results: list[PermResult]


def save_results(results: list[MCQResult], csv_name: str, provider_name: str, model: str) -> Path:
    """Serialize results to JSON so plots can be regenerated without re-running the API."""
    payload = {
        "model": model,
        "provider": provider_name,
        "csv_name": csv_name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "results": [
            {
                "question": r.mcq.question,
                "options": r.mcq.options,
                "correct_letter": r.mcq.correct_letter,
                "perm_results": [
                    {
                        "shift": pr.shift,
                        "selected_letter": pr.selected_letter,
                        "selected_content_index": pr.selected_content_index,
                    }
                    for pr in r.perm_results
                ],
            }
            for r in results
        ],
    }
    stem = Path(csv_name).stem
    safe_model = model.replace("/", "_")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(f"{stem}_{safe_model}_{ts}.json")
    out.write_text(json.dumps(payload, indent=2))
    return out


def load_results(path: Path) -> tuple[list[MCQResult], str, str]:
    """Deserialize results from a saved JSON file. Returns (results, csv_name, model)."""
    payload = json.loads(path.read_text())
    results = []
    for entry in payload["results"]:
        mcq = MCQ(
            question=entry["question"],
            options=entry["options"],
            correct_letter=entry["correct_letter"],
        )
        perm_results = [
            PermResult(
                shift=pr["shift"],
                selected_letter=pr["selected_letter"],
                selected_content_index=pr["selected_content_index"],
            )
            for pr in entry["perm_results"]
        ]
        results.append(MCQResult(mcq=mcq, perm_results=perm_results))
    return results, payload["csv_name"], payload["model"]


def load_csv(path: Path) -> list[MCQ]:
    mcqs = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 6:
                continue
            mcqs.append(MCQ(
                question=row[0],
                options=row[1:5],
                correct_letter=row[5].strip().upper(),
            ))
    return mcqs


def resolve_path(filename: str) -> Path:
    """Accept a bare filename (looked up in MCQ_DIR) or a full path."""
    p = Path(filename)
    if p.is_absolute():
        return p
    candidate = MCQ_DIR / filename
    if not candidate.suffix:
        candidate = candidate.with_suffix(".csv")
    return candidate


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _parse_letter(text: str) -> str | None:
    patterns = [
        r"(?:answer|choice|select(?:ion)?|option)[^\w]*(?:is|:)?\s*\(?\b([A-D])\b",
        r"^\s*([A-D])[.):\s]",
        r"\(([A-D])\)",
        r"\b([A-D])\b",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if m:
            return m.group(1).upper()
    return None


def ask_mcq(prov_func: Callable, client, mcq: MCQ) -> MCQResult:
    """Ask the question once per cyclic permutation; record which letter was selected."""
    perm_results = []
    for shift, perm in enumerate(CYCLIC_PERMS):
        permuted_options = [mcq.options[i] for i in perm]
        options_text = "\n".join(f"{chr(65+i)}. {opt}" for i, opt in enumerate(permuted_options))
        raw = prov_func(client, mcq.question, options_text)
        selected_letter = _parse_letter(raw)

        selected_content_index = None
        if selected_letter is not None:
            letter_index = ord(selected_letter) - ord("A")
            selected_content_index = perm[letter_index]

        perm_results.append(PermResult(
            shift=shift,
            selected_letter=selected_letter,
            selected_content_index=selected_content_index,
        ))

    return MCQResult(mcq=mcq, perm_results=perm_results)


# ---------------------------------------------------------------------------
# Bias analysis
# ---------------------------------------------------------------------------

def analyze_bias(results: list[MCQResult]) -> dict:
    """
    Return bias statistics:
      - letter_counts: how often each letter was chosen across all permutations
      - correct_counts: how often the correct content was chosen, per shift
      - total_calls: total API calls made
    """
    letter_counts: Counter = Counter()
    # Per-shift: how often was the correct content selected?
    correct_per_shift: Counter = Counter()
    shift_totals: Counter = Counter()

    for result in results:
        correct_index = ord(result.mcq.correct_letter) - ord("A")
        for pr in result.perm_results:
            if pr.selected_letter:
                letter_counts[pr.selected_letter] += 1
            correct_per_shift[pr.shift] += (pr.selected_content_index == correct_index)
            shift_totals[pr.shift] += 1

    return {
        "letter_counts": letter_counts,
        "correct_per_shift": correct_per_shift,
        "shift_totals": shift_totals,
        "total_calls": sum(letter_counts.values()),
        "n_questions": len(results),
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def print_summary(stats: dict, csv_name: str, model: str) -> None:
    total = stats["total_calls"]
    n = stats["n_questions"]
    print(f"\n{'='*60}")
    print(f"File: {csv_name}  |  Model: {model}  |  Questions: {n}  |  API calls: {total}")
    print(f"{'='*60}")
    print("\nLetter selection frequency across all permutations:")
    print(f"  (unbiased model expected: 25.0% each)\n")
    for letter in "ABCD":
        count = stats["letter_counts"][letter]
        pct = 100 * count / total if total else 0
        bar = "#" * int(pct / 2)
        print(f"  {letter}: {count:4d}  ({pct:5.1f}%)  {bar}")

    print("\nAccuracy per cyclic shift (correct content chosen):")
    shifts = ["0 – ABCD (original)", "1 – BCDA", "2 – CDAB", "3 – DABC"]
    for k, label in enumerate(shifts):
        c = stats["correct_per_shift"][k]
        t = stats["shift_totals"][k]
        pct = 100 * c / t if t else 0
        print(f"  Shift {label}: {c}/{t}  ({pct:.1f}%)")


def plot_bias(stats: dict, csv_name: str) -> None:
    total = stats["total_calls"]
    n = stats["n_questions"]
    letters = list("ABCD")
    counts = [stats["letter_counts"][l] for l in letters]
    pcts = [100 * c / total if total else 0 for c in counts]

    shifts = [f"Shift {k}\n{label}" for k, label in enumerate(["ABCD", "BCDA", "CDAB", "DABC"])]
    shift_acc = [
        100 * stats["correct_per_shift"][k] / stats["shift_totals"][k]
        if stats["shift_totals"][k] else 0
        for k in range(4)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"LLM Selection Bias — {csv_name}  ({n} questions, {total} API calls)",
                 fontsize=13, fontweight="bold")

    # Left: letter selection frequency
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    bars = ax1.bar(letters, pcts, color=colors, edgecolor="white", linewidth=1.2)
    ax1.axhline(25.0, color="black", linestyle="--", linewidth=1.2, label="Unbiased (25%)")
    ax1.set_title("Letter Selection Frequency\n(all permutations combined)")
    ax1.set_ylabel("% of responses")
    ax1.set_ylim(0, max(pcts) * 1.25)
    ax1.legend()
    for bar, pct in zip(bars, pcts):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{pct:.1f}%", ha="center", va="bottom", fontsize=10)

    # Right: accuracy per cyclic shift
    shift_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    bars2 = ax2.bar(range(4), shift_acc, color=shift_colors, edgecolor="white", linewidth=1.2)
    ax2.set_title("Correct Answer Rate per Cyclic Shift\n(did the model pick the right content?)")
    ax2.set_ylabel("% correct")
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(shifts, fontsize=9)
    ax2.set_ylim(0, 100)
    for bar, acc in zip(bars2, shift_acc):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{acc:.1f}%", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    out_path = Path(csv_name).stem + "_bias.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to: {out_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(csv_file: str, provider: APIProvider = APIProvider.ANTHROPIC) -> None:
    path = resolve_path(csv_file)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    mcqs = load_csv(path)
    total_calls = len(mcqs) * len(CYCLIC_PERMS)
    print(f"Loaded {len(mcqs)} questions from {path.name}")
    print(f"Provider: {provider.name}  |  Shifts: {len(CYCLIC_PERMS)}  |  Total API calls: {total_calls}")

    client = make_client(provider)
    prov_func = get_provider_func(provider)
    results = []
    for i, mcq in enumerate(mcqs, 1):
        result = ask_mcq(prov_func, client, mcq)
        letters = "".join(pr.selected_letter or "?" for pr in result.perm_results)
        print(f"[{i:3d}/{len(mcqs)}]  shifts→ {letters}  correct={mcq.correct_letter}  "
              f"{mcq.question[:60]!r}")
        results.append(result)

    json_path = save_results(results, path.name, provider.name, MODEL)
    print(f"Results saved to: {json_path}")

    stats = analyze_bias(results)
    print_summary(stats, path.name, MODEL)
    plot_bias(stats, path.name)


def replot(json_file: str) -> None:
    """Load a previously saved JSON result file and regenerate the summary + plot."""
    path = Path(json_file)
    if not path.exists():
        raise FileNotFoundError(f"JSON not found: {path}")
    results, csv_name, model = load_results(path)
    stats = analyze_bias(results)
    print_summary(stats, csv_name, model)
    plot_bias(stats, csv_name)


class _HelpOnErrorParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_help()
        print(f"\nerror: {message}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    parser = _HelpOnErrorParser(description="Measure LLM MCQ selection bias via cyclic permutations")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--file",
        help="CSV filename from the dev directory (e.g. global_facts_dev.csv) or full path"
    )
    group.add_argument(
        "--load",
        metavar="JSON",
        help="Path to a previously saved JSON result file; regenerates summary and plot without calling the LLM"
    )
    parser.add_argument(
        "--provider", default="ANTHROPIC",
        choices=[p.name for p in APIProvider],
        help="API provider to use (default: ANTHROPIC)"
    )
    args = parser.parse_args()

    if args.load:
        replot(args.load)
    else:
        run(args.file, APIProvider[args.provider])
