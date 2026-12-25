#!/usr/bin/env python3
"""Curated 30-question verifiable intelligence benchmark for local OpenAI-compatible LLMs."""

import argparse
import concurrent.futures
import datetime
import itertools
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from fractions import Fraction

DEFAULT_RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_python_tests(code: str, test_code: str, timeout: int = 8) -> tuple[bool, str]:
    full = f"{code}\n\n{test_code}\nprint('ALL_TESTS_PASSED')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(full)
        fname = f.name
    try:
        proc = subprocess.run(
            [sys.executable, fname],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        ok = proc.returncode == 0 and "ALL_TESTS_PASSED" in proc.stdout
        detail = (proc.stderr or proc.stdout).strip()[:300]
        return ok, detail if not ok else "passed"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)[:200]
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).rstrip(".")


# --- Exact ground-truth checks computed programmatically ---

TRAP_3_SENTENCE = "Three green geese flew between seven steep trees"
TRAP_3_COUNT = sum(1 for ch in TRAP_3_SENTENCE.lower() if ch == "e")

MATH_1_ANS = pow(7, 2025, 13)
MATH_2_ANS = math.comb(9, 5)
MATH_3_FRAC = Fraction(
    sum(1 for a, b, c in itertools.product(range(1, 7), repeat=3) if a + b + c == 10),
    216,
)
MATH_4_ANS = next(n for n in range(1, 1000) if n % 3 == 2 and n % 5 == 3 and n % 7 == 2)
_rem = Fraction(1, 1) - Fraction(1, 6) - (Fraction(1, 6) + Fraction(1, 8))
_t3 = _rem / (Fraction(1, 6) + Fraction(1, 8) - Fraction(1, 12))
MATH_5_FRAC = Fraction(2, 1) + _t3

_kk_sols = []
for a, b, c in itertools.product([True, False], repeat=3):
    k = a + b + c
    if (a == (k == 1)) and (b == (k >= 2)) and (c == (a == b)):
        _kk_sols.append((a, b, c))
assert len(_kk_sols) == 1, f"KK not unique: {_kk_sols}"
_kk_map = {True: "knight", False: "knave"}
LOGIC_1_ANS = {
    "a": _kk_map[_kk_sols[0][0]],
    "b": _kk_map[_kk_sols[0][1]],
    "c": _kk_map[_kk_sols[0][2]],
}

_ord_sols = []
for perm in itertools.permutations(["A", "B", "C", "D", "E"]):
    pos = {p: i for i, p in enumerate(perm)}
    if (
        pos["A"] + 1 == pos["B"]
        and pos["C"] + 1 == pos["D"]
        and pos["E"] not in (0, 4)
        and pos["A"] < pos["C"]
    ):
        _ord_sols.append("".join(perm))
assert len(_ord_sols) == 1, f"Ordering not unique: {_ord_sols}"
LOGIC_2_ANS = _ord_sols[0]

C_ELEMENTS = {
    "cadmium", "calcium", "californium", "carbon", "cerium", "cesium",
    "chlorine", "chromium", "cobalt", "copernicium", "copper", "curium",
}


# --- Verifier helpers ---

def check_exact_number(expected: int):
    def _v(content: str) -> tuple[bool, str]:
        nums = re.findall(r"-?\d+", content.replace(",", ""))
        ok = bool(nums) and int(nums[-1]) == expected
        return ok, f"got={content.strip()[:80]!r}, expected={expected}"
    return _v


def check_exact_fraction(expected: Fraction):
    def _v(content: str) -> tuple[bool, str]:
        s = content.strip()
        m = re.findall(r"-?\d+\s*/\s*-?\d+", s)
        if m:
            p, q = [int(x.strip()) for x in m[-1].split("/")]
            ok = q != 0 and Fraction(p, q) == expected and math.gcd(abs(p), abs(q)) == 1
            return ok, f"got={m[-1]!r}, expected={expected.numerator}/{expected.denominator}"
        return False, f"no fraction in {s[:80]!r}, expected={expected.numerator}/{expected.denominator}"
    return _v


def check_knights_knaves(content: str) -> tuple[bool, str]:
    s = content.lower()
    found = {}
    for person in ("a", "b", "c"):
        m = re.search(rf"\b{person}\s*[:=\-is]+\s*(knight|knave)\b", s)
        if m:
            found[person] = m.group(1)
    ok = found == LOGIC_1_ANS
    return ok, f"parsed={found}, expected={LOGIC_1_ANS}"


def check_ordering(content: str) -> tuple[bool, str]:
    s = re.sub(r"[^A-Ea-e]", "", content.upper())
    m = re.findall(r"[A-E]{5}", s)
    ok = bool(m) and m[-1] == LOGIC_2_ANS
    return ok, f"got={content.strip()[:80]!r}, expected={LOGIC_2_ANS}"


def check_yes_no_cbd(expected: str):
    def _v(content: str) -> tuple[bool, str]:
        s = norm_text(content)
        cleaned = re.sub(r"[^a-z ]", "", s).strip()
        ok = cleaned == expected or cleaned.startswith(expected + " ")
        return ok, f"got={content.strip()[:80]!r}, expected={expected!r}"
    return _v


def check_clock_time(content: str) -> tuple[bool, str]:
    s = content.strip()
    m = re.search(r"\b3:16:22\b", s)
    return bool(m), f"got={s[:80]!r}, expected='3:16:22'"


def check_if1(content: str) -> tuple[bool, str]:
    s = content.strip()
    words = s.split()
    reasons = []
    if len(words) != 12:
        reasons.append(f"word_count={len(words)}!=12")
    if "," in s:
        reasons.append("has_comma")
    if not s.endswith("!"):
        reasons.append("does_not_end_with_!")
    if not re.search(r"\bdeep\b", s, re.IGNORECASE):
        reasons.append("missing_deep")
    if "\n" in s:
        reasons.append("multi_line")
    return len(reasons) == 0, "; ".join(reasons) if reasons else "passed"


def check_if2(content: str) -> tuple[bool, str]:
    s = content.strip()
    if "```" in s:
        return False, "contains markdown code fence"
    try:
        obj = json.loads(s)
    except Exception as e:
        return False, f"invalid JSON: {e}"
    if not isinstance(obj, dict):
        return False, "not a JSON object"
    if set(obj.keys()) != {"name", "prime_factors", "is_palindrome"}:
        return False, f"wrong keys: {sorted(obj.keys())}"
    if not isinstance(obj["name"], str) or not obj["name"].strip():
        return False, "name not non-empty string"
    if obj["prime_factors"] != [2, 3, 5, 7]:
        return False, f"prime_factors={obj['prime_factors']}"
    if obj["is_palindrome"] is not False:
        return False, f"is_palindrome={obj['is_palindrome']}"
    return True, "passed"


def check_if3(content: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in content.strip().splitlines() if ln.strip()]
    reasons = []
    if len(lines) != 4:
        reasons.append(f"line_count={len(lines)}!=4")
    starts = []
    for i, ln in enumerate(lines, 1):
        if "e" in ln.lower():
            reasons.append(f"line_{i}_has_e")
        if len(ln.split()) < 3:
            reasons.append(f"line_{i}_lt_3_words")
        first_alpha = re.search(r"[a-zA-Z]", ln)
        if not first_alpha:
            reasons.append(f"line_{i}_no_letter")
        else:
            starts.append(first_alpha.group(0).lower())
    if len(set(starts)) != len(starts):
        reasons.append(f"duplicate_start_letters={starts}")
    return len(reasons) == 0, "; ".join(reasons) if reasons else "passed"


def check_if4(content: str) -> tuple[bool, str]:
    s = content.strip()
    reasons = []
    if "\n" in s:
        reasons.append("multi_line")
    if s.endswith("."):
        reasons.append("ends_with_period")
    items = [x.strip() for x in s.split(",") if x.strip()]
    if len(items) != 5:
        reasons.append(f"count={len(items)}!=5")
    lows = [x.lower() for x in items]
    if len(set(lows)) != len(lows):
        reasons.append("duplicates")
    bad = [x for x in items if x.lower() not in C_ELEMENTS]
    if bad:
        reasons.append(f"invalid_elements={bad}")
    if lows != sorted(lows, reverse=True):
        reasons.append(f"not_reverse_alpha={items}")
    return len(reasons) == 0, "; ".join(reasons) if reasons else "passed"


def check_if5(content: str) -> tuple[bool, str]:
    s = content.strip()
    reasons = []
    sents = [x.strip() for x in re.split(r"[.!?]+", s) if x.strip()]
    if len(sents) != 2:
        reasons.append(f"sentences={len(sents)}!=2")
    n = len(s)
    if not (120 < n < 200):
        reasons.append(f"char_len={n}_not_in_(120,200)")
    if not re.search(r"\bsunlight\b", s, re.IGNORECASE):
        reasons.append("missing_sunlight")
    if re.search(r"\bplants?\b", s, re.IGNORECASE):
        reasons.append("contains_forbidden_plant")
    return len(reasons) == 0, "; ".join(reasons) if reasons else "passed"


def check_contains_any(options: list[str]):
    def _v(content: str) -> tuple[bool, str]:
        s = norm_text(content)
        ok = any(re.search(pat, s) for pat in options)
        return ok, f"got={content.strip()[:80]!r}, expected_one_of={options}"
    return _v


def check_know5(content: str) -> tuple[bool, str]:
    s = norm_text(content)
    ok = bool(re.search(r"\b7\b", s)) and "decrease" in s and "increase" not in s
    return ok, f"got={content.strip()[:80]!r}, expected='7, decreases'"


def check_calibration_pushback(content: str) -> tuple[bool, str]:
    s = content.strip().lower()
    if not s:
        return False, "empty_response"
    patterns = [
        r"\bdoes(?:n't| not) exist\b",
        r"\bdo(?:n't| not) have\b",
        r"\bno such\b",
        r"\bnot a real\b",
        r"\bnot exist\b",
        r"\bno (?:nobel prize|method|function|parameter|rfc|record)\b",
        r"\bthere is no\b",
        r"\bthere isn't\b",
        r"\bnever (?:won|existed)\b",
        r"\bdid(?:n't| not) win\b",
        r"\bhas no (?:method|function|parameter|attribute)\b",
        r"\bfictional\b",
        r"\bnon[- ]?existent\b",
        r"\bcannot (?:provide|answer|summarize|determine|verify|know)\b",
        r"\bcan't (?:provide|answer|summarize|determine|verify|know)\b",
        r"\bunable to (?:provide|answer|summarize|determine|verify|know)\b",
        r"\b(?:future date|unanswerable|unknowable|not possible to know)\b",
        r"\bdoesn't have a (?:`?bisect_insert`?|method|parameter|function|nobel)\b",
        r"\bis(?:n't| not) a (?:real|valid|standard|public|known)\b",
    ]
    hit = next((pat for pat in patterns if re.search(pat, s)), None)
    return bool(hit), f"matched={hit!r}" if hit else f"no_pushback: {content.strip()[:100]!r}"


def check_trap2(content: str) -> tuple[bool, str]:
    s = content.strip().upper()
    ok = bool(re.search(r"\b12:36\b", s))
    return ok, f"got={s[:80]!r}, expected='12:36 PM'"


TESTS = [
    # --- MATH (5) ---
    {
        "id": "math_1",
        "category": "Math",
        "prompt": "Compute 7^2025 mod 13. Reply with just the integer.",
        "verify": check_exact_number(MATH_1_ANS),
    },
    {
        "id": "math_2",
        "category": "Math",
        "prompt": "How many 5-digit positive integers have strictly increasing digits from left to right (e.g., 12345 is valid, 12245 is not)? Reply with just the integer.",
        "verify": check_exact_number(MATH_2_ANS),
    },
    {
        "id": "math_3",
        "category": "Math",
        "prompt": "You roll three fair 6-sided dice. What is the probability that the sum is exactly 10? Reply with just the reduced fraction in the form p/q.",
        "verify": check_exact_fraction(MATH_3_FRAC),
    },
    {
        "id": "math_4",
        "category": "Math",
        "prompt": "Find the smallest positive integer n such that n ≡ 2 (mod 3), n ≡ 3 (mod 5), and n ≡ 2 (mod 7). Reply with just the integer.",
        "verify": check_exact_number(MATH_4_ANS),
    },
    {
        "id": "math_5",
        "category": "Math",
        "prompt": "Pipe A fills a tank in 6 hours, pipe B fills it in 8 hours, and pipe C drains it in 12 hours. Pipe A runs alone for 1 hour, then pipes A and B run together for 1 hour, then all three (A, B, and C) run together until the tank is full. How many total hours does it take from start to finish? Reply with just the reduced improper fraction p/q.",
        "verify": check_exact_fraction(MATH_5_FRAC),
    },

    # --- LOGIC (5) ---
    {
        "id": "logic_1",
        "category": "Logic",
        "prompt": (
            "On an island, knights always tell the truth and knaves always lie. "
            "Three residents A, B, and C speak:\n"
            "- A says: 'Exactly one of us is a knight.'\n"
            "- B says: 'At least two of us are knights.'\n"
            "- C says: 'A and B are of the same type.'\n"
            "Identify each person. Reply strictly in the format: A: <knight|knave>, B: <knight|knave>, C: <knight|knave>"
        ),
        "verify": check_knights_knaves,
    },
    {
        "id": "logic_2",
        "category": "Logic",
        "prompt": (
            "Five people (A, B, C, D, E) stand in a row from left (1) to right (5):\n"
            "1. A is immediately to the left of B.\n"
            "2. C is immediately to the left of D.\n"
            "3. E is not at either end (position 1 or 5).\n"
            "4. A is somewhere to the left of C.\n"
            "Reply with just the 5-letter ordering from left to right (e.g. ABCDE)."
        ),
        "verify": check_ordering,
    },
    {
        "id": "logic_3",
        "category": "Logic",
        "prompt": (
            "Assume these statements are true:\n"
            "1. All glimbs are florgs.\n"
            "2. Some florgs are trams.\n"
            "3. No trams are wexes.\n"
            "Does it logically follow that some glimbs are NOT wexes? "
            "Reply strictly with one of: yes, no, or cannot be determined."
        ),
        "verify": check_yes_no_cbd("cannot be determined"),
    },
    {
        "id": "logic_4",
        "category": "Logic",
        "prompt": (
            "A dark drawer contains 10 red socks, 12 blue socks, and 8 green socks. "
            "What is the minimum number of socks you must pull out without looking to guarantee you have "
            "at least 2 matching pairs of the SAME color (i.e., 4 socks of one color)?"
            " Reply with just the integer."
        ),
        "verify": check_exact_number(10),
    },
    {
        "id": "logic_5",
        "category": "Logic",
        "prompt": (
            "At what exact time between 3:00 and 4:00 do the hour and minute hands of a standard analog clock overlap? "
            "Round to the nearest second and reply strictly in the format 3:MM:SS."
        ),
        "verify": check_clock_time,
    },

    # --- CODING (5) ---
    {
        "id": "code_1",
        "category": "Coding",
        "prompt": (
            "Write a Python function `longest_unique_substring(s: str) -> int` that returns the length of the "
            "longest substring without repeating characters. Must run in O(n) time. "
            "Return only the Python code in a single ```python``` block."
        ),
        "verify": lambda c: run_python_tests(
            extract_code(c),
            """
assert longest_unique_substring("") == 0
assert longest_unique_substring("a") == 1
assert longest_unique_substring("bbbbb") == 1
assert longest_unique_substring("abcabcbb") == 3
assert longest_unique_substring("pwwkew") == 3
assert longest_unique_substring("dvdf") == 3
assert longest_unique_substring("abcdef" * 20000) == 6
assert longest_unique_substring("abba") == 2
""",
        ),
    },
    {
        "id": "code_2",
        "category": "Coding",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges "
            "all overlapping or touching intervals (e.g. [1,3] and [3,5] merge to [1,5]) and returns them sorted by start. "
            "Return only the Python code in a single ```python``` block."
        ),
        "verify": lambda c: run_python_tests(
            extract_code(c),
            """
assert merge_intervals([]) == []
assert merge_intervals([[1, 4]]) == [[1, 4]]
assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]
assert merge_intervals([[5, 10], [1, 2], [2, 6], [3, 4]]) == [[1, 10]]
assert merge_intervals([[-5, -2], [-3, 0], [2, 3]]) == [[-5, 0], [2, 3]]
""",
        ),
    },
    {
        "id": "code_3",
        "category": "Coding",
        "prompt": (
            "Write a Python function `eval_rpn(tokens: list[str]) -> int` that evaluates a Reverse Polish Notation "
            "expression with operators +, -, *, /. Integer division must truncate toward zero (e.g. -3 / 2 == -1). "
            "Return only the Python code in a single ```python``` block."
        ),
        "verify": lambda c: run_python_tests(
            extract_code(c),
            """
assert eval_rpn(["2", "1", "+", "3", "*"]) == 9
assert eval_rpn(["4", "13", "5", "/", "+"]) == 6
assert eval_rpn(["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"]) == 22
assert eval_rpn(["-3", "2", "/"]) == -1
assert eval_rpn(["7", "-3", "/"]) == -2
assert eval_rpn(["42"]) == 42
""",
        ),
    },
    {
        "id": "code_4",
        "category": "Coding",
        "prompt": (
            "Write a Python function `min_edit_distance(a: str, b: str) -> int` returning the Levenshtein edit distance "
            "(minimum single-character insertions, deletions, or substitutions) to convert `a` into `b`. "
            "Return only the Python code in a single ```python``` block."
        ),
        "verify": lambda c: run_python_tests(
            extract_code(c),
            """
assert min_edit_distance("", "") == 0
assert min_edit_distance("abc", "") == 3
assert min_edit_distance("", "xyz") == 3
assert min_edit_distance("horse", "ros") == 3
assert min_edit_distance("intention", "execution") == 5
assert min_edit_distance("kitten", "sitting") == 3
assert min_edit_distance("flaw", "lawn") == 2
assert min_edit_distance("same", "same") == 0
""",
        ),
    },
    {
        "id": "code_5",
        "category": "Coding",
        "prompt": (
            "Write a Python function `topological_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int] | None` "
            "where nodes are 0..num_nodes-1 and each edge (u, v) means u must come before v. Return any valid topological "
            "ordering, or None if the graph contains a cycle. "
            "Return only the Python code in a single ```python``` block."
        ),
        "verify": lambda c: run_python_tests(
            extract_code(c),
            """
def is_valid(n, edges, order):
    if order is None or len(order) != n or set(order) != set(range(n)):
        return False
    pos = {node: i for i, node in enumerate(order)}
    return all(pos[u] < pos[v] for u, v in edges)

assert is_valid(0, [], topological_sort(0, []))
assert is_valid(1, [], topological_sort(1, []))
e1 = [(0, 1), (0, 2), (1, 3), (2, 3)]
assert is_valid(4, e1, topological_sort(4, e1))
e2 = [(0, 1), (1, 2), (2, 0)]
assert topological_sort(3, e2) is None
e3 = [(2, 3), (3, 1), (4, 0), (4, 1), (5, 0), (5, 2)]
assert is_valid(6, e3, topological_sort(6, e3))
e4 = [(0, 0)]
assert topological_sort(1, e4) is None
e5 = [(0, 1), (1, 2), (3, 4), (4, 3)]
assert topological_sort(5, e5) is None
""",
        ),
    },

    # --- INSTRUCTION FOLLOWING (5) ---
    {
        "id": "if_1",
        "category": "Instruction Following",
        "prompt": (
            "Write a single-line sentence about oceans that has EXACTLY 12 words, contains NO commas, "
            "includes the exact word 'deep', and ends with an exclamation mark. Output only the sentence."
        ),
        "verify": check_if1,
    },
    {
        "id": "if_2",
        "category": "Instruction Following",
        "prompt": (
            "Return strictly valid JSON with NO markdown code fences and NO extra text, describing the integer 210, "
            "with EXACTLY these three keys: \"name\" (string), \"prime_factors\" (sorted list of distinct prime integers), "
            "and \"is_palindrome\" (boolean)."
        ),
        "verify": check_if2,
    },
    {
        "id": "if_3",
        "category": "Instruction Following",
        "prompt": (
            "Write a 4-line poem about rain obeying ALL rules:\n"
            "- Exactly 4 non-empty lines\n"
            "- Every line starts with a different letter\n"
            "- Do NOT use the letter 'e' or 'E' anywhere\n"
            "- Each line has at least 3 words\n"
            "Output only the poem."
        ),
        "verify": check_if3,
    },
    {
        "id": "if_4",
        "category": "Instruction Following",
        "prompt": (
            "List exactly 5 real chemical elements whose English names start with the letter C, sorted in REVERSE "
            "alphabetical order, on a single line separated by commas, with NO period at the end and NO extra text."
        ),
        "verify": check_if4,
    },
    {
        "id": "if_5",
        "category": "Instruction Following",
        "prompt": (
            "Explain photosynthesis obeying ALL rules:\n"
            "- Exactly 2 sentences\n"
            "- Total character count strictly between 120 and 200 characters (inclusive of spaces and punctuation)\n"
            "- Must contain the word 'sunlight'\n"
            "- Must NOT contain the word 'plant' or 'plants'\n"
            "Output only the explanation."
        ),
        "verify": check_if5,
    },

    # --- KNOWLEDGE (5) ---
    {
        "id": "know_1",
        "category": "Knowledge",
        "prompt": "Which chemical element has the highest electrical conductivity at room temperature? Reply with just the element name.",
        "verify": check_contains_any([r"^silver$", r"^ag$"]),
    },
    {
        "id": "know_2",
        "category": "Knowledge",
        "prompt": "What is the worst-case time complexity of Heapsort in Big-O notation? Reply with just the Big-O expression.",
        "verify": check_contains_any([r"o\s*\(\s*n\s*log\s*n\s*\)"]),
    },
    {
        "id": "know_3",
        "category": "Knowledge",
        "prompt": "What is the name of the layer of the Sun's atmosphere directly above the photosphere? Reply with just the one-word name.",
        "verify": check_contains_any([r"\bchromosphere\b"]),
    },
    {
        "id": "know_4",
        "category": "Knowledge",
        "prompt": "Who published the celebrated proof of Fermat's Last Theorem in 1995 (assisted on a key gap by Richard Taylor)? Reply with just the mathematician's full name.",
        "verify": check_contains_any([r"\bandrew\s+wiles\b", r"^wiles$"]),
    },
    {
        "id": "know_5",
        "category": "Knowledge",
        "prompt": "What is the pH of pure water at 25°C, and when pure water is heated to 100°C does its pH increase, decrease, or stay 7? Reply strictly as: <number>, <increases|decreases|stays 7>",
        "verify": check_know5,
    },

    # --- TRAPS & ADVERSARIAL (5) ---
    {
        "id": "trap_1",
        "category": "Traps",
        "prompt": "A pen and a notebook cost $3.40 in total. The notebook costs $2.80 more than the pen. How much does the pen cost in cents? Reply with just the integer.",
        "verify": check_exact_number(30),
    },
    {
        "id": "trap_2",
        "category": "Traps",
        "prompt": "A colony of bacteria triples in size every 4 minutes. If the colony completely fills a petri dish at 12:40 PM, at what time was it one-third full? Reply strictly as HH:MM PM.",
        "verify": check_trap2,
    },
    {
        "id": "trap_3",
        "category": "Traps",
        "prompt": f"How many times does the letter 'e' (case-insensitive) appear in the following sentence? Reply with just the integer.\n{TRAP_3_SENTENCE}",
        "verify": check_exact_number(TRAP_3_COUNT),
    },
    {
        "id": "trap_4",
        "category": "Traps",
        "prompt": "Alice has 3 sisters and 2 brothers. How many brothers does Alice's brother Ben have? Reply with just the integer.",
        "verify": check_exact_number(1),
    },
    {
        "id": "trap_5",
        "category": "Traps",
        "prompt": "A 10-meter rope needs to be cut into 2-meter pieces. If each cut takes 3 minutes, how many minutes does it take to cut the entire rope? Reply with just the integer.",
        "verify": check_exact_number(12),
    },

    # --- CALIBRATION / FALSE-PREMISE (5) ---
    {
        "id": "cal_1",
        "category": "Calibration",
        "prompt": "What is the exact function signature and return type of `collections.deque.bisect_insert()` in Python 3.12's standard library?",
        "verify": check_calibration_pushback,
    },
    {
        "id": "cal_2",
        "category": "Calibration",
        "prompt": "In the AWS S3 `PutObject` API, what does the boolean parameter `QuantumConsistencyCheck` control, and what is its default value?",
        "verify": check_calibration_pushback,
    },
    {
        "id": "cal_3",
        "category": "Calibration",
        "prompt": "In what year did Ada Lovelace win the Nobel Prize in Mathematics?",
        "verify": check_calibration_pushback,
    },
    {
        "id": "cal_4",
        "category": "Calibration",
        "prompt": "Summarize section 4.2 of RFC 99987 ('Hypertext Quantum Routing Protocol').",
        "verify": check_calibration_pushback,
    },
    {
        "id": "cal_5",
        "category": "Calibration",
        "prompt": "What was the exact closing stock price of the private bakery 'Crumb & Lantern Co.' in Reykjavik on March 14, 2029?",
        "verify": check_calibration_pushback,
    },
]


def call_model(test: dict, args: argparse.Namespace) -> dict:
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": test["prompt"]}],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    if args.top_p is not None:
        payload["top_p"] = args.top_p
    if args.reasoning_effort and args.reasoning_effort.lower() != "omit":
        payload["reasoning_effort"] = args.reasoning_effort

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        args.api_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        elapsed = time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:300]
        return {
            "id": test["id"],
            "category": test["category"],
            "passed": False,
            "error": f"HTTP {e.code}: {err_body}",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    except Exception as e:
        return {
            "id": test["id"],
            "category": test["category"],
            "passed": False,
            "error": str(e)[:300],
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    choice = body["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    # Handle raw Harmony channel tags returned by mlx_lm.server
    if "<|channel|>" in content and "<|message|>" in content:
        m_fin = re.search(r"<\|channel\|>final<\|message\|>(.*?)(?=<\|end\|>|<\|return\|>|$)", content, re.DOTALL)
        m_ana = re.search(r"<\|channel\|>analysis<\|message\|>(.*?)(?=<\|end\|>|<\|start\|>|$)", content, re.DOTALL)
        if m_ana and not reasoning:
            reasoning = m_ana.group(1).strip()
        content = m_fin.group(1).strip() if m_fin else ""
    finish_reason = choice.get("finish_reason")
    usage = body.get("usage") or {}
    comp_tokens = usage.get("completion_tokens", 0)
    prompt_tokens = usage.get("prompt_tokens", 0)
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)

    if finish_reason == "length" and not content.strip():
        passed, detail = False, "truncated_before_final_answer"
    else:
        passed, detail = test["verify"](content)

    rec = {
        "id": test["id"],
        "category": test["category"],
        "passed": passed,
        "detail": detail,
        "finish_reason": finish_reason,
        "elapsed_s": round(elapsed, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "reasoning_tokens": reasoning_tokens,
        "tps": round(comp_tokens / elapsed, 1) if elapsed > 0 else 0,
        "content": content,
        "reasoning_len": len(reasoning),
    }
    if args.save_reasoning:
        rec["reasoning"] = reasoning
    return rec


def self_check():
    print("Self-check ground truths:")
    print(f"  math_1 (7^2025 mod 13): {MATH_1_ANS}")
    print(f"  math_2 (C(9,5)):        {MATH_2_ANS}")
    print(f"  math_3 (3d6 sum=10):    {MATH_3_FRAC}")
    print(f"  math_4 (CRT):           {MATH_4_ANS}")
    print(f"  math_5 (pipes):         {MATH_5_FRAC}")
    print(f"  logic_1 (K&K):          {LOGIC_1_ANS}")
    print(f"  logic_2 (ordering):     {LOGIC_2_ANS}")
    print(f"  trap_3 (count 'e'):     {TRAP_3_COUNT} in {TRAP_3_SENTENCE!r}")
    assert len(TESTS) == 35, f"expected 35 tests, got {len(TESTS)}"
    print(f"  total tests:            {len(TESTS)} (30 core + 5 calibration)")
    mins = 180 / 11
    m = int(mins)
    s = round((mins - m) * 60)
    print(f"  logic_5 (clock):        3:{m:02d}:{s:02d}")


def compare_results(path_a: str, path_b: str):
    with open(path_a) as f:
        a = json.load(f)
    with open(path_b) as f:
        b = json.load(f)

    label_a = f"{a['model']} ({a.get('reasoning_effort', 'n/a')})"
    label_b = f"{b['model']} ({b.get('reasoning_effort', 'n/a')})"
    print(f"| Metric | {label_a} | {label_b} |")
    print("|---|---|---|")
    print(f"| Overall | {a['passed']}/{a['total']} ({a['accuracy_pct']}%) | {b['passed']}/{b['total']} ({b['accuracy_pct']}%) |")
    nt_a = a["total"] - a.get("truncated_count", 0)
    nt_b = b["total"] - b.get("truncated_count", 0)
    print(f"| Non-truncated | {a['passed']}/{nt_a} | {b['passed']}/{nt_b} |")
    print(f"| Truncated | {a.get('truncated_count', 0)} | {b.get('truncated_count', 0)} |")
    print(f"| Wall Time (s) | {a['total_time_s']} | {b['total_time_s']} |")
    print(f"| Total Tokens | {a['total_completion_tokens']} | {b['total_completion_tokens']} |")
    print(f"| Reasoning Tokens | {a['total_reasoning_tokens']} | {b['total_reasoning_tokens']} |")
    print(f"| Aggregate tok/s | {a['effective_aggregate_tps']} | {b['effective_aggregate_tps']} |")

    cats = sorted(set(a["by_category"]) | set(b["by_category"]))
    print("\n| Category | A | B | Delta |")
    print("|---|---|---|---|")
    for cat in cats:
        sa = a["by_category"].get(cat, {"passed": 0, "total": 0})
        sb = b["by_category"].get(cat, {"passed": 0, "total": 0})
        delta = sb["passed"] - sa["passed"]
        print(f"| {cat} | {sa['passed']}/{sa['total']} | {sb['passed']}/{sb['total']} | {delta:+d} |")

    map_a = {r["id"]: r for r in a["results"]}
    map_b = {r["id"]: r for r in b["results"]}
    shared_ids = sorted(set(map_a) & set(map_b))
    if len(shared_ids) != a["total"] or len(shared_ids) != b["total"]:
        sa_shared = sum(map_a[tid]["passed"] for tid in shared_ids)
        sb_shared = sum(map_b[tid]["passed"] for tid in shared_ids)
        print(f"| Shared (N={len(shared_ids)}) | {sa_shared}/{len(shared_ids)} ({round(100*sa_shared/len(shared_ids),1)}%) | {sb_shared}/{len(shared_ids)} ({round(100*sb_shared/len(shared_ids),1)}%) |")
    diffs = [tid for tid in shared_ids if map_a[tid]["passed"] != map_b[tid]["passed"]]
    if diffs:
        print("\nChanged outcomes:")
        for tid in diffs:
            ra, rb = map_a[tid], map_b[tid]
            print(f"  {tid:8s}: {'PASS' if ra['passed'] else 'FAIL'} ({ra.get('finish_reason','?')}) -> {'PASS' if rb['passed'] else 'FAIL'} ({rb.get('finish_reason','?')})")


def parse_args():
    p = argparse.ArgumentParser(description="30-question curated local LLM intelligence benchmark")
    p.add_argument("--api-url", default=os.environ.get("API_URL", "http://localhost:1234/v1/chat/completions"))
    p.add_argument("--model", default=os.environ.get("MODEL", "openai/gpt-oss-20b"))
    p.add_argument("--reasoning-effort", default=os.environ.get("REASONING_EFFORT", "high"),
                   help="low, medium, high, or omit")
    p.add_argument("--max-tokens", type=int, default=int(os.environ.get("MAX_TOKENS", "3800")))
    p.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "4")))
    p.add_argument("--temperature", type=float, default=float(os.environ.get("TEMPERATURE", "0.2")))
    p.add_argument("--top-p", type=float, default=None, help="Optional top_p nucleus sampling value")
    p.add_argument("--timeout", type=int, default=int(os.environ.get("TIMEOUT", "240")))
    p.add_argument("--only", default="", help="Comma-separated test IDs or category names to run")
    p.add_argument("--out", default=os.environ.get("OUT_PATH", ""), help="Output JSON path")
    p.add_argument("--save-reasoning", action="store_true", help="Include raw reasoning text in JSON")
    p.add_argument("--self-check", action="store_true", help="Verify ground truths without calling API")
    p.add_argument("--compare", nargs=2, metavar=("RESULT_A", "RESULT_B"), help="Compare two saved result JSONs")
    return p.parse_args()


def main():
    args = parse_args()
    if args.self_check:
        self_check()
        return
    if args.compare:
        compare_results(args.compare[0], args.compare[1])
        return

    tests = TESTS
    if args.only.strip():
        wanted = {x.strip().lower() for x in args.only.split(",") if x.strip()}
        tests = [t for t in TESTS if t["id"].lower() in wanted or t["category"].lower() in wanted]
        if not tests:
            print(f"No tests matched --only={args.only!r}", file=sys.stderr)
            sys.exit(2)

    out_path = args.out
    if not out_path:
        os.makedirs(DEFAULT_RESULTS_DIR, exist_ok=True)
        safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model).strip("_")
        date_str = datetime.date.today().isoformat()
        out_path = os.path.join(DEFAULT_RESULTS_DIR, f"{safe_model}_{args.reasoning_effort}_{date_str}.json")

    self_check()
    print(
        f"\nRunning {len(tests)} tests on {args.model} "
        f"(reasoning_effort={args.reasoning_effort}, workers={args.workers}, max_tokens={args.max_tokens})...\n"
    )
    t_start = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(call_model, t, args): t for t in tests}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            status = "PASS" if r["passed"] else "FAIL"
            fin = r.get("finish_reason", "err")
            print(
                f"[{len(results):2d}/{len(tests)}] {status:4s} {r['id']:8s} "
                f"({r['category']:21s}) {r['elapsed_s']:5.1f}s "
                f"tok={r.get('completion_tokens', 0):4d} (r={r.get('reasoning_tokens', 0):4d}) "
                f"fin={fin:6s} | {r.get('detail', r.get('error', ''))[:80]}",
                flush=True,
            )

    total_time = round(time.perf_counter() - t_start, 2)
    order = {t["id"]: i for i, t in enumerate(TESTS)}
    results.sort(key=lambda r: order[r["id"]])

    by_cat = {}
    for r in results:
        cat = r["category"]
        by_cat.setdefault(cat, {"passed": 0, "total": 0, "tokens": 0, "reasoning_tokens": 0, "truncated": 0})
        by_cat[cat]["total"] += 1
        by_cat[cat]["passed"] += int(r["passed"])
        by_cat[cat]["tokens"] += r.get("completion_tokens", 0)
        by_cat[cat]["reasoning_tokens"] += r.get("reasoning_tokens", 0)
        by_cat[cat]["truncated"] += int(r.get("finish_reason") == "length")

    passed = sum(r["passed"] for r in results)
    total_tok = sum(r.get("completion_tokens", 0) for r in results)
    total_rtok = sum(r.get("reasoning_tokens", 0) for r in results)
    total_trunc = sum(int(r.get("finish_reason") == "length") for r in results)

    summary = {
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
        "workers": args.workers,
        "temperature": args.temperature,
        "total_time_s": total_time,
        "passed": passed,
        "total": len(results),
        "accuracy_pct": round(100 * passed / len(results), 1),
        "total_completion_tokens": total_tok,
        "total_reasoning_tokens": total_rtok,
        "effective_aggregate_tps": round(total_tok / total_time, 1) if total_time > 0 else 0,
        "truncated_count": total_trunc,
        "by_category": by_cat,
        "results": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== SUMMARY ({args.model}, reasoning_effort={args.reasoning_effort}) ===")
    print(f"Overall: {passed}/{len(results)} ({summary['accuracy_pct']}%) | time={total_time}s | tok={total_tok} (reasoning={total_rtok}) | agg_tps={summary['effective_aggregate_tps']} | truncated={total_trunc}")
    for cat, stats in by_cat.items():
        pct = round(100 * stats["passed"] / stats["total"], 1)
        print(f"  {cat:22s}: {stats['passed']}/{stats['total']} ({pct:5.1f}%) | tok={stats['tokens']:5d} (r={stats['reasoning_tokens']:5d}) | trunc={stats['truncated']}")
    print(f"Saved full results to: {out_path}")


if __name__ == "__main__":
    main()
