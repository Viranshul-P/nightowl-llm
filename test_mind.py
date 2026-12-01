"""Offline checks for mind.py, no model or GPU needed:  .venv\\Scripts\\python test_mind.py"""
import mind


def test():
    # answers match on whole words only, so "C" (carbon) doesn't match any text containing a c
    assert mind.matches("The symbol is C.", "C") and not mind.matches("Calcium", "C")
    assert mind.matches("37 + 48 = 85", "85") and not mind.matches("185", "85")
    assert mind.matches("12,400.", "about 12,400 people") and mind.matches("It is Paris. Yes", "Paris")
    assert not mind.matches("Mount Everest", "Mount Oskel")

    # only Q&A grounded in the source survive; questions about "the passage" are dropped
    src = "Velmora's capital is Tarsin. It has 12,400 people."
    qa = mind.parse_qa("Q: What is Velmora's capital?\nA: Tarsin\nQ: Who rules Velmora?\nA: Queen Ilse\n"
                       "Q: What does the passage say?\nA: Tarsin\nQ: How many people live in Velmora?\nA: 12,400")
    assert mind.grounded(qa, src) == [("What is Velmora's capital?", "Tarsin"), ("How many people live in Velmora?", "12,400")]

    # the sandbox runs plain programs and refuses anything that can touch the system
    assert mind.execute("def f(x):\n    return x * 2\nprint(f(21))") == "42"
    for bad in ["import os\nprint(os.getcwd())", "print(open('x').read())", "print(().__class__)",
                "while True: pass", "print(eval('1+1'))", "from subprocess import run"]:
        assert mind.execute(bad) is None, bad
    assert mind.execute("import math\nprint(math.factorial(5))") == "120"

    assert mind.answer_of("step 1...\nAnswer: `[1, 2]`") == "[1, 2]"
    assert mind.chunk("a" * 400 + "\n\n" + "b" * 400 + "\n\n" + "c") == ["a" * 400, "b" * 400 + "\n\nc"]

    # the gate keeps learning, refuses forgetting
    b = {"new": 0.0, "old": 0.9, "probes": 1.0, "skill": None}
    assert mind.decide(b, {**b, "new": 0.7})[0]
    assert not mind.decide(b, {**b, "new": 0.7, "probes": 0.9})[0]
    assert not mind.decide(b, {**b, "new": 0.7, "old": 0.7})[0]
    assert not mind.decide(b, {**b, "new": 0.1})[0]
    print("all checks passed")


if __name__ == "__main__":
    test()
