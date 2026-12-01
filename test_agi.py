"""Offline checks for agi.py, no model needed:  python test_agi.py"""
import builtins, pathlib, tempfile

import agi


def test():
    d = pathlib.Path(tempfile.mkdtemp())
    agi.MEMORY = d / "memory.md"

    # tool schemas come straight from the function signatures
    s = agi.schema(agi.run)["function"]["parameters"]
    assert s["required"] == ["command"] and s["properties"]["timeout"]["type"] == "integer"

    # file tools round-trip; bad calls come back as text the model can act on
    agi.always.add("write_file")
    assert "wrote 2 chars" in agi.call_tool("write_file", {"path": str(d / "a" / "x.txt"), "content": "hi"})
    assert agi.call_tool("read_file", {"path": str(d / "a" / "x.txt")}) == "hi"
    assert "x.txt  (2 bytes)" in agi.call_tool("list_dir", {"path": str(d / "a")})
    assert agi.call_tool("nope", {}).startswith("No tool named nope")
    assert agi.call_tool("read_file", {"path": str(d / "missing")}).startswith("Error: FileNotFoundError")

    # a refusal reaches the model together with the user's reason
    builtins.input = lambda *_: "no, use dir instead"
    assert agi.call_tool("run", {"command": "echo hi"}) == "The user did not allow this. no, use dir instead"
    builtins.input = lambda *_: "a"
    assert agi.call_tool("run", {"command": "echo hi"}) == "[exit 0]\nhi" and "run" in agi.always
    assert "more chars cut" in agi.call_tool("run", {"command": "'x' * 9000"})

    # memory persists into the next session's system prompt
    agi.call_tool("remember", {"fact": "likes tea"})
    assert "- likes tea" in agi.system_prompt()

    # Ollama web search results are read in its documented shape
    class Reply:
        status_code = 200
        def json(self): return {"results": [{"title": "T", "url": "https://u", "content": "C"}]}
    post, agi.requests.post = agi.requests.post, lambda *a, **k: Reply()
    assert agi.web_search("q") == "T\nhttps://u\nC"
    agi.requests.post = post

    # fit keeps the system prompt and stays inside the budget
    msgs = [{"role": "system", "content": "S"}] + [{"role": "tool", "content": "y" * 10000} for _ in range(10)]
    agi.fit(msgs)
    assert msgs[0]["content"] == "S" and sum(len(m["content"]) for m in msgs) <= agi.CTX * 2
    print("all checks passed")


if __name__ == "__main__":
    test()
