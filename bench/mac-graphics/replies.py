"""The same three prompts read by a Mac's processor and with its graphics allowed; the words of both replies, and who read what."""
import json, os, re, subprocess, sys

model = sys.argv[1]
doc = open("ARCHITECTURE.md").read()
code = open("kv_cache.rs").read()
town = (
    "The harbour town of Ellenby lies on the north bank of the river Tarn. Its lighthouse was built in 1843 by Agnes Holm, "
    "who also drew the plans of the fish market. The ferry to Skarra leaves at twenty past six every morning, and its captain "
    "is called Tobias Wren. The baker, Ines Calloway, opens her shop on Fern Street at five. Every second Sunday in May the "
    "town keeps the Feast of Lanterns, when four hundred paper boats are set upon the water. "
)
filler = "The fishing boats came home slowly while the gulls turned above the quay and the nets dried on the long stone wall. "
prompts = {
    "document": "Summarise the following document in three short paragraphs.\n\n" + doc[:8500],
    "questions": filler * 20 + town + filler * 20
    + "\n\nAnswer each question in one short line, from the text above. 1. Who built the lighthouse, and in which year? "
    "2. What is the ferry's captain called? 3. When does the ferry to Skarra leave? 4. Where is the baker's shop? "
    "5. How many paper boats are set upon the water?",
    "code": "Explain what this Rust code does, and name its main types.\n\n```rust\n" + code[:7000] + "\n```",
}
right = ["Holm", "1843", "Wren", "six", "Fern", "hundred"]
out = open("replies.jsonl", "w")
for name, prompt in prompts.items():
    got = {}
    for graphics in ("any", "0"):
        env = dict(os.environ, SWARMLLM_APPLE_GRAPHICS=graphics, RUST_LOG="info")
        p = subprocess.run(
            ["./swarmllm", "-d", os.getcwd() + "/data", "--gpu-layers", "0", "-m", "m.gguf", "test-split",
             "--prompt-chunk", "512", "--max-tokens", "200", "--prompt", prompt],
            env=env, capture_output=True, timeout=1500)
        plain = lambda b: re.sub(r"\x1b\[[0-9;]*m", "", b.decode("utf-8", "replace"))
        said = plain(p.stdout) + plain(p.stderr)
        # A log line may stand in the middle of the reply, which is written word by word.
        text = re.sub(r"\d{4}-\d\d-\d\dT[\d:.]+Z +(?:INFO|WARN|ERROR|DEBUG).*?\n", "", plain(p.stdout))
        err = plain(p.stderr)
        if p.returncode:
            print(text[-2000:], err[-2000:])
            sys.exit(f"{model} {name} graphics={graphics}: exit {p.returncode}")
        ids = json.loads(re.search(r"^Token IDs: (\[.*\])$", text, re.M).group(1))
        asked = json.loads(re.search(r"^Prompt tokens \(\d+\): (\[.*\])$", text, re.M).group(1))
        words = re.search(r"Generated: (.*?)\nDecode: ", text, re.S).group(1)
        read = re.findall(r"A prompt was read: .*", said)
        faults = re.findall(r".*(?:did not answer right|stay on the processor).*", said)
        got[graphics] = ids
        out.write(json.dumps({"model": model, "prompt": name, "graphics": graphics, "prompt_ids": asked, "ids": ids,
                              "content": words, "read": read, "faults": faults}) + "\n")
        out.flush()
        prefill = re.findall(r"^Prompt: .*", text, re.M)
        print(f"{model} {name} graphics={graphics}: {len(asked)} tokens read, {len(ids)} written; {' '.join(prefill)[:160]}")
        for line in read + faults:
            print("   ", line[:260])
        if name == "questions":
            print("    right answers in it:", [r for r in right if r in words])
    a, b = got["any"], got["0"]
    at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    same = a == b
    print(f"==> {model} {name}: " + ("THE SAME WORDS" if same else f"DIFFERENT from word {at if at is not None else min(len(a), len(b))} on"))
