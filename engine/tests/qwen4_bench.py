"""Short local Qwen4 benchmark. Repeat on a fresh server to compare greedy hashes."""
import argparse
import hashlib
import json
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--mixed", action="store_true", help="Prose and code, greedy then sampled")
parser.add_argument("--url", default="http://127.0.0.1:18084/v1")
args = parser.parse_args()


def run(prompt, count, temperature):
    body = dict(model="qwen4-35b-a3b", messages=[dict(role="user", content=prompt)],
                temperature=temperature, max_tokens=count,
                chat_template_kwargs=dict(enable_thinking=False))
    request = urllib.request.Request(args.url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=20) as response:
        result = json.load(response)
    answer = result["choices"][0]["message"]["content"]
    usage = result["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    print(json.dumps(dict(prompt=usage["prompt_tokens"], cached=cached, output=usage["completion_tokens"],
                          temperature=temperature, input_tps=round((usage["prompt_tokens"]-cached)*1000/usage["prompt_ms"], 1),
                          output_tps=usage["response_token/s"], prompt_ms=usage["prompt_ms"],
                          output_ms=usage["response_ms"], sha256=hashlib.sha256(answer.encode()).hexdigest(),
                          sample=answer[:80])), flush=True)


start = time.monotonic()
if args.mixed:
    for temp in [0, 0.7]:
        for text in ["Explicá en español cómo funciona el índice de una base de datos y cuándo conviene usarlo. Incluí dos ejemplos.",
                     "Implement a Python LRU cache without external packages, explain the complexity and include tests.",
                     "Escribí un cuento de misterio ambientado en la costa de Uruguay con un final inesperado."]:
            run(str(temp) + " " + text, 112, temp)
else:
    for i in range(7):
        if time.monotonic() - start > 16:
            break
        rows = "".join(f"Item {j+1000+i*100}: {j*7%97} red chairs, {j*13%83} blue desks.\n" for j in range(55))
        run(str(i) + "\n" + rows + "Write a Python function to parse this inventory. Return only code.", 64, 0)
