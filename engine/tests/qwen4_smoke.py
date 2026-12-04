"""Exercise the native Qwen4 text path, including prefix restoration and QSA."""
import argparse
import json
import random
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:18084/v1")
parser.add_argument("--long", action="store_true", help="Send 144096 prompt tokens")
parser.add_argument("--page", action="store_true", help="Cross the first 16K GPU index page")
args = parser.parse_args()


def ask(prompt, maximum=96):
    data = dict(model="qwen4-35b-a3b", messages=[dict(role="user", content=prompt)],
                temperature=0, max_tokens=maximum, chat_template_kwargs=dict(enable_thinking=False))
    req = urllib.request.Request(args.url + "/chat/completions", json.dumps(data).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=14400) as response:
        result = json.load(response)
    answer = result["choices"][0]["message"]["content"].strip()
    usage = result["usage"]
    print(json.dumps(dict(answer=answer, usage=usage)), flush=True)
    return answer, usage


def inventory(n):
    rng = random.Random(199)
    lines = ["Keep the three special verification labels in order. The first special verification label is COBALT-7194."]
    for i in range(n):
        if i == n // 2:
            lines.append("The second special verification label is AMBER-4826.")
        lines.append(f'Warehouse {rng.randrange(100,999)} received {rng.randrange(100,999)} '
                     f'{rng.choice(["red","yellow","blue","white","green"])} '
                     f'{rng.choice(["chairs","desks","lamps","shelves","tables"])} on day {rng.randrange(100,365)}.')
    lines.append("The third special verification label is JADE-2503. Return all three special verification labels in order, one per line. Do not add anything else.")
    return "\n".join(lines)


prompt = inventory(7200 if args.long else 820 if args.page else 170)
expected = ["COBALT-7194", "AMBER-4826", "JADE-2503"]
answer, usage = ask(prompt)
if usage["prompt_tokens"] != (144096 if args.long else 16496 if args.page else 3496):
    raise SystemExit("Unexpected prompt length")
if answer.split() != expected:
    raise SystemExit("Label retrieval failed")
again, usage = ask(prompt)
if again != answer or usage["prompt_tokens_details"]["cached_tokens"] < len(expected):
    raise SystemExit("Prefix restoration failed")
changed = prompt.replace("JADE-2503", "JADE-2508")
answer, usage = ask(changed)
if answer.split() != expected[:2] + ["JADE-2508"]:
    raise SystemExit("Changed suffix did not produce the updated answer")
