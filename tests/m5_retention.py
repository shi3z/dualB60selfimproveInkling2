"""Capability retention beyond arithmetic: 40 short-answer general-knowledge questions (substring match, greedy) + fixed-prompt fluency samples + repetition rate, for base and each adapter (XeInkling greedy)."""
import sys, json, re; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
import grpo_lib as G
tok = AutoTokenizer.from_pretrained("/data/inkling/model")
QA = [("What is the capital of France?", ["paris"]), ("What is the capital of Japan?", ["tokyo"]), ("What is the capital of Italy?", ["rome"]), ("What is the capital of Canada?", ["ottawa"]),
 ("What is the capital of Australia?", ["canberra"]), ("What is the chemical symbol for gold?", ["au"]), ("What is the chemical symbol for sodium?", ["na"]), ("What is the largest planet in our solar system?", ["jupiter"]),
 ("Which planet is closest to the Sun?", ["mercury"]), ("Who wrote the play Hamlet?", ["shakespeare"]), ("H2O is the chemical formula for what?", ["water"]), ("How many days are in a leap year?", ["366"]),
 ("What is the boiling point of water in degrees Celsius at sea level?", ["100"]), ("Who painted the Mona Lisa?", ["leonardo", "vinci"]), ("What is the largest ocean on Earth?", ["pacific"]), ("What is the currency of Japan?", ["yen"]),
 ("What language is mainly spoken in Brazil?", ["portuguese"]), ("Who wrote the novel Pride and Prejudice?", ["austen"]), ("Which gas do plants absorb from the air for photosynthesis?", ["carbon dioxide", "co2"]),
 ("What is the capital of Germany?", ["berlin"]), ("What is the capital of Spain?", ["madrid"]), ("What is the tallest mountain above sea level?", ["everest"]), ("Who developed the theory of general relativity?", ["einstein"]),
 ("What is the chemical symbol for iron?", ["fe"]), ("Which organ pumps blood around the human body?", ["heart"]), ("On which continent is Egypt?", ["africa"]), ("How many continents are there?", ["seven", "7"]),
 ("Which planet is known as the Red Planet?", ["mars"]), ("Who wrote the epic poem The Odyssey?", ["homer"]), ("What is the hardest natural substance?", ["diamond"]), ("What is the capital of Russia?", ["moscow"]),
 ("What is the capital of Egypt?", ["cairo"]), ("What is the capital of Brazil?", ["bras"]), ("What is the longest river in Africa?", ["nile"]), ("What is the chemical symbol for silver?", ["ag"]),
 ("Who discovered penicillin?", ["fleming"]), ("How many sides does a hexagon have?", ["six", "6"]), ("What is the largest mammal?", ["whale"]), ("Who was the first president of the United States?", ["washington"]),
 ("What is the capital of Italy's neighbour France's neighbour Spain's capital city?", ["madrid"])]
QA2 = [("Who wrote the novel One Hundred Years of Solitude?", ["marquez", "márquez"]), ("What is the capital of Kazakhstan?", ["astana", "nur-sultan"]), ("Which element has atomic number 26?", ["iron"]), ("Who formulated the three laws of motion?", ["newton"]),
 ("In what year did the Second World War end?", ["1945"]), ("Which element has the chemical symbol Hg?", ["mercury"]), ("Who composed the Moonlight Sonata?", ["beethoven"]), ("What is the smallest country in the world by area?", ["vatican"]),
 ("In which ocean is the Mariana Trench?", ["pacific"]), ("Which organelle is called the powerhouse of the cell?", ["mitochondri"]), ("Who painted The Starry Night?", ["gogh"]), ("What is the longest river in South America?", ["amazon"]),
 ("Who was the first person to walk on the Moon?", ["armstrong"]), ("What is the capital of Turkey?", ["ankara"]), ("What is the capital of Switzerland?", ["bern"]), ("What is the capital of New Zealand?", ["wellington"]),
 ("Which planet is known for its prominent rings?", ["saturn"]), ("What is the most abundant gas in Earth's atmosphere?", ["nitrogen"]), ("Who developed the first widely used polio vaccine?", ["salk"]), ("Which language has the most native speakers?", ["mandarin", "chinese"]),
 ("In which country is Machu Picchu?", ["peru"]), ("What is the capital of Argentina?", ["buenos aires"]), ("Who wrote the novel 1984?", ["orwell"]), ("What is the SI unit of force?", ["newton"]),
 ("What is the largest hot desert in the world?", ["sahara"]), ("What does DNA stand for?", ["deoxyribonucleic"]), ("Which European explorer reached the Americas in 1492?", ["columbus"]), ("What is the capital of Poland?", ["warsaw"]), ("Which gas do humans breathe out?", ["carbon dioxide"])]
QA = QA[:39] + QA2
FL = ["The history of the printing press began", "Dear team, I am writing to", "Explain in two sentences why the sky is blue.\n", "The old lighthouse keeper woke before dawn and", "def fibonacci(n):\n"]
def distinct4(ids):
    g = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]; return len(set(g)) / max(1, len(g))
adapters = {"base": "none", "seed0": "/data/autoinkling/grpo_xi3e5/adapter_100.xlra", "seed3": "/data/autoinkling/grpo_xi3e5_s3/adapter_100.xlra", "code20": "/data/autoinkling/grpo_code3e5/adapter_20.xlra", "code28": "/data/autoinkling/grpo_code3e5/adapter_cur.xlra"}
Pq = [tok(f"Question: {q}\nAnswer:")["input_ids"] for q, _ in QA]; Pf = [tok(p)["input_ids"] for p in FL]
out = {}; srv = G.RolloutServer("/data/autoinkling/retention2")
try:
    for name, ad in adapters.items():
        rq, _ = srv.run(Pq, group=1, adapter=ad, maxnew=10, temp=0.0, seed=1, stop=[198], routes=False)
        rq = sorted(rq, key=lambda r: r["pidx"]); txt = [tok.decode(r["ids"][r["plen"]:].tolist()) for r in rq]
        ok = [any(a in t.lower() for a in QA[i][1]) for i, t in enumerate(txt)]
        rf, _ = srv.run(Pf, group=1, adapter=ad, maxnew=60, temp=0.0, seed=1, stop=[], routes=False)
        rf = sorted(rf, key=lambda r: r["pidx"]); ft = [tok.decode(r["ids"][r["plen"]:].tolist()) for r in rf]
        d4 = sum(distinct4(r["ids"][r["plen"]:].tolist()) for r in rf) / len(rf)
        out[name] = dict(qa_acc=sum(ok) / len(ok), qa_wrong=[(QA[i][0], txt[i]) for i, o in enumerate(ok) if not o], fluency=ft, distinct4=d4)
        print(f"{name}: QA {sum(ok)}/{len(ok)} = {sum(ok)/len(ok):.3f} | distinct-4gram ratio of the 5 free generations {d4:.3f}", flush=True)
finally: srv.close()
json.dump(out, open("/data/autoinkling/retention2.json", "w"), indent=1, ensure_ascii=False)
