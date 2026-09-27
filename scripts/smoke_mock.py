"""Mock competition data in the real TSV layout, for an end-to-end CPU smoke test of the pipeline."""
import os
import sys

import numpy as np

rng = np.random.default_rng(1)
OUT = sys.argv[1]
W1 = ["Sri", "Metro", "Global", "Sam", "Shree", "Apex", "Blue", "Royal", "Sun", "Star", "Green", "Prime", "Delta",
      "Nova", "Crown", "Lotus", "Eagle", "Silver", "Golden", "Urban", "Coastal", "Summit", "Pioneer", "Vision"]
W2 = ["Services", "Trading", "Foods", "Systems", "Engineering", "Traders", "Textiles", "Motors", "Pharma", "Steel",
      "Electricals", "Logistics", "Builders", "Solutions", "Exports", "Agencies", "Industries", "Enterprises"]
LEG = {"us": ["LLC", "Inc", "Corp", ""], "india": ["Pvt Ltd", "Private Limited", "LLP", ""], "france": ["SARL", "SAS", "SA", ""]}
STREET = {"us": ["Main Street", "Oak Avenue", "Lakepointe Lane", "Park Road", "Elm Drive"],
          "india": ["MG Road", "Station Road", "Gandhi Nagar", "Nehru Street", "Ring Road"],
          "france": ["rue de la Paix", "avenue Victor Hugo", "boulevard Voltaire", "rue Lafayette", "allée des Roses"]}
CITY = {"us": ["Cypress, TX", "Austin, TX", "Denver, CO", "Miami, FL"], "india": ["Mumbai, Maharashtra",
        "Pune, Maharashtra", "Chennai, Tamil Nadu", "Delhi, Delhi"], "france": ["Paris", "Lyon", "Marseille", "Nantes"]}
CNAME = {"us": "US", "india": "India", "france": "France"}
ABBR = [("Street", "St"), ("Avenue", "Ave"), ("Road", "Rd"), ("Private Limited", "Pvt Ltd"), ("Lane", "Ln"),
        ("Drive", "Dr"), ("Services", "Svcs"), ("Limited", "Ltd"), ("avenue", "av"), ("boulevard", "bd")]


def business(c):
    name = f"{rng.choice(W1)} {rng.choice(W2)}"
    if rng.random() < 0.4:
        name = f"{rng.choice(W1)} {name}"
    leg = rng.choice(LEG[c])
    num = int(rng.integers(1, 20000))
    addr = f"{num} {rng.choice(STREET[c])}, {rng.choice(CITY[c])} {int(rng.integers(10000, 99999))}"
    if c == "france":
        addr = f"{num} {rng.choice(STREET[c])}, {int(rng.integers(10000, 95999))} {rng.choice(CITY[c])}"
    return f"{name} {leg}".strip(), addr


def noisy(name, addr):
    for a, b in ABBR:
        if rng.random() < 0.5:
            name, addr = name.replace(a, b), addr.replace(a, b)
    if rng.random() < 0.3:
        name = name.upper()
    if rng.random() < 0.2 and len(name) > 5:
        i = int(rng.integers(1, len(name) - 1))
        name = name[:i] + name[i + 1:]
    if rng.random() < 0.25:
        addr = ", ".join(addr.split(", ")[:-1])
    if rng.random() < 0.15:
        name = name + " | www." + name.split()[0].lower() + ".com"
    return name, addr


def decoy(name, addr):
    toks = addr.split(" ", 1)
    if rng.random() < 0.7 and toks[0].isdigit():
        addr = f"{int(toks[0]) + int(rng.integers(1, 26))} {toks[1]}"
    else:
        name = name.replace(name.split()[0], str(rng.choice(W1)), 1)
    return name, addr


def split(tag, spec, test_decoys):
    os.makedirs(f"{OUT}/{tag}", exist_ok=True)
    s1, s2, s3, gt = [], [], [], []
    n = {"S1": 0, "S2": 0, "S3": 0}

    def nid(p):
        n[p] += 1
        return f"{p}-{tag[:2]}{n[p]:06d}"
    for c, cnt in spec.items():
        for _ in range(cnt):
            name, addr = business(c)
            i1 = nid("S1")
            s1.append((i1, name, addr, CNAME[c]))
            k = 0 if rng.random() < 0.06 else int(rng.poisson(3.4)) + 1
            m = []
            for _ in range(k):
                src = "S2" if rng.random() < 0.5 else "S3"
                nn, aa = noisy(name, addr)
                i = nid(src)
                (s2 if src == "S2" else s3).append((i, nn, aa, CNAME[c]))
                m.append(i)
            gt.append((i1, ",".join(m)))
            for _ in range(int(rng.poisson(1.2))):           # unrelated distractors
                src = "S2" if rng.random() < 0.5 else "S3"
                nn, aa = business(c)
                (s2 if src == "S2" else s3).append((nid(src), nn, aa, CNAME[c]))
            if test_decoys and rng.random() < 0.9:          # test: near-copy decoys
                src = "S2" if rng.random() < 0.5 else "S3"
                nn, aa = decoy(*noisy(name, addr))
                (s2 if src == "S2" else s3).append((nid(src), nn, aa, CNAME[c]))
    for fn, rows in [("source1", s1), ("source2", s2), ("source3", s3)]:
        order = rng.permutation(len(rows))
        with open(f"{OUT}/{tag}/{tag}_{fn}.tsv", "w", encoding="utf-8") as f:
            f.write("entity_id\tbusiness_name\tbusiness_address\tcountry\n")
            for j in order:
                f.write("\t".join(rows[j]) + "\n")
    if tag == "train":
        with open(f"{OUT}/train/train_ground_truth.tsv", "w", encoding="utf-8") as f:
            f.write("source1_entity_id\tmatched_entity_ids\n")
            for a, b in gt:
                f.write(f"{a}\t{b}\n")
    print(tag, {k: v for k, v in n.items()}, "gt pairs", sum(len(b.split(",")) for _, b in gt if b))


split("train", {"us": 3500, "india": 2500}, test_decoys=False)
split("test", {"us": 800, "india": 700, "france": 500}, test_decoys=True)
