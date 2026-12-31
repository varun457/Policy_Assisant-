from pathlib import Path
import re, json
import truststore

truststore.inject_into_ssl()

import chromadb
import docx
from docx.table import Table
from docx.text.paragraph import Paragraph
from sentence_transformers import SentenceTransformer

DOC = next(
    (p for p in (Path("COC_WORD_FORMAT.docx"), Path("COC WORD FORMAT.docx")) if p.exists()),
    None,
)
OUT = Path("processed"); OUT.mkdir(exist_ok=True)
VECTOR_DIR = Path("vector_store")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "policy"
if DOC is None:
    raise SystemExit("Put COC_WORD_FORMAT.docx (or 'COC WORD FORMAT.docx') in this folder.")

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

def para_text(p):
    out = []
    for x in p.iter(W+"t", W+"tab", W+"br"):
        out.append(x.text or "" if x.tag == W+"t" else " ")
    return " ".join("".join(out).split())

def lines(cell):
    return [t for t in (para_text(p) for p in cell.iter(W+"p")) if t]

def part_of(h1, current):
    if h1.startswith("Table of Contents") or "Table of Contents" in h1: return "skip"
    if h1.startswith("Schedule of Benefits"): return "medical_schedule"
    if h1.startswith("Outpatient Prescription Drug") and "Schedule" in h1: return "drug_schedule"
    if h1.startswith("Newborn Enrollment"): return "amendment"
    if "Rider" in h1: return "rider"
    if h1.startswith("Certificate of Coverage United"): return "certificate"
    if h1.startswith("Language Assistance"): return "skip"
    if h1.startswith("Important Notices"): return "notices"
    if h1.startswith(("Certificate of Coverage", "Amendments, Riders")): return "skip"
    # "Section N" headings inside the amendment or a rider stay with it
    if current in ("amendment", "rider"): return current
    if h1.startswith(("Section ", "Introduction", "Your Resp", "Our Resp")): return "certificate"
    return current

NETS = ("Designated Network", "Out-of-Network", "Network")
chunks, costs, notes = [], [], {}
part, heads, buf = "skip", {}, []
state = {"service": None, "label": "", "network": ""}

def path():
    return " > ".join(heads[k] for k in sorted(heads))

def flush():
    if buf and part != "skip":
        chunks.append({"part": part, "section": path(), "text": "\n".join(buf)})
    buf.clear()

def medical_row(tcs):
    cols = [lines(c) for c in tcs]
    first = " ".join(cols[0])
    if first.startswith(("When Benefit limits", "Amounts which you", "Covered Health Care Service", "Additional Benefits Required")):
        return
    m = re.match(r"^(\d{1,2})\.\s+\S", first)
    if m and all(not c for c in cols[1:]):
        state.update(service=first, label="", network="")
        return
    if not state["service"]:
        return
    def add(label, network, you_pay, oop="", ded=""):
        costs.append({"service": state["service"], "detail": label, "network": network,
                      "you_pay": you_pay, "counts_to_oop_limit": oop, "deductible_applies": ded})
    if len(cols) == 4:
        label, cost, oop, ded = cols
        if label: state.update(label=" ".join(label))
        groups = []                      # one cell can hold two network tiers
        for line in cost:
            net = next((n for n in NETS if line.startswith(n)), None)
            if net:
                state["network"] = net
                groups.append([net, []]); line = line[len(net):].strip()
            elif not groups:
                groups.append([state["network"], []])
            if line: groups[-1][1].append(line)
        for net, vals in groups:
            if vals: add(state["label"], net, " ".join(vals), " ".join(oop), " ".join(ded))
    else:   # merged rows: prior authorization rules, limits, conditions
        text = "\n".join(l for c in cols for l in c)
        if not text: return
        notes.setdefault(state["service"], []).append(text)
        last = cols[-1]
        net = next((n for n in NETS if last and last[0].startswith(n)), None)
        if net:                          # a network tier written across merged cells
            state["network"] = net
            if len(last) > 1:
                add(state["label"], net, " ".join([last[0][len(net):].strip()] + last[1:]).strip())

d = docx.Document(str(DOC))
for el in d.element.body.iterchildren():
    if el.tag == W+"p":
        p = Paragraph(el, d); text = para_text(el)
        if not text: continue
        m = re.match(r"Heading (\d)", p.style.name)
        if m:
            flush()
            level = int(m.group(1))
            if level == 1:
                part = part_of(text, part); heads.clear()
            heads = {k: v for k, v in heads.items() if k < level}
            heads[level] = text
        else:
            buf.append(text)
    elif el.tag == W+"tbl" and part != "skip":
        rows = [r.tc_lst for r in Table(el, d)._tbl.tr_lst]
        if part == "medical_schedule" and any(" ".join(lines(c)) == "Covered Health Care Service" for r in rows for c in r):
            for r in rows: medical_row(r)
        else:
            buf.append("\n".join(" | ".join(" ".join(lines(c)) for c in r) for r in rows))
flush()

for service, n in notes.items():
    chunks.append({"part": "medical_schedule", "section": "Schedule of Benefits > " + service,
                   "text": "\n".join(n)})

for c in chunks:
    if c["part"] == "amendment":
        c["overrides"] = "Section 3: When Coverage Begins > Adding New Dependents"
    elif "Adding New Dependents" in c["section"] or ("When Coverage Begins" in c["section"] and "new Dependent child" in c["text"]):
        c["overridden_by"] = "Newborn Enrollment Period Amendment"

def split_long(c, limit=2000):
    """Keep chunks small; in Defined Terms, start a new chunk at each term."""
    is_terms = "Defined Terms" in c["section"]
    piece = ""
    for line in c["text"].split("\n"):
        new_term = is_terms and re.match(r"^[A-Z][^.]{1,70}? [-–] ", line)
        if piece and (new_term or len(piece) + len(line) > limit):
            yield {**c, "text": piece}; piece = ""
        piece = piece + "\n" + line if piece else line
    if piece: yield {**c, "text": piece}

chunks = [p for c in chunks for p in split_long(c)]

for c in chunks:
    if "Special Note Regarding Medicare" in c["section"] and "Medicare" not in c["text"]:
        c["section"] = "Schedule of Benefits > Payment Terms (deductible, out-of-pocket limit)"

for name, rows in (("chunks", chunks), ("costs", costs)):
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# Build combined document list for embedding and ChromaDB indexing
docs = list(chunks)
for r in costs:
    docs.append({
        "part": "cost",
        "section": "Schedule of Benefits > " + r["service"],
        "text": (
            f'{r["service"]}. {r["detail"]}. {r["network"]}: you pay {r["you_pay"]}. '
            f'Deductible applies: {r["deductible_applies"]}. '
            f'Counts to out-of-pocket limit: {r["counts_to_oop_limit"]}.'
        ),
    })

texts = [d["section"] + "\n" + d["text"] for d in docs]
embedder = SentenceTransformer(EMBED_MODEL)
embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)

client = chromadb.PersistentClient(path=str(VECTOR_DIR))
if COLLECTION_NAME in [getattr(c, "name", c) for c in client.list_collections()]:
    client.delete_collection(COLLECTION_NAME)
store = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
store.add(
    ids=[str(i) for i in range(len(docs))],
    documents=texts,
    embeddings=embeddings.tolist(),
    metadatas=[{"part": d["part"], "section": d["section"]} for d in docs],
)

print(f"{len(chunks)} chunks, {len(costs)} cost records, {store.count()} vectors stored in {VECTOR_DIR}/")
