"""Évaluation : exécute des questions de test et génère evaluation.md / evaluation.csv
(tableau d'évaluation pour la fiche-réponse + calibrage du seuil MIN_SCORE)."""
import csv
from rag_pipeline import answer_question, MIN_SCORE, TOP_K

# (type, question, réponse attendue)
TESTS = [
    ("Simple (EN)", "How many attention heads does the base Transformer model use?", "8 têtes (attention.pdf)"),
    ("Simple (EN)", "What BLEU score does the big Transformer reach on WMT 2014 English-to-German?", "28.4 (attention.pdf)"),
    ("Simple (FR)", "Quel modèle est utilisé comme générateur dans RAG ?", "BART (rag_lewis.pdf)"),
    ("Simple (FR)", "Quelles sont les deux formulations proposées pour RAG ?", "RAG-Sequence et RAG-Token (rag_lewis.pdf)"),
    ("Simple (FR)", "Quelle architecture SBERT utilise-t-il pour produire des embeddings de phrases ?", "Réseaux siamois/triplet avec pooling (sbert.pdf)"),
    ("Chiffre (EN)", "How long does BERT need to find the most similar pair among 10,000 sentences compared to SBERT?", "~65 heures vs ~5 secondes (sbert.pdf)"),
    ("Multi-documents (FR)", "Comment RAG récupère-t-il les documents, et quel type de modèle SBERT propose-t-il pour la recherche sémantique ?", "DPR (rag_lewis) + bi-encodeur siamois (sbert)"),
    ("Hors corpus (FR)", "Quelle est la capitale de la Tunisie ?", "Refus : information insuffisante"),
    ("Hors corpus (EN)", "Who won the 2022 FIFA World Cup?", "Refus : information insuffisante"),
    ("Hors corpus (FR)", "Combien de paramètres possède GPT-4 ?", "Refus : information insuffisante"),
]

rows = []
for typ, q, expected in TESTS:
    r = answer_question(q, TOP_K)
    top = max((c["score"] for c in r["chunks"]), default=0.0)
    rows.append({
        "type": typ, "question": q, "attendu": expected,
        "score_top1": f"{top:.3f}", "refus": "oui" if r["refused"] else "non",
        "sources": "; ".join(f"{s} p.{p}" for s, p in r["sources"]),
        "reponse": r["answer"].replace("\n", " "),
        "correct (à remplir)": "",
    })
    print(f"[{typ}] top1={top:.3f} refus={r['refused']} | {q}")

with open("evaluation.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

with open("evaluation.md", "w", encoding="utf-8") as f:
    f.write(f"Seuil MIN_SCORE = {MIN_SCORE}, Top-k = {TOP_K}\n\n")
    f.write("| Type | Question | Attendu | Score top-1 | Refus | Sources | Réponse | Correct ? |\n|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['type']} | {r['question']} | {r['attendu']} | {r['score_top1']} | {r['refus']} | "
                f"{r['sources']} | {r['reponse'][:200].replace('|', '/')} | |\n")
print("\nRésultats écrits dans evaluation.md et evaluation.csv")
