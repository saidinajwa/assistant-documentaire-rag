"""Exécute les étapes 1 à 5 avec affichage des résultats intermédiaires (pour les captures)."""
from rag_pipeline import *

pages = load_documents()
print("\n=== Documents chargés ===")
for src in sorted({p["source"] for p in pages}):
    print(f"- {src} : {sum(1 for p in pages if p['source'] == src)} pages")
print("Total pages :", len(pages))

print("\n=== Extrait AVANT nettoyage ===\n", pages[2]["text"][:500])
pages = preprocess_pages(pages)
print("\n=== Extrait APRÈS nettoyage ===\n", pages[2]["text"][:500])

chunks = chunk_documents(pages)
print(f"\n=== Chunking : size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP} (caractères) -> {len(chunks)} chunks ===")
for c in chunks[:2]:
    print("\nID:", c["id"], "| Metadata:", c["metadata"], "\n", c["text"][:400])

# Vérification : aucun chunk ne doit dépasser la longueur max du modèle d'embedding (sinon texte tronqué)
emb = get_embedder()
max_len = emb.max_seq_length
lens = [len(emb.tokenizer.encode(c["text"], add_special_tokens=True)) for c in chunks]
over = sum(1 for n in lens if n > max_len)
print(f"\n=== Tokens par chunk : moyenne {sum(lens)/len(lens):.0f}, max {max(lens)} (limite modèle = {max_len}) "
      f"-> {over} chunk(s) tronqué(s) ===")

n, dim = build_index(chunks)
print(f"\n=== Indexation : {n} vecteurs, dimension {dim}, modèle {EMBED_MODEL}, Chroma/HNSW cosinus ===")
