# Mini-RAG Project Reflection

## 1. What worked

- Successfully loaded all five Sherlock Holmes story documents into the corpus.
- Implemented paragraph-aware chunking and experimented with different chunk sizes and overlap configurations.
- Compared a 500-character target chunk size with 80-character overlap against a 1,000-character target chunk size with 150-character overlap. The former generated 89 chunks, while the latter generated 44 chunks.
- Selected the 1,000/150 configuration for the final implementation, resulting in a more compact collection of 44 chunks.
- Generated embeddings using OpenAI's `text-embedding-3-small` model (1,536 dimensions).
- Successfully created a Qdrant collection and ingested all 44 chunks.
- Implemented semantic retrieval and answer generation using `gpt-4o-mini`.
- Experimented with different retrieval values (`k = 3, 5, 8, 10`) to understand how the number of retrieved chunks affects answer quality. The final implementation uses `k = 10`.
- Achieved the expected source match for all five validation questions.
- The latest validation run achieved **23/25 (92%) fact matches**, with **5/5 correct source matches**.

## 2. What didn't work

- Vector retrieval sometimes returned chunks from unrelated stories, even when the expected story was ranked highly.
- Increasing the number of retrieved chunks did not consistently improve factual accuracy.
- Dominant-source filtering reduced irrelevant context but also removed potentially useful supporting information. In my experiment, validation performance decreased from 22/25 (88%) to 20/25 (80%).
- Hybrid retrieval combining vector similarity and keyword matching changed retrieval rankings but did not demonstrate a consistent improvement in overall answer accuracy.
- The fact-matching validation relied on exact substring matching, making it sensitive to wording differences and synonyms.
- LLM responses varied slightly across validation runs, even with temperature set to zero. Recent validation results varied between 22/25 (88%) and 23/25 (92%).
- The current citation implementation includes sources from retrieved chunks, which can result in unrelated stories appearing in the citations even when the expected source is correctly retrieved.

## 3. What I'd change

- Explore more effective chunking strategies and retrieval parameters to improve context relevance.
- Conduct controlled experiments comparing different chunk sizes and top-k values using the same questions and evaluation method.
- Experiment with more advanced hybrid retrieval and reranking techniques, with particular attention to factual accuracy rather than ranking scores alone.
- Improve the evaluation approach to measure semantic correctness instead of relying exclusively on exact substring matching.
- Improve citation selection so that citations identify only the chunks that directly support the generated answer.
- Explore metadata-based filtering where appropriate, while ensuring that relevant supporting evidence is not discarded.
- Investigate ways to improve answer completeness, especially for questions requiring multiple facts or a sequence of events.

## 4. One surprise

One interesting observation was that retrieving more chunks did not always improve answer quality. A larger retrieval context sometimes introduced unrelated information from other stories.

Another observation came from the chunking experiments. Changing the target chunk size from 500 to 1,000 characters, with different overlap settings, reduced the collection from 89 to 44 chunks. This demonstrated how chunking configuration can significantly affect the size of the vector collection.

I also experimented with dominant-source filtering and hybrid reranking. Although these approaches changed the retrieved context and ranking, they did not consistently improve factual accuracy. Dominant-source filtering, in particular, reduced the validation score from 88% to 80%.

Finally, I observed that an answer could be factually correct while receiving a lower validation score because its wording differed from the expected phrases. This highlighted the limitations of exact substring-based evaluation.

This project helped me understand that building a reliable RAG pipeline involves more than generating embeddings and retrieving similar documents. Chunking, retrieval relevance, context selection, answer generation, citation quality and evaluation all play important roles in the overall quality of a RAG system.