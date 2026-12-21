# Mini-RAG Project Reflection

## 1. What worked

- Successfully loaded all five Sherlock Holmes story documents into the corpus.
- Implemented paragraph-aware chunking with a target chunk size of 1,000 characters and an overlap of 150 characters.
- Generated embeddings using OpenAI's `text-embedding-3-small` model.
- Successfully created a Qdrant collection and ingested all 44 chunks.
- Implemented semantic retrieval and answer generation using `gpt-4o-mini`.
- Successfully retrieved the expected source story for all five validation questions.
- The system answered questions across different stories, including character identities, events, investigations and multi-step explanations.
- Improved the learner-question evaluation phrases to make substring-based fact matching more representative of the generated answers.

## 2. What didn't work

- Vector retrieval sometimes returned chunks from unrelated stories, even when the expected story was ranked highly.
- Increasing the number of retrieved chunks did not consistently improve factual accuracy.
- Dominant-source filtering reduced irrelevant context but also removed potentially useful supporting information, resulting in lower validation performance.
- Hybrid retrieval combining vector similarity and keyword matching improved some retrieval rankings but did not demonstrate an improvement in overall answer accuracy.
- The fact-matching validation relied on exact substring matching, making it sensitive to wording differences and synonyms.
- LLM responses varied slightly across validation runs, even with temperature set to zero.

## 3. What I'd change

- Explore more effective chunking strategies and retrieval parameters to improve context relevance.
- Experiment with more advanced hybrid retrieval and reranking techniques, with particular attention to factual accuracy rather than ranking scores alone.
- Improve the evaluation approach to measure semantic correctness instead of relying exclusively on exact substring matching.
- Explore metadata-based filtering where appropriate, while ensuring that relevant supporting evidence is not discarded.
- Investigate ways to improve answer completeness, especially for questions requiring multiple facts or a sequence of events.

## 4. One surprise

One interesting observation was that retrieving more chunks did not always improve answer quality. A larger retrieval context sometimes introduced unrelated information from other stories.

I also experimented with dominant-source filtering and hybrid reranking. Although these approaches changed the retrieved context and ranking, they did not consistently improve factual accuracy.

Another important observation was that an answer could be factually correct while receiving a lower validation score because its wording differed from the expected phrases.

This project helped me understand that building a reliable RAG pipeline involves more than generating embeddings and retrieving similar documents. Chunking, retrieval relevance, context selection, answer generation and evaluation all play important roles in the overall quality of a RAG system.