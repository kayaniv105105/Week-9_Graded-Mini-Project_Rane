# Mini-RAG Project Reflection

## 1. What worked

- Successfully loaded all five Sherlock Holmes story documents into the corpus.
- Implemented paragraph-aware chunking with a target chunk size of 1,000 characters and an overlap of 150 characters.
- Generated embeddings using OpenAI's `text-embedding-3-small` model.
- Successfully created a Qdrant collection and ingested all 44 chunks.
- Implemented semantic retrieval and answer generation using `gpt-4o-mini`.
- The system retrieved the expected source story for all five validation questions.
- The system answered questions across different stories, including questions involving character identities, events and investigation details.

## 2. What didn't work

- Retrieval sometimes returned chunks from unrelated stories, even when the expected story was successfully retrieved.
- Increasing the number of retrieved chunks improved some factual matches but also introduced additional irrelevant context.
- The fact-matching validation was sensitive to wording differences between generated answers and expected phrases.
- Validation results varied slightly across runs because the LLM did not always generate identical responses.
- The Irene Adler question initially achieved only 2/5 expected fact matches, despite the generated answer containing several relevant details.

## 3. What I'd change

- Experiment with more effective chunking strategies and retrieval parameters.
- Introduce metadata-based filtering to reduce irrelevant cross-document retrieval.
- Explore hybrid search combining semantic and keyword-based retrieval.
- Improve the validation approach to evaluate factual meaning rather than relying only on exact substring matching.
- Experiment with reranking retrieved chunks to improve the relevance of the context passed to the LLM.

## 4. One surprise

One interesting observation was that retrieving more chunks did not always improve answer quality. A larger retrieval context sometimes introduced unrelated information from other stories. I also noticed that an answer could be factually correct while receiving a lower validation score because the generated wording differed from the expected phrases. This highlighted the importance of evaluating both retrieval relevance and answer quality in a RAG pipeline.