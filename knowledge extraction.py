import json
import re

from groq import Groq


# Paste your real Groq API key between the quotes.
# It usually starts with: gsk_
API_KEY = "gsk"
MODEL = "llama-3.3-70b-versatile"
CHUNK_SIZE = 350
CHUNK_OVERLAP = 40


DOCUMENT = """
The Eiffel Tower, located in Paris, France, was constructed between 1887 and 1889 as the entrance arch to the 1889 World's Fair.
It was designed by Gustave Eiffel's engineering company and initially faced criticism from artists and intellectuals who considered it an eyesore.
Today, the Eiffel Tower is one of the most visited monuments in the world, attracting over 7 million visitors annually.
In 2015, special lighting systems were added to enhance its nighttime appearance and improve energy efficiency.
""".strip()


def fixed_size_chunk(text, chunk_size=CHUNK_SIZE):
    """Fixed-size chunking: split text by a fixed number of characters."""
    return [
        text[index : index + chunk_size].strip()
        for index in range(0, len(text), chunk_size)
        if text[index : index + chunk_size].strip()
    ]


def split_sentences_punctuation(text):
    """Sentence splitting using punctuation marks, like the provided document."""
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def recursive_chunk(text, max_chunk_size=180, separators=None, level=0):
    """Recursive chunking from the document: split again if chunks are too large."""
    if separators is None:
        separators = [r"(?<=[.!?]) +", r", +", r" +"]

    if len(text) <= max_chunk_size or level >= len(separators):
        return [text.strip()]

    pieces = re.split(separators[level], text)
    chunks = []
    current_chunk = ""

    for piece in pieces:
        test_chunk = f"{current_chunk} {piece}".strip()

        if len(test_chunk) <= max_chunk_size:
            current_chunk = test_chunk
        else:
            if current_chunk:
                chunks.extend(
                    recursive_chunk(
                        current_chunk,
                        max_chunk_size,
                        separators,
                        level + 1,
                    )
                )
            current_chunk = piece

    if current_chunk:
        chunks.extend(
            recursive_chunk(current_chunk, max_chunk_size, separators, level + 1)
        )

    return [chunk for chunk in chunks if chunk]


def guess_topic(sentence):
    sentence_lower = sentence.lower()

    if "constructed" in sentence_lower or "world's fair" in sentence_lower:
        return "construction and historical purpose"
    if "designed" in sentence_lower or "criticism" in sentence_lower:
        return "design and public reaction"
    if "visited" in sentence_lower or "visitors" in sentence_lower:
        return "tourism and popularity"
    if "lighting" in sentence_lower or "energy" in sentence_lower:
        return "modern improvements"

    return "general information"


def semantic_chunk(text):
    """Semantic chunking: group text by meaning/topic."""
    topic_groups = {}

    for sentence in split_sentences_punctuation(text):
        topic = guess_topic(sentence)
        topic_groups.setdefault(topic, []).append(sentence)

    chunks = []

    for index, (topic, sentences) in enumerate(topic_groups.items(), start=1):
        chunks.append(
            {
                "chunk_id": index,
                "topic": topic,
                "text": " ".join(sentences),
            }
        )

    return chunks


def content_aware_chunk(text):
    """Content-aware chunking: split paragraphs, bullet lists, and numbered lists."""
    chunks = []
    paragraphs = re.split(r"\n\n+", text)

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if not paragraph:
            continue

        if re.search(r"\n- +", paragraph):
            chunks.extend(re.split(r"\n- +", paragraph))
        elif re.search(r"\n\d+\. +", paragraph):
            chunks.extend(re.split(r"\n\d+\. +", paragraph))
        else:
            chunks.append(paragraph)

    return [chunk.strip() for chunk in chunks if chunk.strip()]


def metadata_based_chunk(text):
    """Metadata-based chunking: attach metadata labels to sentence chunks."""
    sentences = split_sentences_punctuation(text)
    metadata = [
        {
            "section": "Construction",
            "main_entity": "Eiffel Tower",
            "location": "Paris, France",
            "time_period": "1887-1889",
        },
        {
            "section": "Design and Reception",
            "main_entity": "Gustave Eiffel's engineering company",
            "location": "Paris, France",
            "time_period": "1889",
        },
        {
            "section": "Tourism",
            "main_entity": "Eiffel Tower",
            "location": "Paris, France",
            "time_period": "Today",
        },
        {
            "section": "Modernization",
            "main_entity": "Eiffel Tower",
            "location": "Paris, France",
            "time_period": "2015",
        },
    ]

    chunks = []

    for index, sentence in enumerate(sentences):
        chunk_metadata = metadata[index] if index < len(metadata) else {}
        chunks.append(
            {
                "chunk_id": index + 1,
                "metadata": chunk_metadata,
                "text": sentence,
            }
        )

    return chunks


def format_fixed_chunks(chunks):
    return [
        {
            "chunk_id": index + 1,
            "text": chunk,
        }
        for index, chunk in enumerate(chunks)
    ]


def build_prompt(strategy_name, strategy_details, chunks):
    chunks_json = json.dumps(chunks, indent=2, ensure_ascii=False)

    return f"""
You are doing knowledge extraction from a short document.

Splitting strategy used: {strategy_name}
Strategy details: {strategy_details}

Document chunks:
{chunks_json}

Tasks:
1. Extract the key facts: dates, places, people, numbers, and events.
2. Write a short summary of the document.

Return only valid JSON with this exact structure:
{{
  "splitting_strategy": {{
    "type": "{strategy_name}",
    "details": "{strategy_details}",
    "number_of_chunks": {len(chunks)}
  }},
  "chunks": [],
  "key_facts": {{
    "dates": [],
    "places": [],
    "people_or_organizations": [],
    "numbers": [],
    "events": []
  }},
  "summary": ""
}}
""".strip()


def call_groq(client, prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_completion_tokens=700,
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    return json.loads(content)


def extract_knowledge(client, strategy_name, strategy_details, chunks):
    prompt = build_prompt(strategy_name, strategy_details, chunks)
    return call_groq(client, prompt)


def run_all_splitting_strategies(document):
    client = Groq(api_key=API_KEY)

    fixed_chunks = format_fixed_chunks(fixed_size_chunk(document))
    semantic_chunks = semantic_chunk(document)
    metadata_chunks = metadata_based_chunk(document)

    strategies = [
        (
            "Fixed-size",
            f"Text is divided into chunks of {CHUNK_SIZE} characters.",
            fixed_chunks,
        ),
        (
            "Semantic",
            "Text is divided by complete ideas, using each sentence as one meaningful chunk.",
            semantic_chunks,
        ),
        (
            "Metadata-based",
            "Text is divided into labeled sections using metadata such as section, entity, location, and time period.",
            metadata_chunks,
        ),
    ]

    results = {}

    for strategy_name, strategy_details, chunks in strategies:
        results[strategy_name] = extract_knowledge(
            client,
            strategy_name,
            strategy_details,
            chunks,
        )

    return results


def main():
    if API_KEY == "PASTE_YOUR_GROQ_API_KEY_HERE":
        print("Please paste your real Groq API key on line 8 first.")
        print('Example: API_KEY = "gsk_your_real_key_here"')
        return

    result = run_all_splitting_strategies(DOCUMENT)

    print("Knowledge Extraction Results")
    print("=" * 40)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
