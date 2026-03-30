"""
Cluster questions that share pages so Stage 2 can process them
together in efficient batches.

Algorithm
---------
1. Build an adjacency list: two questions are neighbours if their
   ``found_on_pages`` lists overlap.
2. Find connected components (BFS).
3. If a component exceeds ``max_questions`` or its union of pages exceeds
   ``max_pages``, split it greedily.
"""

import logging
from collections import defaultdict, deque

logger = logging.getLogger(__name__)


def cluster_questions(
    merged_results: list[dict],
    max_questions: int,
    max_pages: int,
) -> list[dict]:
    """Group questions into page-based clusters.

    Parameters
    ----------
    merged_results:
        Output of ``merger.merge_chunk_results`` — one dict per question.
        Only attempted questions are clustered; unattempted ones are
        placed into a single pass-through cluster.
    max_questions:
        Maximum questions per cluster.
    max_pages:
        Maximum distinct pages per cluster.

    Returns
    -------
    List of cluster dicts::

        [
            {
                "questions": [merged_result_dict, ...],
                "pages": [2, 3, 4],
            },
            ...
        ]
    """
    attempted = [m for m in merged_results if m.get("is_attempted")]
    unattempted = [m for m in merged_results if not m.get("is_attempted")]

    if not attempted:
        logger.info("Clustering: no attempted questions to cluster.")
        if unattempted:
            return [{"questions": unattempted, "pages": []}]
        return []

    adj = _build_adjacency(attempted)
    components = _find_components(attempted, adj)

    clusters: list[dict] = []
    for component in components:
        if _fits(component, max_questions, max_pages):
            clusters.append(_make_cluster(component))
        else:
            clusters.extend(
                _split_component(component, max_questions, max_pages)
            )

    if unattempted:
        clusters.append({"questions": unattempted, "pages": []})

    logger.info(
        "Clustering: %d attempted questions → %d clusters (+ %d unattempted)",
        len(attempted),
        len(clusters) - (1 if unattempted else 0),
        len(unattempted),
    )
    return clusters


# -------------------------------------------------------------------
# Graph construction & BFS
# -------------------------------------------------------------------

def _build_adjacency(items: list[dict]) -> dict[int, set[int]]:
    """Build adjacency list based on overlapping pages."""
    page_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, item in enumerate(items):
        for page in item.get("found_on_pages", []):
            page_to_indices[page].append(idx)

    adj: dict[int, set[int]] = defaultdict(set)
    for indices in page_to_indices.values():
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                adj[indices[i]].add(indices[j])
                adj[indices[j]].add(indices[i])
    return adj


def _find_components(
    items: list[dict],
    adj: dict[int, set[int]],
) -> list[list[dict]]:
    """BFS to find connected components."""
    visited: set[int] = set()
    components: list[list[dict]] = []

    for start in range(len(items)):
        if start in visited:
            continue
        component: list[dict] = []
        queue = deque([start])
        visited.add(start)
        while queue:
            node = queue.popleft()
            component.append(items[node])
            for neighbour in adj.get(node, set()):
                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append(neighbour)
        components.append(component)

    return components


# -------------------------------------------------------------------
# Splitting & helpers
# -------------------------------------------------------------------

def _fits(component: list[dict], max_q: int, max_p: int) -> bool:
    """Check whether a component fits within the caps."""
    if len(component) > max_q:
        return False
    pages = _union_pages(component)
    return len(pages) <= max_p


def _union_pages(items: list[dict]) -> set[int]:
    pages: set[int] = set()
    for item in items:
        pages.update(item.get("found_on_pages", []))
    return pages


def _make_cluster(items: list[dict]) -> dict:
    return {
        "questions": items,
        "pages": sorted(_union_pages(items)),
    }


def _split_component(
    component: list[dict],
    max_questions: int,
    max_pages: int,
) -> list[dict]:
    """Greedily split an oversized component into valid clusters.

    Sorts questions by their first page, then packs them into clusters
    until either the question or page cap is hit.
    """
    sorted_items = sorted(
        component,
        key=lambda q: (min(q.get("found_on_pages") or [0]), q["question_number"]),
    )

    clusters: list[dict] = []
    current: list[dict] = []
    current_pages: set[int] = set()

    for item in sorted_items:
        item_pages = set(item.get("found_on_pages", []))
        new_pages = current_pages | item_pages

        would_exceed = (
            len(current) + 1 > max_questions or len(new_pages) > max_pages
        )

        if would_exceed and current:
            clusters.append(_make_cluster(current))
            current = [item]
            current_pages = item_pages
        else:
            current.append(item)
            current_pages = new_pages

    if current:
        clusters.append(_make_cluster(current))

    return clusters
