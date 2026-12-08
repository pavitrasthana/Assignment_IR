"""
Dictionary search with a Binary Search Tree (BST) and a B-Tree.

Both trees store the dictionary of index terms. Each key points to the
term's postings list, so a lookup can be measured in two ways:

    Query search time  - time to locate the term in the dictionary
    Retrieval time     - time to locate the term AND fetch its documents

The BST is unbalanced. If terms are inserted in alphabetical order it
degenerates into a linked list (height = number of terms), which shows
why balanced, wide trees such as the B-Tree are used for dictionaries.
"""

import random
import statistics
import time


# --------------------------------------------------
# 1. BINARY SEARCH TREE
# --------------------------------------------------

class BSTNode:

    __slots__ = ("key", "value", "left", "right")

    def __init__(self, key, value):

        self.key = key
        self.value = value
        self.left = None
        self.right = None


class BinarySearchTree:

    def __init__(self):

        self.root = None
        self.size = 0

    def insert(self, key, value):
        """Iterative insert, so a degenerate tree does not hit recursion limits."""

        if self.root is None:
            self.root = BSTNode(key, value)
            self.size += 1
            return

        node = self.root

        while True:

            if key == node.key:
                node.value = value
                return

            if key < node.key:
                if node.left is None:
                    node.left = BSTNode(key, value)
                    self.size += 1
                    return
                node = node.left

            else:
                if node.right is None:
                    node.right = BSTNode(key, value)
                    self.size += 1
                    return
                node = node.right

    def search(self, key):
        """Return (value or None, number of key comparisons)."""

        node = self.root
        comparisons = 0

        while node is not None:

            comparisons += 1

            if key == node.key:
                return node.value, comparisons

            node = node.left if key < node.key else node.right

        return None, comparisons

    def height(self):

        if self.root is None:
            return 0

        height = 0
        level = [self.root]

        while level:
            height += 1
            level = [
                child
                for node in level
                for child in (node.left, node.right)
                if child is not None
            ]

        return height


# --------------------------------------------------
# 2. B-TREE
# --------------------------------------------------

class BTreeNode:

    __slots__ = ("keys", "values", "children", "leaf")

    def __init__(self, leaf=True):

        self.keys = []
        self.values = []
        self.children = []
        self.leaf = leaf


class BTree:
    """
    B-Tree of minimum degree t (CLRS definition):
    every node holds between t-1 and 2t-1 keys (except the root).
    """

    def __init__(self, t=3):

        if t < 2:
            raise ValueError("Minimum degree t must be at least 2.")

        self.t = t
        self.root = BTreeNode(leaf=True)
        self.size = 0

    @staticmethod
    def _lower_bound(keys, key):
        lo, hi = 0, len(keys)
        while lo < hi:
            mid = (lo + hi) // 2
            if keys[mid] < key:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def search(self, key):
        """Return (value or None, number of key comparisons)."""

        node = self.root
        comparisons = 0

        while True:

            # Count each actual key comparison performed by binary search.
            lo, hi = 0, len(node.keys)
            i = 0
            while lo < hi:
                mid = (lo + hi) // 2
                comparisons += 1
                if node.keys[mid] < key:
                    lo = mid + 1
                else:
                    hi = mid
            i = lo
            if i < len(node.keys):
                comparisons += 1
                if node.keys[i] == key:
                    return node.values[i], comparisons

            if node.leaf:
                return None, comparisons

            node = node.children[i]

    def insert(self, key, value):

        existing, _ = self.search(key)

        if existing is not None:
            self._update(key, value)
            return

        root = self.root

        if len(root.keys) == 2 * self.t - 1:

            new_root = BTreeNode(leaf=False)
            new_root.children.append(root)
            self._split_child(new_root, 0)
            self.root = new_root

        self._insert_non_full(self.root, key, value)
        self.size += 1

    def _update(self, key, value):

        node = self.root

        while True:

            i = self._lower_bound(node.keys, key)

            if i < len(node.keys) and node.keys[i] == key:
                node.values[i] = value
                return

            node = node.children[i]

    def _split_child(self, parent, index):

        t = self.t
        child = parent.children[index]
        sibling = BTreeNode(leaf=child.leaf)

        middle_key = child.keys[t - 1]
        middle_value = child.values[t - 1]

        sibling.keys = child.keys[t:]
        sibling.values = child.values[t:]
        child.keys = child.keys[:t - 1]
        child.values = child.values[:t - 1]

        if not child.leaf:
            sibling.children = child.children[t:]
            child.children = child.children[:t]

        parent.keys.insert(index, middle_key)
        parent.values.insert(index, middle_value)
        parent.children.insert(index + 1, sibling)

    def _insert_non_full(self, node, key, value):

        while True:

            i = self._lower_bound(node.keys, key)

            if node.leaf:
                node.keys.insert(i, key)
                node.values.insert(i, value)
                return

            if len(node.children[i].keys) == 2 * self.t - 1:

                self._split_child(node, i)

                if key > node.keys[i]:
                    i += 1

            node = node.children[i]

    def height(self):

        height = 1
        node = self.root

        while not node.leaf:
            node = node.children[0]
            height += 1

        return height

    def node_count(self):

        count = 0
        stack = [self.root]

        while stack:
            node = stack.pop()
            count += 1
            stack.extend(node.children)

        return count


# --------------------------------------------------
# 3. BUILD BOTH TREES FROM AN INDEX
# --------------------------------------------------

def build_trees(inverted_index, insertion_order="random", t=3, seed=42):
    """
    insertion_order:
        random  - terms shuffled (typical case)
        sorted  - terms in alphabetical order (worst case for a BST)
    """

    terms = list(inverted_index.keys())

    if insertion_order == "sorted":
        terms.sort()
    else:
        random.Random(seed).shuffle(terms)

    bst = BinarySearchTree()
    btree = BTree(t=t)

    start = time.perf_counter()
    for term in terms:
        bst.insert(term, inverted_index[term])
    bst_build = time.perf_counter() - start

    start = time.perf_counter()
    for term in terms:
        btree.insert(term, inverted_index[term])
    btree_build = time.perf_counter() - start

    return {
        "bst": bst,
        "btree": btree,
        "terms": len(terms),
        "bst_build_ms": bst_build * 1000,
        "btree_build_ms": btree_build * 1000,
        "bst_height": bst.height(),
        "btree_height": btree.height(),
        "btree_nodes": btree.node_count()
    }


# --------------------------------------------------
# 4. TIMING EXPERIMENT
# --------------------------------------------------

def _time_lookup(tree, term, documents, repeats):
    """Measure dictionary lookup and postings fetch separately (median µs)."""
    search_times, retrieval_times = [], []
    comparisons, found_docs = 0, []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        postings, comparisons = tree.search(term)
        search_times.append(time.perf_counter() - start)

        # Retrieval timing starts after lookup: it measures fetching/expanding
        # the already-located postings list, not a second dictionary search.
        start = time.perf_counter()
        found_docs = [
            documents[doc_id].get("filename", doc_id)
            for doc_id in (postings or []) if doc_id in documents
        ]
        retrieval_times.append(time.perf_counter() - start)

    return (statistics.median(search_times) * 1e6,
            statistics.median(retrieval_times) * 1e6,
            comparisons, len(found_docs))


def run_timing_experiment(trees, queries, documents, repeats=200):

    rows = []

    for term in queries:

        bst_search, bst_retrieval, bst_cmp, docs = _time_lookup(
            trees["bst"], term, documents, repeats
        )

        bt_search, bt_retrieval, bt_cmp, _ = _time_lookup(
            trees["btree"], term, documents, repeats
        )

        rows.append({
            "query term": term,
            "found": docs > 0,
            "documents": docs,
            "BST search (µs)": round(bst_search, 3),
            "B-Tree search (µs)": round(bt_search, 3),
            "BST retrieval (µs)": round(bst_retrieval, 3),
            "B-Tree retrieval (µs)": round(bt_retrieval, 3),
            "BST comparisons": bst_cmp,
            "B-Tree comparisons": bt_cmp,
            "faster (search)": "BST" if bst_search < bt_search else "B-Tree"
        })

    return rows


def sample_query_terms(vocabulary, count=20, missing=5, seed=7):
    """Random existing terms plus a few terms that are not in the dictionary."""

    rng = random.Random(seed)

    present = rng.sample(sorted(vocabulary), min(count, len(vocabulary)))

    absent_pool = [
        "zebra", "quantum", "blockchain", "pizza", "xylophone",
        "galaxy", "neural", "football", "violin", "monsoon"
    ]

    absent = [word for word in absent_pool if word not in vocabulary][:missing]

    return present + absent
