"""Dictionary structures: Binary Search Tree and B-Tree (term -> postings)."""


class BSTNode:
    __slots__ = ("key", "val", "left", "right")

    def __init__(self, key, val):
        self.key, self.val, self.left, self.right = key, val, None, None


class BST:
    """Unbalanced BST (iterative; sorted insertion degrades to a linked list)."""
    name = "Binary Search Tree"

    def __init__(self):
        self.root, self.size = None, 0

    def insert(self, key, val):
        if self.root is None:
            self.root, self.size = BSTNode(key, val), 1
            return
        n = self.root
        while True:
            if key == n.key:
                n.val = val
                return
            side = "left" if key < n.key else "right"
            nxt = getattr(n, side)
            if nxt is None:
                setattr(n, side, BSTNode(key, val))
                self.size += 1
                return
            n = nxt

    def search(self, key):
        n, steps = self.root, 0
        while n:
            steps += 1
            if key == n.key:
                return n.val, steps
            n = n.left if key < n.key else n.right
        return None, steps

    def height(self):
        h, level = 0, [self.root] if self.root else []
        while level:
            h += 1
            level = [c for n in level for c in (n.left, n.right) if c]
        return h

    def prefix(self, p):
        out, stack, n = [], [], self.root
        while stack or n:
            while n:
                stack.append(n)
                n = n.left
            n = stack.pop()
            if n.key.startswith(p):
                out.append(n.key)
            n = n.right
        return out


class _BNode:
    __slots__ = ("keys", "vals", "children", "leaf")

    def __init__(self, leaf=True):
        self.keys, self.vals, self.children, self.leaf = [], [], [], leaf


class BTree:
    """Classic B-Tree of minimum degree t (max 2t-1 keys per node)."""
    name = "B-Tree"

    def __init__(self, t=16):
        self.t, self.root, self.size = t, _BNode(), 0

    def search(self, key):
        n, steps = self.root, 0
        while True:
            lo, hi = 0, len(n.keys)
            while lo < hi:               # binary search inside node
                steps += 1
                mid = (lo + hi) // 2
                if n.keys[mid] < key:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < len(n.keys) and n.keys[lo] == key:
                return n.vals[lo], steps
            if n.leaf:
                return None, steps
            n = n.children[lo]

    def _split(self, parent, i):
        t, y = self.t, parent.children[i]
        z = _BNode(y.leaf)
        z.keys, z.vals = y.keys[t:], y.vals[t:]
        mk, mv = y.keys[t - 1], y.vals[t - 1]
        y.keys, y.vals = y.keys[:t - 1], y.vals[:t - 1]
        if not y.leaf:
            z.children, y.children = y.children[t:], y.children[:t]
        parent.children.insert(i + 1, z)
        parent.keys.insert(i, mk)
        parent.vals.insert(i, mv)

    def insert(self, key, val):
        if self.search(key)[0] is not None:
            return
        r = self.root
        if len(r.keys) == 2 * self.t - 1:
            s = _BNode(False)
            s.children.append(r)
            self.root = s
            self._split(s, 0)
        n = self.root
        while True:
            i = len(n.keys) - 1
            if n.leaf:
                n.keys.append(None)
                n.vals.append(None)
                while i >= 0 and key < n.keys[i]:
                    n.keys[i + 1], n.vals[i + 1] = n.keys[i], n.vals[i]
                    i -= 1
                n.keys[i + 1], n.vals[i + 1] = key, val
                self.size += 1
                return
            while i >= 0 and key < n.keys[i]:
                i -= 1
            i += 1
            if len(n.children[i].keys) == 2 * self.t - 1:
                self._split(n, i)
                if key > n.keys[i]:
                    i += 1
            n = n.children[i]

    def height(self):
        h, n = 1, self.root
        while not n.leaf:
            h, n = h + 1, n.children[0]
        return h

    def prefix(self, p):
        out = []

        def walk(n):
            for i, k in enumerate(n.keys):
                if not n.leaf:
                    walk(n.children[i])
                if k.startswith(p):
                    out.append(k)
            if not n.leaf:
                walk(n.children[-1])
        walk(self.root)
        return out


def build(cls, terms, postings, **kw):
    tree = cls(**kw)
    for t in terms:
        tree.insert(t, postings[t])
    return tree
